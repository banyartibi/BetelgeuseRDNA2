// Phase C hardware microbenchmarks: NVMe expert reads (pread, mmap, O_DIRECT, io_uring),
// physical read amplification (/proc/self/io), host memory BW for 3,342,336-byte expert records,
// and pageable/pinned H2D + sync overhead.

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <cuda_runtime.h>
#include <liburing.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <random>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "gguf.h"

struct expert_loc {
    int32_t bid;
    int32_t eid;
    uint64_t off_up;
    uint64_t off_dn;
    uint64_t bytes_up;
    uint64_t bytes_dn;
};

static uint64_t now_ns() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

static uint64_t proc_read_bytes() {
    std::ifstream f("/proc/self/io");
    std::string k;
    uint64_t v = 0;
    while (f >> k >> v) {
        if (k == "read_bytes:") {
            return v;
        }
    }
    return 0;
}

static double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double idx = p * (double) (v.size() - 1);
    const size_t lo = (size_t) idx;
    const size_t hi = std::min(lo + 1, v.size() - 1);
    const double frac = idx - (double) lo;
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

static void advise_dontneed_range(int fd, uint64_t off, uint64_t len) {
    const uint64_t pg = 4096;
    const uint64_t a = off & ~(pg - 1);
    const uint64_t b = (off + len + pg - 1) & ~(pg - 1);
    posix_fadvise(fd, (off_t) a, (off_t) (b - a), POSIX_FADV_DONTNEED);
}

static bool pread_full(int fd, uint8_t * dst, size_t bytes, uint64_t off) {
    size_t done = 0;
    while (done < bytes) {
        ssize_t r = pread(fd, dst + done, bytes - done, (off_t) (off + done));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        done += (size_t) r;
    }
    return true;
}

static std::vector<expert_loc> load_expert_locs(const char * gguf_path) {
    gguf_init_params gp { true, nullptr };
    gguf_context * ctx = gguf_init_from_file(gguf_path, gp);
    if (!ctx) {
        fprintf(stderr, "Failed to parse GGUF header: %s\n", gguf_path);
        exit(1);
    }
    const uint64_t data_off = (uint64_t) gguf_get_data_offset(ctx);
    std::vector<expert_loc> locs;
    for (int bid = 0; bid < 40; ++bid) {
        char nu[64], nd[64];
        snprintf(nu, sizeof(nu), "blk.%d.ffn_up_exps.weight", bid);
        snprintf(nd, sizeof(nd), "blk.%d.ffn_down_exps.weight", bid);
        const int64_t tu = gguf_find_tensor(ctx, nu);
        const int64_t td = gguf_find_tensor(ctx, nd);
        if (tu < 0 || td < 0) continue;
        const uint64_t bu = (uint64_t) gguf_get_tensor_size(ctx, tu) / 512;
        const uint64_t bd = (uint64_t) gguf_get_tensor_size(ctx, td) / 512;
        const uint64_t ou = data_off + (uint64_t) gguf_get_tensor_offset(ctx, tu);
        const uint64_t od = data_off + (uint64_t) gguf_get_tensor_offset(ctx, td);
        for (int eid = 0; eid < 512; ++eid) {
            locs.push_back({ bid, eid, ou + (uint64_t) eid * bu, od + (uint64_t) eid * bd, bu, bd });
        }
    }
    gguf_free(ctx);
    return locs;
}

static void emit_json(FILE * jf, bool & first, const char * name, const char * pattern, const char * mode,
                      int qd, size_t n_ops, double total_s, uint64_t logical_bytes, uint64_t phys_bytes,
                      const std::vector<double> & lat_us, const char * note = "") {
    if (!first) fprintf(jf, ",\n");
    first = false;
    const double gb_s = (double) logical_bytes / total_s / 1e9;
    const double phys_gb_s = phys_bytes > 0 ? (double) phys_bytes / total_s / 1e9 : 0.0;
    const double amp = phys_bytes > 0 ? (double) phys_bytes / (double) logical_bytes : 0.0;
    const double med = pct(lat_us, 0.5);
    const double p95 = pct(lat_us, 0.95);
    fprintf(jf,
        "  {\"name\":\"%s\",\"pattern\":\"%s\",\"mode\":\"%s\",\"qd\":%d,\"n_ops\":%zu,"
        "\"total_s\":%.6f,\"logical_bytes\":%llu,\"phys_bytes\":%llu,\"read_amp\":%.4f,"
        "\"logical_gb_s\":%.4f,\"phys_gb_s\":%.4f,\"med_us\":%.2f,\"p95_us\":%.2f,\"note\":\"%s\"}",
        name, pattern, mode, qd, n_ops, total_s,
        (unsigned long long) logical_bytes, (unsigned long long) phys_bytes, amp,
        gb_s, phys_gb_s, med, p95, note);
    printf("  %-30s %-10s %-10s qd=%2d med=%8.1f us p95=%8.1f us log=%.3f GB/s phys=%.3f GB/s amp=%.3f\n",
           name, pattern, mode, qd, med, p95, gb_s, phys_gb_s, amp);
}

static void bench_uring(
    FILE * jf, bool & first,
    int fd, bool direct, const char * pattern_name,
    const std::vector<expert_loc> & locs,
    const std::vector<int> & sample_idx,
    int qd, uint8_t * aligned_pool) {

    const size_t n = sample_idx.size();
    const size_t expert_b = locs[0].bytes_up + locs[0].bytes_dn;
    const size_t align = 4096;
    const size_t up_buf_stride = ((locs[0].bytes_up + align - 1) / align) * align + align;
    const size_t slot_stride = up_buf_stride + ((locs[0].bytes_dn + align - 1) / align) * align + align;

    // Each expert has 2 projections (up, down); submit 2 SQEs per expert slot.
    struct io_uring ring;
    const unsigned ring_depth = (unsigned) std::max(4, qd * 2);
    if (io_uring_queue_init(ring_depth, &ring, 0) < 0) {
        fprintf(stderr, "io_uring_queue_init failed (qd=%d)\n", qd);
        return;
    }

    // Track per-expert completion (2 SQEs per expert).
    std::vector<uint8_t> done_cnt(qd, 0);
    std::vector<uint64_t> start_ns(qd, 0);
    std::vector<int> free_slots;
    for (int s = qd - 1; s >= 0; --s) free_slots.push_back(s);

    std::vector<double> lat_us;
    lat_us.reserve(n);
    uint64_t logical_bytes = 0;
    uint64_t err_cnt = 0;

    if (!direct) {
        // Evict the sampled pages first so buffered io_uring measures real storage reads.
        for (int idx : sample_idx) {
            advise_dontneed_range(fd, locs[idx].off_up, locs[idx].bytes_up);
            advise_dontneed_range(fd, locs[idx].off_dn, locs[idx].bytes_dn);
        }
    }

    const uint64_t io0 = proc_read_bytes();
    const uint64_t t0 = now_ns();
    size_t issued = 0, completed = 0;
    while (completed < n) {
        int submitted_now = 0;
        while (!free_slots.empty() && issued < n) {
            const int s = free_slots.back();
            free_slots.pop_back();
            const auto & loc = locs[sample_idx[issued++]];
            uint8_t * dst_up = aligned_pool + (size_t) s * slot_stride;
            uint8_t * dst_dn = dst_up + up_buf_stride;
            // Verify 4K alignment for O_DIRECT.
            const uint64_t au0 = direct ? (loc.off_up & ~(align - 1)) : loc.off_up;
            const uint64_t au_len = direct ? (((loc.off_up + loc.bytes_up + align - 1) & ~(align - 1)) - au0) : loc.bytes_up;
            const uint64_t ad0 = direct ? (loc.off_dn & ~(align - 1)) : loc.off_dn;
            const uint64_t ad_len = direct ? (((loc.off_dn + loc.bytes_dn + align - 1) & ~(align - 1)) - ad0) : loc.bytes_dn;
            done_cnt[s] = 0;
            start_ns[s] = now_ns();
            logical_bytes += loc.bytes_up + loc.bytes_dn;
            auto * sqe1 = io_uring_get_sqe(&ring);
            io_uring_prep_read(sqe1, fd, dst_up, (unsigned) au_len, au0);
            io_uring_sqe_set_data64(sqe1, (uint64_t) s);
            auto * sqe2 = io_uring_get_sqe(&ring);
            io_uring_prep_read(sqe2, fd, dst_dn, (unsigned) ad_len, ad0);
            io_uring_sqe_set_data64(sqe2, (uint64_t) s);
            submitted_now += 2;
        }
        if (submitted_now > 0) {
            io_uring_submit(&ring);
        }
        struct io_uring_cqe * cqe = nullptr;
        if (io_uring_wait_cqe(&ring, &cqe) == 0) {
            unsigned head;
            unsigned count = 0;
            io_uring_for_each_cqe(&ring, head, cqe) {
                if (cqe->res < 0) {
                    err_cnt++;
                    if (err_cnt <= 5) {
                        fprintf(stderr, "io_uring read error: %d (direct=%d qd=%d)\n", cqe->res, (int) direct, qd);
                    }
                }
                const int s = (int) io_uring_cqe_get_data64(cqe);
                if (++done_cnt[s] == 2) {
                    lat_us.push_back((double) (now_ns() - start_ns[s]) / 1000.0);
                    free_slots.push_back(s);
                    completed++;
                }
                count++;
            }
            io_uring_cq_advance(&ring, count);
        }
    }
    const double total_s = (double) (now_ns() - t0) / 1e9;
    const uint64_t phys = proc_read_bytes() - io0;
    io_uring_queue_exit(&ring);
    char note[64];
    snprintf(note, sizeof(note), "errors=%llu", (unsigned long long) err_cnt);
    emit_json(jf, first, direct ? "uring_odirect" : "uring_buffered", pattern_name,
              direct ? "O_DIRECT" : "buffered", qd, n, total_s, logical_bytes, phys, lat_us, note);
}

int main(int argc, char ** argv) {
    const char * gguf_path = argc > 1 ? argv[1] : "/home/zyxciss/Models/NemoChonk-Nano-95B-A7B.gguf";
    const char * out_json = argc > 2 ? argv[2] : "research/nemochonk/hw_nvme_mem.json";
    const int n_ops = argc > 3 ? atoi(argv[3]) : 256;

    auto locs = load_expert_locs(gguf_path);
    printf("Loaded %zu expert locations (w1=%llu B, w2=%llu B, total=%llu B)\n",
           locs.size(), (unsigned long long) locs[0].bytes_up, (unsigned long long) locs[0].bytes_dn,
           (unsigned long long) (locs[0].bytes_up + locs[0].bytes_dn));
    int misaligned = 0;
    for (const auto & l : locs) {
        if ((l.off_up % 4096) != 0 || (l.off_dn % 4096) != 0 || (l.bytes_up % 4096) != 0 || (l.bytes_dn % 4096) != 0) {
            misaligned++;
        }
    }
    printf("4096B alignment check: %d/%zu experts misaligned\n", misaligned, locs.size());

    // Build disjoint random and layer-grouped index sets so buffered reads miss page cache.
    std::mt19937 rng(20261220);
    std::vector<int> perm(locs.size());
    for (size_t i = 0; i < perm.size(); ++i) perm[i] = (int) i;
    std::shuffle(perm.begin(), perm.end(), rng);
    size_t cursor = 0;
    auto next_rand = [&](int count) {
        if (cursor + (size_t) count > perm.size()) cursor = 0;
        std::vector<int> res(perm.begin() + cursor, perm.begin() + cursor + count);
        cursor += count;
        return res;
    };
    int layer_cur = 0;
    auto next_layer_grouped = [&](int count) {
        std::vector<int> res;
        res.reserve(count);
        int base = (layer_cur * 512) % (int) locs.size();
        layer_cur = (layer_cur + 2) % 28;
        for (int i = 0; i < count; ++i) {
            res.push_back((base + i) % (int) locs.size());
        }
        return res;
    };

    const size_t expert_b = locs[0].bytes_up + locs[0].bytes_dn;
    const size_t slot_stride = (((locs[0].bytes_up + 4095) / 4096) * 4096 + 4096) + (((locs[0].bytes_dn + 4095) / 4096) * 4096 + 4096);
    const int max_qd = 64;
    uint8_t * aligned_pool = nullptr;
    if (posix_memalign((void **) &aligned_pool, 4096, (size_t) max_qd * slot_stride) != 0) {
        fprintf(stderr, "posix_memalign failed\n");
        return 1;
    }
    std::memset(aligned_pool, 0, (size_t) max_qd * slot_stride);

    int fd_buf = open(gguf_path, O_RDONLY);
    int fd_dir = open(gguf_path, O_RDONLY | O_DIRECT);
    if (fd_buf < 0 || fd_dir < 0) {
        fprintf(stderr, "Failed to open %s (buf=%d dir=%d errno=%d)\n", gguf_path, fd_buf, fd_dir, errno);
        return 1;
    }

    FILE * jf = fopen(out_json, "w");
    fprintf(jf, "{\n  \"expert_bytes\": %llu,\n  \"n_experts\": %zu,\n  \"misaligned_4k\": %d,\n  \"benchmarks\": [\n",
            (unsigned long long) expert_b, locs.size(), misaligned);
    bool first = true;

    printf("\n=== NVMe Expert Read Benchmarks (%d experts/run, 3,342,336 B each) ===\n", n_ops);

    // 1. pread buffered vs O_DIRECT (QD=1) random & layer-grouped
    for (int pat = 0; pat < 2; ++pat) {
        const char * pname = pat == 0 ? "random" : "layer_grp";
        for (int is_dir = 0; is_dir < 2; ++is_dir) {
            auto idx = pat == 0 ? next_rand(n_ops) : next_layer_grouped(n_ops);
            int fd = is_dir ? fd_dir : fd_buf;
            if (!is_dir) {
                for (int k : idx) {
                    advise_dontneed_range(fd, locs[k].off_up, locs[k].bytes_up);
                    advise_dontneed_range(fd, locs[k].off_dn, locs[k].bytes_dn);
                }
            }
            std::vector<double> lats;
            lats.reserve(idx.size());
            uint64_t log_b = 0;
            const uint64_t io0 = proc_read_bytes();
            const uint64_t t0 = now_ns();
            for (int k : idx) {
                const auto & l = locs[k];
                const uint64_t s = now_ns();
                const uint64_t au0 = is_dir ? (l.off_up & ~4095ULL) : l.off_up;
                const uint64_t au_l = is_dir ? (((l.off_up + l.bytes_up + 4095ULL) & ~4095ULL) - au0) : l.bytes_up;
                const uint64_t ad0 = is_dir ? (l.off_dn & ~4095ULL) : l.off_dn;
                const uint64_t ad_l = is_dir ? (((l.off_dn + l.bytes_dn + 4095ULL) & ~4095ULL) - ad0) : l.bytes_dn;
                if (!pread_full(fd, aligned_pool, au_l, au0) || !pread_full(fd, aligned_pool + slot_stride / 2, ad_l, ad0)) {
                    fprintf(stderr, "pread failed direct=%d pat=%s\n", is_dir, pname);
                }
                lats.push_back((double) (now_ns() - s) / 1000.0);
                log_b += l.bytes_up + l.bytes_dn;
            }
            emit_json(jf, first, is_dir ? "pread_odirect" : "pread_buffered", pname,
                      is_dir ? "O_DIRECT" : "buffered", 1, idx.size(),
                      (double) (now_ns() - t0) / 1e9, log_b, proc_read_bytes() - io0, lats);
        }
    }

    // 2. mmap buffered (QD=1, random & layer-grouped, cold via FADV_DONTNEED + MADV_DONTNEED)
    {
        struct stat st {};
        fstat(fd_buf, &st);
        uint8_t * mm = (uint8_t *) mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_PRIVATE, fd_buf, 0);
        if (mm != MAP_FAILED) {
            for (int pat = 0; pat < 2; ++pat) {
                const char * pname = pat == 0 ? "random" : "layer_grp";
                auto idx = pat == 0 ? next_rand(n_ops) : next_layer_grouped(n_ops);
                for (int k : idx) {
                    const auto & l = locs[k];
                    const uint64_t u0 = l.off_up & ~4095ULL, u1 = (l.off_up + l.bytes_up + 4095ULL) & ~4095ULL;
                    const uint64_t d0 = l.off_dn & ~4095ULL, d1 = (l.off_dn + l.bytes_dn + 4095ULL) & ~4095ULL;
                    madvise(mm + u0, u1 - u0, MADV_DONTNEED);
                    madvise(mm + d0, d1 - d0, MADV_DONTNEED);
                    advise_dontneed_range(fd_buf, u0, u1 - u0);
                    advise_dontneed_range(fd_buf, d0, d1 - d0);
                }
                std::vector<double> lats;
                uint64_t log_b = 0;
                const uint64_t io0 = proc_read_bytes();
                const uint64_t t0 = now_ns();
                for (int k : idx) {
                    const auto & l = locs[k];
                    const uint64_t s = now_ns();
                    std::memcpy(aligned_pool, mm + l.off_up, l.bytes_up);
                    std::memcpy(aligned_pool + l.bytes_up, mm + l.off_dn, l.bytes_dn);
                    lats.push_back((double) (now_ns() - s) / 1000.0);
                    log_b += l.bytes_up + l.bytes_dn;
                }
                emit_json(jf, first, "mmap_memcpy", pname, "mmap", 1, idx.size(),
                          (double) (now_ns() - t0) / 1e9, log_b, proc_read_bytes() - io0, lats);
            }
            munmap(mm, (size_t) st.st_size);
        }
    }

    // 3. io_uring QD scaling (random & layer-grouped, O_DIRECT and buffered)
    for (int is_dir : { 1, 0 }) {
        for (int pat : { 0, 1 }) {
            const char * pname = pat == 0 ? "random" : "layer_grp";
            for (int qd : { 1, 2, 4, 8, 16, 32, 64 }) {
                if (!is_dir && qd > 16) continue;
                auto idx = pat == 0 ? next_rand(n_ops) : next_layer_grouped(n_ops);
                bench_uring(jf, first, is_dir ? fd_dir : fd_buf, is_dir != 0, pname, locs, idx, qd, aligned_pool);
            }
        }
    }

    // 4. Host memory bandwidth for packed 3,342,336-byte expert records (64 experts = 214 MiB hot/RAM)
    printf("\n=== Host Memory Bandwidth (packed 3,342,336 B expert records) ===\n");
    {
        const size_t n_rec = 64;
        const size_t total_b = n_rec * expert_b;
        std::vector<uint8_t> src(total_b, 0x5A), dst(total_b, 0);
        uint8_t * pin_src = nullptr;
        uint8_t * pin_dst = nullptr;
        cudaHostAlloc((void **) &pin_src, total_b, cudaHostAllocDefault);
        cudaHostAlloc((void **) &pin_dst, total_b, cudaHostAllocDefault);
        std::memset(pin_src, 0x3C, total_b);

        // 1T pageable->pageable memcpy
        {
            std::vector<double> lats;
            const uint64_t t0 = now_ns();
            for (int rep = 0; rep < 3; ++rep) {
                for (size_t i = 0; i < n_rec; ++i) {
                    const uint64_t s = now_ns();
                    std::memcpy(dst.data() + i * expert_b, src.data() + i * expert_b, expert_b);
                    lats.push_back((double) (now_ns() - s) / 1000.0);
                }
            }
            emit_json(jf, first, "ram_memcpy_1t", "pageable", "dram", 1, n_rec * 3,
                      (double) (now_ns() - t0) / 1e9, total_b * 3, 0, lats, "src+dst=2x_bytes");
        }
        // 6T pageable->pageable memcpy
        {
            std::vector<double> lats;
            const uint64_t t0 = now_ns();
            for (int rep = 0; rep < 4; ++rep) {
                const uint64_t s = now_ns();
                std::vector<std::thread> th;
                for (int t = 0; t < 6; ++t) {
                    th.emplace_back([&, t]() {
                        const size_t i0 = (size_t) t * n_rec / 6;
                        const size_t i1 = (size_t) (t + 1) * n_rec / 6;
                        std::memcpy(dst.data() + i0 * expert_b, src.data() + i0 * expert_b, (i1 - i0) * expert_b);
                    });
                }
                for (auto & x : th) x.join();
                lats.push_back((double) (now_ns() - s) / 1000.0);
            }
            emit_json(jf, first, "ram_memcpy_6t", "pageable", "dram", 6, 4,
                      (double) (now_ns() - t0) / 1e9, total_b * 4, 0, lats, "src+dst=2x_bytes");
        }
        // 1T read-only scan
        {
            volatile uint64_t sink = 0;
            std::vector<double> lats;
            const uint64_t t0 = now_ns();
            for (int rep = 0; rep < 4; ++rep) {
                for (size_t i = 0; i < n_rec; ++i) {
                    const uint64_t s = now_ns();
                    const uint64_t * p = (const uint64_t *) (src.data() + i * expert_b);
                    uint64_t acc = 0;
                    for (size_t j = 0; j < expert_b / 8; ++j) acc += p[j];
                    sink += acc;
                    lats.push_back((double) (now_ns() - s) / 1000.0);
                }
            }
            (void) sink;
            emit_json(jf, first, "ram_read_1t", "seq", "dram", 1, n_rec * 4,
                      (double) (now_ns() - t0) / 1e9, total_b * 4, 0, lats);
        }
        // 5. H2D pageable vs pinned (1, 10, 32 experts)
        printf("\n=== H2D Transfer Benchmarks (PCIe) ===\n");
        uint8_t * d_buf = nullptr;
        cudaMalloc((void **) &d_buf, 32 * expert_b);
        cudaStream_t stream;
        cudaStreamCreate(&stream);
        for (int is_pin : { 0, 1 }) {
            const uint8_t * hptr = is_pin ? pin_src : src.data();
            for (int n_exp : { 1, 10, 32 }) {
                const size_t bytes = (size_t) n_exp * expert_b;
                cudaMemcpyAsync(d_buf, hptr, bytes, cudaMemcpyHostToDevice, stream);
                cudaStreamSynchronize(stream);
                const int reps = n_exp == 1 ? 40 : (n_exp == 10 ? 20 : 10);
                std::vector<double> lats;
                const uint64_t t0 = now_ns();
                for (int r = 0; r < reps; ++r) {
                    const uint64_t s = now_ns();
                    cudaMemcpyAsync(d_buf, hptr, bytes, cudaMemcpyHostToDevice, stream);
                    cudaStreamSynchronize(stream);
                    lats.push_back((double) (now_ns() - s) / 1000.0);
                }
                char nm[64];
                snprintf(nm, sizeof(nm), "h2d_%s_%dexp", is_pin ? "pinned" : "pageable", n_exp);
                emit_json(jf, first, nm, "seq", is_pin ? "pinned" : "pageable", 1, reps,
                          (double) (now_ns() - t0) / 1e9, bytes * reps, 0, lats);
            }
        }
        // 6. Sync & control overhead
        printf("\n=== Synchronisation Overhead ===\n");
        {
            std::vector<double> lats;
            int32_t * h_ids = nullptr;
            int32_t * d_ids = nullptr;
            cudaHostAlloc((void **) &h_ids, 2048, cudaHostAllocDefault);
            cudaMalloc((void **) &d_ids, 2048);
            const int reps = 200;
            uint64_t t0 = now_ns();
            for (int r = 0; r < reps; ++r) {
                uint64_t s = now_ns();
                cudaStreamSynchronize(stream);
                lats.push_back((double) (now_ns() - s) / 1000.0);
            }
            emit_json(jf, first, "sync_empty_stream", "ctrl", "cuda", 1, reps,
                      (double) (now_ns() - t0) / 1e9, 0, 0, lats);

            lats.clear();
            t0 = now_ns();
            for (int r = 0; r < reps; ++r) {
                uint64_t s = now_ns();
                cudaMemcpyAsync(h_ids, d_ids, 40, cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);
                lats.push_back((double) (now_ns() - s) / 1000.0);
            }
            emit_json(jf, first, "sync_d2h_40B_route", "ctrl", "cuda", 1, reps,
                      (double) (now_ns() - t0) / 1e9, 40 * reps, 0, lats);

            lats.clear();
            t0 = now_ns();
            for (int r = 0; r < reps; ++r) {
                uint64_t s = now_ns();
                cudaMemcpyAsync(d_ids, h_ids, 2048, cudaMemcpyHostToDevice, stream);
                cudaStreamSynchronize(stream);
                lats.push_back((double) (now_ns() - s) / 1000.0);
            }
            emit_json(jf, first, "sync_h2d_2048B_slotmap", "ctrl", "cuda", 1, reps,
                      (double) (now_ns() - t0) / 1e9, 2048 * reps, 0, lats);

            cudaFreeHost(h_ids);
            cudaFree(d_ids);
        }
        cudaStreamDestroy(stream);
        cudaFree(d_buf);
        cudaFreeHost(pin_src);
        cudaFreeHost(pin_dst);
    }

    fprintf(jf, "\n  ]\n}\n");
    fclose(jf);
    close(fd_buf);
    close(fd_dir);
    free(aligned_pool);
    printf("\nWrote %s\n", out_json);
    return 0;
}
