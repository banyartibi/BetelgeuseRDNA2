// N10-C P3: FluxAeros delivery microbenchmark on real NemoChonk-Nano GGUF.
// Measures:
//   1. Unordered O_DIRECT vs offset-sorted (layer-grouped) O_DIRECT
//   2. Split up/down reads vs adjacent-range coalesced reads (within a layer)
//   3. O_DIRECT vs buffered + POSIX_FADV_DONTNEED (comparing actual /proc/self/io read amp!)
//   4. Simulated 4K-aligned packed NSS shard (contiguous up||down, 1 SQE per expert vs 2 SQEs)
//   5. QD sweep matching real decode demand bursts (4, 8, 16, 32 experts)

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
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
#include <sys/stat.h>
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

struct read_req {
    uint64_t off;
    uint64_t len;
    int slot;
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
        if (k == "read_bytes:") return v;
    }
    return 0;
}

static void drop_range(int fd, uint64_t off, uint64_t len) {
    const uint64_t a = off & ~4095ULL;
    const uint64_t b = (off + len + 4095ULL) & ~4095ULL;
    posix_fadvise(fd, (off_t) a, (off_t) (b - a), POSIX_FADV_DONTNEED);
}

static std::vector<expert_loc> load_expert_locs(const char * path) {
    gguf_init_params gp { true, nullptr };
    gguf_context * ctx = gguf_init_from_file(path, gp);
    if (!ctx) { fprintf(stderr, "Failed to open GGUF %s\n", path); exit(1); }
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

static void run_batch_reqs(const char * label, int fd, bool direct, bool sort_off,
                           std::vector<read_req> reqs, int qd, uint8_t * pool, size_t slot_stride,
                           uint64_t logical_bytes) {
    if (sort_off) {
        std::sort(reqs.begin(), reqs.end(), [](const read_req & a, const read_req & b) {
            return a.off < b.off;
        });
    }
    if (!direct) {
        for (const auto & r : reqs) drop_range(fd, r.off, r.len);
    }
    io_uring ring{};
    if (io_uring_queue_init((unsigned) std::max(8, qd), &ring, 0) < 0) {
        fprintf(stderr, "io_uring_queue_init failed\n");
        return;
    }
    const uint64_t io0 = proc_read_bytes();
    const uint64_t t0 = now_ns();
    size_t issued = 0, done = 0;
    int inflight = 0;
    std::vector<int> free_q;
    for (int i = qd - 1; i >= 0; --i) free_q.push_back(i);
    uint64_t errs = 0;
    while (done < reqs.size()) {
        int sub = 0;
        while (!free_q.empty() && issued < reqs.size()) {
            const int s = free_q.back();
            free_q.pop_back();
            const auto & r = reqs[issued++];
            const uint64_t a0 = direct ? (r.off & ~4095ULL) : r.off;
            const uint64_t al = direct ? (((r.off + r.len + 4095ULL) & ~4095ULL) - a0) : r.len;
            auto * sqe = io_uring_get_sqe(&ring);
            io_uring_prep_read(sqe, fd, pool + (size_t) s * slot_stride, (unsigned) al, a0);
            io_uring_sqe_set_data64(sqe, (uint64_t) s);
            ++sub;
            ++inflight;
        }
        if (sub > 0) io_uring_submit(&ring);
        io_uring_cqe * cqe = nullptr;
        if (io_uring_wait_cqe(&ring, &cqe) == 0) {
            unsigned head = 0, cnt = 0;
            io_uring_for_each_cqe(&ring, head, cqe) {
                if (cqe->res < 0) ++errs;
                free_q.push_back((int) io_uring_cqe_get_data64(cqe));
                --inflight;
                ++done;
                ++cnt;
            }
            io_uring_cq_advance(&ring, cnt);
        }
    }
    const double s = (double) (now_ns() - t0) / 1e9;
    const uint64_t phys = proc_read_bytes() - io0;
    io_uring_queue_exit(&ring);
    const double log_gbs = (double) logical_bytes / s / 1e9;
    const double phys_gbs = (double) phys / s / 1e9;
    const double amp = (double) phys / (double) logical_bytes;
    printf("  %-34s dir=%d qd=%2d reqs=%4zu t=%.4fs log=%.3f GB/s phys=%.3f GB/s amp=%.4f err=%llu\n",
           label, (int) direct, qd, reqs.size(), s, log_gbs, phys_gbs, amp, (unsigned long long) errs);
}

int main(int argc, char ** argv) {
    const char * gguf_path = argc > 1 ? argv[1] : "/home/zyxciss/Models/NemoChonk-Nano-95B-A7B.gguf";
    auto locs = load_expert_locs(gguf_path);
    const uint64_t proj = locs[0].bytes_up;
    const uint64_t exp_b = proj * 2;
    printf("Loaded %zu experts (proj=%llu B, off_up%%4096=%llu, off_dn%%4096=%llu, gap_up_dn=%llu MB)\n",
           locs.size(), (unsigned long long) proj,
           (unsigned long long) (locs[0].off_up % 4096),
           (unsigned long long) (locs[0].off_dn % 4096),
           (unsigned long long) ((locs[0].off_dn - locs[0].off_up) / 1000000));

    // Sample 256 experts mimicking realistic layer-clustered demand (8 layers x 32 experts or 32 layers x 8 experts)
    std::mt19937 rng(20261225);
    const size_t max_len = exp_b + 8192;
    const size_t slot_stride = ((max_len + 4095) / 4096) * 4096;
    const int max_qd = 64;
    uint8_t * pool = nullptr;
    if (posix_memalign((void **) &pool, 4096, slot_stride * max_qd) != 0) return 1;
    std::memset(pool, 0, slot_stride * max_qd);

    int fd_dir = open(gguf_path, O_RDONLY | O_DIRECT);
    int fd_buf = open(gguf_path, O_RDONLY);
    if (fd_dir < 0 || fd_buf < 0) { perror("open"); return 1; }

    // 1. Random 128 experts (typical across-token misses), unsorted vs offset-sorted, O_DIRECT vs buffered
    std::vector<int> perm(locs.size());
    for (size_t i = 0; i < perm.size(); ++i) perm[i] = (int) i;
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int> sample_rand(perm.begin(), perm.begin() + 192);
    // 2. Realistic per-layer bursts (4 experts/layer, random within layer, contiguous layers)
    std::vector<int> sample_burst;
    for (int l = 0; l < 28; ++l) {
        std::vector<int> eids(512);
        for (int e = 0; e < 512; ++e) eids[e] = e;
        std::shuffle(eids.begin(), eids.end(), rng);
        std::sort(eids.begin(), eids.begin() + 8);
        for (int i = 0; i < 8; ++i) sample_burst.push_back(l * 512 + eids[i]);
    }
    // 3. Adjacent-within-layer (best case for coalescing / layer_grp)
    std::vector<int> sample_adj;
    for (int l = 0; l < 12; ++l) {
        int base = (l * 37) % 480;
        for (int i = 0; i < 16; ++i) sample_adj.push_back(l * 512 + base + i);
    }

    auto make_split_reqs = [&](const std::vector<int> & idx) {
        std::vector<read_req> reqs;
        for (int k : idx) {
            reqs.push_back({ locs[k].off_up, locs[k].bytes_up, 0 });
            reqs.push_back({ locs[k].off_dn, locs[k].bytes_dn, 0 });
        }
        return reqs;
    };
    auto make_coalesced_reqs = [&](const std::vector<int> & idx, uint64_t max_gap) {
        auto reqs = make_split_reqs(idx);
        std::sort(reqs.begin(), reqs.end(), [](const read_req & a, const read_req & b) { return a.off < b.off; });
        std::vector<read_req> out;
        for (const auto & r : reqs) {
            if (!out.empty() && r.off >= out.back().off + out.back().len &&
                (r.off - (out.back().off + out.back().len)) <= max_gap &&
                (r.off + r.len - out.back().off) <= slot_stride - 4096) {
                out.back().len = r.off + r.len - out.back().off;
            } else {
                out.push_back(r);
            }
        }
        return out;
    };

    printf("\n--- Random 192 experts (split up/dn = 384 SQEs) ---\n");
    for (int qd : { 4, 8, 16, 32 }) {
        run_batch_reqs("rand_unsorted", fd_dir, true, false, make_split_reqs(sample_rand), qd, pool, slot_stride, sample_rand.size() * exp_b);
        run_batch_reqs("rand_sorted_off", fd_dir, true, true, make_split_reqs(sample_rand), qd, pool, slot_stride, sample_rand.size() * exp_b);
    }
    run_batch_reqs("rand_sorted_buf", fd_buf, false, true, make_split_reqs(sample_rand), 8, pool, slot_stride, sample_rand.size() * exp_b);

    printf("\n--- Realistic burst (28L x 8 random experts/L = 224 experts) ---\n");
    for (int qd : { 4, 8, 16 }) {
        run_batch_reqs("burst_unsorted", fd_dir, true, false, make_split_reqs(sample_burst), qd, pool, slot_stride, sample_burst.size() * exp_b);
        run_batch_reqs("burst_sorted_off", fd_dir, true, true, make_split_reqs(sample_burst), qd, pool, slot_stride, sample_burst.size() * exp_b);
    }
    run_batch_reqs("burst_sorted_buf", fd_buf, false, true, make_split_reqs(sample_burst), 8, pool, slot_stride, sample_burst.size() * exp_b);

    printf("\n--- Layer-grouped contiguous (12L x 16 adj experts = 192 experts) ---\n");
    run_batch_reqs("adj_split_odir_qd8", fd_dir, true, true, make_split_reqs(sample_adj), 8, pool, slot_stride, sample_adj.size() * exp_b);
    run_batch_reqs("adj_split_buf_qd8", fd_buf, false, true, make_split_reqs(sample_adj), 8, pool, slot_stride, sample_adj.size() * exp_b);
    run_batch_reqs("adj_coalesced_odir_qd8", fd_dir, true, true, make_coalesced_reqs(sample_adj, 0), 8, pool, slot_stride, sample_adj.size() * exp_b);
    run_batch_reqs("adj_coalesced_odir_qd16", fd_dir, true, true, make_coalesced_reqs(sample_adj, 0), 16, pool, slot_stride, sample_adj.size() * exp_b);

    // 4. Create a temporary 4K-aligned NSS-packed shard on real NVMe (same fs as GGUF)
    // to compare split-misaligned vs single-contiguous 4K-aligned O_DIRECT!
    const char * tmp_shard = argc > 2 ? argv[2] : "/home/zyxciss/bench/n10c_nss_probe.bin";
    const int n_nss = 192;
    int wfd = open(tmp_shard, O_CREAT | O_TRUNC | O_WRONLY, 0600);
    if (wfd >= 0) {
        std::vector<uint8_t> buf(exp_b);
        uint64_t xs = 0x9e3779b97f4a7c15ULL;
        auto fill_rand = [&](uint8_t * p, size_t n) {
            uint64_t * q = (uint64_t *) p;
            size_t m = n / 8;
            for (size_t i = 0; i < m; ++i) {
                xs ^= xs << 13; xs ^= xs >> 7; xs ^= xs << 17;
                q[i] = xs;
            }
        };
        for (int i = 0; i < n_nss; ++i) {
            fill_rand(buf.data(), exp_b);
            if (write(wfd, buf.data(), exp_b) != (ssize_t) exp_b) break;
        }
        fsync(wfd);
        posix_fadvise(wfd, 0, 0, POSIX_FADV_DONTNEED);
        close(wfd);
        int rfd_d = open(tmp_shard, O_RDONLY | O_DIRECT);
        int rfd_b = open(tmp_shard, O_RDONLY);
        std::vector<int> nidx(n_nss);
        for (int i = 0; i < n_nss; ++i) nidx[i] = i;
        std::shuffle(nidx.begin(), nidx.end(), rng);
        std::vector<read_req> nreqs_rand, nreqs_seq;
        for (int k : nidx) nreqs_rand.push_back({ (uint64_t) k * exp_b, exp_b, 0 });
        for (int k = 0; k < n_nss; ++k) nreqs_seq.push_back({ (uint64_t) k * exp_b, exp_b, 0 });
        printf("\n--- 4K-aligned NSS packed shard on NVMe (192 experts = 642 MB, 1 SQE/expert, 0 pad) ---\n");
        run_batch_reqs("nss_rand_odir_qd1", rfd_d, true, false, nreqs_rand, 1, pool, slot_stride, (uint64_t) n_nss * exp_b);
        run_batch_reqs("nss_rand_odir_qd4", rfd_d, true, false, nreqs_rand, 4, pool, slot_stride, (uint64_t) n_nss * exp_b);
        run_batch_reqs("nss_rand_odir_qd8", rfd_d, true, false, nreqs_rand, 8, pool, slot_stride, (uint64_t) n_nss * exp_b);
        run_batch_reqs("nss_sorted_odir_qd8", rfd_d, true, true, nreqs_rand, 8, pool, slot_stride, (uint64_t) n_nss * exp_b);
        run_batch_reqs("nss_seq_odir_qd1", rfd_d, true, false, nreqs_seq, 1, pool, slot_stride, (uint64_t) n_nss * exp_b);
        run_batch_reqs("nss_seq_odir_qd8", rfd_d, true, false, nreqs_seq, 8, pool, slot_stride, (uint64_t) n_nss * exp_b);
        run_batch_reqs("nss_seq_buf_qd8", rfd_b, false, false, nreqs_seq, 8, pool, slot_stride, (uint64_t) n_nss * exp_b);
        // Also test 2-SQE split vs 1-SQE packed on the SAME shard (isolates single-SQE + 4K align!)
        std::vector<read_req> nreqs_2sqe;
        for (int k : nidx) {
            nreqs_2sqe.push_back({ (uint64_t) k * exp_b, proj, 0 });
            nreqs_2sqe.push_back({ (uint64_t) k * exp_b + proj, proj, 0 });
        }
        run_batch_reqs("nss_rand_2sqe_odir_qd8", rfd_d, true, false, nreqs_2sqe, 8, pool, slot_stride, (uint64_t) n_nss * exp_b);
        close(rfd_d);
        close(rfd_b);
        unlink(tmp_shard);
    }

    close(fd_dir);
    close(fd_buf);
    free(pool);
    return 0;
}
