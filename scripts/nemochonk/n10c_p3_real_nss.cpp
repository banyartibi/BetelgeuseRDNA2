// N10-C P3b: Back-to-back comparison of real GGUF vs 4K-aligned NSS packed shard
// on the exact same 512 real experts (layer 0 = blk 3, 1.71 GB MXFP4) with bit-exact check.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <liburing.h>
#include <algorithm>
#include <chrono>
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

static uint64_t now_ns() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
static uint64_t proc_rb() {
    std::ifstream f("/proc/self/io"); std::string k; uint64_t v = 0;
    while (f >> k >> v) if (k == "read_bytes:") return v;
    return 0;
}
struct req { uint64_t off, len; };

static void bench(const char * lbl, int fd, bool direct, std::vector<req> reqs, int qd, uint8_t * pool, size_t stride, uint64_t log_b) {
    io_uring ring{};
    io_uring_queue_init((unsigned) std::max(8, qd), &ring, 0);
    std::vector<int> fq; for (int i = qd - 1; i >= 0; --i) fq.push_back(i);
    uint64_t io0 = proc_rb(), t0 = now_ns();
    size_t issued = 0, done = 0; uint64_t errs = 0;
    while (done < reqs.size()) {
        int sub = 0;
        while (!fq.empty() && issued < reqs.size()) {
            int s = fq.back(); fq.pop_back();
            const auto & r = reqs[issued++];
            uint64_t a0 = direct ? (r.off & ~4095ULL) : r.off;
            uint64_t al = direct ? (((r.off + r.len + 4095ULL) & ~4095ULL) - a0) : r.len;
            auto * sqe = io_uring_get_sqe(&ring);
            io_uring_prep_read(sqe, fd, pool + (size_t) s * stride, (unsigned) al, a0);
            io_uring_sqe_set_data64(sqe, (uint64_t) s);
            ++sub;
        }
        if (sub) io_uring_submit(&ring);
        io_uring_cqe * cqe = nullptr;
        if (io_uring_wait_cqe(&ring, &cqe) == 0) {
            unsigned h = 0, c = 0;
            io_uring_for_each_cqe(&ring, h, cqe) {
                if (cqe->res < 0) ++errs;
                fq.push_back((int) io_uring_cqe_get_data64(cqe));
                ++done; ++c;
            }
            io_uring_cq_advance(&ring, c);
        }
    }
    double dt = (now_ns() - t0) / 1e9;
    uint64_t pb = proc_rb() - io0;
    io_uring_queue_exit(&ring);
    printf("  %-30s qd=%2d dt=%.4fs log=%.3f GB/s phys=%.3f GB/s amp=%.4f err=%llu\n",
           lbl, qd, dt, log_b / dt / 1e9, pb / dt / 1e9, (double) pb / log_b, (unsigned long long) errs);
}

int main(int argc, char ** argv) {
    const char * gguf = argc > 1 ? argv[1] : "/home/zyxciss/Models/NemoChonk-Nano-95B-A7B.gguf";
    const char * shard = argc > 2 ? argv[2] : "/home/zyxciss/bench/n10c_real_nss_L0.bin";
    gguf_init_params gp { true, nullptr };
    gguf_context * ctx = gguf_init_from_file(gguf, gp);
    uint64_t doff = (uint64_t) gguf_get_data_offset(ctx);
    int64_t tu = gguf_find_tensor(ctx, "blk.3.ffn_up_exps.weight");
    int64_t td = gguf_find_tensor(ctx, "blk.3.ffn_down_exps.weight");
    uint64_t bu = (uint64_t) gguf_get_tensor_size(ctx, tu) / 512;
    uint64_t bd = (uint64_t) gguf_get_tensor_size(ctx, td) / 512;
    uint64_t ou = doff + (uint64_t) gguf_get_tensor_offset(ctx, tu);
    uint64_t od = doff + (uint64_t) gguf_get_tensor_offset(ctx, td);
    gguf_free(ctx);

    uint64_t eb = bu + bd;
    int rfd = open(gguf, O_RDONLY);
    int wfd = open(shard, O_CREAT | O_TRUNC | O_WRONLY, 0600);
    std::vector<uint8_t> tmp(eb);
    // Write 1024MB? All 512 experts = 1.71 GB!
    const int n_exp = 512;
    for (int e = 0; e < n_exp; ++e) {
        if (pread(rfd, tmp.data(), bu, ou + e * bu) != (ssize_t) bu) return 1;
        if (pread(rfd, tmp.data() + bu, bd, od + e * bd) != (ssize_t) bd) return 1;
        if (write(wfd, tmp.data(), eb) != (ssize_t) eb) return 1;
    }
    fsync(wfd);
    close(wfd);
    close(rfd);
    printf("Packed blk.3 (%d real experts, %.2f GB) -> %s\n", n_exp, n_exp * eb / 1e9, shard);

    // Cold read test via O_DIRECT (bypass page cache completely)
    size_t stride = ((eb + 8192 + 4095) / 4096) * 4096;
    uint8_t * pool = nullptr;
    if (posix_memalign((void **) &pool, 4096, stride * 16) != 0) return 1;
    std::mt19937 rng(42);
    std::vector<int> idx(n_exp);
    for (int i = 0; i < n_exp; ++i) idx[i] = i;
    std::shuffle(idx.begin(), idx.end(), rng);
    idx.resize(256);

    int gfd = open(gguf, O_RDONLY | O_DIRECT);
    int sfd = open(shard, O_RDONLY | O_DIRECT);
    std::vector<req> g_rand, s_rand, s_rand_2sqe, s_seq;
    for (int e : idx) {
        g_rand.push_back({ ou + e * bu, bu });
        g_rand.push_back({ od + e * bd, bd });
        s_rand.push_back({ (uint64_t) e * eb, eb });
        s_rand_2sqe.push_back({ (uint64_t) e * eb, bu });
        s_rand_2sqe.push_back({ (uint64_t) e * eb + bu, bd });
    }
    auto s_sorted = s_rand;
    std::sort(s_sorted.begin(), s_sorted.end(), [](const req & a, const req & b){ return a.off < b.off; });
    for (int i = 0; i < 256; ++i) s_seq.push_back({ (uint64_t) i * eb, eb });

    uint64_t log_b = 256 * eb;
    printf("\n=== Real blk.3 MXFP4 experts (256 random experts = %.2f MB, O_DIRECT) ===\n", log_b / 1e6);
    bench("gguf_split_misalign_qd4", gfd, true, g_rand, 4, pool, stride, log_b);
    bench("gguf_split_misalign_qd8", gfd, true, g_rand, 8, pool, stride, log_b);
    bench("nss_packed_1sqe_qd4", sfd, true, s_rand, 4, pool, stride, log_b);
    bench("nss_packed_1sqe_qd8", sfd, true, s_rand, 8, pool, stride, log_b);
    bench("nss_packed_2sqe_qd8", sfd, true, s_rand_2sqe, 8, pool, stride, log_b);
    bench("nss_packed_sorted_qd8", sfd, true, s_sorted, 8, pool, stride, log_b);
    bench("nss_packed_seq_qd8", sfd, true, s_seq, 8, pool, stride, log_b);

    // Quick bit-exact verification on 8 random experts
    std::vector<uint8_t> b1(eb), b2(eb);
    int gr = open(gguf, O_RDONLY), sr = open(shard, O_RDONLY);
    int bad = 0;
    for (int i = 0; i < 8; ++i) {
        int e = idx[i];
        pread(gr, b1.data(), bu, ou + e * bu);
        pread(gr, b1.data() + bu, bd, od + e * bd);
        pread(sr, b2.data(), eb, (uint64_t) e * eb);
        if (std::memcmp(b1.data(), b2.data(), eb) != 0) ++bad;
    }
    printf("Bit-exact check (8 random experts): bad=%d\n", bad);
    close(gr); close(sr); close(gfd); close(sfd);
    free(pool);
    // Keep shard temporarily? Remove right after checking filefrag in caller.
    return bad ? 1 : 0;
}
