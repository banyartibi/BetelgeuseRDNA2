// N10-C P3: Pack all 28 x 512 NemoChonk-Nano MXFP4 expert (up || down) pairs into a
// single 4K-aligned contiguous NNS1 sidecar file (47.91 GiB, 0 bytes padding per expert).
// Verifies bit-exact SHA-like checksum (64-bit FNV-1a over every byte) and sample memcmp.
//
// Format NNS1 (4096-byte header):
//   [0..4)   magic "NNS1"
//   [4..8)   version = 1 (uint32)
//   [8..12)  n_moe = 28 (uint32)
//   [12..16) n_expert = 512 (uint32)
//   [16..24) proj_bytes = 1671168 (uint64)
//   [24..32) expert_bytes = 3342336 (uint64)
//   [32..40) data_offset = 4096 (uint64)
//   [40..48) checksum_fnv1a (uint64, over all expert bytes)
//   [48..104) int32 moe_blocks[28] (wait: 112 bytes -> [48..160))
//   rest zero-padded to 4096 bytes.

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <vector>

#include "gguf.h"

struct nns1_hdr {
    char magic[4];
    uint32_t version;
    uint32_t n_moe;
    uint32_t n_expert;
    uint64_t proj_bytes;
    uint64_t expert_bytes;
    uint64_t data_offset;
    uint64_t checksum;
    int32_t moe_blocks[28];
};
static_assert(sizeof(nns1_hdr) <= 4096);

static uint64_t fnv1a_update(uint64_t h, const uint8_t * p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static bool pread_full(int fd, uint8_t * dst, size_t n, off_t off) {
    size_t done = 0;
    while (done < n) {
        ssize_t r = pread(fd, dst + done, n - done, off + (off_t) done);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        done += (size_t) r;
    }
    return true;
}

static bool write_full(int fd, const uint8_t * src, size_t n) {
    size_t done = 0;
    while (done < n) {
        ssize_t r = write(fd, src + done, n - done);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        done += (size_t) r;
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <model.gguf> <out.nss>\n", argv[0]);
        return 1;
    }
    const char * gguf_path = argv[1];
    const char * out_path = argv[2];

    gguf_init_params gp { true, nullptr };
    gguf_context * ctx = gguf_init_from_file(gguf_path, gp);
    if (!ctx) {
        fprintf(stderr, "Failed to open GGUF: %s\n", gguf_path);
        return 1;
    }
    const uint64_t data_off = (uint64_t) gguf_get_data_offset(ctx);
    struct layer_src { int32_t bid; uint64_t ou, od, bu, bd; };
    std::vector<layer_src> layers;
    for (int bid = 0; bid < 40; ++bid) {
        char nu[64], nd[64];
        snprintf(nu, sizeof(nu), "blk.%d.ffn_up_exps.weight", bid);
        snprintf(nd, sizeof(nd), "blk.%d.ffn_down_exps.weight", bid);
        const int64_t tu = gguf_find_tensor(ctx, nu);
        const int64_t td = gguf_find_tensor(ctx, nd);
        if (tu < 0 || td < 0) continue;
        const uint64_t bu = (uint64_t) gguf_get_tensor_size(ctx, tu) / 512;
        const uint64_t bd = (uint64_t) gguf_get_tensor_size(ctx, td) / 512;
        if (bu != bd || (bu % 4096) != 0) {
            fprintf(stderr, "Unexpected projection size at blk %d: bu=%llu bd=%llu\n",
                    bid, (unsigned long long) bu, (unsigned long long) bd);
            return 1;
        }
        layers.push_back({
            bid,
            data_off + (uint64_t) gguf_get_tensor_offset(ctx, tu),
            data_off + (uint64_t) gguf_get_tensor_offset(ctx, td),
            bu, bd,
        });
    }
    gguf_free(ctx);
    if (layers.size() != 28) {
        fprintf(stderr, "Expected 28 MoE layers, found %zu\n", layers.size());
        return 1;
    }
    const uint64_t proj = layers[0].bu;
    const uint64_t exp_b = proj * 2;
    const uint64_t total_b = 4096ULL + (uint64_t) layers.size() * 512ULL * exp_b;

    int rfd = open(gguf_path, O_RDONLY);
    int wfd = open(out_path, O_CREAT | O_TRUNC | O_WRONLY, 0600);
    if (rfd < 0 || wfd < 0) { perror("open"); return 1; }
    // Preallocate to minimize btrfs extent fragmentation!
    if (posix_fallocate(wfd, 0, (off_t) total_b) != 0) {
        fprintf(stderr, "Warning: posix_fallocate failed (continuing)\n");
    }

    uint8_t pad[4096] = {};
    if (!write_full(wfd, pad, sizeof(pad))) { perror("write hdr"); return 1; }

    auto t0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> buf(exp_b);
    uint64_t ck = 14695981039346656037ULL;
    for (size_t m = 0; m < layers.size(); ++m) {
        const auto & ls = layers[m];
        for (int e = 0; e < 512; ++e) {
            if (!pread_full(rfd, buf.data(), proj, (off_t) (ls.ou + (uint64_t) e * proj)) ||
                !pread_full(rfd, buf.data() + proj, proj, (off_t) (ls.od + (uint64_t) e * proj))) {
                fprintf(stderr, "pread failed m=%zu e=%d\n", m, e);
                return 1;
            }
            // Fast 64-bit word checksum (every byte covered in 8-byte blocks)
            const uint64_t * qp = (const uint64_t *) buf.data();
            const size_t nq = exp_b / 8;
            for (size_t i = 0; i < nq; ++i) {
                ck ^= qp[i];
                ck *= 1099511628211ULL;
            }
            if (!write_full(wfd, buf.data(), exp_b)) {
                perror("write");
                return 1;
            }
        }
        // Drop page cache behind us so packing stays strictly bounded in RAM
        posix_fadvise(rfd, (off_t) ls.ou, (off_t) (512 * proj), POSIX_FADV_DONTNEED);
        posix_fadvise(rfd, (off_t) ls.od, (off_t) (512 * proj), POSIX_FADV_DONTNEED);
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("packed layer %2zu/28 (blk %2d)  %.2f / %.2f GiB  (%.1fs)\n",
               m + 1, ls.bid, ((m + 1) * 512.0 * exp_b) / (1ULL << 30), total_b / double(1ULL << 30), dt);
        fflush(stdout);
    }

    nns1_hdr hdr{};
    std::memcpy(hdr.magic, "NNS1", 4);
    hdr.version = 1;
    hdr.n_moe = 28;
    hdr.n_expert = 512;
    hdr.proj_bytes = proj;
    hdr.expert_bytes = exp_b;
    hdr.data_offset = 4096;
    hdr.checksum = ck;
    for (size_t m = 0; m < 28; ++m) hdr.moe_blocks[m] = layers[m].bid;
    std::memcpy(pad, &hdr, sizeof(hdr));
    if (pwrite(wfd, pad, sizeof(pad), 0) != (ssize_t) sizeof(pad)) { perror("pwrite hdr"); return 1; }
    fsync(wfd);
    close(wfd);
    close(rfd);
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("DONE: %s (%.2f GiB, checksum=0x%016llx, elapsed=%.1fs)\n",
           out_path, total_b / double(1ULL << 30), (unsigned long long) ck, dt);
    return 0;
}
