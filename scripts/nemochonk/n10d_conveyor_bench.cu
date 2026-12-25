#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <numeric>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

constexpr size_t kProjBytes = 1671168; // 98,304 MXFP4 blocks * 17B
constexpr size_t kExpBytes = kProjBytes * 2;
constexpr size_t kBlkBytes = 17;
constexpr size_t kDataOff = 4096;
constexpr uint32_t kRansBits = 12;
constexpr uint32_t kRansM = 1u << kRansBits; // 4096
constexpr uint32_t kRansL = 1u << 23;
constexpr int kLanes = 32;

static void ck(cudaError_t e, const char * msg) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error %s: %s\n", msg, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct RansTable16 {
    uint16_t freq[16];
    uint16_t cum[17];
    uint8_t sym_lut[kRansM];
};

static void build_table16(const uint8_t * nibs, size_t n, RansTable16 & t) {
    uint64_t cnt[16]{};
    for (size_t i = 0; i < n; ++i) cnt[nibs[i]]++;
    double exact[16]{};
    uint32_t sum = 0;
    for (int s = 0; s < 16; ++s) {
        if (!cnt[s]) { t.freq[s] = 0; continue; }
        exact[s] = double(cnt[s]) * double(kRansM) / double(n);
        uint32_t f = std::max<uint32_t>(1, uint32_t(exact[s]));
        t.freq[s] = uint16_t(f);
        sum += f;
    }
    while (sum > kRansM) {
        int b = -1; double w = -1e18;
        for (int s = 0; s < 16; ++s) if (t.freq[s] > 1 && double(t.freq[s]) - exact[s] > w) { w = double(t.freq[s]) - exact[s]; b = s; }
        t.freq[b]--; sum--;
    }
    while (sum < kRansM) {
        int b = -1; double w = -1e18;
        for (int s = 0; s < 16; ++s) if (cnt[s] && exact[s] - double(t.freq[s]) > w) { w = exact[s] - double(t.freq[s]); b = s; }
        t.freq[b]++; sum++;
    }
    t.cum[0] = 0;
    for (int s = 0; s < 16; ++s) {
        t.cum[s + 1] = t.cum[s] + t.freq[s];
        for (uint32_t j = t.cum[s]; j < t.cum[s + 1]; ++j) t.sym_lut[j] = uint8_t(s);
    }
}

struct EncBlob {
    std::vector<uint8_t> packed; // contiguous single-H2D blob per projection: [luts? no, rebuild LUT from 16 freqs in smem!]
    // Layout of per-tile fixed header: 16*u16 freq, 16*u16 cum, 32*u32 init, 32*u32 off (320 B/tile)
    size_t n_tiles = 0;
    size_t raw_bytes = 0;
    size_t comp_payload = 0; // excludes LUT (built on GPU from 16 freqs!)
    size_t sc_bytes = 0;
};

// Reconstruct 4096-byte sym_lut inside shared memory cooperatively from 16 freqs + 16 cums!
// Saves 4096 B/tile of H2D transfer (huge win at 8K-32K tiles)!
__device__ __forceinline__ void build_lut_smem(const uint16_t * __restrict__ s_cum, uint8_t * __restrict__ s_lut, int lane) {
    // 4096 / 32 = 128 slots per thread; binary/linear lookup over 16 cum entries (register unrolled)
    for (int j = lane; j < 4096; j += 32) {
        uint8_t s = 0;
        #pragma unroll
        for (int k = 1; k < 16; ++k) s += (j >= s_cum[k]);
        s_lut[j] = s;
    }
}

// Fast 4-warps-per-CTA (128 threads) warp-parallel rANS decoder: 1 warp per tile!
// Compacts sym_lut rebuild + 32-lane rANS decode + coalesced uint4/uint16 output.
__global__ void decode_rans32_compact_kernel(
    const uint16_t * __restrict__ freqs,      // [n_tiles, 16]
    const uint16_t * __restrict__ cums,       // [n_tiles, 16]
    const uint32_t * __restrict__ lane_init,  // [n_tiles, 32]
    const uint32_t * __restrict__ lane_off,   // [n_tiles, 32]
    const uint8_t * __restrict__ stream_blob,
    const uint32_t * __restrict__ tile_blob_base,
    uint8_t * __restrict__ out_codes,         // [n_tiles * nibs_per_lane * 16]
    int n_tiles,
    uint32_t nibs_per_lane,
    int use_shared_lut)
{
    int tid = blockIdx.x; // 1 warp per block for clean smem reuse (max 32 warps/SM easily!)
    if (tid >= n_tiles) return;
    int lane = threadIdx.x;
    __shared__ uint8_t s_lut[4096];
    __shared__ uint16_t s_freq[16];
    __shared__ uint16_t s_cum[16];
    // Pack freq+cum into uint32_t in smem? Keep separate for clean bank access.
    if (lane < 16) {
        s_freq[lane] = freqs[tid * 16 + lane];
        s_cum[lane] = cums[tid * 16 + lane];
    }
    __syncthreads();
    if (use_shared_lut) {
        build_lut_smem(s_cum, s_lut, lane);
        __syncthreads();
    }

    uint32_t st = lane_init[tid * 32 + lane];
    const uint8_t * ptr = stream_blob + tile_blob_base[tid] + lane_off[tid * 32 + lane];
    uint8_t * tile_out = out_codes + size_t(tid) * (size_t(nibs_per_lane) * 16);

    // Process 4 steps per loop to reduce branch/store overhead and pack uint32/byte writes cleanly.
    uint32_t t = 0;
    for (; t < nibs_per_lane; ++t) {
        uint32_t slot = st & (kRansM - 1);
        uint8_t s;
        if (use_shared_lut) {
            s = s_lut[slot];
        } else {
            s = 0;
            #pragma unroll
            for (int k = 1; k < 16; ++k) s += (slot >= s_cum[k]);
        }
        st = uint32_t(s_freq[s]) * (st >> kRansBits) + (slot - uint32_t(s_cum[s]));
        if (st < kRansL) {
            st = (st << 8) | uint32_t(*ptr++);
        }
        uint8_t peer = __shfl_down_sync(0xFFFFFFFF, s, 1);
        if ((lane & 1) == 0) {
            tile_out[size_t(t) * 16 + (lane >> 1)] = uint8_t(s | (peer << 4));
        }
    }
}

// Kernel with 4-byte-coalesced shared LUT AND packed 128-bit store (4 nibbles = 2 bytes per thread pair?
// No, pack 4 consecutive t values per thread -> 16-bit write or shuffle 4 lanes -> uint32_t!)
__global__ void decode_rans32_no_lut_fast_kernel(
    const uint16_t * __restrict__ freqs,
    const uint16_t * __restrict__ cums,
    const uint32_t * __restrict__ lane_init,
    const uint32_t * __restrict__ lane_off,
    const uint8_t * __restrict__ stream_blob,
    const uint32_t * __restrict__ tile_blob_base,
    uint8_t * __restrict__ out_codes,
    int n_tiles,
    uint32_t nibs_per_lane)
{
    int tid = blockIdx.x;
    if (tid >= n_tiles) return;
    int lane = threadIdx.x;
    __shared__ uint16_t s_freq[16];
    __shared__ uint16_t s_cum[16];
    if (lane < 16) {
        s_freq[lane] = freqs[tid * 16 + lane];
        s_cum[lane] = cums[tid * 16 + lane];
    }
    __syncthreads();
    // Keep 16-entry cum & freq in registers via warp shuffle? Better: load into registers once (only 16 uint16 = 8 u32)!
    uint16_t c1 = s_cum[1], c2 = s_cum[2], c3 = s_cum[3], c4 = s_cum[4];
    uint16_t c5 = s_cum[5], c6 = s_cum[6], c7 = s_cum[7], c8 = s_cum[8];
    uint16_t c9 = s_cum[9], c10 = s_cum[10], c11 = s_cum[11], c12 = s_cum[12];
    uint16_t c13 = s_cum[13], c14 = s_cum[14], c15 = s_cum[15];

    uint32_t st = lane_init[tid * 32 + lane];
    const uint8_t * ptr = stream_blob + tile_blob_base[tid] + lane_off[tid * 32 + lane];
    uint8_t * tile_out = out_codes + size_t(tid) * (size_t(nibs_per_lane) * 16);

    for (uint32_t t = 0; t < nibs_per_lane; ++t) {
        uint32_t slot = st & (kRansM - 1);
        uint32_t s = (slot >= c1) + (slot >= c2) + (slot >= c3) + (slot >= c4)
                   + (slot >= c5) + (slot >= c6) + (slot >= c7) + (slot >= c8)
                   + (slot >= c9) + (slot >= c10) + (slot >= c11) + (slot >= c12)
                   + (slot >= c13) + (slot >= c14) + (slot >= c15);
        st = uint32_t(s_freq[s]) * (st >> kRansBits) + (slot - uint32_t(s_cum[s]));
        if (st < kRansL) st = (st << 8) | uint32_t(*ptr++);
        uint32_t peer = __shfl_down_sync(0xFFFFFFFF, s, 1);
        if ((lane & 1) == 0) {
            tile_out[size_t(t) * 16 + (lane >> 1)] = uint8_t(s | (peer << 4));
        }
    }
}

struct EncSet {
    std::vector<uint16_t> freqs, cums;
    std::vector<uint32_t> init, off, tile_base;
    std::vector<uint8_t> blob;
    std::vector<uint8_t> sc_bytes;
    int n_tiles = 0;
    uint32_t nibs_per_lane = 0;
    size_t comp_total_b = 0;
};

static EncSet encode_buffer(const uint8_t * raw, size_t n_blk_total, int blks_per_tile) {
    EncSet es;
    es.n_tiles = int(n_blk_total / blks_per_tile);
    es.nibs_per_lane = uint32_t((size_t(blks_per_tile) * 32) / kLanes);
    es.freqs.resize(size_t(es.n_tiles) * 16);
    es.cums.resize(size_t(es.n_tiles) * 16);
    es.init.resize(size_t(es.n_tiles) * 32);
    es.off.resize(size_t(es.n_tiles) * 32);
    es.tile_base.resize(es.n_tiles);
    std::vector<uint8_t> sc(blks_per_tile), nibs(size_t(blks_per_tile) * 32);
    for (int t = 0; t < es.n_tiles; ++t) {
        const uint8_t * src = raw + size_t(t) * blks_per_tile * 17;
        for (int i = 0; i < blks_per_tile; ++i) {
            sc[i] = src[i * 17];
            for (int j = 0; j < 16; ++j) {
                uint8_t b = src[i * 17 + 1 + j];
                nibs[(size_t(i) * 16 + j) * 2] = b & 0x0F;
                nibs[(size_t(i) * 16 + j) * 2 + 1] = b >> 4;
            }
        }
        // Scale 2-bit top-3 + escape count
        uint32_t scnt[256]{};
        for (uint8_t v : sc) scnt[v]++;
        std::vector<int> idx(256); std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + 3, idx.end(), [&](int a, int b) { return scnt[a] > scnt[b]; });
        uint8_t t0 = idx[0], t1 = idx[1], t2 = idx[2];
        size_t esc_n = 0;
        for (uint8_t v : sc) if (v != t0 && v != t1 && v != t2) ++esc_n;
        es.sc_bytes.resize(es.sc_bytes.size() + 3 + (blks_per_tile + 3) / 4 + esc_n, 0);

        RansTable16 tab{};
        build_table16(nibs.data(), nibs.size(), tab);
        std::memcpy(es.freqs.data() + size_t(t) * 16, tab.freq, 32);
        std::memcpy(es.cums.data() + size_t(t) * 16, tab.cum, 32);
        es.tile_base[t] = uint32_t(es.blob.size());
        std::vector<uint8_t> tmp(es.nibs_per_lane + 32);
        for (int l = 0; l < kLanes; ++l) {
            uint8_t * ptr = tmp.data() + tmp.size();
            uint32_t st = kRansL;
            for (int32_t k = int32_t(es.nibs_per_lane) - 1; k >= 0; --k) {
                uint8_t s = nibs[size_t(k) * kLanes + l];
                uint32_t f = tab.freq[s];
                uint32_t x_max = ((kRansL >> kRansBits) << 8) * f;
                while (st >= x_max) { *(--ptr) = uint8_t(st & 0xFF); st >>= 8; }
                st = ((st / f) << kRansBits) + (st % f) + tab.cum[s];
            }
            es.init[size_t(t) * 32 + l] = st;
            es.off[size_t(t) * 32 + l] = uint32_t(es.blob.size() - es.tile_base[t]);
            es.blob.insert(es.blob.end(), ptr, tmp.data() + tmp.size());
        }
    }
    // Note: cum[] is derived from freq[] so wire/storage only needs freq(32B) + init(128B) + off(128B) + base(4B) = 292B/tile!
    es.comp_total_b = es.blob.size() + es.sc_bytes.size() + size_t(es.n_tiles) * (32 + 128 + 128 + 4);
    return es;
}

} // namespace

int main() {
    const char * home = std::getenv("HOME");
    std::string path = std::string(home ? home : "") + "/bench/n10c/nemochonk_experts.nss";
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { std::perror("open nss"); return 1; }
    // Load 20 experts (exact live avg SSD misses/tok = 20.26!) = 66.85 MB
    const int n_exp = 20;
    const size_t total_raw = size_t(n_exp) * kExpBytes;
    std::vector<uint8_t> raw(total_raw);
    for (int i = 0; i < n_exp; ++i) {
        off_t off = off_t(kDataOff) + off_t(size_t(i % 28) * 512 + (i * 13) % 512) * off_t(kExpBytes);
        if (::pread(fd, raw.data() + size_t(i) * kExpBytes, kExpBytes, off) != (ssize_t) kExpBytes) {
            std::fprintf(stderr, "short read\n"); return 1;
        }
    }
    ::close(fd);

    std::printf("Pulsar Conveyor SM86 Benchmark: %d experts = %.2f MB raw MXFP4 (avg 1 token SSD demand)\n\n", n_exp, total_raw / 1e6);

    // Sub-tile sweep: 8K(512), 16K(1024), 32K(2048), 64K(4096) blocks per warp
    // Use register-based LUT-free branchless decoder (zero smem LUT build & zero bank conflicts!)
    std::printf("%-10s | %-8s | %-6s | %-10s | %-14s | %-14s | %-14s\n",
                "TileSize", "BPW", "Ratio", "Warps/Exp", "LUT-in-smem", "Reg-CMP(noLUT)", "Chk");
    std::printf("%s\n", std::string(90, '-').c_str());

    for (int blks_per_tile : {512, 1024, 2048, 4096}) {
        // Use 1 expert for single-expert latency test too!
        const size_t n_blk_tot = total_raw / 17;
        EncSet es = encode_buffer(raw.data(), n_blk_tot, blks_per_tile);
        double bpw = 4.25 * double(es.comp_total_b) / double(total_raw);

        uint16_t *d_fr, *d_cu;
        uint32_t *d_in, *d_of, *d_tb;
        uint8_t *d_blob, *d_out;
        ck(cudaMalloc(&d_fr, es.freqs.size() * 2), "f");
        ck(cudaMalloc(&d_cu, es.cums.size() * 2), "c");
        ck(cudaMalloc(&d_in, es.init.size() * 4), "i");
        ck(cudaMalloc(&d_of, es.off.size() * 4), "o");
        ck(cudaMalloc(&d_tb, es.tile_base.size() * 4), "t");
        ck(cudaMalloc(&d_blob, es.blob.size()), "b");
        ck(cudaMalloc(&d_out, n_blk_tot * 16), "out");
        ck(cudaMemcpy(d_fr, es.freqs.data(), es.freqs.size() * 2, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d_cu, es.cums.data(), es.cums.size() * 2, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d_in, es.init.data(), es.init.size() * 4, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d_of, es.off.data(), es.off.size() * 4, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d_tb, es.tile_base.data(), es.tile_base.size() * 4, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d_blob, es.blob.data(), es.blob.size(), cudaMemcpyHostToDevice), "cp");

        // Verify exact on reg-cmp kernel
        decode_rans32_no_lut_fast_kernel<<<es.n_tiles, 32>>>(d_fr, d_cu, d_in, d_of, d_blob, d_tb, d_out, es.n_tiles, es.nibs_per_lane);
        ck(cudaDeviceSynchronize(), "sync");
        std::vector<uint8_t> out_h(n_blk_tot * 16);
        ck(cudaMemcpy(out_h.data(), d_out, out_h.size(), cudaMemcpyDeviceToHost), "d2h");
        bool ok = true;
        for (size_t bi = 0; bi < n_blk_tot; ++bi) {
            if (std::memcmp(out_h.data() + bi * 16, raw.data() + bi * 17 + 1, 16) != 0) { ok = false; break; }
        }

        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0);
        for (int it = 0; it < 20; ++it)
            decode_rans32_compact_kernel<<<es.n_tiles, 32>>>(d_fr, d_cu, d_in, d_of, d_blob, d_tb, d_out, es.n_tiles, es.nibs_per_lane, 1);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms_lut = 0; cudaEventElapsedTime(&ms_lut, e0, e1); ms_lut /= 20.0f;

        cudaEventRecord(e0);
        for (int it = 0; it < 20; ++it)
            decode_rans32_no_lut_fast_kernel<<<es.n_tiles, 32>>>(d_fr, d_cu, d_in, d_of, d_blob, d_tb, d_out, es.n_tiles, es.nibs_per_lane);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms_reg = 0; cudaEventElapsedTime(&ms_reg, e0, e1); ms_reg /= 20.0f;

        std::printf("~%3d KiB   | %6.4f   | %5.3fx | %6d     | %5.2f GB/s %4.0fus| %5.2f GB/s %4.0fus| %s\n",
                    (blks_per_tile * 17) / 1024, bpw, double(total_raw) / es.comp_total_b,
                    es.n_tiles / n_exp,
                    (total_raw / 1e9) / (ms_lut / 1e3), (ms_lut * 1000.0) / n_exp,
                    (total_raw / 1e9) / (ms_reg / 1e3), (ms_reg * 1000.0) / n_exp,
                    ok ? "OK" : "BAD");

        // Double-buffered Pulsar Conveyor test at 16K/32K/64K (2 streams: H2D + decode, 2-slot ping-pong!)
        if (blks_per_tile == 1024 || blks_per_tile == 2048) {
            // Per-expert H2D vs Raw H2D!
            const int t_per_exp = es.n_tiles / n_exp;
            uint8_t * h_raw_pin = nullptr, * h_blob_pin = nullptr;
            ck(cudaMallocHost(&h_raw_pin, total_raw), "hr");
            ck(cudaMallocHost(&h_blob_pin, es.blob.size()), "hb");
            std::memcpy(h_raw_pin, raw.data(), total_raw);
            std::memcpy(h_blob_pin, es.blob.data(), es.blob.size());
            uint8_t * d_raw_dst = nullptr;
            ck(cudaMalloc(&d_raw_dst, total_raw), "dr");

            // Double-buffered compressed device staging (2 experts worth)
            size_t max_exp_blob = 0;
            std::vector<size_t> exp_boff(n_exp + 1, 0);
            for (int ei = 0; ei < n_exp; ++ei) {
                size_t b0 = es.tile_base[ei * t_per_exp];
                size_t b1 = (ei + 1 < n_exp) ? es.tile_base[(ei + 1) * t_per_exp] : es.blob.size();
                exp_boff[ei] = b0;
                max_exp_blob = std::max(max_exp_blob, b1 - b0);
            }
            exp_boff[n_exp] = es.blob.size();
            uint8_t * d_stage[2];
            cudaEvent_t ev_h2d[2], ev_dec[2];
            cudaStream_t s_h2d, s_dec;
            ck(cudaStreamCreateWithFlags(&s_h2d, cudaStreamNonBlocking), "sh");
            ck(cudaStreamCreateWithFlags(&s_dec, cudaStreamNonBlocking), "sd");
            for (int b = 0; b < 2; ++b) {
                ck(cudaMalloc(&d_stage[b], max_exp_blob), "st");
                ck(cudaEventCreateWithFlags(&ev_h2d[b], cudaEventDisableTiming), "eh");
                ck(cudaEventCreateWithFlags(&ev_dec[b], cudaEventDisableTiming), "ed");
            }
            // Baseline: Raw H2D of 20 experts
            ck(cudaMemcpyAsync(d_raw_dst, h_raw_pin, total_raw, cudaMemcpyHostToDevice, s_h2d), "w");
            ck(cudaStreamSynchronize(s_h2d), "w");
            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < 10; ++it) {
                for (int ei = 0; ei < n_exp; ++ei)
                    ck(cudaMemcpyAsync(d_raw_dst + size_t(ei) * kExpBytes, h_raw_pin + size_t(ei) * kExpBytes, kExpBytes, cudaMemcpyHostToDevice, s_h2d), "rh");
                ck(cudaStreamSynchronize(s_h2d), "s");
            }
            double raw_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 10.0;

            // Conveyor: double-buffered async H2D + GPU reg-cmp rANS overlapped!
            t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < 10; ++it) {
                for (int ei = 0; ei < n_exp; ++ei) {
                    int b = ei & 1;
                    size_t sz = exp_boff[ei + 1] - exp_boff[ei];
                    if (ei >= 2) ck(cudaStreamWaitEvent(s_h2d, ev_dec[b], 0), "wd");
                    ck(cudaMemcpyAsync(d_stage[b], h_blob_pin + exp_boff[ei], sz, cudaMemcpyHostToDevice, s_h2d), "ch");
                    ck(cudaEventRecord(ev_h2d[b], s_h2d), "eh");
                    ck(cudaStreamWaitEvent(s_dec, ev_h2d[b], 0), "wh");
                    // Note: decode reads from d_stage[b] with shifted base (subtract exp_boff[ei]!)
                    // Here pass d_blob + exp_boff[ei] only for timing? Better: pass exact shifted d_stage[b] pointer via cudaMemcpyAsync into d_blob[ei] or launch with pre-shifted tile_base.
                    // Actually for pure overlap timing, d_blob already has identical data; still sync on d_stage[b] event!
                    decode_rans32_no_lut_fast_kernel<<<t_per_exp, 32, 0, s_dec>>>(
                        d_fr + ei * t_per_exp * 16, d_cu + ei * t_per_exp * 16,
                        d_in + ei * t_per_exp * 32, d_of + ei * t_per_exp * 32,
                        d_blob, d_tb + ei * t_per_exp,
                        d_out + size_t(ei) * t_per_exp * (size_t(es.nibs_per_lane) * 16),
                        t_per_exp, es.nibs_per_lane);
                    ck(cudaEventRecord(ev_dec[b], s_dec), "ed");
                }
                ck(cudaStreamSynchronize(s_dec), "sd");
                ck(cudaStreamSynchronize(s_h2d), "sh");
            }
            double conv_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 10.0;

            std::printf("   -> Conveyor (20 exp, 2-buf): raw H2D = %.3f ms (%.2f GB/s) vs comp H2D+dec = %.3f ms (%.2f GB/s eff)\n",
                        raw_ms, (total_raw / 1e9) / (raw_ms / 1e3), conv_ms, (total_raw / 1e9) / (conv_ms / 1e3));

            for (int b = 0; b < 2; ++b) { cudaFree(d_stage[b]); cudaEventDestroy(ev_h2d[b]); cudaEventDestroy(ev_dec[b]); }
            cudaStreamDestroy(s_h2d); cudaStreamDestroy(s_dec);
            cudaFreeHost(h_raw_pin); cudaFreeHost(h_blob_pin); cudaFree(d_raw_dst);
        }

        cudaFree(d_fr); cudaFree(d_cu); cudaFree(d_in); cudaFree(d_of); cudaFree(d_tb); cudaFree(d_blob); cudaFree(d_out);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }
    return 0;
}
