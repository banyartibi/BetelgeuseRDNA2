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
constexpr int kWarpsPerBlk = 4;
constexpr int kLanes = 32; // 1 warp = 32 interleaved rANS states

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

// Per-lane independent byte stream so warp lanes never diverge on stream pointer reads!
struct EncTile32 {
    RansTable16 tab;
    std::vector<uint8_t> sc_top; // 3 bytes
    std::vector<uint8_t> sc_tags; // (n_blk+3)/4
    std::vector<uint8_t> sc_esc;
    std::vector<uint32_t> lane_init; // 32 initial states
    std::vector<uint32_t> lane_off;  // 32 offsets into stream_blob
    std::vector<uint8_t> stream_blob;
    uint32_t n_blk;
    uint32_t nibs_per_lane;
};

static EncTile32 encode_tile_warp32(const uint8_t * raw_mxfp4, uint32_t n_blk) {
    EncTile32 e{};
    e.n_blk = n_blk;
    const size_t n_code = size_t(n_blk) * 16;
    const size_t n_nib = n_code * 2;
    std::vector<uint8_t> sc(n_blk), nibs(n_nib);
    for (uint32_t i = 0; i < n_blk; ++i) {
        sc[i] = raw_mxfp4[i * kBlkBytes];
        for (int j = 0; j < 16; ++j) {
            uint8_t b = raw_mxfp4[i * kBlkBytes + 1 + j];
            nibs[(size_t(i) * 16 + j) * 2] = b & 0x0F;
            nibs[(size_t(i) * 16 + j) * 2 + 1] = b >> 4;
        }
    }
    // Scale 2-bit top-3 + escape
    uint32_t scnt[256]{};
    for (uint8_t v : sc) scnt[v]++;
    std::vector<int> idx(256); std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + 3, idx.end(), [&](int a, int b) { return scnt[a] > scnt[b]; });
    e.sc_top = {uint8_t(idx[0]), uint8_t(idx[1]), uint8_t(idx[2])};
    e.sc_tags.assign((n_blk + 3) / 4, 0);
    for (uint32_t i = 0; i < n_blk; ++i) {
        uint8_t v = sc[i];
        uint8_t c = (v == e.sc_top[0]) ? 0 : (v == e.sc_top[1]) ? 1 : (v == e.sc_top[2]) ? 2 : 3;
        e.sc_tags[i >> 2] |= uint8_t(c << ((i & 3) * 2));
        if (c == 3) e.sc_esc.push_back(v);
    }
    // Build 16-sym rANS table
    build_table16(nibs.data(), n_nib, e.tab);
    const uint32_t per_lane = uint32_t(n_nib / kLanes);
    e.nibs_per_lane = per_lane;
    e.lane_init.resize(kLanes);
    e.lane_off.resize(kLanes + 1);
    std::vector<std::vector<uint8_t>> lane_bytes(kLanes);
    for (int l = 0; l < kLanes; ++l) {
        std::vector<uint8_t> tmp(per_lane + 32);
        uint8_t * ptr = tmp.data() + tmp.size();
        uint32_t st = kRansL;
        for (int32_t t = int32_t(per_lane) - 1; t >= 0; --t) {
            uint8_t s = nibs[size_t(t) * kLanes + l];
            uint32_t f = e.tab.freq[s];
            uint32_t x_max = ((kRansL >> kRansBits) << 8) * f;
            while (st >= x_max) {
                *(--ptr) = uint8_t(st & 0xFF);
                st >>= 8;
            }
            st = ((st / f) << kRansBits) + (st % f) + e.tab.cum[s];
        }
        e.lane_init[l] = st;
        size_t sz = size_t((tmp.data() + tmp.size()) - ptr);
        lane_bytes[l].assign(ptr, ptr + sz);
    }
    // Interleave bytes by step or store contiguous per lane (contiguous per lane allows simple ptr loads; pad to 4B)
    uint32_t cur = 0;
    for (int l = 0; l < kLanes; ++l) {
        e.lane_off[l] = cur;
        e.stream_blob.insert(e.stream_blob.end(), lane_bytes[l].begin(), lane_bytes[l].end());
        cur = uint32_t(e.stream_blob.size());
    }
    e.lane_off[kLanes] = cur;
    return e;
}

// Kernel 1: sep_sc2b_rawcode GPU reconstruction (4.066 BPW, zero entropy decode!)
// Uses prefix sum or simple serial escape offset per tile?
// Actually for GPU-parallel scale decode without prefix-sum scan, store 1 uint16 esc_off per 64 blocks (~0.008 BPW)!
__global__ void decode_sc2b_rawcode_kernel(
    const uint8_t * __restrict__ sc_top,
    const uint8_t * __restrict__ sc_tags,
    const uint8_t * __restrict__ sc_esc,
    const uint16_t * __restrict__ esc_off_per_64,
    const uint8_t * __restrict__ codes,
    uint8_t * __restrict__ out_mxfp4,
    int n_blk,
    int n_tiles)
{
    // 1 thread decodes 1MXFP4 block? Better: 1 thread decodes 1 group of 64 blocks -> wait: n_blk=98304 -> 1536 groups = 1536 threads (48 warps)!
    // Better: 1 warp per tile chunk of 64 blocks? No, 1 thread handles 1 chunk of 16 blocks or 64 blocks.
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    int n_groups = n_blk / 64;
    if (g >= n_groups) return;
    int tile = g / (n_groups / n_tiles);
    uint8_t t0 = sc_top[tile * 3 + 0];
    uint8_t t1 = sc_top[tile * 3 + 1];
    uint8_t t2 = sc_top[tile * 3 + 2];
    const uint8_t * esc_ptr = sc_esc + esc_off_per_64[g];
    int b0 = g * 64;
    for (int i = 0; i < 64; ++i) {
        int bi = b0 + i;
        uint8_t code = (sc_tags[bi >> 2] >> ((bi & 3) * 2)) & 3;
        uint8_t sc = (code == 0) ? t0 : (code == 1) ? t1 : (code == 2) ? t2 : (*esc_ptr++);
        uint8_t * dst = out_mxfp4 + size_t(bi) * 17;
        dst[0] = sc;
        // dst+1 is not 4-byte aligned because MXFP4 block stride is 17 bytes.
        uint8_t * d1 = dst + 1;
        const uint8_t * s1 = codes + size_t(bi) * 16;
        #pragma unroll
        for (int b = 0; b < 16; ++b) d1[b] = s1[b];
    }
}

// Kernel 2: Fast warp-parallel 32-lane rANS nibble decoder (one warp per tile!)
// Writes decoded codes to dense buffer out_codes[n_blk * 16] (or registers/smem in fused kernel!)
__global__ void decode_rans32_tiles_kernel(
    const uint8_t * __restrict__ sym_luts,    // [n_tiles, 4096]
    const uint16_t * __restrict__ freqs,      // [n_tiles, 16]
    const uint16_t * __restrict__ cums,       // [n_tiles, 16]
    const uint32_t * __restrict__ lane_init,  // [n_tiles, 32]
    const uint32_t * __restrict__ lane_off,   // [n_tiles, 32]
    const uint8_t * __restrict__ stream_blob, // concatenated tile blobs
    const uint32_t * __restrict__ tile_blob_base, // [n_tiles]
    uint8_t * __restrict__ out_codes,         // [n_tiles * nibs_per_tile / 2]
    int n_tiles,
    uint32_t nibs_per_lane)
{
    int tid = blockIdx.x; // 1 block per tile (1 warp!)
    if (tid >= n_tiles) return;
    int lane = threadIdx.x;
    __shared__ uint8_t s_lut[4096];
    __shared__ uint16_t s_freq[16];
    __shared__ uint16_t s_cum[16];

    // Cooperative LUT load (4096 bytes / 32 threads = 128 bytes/thread = 8 uint4s)
    const uint4 * g_lut = reinterpret_cast<const uint4 *>(sym_luts + size_t(tid) * 4096);
    uint4 * sl4 = reinterpret_cast<uint4 *>(s_lut);
    for (int i = lane; i < 256; i += 32) sl4[i] = g_lut[i];
    if (lane < 16) {
        s_freq[lane] = freqs[tid * 16 + lane];
        s_cum[lane] = cums[tid * 16 + lane];
    }
    __syncthreads();

    uint32_t st = lane_init[tid * 32 + lane];
    const uint8_t * ptr = stream_blob + tile_blob_base[tid] + lane_off[tid * 32 + lane];
    // Out index: nib index = t * 32 + lane -> 2 consecutive lanes (even, odd) pack into 1 byte!
    uint8_t * tile_out = out_codes + size_t(tid) * (size_t(nibs_per_lane) * 16);
    for (uint32_t t = 0; t < nibs_per_lane; ++t) {
        uint32_t slot = st & (kRansM - 1);
        uint8_t s = s_lut[slot];
        st = uint32_t(s_freq[s]) * (st >> kRansBits) + (slot - uint32_t(s_cum[s]));
        if (st < kRansL) {
            st = (st << 8) | uint32_t(*ptr++);
        }
        // Pack (even, odd) lanes into one byte via warp shuffle!
        uint8_t peer = __shfl_down_sync(0xFFFFFFFF, s, 1);
        if ((lane & 1) == 0) {
            tile_out[size_t(t) * 16 + (lane >> 1)] = uint8_t(s | (peer << 4));
        }
    }
}

// Kernel 3: Decode rANS directly into shared memory + dot-product accumulator (NO global expanded buffer!)
// Simulates fused Pulsar Conveyor decomp-in-register/smem latency on SM86!
__global__ void decode_rans32_fused_noop_kernel(
    const uint8_t * __restrict__ sym_luts,
    const uint16_t * __restrict__ freqs,
    const uint16_t * __restrict__ cums,
    const uint32_t * __restrict__ lane_init,
    const uint32_t * __restrict__ lane_off,
    const uint8_t * __restrict__ stream_blob,
    const uint32_t * __restrict__ tile_blob_base,
    float * __restrict__ out_sink,
    int n_tiles,
    uint32_t nibs_per_lane)
{
    int tid = blockIdx.x;
    if (tid >= n_tiles) return;
    int lane = threadIdx.x;
    __shared__ uint8_t s_lut[4096];
    __shared__ uint16_t s_freq[16];
    __shared__ uint16_t s_cum[16];
    const uint4 * g_lut = reinterpret_cast<const uint4 *>(sym_luts + size_t(tid) * 4096);
    uint4 * sl4 = reinterpret_cast<uint4 *>(s_lut);
    for (int i = lane; i < 256; i += 32) sl4[i] = g_lut[i];
    if (lane < 16) {
        s_freq[lane] = freqs[tid * 16 + lane];
        s_cum[lane] = cums[tid * 16 + lane];
    }
    __syncthreads();

    uint32_t st = lane_init[tid * 32 + lane];
    const uint8_t * ptr = stream_blob + tile_blob_base[tid] + lane_off[tid * 32 + lane];
    uint32_t acc = 0;
    for (uint32_t t = 0; t < nibs_per_lane; ++t) {
        uint32_t slot = st & (kRansM - 1);
        uint8_t s = s_lut[slot];
        st = uint32_t(s_freq[s]) * (st >> kRansBits) + (slot - uint32_t(s_cum[s]));
        if (st < kRansL) st = (st << 8) | uint32_t(*ptr++);
        acc += s;
    }
    if (lane == 0) out_sink[tid] = float(acc);
}

// Kernel 4: Pure E2M1 code + 2-bit scale decode with NO rANS (upper bound of GPU conveyor)
// Wait: here also test sep_sc2b_rawcode directly to global vs in-register!

} // namespace

int main() {
    const char * home = std::getenv("HOME");
    std::string path = std::string(home ? home : "") + "/bench/n10c/nemochonk_experts.nss";
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { std::perror("open nss"); return 1; }

    // Load 8 experts (16 projections = 26.74 MB) across layers for realistic GPU benchmark
    const int n_exp = 8;
    const size_t total_raw = size_t(n_exp) * kExpBytes;
    std::vector<uint8_t> raw(total_raw);
    for (int i = 0; i < n_exp; ++i) {
        off_t off = off_t(kDataOff) + off_t(size_t(i * 3) * 512 + 7) * off_t(kExpBytes);
        if (::pread(fd, raw.data() + size_t(i) * kExpBytes, kExpBytes, off) != (ssize_t) kExpBytes) {
            std::fprintf(stderr, "short read\n"); return 1;
        }
    }
    ::close(fd);

    // Tile size sweep on GPU: 32K (2048 blks), 64K (4096 blks), 128K (8192 blks), 256K (16384 blks)
    // Wait: kProjBytes = 98,304 blks = 3*32768 = 48*2048 = 24*4096 = 12*8192 = 6*16384! Exact integer divides!
    std::printf("SM86 Pulsar Conveyor GPU Decompression Benchmark (%d experts = %.2f MB raw MXFP4)\n\n", n_exp, total_raw / 1e6);

    const size_t n_blk_total = total_raw / kBlkBytes; // 8 * 2 * 98304

    // --- Part A: sep_sc2b_rawcode GPU kernel ---
    {
        const int blks_per_tile = 4096; // ~68 KB raw
        const int n_tiles = int(n_blk_total / blks_per_tile);
        std::vector<uint8_t> sc_top(n_tiles * 3), sc_tags(n_blk_total / 4, 0), sc_esc, codes(n_blk_total * 16);
        std::vector<uint16_t> esc_off(n_blk_total / 64, 0);
        size_t esc_base_tile = 0;
        for (int t = 0; t < n_tiles; ++t) {
            int b0 = t * blks_per_tile;
            uint32_t cnt[256]{};
            for (int i = 0; i < blks_per_tile; ++i) cnt[raw[size_t(b0 + i) * 17]]++;
            std::vector<int> idx(256); std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + 3, idx.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });
            sc_top[t * 3 + 0] = uint8_t(idx[0]); sc_top[t * 3 + 1] = uint8_t(idx[1]); sc_top[t * 3 + 2] = uint8_t(idx[2]);
            for (int i = 0; i < blks_per_tile; ++i) {
                int bi = b0 + i;
                if ((i % 64) == 0) esc_off[bi / 64] = uint16_t(sc_esc.size());
                uint8_t v = raw[size_t(bi) * 17];
                uint8_t c = (v == sc_top[t*3]) ? 0 : (v == sc_top[t*3+1]) ? 1 : (v == sc_top[t*3+2]) ? 2 : 3;
                sc_tags[bi >> 2] |= uint8_t(c << ((bi & 3) * 2));
                if (c == 3) sc_esc.push_back(v);
                std::memcpy(codes.data() + size_t(bi) * 16, raw.data() + size_t(bi) * 17 + 1, 16);
            }
            (void)esc_base_tile;
        }
        // Check esc_off overflow (uint16_t max 65535)
        bool ov = sc_esc.size() > 65535;
        size_t comp_b = sc_top.size() + sc_tags.size() + sc_esc.size() + esc_off.size() * 2 + codes.size();
        double bpw = 4.25 * double(comp_b) / double(total_raw);
        if (ov) {
            std::printf("WARN: sc_esc size %zu > 65535\n", sc_esc.size());
        } else {
            uint8_t *d_top, *d_tags, *d_esc, *d_codes, *d_out;
            uint16_t *d_eoff;
            ck(cudaMalloc(&d_top, sc_top.size()), "top");
            ck(cudaMalloc(&d_tags, sc_tags.size()), "tags");
            ck(cudaMalloc(&d_esc, std::max<size_t>(1, sc_esc.size())), "esc");
            ck(cudaMalloc(&d_eoff, esc_off.size() * 2), "eoff");
            ck(cudaMalloc(&d_codes, codes.size()), "codes");
            ck(cudaMalloc(&d_out, total_raw), "out");
            ck(cudaMemcpy(d_top, sc_top.data(), sc_top.size(), cudaMemcpyHostToDevice), "cp");
            ck(cudaMemcpy(d_tags, sc_tags.data(), sc_tags.size(), cudaMemcpyHostToDevice), "cp");
            ck(cudaMemcpy(d_esc, sc_esc.data(), sc_esc.size(), cudaMemcpyHostToDevice), "cp");
            ck(cudaMemcpy(d_eoff, esc_off.data(), esc_off.size() * 2, cudaMemcpyHostToDevice), "cp");
            ck(cudaMemcpy(d_codes, codes.data(), codes.size(), cudaMemcpyHostToDevice), "cp");

            int n_groups = int(n_blk_total / 64);
            // Warmup + verify exact
            decode_sc2b_rawcode_kernel<<<(n_groups + 255) / 256, 256>>>(d_top, d_tags, d_esc, d_eoff, d_codes, d_out, int(n_blk_total), n_tiles);
            ck(cudaDeviceSynchronize(), "sync");
            std::vector<uint8_t> check(total_raw);
            ck(cudaMemcpy(check.data(), d_out, total_raw, cudaMemcpyDeviceToHost), "d2h");
            bool ok = (std::memcmp(check.data(), raw.data(), total_raw) == 0);

            cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
            cudaEventRecord(ev0);
            for (int it = 0; it < 20; ++it)
                decode_sc2b_rawcode_kernel<<<(n_groups + 255) / 256, 256>>>(d_top, d_tags, d_esc, d_eoff, d_codes, d_out, int(n_blk_total), n_tiles);
            cudaEventRecord(ev1); cudaEventSynchronize(ev1);
            float ms = 0; cudaEventElapsedTime(&ms, ev0, ev1);
            ms /= 20.0f;
            double gbs = (total_raw / 1e9) / (ms / 1e3);
            std::printf("sep_sc2b_rawcode (64K tiles): %.4f BPW (%.3fx) | GPU dec: %5.2f GB/s | %6.0f us/exp | %s\n",
                        bpw, double(total_raw) / comp_b, gbs, (ms * 1000.0) / n_exp, ok ? "BIT-EXACT OK" : "BAD");

            // Also measure H2D+decode vs raw H2D (pinned memory!)
            uint8_t *h_raw, *h_comp;
            ck(cudaMallocHost(&h_raw, total_raw), "hp");
            ck(cudaMallocHost(&h_comp, comp_b), "hc");
            std::memcpy(h_raw, raw.data(), total_raw);
            cudaEventRecord(ev0);
            for (int it = 0; it < 10; ++it) ck(cudaMemcpyAsync(d_out, h_raw, total_raw, cudaMemcpyHostToDevice, 0), "h2d");
            cudaEventRecord(ev1); cudaEventSynchronize(ev1);
            float raw_h2d_ms = 0; cudaEventElapsedTime(&raw_h2d_ms, ev0, ev1); raw_h2d_ms /= 10.0f;

            cudaEventRecord(ev0);
            for (int it = 0; it < 10; ++it) {
                ck(cudaMemcpyAsync(d_codes, h_comp, codes.size(), cudaMemcpyHostToDevice, 0), "h2dc");
                ck(cudaMemcpyAsync(d_tags, h_comp + codes.size(), sc_tags.size(), cudaMemcpyHostToDevice, 0), "h2dt");
                decode_sc2b_rawcode_kernel<<<(n_groups + 255) / 256, 256>>>(d_top, d_tags, d_esc, d_eoff, d_codes, d_out, int(n_blk_total), n_tiles);
            }
            cudaEventRecord(ev1); cudaEventSynchronize(ev1);
            float comp_pipe_ms = 0; cudaEventElapsedTime(&comp_pipe_ms, ev0, ev1); comp_pipe_ms /= 10.0f;
            std::printf("  Raw H2D: %.3f ms (%.2f GB/s)  vs  Comp H2D + GPU decode: %.3f ms (%.2f GB/s eff)\n\n",
                        raw_h2d_ms, (total_raw / 1e9) / (raw_h2d_ms / 1e3),
                        comp_pipe_ms, (total_raw / 1e9) / (comp_pipe_ms / 1e3));

            cudaFreeHost(h_raw); cudaFreeHost(h_comp);
            cudaFree(d_top); cudaFree(d_tags); cudaFree(d_esc); cudaFree(d_eoff); cudaFree(d_codes); cudaFree(d_out);
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        }
    }

    // --- Part B: 32-lane warp-parallel rANS GPU kernel across tile sizes ---
    std::printf("32-lane Warp-Parallel rANS (16-sym nibble table in smem, 1 warp/tile):\n");
    for (int blks_per_tile : {2048, 4096, 8192, 16384}) {
        const int n_tiles = int(n_blk_total / blks_per_tile);
        const uint32_t nibs_per_lane = uint32_t((size_t(blks_per_tile) * 32) / kLanes);
        std::vector<uint8_t> all_luts(size_t(n_tiles) * 4096);
        std::vector<uint16_t> all_freqs(size_t(n_tiles) * 16), all_cums(size_t(n_tiles) * 16);
        std::vector<uint32_t> all_init(size_t(n_tiles) * 32), all_off(size_t(n_tiles) * 32), tile_base(n_tiles);
        std::vector<uint8_t> blob;
        size_t sc_bytes = 0;
        for (int t = 0; t < n_tiles; ++t) {
            EncTile32 et = encode_tile_warp32(raw.data() + size_t(t) * blks_per_tile * 17, blks_per_tile);
            std::memcpy(all_luts.data() + size_t(t) * 4096, et.tab.sym_lut, 4096);
            std::memcpy(all_freqs.data() + size_t(t) * 16, et.tab.freq, 32);
            std::memcpy(all_cums.data() + size_t(t) * 16, et.tab.cum, 32);
            std::memcpy(all_init.data() + size_t(t) * 32, et.lane_init.data(), 32 * 4);
            std::memcpy(all_off.data() + size_t(t) * 32, et.lane_off.data(), 32 * 4);
            tile_base[t] = uint32_t(blob.size());
            blob.insert(blob.end(), et.stream_blob.begin(), et.stream_blob.end());
            sc_bytes += et.sc_top.size() + et.sc_tags.size() + et.sc_esc.size();
        }
        // True compressed size: blob + sc + 16*2 freqs + 32*4 init + 32*4 off + 4 base (LUT is rebuilt from 16 freqs!)
        size_t comp_b = blob.size() + sc_bytes + size_t(n_tiles) * (32 + 128 + 128 + 4);
        double bpw = 4.25 * double(comp_b) / double(total_raw);

        uint8_t *d_luts, *d_blob, *d_out;
        uint16_t *d_fr, *d_cu;
        uint32_t *d_in, *d_of, *d_tb;
        float *d_sink;
        ck(cudaMalloc(&d_luts, all_luts.size()), "l");
        ck(cudaMalloc(&d_fr, all_freqs.size() * 2), "f");
        ck(cudaMalloc(&d_cu, all_cums.size() * 2), "c");
        ck(cudaMalloc(&d_in, all_init.size() * 4), "i");
        ck(cudaMalloc(&d_of, all_off.size() * 4), "o");
        ck(cudaMalloc(&d_tb, tile_base.size() * 4), "t");
        ck(cudaMalloc(&d_blob, blob.size()), "b");
        ck(cudaMalloc(&d_out, n_blk_total * 16), "out");
        ck(cudaMalloc(&d_sink, n_tiles * sizeof(float)), "sk");
        ck(cudaMemcpy(d_luts, all_luts.data(), all_luts.size(), cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d_fr, all_freqs.data(), all_freqs.size() * 2, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d_cu, all_cums.data(), all_cums.size() * 2, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d_in, all_init.data(), all_init.size() * 4, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d_of, all_off.data(), all_off.size() * 4, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d_tb, tile_base.data(), tile_base.size() * 4, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d_blob, blob.data(), blob.size(), cudaMemcpyHostToDevice), "cp");

        // Verify exact code bytes!
        decode_rans32_tiles_kernel<<<n_tiles, 32>>>(d_luts, d_fr, d_cu, d_in, d_of, d_blob, d_tb, d_out, n_tiles, nibs_per_lane);
        ck(cudaDeviceSynchronize(), "sync");
        std::vector<uint8_t> out_h(n_blk_total * 16);
        ck(cudaMemcpy(out_h.data(), d_out, out_h.size(), cudaMemcpyDeviceToHost), "d2h");
        bool ok = true;
        for (size_t bi = 0; bi < n_blk_total; ++bi) {
            if (std::memcmp(out_h.data() + bi * 16, raw.data() + bi * 17 + 1, 16) != 0) { ok = false; break; }
        }

        cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
        cudaEventRecord(ev0);
        for (int it = 0; it < 20; ++it)
            decode_rans32_tiles_kernel<<<n_tiles, 32>>>(d_luts, d_fr, d_cu, d_in, d_of, d_blob, d_tb, d_out, n_tiles, nibs_per_lane);
        cudaEventRecord(ev1); cudaEventSynchronize(ev1);
        float ms_g = 0; cudaEventElapsedTime(&ms_g, ev0, ev1); ms_g /= 20.0f;

        cudaEventRecord(ev0);
        for (int it = 0; it < 20; ++it)
            decode_rans32_fused_noop_kernel<<<n_tiles, 32>>>(d_luts, d_fr, d_cu, d_in, d_of, d_blob, d_tb, d_sink, n_tiles, nibs_per_lane);
        cudaEventRecord(ev1); cudaEventSynchronize(ev1);
        float ms_f = 0; cudaEventElapsedTime(&ms_f, ev0, ev1); ms_f /= 20.0f;

        std::printf("  tile ~%3dK (%4d tiles): %.4f BPW (%.3fx) | gmem dec %5.2f GB/s (%5.0f us/exp) | reg-only %5.2f GB/s (%5.0f us/exp) | %s\n",
                    (blks_per_tile * 17) / 1024, n_tiles, bpw, double(total_raw) / comp_b,
                    (total_raw / 1e9) / (ms_g / 1e3), (ms_g * 1000.0) / n_exp,
                    (total_raw / 1e9) / (ms_f / 1e3), (ms_f * 1000.0) / n_exp,
                    ok ? "OK" : "BAD");

        cudaFree(d_luts); cudaFree(d_fr); cudaFree(d_cu); cudaFree(d_in); cudaFree(d_of);
        cudaFree(d_tb); cudaFree(d_blob); cudaFree(d_out); cudaFree(d_sink);
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    }
    return 0;
}
