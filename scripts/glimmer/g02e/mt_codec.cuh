#pragma once

#include "../glimmer_gpu_compat.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifndef CU
#define CU(expr) do { cudaError_t e_ = (expr); if (e_ != cudaSuccess) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
#endif

namespace g02e {
using u32 = uint32_t;
struct block {
    half2 meta;
    u32 codes[32];
};
static_assert(sizeof(block) == 132);

struct activation {
    int q[8];
    half2 ds;
};

// Sign-separated nibble-aligned magnitude-triple canonical prefix codec (Unweight + FLUTE layout).
// Each tile owns 32 rows x 1 K group (256 weights/row).
// 255 weights = 85 triples (streams 0,1,2 hold 21 triples; stream 3 holds 21 + 1 bridge triple (m[63],m[127],m[191])).
// Weight 255 (1 single 3-bit mag/lane) lives in 4 header words (3 words used + 1 pad for 4B alignment).
// Signs are stored offline pre-interleaved for dp4a byte lanes: weight (4*j + c) at bit (8*c + j).
// Lookup entry (u16): [3:0]=len, [7:4]=m0, [11:8]=m1, [15:12]=m2.
// Compact header (44 words):
//   [0..31]: d_delta(12b) | o_delta(12b) | s0_enc(8b)   (s0_enc = split/2 - 100)
//   [32..39]: s1_enc(u8[32])                            (s1_enc = (tot-split)/2 - 100)
//   [40..43]: tail_m255(3b/lane packed into 3 u32 words, word 43 unused or flag)
// Full header (68 words):
//   [0..31]: raw half2 meta[32]
//   [32..47]: split(u16[32])
//   [48..63]: tot(u16[32])
//   [64..67]: tail_m255(3b/lane)
// After header: signs[8][32] (256 words), then variable-length 4-stream payload.

template<int TBITS> struct mt_traits {
    static constexpr int bits = TBITS;
    static constexpr int slots = 1 << TBITS;
    static constexpr int mask = slots - 1;
    static constexpr int hdr_c = 43;
    static constexpr int hdr_f = 67;
    static constexpr int max_words = 88 * TBITS + 32; // worst-case 85 triples * TBITS bits/lane * 32 lanes / 32 bits
    static constexpr int scr_words = 768; // 12 KiB at warps=4
};

// Choose 11 (4 KiB LUT, ~3.60 bpw, faster) or 12 (8 KiB LUT, ~3.58 bpw, smaller)
#ifndef G02E_TBITS
#define G02E_TBITS 11
#endif
constexpr int TBITS = G02E_TBITS;
using MT = mt_traits<TBITS>;

__device__ u32 mt_enc[512];
__device__ __align__(16) u32 mt_wide[MT::slots];
__device__ u32 mt_max_words;
static int mt_min_length;
__device__ uint16_t mt_dec[MT::slots];

// Centered magnitudes over all 417 resident and streamed projections.
static const double GLIMMER_PM[8] = {0.3104865880, 0.2598554315, 0.1871206217, 0.1178410244, 0.0659997484, 0.0332025250, 0.0157697641, 0.0097242968};

static void init_mt_codec(const double * pm_override = nullptr) {
    const double * pm = pm_override ? pm_override : GLIMMER_PM;
    const int n = 512, Lmax = TBITS;
    std::vector<double> probs(n);
    double sum = 0;
    for (int s = 0; s < n; ++s) {
        double p = pm[s & 7] * pm[(s >> 3) & 7] * pm[(s >> 6) & 7];
        probs[s] = std::max(1e-12, p);
        sum += probs[s];
    }
    for (double & p : probs) p /= sum;

    // Exact Package-Merge optimal length-limited Huffman
    std::vector<int> order(n);
    for (int i = 0; i < n; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return probs[a] > probs[b]; });
    std::vector<double> w(n);
    for (int i = 0; i < n; ++i) w[i] = probs[order[n - 1 - i]];
    struct node { double wt; int a, b; };
    std::vector<std::vector<node>> rows(Lmax);
    for (int i = 0; i < n; ++i) rows[0].push_back({w[i], i, -1});
    for (int r = 1; r < Lmax; ++r) {
        const auto & prev = rows[r - 1];
        size_t p = 0; int s = 0;
        while (s < n || p + 1 < prev.size()) {
            double ps = p + 1 < prev.size() ? prev[p].wt + prev[p + 1].wt : 1e300;
            double ss = s < n ? w[s] : 1e300;
            if (ss <= ps) rows[r].push_back({ss, s++, -1});
            else { rows[r].push_back({ps, int(p), int(p + 1)}); p += 2; }
        }
    }
    std::vector<int> len_asc(n, 0);
    std::vector<std::pair<int, int>> st;
    for (int i = 0; i < 2 * n - 2; ++i) st.push_back({Lmax - 1, i});
    while (!st.empty()) {
        auto [r, idx] = st.back(); st.pop_back();
        const node & nd = rows[r][idx];
        if (nd.b < 0) len_asc[nd.a]++;
        else { st.push_back({r - 1, nd.a}); st.push_back({r - 1, nd.b}); }
    }
    std::vector<int> counts(Lmax + 1, 0);
    for (int i = 0; i < n; ++i) counts[len_asc[n - 1 - i]]++;
    u32 enc_h[512];
    uint16_t dec_h[MT::slots];
    u32 wide[MT::slots];
    mt_min_length = TBITS;
    int rank = 0, prefix = 0;
    double avg = 0;
    for (int L = 1; L <= Lmax; ++L) {
        prefix *= 2;
        for (int j = 0; j < counts[L]; ++j, ++prefix) {
            int sym = order[rank++];
            avg += L * probs[sym];
            int code = 0;
            for (int i = 0; i < L; ++i) code = code * 2 + ((prefix >> i) & 1);
            enc_h[sym] = (code << 8) | L;
            int m0 = (sym >> 6) & 7, m1 = (sym >> 3) & 7, m2 = sym & 7;
            uint16_t v = uint16_t(L | (m0 << 4) | (m1 << 8) | (m2 << 12));
            mt_min_length = std::min(mt_min_length, L);
            for (int i = code; i < MT::slots; i += (1 << L)) {
                dec_h[i] = v;
                wide[i] = L | (m0 << 8) | (m1 << 16) | (m2 << 24);
            }
        }
    }
    if (rank != n || prefix != MT::slots) { fprintf(stderr, "mt tree fail %d %d\n", rank, prefix); exit(1); }
    const u32 zero = 0;
    CU(cudaMemcpyToSymbol(mt_max_words, &zero, sizeof(zero)));
    CU(cudaMemcpyToSymbol(mt_wide, wide, sizeof(wide)));
    CU(cudaMemcpyToSymbol(mt_enc, enc_h, sizeof(enc_h)));
    CU(cudaMemcpyToSymbol(mt_dec, dec_h, sizeof(dec_h)));
    printf("mt_codec(%db) avg_bits/triple=%.4f mag_bpw=%.4f (+sign=%.4f)\n", TBITS, avg, avg / 3.0, 1.0 + avg / 3.0);
}

// Tail 3-bit mag packing for 32 lanes inside 4 words (3 u32 = 96 bits)
__device__ __forceinline__ int read_tail3(const u32 * t4, int lane) {
    int bit = lane * 3;
    int wi = bit >> 5, off = bit & 31;
    u32 lo = t4[wi];
    u32 hi = (off > 29) ? t4[wi + 1] : 0;
    return int(__funnelshift_r(lo, hi, off) & 7u);
}

__global__ void GLIMMER_HIP_LAUNCH_BOUNDS(32) pack_mt(const block * __restrict__ src, u32 * __restrict__ dst, u32 * __restrict__ cursor, int groups) {
    __shared__ u32 ends[32], base, t4[4];
    int lane = threadIdx.x, tile_id = blockIdx.x;
    if (lane < 4) t4[lane] = 0;
    const block & b = src[(tile_id / groups * 32 + lane) * groups + tile_id % groups];
    int shift = __float2int_rn(__high2float(b.meta) + 7.5f);
    u32 sgn[8];
    uint8_t m[256];
    for (int sb = 0; sb < 8; ++sb) {
        u32 si = 0;
        for (int i = 0; i < 32; ++i) {
            int nib = (b.codes[sb * 4 + i / 8] >> (4 * (i & 7))) & 15;
            int qr = (nib + shift) & 15;
            int s = qr >= 8;
            m[sb * 32 + i] = s ? (qr - 8) : (7 - qr);
            si |= u32(s) << ((i & 3) * 8 + (i >> 2));
        }
        sgn[sb] = si;
    }
    u32 codes[4][22];
    int slen[4] = {};
    for (int s = 0; s < 4; ++s) {
        for (int t = 0; t < 21; ++t) {
            int p = s * 64 + t * 3;
            u32 c = mt_enc[(m[p] << 6) | (m[p + 1] << 3) | m[p + 2]];
            codes[s][t] = c;
            slen[s] += c & 255;
        }
    }
    // Bridge triple in stream 3: (m[63], m[127], m[191])
    u32 bridge = mt_enc[(m[63] << 6) | (m[127] << 3) | m[191]];
    codes[3][21] = bridge;
    slen[3] += bridge & 255;
    int m255 = m[255];

    int left = slen[0] + slen[1], right = slen[2] + slen[3];
    int sp = (left + 1) & ~1, tot = sp + ((right + 1) & ~1);
    int sum = tot;
    for (int i = 1; i < 32; i *= 2) { int add = __shfl_up_sync(~0u, sum, i); if (lane >= i) sum += add; }
    ends[lane] = sum;
    u32 meta = *reinterpret_cast<const u32 *>(&b.meta);
    u32 d = (meta & 65535) - 4608, o = (meta >> 16) - 48128;
    int s0_e = sp / 2 - 100, s1_e = (tot - sp) / 2 - 100;
    bool small = __all_sync(~0u, d < 4096 && o < 4096 && s0_e >= 0 && s0_e < 256 && s1_e >= 0 && s1_e < 256);
    if (lane == 31) {
        atomicMax(&mt_max_words, (sum + 31) / 32);
        base = atomicAdd(cursor, (small ? MT::hdr_c : MT::hdr_f) + 256 + (sum + 31) / 32);
        dst[tile_id] = base | (u32(small) << 31);
    }
    int bit = lane * 3, wi = bit >> 5, off = bit & 31;
    atomicOr(&t4[wi], u32(m255) << off);
    if (off > 29) atomicOr(&t4[wi + 1], u32(m255) >> (32 - off));
    __syncwarp();
    u32 * tile = dst + base;
    int hdr = small ? MT::hdr_c : MT::hdr_f;
    if (small) {
        tile[lane] = d | (o << 12) | (u32(s0_e) << 24);
        reinterpret_cast<uint8_t *>(tile + 32)[lane] = uint8_t(s1_e);
        if (lane < 3) tile[40 + lane] = t4[lane];
    } else {
        tile[lane] = meta;
        reinterpret_cast<uint16_t *>(tile + 32)[lane] = uint16_t(sp);
        reinterpret_cast<uint16_t *>(tile + 48)[lane] = uint16_t(tot);
        if (lane < 3) tile[64 + lane] = t4[lane];
    }
    for (int sb = 0; sb < 8; ++sb) tile[hdr + sb * 32 + lane] = sgn[sb];
    int base_bit = lane ? ends[lane - 1] : 0;
    u32 * stream = tile + hdr + 256;
    auto emit_stream = [&](int s, int cnt, int start_pos, bool rev) {
        int pos = start_pos; u32 word = 0;
        for (int t = 0; t < cnt; ++t) {
            int L = codes[s][t] & 255; u32 v = codes[s][t] >> 8;
            int offset = (rev ? -pos : pos) & 31, index = (rev ? pos - 1 : pos) >> 5;
            word |= v << offset;
            if (offset + L >= 32 || t == cnt - 1) {
                atomicOr(stream + index, rev ? __brev(word) : word);
                word = offset ? v >> (32 - offset) : 0;
                if (t == cnt - 1 && offset + L > 32) atomicOr(stream + index + (rev ? -1 : 1), rev ? __brev(word) : word);
            }
            pos += rev ? -L : L;
        }
    };
    emit_stream(0, 21, base_bit, false);
    emit_stream(1, 21, base_bit + sp, true);
    emit_stream(2, 21, base_bit + sp, false);
    emit_stream(3, 22, base_bit + tot, true);
}

__device__ __forceinline__ u32 nib3_to_u32(u32 v) {
    return ((v & 0x00f0u) | ((v & 0x0f00u) << 4) | ((v & 0xf000u) << 8)) >> 4;
}

template<bool reverse, typename entry_t>
__device__ __forceinline__ void next12m_nib(const u32 * data, const entry_t * lut, u32 & p, u32 & w0, u32 & w1, u32 & w2) {
    int index = ((reverse ? ~p : p) & 65535) >> 5;
    const int step = reverse ? -1 : 1;
    u32 lo = data[index], hi = data[index + step], top = data[index + 2 * step];
    u32 first = reverse ? __brev(__funnelshift_l(hi, lo, p)) : __funnelshift_r(lo, hi, p);
    u32 second = reverse ? __brev(__funnelshift_l(top, hi, p)) : __funnelshift_r(hi, top, p);
    u32 v0 = lut[first & MT::mask];
    u32 l0 = v0 & 15u;
    u32 v1 = lut[__funnelshift_r(first, second, l0) & MT::mask];
    u32 sh2 = l0 + (v1 & 15u);
    u32 mid = __funnelshift_r(first, second, sh2);
    u32 v2 = lut[mid & MT::mask];
    u32 l2 = v2 & 15u;
    u32 w2_hi = __funnelshift_r(second, top, sh2);
    u32 v3 = lut[__funnelshift_r(mid, w2_hi, l2) & MT::mask];
    p += sh2 + l2 + (v3 & 15u);
    if constexpr (sizeof(entry_t) == 4) {
        w0 = __byte_perm(v0, v1, 0x5321);
        w1 = __byte_perm(v1, v2, 0x6532);
        w2 = __byte_perm(v2, v3, 0x7653);
    } else {
        u32 e0 = nib3_to_u32(v0), e1 = nib3_to_u32(v1), e2 = nib3_to_u32(v2), e3 = nib3_to_u32(v3);
        w0 = __byte_perm(e0, e1, 0x4210);
        w1 = __byte_perm(e1, e2, 0x5421);
        w2 = __byte_perm(e2, e3, 0x6542);
    }
}

template<bool reverse, typename entry_t>
__device__ __forceinline__ u32 next3m_nib(const u32 * data, const entry_t * lut, u32 & p) {
    int idx = ((reverse ? ~p : p) & 65535) >> 5;
    const int st = reverse ? -1 : 1;
    u32 lo = data[idx], hi = data[idx + st];
    u32 bits = reverse ? __brev(__funnelshift_l(hi, lo, p)) : __funnelshift_r(lo, hi, p);
    u32 v = lut[bits & MT::mask];
    p += v & 15u;
    return sizeof(entry_t) == 4 ? v >> 8 : nib3_to_u32(v);
}

// Mode:
//   mode=0: fused GEMV dot -> partial[tile_id*32+lane]
//   mode=1: raw block unpack (for bit-exact audit vs GGUF)
//   mode=2: direct ZipGEMM s8 nibble-interleaved panel unpack -> w_data + w_meta! (ZERO extra reorder pass!)
template<int mode, int warps = 4>
__global__ void GLIMMER_HIP_LAUNCH_BOUNDS(warps * 32) decode_mt(const u32 * __restrict__ packed, int first_tile, const activation * __restrict__ x,
                          int groups, float * __restrict__ partial, block * __restrict__ out,
                          uint4 * __restrict__ w_data, half2 * __restrict__ w_meta, int first_row) {
    __shared__ uint16_t lut[MT::slots];
    __shared__ __align__(16) u32 scratch[warps][MT::scr_words];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int tile_id = blockIdx.x * warps + warp;
    const u32 entry = packed[first_tile + tile_id];
    const bool compact = entry >> 31;
    const u32 * tile = packed + (entry & 0x7fffffff);
    u32 raw = tile[lane];
    int split, size;
    u32 m255;
    if (compact) {
        int s0_e = raw >> 24;
        int s1_e = reinterpret_cast<const uint8_t *>(tile + 32)[lane];
        m255 = read_tail3(tile + 40, lane);
        raw = ((raw & 4095) + 4608) | ((((raw >> 12) & 4095) + 48128) << 16);
        split = (s0_e + 100) * 2;
        size = split + (s1_e + 100) * 2;
    } else {
        split = reinterpret_cast<const uint16_t *>(tile + 32)[lane];
        size = reinterpret_cast<const uint16_t *>(tile + 48)[lane];
        m255 = read_tail3(tile + 64, lane);
    }
    half2 meta = __halves2half2(__ushort_as_half(raw & 65535), __ushort_as_half(raw >> 16));
    int end = size;
#pragma unroll
    for (int i = 1; i < 32; i *= 2) { int add = __shfl_up_sync(~0u, end, i); if (lane >= i) end += add; }
    int start = end - size;
    int words = (__shfl_sync(~0u, end, 31) + 31) >> 5;
    const u32 * sgn_ptr = tile + (compact ? MT::hdr_c : MT::hdr_f);
    const u32 * payload = sgn_ptr + 256;
    int skip = (uintptr_t(payload) / 4) & 3;
    bool local = words + skip <= MT::scr_words;
    const u32 * data = local ? scratch[warp] + skip : payload;
    if (local) {
        for (int j = lane * 4; j < words + skip; j += 128) {
            glimmer_cp_async_16_zfill(&scratch[warp][j], payload - skip + j, min(16, (words + skip - j) * 4));
        }
    }
    for (int j = threadIdx.x; j < MT::slots; j += warps * 32) lut[j] = mt_dec[j];
    GLIMMER_CP_ASYNC_WAIT_ALL();
    __syncthreads();

    u32 p0 = start, p1 = -start - split, p2 = start + split, p3 = -end;
    float2 mo = __half22float2(meta);
    u32 bias = ((-__float2int_rn(mo.y + 7.5f)) & 15) * 0x01010101u;
    const int k = (first_tile + tile_id) % groups;
    const int row_local = (tile_id / groups) * 32 + lane;
    const int group = row_local * groups + k;
    if constexpr (mode == 1) out[group].meta = meta;
    if constexpr (mode == 2) {
        w_meta[(row_local / 32) * groups * 32 + k * 32 + lane] = meta;
    }

    int sa[8] = {};
    u32 sw[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) sw[s] = sgn_ptr[s * 32 + lane];

    // Store decoded 8 q-words per subblock for mode==2 direct ZipGEMM s8 panel emit!
    u32 qs_prev[4] = {};
    u32 q_sb[4][8]; // only used in mode==2 (one active subblock per stream s; flushed at j==7)
    auto emit_q = [&](int s, int sb, int j, u32 q) {
        if constexpr (mode == 0) {
            sa[sb] = __dp4a(int(q), x[k * 8 + sb].q[j], sa[sb]);
        } else if constexpr (mode == 1) {
            if (j & 1) out[group].codes[sb * 4 + (j >> 1)] = __byte_perm(qs_prev[s], q, 0x6420) | (__byte_perm(qs_prev[s], q, 0x7531) << 4);
            qs_prev[s] = q;
        } else {
            q_sb[s][j] = q;
            if (j == 7) {
                int r16 = row_local >> 4, rl = row_local & 15;
                int s4 = sb >> 1, half = sb & 1;
                size_t base = (((size_t(r16) * groups + k) * 4 + s4) * 16 + rl) * 2 + half;
                w_data[base] = make_uint4(
                    q_sb[s][0] | (q_sb[s][4] << 4),
                    q_sb[s][1] | (q_sb[s][5] << 4),
                    q_sb[s][2] | (q_sb[s][6] << 4),
                    q_sb[s][3] | (q_sb[s][7] << 4));
            }
        }
    };

#pragma unroll
    for (int g4 = 0; g4 < 5; ++g4) {
        u32 w[4][3];
        next12m_nib<false>(data, lut, p0, w[0][0], w[0][1], w[0][2]);
        next12m_nib<true >(data, lut, p1, w[1][0], w[1][1], w[1][2]);
        next12m_nib<false>(data, lut, p2, w[2][0], w[2][1], w[2][2]);
        next12m_nib<true >(data, lut, p3, w[3][0], w[3][1], w[3][2]);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                int wi = g4 * 3 + r;
                int sb = 2 * s + (wi >> 3), j = wi & 7;
                u32 q = ((w[s][r] ^ (0x07070707u + ((sw[sb] >> j) & 0x01010101u))) + bias) & 0x0f0f0f0fu;
                emit_q(s, sb, j, q);
            }
        }
    }
    u32 e3s[4];
    e3s[0] = next3m_nib<false>(data, lut, p0);
    e3s[1] = next3m_nib<true >(data, lut, p1);
    e3s[2] = next3m_nib<false>(data, lut, p2);
    e3s[3] = next3m_nib<true >(data, lut, p3);
    // Bridge triple from stream 3 supplies the 4th byte of streams 0, 1, 2!
    u32 br = next3m_nib<true>(data, lut, p3);
    u32 tails[4] = { br & 255u, (br >> 8) & 255u, (br >> 16) & 255u, m255 };
    float acc = 0;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        u32 wf = e3s[s] | (tails[s] << 24);
        int sb0 = 2 * s, sb1 = 2 * s + 1;
        u32 q = ((wf ^ (0x07070707u + ((sw[sb1] >> 7) & 0x01010101u))) + bias) & 0x0f0f0f0fu;
        emit_q(s, sb1, 7, q);
        if constexpr (mode == 0) {
            float2 d0 = __half22float2(x[k * 8 + sb0].ds), d1 = __half22float2(x[k * 8 + sb1].ds);
            acc += d0.x * sa[sb0] + mo.y * d0.y;
            acc += d1.x * sa[sb1] + mo.y * d1.y;
        }
    }
    if constexpr (mode == 0) partial[tile_id * 32 + lane] = acc * mo.x;
}

__global__ void quantize(const float * x, activation * out, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float a = x[i], vmax = fabsf(a);
    for (int s = 16; s; s >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(~0u, vmax, s));
    float d = vmax / 127.f;
    int q = vmax == 0 ? 0 : (int)roundf(a / d);
    activation & v = out[i / 32];
    reinterpret_cast<int8_t *>(v.q)[i & 31] = q;
    int sum = __reduce_add_sync(~0u, q);
    if ((i & 31) == 0) v.ds = __floats2half2_rn(d, d * sum);
}

__global__ void reduce(const float * partial, int groups, float * y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    float v = 0;
    for (int i = 0; i < groups; ++i) v += partial[(row / 32 * groups + i) * 32 + row % 32];
    y[row] = v;
}

static void gemv_mt(const u32 * packed, const activation * x, float * y, float * partial, int rows, int k, cudaStream_t stream) {
    int kg = k / 256;
    int tiles = rows * kg / 32;
#ifndef G02E_WARPS
#define G02E_WARPS 8
#endif
    if constexpr (G02E_WARPS == 8) {
        if ((tiles & 7) == 0) {
            decode_mt<0, 8><<<tiles / 8, 256, 0, stream>>>(packed, 0, x, kg, partial, nullptr, nullptr, nullptr, 0);
        } else {
            decode_mt<0, 4><<<tiles / 4, 128, 0, stream>>>(packed, 0, x, kg, partial, nullptr, nullptr, nullptr, 0);
        }
    } else {
        decode_mt<0, 4><<<tiles / 4, 128, 0, stream>>>(packed, 0, x, kg, partial, nullptr, nullptr, nullptr, 0);
    }
    reduce<<<rows / 64, 64, 0, stream>>>(partial, kg, y);
}

static void unpack_mt_audit(const u32 * packed, block * out, int first_group, int count, int k, cudaStream_t stream) {
    int kg = k / 256;
    decode_mt<1, 4><<<count / 128, 128, 0, stream>>>(packed, first_group / 32, nullptr, kg, nullptr, out, nullptr, nullptr, 0);
}

static void unpack_mt_s8panel(const u32 * packed, uint4 * w_data, half2 * w_meta, int first_row, int rows, int k, cudaStream_t stream) {
    int kg = k / 256;
    decode_mt<2, 4><<<(rows * kg) / 128, 128, 0, stream>>>(packed, (first_row / 32) * kg, nullptr, kg, nullptr, nullptr, w_data, w_meta, first_row);
}

static size_t encode_mt(const block * src, u32 * dst, int count, u32 * cursor, int k) {
    int tiles = count / 32;
    CU(cudaMemcpy(cursor, &tiles, 4, cudaMemcpyHostToDevice));
    CU(cudaMemset(dst, 0, size_t(tiles) * (1 + MT::hdr_f + 256 + MT::max_words) * 4));
    pack_mt<<<tiles, 32>>>(src, dst, cursor, k / 256);
    u32 n;
    CU(cudaMemcpy(&n, cursor, 4, cudaMemcpyDeviceToHost));
    return size_t(n) * 4;
}
}
