#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <libdeflate.h>
#include <lz4.h>
#include <lz4hc.h>
#include <numeric>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include <zstd.h>

namespace {

constexpr size_t kProjBytes = 1671168; // 98,304 MXFP4 blocks * 17 bytes
constexpr size_t kExpBytes = kProjBytes * 2;
constexpr size_t kDataOff = 4096;
constexpr size_t kBlkBytes = 17; // 1B E8M0 scale + 16B (32 x E2M1 codes)
constexpr int kNumMoe = 28;
constexpr int kNumExp = 512;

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

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

// Split MXFP4 [scale, 16 code bytes] into contiguous scales[] and codes[].
static void split_mxfp4(const uint8_t * src, size_t n_blk, uint8_t * scales, uint8_t * codes) {
    for (size_t i = 0; i < n_blk; ++i) {
        scales[i] = src[i * kBlkBytes];
        std::memcpy(codes + i * 16, src + i * kBlkBytes + 1, 16);
    }
}

static void join_mxfp4(const uint8_t * scales, const uint8_t * codes, size_t n_blk, uint8_t * dst) {
    for (size_t i = 0; i < n_blk; ++i) {
        dst[i * kBlkBytes] = scales[i];
        std::memcpy(dst + i * kBlkBytes + 1, codes + i * 16, 16);
    }
}

// Split 4-bit nibbles into 3-bit magnitude (packed? here 1 byte/sym or 2-in-1) and 1-bit sign plane.
static void split_mag_sgn(const uint8_t * codes, size_t n_code_bytes, uint8_t * mags, uint8_t * sgn_bits) {
    // 8 code bytes = 16 nibbles -> 16 mag bytes (values 0..7) + 2 sign bytes
    const size_t n_groups = n_code_bytes / 8;
    for (size_t g = 0; g < n_groups; ++g) {
        uint16_t s = 0;
        for (int j = 0; j < 8; ++j) {
            uint8_t b = codes[g * 8 + j];
            uint8_t lo = b & 0x0F;
            uint8_t hi = b >> 4;
            mags[g * 16 + j * 2] = lo & 7;
            mags[g * 16 + j * 2 + 1] = hi & 7;
            s |= uint16_t((lo >> 3) & 1) << (j * 2);
            s |= uint16_t((hi >> 3) & 1) << (j * 2 + 1);
        }
        std::memcpy(sgn_bits + g * 2, &s, 2);
    }
}

static void join_mag_sgn(const uint8_t * mags, const uint8_t * sgn_bits, size_t n_code_bytes, uint8_t * codes) {
    const size_t n_groups = n_code_bytes / 8;
    for (size_t g = 0; g < n_groups; ++g) {
        uint16_t s = 0;
        std::memcpy(&s, sgn_bits + g * 2, 2);
        for (int j = 0; j < 8; ++j) {
            uint8_t lo = (mags[g * 16 + j * 2] & 7) | (((s >> (j * 2)) & 1) << 3);
            uint8_t hi = (mags[g * 16 + j * 2 + 1] & 7) | (((s >> (j * 2 + 1)) & 1) << 3);
            codes[g * 8 + j] = uint8_t(lo | (hi << 4));
        }
    }
}

// Simple interleaved byte-aligned rANS (M = 4096, 12-bit precision) for small alphabets (<= 256).
struct RansTable {
    int alpha = 0;
    uint16_t freq[256]{};
    uint16_t cum[257]{};
    uint8_t sym_lut[4096]{};
};

static constexpr uint32_t kRansBits = 12;
static constexpr uint32_t kRansM = 1u << kRansBits; // 4096
static constexpr uint32_t kRansL = 1u << 23;

static void build_rans_table(const uint8_t * data, size_t n, int alpha, RansTable & t) {
    t.alpha = alpha;
    std::vector<uint64_t> cnt(alpha, 0);
    for (size_t i = 0; i < n; ++i) cnt[data[i]]++;
    // Normalize frequencies to sum to kRansM, guaranteeing >= 1 for every present symbol.
    uint32_t sum = 0;
    std::vector<double> exact(alpha, 0.0);
    for (int s = 0; s < alpha; ++s) {
        if (cnt[s] == 0) {
            t.freq[s] = 0;
            continue;
        }
        exact[s] = (double(cnt[s]) * double(kRansM)) / double(n);
        uint32_t f = std::max<uint32_t>(1, uint32_t(exact[s]));
        t.freq[s] = uint16_t(f);
        sum += f;
    }
    while (sum > kRansM) {
        int best = -1;
        double worst_err = -1e18;
        for (int s = 0; s < alpha; ++s) {
            if (t.freq[s] > 1) {
                double err = double(t.freq[s]) - exact[s];
                if (err > worst_err) { worst_err = err; best = s; }
            }
        }
        t.freq[best]--;
        sum--;
    }
    while (sum < kRansM) {
        int best = -1;
        double best_err = -1e18;
        for (int s = 0; s < alpha; ++s) {
            if (cnt[s] > 0) {
                double err = exact[s] - double(t.freq[s]);
                if (err > best_err) { best_err = err; best = s; }
            }
        }
        t.freq[best]++;
        sum++;
    }
    t.cum[0] = 0;
    for (int s = 0; s < alpha; ++s) {
        t.cum[s + 1] = t.cum[s] + t.freq[s];
        for (uint32_t j = t.cum[s]; j < t.cum[s + 1]; ++j) {
            t.sym_lut[j] = uint8_t(s);
        }
    }
}

template <int LANES>
static size_t rans_encode_interleaved(const uint8_t * in, size_t n, const RansTable & t, std::vector<uint8_t> & out) {
    // Emit backwards into a temporary buffer, then copy forward.
    out.resize(n + 64 + LANES * 8);
    uint8_t * ptr = out.data() + out.size();
    uint32_t st[LANES];
    for (int l = 0; l < LANES; ++l) st[l] = kRansL;
    for (size_t idx = n; idx-- > 0;) {
        int l = int(idx % LANES);
        uint8_t s = in[idx];
        uint32_t f = t.freq[s];
        uint32_t x_max = ((kRansL >> kRansBits) << 8) * f;
        while (st[l] >= x_max) {
            *(--ptr) = uint8_t(st[l] & 0xFF);
            st[l] >>= 8;
        }
        st[l] = ((st[l] / f) << kRansBits) + (st[l] % f) + t.cum[s];
    }
    for (int l = LANES - 1; l >= 0; --l) {
        ptr -= 4;
        std::memcpy(ptr, &st[l], 4);
    }
    size_t sz = size_t((out.data() + out.size()) - ptr);
    std::memmove(out.data(), ptr, sz);
    out.resize(sz);
    return sz;
}

template <int LANES>
static void rans_decode_interleaved(const uint8_t * in, size_t n, const RansTable & t, uint8_t * out) {
    uint32_t st[LANES];
    const uint8_t * ptr = in;
    for (int l = 0; l < LANES; ++l) {
        std::memcpy(&st[l], ptr, 4);
        ptr += 4;
    }
    size_t i = 0;
    for (; i + LANES <= n; i += LANES) {
        for (int l = 0; l < LANES; ++l) {
            uint32_t slot = st[l] & (kRansM - 1);
            uint8_t s = t.sym_lut[slot];
            out[i + l] = s;
            st[l] = t.freq[s] * (st[l] >> kRansBits) + (slot - t.cum[s]);
            if (st[l] < kRansL) {
                st[l] = (st[l] << 8) | (*ptr++);
            }
        }
    }
    for (; i < n; ++i) {
        int l = int(i % LANES);
        uint32_t slot = st[l] & (kRansM - 1);
        uint8_t s = t.sym_lut[slot];
        out[i] = s;
        st[l] = t.freq[s] * (st[l] >> kRansBits) + (slot - t.cum[s]);
        if (st[l] < kRansL) {
            st[l] = (st[l] << 8) | (*ptr++);
        }
    }
}

// Fast E8M0 scale packer: exact dictionary coding (usually <= 8 unique scales per projection!) + 4-bit/RLE or zstd.
static void encode_scales_rle_escape(const uint8_t * sc, size_t n, std::vector<uint8_t> & out) {
    // 2-bit tag per scale: 0=mode0, 1=mode1, 2=mode2, 3=escape(full 8-bit)
    uint32_t cnt[256]{};
    for (size_t i = 0; i < n; ++i) cnt[sc[i]]++;
    int top[3] = {0, 1, 2};
    std::vector<int> idx(256);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + 3, idx.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });
    for (int k = 0; k < 3; ++k) top[k] = idx[k];
    out.clear();
    out.push_back(uint8_t(top[0]));
    out.push_back(uint8_t(top[1]));
    out.push_back(uint8_t(top[2]));
    size_t tag_off = out.size();
    size_t tag_bytes = (n + 3) / 4;
    out.resize(tag_off + tag_bytes, 0);
    for (size_t i = 0; i < n; ++i) {
        uint8_t v = sc[i];
        uint8_t code = 3;
        if (v == top[0]) code = 0;
        else if (v == top[1]) code = 1;
        else if (v == top[2]) code = 2;
        out[tag_off + (i >> 2)] |= uint8_t(code << ((i & 3) * 2));
        if (code == 3) out.push_back(v);
    }
}

static void decode_scales_rle_escape(const uint8_t * in, size_t n, uint8_t * sc) {
    uint8_t top[3] = {in[0], in[1], in[2]};
    const uint8_t * tags = in + 3;
    const uint8_t * esc = tags + (n + 3) / 4;
    for (size_t i = 0; i < n; ++i) {
        uint8_t code = (tags[i >> 2] >> ((i & 3) * 2)) & 3;
        sc[i] = (code < 3) ? top[code] : (*esc++);
    }
}

// Pack 3-bit magnitude (0..7) with optional rANS; also test packing 8 mags -> 3 bytes? That's raw 3.0 BPW.
// Here we benchmark 16-symbol nibble rANS and 8-symbol mag rANS directly (no wasted bits!).
// Canonicalized signed-zero variant (Track A-num: value-exact float, NOT byte-exact).
static void canonicalize_neg_zero(uint8_t * codes, size_t n_code_bytes) {
    for (size_t i = 0; i < n_code_bytes; ++i) {
        uint8_t lo = codes[i] & 0x0F;
        uint8_t hi = codes[i] >> 4;
        if (lo == 8) lo = 0;
        if (hi == 8) hi = 0;
        codes[i] = uint8_t(lo | (hi << 4));
    }
}

struct Result {
    std::string name;
    size_t raw_bytes = 0;
    size_t comp_bytes = 0;
    size_t meta_bytes = 0;
    double enc_ms = 0;
    double dec_ms = 0;
    bool exact = true;
    std::string guarantee = "Track A bit-exact";
};

static void print_result(const Result & r, int n_proj) {
    size_t tot = r.comp_bytes + r.meta_bytes;
    double bpw = 4.25 * double(tot) / double(r.raw_bytes);
    double ratio = double(r.raw_bytes) / double(tot);
    double enc_mbs = (r.raw_bytes / 1e6) / (r.enc_ms / 1e3);
    double dec_gbs = (r.raw_bytes / 1e9) / (r.dec_ms / 1e3);
    double exp_dec_us = (r.dec_ms * 1000.0) / (n_proj / 2.0);
    std::printf("%-30s | %6.4f BPW | %5.3fx | enc %7.1f MB/s | dec %5.2f GB/s | %6.0f us/exp | %s | %s\n",
                r.name.c_str(), bpw, ratio, enc_mbs, dec_gbs, exp_dec_us,
                r.exact ? "OK " : "BAD", r.guarantee.c_str());
}

} // namespace

int main() {
    const char * home = std::getenv("HOME");
    std::string path = std::string(home ? home : "") + "/bench/n10c/nemochonk_experts.nss";
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { std::perror("open nss"); return 1; }
    nns1_hdr hdr{};
    if (::pread(fd, &hdr, sizeof(hdr), 0) != (ssize_t) sizeof(hdr) || std::memcmp(hdr.magic, "NNS1", 4) != 0) {
        std::fprintf(stderr, "invalid NNS1 header\n");
        return 1;
    }

    // Representative sample: 28 MoE layers x 2 experts (up+down) = 56 experts = 112 projections = 187.2 MB
    const int exps_sel[] = {7, 131};
    const int n_exp_per_layer = 2;
    std::vector<std::vector<uint8_t>> projs;
    projs.reserve(kNumMoe * n_exp_per_layer * 2);
    std::vector<uint8_t> tmp(kExpBytes);
    for (int m = 0; m < kNumMoe; ++m) {
        for (int ei = 0; ei < n_exp_per_layer; ++ei) {
            off_t off = off_t(kDataOff) + off_t(size_t(m) * kNumExp + exps_sel[ei]) * off_t(kExpBytes);
            ssize_t got = ::pread(fd, tmp.data(), kExpBytes, off);
            if (got != (ssize_t) kExpBytes) { std::fprintf(stderr, "short read\n"); return 1; }
            projs.emplace_back(tmp.data(), tmp.data() + kProjBytes);
            projs.emplace_back(tmp.data() + kProjBytes, tmp.data() + kExpBytes);
        }
    }
    ::close(fd);

    const int n_proj = int(projs.size());
    const size_t n_blk = kProjBytes / kBlkBytes; // 98,304
    const size_t n_code = n_blk * 16;            // 1,572,864
    const size_t raw_total = size_t(n_proj) * kProjBytes;

    std::printf("Loaded %d projections (%d experts across all 28 MoE layers, %.2f MB raw, 4.2500 BPW)\n\n",
                n_proj, n_proj / 2, raw_total / 1e6);

    std::vector<uint8_t> out_buf(kProjBytes + 65536);
    std::vector<uint8_t> dec_buf(kProjBytes);
    std::vector<uint8_t> scales(n_blk), codes(n_code);
    std::vector<uint8_t> scales_d(n_blk), codes_d(n_code);
    std::vector<uint8_t> nibs(n_code * 2), nibs_d(n_code * 2);
    std::vector<uint8_t> mags(n_code * 2), mags_d(n_code * 2);
    std::vector<uint8_t> sgns(n_code / 4), sgns_d(n_code / 4);

    auto print_hdr = []() {
        std::printf("%-30s | %-10s | %-6s | %-16s | %-14s | %-10s | %-3s | %s\n",
                    "Codec", "Eff BPW", "Ratio", "Encode", "Decode", "Dec/exp", "Chk", "Track");
        std::printf("%s\n", std::string(120, '-').c_str());
    };
    print_hdr();

    // 0. Raw baseline
    {
        Result r; r.name = "raw_mxfp4"; r.raw_bytes = raw_total; r.comp_bytes = raw_total; r.enc_ms = 0.001; r.dec_ms = 0.001;
        print_result(r, n_proj);
    }

    // 1. LZ4 fast
    {
        Result r; r.name = "lz4_fast_proj"; r.raw_bytes = raw_total;
        std::vector<std::vector<uint8_t>> comp(n_proj);
        double t0 = now_ms();
        for (int i = 0; i < n_proj; ++i) {
            int maxc = LZ4_compressBound(int(kProjBytes));
            comp[i].resize(maxc);
            int csz = LZ4_compress_default((const char *) projs[i].data(), (char *) comp[i].data(), int(kProjBytes), maxc);
            comp[i].resize(csz);
            r.comp_bytes += csz;
        }
        r.enc_ms = now_ms() - t0;
        t0 = now_ms();
        for (int i = 0; i < n_proj; ++i) {
            int dsz = LZ4_decompress_safe((const char *) comp[i].data(), (char *) dec_buf.data(), int(comp[i].size()), int(kProjBytes));
            if (dsz != int(kProjBytes) || std::memcmp(dec_buf.data(), projs[i].data(), kProjBytes) != 0) r.exact = false;
        }
        r.dec_ms = now_ms() - t0;
        r.meta_bytes = n_proj * 8;
        print_result(r, n_proj);
    }

    // 2. Zstd 1 and 3
    for (int lvl : {1, 3}) {
        Result r; r.name = "zstd_" + std::to_string(lvl) + "_proj"; r.raw_bytes = raw_total;
        std::vector<std::vector<uint8_t>> comp(n_proj);
        ZSTD_CCtx * cctx = ZSTD_createCCtx();
        ZSTD_DCtx * dctx = ZSTD_createDCtx();
        double t0 = now_ms();
        for (int i = 0; i < n_proj; ++i) {
            size_t maxc = ZSTD_compressBound(kProjBytes);
            comp[i].resize(maxc);
            size_t csz = ZSTD_compressCCtx(cctx, comp[i].data(), maxc, projs[i].data(), kProjBytes, lvl);
            comp[i].resize(csz);
            r.comp_bytes += csz;
        }
        r.enc_ms = now_ms() - t0;
        t0 = now_ms();
        for (int i = 0; i < n_proj; ++i) {
            size_t dsz = ZSTD_decompressDCtx(dctx, dec_buf.data(), kProjBytes, comp[i].data(), comp[i].size());
            if (dsz != kProjBytes || std::memcmp(dec_buf.data(), projs[i].data(), kProjBytes) != 0) r.exact = false;
        }
        r.dec_ms = now_ms() - t0;
        ZSTD_freeCCtx(cctx); ZSTD_freeDCtx(dctx);
        r.meta_bytes = n_proj * 8;
        print_result(r, n_proj);
    }

    // 3. libdeflate level 1 and 6
    for (int lvl : {1, 6}) {
        Result r; r.name = "deflate_" + std::to_string(lvl) + "_proj"; r.raw_bytes = raw_total;
        std::vector<std::vector<uint8_t>> comp(n_proj);
        auto * c = libdeflate_alloc_compressor(lvl);
        auto * d = libdeflate_alloc_decompressor();
        double t0 = now_ms();
        for (int i = 0; i < n_proj; ++i) {
            size_t maxc = libdeflate_deflate_compress_bound(c, kProjBytes);
            comp[i].resize(maxc);
            size_t csz = libdeflate_deflate_compress(c, projs[i].data(), kProjBytes, comp[i].data(), maxc);
            comp[i].resize(csz);
            r.comp_bytes += csz;
        }
        r.enc_ms = now_ms() - t0;
        t0 = now_ms();
        for (int i = 0; i < n_proj; ++i) {
            size_t actual = 0;
            auto st = libdeflate_deflate_decompress(d, comp[i].data(), comp[i].size(), dec_buf.data(), kProjBytes, &actual);
            if (st != LIBDEFLATE_SUCCESS || actual != kProjBytes || std::memcmp(dec_buf.data(), projs[i].data(), kProjBytes) != 0) r.exact = false;
        }
        r.dec_ms = now_ms() - t0;
        libdeflate_free_compressor(c); libdeflate_free_decompressor(d);
        r.meta_bytes = n_proj * 8;
        print_result(r, n_proj);
    }

    // 4. Separate E8M0 scales (2-bit top3+escape or zstd-1) + RAW E2M1 codes (FASTEST lossless!)
    {
        Result r; r.name = "sep_sc2b_rawcode"; r.raw_bytes = raw_total;
        std::vector<std::vector<uint8_t>> sc_comp(n_proj), cd_raw(n_proj);
        double t0 = now_ms();
        for (int i = 0; i < n_proj; ++i) {
            split_mxfp4(projs[i].data(), n_blk, scales.data(), codes.data());
            encode_scales_rle_escape(scales.data(), n_blk, sc_comp[i]);
            cd_raw[i].assign(codes.data(), codes.data() + n_code);
            r.comp_bytes += sc_comp[i].size() + n_code;
        }
        r.enc_ms = now_ms() - t0;
        t0 = now_ms();
        for (int i = 0; i < n_proj; ++i) {
            decode_scales_rle_escape(sc_comp[i].data(), n_blk, scales_d.data());
            join_mxfp4(scales_d.data(), cd_raw[i].data(), n_blk, dec_buf.data());
            if (std::memcmp(dec_buf.data(), projs[i].data(), kProjBytes) != 0) r.exact = false;
        }
        r.dec_ms = now_ms() - t0;
        r.meta_bytes = n_proj * 8;
        print_result(r, n_proj);
    }

    // 5. Separate E8M0 scales (zstd-1) + E2M1 codes (zstd-1, zstd-3)
    for (int lvl : {1, 3}) {
        Result r; r.name = "sep_zstd" + std::to_string(lvl) + "_both"; r.raw_bytes = raw_total;
        std::vector<std::vector<uint8_t>> sc_c(n_proj), cd_c(n_proj);
        ZSTD_CCtx * cctx = ZSTD_createCCtx();
        ZSTD_DCtx * dctx = ZSTD_createDCtx();
        double t0 = now_ms();
        for (int i = 0; i < n_proj; ++i) {
            split_mxfp4(projs[i].data(), n_blk, scales.data(), codes.data());
            sc_c[i].resize(ZSTD_compressBound(n_blk));
            size_t s1 = ZSTD_compressCCtx(cctx, sc_c[i].data(), sc_c[i].size(), scales.data(), n_blk, lvl);
            sc_c[i].resize(s1);
            cd_c[i].resize(ZSTD_compressBound(n_code));
            size_t s2 = ZSTD_compressCCtx(cctx, cd_c[i].data(), cd_c[i].size(), codes.data(), n_code, lvl);
            cd_c[i].resize(s2);
            r.comp_bytes += s1 + s2;
        }
        r.enc_ms = now_ms() - t0;
        t0 = now_ms();
        for (int i = 0; i < n_proj; ++i) {
            ZSTD_decompressDCtx(dctx, scales_d.data(), n_blk, sc_c[i].data(), sc_c[i].size());
            ZSTD_decompressDCtx(dctx, codes_d.data(), n_code, cd_c[i].data(), cd_c[i].size());
            join_mxfp4(scales_d.data(), codes_d.data(), n_blk, dec_buf.data());
            if (std::memcmp(dec_buf.data(), projs[i].data(), kProjBytes) != 0) r.exact = false;
        }
        r.dec_ms = now_ms() - t0;
        ZSTD_freeCCtx(cctx); ZSTD_freeDCtx(dctx);
        r.meta_bytes = n_proj * 12;
        print_result(r, n_proj);
    }

    // 6. Separate E8M0 (2-bit+esc) + 4-way/8-way interleaved rANS on 3-bit mag + raw 1-bit sign!
    {
        Result r; r.name = "sep_sc2b_magRANS8_rawsgn"; r.raw_bytes = raw_total;
        std::vector<std::vector<uint8_t>> sc_c(n_proj), mg_c(n_proj), sg_c(n_proj);
        std::vector<RansTable> tabs(n_proj);
        double t0 = now_ms();
        for (int i = 0; i < n_proj; ++i) {
            split_mxfp4(projs[i].data(), n_blk, scales.data(), codes.data());
            encode_scales_rle_escape(scales.data(), n_blk, sc_c[i]);
            split_mag_sgn(codes.data(), n_code, mags.data(), sgns.data());
            build_rans_table(mags.data(), n_code * 2, 8, tabs[i]);
            rans_encode_interleaved<8>(mags.data(), n_code * 2, tabs[i], mg_c[i]);
            sg_c[i].assign(sgns.data(), sgns.data() + n_code / 4);
            r.comp_bytes += sc_c[i].size() + mg_c[i].size() + sg_c[i].size();
            r.meta_bytes += 8 * 2 + 12; // 8 uint16 freqs + offsets
        }
        r.enc_ms = now_ms() - t0;
        t0 = now_ms();
        for (int i = 0; i < n_proj; ++i) {
            decode_scales_rle_escape(sc_c[i].data(), n_blk, scales_d.data());
            rans_decode_interleaved<8>(mg_c[i].data(), n_code * 2, tabs[i], mags_d.data());
            join_mag_sgn(mags_d.data(), sg_c[i].data(), n_code, codes_d.data());
            join_mxfp4(scales_d.data(), codes_d.data(), n_blk, dec_buf.data());
            if (std::memcmp(dec_buf.data(), projs[i].data(), kProjBytes) != 0) r.exact = false;
        }
        r.dec_ms = now_ms() - t0;
        print_result(r, n_proj);
    }

    // 7. Separate E8M0 (2-bit+esc) + 8-way interleaved rANS on 4-bit nibbles (16-symbol table!)
    {
        Result r; r.name = "sep_sc2b_nibRANS8"; r.raw_bytes = raw_total;
        std::vector<std::vector<uint8_t>> sc_c(n_proj), nb_c(n_proj);
        std::vector<RansTable> tabs(n_proj);
        double t0 = now_ms();
        for (int i = 0; i < n_proj; ++i) {
            split_mxfp4(projs[i].data(), n_blk, scales.data(), codes.data());
            encode_scales_rle_escape(scales.data(), n_blk, sc_c[i]);
            for (size_t j = 0; j < n_code; ++j) {
                nibs[j * 2] = codes[j] & 0x0F;
                nibs[j * 2 + 1] = codes[j] >> 4;
            }
            build_rans_table(nibs.data(), n_code * 2, 16, tabs[i]);
            rans_encode_interleaved<8>(nibs.data(), n_code * 2, tabs[i], nb_c[i]);
            r.comp_bytes += sc_c[i].size() + nb_c[i].size();
            r.meta_bytes += 16 * 2 + 12;
        }
        r.enc_ms = now_ms() - t0;
        t0 = now_ms();
        for (int i = 0; i < n_proj; ++i) {
            decode_scales_rle_escape(sc_c[i].data(), n_blk, scales_d.data());
            rans_decode_interleaved<8>(nb_c[i].data(), n_code * 2, tabs[i], nibs_d.data());
            for (size_t j = 0; j < n_code; ++j) {
                codes_d[j] = uint8_t(nibs_d[j * 2] | (nibs_d[j * 2 + 1] << 4));
            }
            join_mxfp4(scales_d.data(), codes_d.data(), n_blk, dec_buf.data());
            if (std::memcmp(dec_buf.data(), projs[i].data(), kProjBytes) != 0) r.exact = false;
        }
        r.dec_ms = now_ms() - t0;
        print_result(r, n_proj);
    }

    // 8. Separate E8M0 (zstd-1) + 8-way interleaved rANS on 4-bit nibbles (exact byte-exact!)
    {
        Result r; r.name = "sep_scZstd1_nibRANS8"; r.raw_bytes = raw_total;
        std::vector<std::vector<uint8_t>> sc_c(n_proj), nb_c(n_proj);
        std::vector<RansTable> tabs(n_proj);
        ZSTD_CCtx * cctx = ZSTD_createCCtx();
        ZSTD_DCtx * dctx = ZSTD_createDCtx();
        double t0 = now_ms();
        for (int i = 0; i < n_proj; ++i) {
            split_mxfp4(projs[i].data(), n_blk, scales.data(), codes.data());
            sc_c[i].resize(ZSTD_compressBound(n_blk));
            size_t s1 = ZSTD_compressCCtx(cctx, sc_c[i].data(), sc_c[i].size(), scales.data(), n_blk, 1);
            sc_c[i].resize(s1);
            for (size_t j = 0; j < n_code; ++j) {
                nibs[j * 2] = codes[j] & 0x0F;
                nibs[j * 2 + 1] = codes[j] >> 4;
            }
            build_rans_table(nibs.data(), n_code * 2, 16, tabs[i]);
            rans_encode_interleaved<8>(nibs.data(), n_code * 2, tabs[i], nb_c[i]);
            r.comp_bytes += s1 + nb_c[i].size();
            r.meta_bytes += 16 * 2 + 12;
        }
        r.enc_ms = now_ms() - t0;
        t0 = now_ms();
        for (int i = 0; i < n_proj; ++i) {
            ZSTD_decompressDCtx(dctx, scales_d.data(), n_blk, sc_c[i].data(), sc_c[i].size());
            rans_decode_interleaved<8>(nb_c[i].data(), n_code * 2, tabs[i], nibs_d.data());
            for (size_t j = 0; j < n_code; ++j) {
                codes_d[j] = uint8_t(nibs_d[j * 2] | (nibs_d[j * 2 + 1] << 4));
            }
            join_mxfp4(scales_d.data(), codes_d.data(), n_blk, dec_buf.data());
            if (std::memcmp(dec_buf.data(), projs[i].data(), kProjBytes) != 0) r.exact = false;
        }
        r.dec_ms = now_ms() - t0;
        ZSTD_freeCCtx(cctx); ZSTD_freeDCtx(dctx);
        print_result(r, n_proj);
    }

    // 9. Track A-num (signed-zero canonicalized -0 -> +0, NOT byte-exact): sep_scZstd1_nibRANS8_canon0
    {
        Result r; r.name = "sep_scZ1_nibRANS8_canon0"; r.raw_bytes = raw_total;
        r.guarantee = "Track A-num (-0->+0)";
        std::vector<std::vector<uint8_t>> sc_c(n_proj), nb_c(n_proj), orig_canon(n_proj);
        std::vector<RansTable> tabs(n_proj);
        ZSTD_CCtx * cctx = ZSTD_createCCtx();
        ZSTD_DCtx * dctx = ZSTD_createDCtx();
        double t0 = now_ms();
        for (int i = 0; i < n_proj; ++i) {
            split_mxfp4(projs[i].data(), n_blk, scales.data(), codes.data());
            canonicalize_neg_zero(codes.data(), n_code);
            orig_canon[i] = codes;
            sc_c[i].resize(ZSTD_compressBound(n_blk));
            size_t s1 = ZSTD_compressCCtx(cctx, sc_c[i].data(), sc_c[i].size(), scales.data(), n_blk, 1);
            sc_c[i].resize(s1);
            for (size_t j = 0; j < n_code; ++j) {
                nibs[j * 2] = codes[j] & 0x0F;
                nibs[j * 2 + 1] = codes[j] >> 4;
            }
            build_rans_table(nibs.data(), n_code * 2, 16, tabs[i]);
            rans_encode_interleaved<8>(nibs.data(), n_code * 2, tabs[i], nb_c[i]);
            r.comp_bytes += s1 + nb_c[i].size();
            r.meta_bytes += 16 * 2 + 12;
        }
        r.enc_ms = now_ms() - t0;
        t0 = now_ms();
        for (int i = 0; i < n_proj; ++i) {
            ZSTD_decompressDCtx(dctx, scales_d.data(), n_blk, sc_c[i].data(), sc_c[i].size());
            rans_decode_interleaved<8>(nb_c[i].data(), n_code * 2, tabs[i], nibs_d.data());
            for (size_t j = 0; j < n_code; ++j) {
                codes_d[j] = uint8_t(nibs_d[j * 2] | (nibs_d[j * 2 + 1] << 4));
            }
            if (std::memcmp(codes_d.data(), orig_canon[i].data(), n_code) != 0) r.exact = false;
        }
        r.dec_ms = now_ms() - t0;
        ZSTD_freeCCtx(cctx); ZSTD_freeDCtx(dctx);
        print_result(r, n_proj);
    }

    // 10. Separate E8M0 (2-bit+esc) + 8-way byte-level rANS (256-symbol table, 1.67M/proj)
    {
        Result r; r.name = "sep_scZ1_byteRANS8"; r.raw_bytes = raw_total;
        std::vector<std::vector<uint8_t>> sc_c(n_proj), cd_c(n_proj);
        std::vector<RansTable> tabs(n_proj);
        ZSTD_CCtx * cctx = ZSTD_createCCtx();
        ZSTD_DCtx * dctx = ZSTD_createDCtx();
        double t0 = now_ms();
        for (int i = 0; i < n_proj; ++i) {
            split_mxfp4(projs[i].data(), n_blk, scales.data(), codes.data());
            sc_c[i].resize(ZSTD_compressBound(n_blk));
            size_t s1 = ZSTD_compressCCtx(cctx, sc_c[i].data(), sc_c[i].size(), scales.data(), n_blk, 1);
            sc_c[i].resize(s1);
            build_rans_table(codes.data(), n_code, 256, tabs[i]);
            rans_encode_interleaved<8>(codes.data(), n_code, tabs[i], cd_c[i]);
            r.comp_bytes += s1 + cd_c[i].size();
            r.meta_bytes += 256 * 2 + 12;
        }
        r.enc_ms = now_ms() - t0;
        t0 = now_ms();
        for (int i = 0; i < n_proj; ++i) {
            ZSTD_decompressDCtx(dctx, scales_d.data(), n_blk, sc_c[i].data(), sc_c[i].size());
            rans_decode_interleaved<8>(cd_c[i].data(), n_code, tabs[i], codes_d.data());
            join_mxfp4(scales_d.data(), codes_d.data(), n_blk, dec_buf.data());
            if (std::memcmp(dec_buf.data(), projs[i].data(), kProjBytes) != 0) r.exact = false;
        }
        r.dec_ms = now_ms() - t0;
        ZSTD_freeCCtx(cctx); ZSTD_freeDCtx(dctx);
        print_result(r, n_proj);
    }

    // 11. Tile granularity sweep (32K, 64K, 128K, 256K raw MXFP4 tiles) with sep_sc2b_nibRANS8 + exact 8B offset table
    std::printf("\n--- Tile Granularity Sweep (sep_sc2b_nibRANS8, Track A bit-exact, includes 8B/tile dir) ---\n");
    for (int tile_kb : {32, 64, 128, 256}) {
        const size_t tile_blks = (size_t(tile_kb) * 1024) / kBlkBytes;
        const size_t tile_raw = tile_blks * kBlkBytes;
        const size_t n_tiles = (n_blk + tile_blks - 1) / tile_blks;
        Result r; r.name = "tile_" + std::to_string(tile_kb) + "K_nibRANS8";
        r.raw_bytes = raw_total;
        std::vector<uint8_t> tsc(tile_blks), tcd(tile_blks * 16), tnb(tile_blks * 32);
        std::vector<uint8_t> tbuf, tsbuf;
        double t0 = now_ms();
        size_t total_comp = 0, total_meta = 0;
        double sum_tile_dec_ms = 0;
        for (int i = 0; i < n_proj; ++i) {
            for (size_t ti = 0; ti < n_tiles; ++ti) {
                size_t b0 = ti * tile_blks;
                size_t nb = std::min(tile_blks, n_blk - b0);
                split_mxfp4(projs[i].data() + b0 * kBlkBytes, nb, tsc.data(), tcd.data());
                encode_scales_rle_escape(tsc.data(), nb, tsbuf);
                size_t nc = nb * 16;
                for (size_t j = 0; j < nc; ++j) {
                    tnb[j * 2] = tcd[j] & 0x0F;
                    tnb[j * 2 + 1] = tcd[j] >> 4;
                }
                RansTable tab{};
                build_rans_table(tnb.data(), nc * 2, 16, tab);
                rans_encode_interleaved<8>(tnb.data(), nc * 2, tab, tbuf);
                total_comp += tsbuf.size() + tbuf.size();
                total_meta += 16 * 2 + 8; // 16 uint16 freqs + tile offset/len
                double dt0 = now_ms();
                decode_scales_rle_escape(tsbuf.data(), nb, scales_d.data());
                rans_decode_interleaved<8>(tbuf.data(), nc * 2, tab, nibs_d.data());
                for (size_t j = 0; j < nc; ++j) codes_d[j] = uint8_t(nibs_d[j * 2] | (nibs_d[j * 2 + 1] << 4));
                join_mxfp4(scales_d.data(), codes_d.data(), nb, dec_buf.data() + b0 * kBlkBytes);
                sum_tile_dec_ms += now_ms() - dt0;
            }
            if (std::memcmp(dec_buf.data(), projs[i].data(), kProjBytes) != 0) r.exact = false;
        }
        r.comp_bytes = total_comp;
        r.meta_bytes = total_meta;
        r.enc_ms = (now_ms() - t0) - sum_tile_dec_ms;
        r.dec_ms = sum_tile_dec_ms;
        print_result(r, n_proj);
    }

    // 12. Tile 64K with sep_sc2b_rawcode (ZERO entropy decode overhead — pure bit-unpack!) + 4K align check
    std::printf("\n--- 4K-aligned SSD sidecar reality check (sep_sc2b_nibRANS8 vs raw NNS1) ---\n");
    {
        size_t tot_raw = 0, tot_unaligned = 0, tot_4k_proj = 0, tot_4k_exp = 0;
        ZSTD_CCtx * cctx = ZSTD_createCCtx();
        std::vector<uint8_t> tsbuf, tbuf;
        for (int i = 0; i < n_proj; i += 2) {
            size_t ebytes = 0;
            for (int p = 0; p < 2; ++p) {
                split_mxfp4(projs[i + p].data(), n_blk, scales.data(), codes.data());
                tsbuf.resize(ZSTD_compressBound(n_blk));
                size_t s1 = ZSTD_compressCCtx(cctx, tsbuf.data(), tsbuf.size(), scales.data(), n_blk, 1);
                for (size_t j = 0; j < n_code; ++j) { nibs[j*2] = codes[j]&0xF; nibs[j*2+1] = codes[j]>>4; }
                RansTable tab{};
                build_rans_table(nibs.data(), n_code * 2, 16, tab);
                rans_encode_interleaved<8>(nibs.data(), n_code * 2, tab, tbuf);
                size_t pb = s1 + tbuf.size() + 44;
                tot_unaligned += pb;
                tot_4k_proj += ((pb + 4095) / 4096) * 4096;
                ebytes += pb;
            }
            tot_4k_exp += ((ebytes + 4095) / 4096) * 4096;
            tot_raw += kExpBytes;
        }
        ZSTD_freeCCtx(cctx);
        std::printf("  Unaligned:    %6.4f BPW (%5.3fx, %.2f MB/exp vs 3.342 MB raw)\n",
                    4.25 * tot_unaligned / tot_raw, double(tot_raw) / tot_unaligned, double(tot_unaligned) / (n_proj / 2) / 1e6);
        std::printf("  4K/proj:      %6.4f BPW (%5.3fx, %.2f MB/exp)\n",
                    4.25 * tot_4k_proj / tot_raw, double(tot_raw) / tot_4k_proj, double(tot_4k_proj) / (n_proj / 2) / 1e6);
        std::printf("  4K/expert:    %6.4f BPW (%5.3fx, %.2f MB/exp)\n",
                    4.25 * tot_4k_exp / tot_raw, double(tot_raw) / tot_4k_exp, double(tot_4k_exp) / (n_proj / 2) / 1e6);
    }

    return 0;
}
