// Q04 joint-block rANS codec (standalone). Reuses N02/N04 12-bit byte rANS model logic.
// Contexts: scale = left-block scale bin (6). magnitude = scalebin(6) x channel(8) x joint-block state(10).
// Block state (seen-before-position): no 6/7 yet -> deadline bucket by remaining slots (5 states);
//   only 6 seen -> count of 6 clipped (2 states); 7 seen -> count of 7 clipped (3 states).
// Signs are a raw literal plane (4 B/block). Channels: up from decoded row scales (free);
// down per-column 3-bit classes transmitted (1536 B/projection).
// Modes (stdin: offset width test): 0=train accumulate (frozen tables), 1=frozen-table encode,
// 2=per-record-table encode. Frozen tables are a per-(layer,projection) group file charged once.
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>
#include <zstd.h>

using bytes = std::vector<uint8_t>;
using timer = std::chrono::steady_clock;
constexpr int blocks = 98304;
constexpr int weights = blocks * 32;
constexpr unsigned bits = 12;
constexpr unsigned total = 1 << bits;
constexpr unsigned lower = 1 << 23;
constexpr int nscale_ctx = 6;          // leftbin 0..4 + 5 first-in-row
constexpr int scalebin_n = 6;          // clip(e-118,0,5)
constexpr int channel_n = 8;
constexpr int blockstate_n = 10;
constexpr int nmag = scalebin_n * channel_n * blockstate_n;  // 480

static void align_to(bytes & dst, size_t n) { dst.resize((dst.size() + n - 1) / n * n); }
static void put(bytes & dst, size_t pos, uint32_t x) { std::memcpy(dst.data() + pos, &x, 4); }
static uint32_t get(const bytes & src, size_t pos) { uint32_t x; std::memcpy(&x, src.data() + pos, 4); return x; }

struct model {
    uint32_t counts[256] = {};
    uint16_t freq[256] = {};
    uint16_t start[256] = {};
    uint8_t lookup[total];
    void init(int n) {
        int pos = 0;
        for (int i = 0; i < n; ++i) { start[i] = pos; std::fill_n(lookup + pos, freq[i], i); pos += freq[i]; }
        if (pos != (int)total) { std::cerr << "freq sum " << pos << "\n"; std::abort(); }
    }
    // N02 save(): proportional quantisation, every used symbol >=1.
    void save(bytes & dst, int n) {
        uint32_t sum = 0, used = 0;
        for (int i = 0; i < n; ++i) { sum += counts[i]; used += counts[i] != 0; }
        uint64_t acc = 0;
        for (int i = 0; i < n; ++i) {
            if (!counts[i]) { freq[i] = 0; continue; }
            const uint64_t next = acc + uint64_t(counts[i]) * (total - used);
            freq[i] = 1 + next / sum - acc / sum; acc = next;
        }
        if (!sum) freq[0] = total;
        const auto * p = reinterpret_cast<const uint8_t *>(freq);
        dst.insert(dst.end(), p, p + 2 * n);
        init(n);
    }
    void encode(bytes & dst, uint32_t & x, unsigned s) const {
        const unsigned f = freq[s];
        if (!f) { std::cerr << "zero freq symbol " << s << "\n"; std::abort(); }
        while (x >= ((lower >> bits) << 8) * f) { dst.push_back(uint8_t(x)); x >>= 8; }
        x = (x / f << bits) + x % f + start[s];
    }
    uint8_t decode(const bytes & src, size_t & pos, uint32_t & x) const {
        const unsigned rem = x & (total - 1);
        const uint8_t s = lookup[rem];
        x = freq[s] * (x >> bits) + rem - start[s];
        while (x < lower) x = (x << 8) | src[--pos];
        return s;
    }
};

int magf(const uint8_t * p, int i) { return (p[1 + i % 16] >> (i >= 16 ? 4 : 0)) & 7; }
int scalebin(int e) { return std::clamp(e - 118, 0, 5); }
int leftctx(const bytes & raw, int w, int b) {
    int bpr = w / 32;
    if (b % bpr == 0) return 5;
    return std::clamp(int(raw[17 * (b - 1)]) - 118, 0, 4);
}
int blockstate(int seen6, int seen7, int i) {
    int rem = 31 - i;
    if (seen7 == 0 && seen6 == 0) return rem >= 8 ? 0 : rem >= 4 ? 1 : rem >= 2 ? 2 : rem >= 1 ? 3 : 4;
    if (seen7 == 0) return seen6 == 1 ? 5 : 6;
    return seen7 == 1 ? 7 : seen7 == 2 ? 8 : 9;
}
int magctx(int e, int ch, int st) { return (scalebin(e) * channel_n + ch) * blockstate_n + st; }

// N04 channel classes. w=768: row class from scale sums. w=4096: column class from mag sums.
bytes classes(const bytes & raw, int width) {
    bytes out(4096);
    if (width == 4096) {
        std::array<int, 4096> sums{};
        for (int b = 0; b < blocks; ++b)
            for (int i = 0; i < 32; ++i) sums[(b * 32 + i) % width] += magf(&raw[b * 17], i);
        for (int j = 0; j < 4096; ++j)
            for (int cut : {25, 160, 245, 275, 300, 325, 355}) out[j] += 100 * sums[j] >= 768 * cut;
    } else {
        for (int row = 0; row < 4096; ++row) {
            int sum = 0;
            for (int j = 0; j < 24; ++j) sum += raw[17 * (24 * row + j)];
            for (int cut : {118 * 24, 119 * 24 + 16, 120 * 24, 120 * 24 + 4, 120 * 24 + 8, 120 * 24 + 12, 120 * 24 + 16})
                out[row] += sum >= cut;
        }
    }
    return out;
}
int chanof(const bytes & cls, int w, int b, int i) {
    return w == 768 ? cls[b / 24] : cls[(32 * b + i) % 4096];
}

using scale_counts = std::array<std::array<uint32_t, 256>, nscale_ctx>;
using mag_counts = std::array<std::array<uint32_t, 8>, nmag>;

void collect(const bytes & raw, int w, const bytes & cls, scale_counts & sh, mag_counts * mh) {
    for (int b = 0; b < blocks; ++b) {
        const auto * p = &raw[17 * b];
        ++sh[leftctx(raw, w, b)][p[0]];
        if (!mh) continue;
        int seen6 = 0, seen7 = 0;
        for (int i = 0; i < 32; ++i) {
            int m = magf(p, i);
            ++(*mh)[magctx(p[0], chanof(cls, w, b, i), blockstate(seen6, seen7, i))][m];
            seen6 += m == 6; seen7 += m == 7;
        }
    }
}

// Frozen scale quantisation: smoothed proportional allocation to 4096, min 1 for count>=20.
// Symbols with freq 0 are forbidden; encoder falls back to per-record scale tables for such records.
void build_frozen_scale(const scale_counts & sc, std::vector<model> & mods) {
    mods.assign(nscale_ctx, model{});
    for (int c = 0; c < nscale_ctx; ++c) {
        double sum = 0; for (int i = 0; i < 256; ++i) sum += sc[c][i] + 0.5;
        std::vector<double> want(256);
        int alloc = 0;
        for (int i = 0; i < 256; ++i) {
            want[i] = (sc[c][i] + 0.5) / sum * total;
            mods[c].freq[i] = uint16_t(want[i]);
            if (sc[c][i] >= 20 && mods[c].freq[i] < 1) mods[c].freq[i] = 1;
            alloc += mods[c].freq[i];
        }
        // adjust to exactly total, largest remainder / largest freq first
        std::vector<int> ord(256); for (int i = 0; i < 256; ++i) ord[i] = i;
        if (alloc < (int)total) {
            std::sort(ord.begin(), ord.end(), [&](int a, int b2) { return (want[a] - mods[c].freq[a]) > (want[b2] - mods[c].freq[b2]); });
            for (int i = 0; alloc < (int)total; ++i) { mods[c].freq[ord[i % 256]]++; alloc++; }
        } else {
            std::sort(ord.begin(), ord.end(), [&](int a, int b2) { return mods[c].freq[a] > mods[c].freq[b2]; });
            for (int i = 0; alloc > (int)total; ++i) { int s = ord[i % 256]; if (mods[c].freq[s] > 1) { mods[c].freq[s]--; alloc--; } }
        }
        for (int i = 0; i < 256; ++i) mods[c].counts[i] = sc[c][i];
        mods[c].init(256);
    }
}

bytes zcompress(const bytes & src) {
    bytes out(ZSTD_compressBound(src.size()));
    size_t n = ZSTD_compress(out.data(), out.size(), src.data(), src.size(), 1);
    assert(!ZSTD_isError(n)); out.resize(n); return out;
}
bytes zdecompress(const bytes & src, size_t expect) {
    bytes out(expect);
    size_t n = ZSTD_decompress(out.data(), out.size(), src.data(), src.size());
    if (n != expect) { std::cerr << "zstd decompress " << n << " != " << expect << "\n"; std::abort(); }
    return out;
}

// Frozen globals (built from train counts)
scale_counts g_sc{};
mag_counts g_mc{};
std::vector<model> g_scale, g_mag;
bool g_built = false;
size_t g_frozen_zstd = 0;

void build_frozen() {
    build_frozen_scale(g_sc, g_scale);
    g_mag.assign(nmag, model{});
    bytes freqs;
    for (int j = 0; j < nmag; ++j) {
        for (int i = 0; i < 8; ++i) g_mag[j].counts[i] = g_mc[j][i] + 4;  // smoothing: all mags encodable
        g_mag[j].save(freqs, 8);
    }
    bytes sfreqs;
    for (int j = 0; j < nscale_ctx; ++j) {
        const auto * p = reinterpret_cast<const uint8_t *>(g_scale[j].freq);
        sfreqs.insert(sfreqs.end(), p, p + 512);
    }
    bytes all = freqs; all.insert(all.end(), sfreqs.begin(), sfreqs.end());
    g_frozen_zstd = zcompress(all).size();
    g_built = true;
}

// pack: embedded = [mag blob if embed_mag][scale blob if embed_scale] already zstd-compressed parts concatenated with lengths in header.
struct PackInfo { size_t total_with_dir = 0, unpadded = 0, padding = 0, embedded = 0, channel = 0, signs = 0, rans = 0; };

bytes pack(const bytes & raw, int w, const bytes & cls, const std::vector<model> & smods,
           const std::vector<model> & mmods, uint32_t flags, const bytes & emb_mag, const bytes & emb_scale,
           PackInfo & info) {
    bytes dst(32);
    dst.reserve(raw.size() + 65536);
    size_t channel_bytes = (w == 4096) ? 1536 : 0;
    if (w == 4096) {
        for (int j = 0; j < 4096; j += 8) {
            unsigned v = 0;
            for (int i = 0; i < 8; ++i) v |= cls[j + i] << (3 * i);
            for (int i = 0; i < 3; ++i) dst.push_back(uint8_t(v >> (8 * i)));
        }
    }
    // rebuild with embedded blobs right after header: easier to assemble prefix then payload
    // dst currently: 32B header + channel. We need layout: header | emb_mag | emb_scale | channel | signs | rans
    // Reconstruct:
    bytes chan(dst.begin() + 32, dst.end());
    dst.resize(32);
    dst.insert(dst.end(), emb_mag.begin(), emb_mag.end());
    dst.insert(dst.end(), emb_scale.begin(), emb_scale.end());
    dst.insert(dst.end(), chan.begin(), chan.end());
    const size_t signs_off = dst.size();
    dst.resize(signs_off + weights / 8);
    uint32_t x = lower;
    for (int b = blocks - 1; b >= 0; --b) {
        const auto * p = &raw[17 * b];
        int ctxs[32], ms[32]; uint32_t mask = 0; int seen6 = 0, seen7 = 0;
        for (int i = 0; i < 32; ++i) {
            int m = magf(p, i); ms[i] = m;
            ctxs[i] = magctx(p[0], chanof(cls, w, b, i), blockstate(seen6, seen7, i));
            seen6 += m == 6; seen7 += m == 7;
            mask |= uint32_t((p[1 + i % 16] >> (i < 16 ? 3 : 7)) & 1) << i;
        }
        put(dst, signs_off + 4 * b, mask);
        for (int i = 31; i >= 0; --i) mmods[ctxs[i]].encode(dst, x, ms[i]);
    }
    for (int b = blocks - 1; b >= 0; --b) {
        const auto * p = &raw[17 * b];
        smods[leftctx(raw, w, b)].encode(dst, x, p[0]);
    }
    put(dst, 0, flags);
    put(dst, 4, uint32_t(w));
    put(dst, 8, uint32_t(dst.size()));
    put(dst, 12, x);
    put(dst, 16, uint32_t(emb_mag.size()));
    put(dst, 20, uint32_t(emb_scale.size()));
    put(dst, 24, uint32_t(signs_off));
    put(dst, 28, 0);
    info.unpadded = dst.size();
    align_to(dst, 128);
    info.padding = dst.size() - info.unpadded;
    info.total_with_dir = dst.size() + 16;
    info.embedded = emb_mag.size() + emb_scale.size();
    info.channel = channel_bytes;
    info.signs = weights / 8;
    info.rans = info.unpadded - 32 - info.embedded - info.channel - info.signs;
    return dst;
}

bytes unpack(const bytes & src, bool frozen, const bytes * labels = nullptr) {
    uint32_t flags = get(src, 0), w = get(src, 4);
    size_t end = get(src, 8); uint32_t x = get(src, 12);
    size_t emb_mag_len = get(src, 16), emb_scale_len = get(src, 20), signs_off = get(src, 24);
    std::vector<model> smods, mmods;
    const uint8_t * mp = src.data() + 32;
    if (flags & 2) {
        bytes f = zdecompress(bytes(mp, mp + emb_mag_len), nmag * 16);
        mmods.assign(nmag, model{});
        const uint16_t * fp = reinterpret_cast<const uint16_t *>(f.data());
        for (int j = 0; j < nmag; ++j) { std::memcpy(mmods[j].freq, fp + j * 8, 16); mmods[j].init(8); }
    } else {
        if (!frozen || !g_built) { std::cerr << "frozen mag tables missing in decoder\n"; std::abort(); }
        mmods = g_mag;
    }
    mp += emb_mag_len;
    if (flags & 1) {
        bytes f = zdecompress(bytes(mp, mp + emb_scale_len), nscale_ctx * 512);
        smods.assign(nscale_ctx, model{});
        const uint16_t * fp = reinterpret_cast<const uint16_t *>(f.data());
        for (int j = 0; j < nscale_ctx; ++j) { std::memcpy(smods[j].freq, fp + j * 256, 512); smods[j].init(256); }
    } else {
        if (!frozen || !g_built) { std::cerr << "frozen scale tables missing in decoder\n"; std::abort(); }
        smods = g_scale;
    }
    size_t off = 32 + emb_mag_len + emb_scale_len;
    bytes raw(blocks * 17, 0);
    // scales forward (leftctx needs previous decoded scale)
    {
        std::vector<int> prevctx(blocks);
        // leftctx on partially decoded raw: previous block scale set, serves>
        for (int b = 0; b < blocks; ++b) {
            int bpr = int(w) / 32;
            int c = (b % bpr == 0) ? 5 : std::clamp(int(raw[17 * (b - 1)]) - 118, 0, 4);
            raw[17 * b] = smods[c].decode(src, end, x);
        }
    }
    bytes cls;
    if (labels) {
        cls = *labels;
    } else if (w == 768) {
        cls = classes(raw, 768);  // uses scales only
    } else {
        cls.resize(4096);
        size_t o = off;
        for (int j = 0; j < 4096; j += 8) {
            unsigned v = src[o] | (src[o + 1] << 8) | (src[o + 2] << 16); o += 3;
            for (int i = 0; i < 8; ++i) cls[j + i] = (v >> (3 * i)) & 7;
        }
    }
    for (int b = 0; b < blocks; ++b) {
        auto * p = &raw[17 * b];
        int seen6 = 0, seen7 = 0;
        uint32_t mask = get(src, signs_off + 4 * b);
        for (int i = 0; i < 32; ++i) {
            int m = mmods[magctx(p[0], chanof(cls, int(w), b, i), blockstate(seen6, seen7, i))].decode(src, end, x);
            seen6 += m == 6; seen7 += m == 7;
            p[1 + i % 16] |= uint8_t((m | (((mask >> i) & 1) << 3)) << (i < 16 ? 0 : 4));
        }
    }
    if (x != lower || end != signs_off + weights/8) { std::cerr << "stream state mismatch x=" << x << " end=" << end << " signs=" << signs_off << "\n"; std::abort(); }
    return raw;
}

#ifndef Q04_NO_MAIN
int main(int argc, char ** argv) {
    if (argc != 2) return 1;
    std::ifstream f(argv[1], std::ios::binary);
    std::cout << std::setprecision(12);
    size_t offset; int w, test;
    uint64_t mism = 0;
    bool frozen_announced = false;
    while (std::cin >> offset >> w >> test) {
        bytes raw(blocks * 17);
        if ((w != 768 && w != 4096) || !f.seekg(offset).read(reinterpret_cast<char *>(raw.data()), raw.size())) return 2;
        auto cls = classes(raw, w);
        if (test == 0) {
            collect(raw, w, cls, g_sc, &g_mc);
            continue;
        }
        if (test == 4) {  // frozen CE (smoothed pre-quantisation probabilities), no encoding
            static double mlp[nmag][8]; static double slp[nscale_ctx][256]; static bool ceinit = false;
            if (!ceinit) {
                for (int j = 0; j < nmag; ++j) { double s = 0; for (int i = 0; i < 8; ++i) s += g_mc[j][i] + 4; for (int i = 0; i < 8; ++i) mlp[j][i] = std::log2((g_mc[j][i] + 4) / s); }
                for (int j = 0; j < nscale_ctx; ++j) { double s = 0; for (int i = 0; i < 256; ++i) s += g_sc[j][i] + 0.5; for (int i = 0; i < 256; ++i) slp[j][i] = std::log2((g_sc[j][i] + 0.5) / s); }
                ceinit = true;
            }
            double mb = 0, sb = 0;
            for (int b = 0; b < blocks; ++b) {
                const auto * pp = &raw[17 * b];
                sb -= slp[leftctx(raw, w, b)][pp[0]];
                int s6 = 0, s7 = 0;
                for (int i = 0; i < 32; ++i) { int m = magf(pp, i); mb -= mlp[magctx(pp[0], chanof(cls, w, b, i), blockstate(s6, s7, i))][m]; s6 += m == 6; s7 += m == 7; }
            }
            std::cout << (weights + mb + sb) / weights << ' ' << mb / weights << ' ' << sb / blocks << "\n";
            std::cout.flush();
            continue;
        }
        bytes buf; PackInfo info{};
        auto t0 = timer::now();
        size_t frozen_charge = 0;
        if (test == 1) {
            if (!g_built) build_frozen();
            if (!frozen_announced) { frozen_charge = g_frozen_zstd; frozen_announced = true; }
            // scale fallback check
            bool fb = false;
            for (int b = 0; b < blocks && !fb; ++b)
                if (!g_scale[leftctx(raw, w, b)].freq[raw[17 * b]]) fb = true;
            bytes emb_mag, emb_scale; uint32_t flags = 0;
            std::vector<model> smods = g_scale;
            if (fb) {
                flags |= 1;
                scale_counts sh{}; collect(raw, w, cls, sh, nullptr);
                std::vector<model> pm(nscale_ctx); bytes fr;
                for (int j = 0; j < nscale_ctx; ++j) { std::memcpy(pm[j].counts, sh[j].data(), 1024); pm[j].save(fr, 256); }
                smods = pm; emb_scale = zcompress(fr);
            }
            buf = pack(raw, w, cls, smods, g_mag, flags, emb_mag, emb_scale, info);
        } else if (test == 2) {
            uint32_t flags = 3;
            scale_counts sh{}; mag_counts mh{};
            collect(raw, w, cls, sh, &mh);
            std::vector<model> pm(nscale_ctx), mm(nmag); bytes frs, frm;
            for (int j = 0; j < nscale_ctx; ++j) { std::memcpy(pm[j].counts, sh[j].data(), 1024); pm[j].save(frs, 256); }
            for (int j = 0; j < nmag; ++j) { std::memcpy(mm[j].counts, mh[j].data(), 32); mm[j].save(frm, 8); }
            bytes emb_mag = zcompress(frm), emb_scale = zcompress(frs);
            buf = pack(raw, w, cls, pm, mm, flags, emb_mag, emb_scale, info);
        } else return 2;
        auto t1 = timer::now();
        bytes restored = unpack(buf, test == 1);
        auto t2 = timer::now();
        if (restored != raw) {
            std::cerr << "mismatch offset " << offset << " test " << test << "\n"; mism++; return 4;
        }
        std::cout << info.total_with_dir << ' ' << info.unpadded << ' ' << info.padding << ' ' << info.embedded << ' '
                  << info.channel << ' ' << info.signs << ' ' << info.rans << ' ' << frozen_charge << ' '
                  << std::chrono::duration<double>(t1 - t0).count() << ' '
                  << std::chrono::duration<double>(t2 - t1).count() << ' ' << mism << "\n";
        std::cout.flush();
    }
    return 0;
}
#endif
