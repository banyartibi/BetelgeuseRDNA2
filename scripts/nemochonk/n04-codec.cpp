// Standalone, trusted in-memory records only. Reuse the N02 byte rANS and reference codec.
#define N02_CODEC_NO_MAIN
#include "n02-codec.cpp"
#include <array>
#include <cmath>
#include <iomanip>

namespace {
constexpr int blocks = 98304;
constexpr int weights = blocks * 32;
constexpr int nscale = 2;
constexpr int ne = 6;
constexpr int states = 6;
constexpr int channels = 8;
constexpr int nm = nscale + ne * channels * states;
using counts = std::array<std::array<uint32_t, 256>, nm>;

enum predictor { scale_only, block, channel, combined };

int nmodels(int mode) {
    return nscale + ne * (mode & block ? states : 1) * (mode & channel ? channels : 1);
}

int mag(const uint8_t * p, int i) {
    return (p[1 + i % 16] >> (i >= 16 ? 4 : 0)) & 7;
}

int sc(const uint8_t * p, int b) {
    return b && p[-17] < 118;
}

int base(int e) {
    return nscale + std::clamp(e - 118, 0, ne - 1);
}

int state(int peak, int i) {
    if (peak >= 6) {
        return peak - 6;
    }
    return 2 + (i >= 16) + (i >= 27) + (i == 31);
}

// Down: send a 3-bit class per column. Up: infer row class from the decoded scale plane.
bytes classes(const bytes & raw, int width) {
    bytes out(4096);
    if (width == 4096) {
        std::array<int, 4096> sums{};
        for (int b = 0; b < blocks; ++b) {
            for (int i = 0; i < 32; ++i) {
                sums[(b * 32 + i) % width] += mag(&raw[b * 17], i);
            }
        }
        for (int j = 0; j < 4096; ++j) {
            for (int cut : {25, 160, 245, 275, 300, 325, 355}) {
                out[j] += 100 * sums[j] >= 768 * cut;
            }
        }
    } else {
        for (int row = 0; row < 4096; ++row) {
            int sum = 0;
            for (int j = 0; j < 24; ++j) {
                sum += raw[17 * (24 * row + j)];
            }
            for (int cut : {118 * 24, 119 * 24 + 16, 120 * 24, 120 * 24 + 4, 120 * 24 + 8, 120 * 24 + 12, 120 * 24 + 16}) {
                out[row] += sum >= cut;
            }
        }
    }
    return out;
}

int ctx(int mode, int w, const bytes & cls, int b, int i, int peak, int e) {
    int c = mode & channel ? cls[w == 768 ? b / 24 : (32 * b + i) % 4096] : 0;
    if (mode & block) {
        c = c * states + state(peak, i);
    }
    return base(e) + ne * c;
}

void collect(const bytes & raw, int w, const bytes & cls, counts & hist, int mode) {
    for (int b = 0; b < blocks; ++b) {
        const auto * p = &raw[17 * b];
        ++hist[sc(p, b)][p[0]];
        int peak = 0;
        for (int i = 0; i < 32; ++i) {
            int m = mag(p, i);
            ++hist[ctx(mode, w, cls, b, i, peak, p[0])][m];
            peak = std::max(peak, m);
        }
    }
}

double cost(const counts & hist, int mode, const counts * train = nullptr) {
    double bits_used = weights;
    for (int j = 0; j < nmodels(mode); ++j) {
        int k = j < nscale ? 256 : 8;
        const auto & ref = train ? (*train)[j] : hist[j];
        double smooth = train ? 0.5 : 0.0;
        double sum = 0;
        for (int i = 0; i < k; ++i) {
            sum += ref[i] + smooth;
        }
        for (int i = 0; i < k; ++i) {
            if (hist[j][i]) {
                bits_used += hist[j][i] * std::log2(sum / (ref[i] + smooth));
            }
        }
    }
    return bits_used / weights;
}

size_t overhead(int mode, int w, size_t table_bytes) {
    return 32 + table_bytes + ((mode & channel) && w == 4096 ? 1536 : 0);
}

// Estimate wire length using the exact N02 normalized frequencies, without writing the stream.
double estimate(const counts & hist, int mode, int w, bool compact) {
    double bits_used = weights;
    bytes table;
    for (int j = 0; j < nmodels(mode); ++j) {
        int n = j < nscale ? 256 : 8;
        model m{};
        std::copy_n(hist[j].begin(), n, m.counts);
        m.save(table, n);
        for (int i = 0; i < n; ++i) {
            if (hist[j][i]) {
                bits_used += hist[j][i] * (bits - std::log2(m.freq[i]));
            }
        }
    }
    size_t size = table.size();
    if (compact) {
        bytes compressed(ZSTD_compressBound(size));
        size = ZSTD_compress(compressed.data(), compressed.size(), table.data(), size, 1);
        assert(!ZSTD_isError(size));
        size += 4;
    }
    return 16 + 128 * std::ceil((bits_used / 8 + overhead(mode, w, size) - 16) / 128);
}

bytes pack(const bytes & raw, int w, const bytes & cls, const counts & hist, int mode, bool compact, size_t & metadata) {
    bytes dst(16);
    dst.reserve(raw.size() + 65536);
    put(dst, 0, mode | (compact ? 256 : 0));
    put(dst, 4, w);
    std::vector<model> tables(nmodels(mode));
    bytes freqs;
    for (int j = 0; j < nmodels(mode); ++j) {
        std::copy(hist[j].begin(), hist[j].end(), tables[j].counts);
        tables[j].save(freqs, j < nscale ? 256 : 8);
    }
    if (compact) {
        dst.resize(20 + ZSTD_compressBound(freqs.size()));
        const size_t len = ZSTD_compress(dst.data() + 20, dst.size() - 20, freqs.data(), freqs.size(), 1);
        assert(!ZSTD_isError(len));
        put(dst, 16, len);
        dst.resize(20 + len);
    } else {
        dst.insert(dst.end(), freqs.begin(), freqs.end());
    }
    metadata = overhead(mode, w, dst.size() - 16);
    if ((mode & channel) && w == 4096) {
        for (int j = 0; j < 4096; j += 8) {
            unsigned v = 0;
            for (int i = 0; i < 8; ++i) {
                v |= cls[j + i] << (3 * i);
            }
            for (int i = 0; i < 3; ++i) {
                dst.push_back(uint8_t(v >> (8 * i)));
            }
        }
    }
    const size_t signs = dst.size();
    dst.resize(signs + weights / 8);
    uint32_t x = lower;
    for (int b = blocks - 1; b >= 0; --b) {
        const auto * p = &raw[17 * b];
        int peak = 0;
        int index[32];
        uint32_t mask = 0;
        for (int i = 0; i < 32; ++i) {
            mask |= uint32_t((p[1 + i % 16] >> (i < 16 ? 3 : 7)) & 1) << i;
            index[i] = ctx(mode, w, cls, b, i, peak, p[0]);
            peak = std::max(peak, mag(p, i));
        }
        put(dst, signs + 4 * b, mask);
        for (int i = 31; i >= 0; --i) {
            tables[index[i]].encode(dst, x, mag(p, i));
        }
    }
    for (int b = blocks - 1; b >= 0; --b) {
        const auto * p = &raw[17 * b];
        tables[sc(p, b)].encode(dst, x, p[0]);
    }
    put(dst, 8, dst.size());
    put(dst, 12, x);
    align_to(dst, 128);
    return dst;
}

bytes unpack(const bytes & src) {
    size_t end = get(src, 8);
    int mode = get(src, 0) & 255, w = get(src, 4);
    uint32_t x = get(src, 12);
    std::vector<model> tables(nmodels(mode));
    size_t off = 16;
    bytes freqs;
    const uint8_t * data = src.data() + off;
    if (get(src, 0) & 256) {
        freqs.resize(nscale * 512 + (nmodels(mode) - nscale) * 16);
        size_t n = ZSTD_decompress(freqs.data(), freqs.size(), src.data() + 20, get(src, 16));
        assert(n == freqs.size());
        data = freqs.data();
        off = 20 + get(src, 16);
    } else {
        off += nscale * 512 + (nmodels(mode) - nscale) * 16;
    }
    for (int j = 0; j < nmodels(mode); ++j) {
        int n = j < nscale ? 256 : 8;
        std::memcpy(tables[j].freq, data, 2 * n);
        tables[j].init(n);
        data += 2 * n;
    }
    bytes raw(blocks * 17);
    for (int b = 0; b < blocks; ++b) {
        auto * p = &raw[17 * b];
        p[0] = tables[sc(p, b)].decode(src, end, x);
    }
    bytes cls;
    if (mode & channel) {
        if (w == 768) {
            cls = classes(raw, w);
        } else {
            cls.resize(4096);
            for (int j = 0; j < 4096; j += 8) {
                unsigned v = src[off] | (src[off + 1] << 8) | (src[off + 2] << 16);
                off += 3;
                for (int i = 0; i < 8; ++i) {
                    cls[j + i] = (v >> (3 * i)) & 7;
                }
            }
        }
    }
    for (int b = 0; b < blocks; ++b) {
        auto * p = &raw[17 * b];
        int peak = 0;
        uint32_t mask = get(src, off + 4 * b);
        for (int i = 0; i < 32; ++i) {
            int m = tables[ctx(mode, w, cls, b, i, peak, p[0])].decode(src, end, x);
            peak = std::max(peak, m);
            p[1 + i % 16] |= (m | (((mask >> i) & 1) << 3)) << (i < 16 ? 0 : 4);
        }
    }
    assert(x == lower && end == off + weights / 8);
    return raw;
}
} // namespace

int main(int argc, char ** argv) {
    if (argc != 2) {
        return 1;
    }
    std::ifstream f(argv[1], std::ios::binary);
    std::vector<counts> train(4);
    size_t offset;
    int w, test;
    std::cout << std::setprecision(12);
    while (std::cin >> offset >> w >> test) {
        bytes raw(blocks * 17);
        if ((w != 768 && w != 4096) || !f.seekg(offset).read(reinterpret_cast<char *>(raw.data()), raw.size())) {
            return 2;
        }
        auto start = timer::now();
        auto cls = classes(raw, w);
        double setup = std::chrono::duration<double>(timer::now() - start).count();
        if (test == 2 || test == 4) {
            counts hist{};
            int mode = test == 4 ? combined : (w == 768 ? block : channel);
            collect(raw, w, cls, hist, mode);
            std::cout << cost(hist, mode) << ' ' << estimate(hist, mode, w, test == 4) << '\n';
            continue;
        }
        if (!test) {
            for (int mode = 0; mode < 4; ++mode) {
                collect(raw, w, cls, train[mode], mode);
            }
            continue;
        }
        const bytes ref = encode(raw, cold);
        if (decode(ref) != raw) {
            return 3;
        }
        std::cout << ref.size() + 16;
        for (int mode = 0; mode < 4; ++mode) {
            auto t0 = timer::now();
            counts hist{};
            collect(raw, w, cls, hist, mode);
            size_t metadata;
            bytes buf = pack(raw, w, cls, hist, mode, test == 3, metadata);
            auto t1 = timer::now();
            auto restored = unpack(buf);
            auto t2 = timer::now();
            if (restored != raw) {
                std::cerr << "mismatch " << offset << " mode " << mode << '\n';
                return 4;
            }
            uint64_t miss = 0;
            if (mode == scale_only) {
                for (int b = 0; b < blocks; ++b) {
                    int peak = 0;
                    for (int i = 0; i < 32; ++i) {
                        peak = std::max(peak, mag(&raw[17 * b], i));
                    }
                    miss += peak < 6;
                }
                std::cout << ' ' << miss;
            }
            std::cout << ' ' << cost(hist, mode) << ' ' << cost(hist, mode, &train[mode]) << ' ' << buf.size() + 16
                      << ' ' << metadata << ' ' << buf.size() - get(buf, 8)
                      << ' ' << std::chrono::duration<double>(t1 - t0).count() + (mode & channel ? setup : 0)
                      << ' ' << std::chrono::duration<double>(t2 - t1).count();
        }
        std::cout << '\n';
    }
}
