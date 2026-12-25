// In-memory round-trip benchmark. The decoder only accepts records produced here.
#include <algorithm>
#include "n02-hot.h"
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>
#include <zstd.h>

using bytes = std::vector<uint8_t>;
using timer = std::chrono::steady_clock;
constexpr int tile = 32768;
constexpr unsigned bits = 12;
constexpr unsigned total = 1 << bits;
constexpr unsigned lower = 1 << 23;

enum format { raw_zstd, warm, hot, cold, bf16 };

static void align_to(bytes & dst, size_t n) {
    dst.resize((dst.size() + n - 1)/n*n);
}

static void put(bytes & dst, size_t pos, uint32_t x) {
    std::memcpy(dst.data() + pos, &x, 4);
}

static uint32_t get(const bytes & src, size_t pos) {
    uint32_t x;
    std::memcpy(&x, src.data() + pos, 4);
    return x;
}

struct model {
    uint32_t counts[256] = {};
    uint16_t freq[256] = {};
    uint16_t start[256];
    uint8_t lookup[total];

    void init(int n) {
        int pos = 0;
        for (int i = 0; i < n; ++i) {
            start[i] = pos;
            std::fill_n(lookup + pos, freq[i], i);
            pos += freq[i];
        }
        assert(pos == total);
    }

    void save(bytes & dst, int n) {
        uint32_t sum = 0, used = 0;
        for (int i = 0; i < n; ++i) {
            sum += counts[i];
            used += counts[i] != 0;
        }
        uint64_t acc = 0;
        for (int i = 0; i < n; ++i) {
            if (!counts[i]) {
                continue;
            }
            const uint64_t next = acc + uint64_t(counts[i])*(total - used);
            freq[i] = 1 + next/sum - acc/sum;
            acc = next;
        }
        if (!sum) {
            freq[0] = total;
        }
        const auto * p = reinterpret_cast<const uint8_t *>(freq);
        dst.insert(dst.end(), p, p + 2*n);
        init(n);
    }

    void encode(bytes & dst, uint32_t & x, unsigned s) const {
        const unsigned f = freq[s];
        while (x >= ((lower >> bits) << 8)*f) {
            dst.push_back(uint8_t(x));
            x >>= 8;
        }
        x = (x/f << bits) + x%f + start[s];
    }

    uint8_t decode(const bytes & src, size_t & pos, uint32_t & x) const {
        const unsigned rem = x & (total-1);
        const uint8_t s = lookup[rem];
        x = freq[s]*(x >> bits) + rem - start[s];
        while (x < lower) {
            x = (x << 8) | src[--pos];
        }
        return s;
    }
};

static unsigned context(int e) {
    return 1 + std::clamp(e-116, 0, 7);
}

static void zpack(bytes & dst, const bytes & src) {
    size_t off = dst.size();
    dst.resize(off + ZSTD_compressBound(src.size()));
    size_t len = ZSTD_compress(dst.data()+off, dst.size()-off, src.data(), src.size(), 1);
    assert(!ZSTD_isError(len));
    dst.resize(off + len);
    put(dst, 8, len);
}

static bytes encode(const bytes & src, format mode) {
    bytes dst(16);
    dst.reserve(src.size()+4096);
    put(dst, 0, mode);
    put(dst, 4, src.size());
    const bool bf = mode == bf16;
    const int n = src.size()/(bf ? 2 : 17);
    const int step = bf ? tile : tile/32;
    if (mode == raw_zstd) {
        zpack(dst, src);
    } else if (mode == hot) {
        encode_hot(dst, src);
    } else if (mode == warm) {
        dst.resize(16 + 16*n);
        bytes e(n);
        for (int i = 0; i < n; ++i) {
            e[i] = src[17*i];
            std::memcpy(dst.data()+16+i*16, src.data()+17*i+1, 16);
        }
        zpack(dst, e);
    } else {
        model m[9];
        for (int i = 0; i < n; ++i) {
            if (bf) {
                ++m[0].counts[(src[i*2] >> 7) | (src[i*2+1] << 1 & 255)];
            } else {
                int e = src[17*i];
                ++m[0].counts[e];
                auto & hist = m[context(e)];
                for (int j = 1; j <= 16; ++j) {
                    auto q = src[17*i+j];
                    ++hist.counts[q & 15];
                    ++hist.counts[q >> 4];
                }
            }
        }
        m[0].save(dst, 256);
        if (!bf) {
            for (int i = 1; i <= 8; ++i) {
                m[i].save(dst, 16);
            }
        }
        const size_t index = dst.size();
        dst.resize(index + 4*((n+step-1)/step));
        for (int i = 0; i < n; i += step) {
            align_to(dst, 16);
            int end = std::min(i+step, n);
            uint32_t x = lower;
            if (bf) {
                for (int k = i; k < end; ++k) {
                    dst.push_back((src[2*k] & 127) | (src[2*k+1] & 128));
                }
            }
            for (int k = end-1; k >= i; --k) {
                if (bf) {
                    m[0].encode(dst, x, (src[2*k] >> 7) | (src[2*k+1] << 1 & 255));
                } else {
                    auto e = src[17*k];
                    const auto & hist = m[context(e)];
                    for (int j = 16; j > 0; --j) {
                        uint8_t q = src[17*k+j];
                        hist.encode(dst, x, q >> 4);
                        hist.encode(dst, x, q & 15);
                    }
                    m[0].encode(dst, x, e);
                }
            }
            dst.resize(dst.size()+4);
            put(dst, dst.size()-4, x);
            put(dst, index+4*(i/step), dst.size());
        }
    }
    align_to(dst, mode == cold ? 4096 : 128);
    return dst;
}

static void zunpack(const bytes & src, size_t off, bytes & dst) {
    size_t size = ZSTD_decompress(dst.data(), dst.size(), src.data()+off, get(src, 8));
    assert(size == dst.size());
}

static bytes decode(const bytes & src) {
    const auto mode = format(get(src, 0));
    bytes dst(get(src, 4));
    const bool bf = mode == bf16;
    const int n = dst.size()/(bf ? 2 : 17);
    const int step = bf ? tile : tile/32;
    if (mode == raw_zstd) {
        zunpack(src, 16, dst);
    } else if (mode == hot) {
        decode_hot(dst, src);
    } else if (mode == warm) {
        bytes e(n);
        zunpack(src, 16 + 16*n, e);
        for (int i = 0; i < n; ++i) {
            dst[17*i] = e[i];
            std::memcpy(dst.data()+17*i+1, src.data()+16+16*i, 16);
        }
    } else {
        model m[9];
        size_t index = 16;
        for (int i = 0; i < (bf ? 1 : 9); ++i) {
            const int count = i ? 16 : 256;
            std::memcpy(m[i].freq, src.data()+index, count*2);
            m[i].init(count);
            index += count*2;
        }
        size_t base = index + 4*((n+step-1)/step);
        for (int i = 0; i < n; i += step) {
            size_t pos = get(src, index+4*(i/step))-4;
            uint32_t x = get(src, pos);
            size_t literal = (base+15)/16*16;
            base = pos+4;
            for (int k = i; k < std::min(i+step, n); ++k) {
                uint8_t e = m[0].decode(src, pos, x);
                if (bf) {
                    uint8_t raw = src[literal++];
                    dst[2*k] = (raw & 127) | (e << 7);
                    dst[2*k+1] = (raw & 128) | (e >> 1);
                } else {
                    dst[k*17] = e;
                    const auto & hist = m[context(e)];
                    for (int j = 1; j <= 16; ++j) {
                        uint8_t lo = hist.decode(src, pos, x);
                        dst[k*17+j] = lo | (hist.decode(src, pos, x) << 4);
                    }
                }
            }
            assert(pos == literal && x == lower);
        }
    }
    return dst;
}

#ifndef N02_CODEC_NO_MAIN
int main(int argc, char ** argv) {
    if (argc != 2) {
        return 1;
    }
    std::ifstream f(argv[1], std::ios::binary);
    std::string type;
    size_t off, len;
    const char * names[] = {"zstd1", "warm", "hot", "cold", "exp_rans"};
    while (std::cin >> type >> off >> len) {
        if (len > 16*1024*1024 || !len || (type == "MXFP4" && len != 1671168)) {
            return 2;
        }
        bytes data(len);
        if (!f.seekg(off).read(reinterpret_cast<char *>(data.data()), len)) {
            return 3;
        }
        for (auto mode : {raw_zstd, warm, hot, cold, bf16}) {
            if (mode != raw_zstd && type != (mode == bf16 ? "BF16" : "MXFP4")) {
                continue;
            }
            auto a = timer::now();
            bytes compressed = encode(data, mode);
            auto b = timer::now();
            bytes restored = decode(compressed);
            auto c = timer::now();
            if (data != restored) {
                std::cerr << "Mismatch at offset " << off << '\n';
                return 4;
            }
            std::cout << type << ' ' << names[mode] << ' ' << len << ' ' << compressed.size()+16 << ' '
                      << std::chrono::duration<double>(b-a).count() << ' ' << std::chrono::duration<double>(c-b).count() << '\n';
        }
    }
}
#endif
