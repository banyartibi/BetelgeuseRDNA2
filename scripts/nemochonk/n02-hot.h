#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

// A negative E2M1 code with magnitude index m becomes signed nibble -1-m.
// The involution retains both zero codes. Each lane takes columns j..j+3 and j+16..j+19.
inline unsigned flip(unsigned x) {
    return x ^ ((x >> 3)*7);
}

inline void encode_hot(std::vector<uint8_t> & dst, const std::vector<uint8_t> & src) {
    const int n = int(src.size()/17);
    int lo = 255, hi = 0;
    dst.resize(16 + 16*n);
    for (int i = 0; i < n; ++i) {
        lo = std::min(lo, int(src[17*i]));
        hi = std::max(hi, int(src[17*i]));
        for (int j = 0; j < 16; j += 4) {
            uint32_t v = 0;
            for (int k = 0; k < 4; ++k) {
                unsigned q = src[17*i+j+k+1];
                v |= (flip(q & 15) | (flip(q >> 4) << 16)) << (4*k);
            }
            std::memcpy(dst.data()+16+16*i+j, &v, 4);
        }
    }
    const int width = hi-lo < 4 ? 2 : hi-lo < 16 ? 4 : 8;
    dst[8] = width;
    dst[9] = lo;
    for (int i = 0; i < n; i += 8/width) {
        uint8_t v = 0;
        for (int j = 0; j < 8/width; ++j) {
            v |= (src[17*(i+j)] - lo) << (j*width);
        }
        dst.push_back(v);
    }
}

inline void decode_hot(std::vector<uint8_t> & dst, const std::vector<uint8_t> & src) {
    const int n = int(dst.size()/17);
    const int width = src[8];
    for (int i = 0; i < n; ++i) {
        const int d = src[16 + 16*n + i*width/8];
        dst[17*i] = src[9] + ((d >> (i*width%8)) & ((1 << width)-1));
        for (int j = 0; j < 16; j += 4) {
            uint32_t v;
            std::memcpy(&v, src.data()+16+16*i+j, 4);
            for (int k = 0; k < 4; ++k) {
                dst[17*i+j+k+1] = flip(v & 15) | (flip((v >> 16) & 15) << 4);
                v >>= 4;
            }
        }
    }
}
