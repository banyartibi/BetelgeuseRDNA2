#include <cstddef>
#include <cstdint>

// ggml block: exponent followed by 16 pairs (column i, column i+16).
extern "C" void mx_hist(const uint8_t * src, uint32_t * hist) {
    for (int b = 0; b < 98304; ++b, src += 17) {
        auto * bin = hist + 16*src[0];
        for (int i = 1; i <= 16; ++i) {
            ++bin[src[i] & 15];
            ++bin[src[i] >> 4];
        }
    }
}

extern "C" void bf_hist(const uint16_t * src, size_t count, uint64_t * hist, uint64_t * prev) {
    for (size_t i = 0; i < count; ++i) {
        ++hist[src[i]];
        if (i) {
            ++prev[(src[i-1] >> 7 & 255)*256 + (src[i] >> 7 & 255)];
        }
    }
}
