#include "nemochonk-bf16win.h"

#include <algorithm>
#include <cstring>

namespace {

int column(int i, bool paired) {
    return paired ? (i / 64) * 64 + (i % 32) * 2 + (i / 32) % 2 : i;
}

uint16_t bf16_word(const uint8_t * raw, const uint8_t * escapes, uint32_t base,
                   unsigned code, unsigned esc_pos, int64_t idx) {
    const unsigned e = code == 7 ? escapes[esc_pos] : base + code;
    const unsigned sm = raw[idx];
    (void) esc_pos;
    return (uint16_t) (((sm & 128) << 8) | (e << 7) | (sm & 127));
}

} // namespace

bool nemo_bf16win_encode(const uint16_t * data, int64_t rows, int64_t cols, nemo_bf16win_packed & out, bool paired) {
    if (data == nullptr || rows <= 0 || cols <= 0) {
        return false;
    }
    out = {};
    out.rows   = rows;
    out.cols   = cols;
    out.padded = ((cols + 255) / 256) * 256;

    out.paired = paired;
    const int64_t total = rows * out.padded;
    uint32_t hist[256] = {};
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            hist[(data[r * cols + c] >> 7) & 255]++;
        }
    }
    uint32_t best = 0;
    for (unsigned b = 0; b <= 249; ++b) {
        uint32_t score = 0;
        for (int i = 0; i < 7; ++i) {
            score += hist[b + i];
        }
        if (score > best) {
            best = score;
            out.base = b;
        }
    }

    out.raw.assign((size_t) total, 0);
    out.codes.assign((size_t) (total / 8 * 3), 0);
    out.offsets.assign((size_t) (total / 256), 0);
    out.escapes.clear();
    out.escapes.reserve((size_t) (total - best) + (size_t) (total - rows * cols));

    for (int64_t blk = 0; blk < total / 256; ++blk) {
        const int64_t row = blk / (out.padded / 256);
        const int64_t col0 = (blk % (out.padded / 256)) * 256;
        out.offsets[(size_t) blk] = (uint32_t) out.escapes.size();
        uint32_t bits[32] = {};
        for (int i = 0; i < 256; ++i) {
            const int64_t c = col0 + column(i, paired);
            const uint16_t v = c < cols ? data[row * cols + c] : (uint16_t) 0;
            const int64_t idx = blk * 256 + i;
            out.raw[(size_t) idx] = (uint8_t) ((v & 127) | ((v >> 8) & 128));
            const unsigned e = (v >> 7) & 255;
            unsigned code = e - out.base;
            if (code >= 7) {
                code = 7;
                out.escapes.push_back((uint8_t) e);
            }
            bits[i % 32] |= code << (3 * (i / 32));
        }
        for (int j = 0; j < 96; ++j) {
            out.codes[(size_t) blk * 96 + j] = (uint8_t) (bits[j % 32] >> (8 * (j / 32)));
        }
    }
    return true;
}

void nemo_bf16win_decode(const nemo_bf16win_packed & p, uint16_t * out) {
    const int64_t blocks_per_row = p.padded / 256;
    // straightforward per-element decode (correctness reference)
    for (int64_t row = 0; row < p.rows; ++row) {
        uint32_t esc_cursor = p.offsets[(size_t) (row * blocks_per_row)];
        for (int64_t blk_rel = 0; blk_rel < blocks_per_row; ++blk_rel) {
            const int64_t blk = row * blocks_per_row + blk_rel;
            if (blk_rel > 0) {
                esc_cursor = p.offsets[(size_t) blk];
            }
            const uint8_t * cp = &p.codes[(size_t) blk * 96];
            // byte j holds bits[j%32] >> 8*(j/32); code for element i is in word bits[i%32] at bit 3*(i/32)
            uint32_t words[32];
            for (int w = 0; w < 32; ++w) {
                words[w] = cp[w] | (cp[w + 32] << 8) | (cp[w + 64] << 16);
            }
            for (int i = 0; i < 256; ++i) {
                const int64_t c = blk_rel * 256 + column(i, p.paired);
                const unsigned code = (words[i % 32] >> (3 * (i / 32))) & 7;
                const int64_t idx = blk * 256 + i;
                if (code == 7) {
                    if (c < p.cols) {
                        out[row * p.cols + c] = bf16_word(p.raw.data(), p.escapes.data(), p.base, code, esc_cursor, idx);
                    }
                    esc_cursor++;
                } else if (c < p.cols) {
                    out[row * p.cols + c] = bf16_word(p.raw.data(), p.escapes.data(), p.base, code, 0, idx);
                }
            }
        }
    }
}

bool nemo_bf16win_probe(const uint16_t * data, int64_t rows, int64_t cols, nemo_bf16win_info & out) {
    if (data == nullptr || rows <= 0 || cols <= 0) {
        return false;
    }
    out = {};
    out.rows   = rows;
    out.cols   = cols;
    out.padded = ((cols + 255) / 256) * 256;

    uint32_t hist[256] = {};
    for (int64_t r = 0; r < rows; ++r) {
        const uint16_t * rp = data + r * cols;
        for (int64_t c = 0; c < cols; ++c) {
            hist[(rp[c] >> 7) & 255]++;
        }
    }
    uint32_t best = 0;
    for (unsigned b = 0; b <= 249; ++b) {
        uint32_t score = 0;
        for (int i = 0; i < 7; ++i) {
            score += hist[b + i];
        }
        if (score > best) {
            best = score;
            out.base = b;
        }
    }
    const uint64_t data_escapes = (uint64_t) (rows * cols) - (uint64_t) best;
    const uint64_t pad_elems    = (uint64_t) rows * (uint64_t) (out.padded - cols);
    // padding elements are encoded as exponent 0, which escapes whenever base > 0
    const uint64_t pad_escapes  = out.base > 0 ? pad_elems : 0;
    out.escapes = data_escapes + pad_escapes;
    return true;
}

bool nemo_bf16win_verify(const nemo_bf16win_packed & p, const uint16_t * data) {
    const int64_t blocks_per_row = p.padded / 256;
    std::vector<uint16_t> row_buf((size_t) p.cols);
    for (int64_t row = 0; row < p.rows; ++row) {
        uint32_t words[32];
        for (int64_t blk_rel = 0; blk_rel < blocks_per_row; ++blk_rel) {
            const int64_t blk = row * blocks_per_row + blk_rel;
            uint32_t esc_cursor = p.offsets[(size_t) blk];
            const uint8_t * cp = &p.codes[(size_t) blk * 96];
            for (int w = 0; w < 32; ++w) {
                words[w] = cp[w] | (cp[w + 32] << 8) | (cp[w + 64] << 16);
            }
            for (int i = 0; i < 256; ++i) {
                const int64_t c = blk_rel * 256 + column(i, p.paired);
                const unsigned code = (words[i % 32] >> (3 * (i / 32))) & 7;
                const int64_t idx = blk * 256 + i;
                if (code == 7) {
                    if (c < p.cols) {
                        row_buf[(size_t) c] = bf16_word(p.raw.data(), p.escapes.data(), p.base, code, esc_cursor, idx);
                    }
                    esc_cursor++;
                } else if (c < p.cols) {
                    row_buf[(size_t) c] = bf16_word(p.raw.data(), p.escapes.data(), p.base, code, 0, idx);
                }
            }
        }
        if (std::memcmp(row_buf.data(), data + row * p.cols, (size_t) p.cols * sizeof(uint16_t)) != 0) {
            return false;
        }
    }
    return true;
}
