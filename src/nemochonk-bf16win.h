#pragma once

#include <cstdint>
#include <vector>

// Lossless BF16 exponent-window packing for dense mul_mat weights.
//
// Per matrix [cols, rows] (ggml storage order, row-major over rows):
// - raw:    sign bit (bit 7) | low 7 mantissa bits, one byte per element
// - codes:  3 bits per element in 256-element blocks; code = exp - base for
//           exp in the 7-wide window [base, base+6], code 7 = escape
// - escapes: full 8-bit exponents of escaped elements, in element order,
//           addressed per 256-block by offsets (u32 element/block index)
// - padded: cols rounded up to a multiple of 256; padding elements are
//           packed as BF16 zero words and skipped by kernels
// Decoding reproduces the original BF16 words bit-exactly.

struct nemo_bf16win_packed {
    int64_t  rows   = 0; // ne[1]
    int64_t  cols   = 0; // ne[0]
    int64_t  padded = 0; // round_up(cols, 256)
    uint32_t base   = 0;
    bool     paired = false; // Two successive lane words hold adjacent columns.

    std::vector<uint8_t>  raw;
    std::vector<uint8_t>  codes;
    std::vector<uint8_t>  escapes;
    std::vector<uint32_t> offsets; // one per 256-block, padded layout

    int64_t n_blocks() const { return rows * (padded / 256); }
    uint64_t bytes() const {
        return raw.size() + codes.size() + escapes.size() + offsets.size() * sizeof(uint32_t);
    }
};

struct nemo_bf16win_info {
    int64_t  rows    = 0;
    int64_t  cols    = 0;
    int64_t  padded  = 0;
    uint32_t base    = 0;
    uint64_t escapes = 0;
};

// compute window base and exact escape count without allocating packed storage
bool nemo_bf16win_probe(const uint16_t * data, int64_t rows, int64_t cols, nemo_bf16win_info & out);

// data: rows*cols BF16 words, row-major (ggml [cols, rows] contiguous storage)
bool nemo_bf16win_encode(const uint16_t * data, int64_t rows, int64_t cols, nemo_bf16win_packed & out, bool paired = false);

// out: rows*cols BF16 words, row-major. Exact inverse of encode.
void nemo_bf16win_decode(const nemo_bf16win_packed & p, uint16_t * out);

// true iff decode(encode(data)) == data, word for word (row-streaming, minimal RAM)
bool nemo_bf16win_verify(const nemo_bf16win_packed & p, const uint16_t * data);
