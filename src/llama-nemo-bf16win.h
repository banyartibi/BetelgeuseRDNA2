#pragma once

#include "ggml-backend.h"

#include <cstdint>
#include <memory>
#include <vector>

struct llama_model;
struct ggml_tensor;

// Packed BF16 exponent-window copies of selected dense weights, resident on
// the device each source tensor belongs to. Originals stay where the loader
// put them (the caller keeps them on the host buffer; see common.cpp env
// overrides) so enabling this never holds both copies on device. Every
// packed matrix is verified byte-exact against its source before upload.
struct llama_nemo_bf16win_entry {
    ggml_tensor * raw     = nullptr; // I8 [rows*padded]
    ggml_tensor * codes   = nullptr; // I8
    ggml_tensor * offsets = nullptr; // I32 [rows*padded/256]
    ggml_tensor * escapes = nullptr; // I8
    uint32_t      base    = 0;
    int64_t       padded  = 0;
    bool          paired  = false;
};

class llama_nemo_bf16win {
public:
    llama_nemo_bf16win(const llama_model & model,
                       const std::vector<ggml_backend_t> & backends,
                       const std::vector<ggml_backend_buffer_type_t> & bufts,
                       bool pack_head, bool pack_dense, bool no_alloc = false);
    ~llama_nemo_bf16win();

    const llama_nemo_bf16win_entry * get(const ggml_tensor * w) const;
    size_t packed_bytes() const;
    size_t saved_bytes() const; // source bytes - packed bytes, summed

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
