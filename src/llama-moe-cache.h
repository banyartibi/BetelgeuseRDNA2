#pragma once

#include "ggml-backend.h"

#include <array>
#include <map>
#include <memory>
#include <vector>

struct llama_model;
struct llm_graph_context;

struct llama_moe_cache_snapshot {
    struct group_state {
        int32_t              n_slots  = 0;
        int32_t              n_filled = 0;
        std::vector<int32_t> key_of;
        std::vector<int32_t> prev;
        std::vector<int32_t> next;
        std::array<int32_t, 8> head{};
        std::array<int32_t, 8> tail{};
        std::vector<int8_t>  list_of;
        std::vector<float>   crf;
        std::vector<int64_t> last_use;
        std::vector<int64_t> seed_until;
        std::vector<int32_t> pf_count;
        std::vector<int64_t> clock;
        std::vector<std::vector<int32_t>> canonical_slots;
    };
    std::vector<group_state> groups;
    std::vector<uint32_t>    cpu_acc;
};

// the experts of a MoE layer, as llm_graph_context::build_moe_ffn passes them to the MoE cache
struct llama_moe_cache_layer {
    int32_t       il;
    ggml_tensor * up_exps;
    ggml_tensor * gate_exps;
    ggml_tensor * down_exps;
    ggml_tensor * gate_up_exps;
    bool          weight_before_ffn; // the router weights scale the expert input
    ggml_tensor * cur = nullptr;     // expert input [n_embd, n_tokens] for optional oracle prefetch
};

// the lookup of the selected experts of a layer in the MoE cache, see llama_moe_cache::build_lookup
struct llama_moe_cache_lookup {
    int32_t       il         = -1;
    ggml_tensor * slots      = nullptr; // [n_expert_used, n_tokens] slots of the selected experts in the MoE cache, nullptr if the layer does not read the cache
    ggml_tensor * perm_slots = nullptr; // [n_expert_used, n_tokens] permanent-bank slots when split banks are enabled, nullptr otherwise
    ggml_tensor * fill_slots = nullptr; // [n_expert_used, n_tokens] fill slots when hit/transfer overlap splits hits and fills
    ggml_tensor * cpu_ids    = nullptr; // [n_expert_used, n_tokens] misses computed from the host experts, -1 for the other experts, or nullptr
};

enum llama_moe_cache_bank {
    LLAMA_MOE_CACHE_BANK_OFF     = 0, // read host experts directly
    LLAMA_MOE_CACHE_BANK_DEFAULT = 1, // single unified bank
    LLAMA_MOE_CACHE_BANK_PERM    = 2, // split permanent bank
    LLAMA_MOE_CACHE_BANK_DYN     = 3, // split dynamic bank
};

// builds the experts selected by mm_ids up to the down projection, from the MoE cache if cached: [n_embd, n_expert_used, n_tokens]
// cur is the expert input and ids are the selected experts, for the biases and scales (see llm_graph_context::build_moe_ffn)
using llama_moe_cache_build_experts_t = ggml_tensor * (*)(ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, llama_moe_cache_bank bank, void * user_data);

enum llama_moe_cache_scale {
    LLAMA_MOE_CACHE_SCALE_WEIGHT,
    LLAMA_MOE_CACHE_SCALE_INPUT,
    LLAMA_MOE_CACHE_SCALE_COUNT,
};

// keeps recently and repeatedly used experts of host-resident MoE layers in a device buffer
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
class llama_moe_cache {
public:
    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    // cpu_share is the share of the misses computed on the CPU instead of uploaded
    llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share);
    ~llama_moe_cache();

    // the experts of w in the cache, nullptr if w is not cached
    ggml_tensor * get_experts(const ggml_tensor * w, llama_moe_cache_bank bank = LLAMA_MOE_CACHE_BANK_DEFAULT) const;

    // the graph of a MoE layer, built by llm_graph_context::build_moe_ffn in two steps:

    // 1. the lookup of the selected experts in the cache, built after the expert input and before the expert matmuls
    //    returns no slots if the layer does not read its experts from the cache for this ubatch
    llama_moe_cache_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const;

    // 2. the experts of a layer with slots, from the cache and from the host experts: [n_embd, n_expert_used, n_tokens]
    // calls build synchronously; does not retain user_data
    // extra_overlap (optional) is expanded alongside hits so independent work overlaps fill transfers
    ggml_tensor * build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
            ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data,
            ggml_tensor * extra_overlap = nullptr) const;

    // weight or input scales of w on the cache device: in cache-slot order, or a copy of the per-tensor scale
    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind, llama_moe_cache_bank bank = LLAMA_MOE_CACHE_BANK_DEFAULT) const;

    // ggml_backend_sched copy callback, returns false if src is not a slot map
    int copy_prefix(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // for large batches: copy the experts of w that are in the cache, starting at expert e and up to expert last, to the copy dst of w
    // returns the number of experts copied, 0 if expert e is not in the cache
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    bool has_fixed_layout() const;
    bool has_split_banks() const;
    int32_t perm_slots_per_group() const;
    int32_t dyn_slots_per_group() const;
    int32_t min_prefill_dyn_slots() const;
    int32_t min_decode_dyn_slots() const;
    size_t perm_bytes() const;
    size_t dyn_bytes() const;
    size_t estimate_dyn_bytes(int32_t dyn_slots_per_group) const;
    uint32_t max_safe_prefill_ubatch() const;
    bool resize_dynamic(int32_t target_dyn_slots_per_group);
    llama_moe_cache_snapshot export_snapshot() const;
    void restore_snapshot(const llama_moe_cache_snapshot & snap);

    bool nemo_oracle_get(int32_t src_blk, int32_t & tgt_blk,
            ggml_tensor *& scale, ggml_tensor *& bias,
            ggml_tensor *& down, ggml_tensor *& up) const;
    void nemo_oracle_set_pred(int32_t src_blk, int32_t tgt_blk,
            ggml_tensor * pred_ids, ggml_tensor * pred_scores) const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;
