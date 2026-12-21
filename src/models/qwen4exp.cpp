#include "models.h"
#include "llama-impl.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-moe-cache.h"
#include "moe_prof.h"

#if defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP) // CUDA-only Betelgeuse path
#include "qsa-host-store.h"
#include "../../ggml/src/ggml-cuda/custom-dispatch.h"
#endif

#include <algorithm>
#include <cinttypes>
#include <cstring>
#include <chrono>

// bad metadata must be catchable: GGML_ASSERT aborts the whole process
static void qwen4exp_require_nonzero(const llama_model_loader & ml, llm_kv kid, uint32_t value) {
    if (value == 0) {
        throw std::runtime_error(format("%s must be greater than zero, got %u", ml.llm_kv(kid).c_str(), value));
    }
}

// get_arr() copies a short array as-is, leaving a zero tail the n-gram hash silently drops
static void qwen4exp_require_arr_len(llama_model_loader & ml, llm_kv kid, uint32_t n_min) {
    uint32_t n_arr = 0;
    ml.get_arr_n(kid, n_arr, true);
    if (n_arr < n_min) {
        throw std::runtime_error(format("%s has %u entries, but at least %u are required",
                                        ml.llm_kv(kid).c_str(), n_arr, n_min));
    }
}

void llama_model_qwen4exp::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // HC; low_rank is qwen4exp-specific, DeepSeek-V4 leaves it absent (full rank)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,    hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    // a count of 1 has nothing to mix: transformers configuration_qwen4_exp.py:196, vLLM
    // config.py:49 and SGLang configs/qwen4_exp.py:38 all raise on hc_count <= 1
    if (hparams.dsv4_hc_mult <= 1) {
        throw std::runtime_error(format("%s must be greater than one, got %u",
                                        ml.llm_kv(LLM_KV_HYPER_CONNECTION_COUNT).c_str(), hparams.dsv4_hc_mult));
    }
    qwen4exp_require_nonzero(ml, LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    hparams.n_embd_out_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false);

    // QSA pools the indexer keys of blocks of compress_ratio cells, one block size for the whole model
    hparams.indexer_kpool = 0;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        const uint32_t r = hparams.dsv4_compress_ratios[il];
        if (r == 0) {
            continue;
        }
        if (hparams.indexer_kpool != 0 && r != hparams.indexer_kpool) {
            throw std::runtime_error(format("QSA layers must share one compress ratio, got %u and %u", hparams.indexer_kpool, r));
        }
        hparams.indexer_kpool = r;
    }
    if (hparams.indexer_kpool == 1 || (hparams.indexer_kpool > 0 && hparams.indexer_top_k % hparams.indexer_kpool != 0)) {
        throw std::runtime_error(format("QSA needs a compress ratio above 1 that divides the budget, got %u and %u",
                                        hparams.indexer_kpool, hparams.indexer_top_k));
    }
    // the reference groups the visible tokens in cache order and always keeps the tail
    hparams.indexer_kpool_row         = 2; // raw key | pooled key
    hparams.indexer_kpool_by_order    = true;
    hparams.indexer_kpool_select_tail = true;

    // PLE n-gram hash embeddings; if the key group is absent every field stays zero
    hparams.is_ple_impl.reset();
    hparams.ple_n_heads = 0;

    uint32_t n_ple = 0;
    ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple, false);
    if (n_ple > 0) {
        std::vector<uint32_t> ple_layers;
        ml.get_arr(LLM_KV_PLE_LAYERS, ple_layers);
        if (n_ple != 1) {
            // hparams holds one set of hash constants, so several PLE modules cannot be represented
            throw std::runtime_error(format("%s lists %u layers, but only one PLE layer is supported",
                                            ml.llm_kv(LLM_KV_PLE_LAYERS).c_str(), n_ple));
        }
        for (uint32_t il : ple_layers) {
            if (il >= hparams.n_layer_all) {
                throw std::runtime_error(format("PLE layer %u is out of range", il));
            }
            hparams.is_ple_impl.set(il);
        }

        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_CONV_KERNEL,     hparams.ple_conv_kernel);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id);
        // optional: files written before this key fall back to the EOS token
        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID,  hparams.ple_image_token_id, false);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);
        qwen4exp_require_nonzero(ml, LLM_KV_PLE_CONV_KERNEL,             hparams.ple_conv_kernel);
        qwen4exp_require_nonzero(ml, LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  hparams.n_embd_per_layer);

        hparams.ple_n_heads  = (hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        hparams.ple_head_dim = hparams.n_embd_per_layer;
        hparams.ple_embd_token = hparams.ple_image_token_id != 0
            ? (llama_token) hparams.ple_image_token_id
            : (llama_token) hparams.ple_eos_token_id;
        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
            throw std::runtime_error(format("PLE n-gram size %u is out of range", hparams.ple_ngram_size));
        }
        if (hparams.ple_n_heads == 0 || hparams.ple_n_heads > LLAMA_MAX_PLE_HEADS) {
            throw std::runtime_error(format("PLE head count %u is out of range", hparams.ple_n_heads));
        }

        qwen4exp_require_arr_len(ml, LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_ngram_size);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_OFFSETS,      hparams.ple_n_heads);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_VOCAB_SIZES,  hparams.ple_n_heads);

        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_layer_multipliers);

        // the file stores the head ranges as uint64, so read at that width and narrow to the int32 the gather uses
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_offsets     = {};
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_vocab_sizes = {};
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,     head_offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, head_vocab_sizes);
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if (head_vocab_sizes[h] == 0 ||
                head_offsets[h]     > INT32_MAX ||
                head_vocab_sizes[h] > INT32_MAX ||
                head_offsets[h] + head_vocab_sizes[h] > INT32_MAX) {
                throw std::runtime_error(format("PLE head %u range does not fit the int32 row index", h));
            }
            hparams.ple_head_offsets[h]     = (uint32_t) head_offsets[h];
            hparams.ple_head_vocab_sizes[h] = (uint32_t) head_vocab_sizes[h];
        }
    }

    // linear attention everywhere except every full_attention_interval-th layer
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        qwen4exp_require_nonzero(ml, LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    // the PLE conv history is a row of the recurrent cache, which linear layers alone have
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        if (hparams.is_ple(i) && !hparams.is_recr(i)) {
            throw std::runtime_error(format("PLE layer %u is not a linear attention layer", i));
        }
    }

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_35B_A3B; break;
        case 48: type = LLM_TYPE_A3B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen4exp::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr  = hparams.hc_low_rank;

    const auto nf = nextn_flags(ml, LLM_TENSOR_HC_ATTN_NORM);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // there is no output_norm: the final hyper-connection mixer carries it
    // the gammas load as [n_embd, hc] so the grouped norm multiplies them without a graph reshape
    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { n_embd, hc }, trunk_flags | TENSOR_ALLOW_RESHAPE);
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, trunk_flags);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, trunk_flags);

    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    // flat [ple_head_dim, n_rows] gather target
    if (hparams.ple_n_heads > 0) {
        // the head ranges are what the gather indexes, so they set the minimum row count
        int64_t ple_rows = 0;
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            ple_rows = std::max(ple_rows, (int64_t) hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]);
        }

        // the converter pads the table; a model synthesised from metadata has no tensor to ask
        const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        if (const auto * ple_w = ml.get_weight(ple_name.c_str())) {
            if (ple_w->tensor->ne[1] < ple_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the PLE head ranges (%" PRId64 ")",
                                                ple_name.c_str(), ple_w->tensor->ne[1], ple_rows));
            }
            ple_rows = ple_w->tensor->ne[1];
        }

        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                                           { hparams.ple_head_dim, ple_rows }, TENSOR_READ_LAZY);
        // an FP8 table keeps its checkpoint bytes, so its per-tensor scale is applied after the gather
        per_layer_tok_embd_s = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "scale"), { 1 }, TENSOR_NOT_REQUIRED);
        if (per_layer_tok_embd_s && per_layer_tok_embd_s->type != GGML_TYPE_F32) {
            throw std::runtime_error(format("%s must be F32", per_layer_tok_embd_s->name));
        }
    }

    auto load_block = [&](int il, int flags) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / std::max<int64_t>(n_expert_used, 1);
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        // matmuls that read the same input: try the merged [a | b] weight the converter writes, else the separate ones
        auto create_merged = [&](llm_tensor t_merged, llm_tensor t_a, llm_tensor t_b, int64_t n_in, int64_t n_a, int64_t n_b,
                ggml_tensor *& merged, ggml_tensor *& a, ggml_tensor *& b) {
            if (flags & TENSOR_SKIP) {
                const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;
                create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, skip | TENSOR_SKIP_IF_VIRTUAL);
                create_tensor(tn(t_a,      "weight", il), { n_in, n_a },       skip | TENSOR_SKIP_IF_VIRTUAL);
                create_tensor(tn(t_b,      "weight", il), { n_in, n_b },       skip | TENSOR_SKIP_IF_VIRTUAL);
                return;
            }
            merged = create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!merged) {
                a = create_tensor(tn(t_a, "weight", il), { n_in, n_a }, flags);
                b = create_tensor(tn(t_b, "weight", il), { n_in, n_b }, flags);
            }
        };

        // two HC modules per layer: before the token mixer, before the MoE
        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_ATTN_DOWN, LLM_TENSOR_HC_ATTN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_attn_down_inject, layer.hc_attn_down, layer.hc_attn_inject);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_FFN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN, LLM_TENSOR_HC_FFN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_ffn_down_inject, layer.hc_ffn_down, layer.hc_ffn_inject);

        if (!hparams.is_recr(il)) {
            // full attention: wq holds [q|gate] interleaved per head
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);

            const int64_t idx_dim = hparams.indexer_head_size;
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, flags);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, flags);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, flags);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, flags);
        } else {
            create_merged(LLM_TENSOR_ATTN_QKV_GATE, LLM_TENSOR_ATTN_QKV, LLM_TENSOR_ATTN_GATE, n_embd, key_dim * 2 + value_dim, value_dim,
                    layer.wqkv_z, layer.wqkv, layer.wqkv_gate);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, flags);
            create_merged(LLM_TENSOR_SSM_BETA_ALPHA_CAT, LLM_TENSOR_SSM_BETA, LLM_TENSOR_SSM_ALPHA, n_embd, n_v_heads, n_v_heads,
                    layer.ssm_beta_alpha_cat, layer.ssm_beta, layer.ssm_alpha);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, flags);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, flags);
        }

        if (hparams.is_ple(il)) {
            layer.ple_key        = create_tensor(tn(LLM_TENSOR_PLE_KEY,        "weight", il), { n_embd, hc_dim }, flags);
            layer.ple_value      = create_tensor(tn(LLM_TENSOR_PLE_VALUE,      "weight", il), { n_embd, n_embd }, flags);
            layer.ple_norm_key   = create_tensor(tn(LLM_TENSOR_PLE_NORM_KEY,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_query = create_tensor(tn(LLM_TENSOR_PLE_NORM_QUERY, "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_conv  = create_tensor(tn(LLM_TENSOR_PLE_NORM_CONV,  "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { hparams.ple_conv_kernel, 1, hc_dim }, flags | TENSOR_ALLOW_RESHAPE);
        }

        if (n_expert == 0) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { hparams.n_ff(il), n_embd }, flags);
            return;
        }

        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
        const char * layout = std::getenv("BEL_EXPERT_LAYOUT");
        const int expert_flags = layout && *layout ? flags | TENSOR_READ_LAZY : flags;
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, expert_flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, expert_flags);

        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
    };

    for (int il = 0; il < n_layer; ++il) {
        load_block(il, trunk_flags);
    }

    // the MTP block: one full-attention QSA layer fed by [enorm(e) ; hnorm(h)_s] -> eh_proj per hc stream
    for (int il = n_layer; il < n_layer_all; ++il) {
        load_block(il, mtp_flags);

        auto & nextn = layers[il].nextn;
        nextn.eh_proj      = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,      "weight", il), { 2*n_embd, n_embd }, mtp_flags);
        nextn.enorm        = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,        "weight", il), { n_embd }, mtp_flags);
        // RMS per hc stream of the trunk residual, so the gammas load as [n_embd, hc] like the mixer norms
        nextn.hnorm        = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,        "weight", il), { n_embd, hc }, mtp_flags | TENSOR_ALLOW_RESHAPE);
        nextn.hc_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", il), { n_embd, hc }, mtp_flags | TENSOR_ALLOW_RESHAPE);
        nextn.hc_head_down = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", il), { hc_dim, hc_lr }, mtp_flags);
        nextn.hc_head_up   = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,   "weight", il), { hc_lr, hc_dim }, mtp_flags);
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

// DFlash drafters read the layer inputs as [n_embd, T] rows, so collapse the streams
static ggml_tensor * hc_stream_mean(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];

    ggml_tensor * acc = ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], s*x->nb[1]));
    }

    return ggml_scale(ctx, acc, 1.0f / (float) hc);
}

// Hyper-connections keep hc parallel residual streams [n_embd, hc, T] in place of layer norms.
// build_hc_mix returns the mixed [n_embd, T] stream and the [hc, T] scatter weights.
llama_model_qwen4exp::graph::hc_mix
llama_model_qwen4exp::graph::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        int            il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [n_embd, hc] gamma
    // the converter folded each gamma to (1 + w)
    ggml_tensor * xn = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps), w_norm);
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, "hc_norm", il);

    ggml_tensor * lo = nullptr;
    ggml_tensor * inject = nullptr;
    if (w_down_inject) {
        // one matmul for both: the hc_down rows, then the hc_inject rows
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        ggml_tensor * lo_inject = build_lora_mm(w_down_inject, xn);
        // scale the combined rows before the split; both lo and inject use 1/hc
        lo_inject = ggml_scale(ctx0, lo_inject, 1.0f / (float) hc);
        lo     = ggml_view_2d(ctx0, lo_inject, n_lo, nt, lo_inject->nb[1], 0);
        inject = ggml_view_2d(ctx0, lo_inject, hc, nt, lo_inject->nb[1], ggml_row_size(lo_inject->type, n_lo));
        cb(inject, "hc_inject", il);
    } else {
        lo = ggml_scale(ctx0, build_lora_mm(w_down, xn), 1.0f / (float) hc);
    }
    lo = ggml_silu(ctx0, lo);
    ggml_tensor * gate = build_lora_mm(w_up, lo);
    cb(gate, "hc_gate", il);

    ggml_tensor * mixed = nullptr;
    if (cparams.fused_dsv4_hc_pre && il >= 0) {
        // sigmoid gate and mean over the streams in one op
        mixed = ggml_dsv4_hc_pre_gated(ctx0,
                ggml_reshape_3d(ctx0, xn,   n_embd, hc, nt),
                ggml_reshape_3d(ctx0, gate, n_embd, hc, nt), 1.0f / (float) hc);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, mixed, il});
    } else {
        ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));
        gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

        // collapse the streams by their mean
        mixed = ggml_view_2d(ctx0, gated, n_embd, nt,
                ggml_row_size(gated->type, n_embd) * hc, 0);
        mixed = ggml_cont(ctx0, mixed);
        for (int64_t c = 1; c < hc; ++c) {
            ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                    ggml_row_size(gated->type, n_embd) * hc,
                    ggml_row_size(gated->type, n_embd) * c);
            mixed = ggml_add(ctx0, mixed, s);
        }
        mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
    }
    cb(mixed, "hc_mixed", il);

    if (!w_down_inject && w_inject) {
        inject = ggml_scale(ctx0, build_lora_mm(w_inject, xn), 1.0f / (float) hc);
        cb(inject, "hc_inject", il);
    }

    return { mixed, inject };
}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        int           il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
    ggml_tensor * w = ggml_sigmoid(ctx0, inject);
    w = ggml_scale(ctx0, w, 2.0f);

    ggml_tensor * cur = nullptr;
    if (cparams.fused_dsv4_hc_post && il >= 0) {
        // identity comb: every stream adds the same block output, scaled by its own weight
        cur = ggml_dsv4_hc_post(ctx0, block_out, residual, w, nullptr);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, cur, il});
    } else {
        w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

        ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
        b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

        cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
    }
    cb(cur, "hc_combine", il);

    return cur;
}

llama_model_qwen4exp::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const int64_t hc = hparams.dsv4_hc_mult;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    auto * inp = build_inp_mem_hybrid();

    // qwen4exp always builds llama_memory_hybrid_idx, so this downcast is safe
    // the indexer cache inside it is absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    ggml_tensor * ple_emb = nullptr;
    if (hparams.ple_n_heads > 0) {
        ple_emb = build_inp_ple(mctx_hyb);
        // make sure ple_emb and build_inp_embd are in the same graph split
        ggml_build_forward_expand(gf, ple_emb);
    }

    // the direct-IO paged path stages the token embedding read on the device instead of a host get_rows input
    const char * staging_env = getenv("MOE_PLE_STAGING");
    ggml_tensor * inpL = build_inp_embd(model.tok_embd, 1.0f,
            cparams.moe_direct_io && (!staging_env || atoi(staging_env) != 0));
    cb(inpL, "model.input_embed", -1);
    ggml_build_forward_expand(gf, inpL);

    // the QSA layers share one set of k-pool inputs
    // the CUDA lightning indexer takes 32 or 64 heads, QSA has a few, so it scores with plain ops
    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_idx && hparams.indexer_kpool > 0) {
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // the wide residual starts as hc identical copies of the embedding
    ggml_tensor * res_hc = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(res_hc, "hc_init", -1);
    // make sure hc_init is in the same graph split as the first layer (-sm tensor)
    ggml_build_forward_expand(gf, res_hc);

    for (int il = 0; il < n_layer; ++il) {
        const bool extract = (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il];
        if (extract && !cparams.embeddings_layer_inp_attn) {
            res->t_layer_inp[il] = hc_stream_mean(ctx0, res_hc);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        if (hparams.is_ple(il)) {
            res_hc = build_ple(inp->get_recr(), ple_emb, res_hc, il);
        }

        // speculative pre-kick: start the pager fill for the likely next experts before the router runs
        const char * prekick_env = getenv("MOE_PREKICK");
        const char * doorbell_env = getenv("MOE_DOORBELL");
        const char * split_env = getenv("MOE_SPLIT");
        const char * oracle_dbs_env = getenv("MOE_ORACLE_DBS");
        const bool oracle_dbs = oracle_dbs_env && atoi(oracle_dbs_env) != 0;
        if (n_tokens == 1 && cparams.moe_direct_io &&
            prekick_env && atoi(prekick_env) != 0 && (!doorbell_env || atoi(doorbell_env) != 0) &&
            (!split_env || atoi(split_env) != 0) && !oracle_dbs &&
            moe_n_layer > il && moe_table && moe_table[il] && moe_up && moe_up[il]) {
            hc_mix pre_mix = build_hc_mix(res_hc,
                    model.layers[il].hc_ffn_norm, model.layers[il].hc_ffn_down,
                    model.layers[il].hc_ffn_up, nullptr, nullptr, il);
            ggml_tensor * pre_logits = build_lora_mm(model.layers[il].ffn_gate_inp, pre_mix.cur);
            cb(pre_logits, "pre_attn_logits", il);
            const int32_t sentinel = (int32_t) (((ggml_tensor *) moe_up[il])->ne[2] - 1);
            // Rule A: the kernel masks VRAM-resident experts on device before
            // the top-K selection, so the plan holds only cold misses
            const char * count_env = getenv("MOE_PREKICK_M");
            int count = count_env ? atoi(count_env) : 2;
            if (count < 2 || count > 3) count = 2;
            ggml_tensor * prekick = ggml_moe_slot_prekick(ctx0, pre_logits,
                    (ggml_tensor *) moe_table[il], il, sentinel, count);
            cb(prekick, "ffn_moe_prekick", il);
            ggml_build_forward_expand(gf, prekick);
        }

        hc_mix attn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject,
                model.layers[il].hc_attn_down_inject,
                il);
        ggml_tensor * cur = attn_mix.cur;

        if (extract && cparams.embeddings_layer_inp_attn) {
            res->t_layer_inp[il] = cur;
        }
        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
        }

        if (il == n_layer - 1 && crop_before_nextn(inp_out_ids)) {
            // everything below is per token, so drop the rows that produce no output
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            attn_mix.inject = ggml_get_rows(ctx0, attn_mix.inject, inp_out_ids);

            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }

        res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

        hc_mix ffn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject,
                model.layers[il].hc_ffn_down_inject,
                il);
        cur = ffn_mix.cur;

        cur = build_layer_ffn(cur, il);
        cb(cur, "ffn_out", il);

        res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

        // "l_last" is the layer output name that build_cvec and imatrix look for
        cb(res_hc, "l_last", il);
    }

    // the MTP head reads the hc-wide residual, before the final mixer
    res->t_h_nextn = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
    cb(res->t_h_nextn, "h_nextn", -1);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    if (crop_after_nextn(inp_out_ids)) {
        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    // the final mixer is the output norm: there is no separate one
    hc_mix head_mix = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, -1);
    ggml_tensor * cur = head_mix.cur;

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

llama_model_qwen4exp::graph_mtp::graph_mtp(const llm_graph_params & params) :
    graph(params, no_build{}) {
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "qwen4exp MTP has a single block");
    ASSERT_EMBD_OR_TOKEN(ubatch);

    const int64_t hc = hparams.dsv4_hc_mult;
    GGML_ASSERT(hparams.n_embd_out() == (uint32_t) (n_embd*hc) && "qwen4exp MTP hidden width mismatch");

    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && layer.nextn.enorm && layer.nextn.hnorm && layer.nextn.hc_head_norm &&
            "MTP block missing, load the model with MTP enabled");

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd_out());

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd_out());

    ggml_tensor * tok_embd;
    if (ubatch.token) {
        tok_embd = ggml_get_rows(ctx0, model.tok_embd, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    ggml_tensor * h = inp->h;

    res->add_input(std::move(inp));

    auto * inp_hyb = build_inp_mem_hybrid();
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp_hyb->mctx);

    // the draft memory has no recurrent layer, but its input still has to be allocated
    ggml_build_forward_expand(gf, inp_hyb->get_recr()->s_copy);

    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_hyb->get_idx() && hparams.indexer_kpool > 0) {
        GGML_ASSERT(mctx_hyb->get_idx()->get_n_kv() == mctx_hyb->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    ggml_tensor * h_norm = build_norm(ggml_reshape_3d(ctx0, h, n_embd, hc, n_tokens), layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    e_norm = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * res_hc = build_lora_mm(layer.nextn.eh_proj, ggml_concat(ctx0, e_norm, h_norm, 0)); // [n_embd, hc, n_tokens]
    cb(res_hc, "mtp_eh_proj", il);

    hc_mix attn_mix = build_hc_mix(res_hc, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up, layer.hc_attn_inject, layer.hc_attn_down_inject, il);
    ggml_tensor * cur    = attn_mix.cur;
    cur    = build_layer_attn(inp_hyb->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
    res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

    hc_mix ffn_mix = build_hc_mix(res_hc, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up, layer.hc_ffn_inject, layer.hc_ffn_down_inject, il);
    cur    = ffn_mix.cur;
    cur    = build_layer_ffn(cur, il);
    res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

    // the next draft step reads this residual as its h
    ggml_tensor * flat     = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, n_tokens);
    ggml_tensor * flat_out = inp_out_ids ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;
    res->t_h_nextn = cparams.embeddings_nextn_masked ? flat_out : flat;
    cb(res->t_h_nextn, "h_nextn", il);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    hc_mix head_mix = build_hc_mix(ggml_reshape_3d(ctx0, flat_out, n_embd, hc, flat_out->ne[1]),
            layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up,
            nullptr, nullptr, il);
    cur = head_mix.cur;
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    if (model.layers[il].wqkv_z) {
        // qkv and z read the same input: one matmul, then the qkv rows and the z rows
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "gdn_qkvz_proj", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input);
    cb(qkv_mixed, "gdn_qkv_proj", il);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen4exp::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    // the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated);
}

// QSA k-pool inputs, shared by the QSA layers: blocks of compress_ratio cells in sequence order, see llama_memory_hybrid_idx
class llama_model_qwen4exp::llm_graph_input_kpool : public llm_graph_input_i {
public:
    llm_graph_input_kpool(const llama_memory_hybrid_idx_context * mctx, uint32_t kpool) : mctx(mctx), kpool(kpool) {}
    virtual ~llm_graph_input_kpool() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        mctx->set_input_kpool(pool_cells, pool_idxs, pool_mask, tail_idxs, nullptr, new_pool_idxs, new_pool_rep,
                              ubatch, new_pool_pos, pool_visible, k_idxs, raw_k_idxs);
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        bool res = true;

        res &= k_idxs->ne[0]     == params.ubatch.n_tokens;
        res &= (raw_k_idxs != nullptr) == mctx->is_compact_idx();
        res &= raw_version       == mctx->get_raw_version();
        res &= pool_cells->ne[0] == mctx->get_n_kpool();
        res &= tail_idxs->ne[1]  == params.ubatch.n_tokens;
        // the scatter mask shape follows n_kv
        res &= n_kv              == idx->get_n_kv();
        res &= n_new             == mctx->get_n_kpool_new();

        return res;
    }

    ggml_tensor * k_idxs        = nullptr; // I64 [n_tokens]
    ggml_tensor * raw_k_idxs    = nullptr; // I64 [n_tokens] in compact_idx mode
    ggml_tensor * pool_cells    = nullptr; // I32 [n_pool]         cell caching each block's pooled key
    ggml_tensor * pool_idxs     = nullptr; // I32 [kpool, n_pool]  member cells per block, n_kv sentinel for the padded blocks
    ggml_tensor * pool_mask     = nullptr; // F16 [n_pool, n_tokens]
    ggml_tensor * pool_visible  = nullptr; // I32 [2, n_tokens] begin/end in pool order
    ggml_tensor * tail_idxs     = nullptr; // I32 [kpool - 1, n_tokens]
    ggml_tensor * new_pool_idxs = nullptr; // I32 [kpool, n_new]   members of the blocks to re-pool this ubatch
    ggml_tensor * new_pool_flat = nullptr; // I32 [kpool*n_new]    view of new_pool_idxs, shared by the QSA layers
    ggml_tensor * new_pool_rep  = nullptr; // I64 [n_new]          cell to write each new pooled key into
    ggml_tensor * new_pool_pos  = nullptr; // I32 [4*n_new]        M-RoPE position of each new block's first member

    const llama_memory_hybrid_idx_context * mctx;
    const uint32_t kpool;
    uint32_t n_new = 0; // padded to a stable bound, never below 1
    uint32_t n_sel = 0;
    uint32_t n_kv  = 0;
    uint32_t raw_version = 0;
};

llama_model_qwen4exp::llm_graph_input_kpool * llama_model_qwen4exp::graph::build_inp_kpool(const llama_memory_hybrid_idx_context * mctx_hyb) {
    const auto * mctx_idx = mctx_hyb->get_idx();
    GGML_ASSERT(mctx_idx != nullptr);

    const uint32_t kpool  = hparams.indexer_kpool;
    const uint32_t n_pool = mctx_hyb->get_n_kpool();

    const bool compact = mctx_hyb->has_host_attn();
    if (compact && (!cparams.flash_attn || mctx_hyb->get_n_stream() != 1 || kpool != 4 ||
            hparams.indexer_head_size != 128 || hparams.indexer_n_head != 4 || hparams.indexer_top_k != 2048 ||
            hparams.attn_soft_cap || hparams.f_max_alibi_bias > 0.0f || n_tokens > 16383)) {
        throw std::runtime_error("BEL_QSA_HOST_MIB requires Qwen4 QSA 4x128/2048, flash attention and one KV stream");
    }

    auto inp = std::make_unique<llm_graph_input_kpool>(mctx_hyb, kpool);

    inp->k_idxs     = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    if (mctx_hyb->is_compact_idx()) {
        ggml_build_forward_expand(gf, inp->k_idxs);
        inp->raw_k_idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tokens);
        ggml_set_input(inp->raw_k_idxs);
        ggml_build_forward_expand(gf, inp->raw_k_idxs);
        inp->raw_version = mctx_hyb->get_raw_version();
    }
    inp->pool_cells = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool);
    inp->pool_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
    if (compact) {
        inp->pool_visible = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 2, n_tokens);
    } else {
        inp->pool_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
    }
    ggml_tensor * pool_visibility = compact ? inp->pool_visible : inp->pool_mask;
    inp->tail_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1, n_tokens);
    ggml_set_input(inp->pool_cells);
    ggml_set_input(inp->pool_idxs);
    ggml_set_input(pool_visibility);
    ggml_set_input(inp->tail_idxs);

    // set_input fills them all, so keep them allocated even when no op reads them
    ggml_build_forward_expand(gf, inp->pool_cells);
    ggml_build_forward_expand(gf, inp->pool_idxs);
    ggml_build_forward_expand(gf, pool_visibility);
    ggml_build_forward_expand(gf, inp->tail_idxs);

    inp->n_kv  = mctx_idx->get_n_kv();
    inp->n_new = mctx_hyb->get_n_kpool_new();
    // the top blocks plus the tail
    inp->n_sel = kpool*std::min<uint32_t>(n_pool, hparams.indexer_top_k / kpool) + kpool - 1;

    inp->new_pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, inp->n_new);
    ggml_set_input(inp->new_pool_idxs);
    // one view for all layers: each view of a host input is a separate upload
    inp->new_pool_flat = ggml_reshape_1d(ctx0, inp->new_pool_idxs, kpool*inp->n_new);
    // one scatter row per new pool, each a distinct rep row (see kpool_build_state)
    inp->new_pool_rep = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, inp->n_new);
    ggml_set_input(inp->new_pool_rep);
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*inp->n_new);
    ggml_set_input(inp->new_pool_pos);

    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

// QSA attends to the top blocks of compress_ratio cells plus the incomplete tail, like the glm5-next k-pool indexer
// a block is scored by one pooled key: the mean of its raw indexer keys, normed and rotated to its first member
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *                 inp_kpool,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        int                                     il) {
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = inp_kpool->pool_cells->ne[0];
    const int64_t n_new   = inp_kpool->n_new;

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);

    // cache rows store raw key | pooled key: pooling precedes norm and rotation, so the raw key gets neither
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    cb(k_raw, "indexer_k_raw", il);

    // the raw keys and the persistent pooled slots, see llama_memory_hybrid_idx::mem_idx_stale
    auto kpool_cache = mctx_hyb->get_kpool_access(ctx0, il, idx_dim);
    if (mctx_hyb->is_compact_idx()) {
        ggml_build_forward_expand(gf, kpool_cache.store_raw_k(k_raw, inp_kpool->raw_k_idxs));
    } else {
        ggml_tensor * pzero  = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, idx_dim, n_tokens), 0.0f);
        ggml_tensor * packed = ggml_reshape_3d(ctx0, ggml_concat(ctx0, k_raw, pzero, 0), 2*idx_dim, 1, n_tokens);
        ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, packed, inp_kpool->k_idxs, il));
    }

    // pool only the blocks this ubatch completes or regroups
    ggml_tensor * rows = kpool_cache.gather_key_gate(inp_kpool->new_pool_flat);
    rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, n_new);

    // mean over the members; kpool is small, so summing slices beats a transpose plus sum_rows
    ggml_tensor * pooled_new = nullptr;
    for (int64_t i = 0; i < kpool; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_new, rows->nb[2], i*rows->nb[1]);
        pooled_new = pooled_new ? ggml_add(ctx0, pooled_new, slice) : ggml_cont(ctx0, slice);
    }
    pooled_new = ggml_scale(ctx0, pooled_new, 1.0f/(float) kpool);
    pooled_new = build_norm(pooled_new, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);

    pooled_new = ggml_reshape_3d(ctx0, pooled_new, idx_dim, 1, n_new);
    pooled_new = build_rope(pooled_new, inp_kpool->new_pool_pos, il);
    pooled_new = ggml_reshape_2d(ctx0, pooled_new, idx_dim, n_new);
    cb(pooled_new, "indexer_pool_k_new", il);

    // scatter the fresh pooled keys into their rep rows, then gather all n_pool of them by cell:
    // the older pools come from the rows earlier ubatches wrote
    ggml_build_forward_expand(gf, kpool_cache.scatter_pooled(pooled_new, inp_kpool->new_pool_rep));
    ggml_tensor * q = build_lora_mm(model.layers[il].index_q_proj, cur);
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
    q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
    q = build_rope(q, inp_pos, il);
    cb(q, "indexer_q", il);

    // the reference sums the rectified head scores unweighted, scaled by 1/sqrt(head_dim),
    // which is the lightning indexer with every head weight set to that scale
    ggml_tensor * weights = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, n_tokens), 1.0f/sqrtf((float) idx_dim));
    if (inp_kpool->pool_visible) {
        auto * k = kpool_cache.get_pooled();
        if (k->type != GGML_TYPE_Q4_0) {
            throw std::runtime_error("BEL_QSA_HOST_MIB requires Q4_0 index keys");
        }
        auto * rows = ggml_lightning_indexer_qsa(ctx0, q, k, weights, inp_kpool->pool_visible, inp_kpool->pool_cells,
                inp_kpool->pool_idxs, inp_kpool->tail_idxs, inp_kpool->n_kv);
        if (!ggml_backend_dev_supports_op(model.dev_layer(il), rows)) {
            throw std::runtime_error("BEL_QSA_HOST_MIB requires a CUDA backend with tiled QSA support");
        }
        cb(rows, "indexer_rows", il);
        return rows;
    }

    ggml_tensor * pooled = kpool_cache.gather_pooled(inp_kpool->pool_cells);
    pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_pool);
    cb(pooled, "indexer_k", il);
    ggml_tensor * score = ggml_lightning_indexer(ctx0, q, pooled, weights, inp_kpool->pool_mask); // [n_pool, n_tokens]
    cb(score, "indexer_score", il);

    const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);
    ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool); // [n_top_pool, n_tokens], unordered
    cb(top_k, "indexer_top_k", il);

    // flash attention requires an f16 mask
    const ggml_type type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    // keep the cells of the live picked pools and the tail, -inf elsewhere
    // all retained cells are in the token's sequence, so the kq_mask is not needed
    if (cparams.fused_top_k_mask) {
        GGML_ASSERT(kpool*n_top_pool + inp_kpool->tail_idxs->ne[0] == inp_kpool->n_sel);

        ggml_tensor * keep = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, type_mask, inp_kpool->n_kv), 0.0f);
        ggml_tensor * sel  = ggml_top_k_mask(ctx0, keep, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs); // [n_kv, n_tokens]
        res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, sel, il});
        cb(sel, "indexer_sel", il);

        return sel;
    }

    // the top blocks, then the incomplete tail with n_kv for missing cells
    ggml_tensor * sel_idx = ggml_get_rows(ctx0, inp_kpool->pool_idxs,
            ggml_reshape_1d(ctx0, top_k, n_top_pool*n_tokens)); // [kpool, n_top_pool*n_tokens]
    sel_idx = ggml_reshape_2d(ctx0, sel_idx, kpool*n_top_pool, n_tokens);
    sel_idx = ggml_concat(ctx0, sel_idx, inp_kpool->tail_idxs, 0);
    const int64_t n_sel = sel_idx->ne[0];
    GGML_ASSERT(n_sel == inp_kpool->n_sel);

    ggml_build_forward_expand(gf, sel_idx);

    // TODO: figure out to reduce the large copmute buffer that this creates

    // scatter zeros for the selected cells into an all -inf row, each dead slot into its own dump row n_kv + slot
    // seeding from sel_idx ties the scatter storage lifetime to this layer
    const int64_t n_kv = inp_kpool->n_kv;

    ggml_tensor * mask_all = ggml_new_tensor_4d(ctx0, type_mask, n_kv + n_sel, 1, 1, 1);
    mask_all = ggml_fill(ctx0, mask_all, -INFINITY);
    mask_all = ggml_repeat_4d(ctx0, mask_all, n_kv + n_sel, n_tokens, 1, 1);
    mask_all = ggml_reshape_3d(ctx0, mask_all, 1, n_kv + n_sel, n_tokens);

    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, type_mask, n_sel, 1, 1, 1);
    zeros = ggml_fill(ctx0, zeros, 0.0f);
    zeros = ggml_repeat_4d(ctx0, zeros, n_sel, n_tokens, 1, 1);
    zeros = ggml_reshape_3d(ctx0, zeros, 1, n_sel, n_tokens);

    // live slots address disjoint cells, but padded pools and missing tail cells share the n_kv sentinel, and
    // top_k fills a short selection with invisible pools that can overlap the tail, so the scatter would write
    // some cells from several threads: map every dead slot to its own dump row, idx = dump + live*(idx - dump)
    // a picked pool is live when visible: a visible score is a rectified sum >= 0, an invisible one is -inf
    ggml_tensor * top_score = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score, 1, n_pool, n_tokens), top_k); // [1, n_top_pool, n_tokens]
    ggml_tensor * live_pool = ggml_clamp(ctx0, ggml_scale_bias(ctx0, top_score, 1.0f, 1.0f), 0.0f, 1.0f);
    live_pool = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, live_pool, kpool, n_top_pool, n_tokens, 1), kpool*n_top_pool, n_tokens);
    // a tail cell is live unless it is the n_kv sentinel
    ggml_tensor * live_tail = ggml_cast(ctx0, inp_kpool->tail_idxs, GGML_TYPE_F32);
    live_tail = ggml_clamp(ctx0, ggml_scale_bias(ctx0, live_tail, -1.0f, (float) n_kv), 0.0f, 1.0f);
    ggml_tensor * live = ggml_concat(ctx0, live_pool, live_tail, 0); // [n_sel, n_tokens]

    // dump rows n_kv + slot as a cumulative sum: the meta backend cannot split an arange, which has no source
    ggml_tensor * dump  = ggml_scale_bias(ctx0, ggml_cumsum(ctx0, ggml_fill(ctx0, live, 1.0f)), 1.0f, (float) (n_kv - 1));
    ggml_tensor * idx_f = ggml_cast(ctx0, sel_idx, GGML_TYPE_F32);
    idx_f   = ggml_add(ctx0, ggml_mul(ctx0, ggml_sub(ctx0, idx_f, dump), live), dump);
    sel_idx = ggml_cast(ctx0, idx_f, GGML_TYPE_I32);

    ggml_tensor * sel = ggml_set_rows(ctx0, mask_all, zeros, ggml_reshape_3d(ctx0, sel_idx, n_sel, n_tokens, 1));

    sel = ggml_view_2d(ctx0, sel, n_kv, n_tokens, sel->nb[2], 0);
    sel = ggml_cont(ctx0, sel);
    cb(sel, "indexer_sel", il);

    return sel;
}

#if defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP) // CUDA-only Betelgeuse path
static int32_t qwen4_host_op_param(const ggml_tensor * tensor, uint32_t index) {
    int32_t value;
    std::memcpy(&value, &tensor->op_params[GGML_INTERNAL_OP_PARAMS + index], sizeof(value));
    return value;
}

static void qwen4_host_store(ggml_tensor * dst, int, int, void * userdata) {
    const auto * k = dst->src[0];
    const auto * v = dst->src[1];
    const auto * k_idx = dst->src[2];
    const auto * v_idx = dst->src[3];
    GGML_ASSERT(k->type == GGML_TYPE_Q4_0 && v->type == GGML_TYPE_Q4_0 && k_idx->type == GGML_TYPE_I64 && v_idx->type == GGML_TYPE_I64);
    auto * store = static_cast<qsa_host::store *>(userdata);
    GGML_ASSERT(store != nullptr && k->ne[0] == 512 && v->ne[0] == 512 && k->ne[1] == v->ne[1]);
    const auto * k_cells = static_cast<const int64_t *>(k_idx->data);
    const auto * v_cells = static_cast<const int64_t *>(v_idx->data);
    const size_t k_bytes = ggml_row_size(GGML_TYPE_Q4_0, k->ne[0]);
    const size_t v_bytes = ggml_row_size(GGML_TYPE_Q4_0, v->ne[0]);
    const size_t row_bytes = k_bytes + v_bytes;
    std::vector<uint32_t> cells(k->ne[1]);
    std::vector<unsigned char> rows(k->ne[1]*row_bytes);
    for (int64_t row = 0; row < k->ne[1]; ++row) {
        const int64_t kc = k_cells[row];
        const int64_t vc = v_cells[row];
        GGML_ASSERT(kc >= 0 && kc == vc && kc <= UINT32_MAX);
        cells[row] = kc;
        std::memcpy(rows.data() + row*row_bytes, static_cast<const char *>(k->data) + row*k->nb[1], k_bytes);
        std::memcpy(rows.data() + row*row_bytes + k_bytes, static_cast<const char *>(v->data) + row*v->nb[1], v_bytes);
    }
    store->write_rows(qwen4_host_op_param(dst, 0), cells.data(), rows.data(), cells.size());
    *static_cast<int32_t *>(dst->data) = 0;
}

static float qwen4_host_load_f32(const ggml_tensor * tensor, int64_t row, int64_t col) {
    const char * base = static_cast<const char *>(tensor->data) + row*tensor->nb[1] + col*tensor->nb[0];
    switch (tensor->type) {
        case GGML_TYPE_F32: return *reinterpret_cast<const float *>(base);
        case GGML_TYPE_F16: return ggml_fp16_to_fp32(*reinterpret_cast<const ggml_fp16_t *>(base));
        case GGML_TYPE_BF16: return ggml_bf16_to_fp32(*reinterpret_cast<const ggml_bf16_t *>(base));
        default: GGML_ABORT("unsupported QSA host quantize source type");
    }
}

// CPU fallback: pack fresh K/V rows as NVFP4 into a Q4_0-typed scratch tensor.
// The store then copies those bytes unchanged, exactly as for cast Q4_0 rows.
static void qwen4_host_quantize(ggml_tensor * dst, int ith, int, void *) {
    if (ith != 0) return;
    const auto * src = dst->src[0];
    GGML_ASSERT(src->ne[0] == 512 && dst->ne[0] == 512 && src->ne[1] == dst->ne[1] &&
            src->nb[0] == ggml_type_size(src->type));
    auto * out = static_cast<uint8_t *>(dst->data);
    float x[512];
    for (int64_t row = 0; row < src->ne[1]; ++row) {
        for (int64_t col = 0; col < 512; ++col) x[col] = qwen4_host_load_f32(src, row, col);
        qsa_host::quantize_nvfp4_row_cpu(x, out + row*288);
    }
}

static void qwen4_host_quantize_cuda(ggml_tensor * dst, void * stream_ptr, void *) {
    const auto * src = dst->src[0];
    GGML_ASSERT(src->ne[0] == 512 && dst->ne[0] == 512 && src->ne[1] == dst->ne[1] &&
            src->nb[0] == ggml_type_size(src->type));
    uint32_t kind;
    switch (src->type) {
        case GGML_TYPE_F32: kind = 0; break;
        case GGML_TYPE_F16: kind = 1; break;
        case GGML_TYPE_BF16: kind = 2; break;
        default: GGML_ABORT("unsupported QSA host quantize source type");
    }
    qsa_host::quantize_nvfp4_cuda(src->data, kind, (uint32_t) src->ne[1], src->nb[1], dst->data,
            reinterpret_cast<cudaStream_t>(stream_ptr));
}

static void qwen4_direct_append_cuda(ggml_tensor * dst, void * stream_ptr, void * userdata) {
    auto * store = static_cast<qsa_host::store *>(userdata);
    const auto * k = dst->src[0];
    const auto * v = dst->src[1];
    const auto * ki = dst->src[2];
    const auto * vi = dst->src[3];
    GGML_ASSERT(k->type == GGML_TYPE_Q4_0 && v->type == k->type && k->ne[0] == 512 && ggml_are_same_shape(k, v));
    GGML_ASSERT(ki->type == GGML_TYPE_I64 && vi->type == ki->type && ggml_nelements(ki) == k->ne[1] && ggml_nelements(vi) == k->ne[1]);
    GGML_ASSERT(ggml_is_contiguous(k) && ggml_is_contiguous(v) && ggml_is_contiguous(ki) && ggml_is_contiguous(vi));
    store->append_direct(qwen4_host_op_param(dst, 0), k->data, v->data, static_cast<const int64_t *>(ki->data),
            static_cast<const int64_t *>(vi->data), k->ne[1], reinterpret_cast<cudaStream_t>(stream_ptr));
}

static void qwen4_host_gather_cuda(ggml_tensor * dst, void * stream_ptr, void * userdata) {
    const auto * ids = dst->src[0];
    auto * store = static_cast<qsa_host::store *>(userdata);
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids));
    GGML_ASSERT(store != nullptr);
    const size_t stride = ids->ne[0];
    const size_t width = ids->ne[1];
    const auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    // kinds: 0 compact Q4, 1 compact mask, 2 compact NVFP4 F16,
    //        3 dense Q4, 4 dense mask, 5 dense NVFP4 F16
    const int32_t kind = qwen4_host_op_param(dst, 2);
    if (kind == 1) {
        try {
            store->build_compact_mask_bitmap_cuda(static_cast<const int32_t *>(ids->data), stride, width,
                    qwen4_host_op_param(dst, 1), dst->ne[0], dst->data, stream);
        } catch (const std::invalid_argument &) {
            store->build_compact_mask_cuda(static_cast<const int32_t *>(ids->data), stride, width,
                    qwen4_host_op_param(dst, 1), dst->ne[0], dst->data, stream);
        }
        return;
    }
    if (kind == 4) {
        store->build_mask_cuda(static_cast<const int32_t *>(ids->data), stride, width,
                qwen4_host_op_param(dst, 1), dst->ne[0], dst->data, stream);
        return;
    }
    GGML_ASSERT((kind == 0 && dst->type == GGML_TYPE_Q4_0) || (kind == 3 && dst->type == GGML_TYPE_Q4_0) ||
            (kind == 2 && dst->type == GGML_TYPE_F16) || (kind == 5 && dst->type == GGML_TYPE_F16));
    if (store->direct()) {
        GGML_ASSERT((kind == 5 || kind == 2) && dst->ne[0] == 512 && dst->ne[1] == 1 && dst->ne[3] == 2);
        store->gather_direct(qwen4_host_op_param(dst, 0), static_cast<const int32_t *>(ids->data), stride*width,
                qwen4_host_op_param(dst, 1), dst->ne[2], dst->data, stream, kind == 2);
        return;
    }
    GGML_ASSERT(dst->ne[0] == 256 && dst->ne[1] == 2 && dst->ne[3] == 2);
    const uint32_t cap = dst->ne[2];
    const uint32_t n_cells = qwen4_host_op_param(dst, 1);
    const auto start = std::chrono::steady_clock::now();
    thread_local std::vector<uint32_t> selected;
    const bool dense = kind >= 3;
    if (dense) {
        store->select_union_bitmap_cuda(static_cast<const int32_t *>(ids->data), stride*width, n_cells, stream, selected);
    } else {
        try {
            store->select_union_bitmap_cuda(static_cast<const int32_t *>(ids->data), stride*width, n_cells, stream, selected);
        } catch (const std::invalid_argument &) {
            store->select_union_cuda(static_cast<const int32_t *>(ids->data), stride*width, n_cells, stream, selected);
        }
    }
    GGML_ASSERT(selected.size() <= cap);
    if (selected.empty()) {
        if (kind == 2 || kind == 5) {
            GGML_ASSERT(cudaMemsetAsync(dst->data, 0, size_t(cap)*2048, stream) == cudaSuccess);
        } else {
            store->clear_q4_cuda(dst->data, n_cells, cap, stream);
        }
    } else {
        auto tile = store->gather(qwen4_host_op_param(dst, 0), selected);
        if (kind == 2) {
            tile.copy_nvfp4_f16_compact(dst->data, selected.size(), cap, stream);
        } else if (kind == 5) {
            tile.copy_nvfp4_f16_dense(dst->data, selected.data(), selected.size(), n_cells, cap, stream);
        } else if (kind == 3) {
            tile.copy_q4(dst->data, selected.data(), selected.size(), n_cells, cap, stream);
        } else {
            tile.copy_q4_compact(dst->data, selected.size(), cap, stream);
        }
    }
    store->record_gather_time(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start).count());
}

static void qwen4_host_gather(ggml_tensor * dst, int, int, void * userdata) {
    const auto * ids = dst->src[0];
    auto * store = static_cast<qsa_host::store *>(userdata);
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids));
    GGML_ASSERT(store != nullptr);
    const int64_t stride = ids->ne[0];
    const int64_t width = ids->ne[1];
    constexpr size_t row_bytes = 576;
    const int64_t n_cells = qwen4_host_op_param(dst, 1);
    const auto * cells = static_cast<const int32_t *>(ids->data);
    const auto start = std::chrono::steady_clock::now();
    // kinds: 0 compact Q4, 1 compact mask, 2 compact NVFP4 F16,
    //        3 dense Q4, 4 dense mask, 5 dense NVFP4 F16
    const int32_t kind = qwen4_host_op_param(dst, 2);
    const uint32_t selection_cap = (kind == 1 || kind == 4) ? dst->ne[0] : dst->ne[2];
    const auto selection = qsa_host::plan(cells, size_t(stride)*width, n_cells, selection_cap);
    if (kind == 4) {
        const size_t cap = dst->ne[0];
        auto * mask = static_cast<ggml_fp16_t *>(dst->data);
        std::fill(mask, mask + cap*width, ggml_fp32_to_fp16(-INFINITY));
        for (int64_t i = 0; i < width; ++i) {
            for (int64_t j = 0; j < stride; ++j) {
                const int32_t cell = cells[i*stride + j];
                if (cell < 0) continue;
                GGML_ASSERT(cell < n_cells && size_t(cell) < cap);
                mask[i*cap + cell] = 0;
            }
        }
    } else if (kind == 1) {
        const size_t cap = dst->ne[0];
        auto * mask = static_cast<ggml_fp16_t *>(dst->data);
        std::fill(mask, mask + cap*width, ggml_fp32_to_fp16(-INFINITY));
        for (size_t i = 0; i < selection.local.size(); ++i) {
            if (selection.local[i] >= 0) mask[(i/stride)*cap + selection.local[i]] = 0;
        }
    } else if (kind == 2 || kind == 5) {
        GGML_ASSERT(dst->type == GGML_TYPE_F16 && dst->ne[0] == 256 && dst->ne[1] == 2 && dst->ne[3] == 2);
        const size_t cap = dst->ne[2];
        GGML_ASSERT(selection.cells.size() <= cap);
        auto * output = static_cast<ggml_fp16_t *>(dst->data);
        std::memset(output, 0, cap*2048);
        std::vector<unsigned char> raw(selection.cells.size()*row_bytes);
        if (!selection.cells.empty()) {
            auto tile = store->gather(qwen4_host_op_param(dst, 0), selection.cells);
            tile.copy_to_host(raw.data(), raw.size());
            float x[512];
            for (size_t row = 0; row < selection.cells.size(); ++row) {
                const size_t dst_row = kind == 5 ? selection.cells[row] : row;
                const uint8_t * stored = raw.data() + row*row_bytes;
                qsa_host::dequantize_nvfp4_row_cpu(stored, x); // K: both heads
                for (size_t i = 0; i < 512; ++i) output[dst_row*512 + i] = ggml_fp32_to_fp16(x[i]);
                qsa_host::dequantize_nvfp4_row_cpu(stored + 288, x); // V: both heads
                for (size_t i = 0; i < 512; ++i) output[cap*512 + dst_row*512 + i] = ggml_fp32_to_fp16(x[i]);
            }
        }
    } else {
        GGML_ASSERT((kind == 0 || kind == 3) && dst->type == GGML_TYPE_Q4_0 && dst->ne[0] == 256 && dst->ne[1] == 2 && dst->ne[3] == 2);
        const size_t cap = dst->ne[2];
        GGML_ASSERT(selection.cells.size() <= cap);
        auto * output = static_cast<unsigned char *>(dst->data);
        std::memset(output, 0, cap*row_bytes);
        std::vector<unsigned char> raw(selection.cells.size()*row_bytes);
        if (!selection.cells.empty()) {
            auto tile = store->gather(qwen4_host_op_param(dst, 0), selection.cells);
            tile.copy_to_host(raw.data(), raw.size());
            for (size_t row = 0; row < selection.cells.size(); ++row) {
                const size_t dst_row = kind == 3 ? selection.cells[row] : row;
                std::memcpy(output + dst_row*288, raw.data() + row*row_bytes, 288);
                std::memcpy(output + cap*288 + dst_row*288, raw.data() + row*row_bytes + 288, 288);
            }
        }
    }
    store->record_gather_time(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
}

// Layer-streamed prefill callbacks (kinds via op_params[2]: 0 load, 1 append,
// 2 dequant+remap, 3 writeback). CPU versions pass a null stream; the store
// then synchronizes on its sync stream.
static void qwen4_host_layer_load_cpu(ggml_tensor * dst, int, int, void * userdata) {
    auto * store = static_cast<qsa_host::store *>(userdata);
    const auto * idx = dst->src[0];
    const int64_t first = static_cast<const int64_t *>(idx->data)[0];
    store->load_layer((uint32_t) qwen4_host_op_param(dst, 0), (uint32_t) first, nullptr);
    *static_cast<int32_t *>(dst->data) = 0;
}

static void qwen4_host_layer_append_cpu(ggml_tensor * dst, int, int, void * userdata) {
    auto * store = static_cast<qsa_host::store *>(userdata);
    const auto * kk = dst->src[0];
    const auto * vv = dst->src[1];
    const auto * idx = dst->src[2];
    store->append_layer_rows(kk->data, vv->data, static_cast<const int64_t *>(idx->data),
            (uint32_t) kk->ne[1], nullptr);
    *static_cast<int32_t *>(dst->data) = 0;
}

static void qwen4_host_layer_dequant_cpu(ggml_tensor * dst, int, int, void * userdata) {
    auto * store = static_cast<qsa_host::store *>(userdata);
    const auto * ids = dst->src[0];
    store->dequant_layer_tiles(static_cast<const int32_t *>(ids->data), ids->ne[0], ids->ne[1],
            (uint32_t) dst->ne[2], (uint32_t) ids->ne[0], dst->data,
            static_cast<int32_t *>(dst->src[2]->data), static_cast<uint16_t *>(dst->src[3]->data), nullptr);
}

static void qwen4_host_layer_remap_cpu(ggml_tensor * dst, int, int, void * userdata) {
    auto * store = static_cast<qsa_host::store *>(userdata);
    const auto * ids = dst->src[0];
    store->remap_layer_tiles(static_cast<const int32_t *>(ids->data), ids->ne[0], ids->ne[1],
            (uint32_t) ids->ne[0], static_cast<int32_t *>(dst->data), nullptr, nullptr);
}

static void qwen4_host_layer_mask_cpu(ggml_tensor * dst, int, int, void * userdata) {
    auto * store = static_cast<qsa_host::store *>(userdata);
    const auto * ids = dst->src[0];
    store->mask_layer_tiles(static_cast<const int32_t *>(ids->data), ids->ne[0], ids->ne[1],
            (uint32_t) ids->ne[0], static_cast<uint16_t *>(dst->data), nullptr);
}

static void qwen4_host_layer_writeback_cpu(ggml_tensor * dst, int, int, void * userdata) {
    auto * store = static_cast<qsa_host::store *>(userdata);
    const auto * idx = dst->src[1];
    store->writeback_layer_rows((uint32_t) qwen4_host_op_param(dst, 0),
            static_cast<const int64_t *>(idx->data), (uint32_t) idx->ne[0], nullptr);
    *static_cast<int32_t *>(dst->data) = 0;
}

static void qwen4_host_layer_ops_cuda(ggml_tensor * dst, void * stream_ptr, void * userdata) {
    auto * store = static_cast<qsa_host::store *>(userdata);
    const auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    switch (qwen4_host_op_param(dst, 2)) {
        case 0: {
            const auto * idx = dst->src[0];
            int64_t first = 0;
            GGML_ASSERT(cudaMemcpy(&first, idx->data, sizeof(first), cudaMemcpyDeviceToHost) == cudaSuccess);
            store->load_layer((uint32_t) qwen4_host_op_param(dst, 0), (uint32_t) first, stream);
            break;
        }
        case 1: {
            const auto * kk = dst->src[0];
            const auto * vv = dst->src[1];
            const auto * idx = dst->src[2];
            store->append_layer_rows(kk->data, vv->data, static_cast<const int64_t *>(idx->data),
                    (uint32_t) kk->ne[1], stream);
            break;
        }
        case 2: {
            const auto * ids = dst->src[0];
            store->dequant_layer_tiles(static_cast<const int32_t *>(ids->data), ids->ne[0], ids->ne[1],
                    (uint32_t) dst->ne[2], (uint32_t) ids->ne[0], dst->data,
                    static_cast<int32_t *>(dst->src[2]->data), static_cast<uint16_t *>(dst->src[3]->data), stream);
            break;
        }
        case 4: {
            const auto * ids = dst->src[0];
            store->remap_layer_tiles(static_cast<const int32_t *>(ids->data), ids->ne[0], ids->ne[1],
                    (uint32_t) ids->ne[0], static_cast<int32_t *>(dst->data), nullptr, stream);
            break;
        }
        case 5: {
            const auto * ids = dst->src[0];
            store->mask_layer_tiles(static_cast<const int32_t *>(ids->data), ids->ne[0], ids->ne[1],
                    (uint32_t) ids->ne[0], static_cast<uint16_t *>(dst->data), stream);
            break;
        }
        default: {
            const auto * idx = dst->src[1];
            thread_local std::vector<int64_t> cells;
            cells.resize(idx->ne[0]);
            GGML_ASSERT(cudaMemcpy(cells.data(), idx->data, cells.size()*sizeof(int64_t),
                    cudaMemcpyDeviceToHost) == cudaSuccess);
            store->writeback_layer_rows((uint32_t) qwen4_host_op_param(dst, 0), cells.data(),
                    (uint32_t) cells.size(), stream);
            break;
        }
    }
}
#endif

// Dense GQA self-attention over the cells that the QSA mask keeps.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        ggml_tensor *             sel,
        int64_t                   n_sel,
        float                     kq_scale,
        int                       il) {
    // rotate q/k/v before they reach a quantized cache, as the dense path does. the indexer
    // has already scored with its own query in build_qsa_sel, so the selection is unaffected.
    if (inp->self_k_rot[il]) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot[il]);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot[il]);
    }

    if (inp->self_v_rot[il]) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot[il]);
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;

    ggml_tensor * cur;
    if (sel->type == GGML_TYPE_I32) {
#if defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP) // CUDA-only Betelgeuse path
        // FAST dense tiles (512 queries, physical-cell columns, bitmap selector)
        // for bounded contexts; adaptive compact tiles above that bound keep
        // workspace independent of context size (LONG profile).
        const bool dense = mctx_cur->get_n_kv() <= 32768;
        constexpr int64_t width_max_dense = 512;
        // Adaptive compact width: largest power-of-two tile whose padded
        // union cap stays within 131328 cells (tile tensor <= 256 MiB F16).
        int64_t width_max_compact = 32;
        while (width_max_compact < 256 &&
                GGML_PAD(std::min<int64_t>(mctx_cur->get_n_kv(), 2051*width_max_compact*2), 256) <= 131328) {
            width_max_compact *= 2;
        }
        const int64_t width_tile = std::min<int64_t>(n_tokens, dense ? width_max_dense : width_max_compact);
        constexpr int64_t d = 256;
        constexpr int64_t d_kv = 512;
        auto * store = mctx_hyb->get_host_store();
        if (!store) throw std::logic_error("QSA host selection has no native row store");
        store->set_cuda_gather_callback(qwen4_host_gather_cuda);
        const bool nvfp4 = store->kv_format() == qsa_host::KV_NVFP4;
        if (nvfp4) store->set_cuda_quantize_callback(qwen4_host_quantize_cuda);
        const uint32_t store_layer = mctx_hyb->get_host_store_layer(il);
        ggml_tensor * kk;
        ggml_tensor * vv;
        if (nvfp4) {
            // Scratch rows are Q4_0-typed 288-byte rows holding NVFP4 bytes; the
            // store copies bytes unchanged and the gather dequantizes to F16.
            ggml_tensor * k_view = ggml_view_2d(ctx0, k_cur, d_kv, n_tokens, k_cur->nb[2], 0);
            ggml_tensor * v_view = ggml_view_2d(ctx0, v_cur, d_kv, n_tokens, v_cur->nb[2], 0);
            ggml_tensor * k_in[] = {k_view};
            ggml_tensor * v_in[] = {v_view};
            kk = ggml_custom_4d(ctx0, GGML_TYPE_Q4_0, d_kv, n_tokens, 1, 1, k_in, 1, qwen4_host_quantize, 1, store);
            vv = ggml_custom_4d(ctx0, GGML_TYPE_Q4_0, d_kv, n_tokens, 1, 1, v_in, 1, qwen4_host_quantize, 1, store);
            ggml_cuda_custom_dispatch::set(kk, store->cuda_quantize_dispatch());
            ggml_cuda_custom_dispatch::set(vv, store->cuda_quantize_dispatch());
        } else {
            kk = ggml_cast(ctx0, ggml_view_2d(ctx0, k_cur, d_kv, n_tokens, k_cur->nb[2], 0), GGML_TYPE_Q4_0);
            vv = ggml_cast(ctx0, ggml_view_2d(ctx0, v_cur, d_kv, n_tokens, v_cur->nb[2], 0), GGML_TYPE_Q4_0);
        }
        cb(kk, "qsa_host_quant", il);
        cb(vv, "qsa_host_quant", il);
        // Layer-streamed prefill (LONG, NVFP4, large batches): load the
        // layer history once into a GPU buffer, append fresh rows there,
        // attend via indexed rows, write back only the new rows. The
        // per-tile host admission path below remains the fallback and
        // the decode path.
        const char * ls_env = getenv("BEL_QSA_LAYER_STREAM");
        const bool layer_stream = !store->direct() && nvfp4 && !dense && n_tokens >= 256 && cparams.n_seq_max == 1 &&
                (!ls_env || strcmp(ls_env, "0") != 0) && store->ensure_layer_buffers();
        ggml_tensor * stored = nullptr;
        ggml_tensor * appended = nullptr;
        if (layer_stream) {
            store->set_cuda_layer_callback(qwen4_host_layer_ops_cuda);
            ggml_tensor * load_in[] = {inp->get_k_idxs()};
            auto * loaded = ggml_custom_4d(ctx0, GGML_TYPE_I32, 1, 1, 1, 1, load_in, 1,
                    qwen4_host_layer_load_cpu, 1, store);
            loaded->op_params[GGML_INTERNAL_OP_PARAMS] = store_layer;
            loaded->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 0;
            ggml_cuda_custom_dispatch::set(loaded, store->cuda_layer_dispatch());
            cb(loaded, "qsa_layer_loaded", il);
            // v_idxs kept as an input so the allocator retains its buffer
            // (set_input still uploads it); append itself uses k_idxs.
            ggml_tensor * app_in[] = {kk, vv, inp->get_k_idxs(), inp->get_v_idxs(), loaded};
            appended = ggml_custom_4d(ctx0, GGML_TYPE_I32, 1, 1, 1, 1, app_in, 5,
                    qwen4_host_layer_append_cpu, 1, store);
            appended->op_params[GGML_INTERNAL_OP_PARAMS] = store_layer;
            appended->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 1;
            ggml_cuda_custom_dispatch::set(appended, store->cuda_layer_dispatch());
            cb(appended, "qsa_layer_appended", il);
            ggml_build_forward_expand(gf, appended);
        } else {
            ggml_tensor * writes[] = {kk, vv, inp->get_k_idxs(), inp->get_v_idxs()};
            stored = ggml_custom_4d(ctx0, GGML_TYPE_I32, 1, 1, 1, 1, writes, 4, qwen4_host_store, 1, store);
            stored->op_params[GGML_INTERNAL_OP_PARAMS] = store_layer;
            if (store->direct()) {
                store->set_cuda_append_callback(qwen4_direct_append_cuda);
                ggml_cuda_custom_dispatch::set(stored, store->cuda_append_dispatch());
            }
            cb(stored, "qsa_host_stored", il);
            ggml_build_forward_expand(gf, stored);
        }

        std::vector<ggml_tensor *> outputs;
        outputs.reserve((n_tokens + width_tile - 1)/width_tile);
        for (int64_t start = 0; start < n_tokens; start += width_tile) {
            const auto width = std::min<int64_t>(width_tile, n_tokens - start);
            const auto max_rows = dense ? mctx_cur->get_n_kv()
                                        : std::min<int64_t>(mctx_cur->get_n_kv(), n_sel*width);
            const auto cap = GGML_PAD(max_rows, 256);
            auto * ids = ggml_view_2d(ctx0, sel, sel->ne[0], width, sel->nb[1], start*sel->nb[1]);
            ggml_tensor * kt;
            ggml_tensor * vt;
            ggml_tensor * out;
            if (layer_stream) {
                const int64_t sel_len = sel->ne[0];
                ggml_tensor * rows_in[] = {ids, appended};
                auto * kv_rows = ggml_custom_4d(ctx0, GGML_TYPE_I32, sel_len, width, 1, 1,
                        rows_in, 2, qwen4_host_layer_remap_cpu, 1, store);
                kv_rows->op_params[GGML_INTERNAL_OP_PARAMS] = store_layer;
                kv_rows->op_params[GGML_INTERNAL_OP_PARAMS + 1] = mctx_cur->get_n_kv();
                kv_rows->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 4;
                ggml_cuda_custom_dispatch::set(kv_rows, store->cuda_layer_dispatch());
                cb(kv_rows, "qsa_layer_kv_rows", il);
                ggml_tensor * mask_in[] = {ids, kv_rows};
                auto * mask = ggml_custom_4d(ctx0, GGML_TYPE_F16, sel_len, 1, 1, width,
                        mask_in, 2, qwen4_host_layer_mask_cpu, 1, store);
                mask->op_params[GGML_INTERNAL_OP_PARAMS] = store_layer;
                mask->op_params[GGML_INTERNAL_OP_PARAMS + 1] = mctx_cur->get_n_kv();
                mask->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 5;
                ggml_cuda_custom_dispatch::set(mask, store->cuda_layer_dispatch());
                cb(mask, "qsa_layer_mask", il);
                ggml_tensor * deq_in[] = {ids, appended, kv_rows, mask};
                auto * kv = ggml_custom_4d(ctx0, GGML_TYPE_F16, d, 2, cap, 2,
                        deq_in, 4, qwen4_host_layer_dequant_cpu, 1, store);
                kv->op_params[GGML_INTERNAL_OP_PARAMS] = store_layer;
                kv->op_params[GGML_INTERNAL_OP_PARAMS + 1] = mctx_cur->get_n_kv();
                kv->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 2;
                ggml_cuda_custom_dispatch::set(kv, store->cuda_layer_dispatch());
                cb(kv, "qsa_layer_kv_f16", il);
                const size_t row_bytes = d*sizeof(ggml_fp16_t);
                kt = ggml_view_3d(ctx0, kv, d, 2, cap, row_bytes, 2*row_bytes, 0);
                vt = ggml_view_3d(ctx0, kv, d, 2, cap, row_bytes, 2*row_bytes, cap*2*row_bytes);
                auto * qt = ggml_view_3d(ctx0, q_cur, d, q_cur->ne[1], width, q_cur->nb[1], q_cur->nb[2], start*q_cur->nb[2]);
                out = build_attn_mha(qt, kt, vt, mask, kv_rows, nullptr, nullptr, nullptr, nullptr, n_sel, kq_scale, il);
            } else {
                ggml_tensor * kv_inputs[] = {ids, stored};
                ggml_tensor * kv;
                if (nvfp4) {
                    kv = ggml_custom_4d(ctx0, GGML_TYPE_F16, store->direct() ? d_kv : d, store->direct() ? 1 : 2, cap, 2,
                            kv_inputs, 2, qwen4_host_gather, 1, store);
                    kv->op_params[GGML_INTERNAL_OP_PARAMS] = store_layer;
                    kv->op_params[GGML_INTERNAL_OP_PARAMS + 1] = mctx_cur->get_n_kv();
                    kv->op_params[GGML_INTERNAL_OP_PARAMS + 2] = dense ? 5 : 2;
                    ggml_cuda_custom_dispatch::set(kv, store->cuda_gather_dispatch());
                    cb(kv, "qsa_host_kv_nvfp4_f16", il);
                    const size_t row_bytes = d*sizeof(ggml_fp16_t); // 512 B per head row
                    kt = ggml_view_3d(ctx0, kv, d, 2, cap, row_bytes, 2*row_bytes, 0);
                    vt = ggml_view_3d(ctx0, kv, d, 2, cap, row_bytes, 2*row_bytes, cap*2*row_bytes);
                } else {
                    kv = ggml_custom_4d(ctx0, GGML_TYPE_Q4_0, d, 2, cap, 2,
                            kv_inputs, 2, qwen4_host_gather, 1, store);
                    kv->op_params[GGML_INTERNAL_OP_PARAMS] = store_layer;
                    kv->op_params[GGML_INTERNAL_OP_PARAMS + 1] = mctx_cur->get_n_kv();
                    kv->op_params[GGML_INTERNAL_OP_PARAMS + 2] = dense ? 3 : 0;
                    ggml_cuda_custom_dispatch::set(kv, store->cuda_gather_dispatch());
                    cb(kv, "qsa_host_kv_q4", il);
                    const size_t row_bytes = ggml_row_size(GGML_TYPE_Q4_0, d);
                    kt = ggml_view_3d(ctx0, kv, d, 2, cap, row_bytes, 2*row_bytes, 0);
                    vt = ggml_view_3d(ctx0, kv, d, 2, cap, row_bytes, 2*row_bytes, cap*2*row_bytes);
                }
                // mask depends on kv so the compact selector runs once per tile
                ggml_tensor * mask_inputs[] = {ids, kv};
                auto * mask = ggml_custom_4d(ctx0, GGML_TYPE_F16, cap, width, 1, 1,
                        mask_inputs, 2, qwen4_host_gather, 1, store);
                mask->op_params[GGML_INTERNAL_OP_PARAMS] = store_layer;
                mask->op_params[GGML_INTERNAL_OP_PARAMS + 1] = mctx_cur->get_n_kv();
                mask->op_params[GGML_INTERNAL_OP_PARAMS + 2] = dense ? 4 : 1;
                ggml_cuda_custom_dispatch::set(mask, store->cuda_gather_dispatch());
                cb(mask, "qsa_host_mask", il);
                auto * qt = ggml_view_3d(ctx0, q_cur, d, q_cur->ne[1], width, q_cur->nb[1], q_cur->nb[2], start*q_cur->nb[2]);
                out = build_attn_mha(qt, kt, vt, mask, nullptr, nullptr, nullptr, nullptr, nullptr, n_sel, kq_scale, il);
            }
            outputs.push_back(out);
        }
        cur = outputs.front();
        for (size_t i = 1; i < outputs.size(); ++i) cur = ggml_concat(ctx0, cur, outputs[i], 1);
        cb(cur, "qsa_host_output", il);
        if (layer_stream) {
            ggml_tensor * wb_in[] = {cur, inp->get_k_idxs()};
            auto * wb = ggml_custom_4d(ctx0, GGML_TYPE_I32, 1, 1, 1, 1, wb_in, 2,
                    qwen4_host_layer_writeback_cpu, 1, store);
            wb->op_params[GGML_INTERNAL_OP_PARAMS] = store_layer;
            wb->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 3;
            ggml_cuda_custom_dispatch::set(wb, store->cuda_layer_dispatch());
            cb(wb, "qsa_layer_writeback", il);
            ggml_build_forward_expand(gf, wb);
            // Anchor the writeback into the output chain so the scheduler
            // cannot prune it as a dead side-effect node. The callback
            // writes a zero dummy, so this add is the identity.
            cur = ggml_add(ctx0, cur, ggml_cast(ctx0, wb, GGML_TYPE_F32));
        }
#else
        throw std::logic_error("QSA host attention requires CUDA");
#endif
    } else {
        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, inp->get_k_idxs(), il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, inp->get_v_idxs(), il));
        ggml_tensor * k = mctx_cur->get_k(ctx0, il);
        ggml_tensor * v = mctx_cur->get_v(ctx0, il);
        const int64_t n_stream = k->ne[3];
        GGML_ASSERT(sel->ne[0] == k->ne[2] && sel->ne[1] % n_stream == 0);
        sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], sel->ne[1]/n_stream, 1, n_stream);
        cb(sel, "kq_mask_qsa", il);
        cur = build_attn_mha(q_cur, k, v, sel, nullptr, nullptr, nullptr, nullptr, nullptr, n_sel, kq_scale, il);
    }
    cb(cur, "kqv_out", il);

    // the rotation is its own inverse, so undo it on the value side of the output
    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *   inp_kpool,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // indexer reads the same block input as q/k/v; no cache or no ratio means dense
    const bool qsa = inp_kpool != nullptr && hparams.dsv4_compress_ratios[il] > 0;

    ggml_tensor * sel = qsa ? build_qsa_sel(mctx_hyb, inp_kpool, cur, inp_pos, il) : nullptr;

    // Qwen3Next uses a single Q projection that outputs query + gate
    ggml_tensor * Qcur_full = build_lora_mm(model.layers[il].wq, cur); // [ (n_embd_head * 2) * n_head, n_tokens ]
    cb(Qcur_full, "Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur);
    cb(Kcur, "Kcur", il);

    ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur);
    cb(Vcur, "Vcur", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    static const bool no_gate_cont = [] {
        const char * env = getenv("BEL_QSA_NO_GATE_CONT");
        return !env || atoi(env) != 0;
    }();
    ggml_tensor * gate = nullptr;
    const bool direct_qsa_gate = no_gate_cont;
    if (direct_qsa_gate) {
        gate = ggml_view_2d(ctx0, Qcur_full, n_embd_head, n_head * n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head);
    } else {
        gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            ggml_element_size(Qcur_full) * n_embd_head);
        gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    }
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply IMRoPE
    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (sel) {
        cur = build_attn_qsa(inp, mctx_hyb, Qcur, Kcur, Vcur, sel, inp_kpool->n_sel, kq_scale, il);
    } else {
        cur = build_attn(inp,
                    nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "attn_pregate", il);

    if (direct_qsa_gate) {
        if (!ggml_is_contiguous(cur)) {
            cur = ggml_cont(ctx0, cur);
        }
        cur = ggml_reshape_2d(ctx0, cur, n_embd_head, n_head * n_tokens);
        ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
        cb(gate_sigmoid, "gate_sigmoid", il);
        cur = ggml_mul(ctx0, cur, gate_sigmoid);
        cur = ggml_reshape_2d(ctx0, cur, n_embd_head * n_head, n_tokens);
    } else {
        ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
        cb(gate_sigmoid, "gate_sigmoid", il);
        cur = ggml_mul(ctx0, cur, gate_sigmoid);
    }
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = hparams.ssm_d_state;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);
    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);

    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    if (model.layers[il].ssm_beta_alpha_cat) {
        // beta and alpha read the same input: one matmul, then the beta rows and the alpha rows
        ggml_tensor * ba = build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur);
        cb(ba, "gdn_beta_alpha_proj", il);

        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
    } else {
        beta = build_lora_mm(model.layers[il].ssm_beta, cur);
        cb(beta, "gdn_beta_proj", il);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur);
        cb(alpha, "gdn_alpha_proj", il);
        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(beta, "beta", il);
    cb(alpha, "alpha", il);

    static const bool gdn_overlap = [] {
        const char * env = getenv("MOE_GDN_OVERLAP");
        return env && atoi(env) != 0;
    }();
    if (gdn_overlap && cparams.moe_direct_io && ubatch.n_tokens == 1) {
        // Keep the independent projections together for CUDA stream scheduling.
        ggml_build_forward_expand(gf, qkv_mixed);
        ggml_build_forward_expand(gf, z);
        ggml_build_forward_expand(gf, beta);
        ggml_build_forward_expand(gf, alpha);
    }

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];

    // the channels must match how load_arch_tensors sizes wqkv, not ssm_d_inner
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,
            conv_kernel_size - 1, conv_channels, il);

    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);


    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);

    ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0);

    // gated normalization, as self.norm(core_attn_out, z) in the reference
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    cur = build_lora_mm(model.layers[il].ssm_out, final_output);
    cb(cur, "linear_attn_out", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    if (model.layers[il].ffn_gate_inp == nullptr) {
        cur = build_ffn(cur,
            model.layers[il].ffn_up,   NULL,
            model.layers[il].ffn_gate, NULL,
            model.layers[il].ffn_down, NULL,
            NULL,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);
        return cur;
    }
    // Mission 67: the pre-router vector `cur` is captured in-stream at KICK(il)

    ggml_tensor * lookahead = nullptr;
    {
        static int look_on = -1;
        if (look_on < 0) { const char * e = getenv("MOE_LOOKAHEAD"); look_on = (e && atoi(e) != 0) ? 1 : 0; }
        if (look_on && cur->ne[1] == 1 && il + 1 < (int) model.layers.size() &&
            model.layers[il + 1].ffn_gate_inp != nullptr) {
            ggml_tensor * nl = build_lora_mm(model.layers[il + 1].ffn_gate_inp, cur);
            cb(nl, "ffn_next_logits", il);
            lookahead = ggml_cont(ctx0, ggml_argsort_top_k(ctx0, nl, 4));
            cb(lookahead, "ffn_next_topk", il);
        }
    }

    auto build_shared = [&]() -> ggml_tensor * {
        if (!model.layers[il].ffn_up_shexp) return nullptr;
        ggml_tensor * shared = build_ffn(cur,
                model.layers[il].ffn_up_shexp, nullptr,
                model.layers[il].ffn_gate_shexp, nullptr,
                model.layers[il].ffn_down_shexp, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(shared, "ffn_shexp", il);
        ggml_tensor * shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);
        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);
        shared = ggml_mul(ctx0, shared, shared_gate);
        cb(shared, "ffn_shexp_gated", il);
        return shared;
    };

    ggml_tensor * router_logits = nullptr;
    ggml_tensor * selected = nullptr;
    ggml_tensor * slot_ids = nullptr;
    ggml_tensor * router_weights = nullptr;
    ggml_tensor * ffn_shexp = nullptr;
    const char * doorbell_env = getenv("MOE_DOORBELL");
    const char * split_env = getenv("MOE_SPLIT");
    // Mission 57: cross-layer il -> il+1 lookahead oracle, dispatched before the KICK
    // so KICK(il) can piggyback the il+1 predictions onto the demand doorbell
    const char * oracle_env = getenv("MOE_ORACLE_DBS");
    const bool oracle_dbs = n_tokens == 1 && cparams.moe_direct_io &&
        oracle_env && atoi(oracle_env) != 0 && (!doorbell_env || atoi(doorbell_env) != 0) &&
        (!split_env || atoi(split_env) != 0) && il + 1 < (int) model.layers.size() &&
        model.layers[il + 1].ffn_gate_inp != nullptr &&
        moe_up && moe_up[il + 1] && moe_table && moe_table[il + 1];
    if (oracle_dbs) {
        ggml_tensor * oracle_logits = build_lora_mm(model.layers[il + 1].ffn_gate_inp, cur);
        cb(oracle_logits, "ffn_moe_oracle_logits", il + 1);
        const int32_t sentinel_next = (int32_t) (((ggml_tensor *) moe_up[il + 1])->ne[2] - 1);
        const char * ocount_env = getenv("MOE_ORACLE_DBS_M");
        int ocount = ocount_env ? atoi(ocount_env) : 2;
        if (ocount < 2 || ocount > 3) ocount = 2;
        ggml_tensor * oracle_prekick = ggml_moe_slot_prekick(ctx0, oracle_logits,
                (ggml_tensor *) moe_table[il + 1], il + 1, sentinel_next, ocount);
        cb(oracle_prekick, "ffn_moe_oracle_prekick", il + 1);
        ggml_build_forward_expand(gf, oracle_prekick);
    }
    if (n_tokens == 1 && cur->ne[1] == 1 && cparams.moe_direct_io &&
        (!doorbell_env || atoi(doorbell_env) != 0) && (!split_env || atoi(split_env) != 0) &&
        moe_n_layer > il && moe_table && moe_table[il] &&
        moe_gate && moe_gate[il] && moe_up && moe_up[il] && moe_down && moe_down[il] &&
        (model.layers[il].ffn_gate_up_exps == nullptr ||
         model.layers[il].ffn_gate_up_exps->ne[1] != 2 * ((ggml_tensor *) moe_up[il])->ne[1])) {
        router_logits = build_lora_mm(model.layers[il].ffn_gate_inp, cur);
        cb(router_logits, "ffn_moe_logits", il);
        ggml_tensor * probs = ggml_soft_max(ctx0, router_logits);
        cb(probs, "ffn_moe_probs", il);
        selected = ggml_argsort_top_k(ctx0, probs, n_expert_used);
        cb(selected->src[0], "ffn_moe_argsort", il);
        cb(selected, "ffn_moe_topk", il);
        router_weights = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, probs, 1, n_expert, 1), selected);
        cb(router_weights, "ffn_moe_weights", il);
        router_weights = ggml_reshape_2d(ctx0, router_weights, n_expert_used, 1);
        ggml_tensor * weights_sum = ggml_sum_rows(ctx0, router_weights);
        cb(weights_sum, "ffn_moe_weights_sum", il);
        weights_sum = ggml_clamp(ctx0, weights_sum, 6.103515625e-5, INFINITY);
        cb(weights_sum, "ffn_moe_weights_sum_clamped", il);
        router_weights = ggml_div(ctx0, router_weights, weights_sum);
        cb(router_weights, "ffn_moe_weights_norm", il);
        router_weights = ggml_reshape_3d(ctx0, router_weights, 1, n_expert_used, 1);
        if (hparams.expert_weights_scale != 0.0f && hparams.expert_weights_scale != 1.0f) {
            router_weights = ggml_scale(ctx0, router_weights, hparams.expert_weights_scale);
            cb(router_weights, "ffn_moe_weights_scaled", il);
        }
        ggml_build_forward_expand(gf, router_weights);
        const int32_t sentinel = (int32_t) (((ggml_tensor *) moe_up[il])->ne[2] - 1);
        const char * trace_env = getenv("MOE_ORACLE_TRACE");
        const char * conveyor_env = getenv("MOE_CONVEYOR_ORACLE");
        const bool capture = (trace_env && trace_env[0]) || (conveyor_env && conveyor_env[0]);
        ggml_tensor * kick = ggml_moe_slot_resolve_kick(ctx0, ggml_cont(ctx0, selected),
                (ggml_tensor *) moe_table[il], il, sentinel, capture ? router_weights : nullptr, capture ? cur : nullptr);
        cb(kick, "ffn_moe_kick", il);
        ggml_build_forward_expand(gf, kick);
        ffn_shexp = build_shared();
        if (ffn_shexp) ggml_build_forward_expand(gf, ffn_shexp);
        slot_ids = ggml_moe_slot_resolve_wait(ctx0, kick, ffn_shexp);
        cb(slot_ids, "ffn_moe_slot_ids", il);
    }

    static const bool shared_overlap = []() {
        const char * e = getenv("BEL_MOE_SHARED_OVERLAP");
        return !e || atoi(e) != 0;
    }();
    if (!slot_ids && ((shared_overlap && n_tokens <= 8 && moe_cache &&
            model.layers[il].ffn_down_exps && moe_cache->get_experts(model.layers[il].ffn_down_exps)) ||
            (n_tokens > 32 && prefill_stage_map && model.layers[il].ffn_down_exps &&
             prefill_stage_map->count(model.layers[il].ffn_down_exps)))) {
        ffn_shexp = build_shared();
    }

    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            router_logits, model.layers[il].ffn_gate_up_exps,
            selected, nullptr, 1e-5f, lookahead, slot_ids, router_weights,
            ffn_shexp);
    cb(moe_out, "ffn_moe_out", il);

    // shared experts, as in the Qwen3Next reference
    if (!slot_ids && !ffn_shexp) ffn_shexp = build_shared();
    if (ffn_shexp) {
        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    return cur;
}

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs host-side because ggml has no int64 and no xor. EOS resets the window.

class llm_graph_input_qwen4exp_ple : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_ple(const llama_model & model,
                        const llama_kv_cache_context * mctx) : model(model), mctx(mctx) {}
    virtual ~llm_graph_input_qwen4exp_ple() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx)->get_attn();
        return staging ? staging->ne[1] == params.ubatch.n_tokens :
            rows->ne[0] == (int64_t) model.hparams.ple_n_heads * params.ubatch.n_tokens;
    }

    ggml_tensor * rows = nullptr;   // I32 [ple_n_heads * n_tokens]
    ggml_tensor * staging = nullptr;
    std::vector<float> gathered;

    const llama_model & model;

    // the predecessor tokens live in the attention KV cells (ext.tok)
    const llama_kv_cache_context * mctx;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;
};

void llm_graph_input_qwen4exp_ple::set_input(const llama_ubatch * ubatch) {
    const auto & hparams = model.hparams;

    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    const llama_token img_tok = hparams.ple_image_token_id != 0
        ? (llama_token) hparams.ple_image_token_id
        : (llama_token) hparams.ple_eos_token_id;
    auto tok_of = [&](int64_t k) -> llama_token {
        const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[k]);
        return is_embd ? img_tok : ubatch->token[k];
    };

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t n_heads  = hparams.ple_n_heads;
    const int64_t per_gram = hparams.ple_heads_per_ngram;
    const int64_t eos      = hparams.ple_eos_token_id;
    const int64_t n_prev   = n_gram - 1;

    std::vector<int32_t> idx(n_heads * n_tokens);

    GGML_ASSERT(mctx != nullptr);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences");
    }

    // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch, so its own tokens count too
    mctx->get_prev_tokens(*ubatch, n_prev, prev);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // an EOS in the window resets everything at or before it
        // a missing predecessor (before the sequence start, or no cached cell) reads as EOS
        // the EOS of the token itself does not cut its own context, as in the reference
        std::vector<int64_t> ctx(n_gram);
        ctx[0] = tok_of(i);
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            // predecessor s positions back; prev[] is oldest-first, missing entries are LLAMA_TOKEN_NULL
            const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[i*n_prev + (n_prev - s)];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }

        for (int64_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * hparams.ple_layer_multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) ctx[j] * hparams.ple_layer_multipliers[j];
            }
            const int64_t base = (n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram; ++g) {
                const int64_t h_i = base + g;
                idx[i * n_heads + h_i] =
                    (int32_t) (mixed % hparams.ple_head_vocab_sizes[h_i] + hparams.ple_head_offsets[h_i]);
            }
        }
    }

    {
        ggml_tensor * ple = model.per_layer_tok_embd;

        const bool prefetch = model.can_prefetch.count(ple);
        if (prefetch) {
            llama_prefetch_rows(ple, idx.data(), idx.size());
        }
    }

    if (staging) {
        const int64_t ple_t0 = moe_prof_enabled() ? (int64_t) moe_prof_now() : 0;
        const ggml_tensor * ple = model.per_layer_tok_embd;
        const int64_t width = ple->ne[0];
        gathered.resize((size_t) width * idx.size());
        const auto * traits = ggml_get_type_traits(ple->type);
        for (size_t selected = 0; selected < idx.size(); ++selected) {
            GGML_ASSERT(idx[selected] >= 0 && idx[selected] < ple->ne[1]);
            const char * source = (const char *) ple->data + (size_t) idx[selected] * ple->nb[1];
            float * destination = gathered.data() + selected * (size_t) width;
            if (ple->type == GGML_TYPE_F32) {
                memcpy(destination, source, (size_t) width * sizeof(float));
            } else {
                GGML_ASSERT(traits->to_float != nullptr);
                traits->to_float(source, destination, width);
            }
        }
        if (moe_prof_enabled()) g_moe_prof.ple_us += (uint64_t) moe_prof_now() - (uint64_t) ple_t0;
        ggml_backend_tensor_set(staging, gathered.data(), 0, gathered.size() * sizeof(float));
    } else {
        ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
    }
}

// Read a conv history out of its own recurrent row and write the new tail back.
// The shared build_conv_state cannot do this: qwen4exp has two such rows per layer.
ggml_tensor * llama_model_qwen4exp::graph::build_conv_state_at(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              state_cols,
        int64_t              channels,
        int                  il) {
    if (cparams.rs_replay) {
        return build_conv_state_replay(inp, conv_states_all, x, state_cols, channels, il);
    }

    const int64_t n_seqs    = ubatch.n_seqs;
    const int64_t row_total = conv_states_all->ne[0];

    // the row is exactly this convolution's state, so the gather is reused as a whole
    GGML_ASSERT(state_cols * channels == row_total);

    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, n_seqs)).first;
    }
    ggml_tensor * rows = it->second;

    ggml_tensor * state = ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);

    build_conv_state_store(inp, conv_states_all, conv_input, state_cols, 0);

    return conv_input;
}

ggml_tensor * llama_model_qwen4exp::graph::build_inp_ple(
        const llama_memory_hybrid_idx_context * mctx_hyb) {
    const int64_t n_heads = hparams.ple_n_heads;

    // the attention cells see every ubatch regardless of the layer types
    auto ple_inp = std::make_unique<llm_graph_input_qwen4exp_ple>(model, mctx_hyb->get_attn());

    ggml_backend_t backend = ggml_backend_sched_get_backend(sched, 0);
    const char * staging_env = getenv("MOE_PLE_STAGING");
    if (cparams.moe_direct_io && (!staging_env || atoi(staging_env) != 0) &&
        ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_GPU &&
        ggml_backend_buffer_is_host(model.per_layer_tok_embd->buffer)) {
        ple_inp->staging = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32,
                hparams.ple_head_dim * n_heads, n_tokens);
        ggml_set_input(ple_inp->staging);
        ggml_backend_sched_set_tensor_backend(sched, ple_inp->staging, backend);
        ggml_tensor * emb = ple_inp->staging;
        cb(emb, "ple_embd", -1);
        res->add_input(std::move(ple_inp));
        return emb;
    }

    ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
    ggml_set_input(ple_inp->rows);
    ggml_tensor * rows = ple_inp->rows;
    res->add_input(std::move(ple_inp));

    // gather then flatten the heads: get_rows lays the head dimension out slowest, as the reference does
    ggml_tensor * emb = ggml_get_rows(ctx0, model.per_layer_tok_embd, rows);
    if (model.per_layer_tok_embd_s) {
        emb = ggml_scale(ctx0, emb, model.per_layer_tok_embd_scale);
    }
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    cb(emb, "ple_embd", -1);

    return emb;
}

ggml_tensor * llama_model_qwen4exp::graph::build_ple(
        llm_graph_input_rs * inp,
        ggml_tensor *        emb,
        ggml_tensor *        hidden,
        int                  il) {
    const int64_t hc      = hparams.dsv4_hc_mult;
    const int64_t hc_dim  = hc * n_embd;

    ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb);
    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);

    // both norms group over one hc stream, with a [n_embd, hc] weight
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t = ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens);
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps), w);
    };

    key = grouped_norm(key, model.layers[il].ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden, model.layers[il].ple_norm_query);

    // per-stream dot product, then a signed square root before the sigmoid
    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    // [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    v3 = ggml_repeat_4d(ctx0, v3, n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            model.layers[il].ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    // depthwise causal conv, dilated by the n-gram size, as a sum of shifted copies
    // ggml_conv_1d_dw is documented as unreliable:
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    // The history of the earlier ubatches is prepended, so a chunked prefill matches a single-shot one.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    // the conv history is per sequence, so the input carries the sequence axis too
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    // [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
    ggml_tensor * padded = build_conv_state_at(inp, inp->mctx->get_p_l(il),
            ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
            hist, hc_dim, il);

    ggml_tensor * w = model.layers[il].ple_conv1d;
    ggml_tensor * conv_out = nullptr;
    static const bool direct_ple_conv = [] {
        const char * env = getenv("BEL_PLE_DIRECT_CONV");
        return !env || atoi(env) != 0;
    }();
    if (direct_ple_conv &&
        (w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16) &&
        hc_dim % 128 == 0 && kern <= 16 && hist <= 48) {
        conv_out = ggml_ssm_conv_dilated(ctx0, padded, ggml_reshape_2d(ctx0, w, kern, hc_dim), (int32_t) dil);
    } else {
        ggml_tensor * padded2 = ggml_reshape_3d(ctx0, padded, padded->ne[0], 1, hc_dim * n_seqs);
        ggml_tensor * kshape = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, kern, 1);
        ggml_tensor * im = ggml_im2col(ctx0, kshape, padded2, 1, 0, 0, 0, dil, 0, false, GGML_TYPE_F32);
        ggml_tensor * x = ggml_reshape_4d(ctx0, im, kern, n_seq_tokens, hc_dim, n_seqs);
        ggml_tensor * y = ggml_mul_mat(ctx0, w, x);
        y = ggml_cont(ctx0, ggml_permute(ctx0, y, 2, 1, 0, 3));
        conv_out = ggml_reshape_3d(ctx0, y, hc_dim, n_seq_tokens, n_seqs);
    }

    conv_out = ggml_silu(ctx0, conv_out);
    conv_out = ggml_reshape_3d(ctx0, conv_out, n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}
