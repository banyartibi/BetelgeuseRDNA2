#include "llama-context.h"

#include "ggml.h"
#include "ggml-backend-prefix.h"
#include "ggml-cpu.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-memory.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-governor.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "llama-nemo-bf16win.h"
#include "llama-nemochonk-trace.h"
#include "llama-ext.h"
#include "llama-sampler.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace {

int bel_env_int(const char * name, int def) {
    const char * v = std::getenv(name);
    return (v && *v) ? std::atoi(v) : def;
}

constexpr uint32_t BEL_PREFILL_UBATCH_MAX_DEFAULT = 2048;

enum bel_prefill_stream_mode {
    BEL_STREAM_OFF       = 0,
    BEL_STREAM_COMPLETE  = 1,
    BEL_STREAM_SELECTIVE = 2,
};

bel_prefill_stream_mode bel_prefill_stream_cfg() {
    const char * v = std::getenv("BEL_PREFILL_STREAM");
    if (!v || !*v) {
        return BEL_STREAM_COMPLETE;
    }
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0) {
        return BEL_STREAM_OFF;
    }
    if (std::strcmp(v, "selective") == 0 || std::strcmp(v, "2") == 0) {
        return BEL_STREAM_SELECTIVE;
    }
    return BEL_STREAM_COMPLETE;
}

bool bel_is_host_moe_weight(const ggml_tensor * t) {
    return t != nullptr && t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

enum bel_prof_cat {
    BEL_CAT_META_VIEW = 0,
    BEL_CAT_ENGRAM_PLE,
    BEL_CAT_HC_RESIDUAL,
    BEL_CAT_QSA_INDEXER,
    BEL_CAT_QSA_PROJ,
    BEL_CAT_QSA_ATTN,
    BEL_CAT_GDN_PROJ,
    BEL_CAT_GDN_STATE,
    BEL_CAT_MOE_ROUTER,
    BEL_CAT_MOE_EXPERTS,
    BEL_CAT_DENSE_SHEXP,
    BEL_CAT_VOCAB_PROJ,
    BEL_CAT_MTP_HEAD,
    BEL_CAT_RMS_NORM,
    BEL_CAT_OTHER,
    BEL_CAT_COUNT
};

static const char * const BEL_CAT_NAMES[BEL_CAT_COUNT] = {
    "meta_view",
    "engram_ple",
    "hc_residual",
    "qsa_indexer",
    "qsa_proj",
    "qsa_sparse_attn",
    "gdn_proj",
    "gdn_recurrent",
    "moe_router",
    "moe_experts",
    "dense_shexp",
    "vocab_proj",
    "mtp_head",
    "rms_norm",
    "other",
};

enum bel_prof_phase {
    BEL_PHASE_DECODE = 0,
    BEL_PHASE_VERIFY,
    BEL_PHASE_PREFILL,
    BEL_PHASE_MTP,
    BEL_PHASE_COUNT
};

static const char * const BEL_PHASE_NAMES[BEL_PHASE_COUNT] = {
    "decode_1",
    "verify_2_8",
    "prefill_9p",
    "mtp_ctx",
};

struct bel_prof_bucket {
    int64_t steps    = 0;
    int64_t tokens   = 0;
    int64_t wall_us  = 0;
    int64_t copy_us  = 0;
    int64_t copy_n   = 0;
    std::array<int64_t, BEL_CAT_COUNT> cat_us = {};
    std::array<int64_t, BEL_CAT_COUNT> cat_n  = {};
    std::unordered_map<std::string, int64_t> other_us;
};

struct bel_prof_state {
    std::array<bel_prof_bucket, BEL_PHASE_COUNT> phases;
    int     cur_phase = BEL_PHASE_DECODE;
    int64_t step_t0   = 0;
    int64_t op_t0     = 0;
    bool    active    = false;
};

static int bel_op_prof_level() {
    static const int level = []() {
        const char * v = std::getenv("BEL_OP_PROF");
        return v ? std::atoi(v) : 0;
    }();
    return level;
}

static bool bel_has(const char * s, const char * sub) {
    return s != nullptr && s[0] != '\0' && std::strstr(s, sub) != nullptr;
}

static bel_prof_cat bel_classify_op(const ggml_tensor * t) {
    if (t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
            t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) {
        return BEL_CAT_META_VIEW;
    }

    const char * n = t->name;
    const char * w = (t->src[0] != nullptr) ? t->src[0]->name : "";

    if (bel_has(n, "ple_") || bel_has(w, "per_layer")) {
        return BEL_CAT_ENGRAM_PLE;
    }
    if (bel_has(n, "hc_") || bel_has(w, "hc_")) {
        return BEL_CAT_HC_RESIDUAL;
    }
    if (bel_has(n, "indexer_") || bel_has(n, "kq_mask_qsa") || bel_has(w, "indexer") ||
            t->op == GGML_OP_LIGHTNING_INDEXER || t->op == GGML_OP_TOP_K_MASK) {
        return BEL_CAT_QSA_INDEXER;
    }
    if (bel_has(n, "Qcur") || bel_has(n, "Kcur") || bel_has(n, "Vcur") || bel_has(n, "kqv_out") ||
            bel_has(n, "attn_pregate") || bel_has(n, "attn_gated") || bel_has(n, "attn_output") ||
            bel_has(n, "gate_sigmoid") || bel_has(n, "gate_reshaped") ||
            t->op == GGML_OP_FLASH_ATTN_EXT) {
        return BEL_CAT_QSA_ATTN;
    }
    if (bel_has(w, ".attn_q") || bel_has(w, ".attn_k") || bel_has(w, ".attn_v") ||
            bel_has(w, ".attn_o") || bel_has(w, "attn_qkv") || bel_has(w, "attn_gate")) {
        return BEL_CAT_QSA_PROJ;
    }
    if (bel_has(n, "gdn_") || bel_has(n, "linear_attn") || bel_has(n, "conv_output") ||
            bel_has(n, "_conv") || bel_has(n, "state_predelta") || bel_has(n, "final_output") ||
            bel_has(n, "beta") || bel_has(n, "alpha") || bel_has(n, "a_softplus") ||
            t->op == GGML_OP_GATED_DELTA_NET || t->op == GGML_OP_SSM_CONV) {
        if (t->op == GGML_OP_MUL_MAT || bel_has(n, "_proj") || bel_has(w, ".ssm_")) {
            return BEL_CAT_GDN_PROJ;
        }
        return BEL_CAT_GDN_STATE;
    }
    if (bel_has(w, ".ssm_")) {
        return BEL_CAT_GDN_PROJ;
    }
    if (bel_has(n, "ffn_moe_logits") || bel_has(n, "ffn_moe_probs") || bel_has(n, "ffn_moe_argsort") ||
            bel_has(n, "ffn_moe_topk") || bel_has(n, "ffn_moe_weights") || bel_has(n, "ffn_moe_prekick") ||
            bel_has(w, "ffn_gate_inp")) {
        return BEL_CAT_MOE_ROUTER;
    }
    if (t->op == GGML_OP_MUL_MAT_ID || bel_has(n, "ffn_moe") || bel_has(w, "_exps")) {
        return BEL_CAT_MOE_EXPERTS;
    }
    if (bel_has(n, "shexp") || bel_has(n, "shared_expert") || bel_has(w, "shexp")) {
        return BEL_CAT_DENSE_SHEXP;
    }
    if (bel_has(n, "result_output") || bel_has(n, "result_norm") ||
            bel_has(w, "output.weight") || bel_has(w, "output_norm") || bel_has(w, "token_embd")) {
        return BEL_CAT_VOCAB_PROJ;
    }
    if (bel_has(n, "mtp_") || bel_has(w, "mtp")) {
        return BEL_CAT_MTP_HEAD;
    }
    if (bel_has(n, "norm") || bel_has(w, "_norm") || t->op == GGML_OP_RMS_NORM) {
        return BEL_CAT_RMS_NORM;
    }
    return BEL_CAT_OTHER;
}

static std::mutex g_bel_prof_mu;
static std::unordered_map<const llama_context *, bel_prof_state> g_bel_prof_states;

static void bel_op_prof_begin(const llama_context * ctx, bool is_mtp, int32_t n_tokens) {
    std::lock_guard<std::mutex> lk(g_bel_prof_mu);
    auto & st = g_bel_prof_states[ctx];
    if (is_mtp) {
        st.cur_phase = BEL_PHASE_MTP;
    } else if (n_tokens <= 1) {
        st.cur_phase = BEL_PHASE_DECODE;
    } else if (n_tokens <= 8) {
        st.cur_phase = BEL_PHASE_VERIFY;
    } else {
        st.cur_phase = BEL_PHASE_PREFILL;
    }
    st.phases[st.cur_phase].steps += 1;
    st.phases[st.cur_phase].tokens += n_tokens;
    st.step_t0 = ggml_time_us();
    st.active = true;
}

static void bel_op_prof_end(const llama_context * ctx) {
    const int64_t dt = ggml_time_us();
    std::lock_guard<std::mutex> lk(g_bel_prof_mu);
    auto it = g_bel_prof_states.find(ctx);
    if (it != g_bel_prof_states.end() && it->second.active) {
        it->second.phases[it->second.cur_phase].wall_us += dt - it->second.step_t0;
        it->second.active = false;
    }
}

static void bel_op_prof_add_copy(const llama_context * ctx, int64_t dt_us) {
    std::lock_guard<std::mutex> lk(g_bel_prof_mu);
    auto it = g_bel_prof_states.find(ctx);
    if (it != g_bel_prof_states.end() && it->second.active) {
        auto & b = it->second.phases[it->second.cur_phase];
        b.copy_us += dt_us;
        b.copy_n  += 1;
    }
}

static bool bel_op_prof_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<bel_prof_state *>(user_data);
    if (ask) {
        st->op_t0 = ggml_time_us();
        return true;
    }
    const int64_t dt = ggml_time_us() - st->op_t0;
    const bel_prof_cat cat = bel_classify_op(t);
    auto & b = st->phases[st->cur_phase];
    b.cat_us[cat] += dt;
    b.cat_n[cat]  += 1;
    if (cat == BEL_CAT_OTHER && b.other_us.size() < 256) {
        std::string key = std::string(ggml_op_name(t->op)) + ":" + t->name;
        b.other_us[key] += dt;
    }
    return true;
}

static bel_prof_state * bel_op_prof_state_ptr(const llama_context * ctx) {
    std::lock_guard<std::mutex> lk(g_bel_prof_mu);
    return &g_bel_prof_states[ctx];
}

static void bel_op_prof_dump(const llama_context * ctx) {
    bel_prof_state st;
    {
        std::lock_guard<std::mutex> lk(g_bel_prof_mu);
        auto it = g_bel_prof_states.find(ctx);
        if (it == g_bel_prof_states.end()) {
            return;
        }
        st = std::move(it->second);
        g_bel_prof_states.erase(it);
    }

    const int level = bel_op_prof_level();
    for (int p = 0; p < BEL_PHASE_COUNT; ++p) {
        const auto & b = st.phases[p];
        if (b.steps == 0) {
            continue;
        }
        int64_t sum_ops_us = 0;
        for (int c = 0; c < BEL_CAT_COUNT; ++c) {
            sum_ops_us += b.cat_us[c];
        }
        LLAMA_LOG_INFO("BEL_OP_PROF[level=%d phase=%s]: steps=%" PRId64 " tokens=%" PRId64 " wall=%.2f ms/step copy=%.2f ms/step (%" PRId64 " calls) op_sum=%.2f ms/step\n",
                level, BEL_PHASE_NAMES[p], b.steps, b.tokens,
                (double) b.wall_us / (1000.0 * b.steps),
                (double) b.copy_us / (1000.0 * b.steps),
                b.copy_n,
                (double) sum_ops_us / (1000.0 * b.steps));
        if (level >= 2) {
            for (int c = 0; c < BEL_CAT_COUNT; ++c) {
                if (b.cat_n[c] == 0) {
                    continue;
                }
                LLAMA_LOG_INFO("  cat %-16s : %7.3f ms/step (%7.1f ms total, %7" PRId64 " ops, %5.1f us/op)\n",
                        BEL_CAT_NAMES[c],
                        (double) b.cat_us[c] / (1000.0 * b.steps),
                        (double) b.cat_us[c] / 1000.0,
                        b.cat_n[c],
                        (double) b.cat_us[c] / (double) b.cat_n[c]);
            }
            if (!b.other_us.empty()) {
                std::vector<std::pair<int64_t, std::string>> top;
                top.reserve(b.other_us.size());
                for (const auto & kv : b.other_us) {
                    top.emplace_back(kv.second, kv.first);
                }
                std::sort(top.begin(), top.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
                const size_t limit = std::min<size_t>(6, top.size());
                for (size_t i = 0; i < limit; ++i) {
                    LLAMA_LOG_INFO("    other[%zu] %-28s : %7.3f ms/step\n",
                            i, top[i].second.c_str(), (double) top[i].first / (1000.0 * b.steps));
                }
            }
        }
    }
}

struct bel_copy_scope {
    const llama_context * ctx;
    int64_t t0;
    bool active;

    explicit bel_copy_scope(const llama_context * c) : ctx(c), t0(0), active(bel_op_prof_level() > 0) {
        if (active) {
            t0 = ggml_time_us();
        }
    }
    ~bel_copy_scope() {
        if (active) {
            bel_op_prof_add_copy(ctx, ggml_time_us() - t0);
        }
    }
};

constexpr uint32_t BEL_Q4T1_MAGIC    = 0x31543451u;
constexpr uint32_t BEL_Q4T1_VERSION  = 1u;
constexpr int      BEL_Q4_TRUNK      = 40;
constexpr int      BEL_Q4_TOTAL_L    = 41;
constexpr int      BEL_Q4_NE         = 256;
constexpr int      BEL_Q4_TOPK       = 8;
constexpr int      BEL_Q4_DM         = 2048;

#pragma pack(push, 1)
struct bel_q4t1_header {
    uint32_t magic;
    uint32_t version;
    uint32_t hdr_bytes;
    uint32_t record_bytes;
    uint16_t n_layers;
    uint16_t has_mtp;
    uint16_t n_expert;
    uint8_t  topk;
    uint8_t  tap_stride;
    uint16_t d_model;
    uint16_t n_taps;
    uint32_t flags;
    uint64_t tap_mask;
    uint64_t n_records;
    uint8_t  reserved[16];
};

struct bel_q4t1_prefix {
    int32_t  tok_in;
    int32_t  pos;
    int32_t  req_id;
    uint32_t step_seq;
    uint16_t batch_idx;
    uint16_t batch_n;
    uint8_t  step_kind;
    uint8_t  pad0[3];
    uint64_t active_mask;
    uint8_t  topk_ids[BEL_Q4_TOTAL_L][BEL_Q4_TOPK];
    uint16_t topk_wts_f16[BEL_Q4_TOTAL_L][BEL_Q4_TOPK];
    uint16_t router_margin_f16[BEL_Q4_TOTAL_L];
    uint16_t pad1;
};
#pragma pack(pop)

static_assert(sizeof(bel_q4t1_header) == 64, "Q4T1 header must be 64 bytes");
static_assert(sizeof(bel_q4t1_prefix) == 1100, "Q4T1 prefix must be 1100 bytes");

struct bel_q4_trace_writer {
    std::mutex mu;
    std::string path;
    FILE * fp = nullptr;
    uint8_t  tap_stride = 1;
    uint16_t n_taps = 0;
    uint64_t tap_mask = 0;
    uint32_t record_bytes = 0;
    uint64_t n_records = 0;
    uint32_t next_step_seq = 1;
    std::array<int8_t, BEL_Q4_TOTAL_L> tap_slot = {};

    // Per-graph step capture state (guarded by mu across flush/begin)
    bool     active = false;
    bool     skip_step = false;
    uint8_t  cur_kind = 0;
    uint32_t cur_step_seq = 0;
    int32_t  cur_n_tokens = 0;
    std::vector<int32_t>  cur_toks;
    std::vector<int32_t>  cur_pos;
    std::vector<int32_t>  cur_req;
    std::vector<uint64_t> cur_active_mask;
    std::vector<uint8_t>  cur_records;
    std::vector<uint8_t>  scratch_raw;
    std::vector<float>    scratch_f32;
};

static bel_q4_trace_writer g_q4_trace;

static const char * bel_q4_trace_path() {
    static const std::string p = []() {
        const char * v = std::getenv("BEL_QWEN4_TRACE");
        return v ? std::string(v) : std::string();
    }();
    return p.empty() ? nullptr : p.c_str();
}

static bool bel_q4_trace_enabled() {
    return bel_q4_trace_path() != nullptr;
}

static bool bel_q4_trace_prefill_enabled() {
    static const bool on = []() {
        const char * v = std::getenv("BEL_QWEN4_TRACE_PREFILL");
        return v && std::atoi(v) != 0;
    }();
    return on;
}

static uint8_t bel_q4_trace_stride() {
    static const uint8_t s = []() {
        const char * v = std::getenv("BEL_QWEN4_TRACE_STRIDE");
        int k = v ? std::atoi(v) : 1;
        return (k == 2 || k == 4) ? (uint8_t) k : (uint8_t) 1;
    }();
    return s;
}

static void bel_q4_trace_ensure_open_locked() {
    if (g_q4_trace.fp != nullptr) {
        return;
    }
    const char * path = bel_q4_trace_path();
    if (!path) {
        return;
    }
    g_q4_trace.path = path;
    g_q4_trace.tap_stride = bel_q4_trace_stride();
    g_q4_trace.tap_slot.fill(-1);
    uint16_t slot = 0;
    uint64_t mask = 0;
    for (int il = 0; il < BEL_Q4_TRUNK; ++il) {
        if ((il % g_q4_trace.tap_stride) == 0) {
            g_q4_trace.tap_slot[il] = (int8_t) slot++;
            mask |= (1ull << il);
        }
    }
    g_q4_trace.tap_slot[BEL_Q4_TRUNK] = (int8_t) slot++;
    mask |= (1ull << BEL_Q4_TRUNK);
    g_q4_trace.n_taps = slot;
    g_q4_trace.tap_mask = mask;
    g_q4_trace.record_bytes = (uint32_t) (sizeof(bel_q4t1_prefix) + slot * (4u + BEL_Q4_DM));

    g_q4_trace.fp = std::fopen(path, "wb+");
    if (!g_q4_trace.fp) {
        LLAMA_LOG_ERROR("%s: failed to open BEL_QWEN4_TRACE file '%s'\n", __func__, path);
        return;
    }
    bel_q4t1_header hdr{};
    hdr.magic        = BEL_Q4T1_MAGIC;
    hdr.version      = BEL_Q4T1_VERSION;
    hdr.hdr_bytes    = sizeof(bel_q4t1_header);
    hdr.record_bytes = g_q4_trace.record_bytes;
    hdr.n_layers     = BEL_Q4_TRUNK;
    hdr.has_mtp      = 1;
    hdr.n_expert     = BEL_Q4_NE;
    hdr.topk         = BEL_Q4_TOPK;
    hdr.tap_stride   = g_q4_trace.tap_stride;
    hdr.d_model      = BEL_Q4_DM;
    hdr.n_taps       = g_q4_trace.n_taps;
    hdr.flags        = 1u;
    hdr.tap_mask     = g_q4_trace.tap_mask;
    hdr.n_records    = 0;
    std::fwrite(&hdr, sizeof(hdr), 1, g_q4_trace.fp);
    std::fflush(g_q4_trace.fp);
    LLAMA_LOG_INFO("%s: Q4T1 trace enabled -> %s (stride=%u, taps=%u, rec=%u B)\n",
            __func__, path, (unsigned) g_q4_trace.tap_stride, (unsigned) g_q4_trace.n_taps, g_q4_trace.record_bytes);
}

static void bel_q4_trace_begin(bool is_mtp, const llama_ubatch & ubatch) {
    std::lock_guard<std::mutex> lk(g_q4_trace.mu);
    bel_q4_trace_ensure_open_locked();
    if (!g_q4_trace.fp || ubatch.n_tokens <= 0) {
        g_q4_trace.active = false;
        g_q4_trace.skip_step = true;
        return;
    }
    const int32_t nt = ubatch.n_tokens;
    const bool is_prefill = (!is_mtp && nt > 8);
    g_q4_trace.skip_step = is_prefill && !bel_q4_trace_prefill_enabled();
    g_q4_trace.active = !g_q4_trace.skip_step;
    if (!g_q4_trace.active) {
        return;
    }
    g_q4_trace.cur_kind = is_mtp ? 3 : (nt <= 1 ? 0 : (nt <= 8 ? 1 : 2));
    g_q4_trace.cur_step_seq = g_q4_trace.next_step_seq++;
    g_q4_trace.cur_n_tokens = nt;
    g_q4_trace.cur_toks.resize((size_t) nt);
    g_q4_trace.cur_pos.resize((size_t) nt);
    g_q4_trace.cur_req.resize((size_t) nt);
    g_q4_trace.cur_active_mask.assign((size_t) nt, 0ull);
    for (int32_t b = 0; b < nt; ++b) {
        g_q4_trace.cur_toks[b] = ubatch.token ? (int32_t) ubatch.token[b] : -1;
        g_q4_trace.cur_pos[b]  = ubatch.pos ? (int32_t) ubatch.pos[b] : -1;
        g_q4_trace.cur_req[b]  = (ubatch.seq_id && ubatch.n_seq_id && ubatch.n_seq_id[b] > 0) ? (int32_t) ubatch.seq_id[b][0] : 0;
    }
    g_q4_trace.cur_records.assign((size_t) nt * g_q4_trace.record_bytes, 0);
}

static bool bel_q4_tensor_to_f32(const ggml_tensor * t, std::vector<uint8_t> & raw, std::vector<float> & out, int64_t expected_ne) {
    if (!t || ggml_nelements(t) != expected_ne || !ggml_is_contiguous(t)) {
        return false;
    }
    const size_t nb = ggml_nbytes(t);
    if (t->type == GGML_TYPE_F32) {
        out.resize((size_t) expected_ne);
        ggml_backend_tensor_get(t, out.data(), 0, nb);
        return true;
    }
    const auto * traits = ggml_get_type_traits(t->type);
    if (!traits || !traits->to_float) {
        return false;
    }
    raw.resize(nb);
    out.resize((size_t) expected_ne);
    ggml_backend_tensor_get(t, raw.data(), 0, nb);
    traits->to_float(raw.data(), out.data(), expected_ne);
    return true;
}

static bool bel_q4_trace_cb(struct ggml_tensor * t, bool ask, void *) {
    if (ask) {
        if (g_q4_trace.skip_step || !g_q4_trace.active) {
            return false;
        }
        return std::strncmp(t->name, "ffn_moe_logits-", 15) == 0;
    }
    if (std::strncmp(t->name, "ffn_moe_logits-", 15) != 0) {
        return true;
    }
    const int il = std::atoi(t->name + 15);
    if (il < 0 || il >= BEL_Q4_TOTAL_L) {
        return true;
    }

    std::lock_guard<std::mutex> lk(g_q4_trace.mu);
    const int32_t nt = g_q4_trace.cur_n_tokens;
    if (!g_q4_trace.active || nt <= 0 || t->ne[0] != BEL_Q4_NE || t->ne[1] != nt) {
        return true;
    }

    std::vector<float> logits;
    if (!bel_q4_tensor_to_f32(t, g_q4_trace.scratch_raw, logits, (int64_t) BEL_Q4_NE * nt)) {
        return true;
    }

    std::vector<float> h_vec;
    const int8_t slot = g_q4_trace.tap_slot[il];
    const bool want_h = (slot >= 0 && t->src[1] && t->src[1]->ne[0] == BEL_Q4_DM && t->src[1]->ne[1] == nt &&
            bel_q4_tensor_to_f32(t->src[1], g_q4_trace.scratch_raw, h_vec, (int64_t) BEL_Q4_DM * nt));

    std::array<int, BEL_Q4_NE> order;
    std::array<float, BEL_Q4_NE> probs;
    for (int32_t b = 0; b < nt; ++b) {
        const float * lg = logits.data() + (size_t) b * BEL_Q4_NE;
        float mx = lg[0];
        for (int e = 1; e < BEL_Q4_NE; ++e) {
            if (lg[e] > mx) mx = lg[e];
        }
        double sum = 0.0;
        for (int e = 0; e < BEL_Q4_NE; ++e) {
            const float p = std::exp(lg[e] - mx);
            probs[e] = p;
            sum += (double) p;
            order[e] = e;
        }
        const float inv_sum = (sum > 0.0) ? (float) (1.0 / sum) : 0.0f;
        for (int e = 0; e < BEL_Q4_NE; ++e) {
            probs[e] *= inv_sum;
        }
        std::partial_sort(order.begin(), order.begin() + BEL_Q4_TOPK + 1, order.end(),
                [&](int a, int c) { return probs[a] > probs[c]; });

        uint8_t * rec = g_q4_trace.cur_records.data() + (size_t) b * g_q4_trace.record_bytes;
        auto * pfx = reinterpret_cast<bel_q4t1_prefix *>(rec);
        g_q4_trace.cur_active_mask[b] |= (1ull << il);
        float wsum = 0.0f;
        for (int k = 0; k < BEL_Q4_TOPK; ++k) {
            const int eid = order[k];
            pfx->topk_ids[il][k] = (uint8_t) eid;
            wsum += probs[eid];
        }
        const float wnorm = (wsum > 1e-6f) ? (1.0f / wsum) : 1.0f;
        for (int k = 0; k < BEL_Q4_TOPK; ++k) {
            pfx->topk_wts_f16[il][k] = ggml_fp32_to_fp16(probs[order[k]] * wnorm);
        }
        const float margin = probs[order[BEL_Q4_TOPK - 1]] - probs[order[BEL_Q4_TOPK]];
        pfx->router_margin_f16[il] = ggml_fp32_to_fp16(margin);

        if (want_h) {
            const float * hv = h_vec.data() + (size_t) b * BEL_Q4_DM;
            float amax = 1e-8f;
            for (int i = 0; i < BEL_Q4_DM; ++i) {
                const float av = std::fabs(hv[i]);
                if (av > amax) amax = av;
            }
            const float sc = amax / 127.0f;
            const float inv = 127.0f / amax;
            float * sc_arr = reinterpret_cast<float *>(rec + sizeof(bel_q4t1_prefix));
            int8_t * q8_arr = reinterpret_cast<int8_t *>(rec + sizeof(bel_q4t1_prefix) + g_q4_trace.n_taps * sizeof(float)) + (size_t) slot * BEL_Q4_DM;
            sc_arr[slot] = sc;
            for (int i = 0; i < BEL_Q4_DM; ++i) {
                int q = (int) std::lrint(hv[i] * inv);
                q8_arr[i] = (int8_t) std::clamp(q, -127, 127);
            }
        }
    }
    return true;
}

static void bel_q4_trace_flush_header_locked() {
    if (!g_q4_trace.fp) {
        return;
    }
    std::fflush(g_q4_trace.fp);
    const auto cur_pos = std::ftell(g_q4_trace.fp);
    std::fseek(g_q4_trace.fp, (long) offsetof(bel_q4t1_header, n_records), SEEK_SET);
    std::fwrite(&g_q4_trace.n_records, sizeof(uint64_t), 1, g_q4_trace.fp);
    std::fseek(g_q4_trace.fp, cur_pos, SEEK_SET);
    std::fflush(g_q4_trace.fp);
}

static void bel_q4_trace_end(ggml_status status) {
    std::lock_guard<std::mutex> lk(g_q4_trace.mu);
    if (!g_q4_trace.active || !g_q4_trace.fp) {
        g_q4_trace.active = false;
        return;
    }
    if (status == GGML_STATUS_SUCCESS && g_q4_trace.cur_n_tokens > 0) {
        for (int32_t b = 0; b < g_q4_trace.cur_n_tokens; ++b) {
            if (g_q4_trace.cur_active_mask[b] == 0) {
                continue;
            }
            uint8_t * rec = g_q4_trace.cur_records.data() + (size_t) b * g_q4_trace.record_bytes;
            auto * pfx = reinterpret_cast<bel_q4t1_prefix *>(rec);
            pfx->tok_in      = g_q4_trace.cur_toks[b];
            pfx->pos         = g_q4_trace.cur_pos[b];
            pfx->req_id      = g_q4_trace.cur_req[b];
            pfx->step_seq    = g_q4_trace.cur_step_seq;
            pfx->batch_idx   = (uint16_t) b;
            pfx->batch_n     = (uint16_t) g_q4_trace.cur_n_tokens;
            pfx->step_kind   = g_q4_trace.cur_kind;
            pfx->active_mask = g_q4_trace.cur_active_mask[b];
            if (std::fwrite(rec, g_q4_trace.record_bytes, 1, g_q4_trace.fp) == 1) {
                g_q4_trace.n_records += 1;
            }
        }
        if ((g_q4_trace.n_records % 64) == 0) {
            bel_q4_trace_flush_header_locked();
        }
    }
    g_q4_trace.active = false;
}

static void bel_q4_trace_close() {
    std::lock_guard<std::mutex> lk(g_q4_trace.mu);
    if (g_q4_trace.fp) {
        bel_q4_trace_flush_header_locked();
        std::fclose(g_q4_trace.fp);
        g_q4_trace.fp = nullptr;
        LLAMA_LOG_INFO("%s: closed Q4T1 trace (%llu records)\n",
                __func__, (unsigned long long) g_q4_trace.n_records);
    }
}

struct bel_nemo_trace_writer {
    std::mutex mu;
    FILE * fp = nullptr;
    FILE * ev_fp = nullptr;
    bool active = false;
    bool with_scores = false;
    bool with_events = false;
    uint32_t session_id = 1;
    uint32_t request_id = 0;
    int32_t cur_n_tokens = 0;
    uint8_t cur_phase = 0;
    uint16_t n_blocks = 40;
    std::vector<uint16_t> moe_blocks;
    std::vector<int32_t> cur_toks;
    std::vector<int32_t> cur_pos;
    std::vector<int32_t> cur_req;
    std::vector<std::vector<uint16_t>> cur_ids;    // [layer][n_tokens * 10]
    std::vector<std::vector<float>>    cur_scores; // [layer][n_tokens * 10]
    std::vector<uint8_t>               cur_has_ids;
    std::vector<uint8_t>               cur_has_scores;

    // Optional hidden-state capture (BEL_NEMO_HIDDEN=<path>, requires BEL_NEMO_TRACE).
    // Decode-only NCH2: per token, attn_norm[n_blocks] + mix_out[n_blocks] +
    // shortcut[n_moe] (router input via ffn_moe_logits src[1], diagnostic only) as fp16.
    FILE * hid_fp = nullptr;
    int32_t hid_dim = 0;
    uint32_t hid_flags = 0;
    uint64_t hid_tokens = 0;
    std::vector<std::vector<uint16_t>> cur_attn;   // [block][dim] fp16
    std::vector<std::vector<uint16_t>> cur_mix;    // [block][dim] fp16
    std::vector<std::vector<uint16_t>> cur_short;  // [block][dim] fp16
    std::vector<uint8_t>               cur_has_attn;
    std::vector<uint8_t>               cur_has_mix;
    std::vector<uint8_t>               cur_has_short;
    uint64_t n_records = 0;
    uint64_t n_events = 0;

    // Optional Phase F node timestamping (BEL_NEMO_PROFILE_NODES=<path.json>)
    FILE * node_fp = nullptr;
    bool node_first = true;
    int32_t node_step = 0;
};

static bel_nemo_trace_writer g_nemo_trace;

static constexpr uint32_t BEL_NCH2_FLAG_ATTN  = 1u << 0;
static constexpr uint32_t BEL_NCH2_FLAG_MIX   = 1u << 1;
static constexpr uint32_t BEL_NCH2_FLAG_SHORT = 1u << 2;

struct bel_nch1_header {
    char     magic[4]; // "NCH2"
    uint32_t version;  // 2
    uint32_t hdr_bytes;
    uint32_t dim;
    uint32_t n_blocks;
    uint32_t n_moe;
    uint32_t flags;
    uint64_t n_tokens;
    uint64_t reserved[2];
};

struct bel_nch1_tok {
    uint32_t session_id;
    uint32_t request_id;
    int32_t  pos;
    int32_t  token_id;
};

static const char * bel_nemo_trace_path() {
    static const std::string p = []() {
        const char * v = std::getenv("BEL_NEMO_TRACE");
        return v ? std::string(v) : std::string();
    }();
    return p.empty() ? nullptr : p.c_str();
}

static const char * bel_nemo_profile_nodes_path() {
    static const std::string p = []() {
        const char * v = std::getenv("BEL_NEMO_PROFILE_NODES");
        return v ? std::string(v) : std::string();
    }();
    return p.empty() ? nullptr : p.c_str();
}

static bool bel_nemo_trace_enabled() {
    return bel_nemo_trace_path() != nullptr;
}

static bool bel_nemo_node_prof_enabled() {
    return bel_nemo_profile_nodes_path() != nullptr;
}

static void bel_nemo_ensure_open_locked(const llama_model & model) {
    if (g_nemo_trace.fp == nullptr && bel_nemo_trace_path() != nullptr) {
        const char * path = bel_nemo_trace_path();
        const char * sc_env = std::getenv("BEL_NEMO_TRACE_SCORES");
        const char * ev_env = std::getenv("BEL_NEMO_TRACE_EVENTS");
        const char * ss_env = std::getenv("BEL_NEMO_TRACE_SESSION");
        g_nemo_trace.with_scores = sc_env && std::atoi(sc_env) != 0;
        g_nemo_trace.with_events = ev_env && std::atoi(ev_env) != 0;
        g_nemo_trace.session_id = (ss_env && *ss_env) ? (uint32_t) std::strtoul(ss_env, nullptr, 10) : 1u;
        g_nemo_trace.n_blocks = (uint16_t) model.hparams.n_layer();
        g_nemo_trace.moe_blocks.clear();
        for (uint32_t il = 0; il < model.hparams.n_layer(); ++il) {
            if (model.hparams.n_ff_exp(il) > 0) {
                g_nemo_trace.moe_blocks.push_back((uint16_t) il);
            }
        }
        g_nemo_trace.fp = std::fopen(path, "wb+");
        if (g_nemo_trace.fp) {
            bel_nct1_header hdr{};
            std::memcpy(hdr.magic, "NCT1", 4);
            hdr.version = 1;
            hdr.hdr_bytes = sizeof(hdr);
            hdr.flags = BEL_NEMO_FLAG_TOKID | (g_nemo_trace.with_scores ? BEL_NEMO_FLAG_SCORES : 0u) | (g_nemo_trace.with_events ? BEL_NEMO_FLAG_EVENTS : 0u);
            hdr.n_blocks = g_nemo_trace.n_blocks;
            hdr.n_moe_layers = (uint16_t) g_nemo_trace.moe_blocks.size();
            hdr.n_expert = (uint16_t) model.hparams.n_expert;
            hdr.topk = (uint16_t) model.hparams.n_expert_used_max();
            hdr.expert_bytes = BEL_NEMO_EXPERT_BYTES;
            hdr.session_id = g_nemo_trace.session_id;
            hdr.n_records = 0;
            std::fwrite(&hdr, sizeof(hdr), 1, g_nemo_trace.fp);
            std::fwrite(g_nemo_trace.moe_blocks.data(), sizeof(uint16_t), g_nemo_trace.moe_blocks.size(), g_nemo_trace.fp);
            std::fflush(g_nemo_trace.fp);
            LLAMA_LOG_INFO("%s: NCT1 trace enabled -> %s (moe_layers=%zu, scores=%d, events=%d, session=%u)\n",
                    __func__, path, g_nemo_trace.moe_blocks.size(), (int) g_nemo_trace.with_scores, (int) g_nemo_trace.with_events, g_nemo_trace.session_id);
        }
        if (g_nemo_trace.with_events && g_nemo_trace.ev_fp == nullptr) {
            std::string ev_path = std::string(path) + ".events.bin";
            g_nemo_trace.ev_fp = std::fopen(ev_path.c_str(), "wb+");
            if (g_nemo_trace.ev_fp) {
                bel_nce1_header eh{};
                std::memcpy(eh.magic, "NCE1", 4);
                eh.version = 1;
                eh.rec_bytes = sizeof(bel_nce1_event);
                eh.n_events = 0;
                std::fwrite(&eh, sizeof(eh), 1, g_nemo_trace.ev_fp);
                std::fflush(g_nemo_trace.ev_fp);
            }
        }
    }
    {
        const char * hid_path = std::getenv("BEL_NEMO_HIDDEN");
        if (hid_path && *hid_path && g_nemo_trace.hid_fp == nullptr && g_nemo_trace.fp != nullptr) {
            g_nemo_trace.hid_fp = std::fopen(hid_path, "wb+");
            if (g_nemo_trace.hid_fp) {
                g_nemo_trace.hid_flags = BEL_NCH2_FLAG_ATTN | BEL_NCH2_FLAG_MIX | BEL_NCH2_FLAG_SHORT;
                bel_nch1_header hh{};
                std::memcpy(hh.magic, "NCH2", 4);
                hh.version = 2;
                hh.hdr_bytes = sizeof(hh);
                hh.n_blocks = g_nemo_trace.n_blocks;
                hh.n_moe = (uint32_t) g_nemo_trace.moe_blocks.size();
                hh.flags = g_nemo_trace.hid_flags;
                std::fwrite(&hh, sizeof(hh), 1, g_nemo_trace.hid_fp);
                std::fwrite(g_nemo_trace.moe_blocks.data(), sizeof(uint16_t), g_nemo_trace.moe_blocks.size(), g_nemo_trace.hid_fp);
                std::fflush(g_nemo_trace.hid_fp);
                LLAMA_LOG_INFO("%s: NCH2 hidden trace enabled -> %s (blocks=%u, moe=%u, flags=0x%x)\n",
                        __func__, hid_path, hh.n_blocks, hh.n_moe, hh.flags);
            }
        }
    }
    if (g_nemo_trace.node_fp == nullptr && bel_nemo_profile_nodes_path() != nullptr) {
        g_nemo_trace.node_fp = std::fopen(bel_nemo_profile_nodes_path(), "w");
        if (g_nemo_trace.node_fp) {
            std::fprintf(g_nemo_trace.node_fp, "{\"events\":[\n");
            g_nemo_trace.node_first = true;
        }
    }
}

static void bel_nemo_trace_begin(const llama_model & model, const llama_ubatch & ubatch) {
    std::lock_guard<std::mutex> lk(g_nemo_trace.mu);
    bel_nemo_ensure_open_locked(model);
    if ((!g_nemo_trace.fp && !g_nemo_trace.node_fp) || ubatch.n_tokens <= 0) {
        g_nemo_trace.active = false;
        return;
    }
    if (ubatch.pos && ubatch.pos[0] == 0) {
        g_nemo_trace.request_id++;
    } else if (g_nemo_trace.request_id == 0) {
        g_nemo_trace.request_id = 1;
    }
    g_nemo_trace.active = true;
    g_nemo_trace.node_step++;
    const int32_t nt = ubatch.n_tokens;
    g_nemo_trace.cur_n_tokens = nt;
    g_nemo_trace.cur_phase = nt > 1 ? 1 : 0;
    g_nemo_trace.cur_toks.resize((size_t) nt);
    g_nemo_trace.cur_pos.resize((size_t) nt);
    g_nemo_trace.cur_req.resize((size_t) nt);
    for (int32_t b = 0; b < nt; ++b) {
        g_nemo_trace.cur_toks[b] = ubatch.token ? (int32_t) ubatch.token[b] : -1;
        g_nemo_trace.cur_pos[b]  = ubatch.pos ? (int32_t) ubatch.pos[b] : -1;
        g_nemo_trace.cur_req[b]  = g_nemo_trace.request_id;
    }
    const size_t nb = g_nemo_trace.n_blocks;
    if (g_nemo_trace.cur_ids.size() != nb) {
        g_nemo_trace.cur_ids.resize(nb);
        g_nemo_trace.cur_scores.resize(nb);
        g_nemo_trace.cur_has_ids.assign(nb, 0);
        g_nemo_trace.cur_has_scores.assign(nb, 0);
        g_nemo_trace.cur_attn.resize(nb);
        g_nemo_trace.cur_mix.resize(nb);
        g_nemo_trace.cur_short.resize(nb);
        g_nemo_trace.cur_has_attn.assign(nb, 0);
        g_nemo_trace.cur_has_mix.assign(nb, 0);
        g_nemo_trace.cur_has_short.assign(nb, 0);
    } else {
        std::fill(g_nemo_trace.cur_has_ids.begin(), g_nemo_trace.cur_has_ids.end(), 0);
        std::fill(g_nemo_trace.cur_has_scores.begin(), g_nemo_trace.cur_has_scores.end(), 0);
        std::fill(g_nemo_trace.cur_has_attn.begin(), g_nemo_trace.cur_has_attn.end(), 0);
        std::fill(g_nemo_trace.cur_has_mix.begin(), g_nemo_trace.cur_has_mix.end(), 0);
        std::fill(g_nemo_trace.cur_has_short.begin(), g_nemo_trace.cur_has_short.end(), 0);
    }
}

static bool bel_nemo_parse_il(const char * name, const char * prefix, int & il_out) {
    const size_t plen = std::strlen(prefix);
    if (std::strncmp(name, prefix, plen) != 0) {
        return false;
    }
    char * end = nullptr;
    const long v = std::strtol(name + plen, &end, 10);
    if (end == name + plen || *end != '\0' || v < 0) {
        return false;
    }
    il_out = (int) v;
    return true;
}

static void bel_nemo_copy_first_row_fp16(ggml_tensor * t, std::vector<uint16_t> & dst, int32_t & dim) {
    const int64_t cols = t->ne[0];
    if (cols <= 0 || cols > (1 << 20)) {
        return;
    }
    if (dim != 0 && cols != dim) {
        return;
    }
    std::vector<float> f((size_t) cols);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, f.data(), 0, (size_t) cols * sizeof(float));
    } else if (t->type == GGML_TYPE_BF16) {
        std::vector<ggml_bf16_t> b((size_t) cols);
        ggml_backend_tensor_get(t, b.data(), 0, (size_t) cols * sizeof(ggml_bf16_t));
        for (size_t i = 0; i < (size_t) cols; ++i) {
            f[i] = ggml_bf16_to_fp32(b[i]);
        }
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> h((size_t) cols);
        ggml_backend_tensor_get(t, h.data(), 0, (size_t) cols * sizeof(ggml_fp16_t));
        for (size_t i = 0; i < (size_t) cols; ++i) {
            f[i] = ggml_fp16_to_fp32(h[i]);
        }
    } else {
        return;
    }
    dst.resize((size_t) cols);
    for (size_t i = 0; i < (size_t) cols; ++i) {
        dst[i] = ggml_fp32_to_fp16(f[i]);
    }
    if (dim == 0) {
        dim = (int32_t) cols;
    }
}

static bool bel_nemo_trace_cb(struct ggml_tensor * t, bool ask, void *) {
    if (ask) {
        if (!g_nemo_trace.active) {
            return false;
        }
        int il = 0;
        if (g_nemo_trace.fp) {
            if (bel_nemo_parse_il(t->name, "ffn_moe_topk-", il)) return true;
            if (g_nemo_trace.with_scores && bel_nemo_parse_il(t->name, "ffn_moe_weights-", il)) return true;
        }
        if (g_nemo_trace.hid_fp && g_nemo_trace.cur_n_tokens == 1) {
            if (bel_nemo_parse_il(t->name, "attn_norm-", il)) return true;
            if (bel_nemo_parse_il(t->name, "mix_out-", il)) return true;
            if (bel_nemo_parse_il(t->name, "ffn_moe_logits-", il)) return true;
        }
        if (g_nemo_trace.node_fp) {
            if (bel_nemo_parse_il(t->name, "attn_norm-", il) ||
                bel_nemo_parse_il(t->name, "ffn_moe_logits-", il) ||
                bel_nemo_parse_il(t->name, "ffn_moe_topk-", il) ||
                bel_nemo_parse_il(t->name, "ffn_moe_slots-", il) ||
                bel_nemo_parse_il(t->name, "ffn_moe_down-", il) ||
                bel_nemo_parse_il(t->name, "ffn_moe_out-", il) ||
                bel_nemo_parse_il(t->name, "l_out-", il) ||
                std::strcmp(t->name, "result_output--1") == 0) {
                return true;
            }
        }
        return false;
    }
    std::lock_guard<std::mutex> lk(g_nemo_trace.mu);
    if (!g_nemo_trace.active) {
        return true;
    }
    int il = -1;
    if (g_nemo_trace.node_fp) {
        const uint64_t ts_ns = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        std::fprintf(g_nemo_trace.node_fp, "%s{\"step\":%d,\"nt\":%d,\"name\":\"%s\",\"ts_ns\":%llu}\n",
                g_nemo_trace.node_first ? "" : ",", g_nemo_trace.node_step, g_nemo_trace.cur_n_tokens,
                t->name, (unsigned long long) ts_ns);
        g_nemo_trace.node_first = false;
    }
    if (g_nemo_trace.fp && bel_nemo_parse_il(t->name, "ffn_moe_topk-", il) && il < (int) g_nemo_trace.n_blocks) {
        const int32_t nt = g_nemo_trace.cur_n_tokens;
        if (t->type == GGML_TYPE_I32 && t->ne[0] == BEL_NEMO_TOPK && t->ne[1] == nt) {
            auto & dst = g_nemo_trace.cur_ids[il];
            dst.resize((size_t) nt * BEL_NEMO_TOPK);
            if (ggml_is_contiguous(t)) {
                std::vector<int32_t> tmp((size_t) nt * BEL_NEMO_TOPK);
                ggml_backend_tensor_get(t, tmp.data(), 0, tmp.size() * sizeof(int32_t));
                for (size_t i = 0; i < tmp.size(); ++i) dst[i] = (uint16_t) tmp[i];
            } else {
                // Handle row-strided argsort_top_k views without overflowing or misaligning rows.
                const size_t row_b = BEL_NEMO_TOPK * sizeof(int32_t);
                int32_t row[BEL_NEMO_TOPK];
                for (int32_t b = 0; b < nt; ++b) {
                    ggml_backend_tensor_get(t, row, (size_t) b * t->nb[1], row_b);
                    for (int k = 0; k < BEL_NEMO_TOPK; ++k) dst[(size_t) b * BEL_NEMO_TOPK + k] = (uint16_t) row[k];
                }
            }
            g_nemo_trace.cur_has_ids[il] = 1;
        }
    } else if (g_nemo_trace.fp && g_nemo_trace.with_scores && bel_nemo_parse_il(t->name, "ffn_moe_weights-", il) && il < (int) g_nemo_trace.n_blocks) {
        const int32_t nt = g_nemo_trace.cur_n_tokens;
        if (t->type == GGML_TYPE_F32 && t->ne[0] == 1 && t->ne[1] == BEL_NEMO_TOPK && t->ne[2] == nt) {
            auto & dst = g_nemo_trace.cur_scores[il];
            dst.resize((size_t) nt * BEL_NEMO_TOPK);
            if (ggml_is_contiguous(t)) {
                ggml_backend_tensor_get(t, dst.data(), 0, dst.size() * sizeof(float));
            } else {
                for (int32_t b = 0; b < nt; ++b) {
                    ggml_backend_tensor_get(t, dst.data() + (size_t) b * BEL_NEMO_TOPK, (size_t) b * t->nb[2], BEL_NEMO_TOPK * sizeof(float));
                }
            }
            g_nemo_trace.cur_has_scores[il] = 1;
        }
    }
    if (g_nemo_trace.hid_fp && g_nemo_trace.cur_n_tokens == 1) {
        if (bel_nemo_parse_il(t->name, "attn_norm-", il) && il < (int) g_nemo_trace.n_blocks) {
            bel_nemo_copy_first_row_fp16(t, g_nemo_trace.cur_attn[il], g_nemo_trace.hid_dim);
            g_nemo_trace.cur_has_attn[il] = (int32_t) g_nemo_trace.cur_attn[il].size() == g_nemo_trace.hid_dim;
        } else if (bel_nemo_parse_il(t->name, "mix_out-", il) && il < (int) g_nemo_trace.n_blocks) {
            bel_nemo_copy_first_row_fp16(t, g_nemo_trace.cur_mix[il], g_nemo_trace.hid_dim);
            g_nemo_trace.cur_has_mix[il] = (int32_t) g_nemo_trace.cur_mix[il].size() == g_nemo_trace.hid_dim;
        } else if (bel_nemo_parse_il(t->name, "ffn_moe_logits-", il) && il < (int) g_nemo_trace.n_blocks && t->src[1]) {
            bel_nemo_copy_first_row_fp16(t->src[1], g_nemo_trace.cur_short[il], g_nemo_trace.hid_dim);
            g_nemo_trace.cur_has_short[il] = (int32_t) g_nemo_trace.cur_short[il].size() == g_nemo_trace.hid_dim;
        }
    }
    return true;
}

static void bel_nemo_trace_flush_headers_locked() {
    if (g_nemo_trace.fp) {
        std::fflush(g_nemo_trace.fp);
        const long cur = std::ftell(g_nemo_trace.fp);
        std::fseek(g_nemo_trace.fp, (long) offsetof(bel_nct1_header, n_records), SEEK_SET);
        std::fwrite(&g_nemo_trace.n_records, sizeof(uint64_t), 1, g_nemo_trace.fp);
        std::fseek(g_nemo_trace.fp, cur, SEEK_SET);
        std::fflush(g_nemo_trace.fp);
    }
    if (g_nemo_trace.ev_fp) {
        std::fflush(g_nemo_trace.ev_fp);
        const long cur = std::ftell(g_nemo_trace.ev_fp);
        std::fseek(g_nemo_trace.ev_fp, (long) offsetof(bel_nce1_header, n_events), SEEK_SET);
        std::fwrite(&g_nemo_trace.n_events, sizeof(uint64_t), 1, g_nemo_trace.ev_fp);
        std::fseek(g_nemo_trace.ev_fp, cur, SEEK_SET);
        std::fflush(g_nemo_trace.ev_fp);
    }
}

static void bel_nemo_trace_end(ggml_status status) {
    std::lock_guard<std::mutex> lk(g_nemo_trace.mu);
    if (!g_nemo_trace.active) {
        return;
    }
    if (status == GGML_STATUS_SUCCESS && g_nemo_trace.fp) {
        const int32_t nt = g_nemo_trace.cur_n_tokens;
        for (int32_t b = 0; b < nt; ++b) {
            for (uint16_t il : g_nemo_trace.moe_blocks) {
                if (!g_nemo_trace.cur_has_ids[il]) {
                    continue;
                }
                bel_nct1_rec_base rec{};
                rec.session_id = g_nemo_trace.session_id;
                rec.request_id = (uint32_t) g_nemo_trace.cur_req[b];
                rec.pos        = g_nemo_trace.cur_pos[b];
                rec.token_id   = g_nemo_trace.cur_toks[b];
                rec.layer      = il;
                rec.phase      = g_nemo_trace.cur_phase;
                rec.flags      = g_nemo_trace.cur_has_scores[il] ? 1u : 0u;
                std::memcpy(rec.ids, g_nemo_trace.cur_ids[il].data() + (size_t) b * BEL_NEMO_TOPK, sizeof(rec.ids));
                std::fwrite(&rec, sizeof(rec), 1, g_nemo_trace.fp);
                if (g_nemo_trace.with_scores) {
                    static const float zeros[BEL_NEMO_TOPK] = {};
                    const float * sc = g_nemo_trace.cur_has_scores[il] ? (g_nemo_trace.cur_scores[il].data() + (size_t) b * BEL_NEMO_TOPK) : zeros;
                    std::fwrite(sc, sizeof(float), BEL_NEMO_TOPK, g_nemo_trace.fp);
                }
                g_nemo_trace.n_records++;
            }
        }
        if (g_nemo_trace.hid_fp && nt == 1) {
            bool all = g_nemo_trace.hid_dim > 0;
            for (uint16_t il2 = 0; il2 < g_nemo_trace.n_blocks && all; ++il2) {
                all = all && g_nemo_trace.cur_has_attn[il2] && g_nemo_trace.cur_has_mix[il2];
            }
            for (uint16_t il2 : g_nemo_trace.moe_blocks) {
                all = all && g_nemo_trace.cur_has_short[il2];
            }
            if (all) {
                bel_nch1_tok th{ g_nemo_trace.session_id, (uint32_t) g_nemo_trace.cur_req[0],
                                  g_nemo_trace.cur_pos[0], g_nemo_trace.cur_toks[0] };
                std::fwrite(&th, sizeof(th), 1, g_nemo_trace.hid_fp);
                for (uint16_t il2 = 0; il2 < g_nemo_trace.n_blocks; ++il2) {
                    std::fwrite(g_nemo_trace.cur_attn[il2].data(), sizeof(uint16_t), g_nemo_trace.cur_attn[il2].size(), g_nemo_trace.hid_fp);
                }
                for (uint16_t il2 = 0; il2 < g_nemo_trace.n_blocks; ++il2) {
                    std::fwrite(g_nemo_trace.cur_mix[il2].data(), sizeof(uint16_t), g_nemo_trace.cur_mix[il2].size(), g_nemo_trace.hid_fp);
                }
                for (uint16_t il2 : g_nemo_trace.moe_blocks) {
                    std::fwrite(g_nemo_trace.cur_short[il2].data(), sizeof(uint16_t), g_nemo_trace.cur_short[il2].size(), g_nemo_trace.hid_fp);
                }
                ++g_nemo_trace.hid_tokens;
                if ((g_nemo_trace.hid_tokens % 64) == 0) {
                    std::fflush(g_nemo_trace.hid_fp);
                }
            }
        }
        std::fflush(g_nemo_trace.fp);
        if ((g_nemo_trace.n_records % 2800) == 0) {
            bel_nemo_trace_flush_headers_locked();
        }
    }
    g_nemo_trace.active = false;
}

static void bel_nemo_trace_close() {
    std::lock_guard<std::mutex> lk(g_nemo_trace.mu);
    bel_nemo_trace_flush_headers_locked();
    if (g_nemo_trace.fp) {
        std::fclose(g_nemo_trace.fp);
        g_nemo_trace.fp = nullptr;
        LLAMA_LOG_INFO("%s: closed NCT1 trace (%llu records, %llu events)\n",
                __func__, (unsigned long long) g_nemo_trace.n_records, (unsigned long long) g_nemo_trace.n_events);
    }
    if (g_nemo_trace.hid_fp) {
        std::fflush(g_nemo_trace.hid_fp);
        const long cur = std::ftell(g_nemo_trace.hid_fp);
        std::fseek(g_nemo_trace.hid_fp, (long) offsetof(bel_nch1_header, dim), SEEK_SET);
        const uint32_t d = (uint32_t) g_nemo_trace.hid_dim;
        std::fwrite(&d, sizeof(d), 1, g_nemo_trace.hid_fp);
        std::fseek(g_nemo_trace.hid_fp, (long) offsetof(bel_nch1_header, n_tokens), SEEK_SET);
        std::fwrite(&g_nemo_trace.hid_tokens, sizeof(uint64_t), 1, g_nemo_trace.hid_fp);
        std::fseek(g_nemo_trace.hid_fp, cur, SEEK_SET);
        std::fclose(g_nemo_trace.hid_fp);
        g_nemo_trace.hid_fp = nullptr;
        LLAMA_LOG_INFO("%s: closed NCH1 hidden trace (%llu tokens, dim %d)\n",
                __func__, (unsigned long long) g_nemo_trace.hid_tokens, g_nemo_trace.hid_dim);
    }
    if (g_nemo_trace.ev_fp) {
        std::fclose(g_nemo_trace.ev_fp);
        g_nemo_trace.ev_fp = nullptr;
    }
    if (g_nemo_trace.node_fp) {
        std::fprintf(g_nemo_trace.node_fp, "\n]}\n");
        std::fclose(g_nemo_trace.node_fp);
        g_nemo_trace.node_fp = nullptr;
    }
}

} // namespace

bool bel_nemo_events_enabled() {
    return g_nemo_trace.ev_fp != nullptr;
}

void bel_nemo_event_ctx(uint32_t & session_id, uint32_t & request_id) {
    session_id = g_nemo_trace.session_id;
    request_id = g_nemo_trace.request_id;
}

void bel_nemo_emit_event(const bel_nce1_event & ev) {
    std::lock_guard<std::mutex> lk(g_nemo_trace.mu);
    if (!g_nemo_trace.ev_fp) {
        return;
    }
    std::fwrite(&ev, sizeof(ev), 1, g_nemo_trace.ev_fp);
    g_nemo_trace.n_events++;
}

//
// llama_context
//

// check that each folded weight in the graph gets its Hadamard transform, and each latent lookup gets the inverse
// without this check, an arch that skips the transform helpers loads and computes wrong results
static void llama_verify_hadamard_graph(
        ggml_cgraph * gf,
        const llama_hadamard_rotations & rotations,
        const llama_hadamard_rotations & inverses,
        const llama_moe_cache * moe_cache) {
    // the MoE cache gives the matmul a copy of the expert weights, so the copy also needs the transform of its source
    llama_hadamard_rotations forward = rotations;
    for (const auto & [w, t] : rotations) {
        if (const ggml_tensor * cached = moe_cache ? moe_cache->get_experts(w) : nullptr) {
            forward.emplace(cached, t);
        }
    }

    auto unwrap = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
            t = t->src[0];
        }
        return t;
    };

    std::map<const ggml_tensor *, bool> lookups; // get_rows results of latent tables

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);

        if (node->op == GGML_OP_GET_ROWS && inverses.count(node->src[0])) {
            lookups.emplace(node, false);
            continue;
        }

        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT && ((const int32_t *) node->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD) {
            const auto lk = lookups.find(unwrap(node->src[1]));
            if (lk != lookups.end()) {
                lk->second = true;
            }
            continue;
        }

        const auto it = forward.find(node->src[0]);
        if (it == forward.end()) {
            if (inverses.count(node->src[0])) {
                throw std::runtime_error(format(
                    "Hadamard-latent table '%s' is used as a head without a forward transform", node->src[0]->name));
            }
            continue;
        }
        const ggml_tensor * src = unwrap(node->src[1]);
        const bool transformed = src && src->op == GGML_OP_MUL_MAT &&
            ((const int32_t *) src->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD &&
            src->src[0] == it->second.rot;
        if (!transformed) {
            throw std::runtime_error(format(
                "Hadamard-folded weight '%s' is consumed without its activation transform; "
                "this graph's matmul path does not support prism.hadamard folding",
                node->src[0]->name));
        }
    }

    for (const auto & [node, ok] : lookups) {
        if (!ok) {
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                const ggml_tensor * n2 = ggml_graph_node(gf, i);
                for (int s = 0; s < GGML_MAX_SRC && n2->src[s]; ++s) {
                    if (unwrap(n2->src[s]) == node) {
                        LLAMA_LOG_WARN("%s: latent lookup '%s' consumed by op=%s name='%s' src%d hint=%d\n",
                                __func__, node->name, ggml_op_name(n2->op), n2->name, s,
                                ((const int32_t *) n2->op_params)[1]);
                    }
                }
            }
            throw std::runtime_error(format(
                "Hadamard-latent table '%s' is read without the inverse transform",
                node->src[0]->name));
        }
    }
}

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP    : return LLM_GRAPH_TYPE_DECODER_MTP;
    }
    throw std::runtime_error("Unsupported ctx type");
}

struct llm_fused_op_probe {
    llm_fused_op op;
    const char * name;
    uint32_t n_tokens_per_seq;
};

static const llm_fused_op_probe llm_fused_op_flash_attn_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN,
    /*.name             =*/ "Flash Attention",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_flash_attn_kv_rows_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN_KV_ROWS,
    /*.name             =*/ "Flash Attention over K/V rows",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_pre_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_PRE,
    /*.name             =*/ "fused DeepSeek V4 HC pre",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_comb_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_COMB,
    /*.name             =*/ "fused DeepSeek V4 HC comb",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_post_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_POST,
    /*.name             =*/ "fused DeepSeek V4 HC post",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_top_k_mask_probe = {
    /*.op               =*/ LLM_FUSED_OP_TOP_K_MASK,
    /*.name             =*/ "fused top-k mask",
    /*.n_tokens_per_seq =*/ 1,
};

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    // MTP uses the embd input for the hidden state
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd(),
                llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT)) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    // resolve production configuration once: explicit params > legacy env > defaults
    bel_prefill_min_tokens = params.prefill_min_tokens > 0 ? params.prefill_min_tokens
                             : bel_env_int("BEL_PREFILL_MIN_TOKENS", 512);
    bel_prefill_ubatch     = params.prefill_ubatch > 0 ? params.prefill_ubatch
                             : bel_env_int("BEL_PREFILL_UBATCH", 0);
    if (bel_prefill_min_tokens < 0) bel_prefill_min_tokens = 512;
    if (bel_prefill_ubatch < 0) bel_prefill_ubatch = 0;
    if (params.cuda_graph_min_free_mib >= 0) {
        for (uint32_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto * dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
            using set_fn = void (*)(int);
            auto * reg = ggml_backend_dev_backend_reg(dev);
            if (auto * fn = reg ? (set_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_graph_min_free_mib") : nullptr) {
                fn(params.cuda_graph_min_free_mib);
            }
        }
    }

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_rs_seq = params.n_rs_seq;
    if (cparams.n_rs_seq > 0 && (!llm_arch_supports_rs_rollback(model.arch) || !hparams.causal_attn)) {
        LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model does not support recurrent partial rollback; clamping to 0\n",
                        __func__, cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }

    // delta-net rollback keeps one state and the inputs of the last ubatch; the gdn op replays the kept tokens before the new ones
    cparams.rs_replay = cparams.n_rs_seq > 0 && (
            model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP ||
            model.arch == LLM_ARCH_CLOVER_MOE ||
            // KDA
            model.arch == LLM_ARCH_KIMI_K3 || model.arch == LLM_ARCH_KIMI_K31 || model.arch == LLM_ARCH_GLM5_NEXT ||
            model.arch == LLM_ARCH_BAILINGMOE3 || model.arch == LLM_ARCH_RAON1_MINI);

    cparams.n_threads               = params.n_threads;
    cparams.n_threads_batch         = params.n_threads_batch;
    cparams.yarn_ext_factor         = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor        = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast          = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow          = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings              = params.embeddings;
    cparams.embeddings_nextn        = false;
    cparams.embeddings_nextn_masked = false;
    cparams.offload_kqv             = params.offload_kqv;
    cparams.no_perf                 = params.no_perf;

    // +1: id n_layer() taps the output of the last layer ("input" of the head)
    cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);
    cparams.embeddings_layer_inp_attn = false;
    cparams.embeddings_layer_inp_dev = false;
    cparams.embeddings_nextn_dev     = false;
    cparams.ctx_state_src            = nullptr;
    embd_layer_inp.resize(hparams.n_layer() + 1);

    cparams.ctx_type          = params.ctx_type;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.pooling_type      = params.pooling_type;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    cparams.ctx_other = nullptr;

    // TODO: more generic
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        if (params.ctx_other == nullptr) {
            // TODO: change from runtime_error to llama_exception to avoid printing error message
            throw std::runtime_error("Gemma4Assistant requires ctx_other to be set (this warning is normal during memory fitting)");
        }

        cparams.ctx_other = params.ctx_other;
    }

    if (model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH) {
        if (model.tok_embd == nullptr || model.output == nullptr) {
            if (params.ctx_other == nullptr) {
                throw std::runtime_error(model.arch_name() + " requires ctx_other to be set (this warning is normal during memory fitting)");
            }
            cparams.ctx_other = params.ctx_other;
        } else if (model.arch == LLM_ARCH_DFLASH) {
            // used to read the target's layer input device buffer
            cparams.ctx_other = params.ctx_other;
        }
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        cparams.rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    cparams.yarn_attn_factor = model.get_yarn_attn_factor(cparams);
    if (cparams.yarn_ext_factor != 0) {
        const float factor = 1.0f / cparams.rope_freq_scale;
        // ggml re-applies mscale * (1 + 0.1f * logf(1.0f / freq_scale)) when ext_factor != 0, so cancel it here
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }
    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    // the KV cache is shared with ctx_other, so follow its flash attention setting instead of resolving it here:
    // the probe disables it when the layers and the shared KV are on different devices, which breaks a quantized V cache
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        const bool flash_attn_other = cparams.ctx_other->get_cparams().flash_attn;
        if (!cparams.auto_fa && cparams.flash_attn != flash_attn_other) {
            LLAMA_LOG_WARN("%s: flash_attn = %d does not match the context the KV cache is shared with, using %d\n",
                    __func__, cparams.flash_attn, flash_attn_other);
        }
        cparams.flash_attn = flash_attn_other;
        cparams.auto_fa    = false;
    }

    cparams.fused_dsv4_hc_pre  = true;
    cparams.fused_dsv4_hc_comb = true;
    cparams.fused_dsv4_hc_post = true;
    cparams.auto_fhc           = true;

    // only the indexer models build this mask, skip the probe for the others
    cparams.fused_top_k_mask = true;
    cparams.auto_ftkm        = hparams.indexer_top_k > 0;

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    cparams.n_outputs_max = params.n_outputs_max == 0 || llama_model_has_encoder(&model) ? cparams.n_batch : params.n_outputs_max;
    cparams.n_outputs_max_per_seq = params.n_outputs_max_per_seq == 0 ?
            cparams.n_outputs_max : std::min(params.n_outputs_max_per_seq, cparams.n_outputs_max);

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    cparams.op_offload     = params.op_offload;
    cparams.kv_unified     = params.kv_unified;
    cparams.kv_quantized   = ggml_is_quantized(params.type_k) || ggml_is_quantized(params.type_v);

    // the Hy4 flash pools gather their members from a single KV stream
    if (model.arch == LLM_ARCH_HY_V4_FLASH && !cparams.kv_unified && cparams.n_seq_max > 1) {
        LLAMA_LOG_WARN("%s: %s needs a unified KV cache, the sequences share n_ctx\n", __func__, llm_arch_name(model.arch));
        cparams.kv_unified = true;
    }

    cparams.moe_cache_size      = params.moe_cache_size;
    cparams.moe_cache_cpu_share = params.moe_cache_cpu_share;

    // resolved after flash attention, see resolve_fused_ops()
    {
        cparams.fused_kv_rows = false;

        const char * LLAMA_KV_ROWS_DISABLE = getenv("LLAMA_KV_ROWS_DISABLE");
        if (!LLAMA_KV_ROWS_DISABLE) {
            cparams.auto_fkvr = cparams.kv_unified && model.arch != LLM_ARCH_NEMOCHONK;
        } else {
            LLAMA_LOG_INFO("%s: LLAMA_KV_ROWS_DISABLE set, disabling kv_rows\n", __func__);
            cparams.auto_fkvr = false;
        }
    }

    // initialized later
    cparams.pipeline_parallel = false;
    cparams.training = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }
    }

    {
        const char * LLAMA_MOE_RANDOM_ROUTING = getenv("LLAMA_MOE_RANDOM_ROUTING");
        cparams.moe_random_routing = LLAMA_MOE_RANDOM_ROUTING ? (atoi(LLAMA_MOE_RANDOM_ROUTING) != 0) : false;

        if (cparams.moe_random_routing && hparams.n_expert > 0) {
            LLAMA_LOG_WARN("%s: MoE random routing enabled - the output is not valid, use for benchmarks only\n", __func__);
        }
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max             = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx                 = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq             = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch               = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch              = %u\n",   __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: causal_attn           = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn            = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified            = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base             = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale            = %g\n",   __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: n_rs_seq              = %u\n",   __func__, cparams.n_rs_seq);
    LLAMA_LOG_INFO("%s: rs_replay             = %s\n",   __func__, cparams.rs_replay ? "true" : "false");
    LLAMA_LOG_INFO("%s: n_outputs_max         = %u\n",   __func__, cparams.n_outputs_max);
    LLAMA_LOG_INFO("%s: n_outputs_max_per_seq = %u\n",   __func__, cparams.n_outputs_max_per_seq);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_INFO("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    {
        const int64_t max_nodes = graph_max_nodes();

        // Opt-in multi-width graph cache (BEL_GRAPH_CACHE_SLOTS >= 2); default preserves 2-arena Q2.3O path.
        size_t n_cache_slots = 0;
        if (const char * env_slots = std::getenv("BEL_GRAPH_CACHE_SLOTS")) {
            const int v = std::atoi(env_slots);
            if (v >= 2 && v <= 16) {
                n_cache_slots = (size_t) v;
            }
        }

        gf_res_reserve = std::make_unique<llm_graph_result>(max_nodes);
        if (n_cache_slots >= 2) {
            multi_width_graph_cache = true;
            gf_res_cache.resize(n_cache_slots);
            gf_res_cache[0].res = std::make_unique<llm_graph_result>(max_nodes);
        } else {
            multi_width_graph_cache = false;
            gf_res_cache.resize(2);
            for (auto & slot : gf_res_cache) {
                slot.res = std::make_unique<llm_graph_result>(max_nodes);
            }
        }
    }

    if (!hparams.vocab_only) {
        // GPU backends
        for (const auto & dev : model.devices) {
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }

        // tensors of ctx_other (e.g. a shared KV cache) can be on devices that this model does not use
        if (cparams.ctx_other) {
            for (const auto & dev_other : llama_get_model(cparams.ctx_other)->devices) {
                const bool found = std::any_of(model.devices.begin(), model.devices.end(),
                        [&](const llama_device & dev) { return dev.dev == dev_other.dev; });
                if (found) {
                    continue;
                }
                ggml_backend_t backend = ggml_backend_dev_init(dev_other.dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev_other.dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        llama_memory_params params_mem = {
            /*.type_k    =*/ params.type_k,
            /*.type_v    =*/ params.type_v,
            /*.swa_full  =*/ params.swa_full,
            /*.ctx_type  =*/ cparams.ctx_type,
            /*.mem_other =*/ llama_get_memory(cparams.ctx_other),
            /*.no_alloc  =*/ model.no_alloc(),
            /*.kv_host_mib     =*/ params.kv_host_mib,
            /*.kv_hot_mib      =*/ params.kv_hot_mib,
            /*.kv_gpu_resident =*/ params.kv_gpu_resident,
        };

        memory.reset(model.create_memory(params_mem, cparams));
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                const auto & dev = model.devices[0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(dev.dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        bool pipeline_parallel =
            model.n_devices() > 1 &&
            model.n_gpu_layers() > model.hparams.n_layer_all &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            !model.has_tensor_overrides() &&
            cparams.moe_cache_size == 0; // not supported by the MoE cache

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        const char * layout = std::getenv("BEL_EXPERT_LAYOUT");
        if (model.arch == LLM_ARCH_QWEN4EXP && layout && *layout && !cparams.moe_cache_size) {
            throw std::runtime_error("BEL_EXPERT_LAYOUT requires --moe-cache-mib");
        }
        // Pack compressed BF16 weights before moe_cache pins the host victim pool.
        if (model.arch == LLM_ARCH_NEMOCHONK) {
            const char * win_env = std::getenv("BEL_NEMO_BF16_WINDOW");
            const char * dense_env = std::getenv("BEL_NEMO_BF16_DENSE");
            const bool pack_head = win_env && std::atoi(win_env) != 0;
            const bool pack_dense = dense_env && std::atoi(dense_env) != 0;
            if (pack_head || pack_dense) {
                nemo_bf16win = std::make_unique<llama_nemo_bf16win>(model, backend_ptrs, backend_buft, pack_head, pack_dense, model.no_alloc());
            }
        }

        if (cparams.moe_cache_size > 0) {
            moe_cache = std::make_unique<llama_moe_cache>(model, model.no_alloc(), backend_ptrs, backend_buft, cparams.moe_cache_size, cparams.moe_cache_cpu_share);
        }

        orig_n_batch  = cparams.n_batch;
        orig_n_ubatch = cparams.n_ubatch;
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            const auto dt = ggml_backend_dev_type(ggml_backend_get_device(backend_ptrs[i]));
            if (dt == GGML_BACKEND_DEVICE_TYPE_GPU || dt == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_ptrs[i]));
                if (auto fn = (decltype(prefill_set_plan_fn)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_prefill_stream_plan")) {
                    prefill_gpu_backend = backend_ptrs[i];
                    prefill_set_plan_fn = fn;
                    break;
                }
            }
        }

        const size_t gov_reserve = params.cuda_graph_min_free_mib > 0
            ? (size_t(params.cuda_graph_min_free_mib) << 20)
            : (size_t(std::max(64, bel_env_int("BEL_MEM_RESERVE_MIB", 256))) << 20);
        const uint32_t kv_step = (uint32_t) std::max(256, bel_env_int("BEL_QSA_KV_STEP_CELLS", 8192));
        mem_governor.init(gov_reserve, kv_step);

        if ((mem_governor.is_enabled() || (moe_cache && moe_cache->has_split_banks()) ||
                bel_env_int("BEL_AUTO_PREFILL_PROBE", 0) != 0) &&
                !model.no_alloc() && model.hparams.n_expert > 0 && cparams.causal_attn &&
                !cparams.training && memory && cparams.n_ubatch > 64) {
            size_t gpu_idx = SIZE_MAX;
            for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                if (backend_ptrs[i] == prefill_gpu_backend ||
                    (!prefill_gpu_backend && ggml_backend_dev_type(ggml_backend_get_device(backend_ptrs[i])) == GGML_BACKEND_DEVICE_TYPE_GPU)) {
                    gpu_idx = i;
                    break;
                }
            }
            if (gpu_idx != SIZE_MAX) {
                const uint32_t saved_ub = orig_n_ubatch;
                const uint32_t bank_cap = moe_cache ? moe_cache->max_safe_prefill_ubatch() : UINT32_MAX;
                std::vector<uint32_t> candidates;
                auto add_cand = [&](uint32_t u) {
                    if (u > 0 && u <= saved_ub && u <= cparams.n_ctx && u <= bank_cap &&
                            std::find(candidates.begin(), candidates.end(), u) == candidates.end()) {
                        candidates.push_back(u);
                    }
                };
                add_cand(saved_ub);
                for (uint32_t u : { 1024u, 512u, 256u, 128u, 64u }) {
                    add_cand(u);
                }
                if (candidates.empty()) {
                    candidates.push_back(std::max<uint32_t>(1u, std::min(saved_ub, bank_cap)));
                }
                const uint32_t fallback_ub = candidates.back();
                const uint32_t chosen_ub = probe_safe_prefill_ubatch(gpu_idx, candidates, fallback_ub, mem_governor.safety_reserve());
                cparams.n_ubatch = chosen_ub;
                orig_n_ubatch    = chosen_ub;
                if (cparams.n_batch < chosen_ub) {
                    cparams.n_batch = chosen_ub;
                }
                invalidate_graph_cache(true);
                sched.reset();
                sched_params_cur = {};
                if (chosen_ub != saved_ub) {
                    LLAMA_LOG_INFO("%s: auto-tuned initial prefill ubatch %u -> %u (n_ctx=%u, reserve=%.1f MiB)\n",
                            __func__, saved_ub, chosen_ub, cparams.n_ctx, mem_governor.safety_reserve() / 1048576.0);
                } else {
                    LLAMA_LOG_INFO("%s: initial prefill ubatch probe kept %u (n_ctx=%u)\n",
                            __func__, chosen_ub, cparams.n_ctx);
                }
            }
        }

        sched_reserve();

        if (mem_governor.is_enabled() || (moe_cache && moe_cache->has_split_banks())) {
            size_t gpu_idx = SIZE_MAX;
            for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                const auto dt = ggml_backend_dev_type(ggml_backend_get_device(backend_ptrs[i]));
                if (dt == GGML_BACKEND_DEVICE_TYPE_GPU || dt == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                    gpu_idx = i;
                    break;
                }
            }
            if (gpu_idx != SIZE_MAX) {
                ggml_backend_dev_t gdev = ggml_backend_get_device(backend_ptrs[gpu_idx]);
                const size_t sched_sz = model.no_alloc() ? 0 : ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[gpu_idx]);
                mem_governor.log_ledger(mem_governor.snapshot(model, memory.get(), moe_cache.get(), gdev, sched_sz, "init"));
            }
        }

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }
}

llama_context::~llama_context() {
    // wait for any pending asynchronous copies into the output buffers before they are freed
    synchronize();
    if (bel_op_prof_level() > 0) {
        bel_op_prof_dump(this);
    }
    if (bel_q4_trace_enabled() && model.arch == LLM_ARCH_QWEN4EXP) {
        bel_q4_trace_close();
    }
    if ((bel_nemo_trace_enabled() || bel_nemo_node_prof_enabled()) && model.arch == LLM_ARCH_NEMOCHONK) {
        bel_nemo_trace_close();
    }

    // when training, ggml_opt allocates extra buffers through the scheduler, so the sizes no longer match the expectation
    if (!model.no_alloc() && !opt_ctx) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);
}

void llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    const char * func = __func__;
    auto resolve = [&](const llm_fused_op_probe & probe, bool & enabled) {
        if (!enabled) {
            return;
        }

        const uint32_t n_tokens_probe = probe.n_tokens_per_seq*n_seqs;

        auto * gf = graph_reserve(n_tokens_probe, n_seqs, n_tokens_probe, mctx, true);
        if (!gf) {
            throw std::runtime_error(std::string("failed to reserve graph for ") + probe.name + " check");
        }

        bool device_mismatch = false;
        for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
            if (node.op != probe.op) {
                continue;
            }

            GGML_ASSERT(node.il >= 0);

            ggml_backend_t backend_fused = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
            ggml_backend_dev_t device_fused = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

            // TODO: make this descriptor-specific; model.dev_layer() preserves the current behavior,
            // but is still wrong for cases like --no-kv-offload.
            ggml_backend_dev_t device_layer = model.dev_layer(node.il);

            if (device_fused != device_layer) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but %s "
                        "is assigned to device %s (usually due to missing support)\n",
                        func, node.il,
                        device_layer ? ggml_backend_dev_name(device_layer) : "none",
                        probe.name,
                        device_fused ? ggml_backend_dev_name(device_fused) : "none");
                device_mismatch = true;
                break;
            }
        }

        if (device_mismatch) {
            enabled = false;
            LLAMA_LOG_WARN("%s: %s not supported, set to disabled\n", func, probe.name);
        } else {
            enabled = true;
            LLAMA_LOG_INFO("%s: %s enabled\n", func, probe.name);
        }
    };

    if (cparams.auto_fa) {
        resolve(llm_fused_op_flash_attn_probe, cparams.flash_attn);
        cparams.auto_fa = false;
    }

    // the fallback attends to the whole unified cache with a dense mask
    if (cparams.auto_fkvr) {
        cparams.fused_kv_rows = cparams.flash_attn;
        resolve(llm_fused_op_flash_attn_kv_rows_probe, cparams.fused_kv_rows);
        cparams.auto_fkvr = false;
    }

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", func);
        resolve(llm_fused_op_dsv4_hc_pre_probe,  cparams.fused_dsv4_hc_pre);
        resolve(llm_fused_op_dsv4_hc_comb_probe, cparams.fused_dsv4_hc_comb);
        resolve(llm_fused_op_dsv4_hc_post_probe, cparams.fused_dsv4_hc_post);
        cparams.auto_fhc = false;
    }

    if (cparams.auto_ftkm) {
        LLAMA_LOG_INFO("%s: resolving fused top-k mask support:\n", func);
        resolve(llm_fused_op_top_k_mask_probe, cparams.fused_top_k_mask);
        cparams.auto_ftkm = false;
    }
}

static int llama_graph_n_input_tensors(ggml_cgraph * gf) {
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> users;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            users[node].push_back(node);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * src = node->src[j];
            if (!src) {
                break;
            }
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                users[src].push_back(node);
            }
        }
    }

    for (const auto & [tensor, nodes] : users) {
        GGML_ASSERT(tensor->op == GGML_OP_NONE);
        for (const ggml_tensor * node : nodes) {
            LLAMA_LOG_DEBUG("%s: input tensor '%32s' [%s, ne = { %5" PRId64 ", %5" PRId64 ", %5" PRId64 ", %5" PRId64 " }] is used by node '%s' (%s)\n",
                    __func__, tensor->name, ggml_type_name(tensor->type),
                    tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                    node->name, ggml_op_name(node->op));
        }
    }

    return (int) users.size();
}

void llama_context::sched_new(const sched_params & params) {
    // reusing the scheduler avoids reallocating its buffers (incl. the compute buffers)
    if (sched && params.can_reuse(sched_params_cur)) {
        LLAMA_LOG_DEBUG("%s: reusing scheduler: max_nodes = %zu (current max_nodes = %zu)\n",
                __func__, params.max_nodes, sched_params_cur.max_nodes);
        return;
    }

    invalidate_graph_cache(true);

    sched.reset(ggml_backend_sched_new(
            backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload));

    ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
    ggml_backend_sched_set_prefix_callback(sched.get(), sched_copy_prefix);
    ggml_backend_sched_set_realloc_callback(sched.get(), sched_graph_realloc, this);

    sched_params_cur = params;
}

// Release the large prefill graph, but retain KV, layer taps and sampler state.
void llama_internal_glimmer_reserve(llama_context * ctx, uint32_t rows) {
    GGML_ASSERT(ctx->model.arch == LLM_ARCH_MUSE_GLIMMER && rows >= 16 && rows <= ctx->cparams.n_batch);
    if (ctx->cparams.n_ubatch == rows) return;
    ctx->synchronize();
    ctx->invalidate_graph_cache(true);
    ctx->sched.reset();
    ctx->sched_params_cur = {};
    ctx->cparams.n_ubatch = rows;
    ctx->sched_need_reserve = true;
    ctx->sched_reserve();
}

void llama_internal_ctx_invalidate_scheduler(llama_context * ctx) {
    ctx->synchronize();
    ctx->invalidate_graph_cache(true);
    ctx->sched.reset();
    ctx->sched_need_reserve = true;
}

void llama_context::sched_reserve() {
    if (!sched_need_reserve) {
        return;
    }

    sched_need_reserve = false;

    LLAMA_LOG_INFO("%s: reserving ...\n", __func__);

    synchronize();

    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_seqs = cparams.n_seq_max;
    const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

    const size_t max_nodes = this->graph_max_nodes();

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    invalidate_graph_cache(false, true);

    gf_res_reserve->set_max_nodes(max_nodes);
    gf_res_reserve->reset();

    sched_new({
        /*.max_nodes  =*/ max_nodes,
        /*.parallel   =*/ cparams.pipeline_parallel,
        /*.op_offload =*/ cparams.op_offload,
    });

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);

    resolve_fused_ops(mctx.get(), n_seqs);

    // reserve worst-case graph
    int n_splits_pp        = -1;
    int n_nodes_pp         = -1;
    int n_inputs_pp        = -1;
    int n_input_tensors_pp = -1;

    int n_splits_tg        = -1;
    int n_nodes_tg         = -1;
    int n_inputs_tg        = -1;
    int n_input_tensors_tg = -1;

    const uint32_t n_outputs_pp = std::min(n_tokens, cparams.n_outputs_max);

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(),
                model.no_alloc(), model.no_alloc() ? backend_buf_exp_size.data() : nullptr);
        if (!gf) {
            if (cparams.pipeline_parallel) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                cparams.pipeline_parallel = false;
                sched_new({
                    /*.max_nodes  =*/ max_nodes,
                    /*.parallel   =*/ false,
                    /*.op_offload =*/ cparams.op_offload,
                });
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get());
            }
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }

        n_splits_pp        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp         = ggml_graph_n_nodes(gf);
        n_inputs_pp        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_pp = this->n_input_tensors;

        graph_has_logits = get_gf_res_reserve()->get_logits() != nullptr;
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    if (cparams.training) {
        // no tg graph for training
        n_splits_tg = n_splits_pp;
        n_nodes_tg  = n_nodes_pp;
    } else {
        auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), model.no_alloc());
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }

        n_splits_tg        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_tg         = ggml_graph_n_nodes(gf);
        n_inputs_tg        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_tg = this->n_input_tensors;
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: the worst case graph is not always reached for `n_seqs > 1`
        //       need to implement a more robust mechanism that tries a few different inputs and analyzes the results
        ggml_cgraph * gf = nullptr;
        switch (model.arch) {
            case LLM_ARCH_KIMI_LINEAR:
            case LLM_ARCH_MINIMAX_01:
                // [TAG_RESERVE_DIAG_DECAY]
                // the `inp_diag_decay` tensor size scales with `n_seq_tokens^2` which
                // makes `n_seqs == 1` use more memory for the compute graph compared to `n_seqs > 1`
                gf = graph_reserve(n_tokens, 1,      n_outputs_pp, mctx.get(), model.no_alloc());
                break;
            default:
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), model.no_alloc());
        };

        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.no_alloc()) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }

    {
        const bool diff = n_nodes_pp != n_nodes_tg || n_splits_pp != n_splits_tg ||
                          n_inputs_pp != n_inputs_tg || n_input_tensors_pp != n_input_tensors_tg;

        const auto val = [diff](int v_pp, int v_tg) -> std::string {
            return diff ? format("%d / %d", v_pp, v_tg) : format("%d", v_pp);
        };

        LLAMA_LOG_INFO("%s: graph%s: nodes = %s, splits = %s, input objects = %s, input tensors = %s\n",
                __func__,
                diff ? format(" (pp bs=%d, tg bs=%d)", n_tokens, n_seqs).c_str() : "",
                val(n_nodes_pp, n_nodes_tg).c_str(),
                val(n_splits_pp, n_splits_tg).c_str(),
                val(n_inputs_pp, n_inputs_tg).c_str(),
                val(n_input_tensors_pp, n_input_tensors_tg).c_str());
    }

    const int64_t t_end_us = ggml_time_us();

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));
}

void llama_context::synchronize() {
    if (!active_sched()) {
        return;
    }

    ggml_backend_sched_synchronize(active_sched());
    sched_async_pending = false;

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    if (!memory) {
        return false;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        // reset cached graph plans so stale memory offsets cannot be reused after memory updates
        invalidate_graph_cache(false);

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        const auto mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = cparams.n_seq_max;
        const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

        const uint32_t n_outputs_max = std::min(n_tokens, cparams.n_outputs_max);

        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_max, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }
    }

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

float * llama_context::get_logits() {
    output_reorder();

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        return logits.data + j*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

float * llama_context::get_embeddings_span(int32_t span) {
    auto it = embd_span.find(span);
    if (it == embd_span.end()) {
        return nullptr;
    }

    return it->second.data();
}

void llama_context::output_embd_spans(const llama_ubatch & ubatch, ggml_tensor * t_embd_span) {
    ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(active_sched(), t_embd_span);
    GGML_ASSERT(backend_embd != nullptr);

    const auto spans = llama_ubatch_get_spans(ubatch);
    GGML_ASSERT((int64_t) spans.size() <= t_embd_span->ne[1]);

    const size_t n_row = t_embd_span->ne[0];
    for (size_t s = 0; s < spans.size(); ++s) {
        auto & out = embd_span[spans[s].id];
        out.resize(n_row);
        ggml_backend_tensor_get_async(backend_embd, t_embd_span, out.data(), s*n_row*sizeof(float), n_row*sizeof(float));
    }
}

float * llama_context::get_embeddings_nextn() {
    output_reorder();

    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    output_reorder();

    try {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        const uint32_t n_embd = model.hparams.n_embd_out();

        if (!cparams.embeddings_nextn_masked) {
            // unmasked: nextn rows are stored densely, indexed by raw token position.
            if (i < 0 || (size_t)(i + 1) * n_embd > embd_nextn.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd));
            }
            return embd_nextn.data + (size_t) i * n_embd;
        }

        const int64_t j = output_resolve_row(i);
        return embd_nextn.data + j*n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    output_reorder();

    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());

    return embd_layer_inp[lid].data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the toggle changes the graph shape (pooled: logits only; pooling NONE: the reserve graph outputs all tokens,
    // which crashed ggml_gallocr on the first /completion), so re-reserve on every toggle
    if (cparams.embeddings != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings = value;
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    if (cparams.embeddings_nextn != value || cparams.embeddings_nextn_masked != masked) {
        // these flags change the graph shape
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;

    // the device rows are batch rows of the unmasked extraction
    if (cparams.embeddings_nextn_dev && (!value || masked)) {
        cparams.embeddings_nextn_dev = false;
        h_nextn_dev_alloc();
    }
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid <= model.hparams.n_layer());

    cparams.embeddings_layer_inp[lid] = enable;

    // note: without this reserve, the draft acceptance drops to zero. not sure why - this is unexpected
    sched_need_reserve = true;

    if (cparams.embeddings_layer_inp_dev) {
        layer_inp_dev_alloc();
    }
}

void llama_context::set_embeddings_layer_inp_attn(bool value) {
    if (model.arch == LLM_ARCH_QWEN4EXP && cparams.embeddings_layer_inp_attn != value) {
        cparams.embeddings_layer_inp_attn = value;
        sched_need_reserve = true;
    }
}

void llama_context::set_embeddings_layer_inp_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.embeddings_layer_inp_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_layer_inp_dev = value;

    layer_inp_dev_alloc();
}

bool llama_context::supports_embd_row() const {
    // the DFlash/DSpark decoder graphs read the device buffer
    if (model.arch != LLM_ARCH_DFLASH) {
        return false;
    }

    const ggml_tensor * src = cparams.ctx_other ? cparams.ctx_other->get_layer_inp_dev() : nullptr;
    if (src == nullptr) {
        return false;
    }

    // one of our backends must be able to read the buffer, e.g. not a draft on another GPU than the target output
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

ggml_backend_t llama_context::backend_from_dev(ggml_backend_dev_t dev) const {
    for (const auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == dev) {
            return backend.get();
        }
    }
    return nullptr;
}

void llama_context::layer_inp_dev_alloc() {
    synchronize();

    layer_inp_dev     = nullptr;
    layer_inp_dev_dev = nullptr;
    layer_inp_backend = nullptr;
    buf_layer_inp_dev.reset();
    ctx_layer_inp_dev.reset();

    if (!cparams.embeddings_layer_inp_dev) {
        return;
    }

    int64_t n_layer_inp = 0;
    for (bool enabled : cparams.embeddings_layer_inp) {
        n_layer_inp += enabled ? 1 : 0;
    }
    if (n_layer_inp == 0) {
        return;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    // Rows index the whole target batch. Keep the capture buffer stable across phase changes for draft graphs.
    uint32_t n_rows = cparams.n_batch;
    if (cparams.causal_attn && !cparams.training && !model.no_alloc() && model.hparams.n_expert > 0 &&
            model.split_mode() != LLAMA_SPLIT_MODE_TENSOR &&
            (prefill_gpu_backend || std::any_of(backend_ptrs.begin(), backend_ptrs.end(), [](ggml_backend_t backend) {
                return ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_GPU;
            }))) {
        const int ub_cfg = bel_prefill_ubatch;
        const uint32_t max_ubatch = std::max<int>(ub_cfg, BEL_PREFILL_UBATCH_MAX_DEFAULT);
        n_rows = std::max(n_rows, std::min(max_ubatch, cparams.n_ctx));
    }

    layer_inp_dev_dev = model.dev_output();
    auto * buft = layer_inp_dev_dev ? ggml_backend_dev_buffer_type(layer_inp_dev_dev) : ggml_backend_cpu_buffer_type();

    auto allocate = [&](uint32_t rows) {
        ctx_layer_inp_dev.reset(ggml_init(params));
        layer_inp_dev = ggml_new_tensor_2d(ctx_layer_inp_dev.get(), GGML_TYPE_F32, n_layer_inp*model.hparams.n_embd, rows);
        ggml_set_name(layer_inp_dev, "layer_inp_dev");
        buf_layer_inp_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_layer_inp_dev.get(), buft));
    };

    allocate(n_rows);
    if (!buf_layer_inp_dev && n_rows > cparams.n_batch) {
        LLAMA_LOG_WARN("%s: limiting device feature capture to %u rows\n", __func__, cparams.n_batch);
        allocate(cparams.n_batch);
    }
    if (!buf_layer_inp_dev) {
        // e.g. a large n_batch that does not fit next to the model, keep the host copies
        LLAMA_LOG_WARN("%s: failed to allocate the layer input device buffer, using host copies\n", __func__);
        cparams.embeddings_layer_inp_dev = false;
        layer_inp_dev     = nullptr;
        layer_inp_dev_dev = nullptr;
        ctx_layer_inp_dev.reset();
        return;
    }

    LLAMA_LOG_INFO("%s: %10s layer input buffer size = %8.2f MiB (%d layers)\n", __func__,
            ggml_backend_buffer_name(buf_layer_inp_dev.get()), ggml_backend_buffer_get_size(buf_layer_inp_dev.get())/1024.0/1024.0, (int) n_layer_inp);

    layer_inp_backend = layer_inp_dev_dev ? backend_from_dev(layer_inp_dev_dev) : nullptr;
    if (layer_inp_backend && !ev_layer_inp_written) {
        ev_layer_inp_written.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read_recorded = false;
    }
}

bool llama_context::h_nextn_dev_alloc() {
    synchronize();

    auto reset = [&]() {
        h_nextn_dev     = nullptr;
        h_nextn_dev_dev = nullptr;
        h_nextn_backend = nullptr;
        buf_h_nextn_dev.reset();
        ctx_h_nextn_dev.reset();
        ev_h_nextn_written_recorded = false;
        ev_h_nextn_read_recorded    = false;
    };

    // __func__ inside the lambda would be "operator()"
    const char * func = __func__;
    auto fail = [&](const char * why) {
        LLAMA_LOG_WARN("%s: %s, extracting the h_nextn rows to host memory\n", func, why);
        cparams.embeddings_nextn_dev = false;
        reset();
        return false;
    };

    reset();

    if (!cparams.embeddings_nextn_dev) {
        return true;
    }

    h_nextn_dev_dev = model.dev_output();
    h_nextn_backend = h_nextn_dev_dev ? backend_from_dev(h_nextn_dev_dev) : nullptr;
    if (h_nextn_backend == nullptr) {
        return fail("no device backend for the model output");
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_h_nextn_dev.reset(ggml_init(params));

    h_nextn_dev = ggml_new_tensor_2d(ctx_h_nextn_dev.get(), GGML_TYPE_F32, model.hparams.n_embd_out(), cparams.n_batch + cparams.n_seq_max);
    ggml_set_name(h_nextn_dev, "h_nextn_dev");

    buf_h_nextn_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_h_nextn_dev.get(), ggml_backend_dev_buffer_type(h_nextn_dev_dev)));
    if (!buf_h_nextn_dev) {
        return fail("failed to allocate the h_nextn device buffer");
    }

    if (!ev_h_nextn_written) {
        ev_h_nextn_written.reset(ggml_backend_event_new(h_nextn_dev_dev));
        ev_h_nextn_read.reset(ggml_backend_event_new(h_nextn_dev_dev));
    }
    if (!ev_h_nextn_written || !ev_h_nextn_read) {
        return fail("the device has no events");
    }

    LLAMA_LOG_INFO("%s: %10s h_nextn buffer size = %8.2f MiB\n", __func__,
            ggml_backend_buffer_name(buf_h_nextn_dev.get()), ggml_backend_buffer_get_size(buf_h_nextn_dev.get())/1024.0/1024.0);

    return true;
}

bool llama_context::set_embeddings_nextn_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the device rows are batch rows, so the extraction must not be masked
    if (value && (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked)) {
        return false;
    }

    if (cparams.embeddings_nextn_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn_dev = value;

    return h_nextn_dev_alloc() && cparams.embeddings_nextn_dev == value;
}

bool llama_context::get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    if (ev_h_nextn_written_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_written.get());
    } else {
        synchronize();
    }
    ggml_backend_tensor_get(h_nextn_dev, out, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    // a reader may still read these rows
    if (ev_h_nextn_read_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_read.get());
    }
    ggml_backend_tensor_set(h_nextn_dev, data, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_ctx_state_src(llama_context * ctx_src) {
    if (cparams.ctx_state_src != ctx_src) {
        sched_need_reserve = true;
    }
    cparams.ctx_state_src = ctx_src;
    return supports_state_row();
}

bool llama_context::supports_state_row() const {
    // the MTP graphs read the rows, see llm_graph_context::build_inp_embd_state()
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        return false;
    }

    // the rows replace the host state rows, so they must have the width the graph takes for those
    const ggml_tensor * src = cparams.ctx_state_src ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr;
    if (src == nullptr || src->ne[0] != (int64_t) llama_batch_ext_select_n_embd_state(cparams.ctx_type, model.hparams)) {
        return false;
    }

    // one of our backends must be able to read the buffer
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    cparams.nextn_layer_offset = offset;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // no scheduler reserve needed because graph shapes must not depend on causal_attn, a flip only rebuilds the graph

    cparams.causal_attn = value;
}

bool llama_context::get_causal_attn() const {
    return cparams.causal_attn;
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    if (sampler && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        static bool warned = false;
        if (!warned) {
            LLAMA_LOG_WARN("%s: backend sampling not supported with SPLIT_MODE_TENSOR; using CPU\n", __func__);
            warned = true;
        }
        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }
        sampling.samplers.erase(seq_id);
        return false;
    }

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        sampler->iface->backend_init(sampler, buft, cparams.n_outputs_max_per_seq);

        sampling.samplers[seq_id] = sampler;

        sched_need_reserve = true;

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }

        sampling.samplers.erase(seq_id);

        return false;
    }

    sampling.samplers.erase(seq_id);

    sched_need_reserve = true;

    return true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    sched_need_reserve = true;

    return res;
}

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret, bool verify) {
    if (mctx && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }

    const bool use_multi = multi_width_graph_cache && !graph_reuse_disable && !cparams.pipeline_parallel && !opt_ctx;
    llm_graph_result * res = nullptr;

    if (!use_multi) {
        gf_cache_slot * slot = &gf_res_cache[n_outputs > 0];
        res = slot->res.get();
        const auto gparams = graph_params(res, ubatch, mctx, gtype, verify);

        if (!graph_reuse_disable && gf_res_cache_active == slot && res->can_reuse(gparams)) {
            n_reused++;
        } else {
            if (sched_async_pending) {
                synchronize();
            }
            gf_res_cache_active = slot;
            if (!build_and_alloc_graph(slot, sched.get(), ubatch, gtype, mctx, verify, ret)) {
                gf_res_cache_active = nullptr;
                return nullptr;
            }
        }
    } else {
        const size_t max_slots = gf_res_cache.size();
        const uint64_t cur_gen = ggml_backend_sched_get_alloc_generation(sched.get());
        const auto probe_params = graph_params(nullptr, ubatch, mctx, gtype, verify);

        gf_cache_slot * prev_active = gf_res_cache_active;
        gf_cache_slot * slot = find_gf_cache_slot(probe_params, max_slots, cur_gen);

        if (slot) {
            if (sched_async_pending && prev_active != slot) {
                synchronize();
            }
            gf_res_cache_active = slot;
            slot->last_use = ++gf_res_cache_tick;
            res = slot->res.get();
            n_reused++;
        } else {
            if (sched_async_pending) {
                synchronize();
            }
            slot = pick_gf_cache_slot(probe_params, max_slots, cur_gen);
            const uint32_t max_nodes = this->graph_max_nodes();
            if (!slot->res) {
                slot->res = std::make_unique<llm_graph_result>(max_nodes);
            } else {
                slot->res->set_max_nodes(max_nodes);
            }
            if (!slot->sched) {
                slot->sched.reset(ggml_backend_sched_new_shared(sched.get(), max_nodes));
                ggml_backend_sched_set_copy_callback(slot->sched.get(), sched_copy_experts, this);
                ggml_backend_sched_set_prefix_callback(slot->sched.get(), sched_copy_prefix);
                ggml_backend_sched_set_realloc_callback(slot->sched.get(), sched_graph_realloc, this);
            }

            gf_res_cache_active = slot;
            if (!build_and_alloc_graph(slot, slot->sched.get(), ubatch, gtype, mctx, verify, ret)) {
                gf_res_cache_active = nullptr;
                return nullptr;
            }

            res = slot->res.get();
            slot->alloc_gen = ggml_backend_sched_get_alloc_generation(slot->sched.get());
            slot->last_use  = ++gf_res_cache_tick;
        }
    }
    ggml_cgraph * gf = res->get_gf();

    // set the input data for the input tensors
    {
        //const auto t_start_us = ggml_time_us();

        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        res->set_inputs(&ubatch);

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
    }

    const bool q4_trace = bel_q4_trace_enabled() && model.arch == LLM_ARCH_QWEN4EXP;
    if (q4_trace) {
        bel_q4_trace_begin(cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP, ubatch);
    }
    const bool nemo_trace = (bel_nemo_trace_enabled() || bel_nemo_node_prof_enabled()) && model.arch == LLM_ARCH_NEMOCHONK;
    if (nemo_trace) {
        bel_nemo_trace_begin(model, ubatch);
    }
    const int prof_level = bel_op_prof_level();
    if (prof_level > 0) {
        bel_op_prof_begin(this, cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP, ubatch.n_tokens);
    }
    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);
    if (prof_level > 0) {
        if (prof_level == 1) {
            synchronize();
        }
        bel_op_prof_end(this);
    }
    if (q4_trace) {
        bel_q4_trace_end(status);
    }
    if (nemo_trace) {
        bel_nemo_trace_end(status);
    }
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        ret = status;
        return nullptr;
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

int llama_context::encode(const llama_batch_ext & batch_inp) {
    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != hparams.n_embd_inp_enc()) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the encoder input %u\n",
                __func__, batch_inp.n_embd, hparams.n_embd_inp_enc());
        return -1;
    }

    if (!batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0) {
        LLAMA_LOG_ERROR("%s: embd row batches are not supported by encode\n", __func__);
        return -1;
    }

    // eagle3/DFlash: features as encoder input, and non-draft paths fall back to model's input dim
    const int64_t n_vocab = model.vocab.n_tokens();

    // note: during encode, we skip position continuity checks and output all tokens
    //       a decoder without memory (see decode()) outputs the marked tokens, unless it extracts embeddings
    if (!balloc->init(batch_inp, model.vocab, memory || cparams.embeddings)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    if (llm_graph_pools_spans(cparams) && balloc->get_n_spans() > LLAMA_MAX_POOL_SPANS) {
        LLAMA_LOG_ERROR("%s: too many spans to pool, n_spans = %u > %d\n", __func__, balloc->get_n_spans(), LLAMA_MAX_POOL_SPANS);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    if (n_tokens > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: the encoder reads the batch in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens, cparams.n_ubatch);
        return -1;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty() || !embd_span.empty()) {
        synchronize();
    }
    embd_seq.clear();
    embd_span.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    sched_reserve();

    n_queued_tokens += n_tokens;

    const uint32_t n_outputs_all = balloc->get_n_outputs();

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_outputs_all);
        return -2;
    };

    const auto & out_ids = balloc->get_out_ids();
    for (uint32_t i = 0; i < n_outputs_all; ++i) {
        output_ids[out_ids[i]] = i;
    }

    n_outputs = n_outputs_all;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    auto * t_embd_span = ubatch.span ? res->get_embd_span() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(active_sched(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_outputs*n_vocab*sizeof(float));
    }

    // extract embeddings
    if (embd.data && t_embd_span) {
        output_embd_spans(ubatch, t_embd_span);
    } else if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(active_sched(), t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_outputs*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_outputs*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // extract nextn embeddings (hidden state before the final output norm)
    if (embd_nextn.data && t_h_nextn && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(active_sched(), t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd = hparams.n_embd_out();
        GGML_ASSERT(n_outputs*n_embd <= (int64_t) embd_nextn.size);
        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data, 0, n_outputs*n_embd*sizeof(float));
    }

    // TODO: hacky solution
    if (model.arch == LLM_ARCH_T5 && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

template<typename T>
static void copy_tensor_async_rows(
    const std::vector<ggml_tensor *> & tensors,
    const buffer_view<T> & dst,
    size_t stride,
    uint32_t row_offset,
    ggml_backend_sched_t sched,
    std::vector<uint32_t> * counts = nullptr) {
    if (!dst.has_data()) {
        return;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * tensor = tensors[i];
        if (tensor == nullptr) {
            continue;
        }

        const uint32_t row = row_offset + i;
        const size_t n_elements = ggml_nelements(tensor);
        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampling tensor must be contiguous for async copy");
        GGML_ASSERT(n_elements <= stride);
        GGML_ASSERT((size_t) row * stride + n_elements <= dst.size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        T * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        if (counts) {
            GGML_ASSERT(row < counts->size());
            (*counts)[row] = n_elements;
        }
    }
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end()) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

int llama_context::decode(const llama_batch_ext & batch_inp, bool verify, llama_solo_layout solo) {
    if (solo.depth) {
        if (!llama_solo_layout::valid(solo.depth) || model.arch != LLM_ARCH_MUSE_GLIMMER ||
            !solo.adapter || solo.adapter->model != &model || !loras->empty() ||
            !cparams.causal_attn || n_seq_max() != 1 || batch_inp.n_pos_per_embd != 1 ||
            batch_inp.tokens.size() != size_t(solo.rows()) || batch_inp.tokens.size() > cparams.n_ubatch ||
            batch_inp.tokens.size() > cparams.n_batch || batch_inp.tokens.size() > cparams.n_outputs_max ||
            !sampling.samplers.empty()) {
            return -1;
        }
        const int64_t base = batch_inp.tokens.front().pos[0];
        if (base < 0 || base + solo.rows() > n_ctx_seq()) {
            return -1;
        }
        for (int i = 0; i < solo.rows(); ++i) {
            const auto & t = batch_inp.tokens[i];
            if (t.pos[0] != base+i || !t.output || t.seq_ids.size() != 1 || !t.seq_ids.count(0) ||
                t.has_embd || t.has_state || t.embd_row >= 0 || t.state_row >= 0 || t.span || t.attn_scope || t.id == LLAMA_TOKEN_NULL) {
                return -1;
            }
        }
    }
    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != batch_inp.n_embd_inp) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the decoder input %zu\n",
                __func__, batch_inp.n_embd, batch_inp.n_embd_inp);
        return -1;
    }

    const bool has_embd_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0;
    if (has_embd_row && !supports_embd_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read embd rows (needs a DFlash/DSpark decoder and a layer input device buffer in ctx_other)\n", __func__);
        return -1;
    }

    const bool has_state_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].state_row >= 0;
    if (has_state_row && !supports_state_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read state rows (needs an MTP context and an h_nextn device buffer in ctx_state_src)\n", __func__);
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    // non-causal attention needs the whole sequence in one ubatch
    const bool embd_all     = output_all || !cparams.causal_attn;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // TODO: avoid this workaround in the future
    // embedding contexts output every token even when no token is explicitly marked as output
    if (has_samplers) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (const auto & tok : batch_inp.tokens) {
            if (!output_all && !tok.output) {
                continue;
            }

            for (auto seq_id : tok.seq_ids) {
                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    continue;
                }

                seq_output_count[seq_id]++;
                auto sampler = sampling.samplers.find(seq_id);
                if (sampler != sampling.samplers.end() &&
                        seq_output_count[seq_id] > (int32_t) cparams.n_outputs_max_per_seq) {
                    LLAMA_LOG_ERROR("%s: backend sampling supports at most %u outputs per sequence "
                            "(seq_id %d had %d)\n", __func__, cparams.n_outputs_max_per_seq,
                            seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    if (!balloc->init(batch_inp, vocab, output_all)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    if (prefill_phase_active && n_tokens_all == 1) {
        exit_prefill_phase();
    } else if (!prefill_phase_active && n_tokens_all >= (uint32_t) bel_prefill_min_tokens) {
        enter_prefill_phase((int32_t) n_tokens_all);
    }

    governor_ensure_batch(n_tokens_all);

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    GGML_ASSERT(n_tokens_all <= cparams.n_batch);
    GGML_ASSERT(!layer_inp_dev || n_tokens_all <= layer_inp_dev->ne[1]);

    if (llm_graph_pools_spans(cparams) && balloc->get_n_spans() > LLAMA_MAX_POOL_SPANS) {
        LLAMA_LOG_ERROR("%s: too many spans to pool, n_spans = %u > %d\n", __func__, balloc->get_n_spans(), LLAMA_MAX_POOL_SPANS);
        return -1;
    }

    // a span cannot be split over two ubatches
    if (output_all && balloc->has_spans() && n_tokens_all > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: a batch with spans is read in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens_all, cparams.n_ubatch);
        return -1;
    }

    GGML_ASSERT((cparams.causal_attn || cparams.n_ubatch >= n_tokens_all) && "non-causal attention requires n_ubatch >= n_tokens");

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty() || !embd_span.empty()) {
        synchronize();
    }
    embd_seq.clear();
    embd_span.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    output_swaps.clear();
    embd_batch_idxs.clear();

    sched_reserve();

    bool did_optimize = false;

    // handle any pending shifts/copies
    memory_update(false);

    llama_memory_context_ptr mctx;

    while (true) {
        mctx = memory->init_batch(*balloc, cparams.n_ubatch, embd_all);
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (!did_optimize) {
                        did_optimize = true;

                        if (memory_update(true)) {
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                            continue;
                        }
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
        return -2;
    };

    // start a new sampling transaction for this logical batch
    for (const auto & entry : sampling.samplers) {
        llama_sampler_backend_begin(entry.second);
    }

    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;

    // ordering for the layer input device buffer
    llama_context * inject_src     = has_embd_row ? cparams.ctx_other : nullptr;
    ggml_backend_t  inject_backend = nullptr;
    if (inject_src) {
        inject_backend = inject_src->ev_layer_inp_written ? backend_from_dev(inject_src->layer_inp_dev_dev) : nullptr;
        if (inject_backend) {
            // wait on the host: a device-side wait would stall our queue for the whole target batch,
            // which trips the Metal command buffer timeout on long prompts
            ggml_backend_event_synchronize(inject_src->ev_layer_inp_written.get());
        } else {
            inject_src->synchronize();
        }
    }
    if (layer_inp_dev && ev_layer_inp_read && ev_layer_inp_read_recorded) {
        // do not overwrite rows the reader has not consumed yet
        ggml_backend_event_wait(layer_inp_backend, ev_layer_inp_read.get());
    }

    // ordering for the h_nextn device buffer, as for the layer input buffer
    llama_context * state_src     = has_state_row ? cparams.ctx_state_src : nullptr;
    ggml_backend_t  state_backend = nullptr;
    if (state_src) {
        state_backend = backend_from_dev(state_src->h_nextn_dev_dev);
        if (state_src->ev_h_nextn_written_recorded) {
            ggml_backend_event_synchronize(state_src->ev_h_nextn_written.get());
        } else {
            state_src->synchronize();
        }
    }
    const bool write_h_nextn = cparams.embeddings_nextn_dev && h_nextn_dev != nullptr;
    if (write_h_nextn && ev_h_nextn_read_recorded) {
        ggml_backend_event_wait(h_nextn_backend, ev_h_nextn_read.get());
    }

    do {
        auto ubatch = mctx->get_ubatch();
        if (solo.depth && ubatch.n_tokens != batch_inp.tokens.size()) {
            return -1;
        }
        ubatch.solo = solo;

        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;
        }

        ggml_status status;

        const auto * res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status, verify);

        if (!res) {
            // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
            llama_pos pos_min[LLAMA_MAX_SEQ];
            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                pos_min[s] = std::numeric_limits<llama_pos>::max();
            }

            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                const auto & seq_id = ubatch.seq_id[i][0];

                pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                    continue;
                }

                LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

                memory->seq_rm(s, pos_min[s], -1);
            }

            switch (status) {
                case GGML_STATUS_ABORTED:      return  2;
                case GGML_STATUS_ALLOC_FAILED: return -2;
                case GGML_STATUS_FAILED:       return -3;
                case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
            }
        }

        // plot the computation graph in dot format (for debugging purposes)
        //if (n_past%100 == 0) {
        //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
        //}

        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings       ? res->get_embd()     : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn()  : nullptr;

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        auto * t_embd_span = cparams.embeddings && ubatch.span ? res->get_embd_span() : nullptr;

        // extract logits
        if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers)) {
            ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(active_sched(), t_logits);
            GGML_ASSERT(backend_res != nullptr);
            GGML_ASSERT(logits.data != nullptr);

            float * logits_out = logits.data + n_outputs_prev*n_vocab;

            if (n_outputs) {
                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
            }
        }

        // extract embeddings
        if (embd.data && t_embd_span) {
            output_embd_spans(ubatch, t_embd_span);
        } else if (embd.data && t_embd && n_outputs > 0) {
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(active_sched(), t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(embd.data != nullptr);
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                        if (n_outputs) {
                            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                            GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        // [TAG_EXTRACT_TARGET_EMBEDDINGS]
        bool extract_all_idxs = extract_layer_inputs(res, n_tokens_prev, ubatch.n_tokens);

        // extract nextn embeddings before
        // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
        {
            const bool masked    = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs       : (int64_t) ubatch.n_tokens;
            const int64_t offset = masked ? n_outputs_prev  : n_tokens_prev;

            // the device buffer replaces the host extraction, see build_h_nextn_dev()
            if (embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE && !write_h_nextn) {
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(active_sched(), t_h_nextn);
                GGML_ASSERT(backend_h != nullptr);

                const uint32_t n_embd  = hparams.n_embd_out();
                float * embd_nextn_out = embd_nextn.data + offset*n_embd;

                GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);
                ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));
                extract_all_idxs = extract_all_idxs || !masked;
            }
        }

        if (extract_all_idxs) {
            GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens);
            GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev);
            const auto & batch_idxs = ubatch.data->batch_idxs;
            embd_batch_idxs.insert(embd_batch_idxs.end(), batch_idxs.begin(), batch_idxs.end());
        }

        if (has_samplers) {
            const auto stride = n_vocab;

            // async copy the sampling data from the backend to the host
            copy_tensor_async_rows(res->t_sampled,        sampling.sampled,    1,      n_outputs_prev, active_sched());
            copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, n_outputs_prev, active_sched(), &sampling.logits_count);
            copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, n_outputs_prev, active_sched(), &sampling.probs_count);
            copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, n_outputs_prev, active_sched(), &sampling.candidates_count);
        }

        n_outputs_prev += n_outputs;
        n_tokens_prev  += ubatch.n_tokens;
    } while (mctx->next());

    if (layer_inp_dev && ev_layer_inp_written) {
        ggml_backend_event_record(ev_layer_inp_written.get(), layer_inp_backend);
    }
    if (write_h_nextn) {
        ggml_backend_event_record(ev_h_nextn_written.get(), h_nextn_backend);
        ev_h_nextn_written_recorded = true;
    }
    if (state_src) {
        if (state_backend) {
            ggml_backend_event_record(state_src->ev_h_nextn_read.get(), state_backend);
            state_src->ev_h_nextn_read_recorded = true;
        } else {
            synchronize();
        }
    }
    if (inject_src) {
        if (inject_backend) {
            ggml_backend_event_record(inject_src->ev_layer_inp_read.get(), inject_backend);
            inject_src->ev_layer_inp_read_recorded = true;
        } else {
            synchronize();
        }
    }

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    return 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd     = hparams.n_embd;
    const auto n_embd_out = hparams.n_embd_out();

    bool has_logits     = !cparams.embeddings || graph_has_logits;
    bool has_embd       = cparams.embeddings;
    bool has_embd_nextn = cparams.embeddings_nextn;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5) {
        has_logits = true;
        has_embd   = true;
    }

    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;

    logits.size     = has_logits     ? n_vocab*n_outputs_max     : 0;
    embd.size       = has_embd       ? n_embd_out*n_outputs_max  : 0;
    embd_nextn.size = has_embd_nextn ? n_embd_out*n_outputs_max  : 0;

    if (has_embd_nextn && !cparams.embeddings_nextn_masked) {
        // unmasked: nextn row exists for every token in the batch, not just
        // those flagged via batch.logits[i] -> size by token count instead.
        embd_nextn.size = (size_t) n_embd_out * n_batch;
    }

    for (bool enabled : cparams.embeddings_layer_inp) {
        if (enabled && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp_float_count += (size_t) n_embd * n_batch;
        }
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  =
        (logits.size + embd.size + embd_nextn.size + embd_layer_inp_float_count + backend_float_count) * sizeof(float) +
        (                                                                         backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_nextn = has_embd_nextn ? buffer_view<float>{(float *) (base + offset), embd_nextn.size} : buffer_view<float>{nullptr, 0};
    offset += embd_nextn.size * sizeof(float);

    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il] && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp[il] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd * n_batch};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = buffer_view<float>{nullptr, 0};
        }
    }

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);

        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.probs_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.probs_count.begin(),      sampling.probs_count.end(),      0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);

        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.probs      = {nullptr, 0};
        sampling.sampled    = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.probs_count.clear();
        sampling.candidates_count.clear();
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max);

    return n_outputs_max;
}

bool llama_context::extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens) {
    bool extracted = false;
    if (cparams.embeddings_layer_inp_dev) {
        return extracted;
    }
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }

        const size_t nbytes = ggml_nbytes(t);
        const size_t nfloats = nbytes / sizeof(float);
        GGML_ASSERT(n_tokens > 0);
        GGML_ASSERT(nfloats % n_tokens == 0);

        const size_t row_floats = nfloats / n_tokens;
        GGML_ASSERT(row_floats == model.hparams.n_embd);
        const size_t dst_offset = token_offset * row_floats;
        GGML_ASSERT(dst_offset + nfloats <= embd_layer_inp[il].size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(active_sched(), t);
        GGML_ASSERT(backend != nullptr);
        // Tensor-split backends require a zero source offset.
        ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + dst_offset, 0, nbytes);
        extracted = true;
    }
    return extracted;
}

void llama_context::output_reorder() {
    const uint64_t n_vocab     = model.vocab.n_tokens();
    const uint64_t n_embd      = model.hparams.n_embd;
    const uint64_t n_embd_out  = model.hparams.n_embd_out();

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd.data[i0*n_embd_out + k], embd.data[i1*n_embd_out + k]);
            }
        }

        if (embd_nextn.size > 0 && cparams.embeddings_nextn_masked) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd_nextn.data[i0*n_embd_out + k], embd_nextn.data[i1*n_embd_out + k]);
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.logits.size > 0);
            assert(sampling.probs.size > 0);
            assert(sampling.candidates.size > 0);
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }

            std::swap(sampling.sampled.data[i0],     sampling.sampled.data[i1]);
            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.probs_count[i0],      sampling.probs_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }
    }

    output_swaps.clear();

    // [TAG_EXTRACT_TARGET_EMBEDDINGS]
    // Layer inputs and unmasked NextN embeddings contain all token rows, independent of logits selection.
    for (size_t i = 0; i < embd_batch_idxs.size(); ++i) {
        while (embd_batch_idxs[i] != (int32_t) i) {
            const int32_t j = embd_batch_idxs[i];
            GGML_ASSERT(j >= 0 && (size_t) j < embd_batch_idxs.size());
            if (embd_nextn.has_data() && !cparams.embeddings_nextn_masked) {
                for (size_t k = 0; k < n_embd_out; ++k) {
                    std::swap(embd_nextn.data[i*n_embd_out + k], embd_nextn.data[j*n_embd_out + k]);
                }
            }
            for (auto & layer : embd_layer_inp) {
                if (layer.has_data()) {
                    for (size_t k = 0; k < n_embd; ++k) {
                        std::swap(layer.data[i*n_embd + k], layer.data[j*n_embd + k]);
                    }
                }
            }
            std::swap(embd_batch_idxs[i], embd_batch_idxs[j]);
        }
    }
    embd_batch_idxs.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes() const {
    uint32_t res = std::max<uint32_t>(1024u, model.graph_nodes_per_tensor()*model.n_tensors());
    for (const auto & lora : model.loras) {
        res += lora->get_n_nodes();
    }

    // the MoE cache adds a lookup to each MoE layer, and a second expert path with a CPU share (up to ~16 tensors per layer),
    // which the per-tensor estimates above do not cover for models with few tensors per layer
    if (cparams.moe_cache_size > 0) {
        res += 32u*model.hparams.n_layer_all;
    }

    // a quantized KV cache may rotate Q and K (K cache) and V and the attention output (V cache) of each layer,
    // 3 nodes per rotation plus the rotation matrices, which the per-tensor estimate above does not cover for
    // models with few tensors per layer (e.g. fused QKV)
    if (cparams.kv_quantized) {
        res += 16u*model.hparams.n_layer_all;
    }

    // every sampler builds n_outputs_max_per_seq chains, see llm_graph_context::build_sampling
    for (const auto & [seq_id, sampler] : sampling.samplers) {
        res += llama_sampler_backend_n_nodes(sampler) * cparams.n_outputs_max_per_seq;
    }

    if (cparams.training) {
        res *= 4;
    }

    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

ggml_backend_sched_t llama_context::active_sched() const {
    return gf_res_cache_active && gf_res_cache_active->sched ? gf_res_cache_active->sched.get() : sched.get();
}

void llama_context::invalidate_graph_cache(bool free_sched, bool resize_max_nodes) {
    if (free_sched && sched_async_pending) {
        synchronize();
    }
    sched_async_pending = false;
    gf_res_cache_active = nullptr;
    const uint32_t max_nodes = resize_max_nodes ? this->graph_max_nodes() : 0;
    for (auto & slot : gf_res_cache) {
        if (slot.res) {
            if (resize_max_nodes) {
                slot.res->set_max_nodes(max_nodes);
            }
            slot.res->reset();
        }
        slot.alloc_gen = 0;
        slot.last_use  = 0;
        if (free_sched) {
            slot.sched.reset();
        }
    }
}

void llama_context::set_sched_eval_callback(ggml_backend_sched_t target_sched) {
    if (cparams.cb_eval == nullptr && bel_q4_trace_enabled() && model.arch == LLM_ARCH_QWEN4EXP) {
        ggml_backend_sched_set_eval_callback(target_sched, bel_q4_trace_cb, nullptr);
    } else if (cparams.cb_eval == nullptr && (bel_nemo_trace_enabled() || bel_nemo_node_prof_enabled()) && model.arch == LLM_ARCH_NEMOCHONK) {
        ggml_backend_sched_set_eval_callback(target_sched, bel_nemo_trace_cb, nullptr);
    } else if (cparams.cb_eval == nullptr && bel_op_prof_level() >= 2) {
        ggml_backend_sched_set_eval_callback(target_sched, bel_op_prof_cb, bel_op_prof_state_ptr(this));
    } else {
        ggml_backend_sched_set_eval_callback(target_sched, cparams.cb_eval, cparams.cb_eval_user_data);
    }
}

llama_context::gf_cache_slot * llama_context::find_gf_cache_slot(
        const llm_graph_params & gparams, size_t max_slots, uint64_t cur_gen) {
    auto slot_matches = [&](gf_cache_slot * slot) -> bool {
        return slot && slot->res && slot->sched && slot->alloc_gen == cur_gen && slot->res->can_reuse(gparams);
    };

    if (gf_res_cache_active && max_slots == gf_res_cache.size() && slot_matches(gf_res_cache_active)) {
        return gf_res_cache_active;
    }

    for (size_t i = 0; i < max_slots; ++i) {
        gf_cache_slot * slot = &gf_res_cache[i];
        if (slot != gf_res_cache_active && slot_matches(slot)) {
            return slot;
        }
    }
    return nullptr;
}

llama_context::gf_cache_slot * llama_context::pick_gf_cache_slot(
        const llm_graph_params & gparams, size_t max_slots, uint64_t cur_gen) {
    if (graph_reuse_disable || max_slots <= 1) {
        return &gf_res_cache[0];
    }

    for (size_t i = 0; i < max_slots; ++i) {
        gf_cache_slot & slot = gf_res_cache[i];
        if (!slot.sched || slot.alloc_gen == 0 || slot.alloc_gen != cur_gen) {
            return &slot;
        }
    }

    // prefer replacing a stale slot of the same topology before evicting another cached width
    for (size_t i = 0; i < max_slots; ++i) {
        gf_cache_slot & slot = gf_res_cache[i];
        if (slot.res && gparams.allow_reuse(slot.res->get_params())) {
            return &slot;
        }
    }

    gf_cache_slot * victim = &gf_res_cache[0];
    for (size_t i = 1; i < max_slots; ++i) {
        if (gf_res_cache[i].last_use < victim->last_use) {
            victim = &gf_res_cache[i];
        }
    }
    return victim;
}

bool llama_context::build_and_alloc_graph(
        gf_cache_slot * slot,
        ggml_backend_sched_t target_sched,
        const llama_ubatch & ubatch,
        llm_graph_type gtype,
        const llama_memory_context_i * mctx,
        bool verify,
        ggml_status & ret) {
    slot->res->reset();
    slot->alloc_gen = 0;

    ggml_backend_sched_reset(target_sched);
    set_sched_eval_callback(target_sched);

    const auto build_params = graph_params(slot->res.get(), ubatch, mctx, gtype, verify);
    ggml_cgraph * gf = model.build_graph(build_params);
    if (gf && verify) {
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            ggml_tensor * node = ggml_graph_node(gf, i);
            if (node->op == GGML_OP_MUL_MAT_ID) {
                ggml_cpu_mul_mat_id_set_vec_dot(node);
            }
        }
    }

    if (!gf) {
        LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
        ret = GGML_STATUS_FAILED;
        return false;
    }

    if (!ggml_backend_sched_alloc_graph(target_sched, gf)) {
        LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
        ret = GGML_STATUS_ALLOC_FAILED;
        return false;
    }

    return true;
}

// pack sampler outputs into as few sequences as possible before using sequences without samplers
static void ubatch_prepare_reserve(
              llama_ubatch                            & ubatch,
              uint32_t                                  n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
              uint32_t                                  n_outputs_max_per_seq) {
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t i = s * n_seq_tokens + t;
            ubatch.n_seq_id[i] = 1;
            ubatch.seq_id[i] = &ubatch.seq_id_unq[s];
        }
    }

    // sequences with a sampler that fit in this ubatch
    std::vector<uint32_t> sampler_seqs;
    std::vector<bool> has_sampler(n_seqs, false);
    for (const auto & entry : samplers) {
        const llama_seq_id seq_id = entry.first;
        if (seq_id < 0 || (uint32_t) seq_id >= n_seqs) {
            continue;
        }

        sampler_seqs.push_back(seq_id);
        has_sampler[seq_id] = true;
    }

    uint32_t n_outputs_set = 0;

    const uint32_t n_outputs_per_seq = std::min(n_seq_tokens, n_outputs_max_per_seq);
    for (uint32_t s : sampler_seqs) {
        if (n_outputs_set >= n_outputs) {
            break;
        }

        for (uint32_t t = 0; t < n_outputs_per_seq && n_outputs_set < n_outputs; ++t) {
            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }

    // use sequences without samplers for any remaining outputs
    for (uint32_t t = 0; t < n_seq_tokens && n_outputs_set < n_outputs; ++t) {
        for (uint32_t s = 0; s < n_seqs && n_outputs_set < n_outputs; ++s) {
            if (has_sampler[s]) {
                continue;
            }

            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1);

    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    ggml_backend_sched_reset(sched.get());

    // when the scheduler is reset, cached graph plans cannot be reused
    invalidate_graph_cache(false);

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    this->n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);

    ubatch_prepare_reserve(ubatch, n_outputs, sampling.samplers, cparams.n_outputs_max_per_seq);

    auto * res = gf_res_reserve.get();

    const auto gparams = graph_params(res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type));

    res->reset();

    auto * gf = model.build_graph(gparams);

    // check the graph before scheduling: cross-backend copies break the producer chain that the check follows
    if (!hadamard_verified && gf && (!model.hdmd.rot.empty() || !model.hdmd.inv.empty())) {
        llama_verify_hadamard_graph(gf, model.hdmd.rot, model.hdmd.inv, moe_cache.get());
        hadamard_verified = true;
    }

    this->n_input_tensors = llama_graph_n_input_tensors(gf);
    this->n_outputs = save_n_outputs;

    // let devices preprocess the graph (e.g. remote devices prefetch supports_op results)
    for (auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        auto * graph_preprocess_fn = reg ? (ggml_backend_dev_graph_preprocess_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_graph_preprocess") : nullptr;
        if (graph_preprocess_fn) {
            graph_preprocess_fn(dev, gf);
        }
    }

    // initialize scheduler with the specified graph
    if (split_only) {
        if (sizes) {
            ggml_backend_sched_reserve_size(sched.get(), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(sched.get(), gf);
        }
    } else if (!ggml_backend_sched_reserve(sched.get(), gf)) {
        GGML_ASSERT(!sizes);
        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
        return nullptr;
    }

    return gf;
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype, bool verify) const {
    return {
        /*.model       =*/ &model,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ active_sched(),
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras.get(),
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.moe_cache   =*/ moe_cache.get(),
        /*.layer_inp_dev =*/ layer_inp_dev,
        /*.layer_inp_src =*/ supports_embd_row() ? cparams.ctx_other->get_layer_inp_dev() : nullptr,
        /*.h_nextn_dev   =*/ cparams.embeddings_nextn_dev ? h_nextn_dev : nullptr,
        /*.h_nextn_src   =*/ supports_state_row() ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr,
        /*.w_scales    =*/ &model.w_scales,
        /*.samplers    =*/ sampling.samplers,
        /*.n_outputs   =*/ n_outputs,
        /*.cb          =*/ graph_get_cb(),
        /*.res         =*/ res,
        /*.moe_gate    =*/ nullptr,
        /*.moe_gate_up =*/ nullptr,
        /*.moe_up      =*/ nullptr,
        /*.moe_down    =*/ nullptr,
        /*.moe_table   =*/ nullptr,
        /*.moe_n_layer =*/ 0,
        /*.prefill_stage_map =*/ prefill_phase_active && !prefill_stage_map.empty() ? &prefill_stage_map : nullptr,
        /*.verify =*/ verify,
        /*.nemo_bf16win =*/ nemo_bf16win.get(),
    };
}

void llama_context::sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data) {
    // reallocating after the backend assignments changed is expected, trace only the unexpected ones
    if (backend_ids_changed) {
        return;
    }

    auto * lctx = static_cast<llama_context *>(user_data);

    if (graph_size_changed) {
        lctx->n_reallocs_diff++;
    } else {
        lctx->n_reallocs_same++;
    }

    LLAMA_LOG_INFO("%s: graph reallocation: nodes = %d (changed = %d), splits = %d, n_same = %d, n_diff = %d\n",
            __func__, ggml_graph_n_nodes(gf), graph_size_changed, ggml_backend_sched_get_n_splits(sched),
            lctx->n_reallocs_same, lctx->n_reallocs_diff);
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched) {
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    decltype(ggml_threadpool_pause) * pause_fn = nullptr;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
        pause_fn = (decltype(ggml_threadpool_pause) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_pause");
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }

    copy_experts.reset();

    const bool use_stream = prefill_phase_active && !prefill_stream_layers.empty() && prefill_set_plan_fn != nullptr && prefill_gpu_backend != nullptr;
    if (use_stream) {
        prefill_stream_plan = {};
        prefill_stream_plan.selective = bel_prefill_stream_cfg() == BEL_STREAM_SELECTIVE;
        prefill_stream_plan.n_slots   = prefill_stream_n_slots;
        prefill_stream_plan.n_layers  = (int32_t) prefill_stream_layers.size();
        prefill_stream_plan.layers    = prefill_stream_layers.data();
        prefill_set_plan_fn(prefill_gpu_backend, &prefill_stream_plan);
    }

    auto status = ggml_backend_sched_graph_compute_async(active_sched(), gf);
    if (status == GGML_STATUS_SUCCESS) {
        sched_async_pending = true;
    }
    if (use_stream) {
        prefill_set_plan_fn(prefill_gpu_backend, nullptr);
        prefill_stream_bytes_total += prefill_stream_plan.bytes_uploaded;
        prefill_stream_dma_total   += prefill_stream_plan.dma_calls;
    }
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    // stop polling while the other backends wrap up
    if (tp != nullptr && pause_fn != nullptr && ggml_backend_sched_get_n_splits(active_sched()) > 1) {
        pause_fn(tp);
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

int llama_context::sched_copy_prefix(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);
    bel_copy_scope copy_scope(lctx);
    return lctx->moe_cache ? lctx->moe_cache->copy_prefix(backend, src, dst, graph) : 0;
}

bool llama_context::sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);
    bel_copy_scope copy_scope(lctx);

    // the slot maps of the MoE cache
    if (lctx->moe_cache && lctx->moe_cache->copy(backend, src, dst, graph)) {
        return true;
    }

    auto & st = lctx->copy_experts;

    // the ids must be computed before the split starts, so only the first node of the split is considered
    if (ggml_graph_n_nodes(graph) == 0) {
        return false;
    }
    const ggml_tensor * node = ggml_graph_node(graph, 0);
    if (node->op != GGML_OP_MUL_MAT_ID || node->src[0] != dst) {
        return false;
    }

    // Later loop passes can select different experts from the same device copy.
    // TODO: copy only the experts needed by each pass (see #32807 and #32809).
    if (lctx->model.arch == LLM_ARCH_INKLING2_LOOP) {
        return false;
    }

    const ggml_tensor * ids = node->src[2];
    if (ggml_nelements(ids) == 0) {
        return true;
    }

    const int64_t n_expert    = src->ne[2];
    const size_t  expert_size = src->nb[2];

    if (ids != st.ids || (int64_t) st.used.size() != n_expert) {
        st.ids_data.resize(ggml_nbytes(ids)/sizeof(int32_t));
        ggml_backend_tensor_get_async(backend, ids, st.ids_data.data(), 0, ggml_nbytes(ids));
        ggml_backend_synchronize(backend);
        st.synced_graph = graph;

        st.used.assign(n_expert, false);
        for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
            for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
                const int32_t id = st.ids_data[i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)];
                GGML_ASSERT(id >= 0 && id < n_expert);
                st.used[id] = true;
            }
        }

        st.ids = ids;
    } else if (st.synced_graph != graph) {
        ggml_backend_synchronize(backend);
        st.synced_graph = graph;
    }

    // group consecutive experts and copy them together
    for (int64_t first = 0; first < n_expert; ) {
        if (!st.used[first]) {
            first++;
            continue;
        }
        int64_t last = first;
        while (last + 1 < n_expert && st.used[last + 1]) {
            last++;
        }

        // the experts in the MoE cache are copied from device memory, the others are uploaded
        int64_t next = first;
        for (int64_t e = first; e <= last && lctx->moe_cache; ) {
            const int64_t n = lctx->moe_cache->copy_experts(backend, src, dst, e, last);
            if (n == 0) {
                e++;
                continue;
            }
            if (next < e) {
                ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + next*expert_size, next*expert_size, (e - next)*expert_size);
            }
            e   += n;
            next = e;
        }

        // copy a bit extra to ensure there are no NaNs in the padding of the last expert, this is necessary for MMQ in the CUDA backend
        const size_t offset  = next*expert_size;
        const size_t padding = last < n_expert - 1 ? std::min<size_t>(expert_size, 512) : 0;
        const size_t size    = (last + 1 - next)*expert_size + padding;
        if (size > 0) {
            ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + offset, offset, size);
        }

        first = last + 1;
    }

    return true;
}

llm_graph_cb llama_context::graph_get_cb() const {
    return [&](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // - force the last op of the layer on the specified backend to avoid running it on the backend of the next layer due to scheduling
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > model.hparams.n_layer_all;
        const bool host_cuda = strcmp(name, "qsa_host_quant") == 0 || strcmp(name, "qsa_host_output") == 0 ||
                strcmp(name, "qsa_host_kv_q4") == 0 || strcmp(name, "qsa_host_mask") == 0;
        if (host_cuda || ubatch.n_tokens < 32 || full_offload) {
            if (il != -1 && (host_cuda || strcmp(name, "norm") == 0 || strcmp(name, "l_last") == 0)) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(active_sched(), cur, backend.get());
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy(bool skip_tensors) : skip_tensors(skip_tensors) {}

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    const bool skip_tensors;

    size_t size_written = 0;
};

class llama_io_write_host : public llama_io_write_i {
public:
    llama_io_write_host(
            uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_write_host() {
        if (winfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(winfos.size());
        offsets.reserve(winfos.size());
        sizes.reserve(winfos.size());
        data_offsets.reserve(winfos.size());

        for (const auto & winfo : winfos) {
            tensors.push_back(winfo.tensor);
            offsets.push_back(winfo.offset);
            sizes.push_back(winfo.size);
            data_offsets.push_back(winfo.data_offset);
        }

        std::vector<const ggml_tensor *> const_tensors(tensors.begin(), tensors.end());
        ggml_backend_tensor_get_n(const_tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), winfos.size());
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save the write for later during destruction
        winfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_read_host() {
        if (rinfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(rinfos.size());
        offsets.reserve(rinfos.size());
        sizes.reserve(rinfos.size());
        data_offsets.reserve(rinfos.size());

        for (const auto & rinfo : rinfos) {
            tensors.push_back(rinfo.tensor);
            offsets.push_back(rinfo.offset);
            sizes.push_back(rinfo.size);
            data_offsets.push_back(rinfo.data_offset);
        }

        ggml_backend_tensor_set_n(tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), rinfos.size());
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save for later during destruction
        rinfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void discard() override {
        rinfos.clear();
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    const uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;
};

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f) : file(f) {}

    void read(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        read(temp_buffer.data(), size);
        ggml_backend_tensor_set(tensor, temp_buffer.data(), offset, size);
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_write_device : public llama_io_write_i {
public:
    llama_io_write_device(uint8_t * p, size_t len, llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs)  {
    }

    ~llama_io_write_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            GGML_ASSERT(winfo.size % ggml_type_size(winfo.tensor->type) == 0);
            const int64_t n = winfo.size/ggml_type_size(winfo.tensor->type)*ggml_blck_size(winfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d      (mbuf.ctx.get(), winfo.tensor, n, winfo.offset));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), winfo.tensor->type, n));
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (!ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                    mbuf_cur = std::move(mbuf);

                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft));

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }

            std::vector<const ggml_tensor *> srcs(mbuf_cur.org.begin(), mbuf_cur.org.end());
            std::vector<ggml_tensor *> dsts(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
            ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.org.size());
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    llama_memory_buffers & mbufs;
};

class llama_io_read_device : public llama_io_read_i {
public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs) {
    }

    ~llama_io_read_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += rinfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
        }

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            GGML_ASSERT(rinfo.size % ggml_type_size(rinfo.tensor->type) == 0);
            const int64_t n = rinfo.size/ggml_type_size(rinfo.tensor->type)*ggml_blck_size(rinfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d(mbuf.ctx.get(), rinfo.tensor, n, rinfo.offset));

            ggml_backend_view_init(mbuf.org.back());
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                GGML_ABORT("%s: memory buffer mismatch\n", __func__);
            }

            if (mbuf_cur.n_tensors == mbuf.n_tensors) {
                // an equal tensor count does not imply the same chunking, e.g. save ranges [2,1] vs restore runs [1,2]
                bool same_chunking = true;
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    if (ggml_nbytes(mbuf_cur.cpy[i]) != ggml_nbytes(mbuf.org[i])) {
                        same_chunking = false;
                        break;
                    }
                }

                if (same_chunking) {
                    // same chunking: copy 1:1 by index
                    std::vector<const ggml_tensor *> srcs(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
                    std::vector<ggml_tensor *> dsts(mbuf.org.begin(), mbuf.org.end());
                    ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.cpy.size());
                    continue;
                }
            }

            // different chunking: copy the write-side data (mbuf_cur.cpy) into the read-side targets (mbuf.org)
            // with a byte cursor. Write and read enumerate the same logical data in the same order but may chunk
            // it differently (even with an equal number of tensors), so copy across tensor boundaries rather than
            // 1:1 by index.
            const size_t total = mbuf_cur.total_size;

            ggml_init_params params_scratch = {
                /*.mem_size   =*/ 2*(mbuf_cur.cpy.size() + mbuf.org.size())*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx_scratch = ggml_init(params_scratch);

            size_t src_pos  = 0;
            size_t dst_pos  = 0;
            size_t src_j    = 0;
            size_t dst_i    = 0;
            size_t src_base = 0;
            size_t dst_base = 0;

            std::vector<const ggml_tensor *> chunk_srcs;
            std::vector<ggml_tensor *> chunk_dsts;
            chunk_srcs.reserve(mbuf_cur.cpy.size() + mbuf.org.size());
            chunk_dsts.reserve(mbuf_cur.cpy.size() + mbuf.org.size());

            while (src_pos < total) {
                const auto & src_t = mbuf_cur.cpy[src_j];
                const auto & dst_t = mbuf.org[dst_i];

                const size_t src_size = ggml_nbytes(src_t);
                const size_t dst_size = ggml_nbytes(dst_t);

                const size_t src_off  = src_pos - src_base;
                const size_t dst_off  = dst_pos - dst_base;

                const size_t n_copy = std::min(src_size - src_off, dst_size - dst_off);

                GGML_ASSERT(n_copy % ggml_type_size(src_t->type) == 0);
                const int64_t n_el = n_copy / ggml_type_size(src_t->type) * ggml_blck_size(src_t->type);

                auto * src_v = ggml_view_1d(ctx_scratch, src_t, n_el, src_off);
                ggml_backend_view_init(src_v);
                auto * dst_v = ggml_view_1d(ctx_scratch, dst_t, n_el, dst_off);
                ggml_backend_view_init(dst_v);

                chunk_srcs.push_back(src_v);
                chunk_dsts.push_back(dst_v);

                src_pos += n_copy;
                dst_pos += n_copy;

                if (src_pos - src_base == src_size) {
                    src_base = src_pos;
                    ++src_j;
                }
                if (dst_pos - dst_base == dst_size) {
                    dst_base = dst_pos;
                    ++dst_i;
                }
            }

            GGML_ASSERT(src_pos == total && dst_pos == total);
            // any tensors left unvisited hold no data
            for (size_t i = src_j; i < mbuf_cur.cpy.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf_cur.cpy[i]) == 0);
            }
            for (size_t i = dst_i; i < mbuf.org.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf.org[i]) == 0);
            }

            ggml_backend_tensor_copy_n(chunk_srcs.data(), chunk_dsts.data(), chunk_srcs.size());

            ggml_free(ctx_scratch);
        }

        GGML_ASSERT(buf_size == 0);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});
    }

    void discard() override {
        rinfos.clear();
        buf_size = 0;
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    const llama_memory_buffers & mbufs;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io(false);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    llama_io_write_host io(dst, size);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    llama_io_read_host io(src, size);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io.discard();
        return 0;
    }
}

static constexpr uint32_t io_magic = 0xaf143cd8;

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_write_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        io = std::make_unique<llama_io_write_device>(dst, size, mem_storage[seq_id]);
    } else {
        io = std::make_unique<llama_io_write_host>(dst, size);
    }

    try {
        io->write(&io_magic, sizeof(io_magic));
        io->write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_read_i> io = std::make_unique<llama_io_read_host>(src, size);

    try {
        if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
            // read the magic and the src seq_id with the host io, then switch to the device io
            uint32_t magic_read;
            io->read(&magic_read, sizeof(magic_read));
            if (io_magic != magic_read) {
                throw std::runtime_error("wrong sequence state magic");
            }

            llama_seq_id seq_id_read;
            io->read(&seq_id_read, sizeof(seq_id_read));

            const auto it = mem_storage.find(seq_id_read);
            if (it == mem_storage.end()) {
                throw std::runtime_error(format("no device state stored for seq_id %d", seq_id_read));
            }

            io = std::make_unique<llama_io_read_device>(src, size, it->second);
        }

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        return state_seq_read_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io->discard();
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (tokens_out == nullptr) {
            const size_t n_token_max = (file.size() - file.tell()) / sizeof(llama_token);
            if (n_token_count > n_token_max) {
                LLAMA_LOG_ERROR("%s: token count in sequence state file exceeds the file size! %u > %zu\n", __func__, n_token_count, n_token_max);
                return 0;
            }

            *n_token_count_out = n_token_count;
            return file.tell();
        }

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file);
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        GGML_ASSERT(nread <= state_size);
        GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell());
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
}

//
// perf
//

void llama_context::governor_ensure_batch(uint32_t n_tokens_all) {
    if (model.no_alloc() || !memory) {
        return;
    }
    const bool has_split = moe_cache && moe_cache->has_split_banks();
    if (!mem_governor.is_enabled() && !has_split) {
        return;
    }
    size_t gpu_idx = SIZE_MAX;
    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        if (backend_ptrs[i] == prefill_gpu_backend ||
            (!prefill_gpu_backend && ggml_backend_dev_type(ggml_backend_get_device(backend_ptrs[i])) == GGML_BACKEND_DEVICE_TYPE_GPU)) {
            gpu_idx = i;
            break;
        }
    }
    if (gpu_idx == SIZE_MAX) {
        return;
    }
    auto * hyb = dynamic_cast<llama_memory_hybrid *>(memory.get());
    const uint32_t used_max = hyb ? hyb->get_used_max_p1() : 0;
    const uint32_t needed_cells = used_max + n_tokens_all;
    ggml_backend_dev_t gdev = ggml_backend_get_device(backend_ptrs[gpu_idx]);
    const size_t sched_sz = sched ? ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[gpu_idx]) : 0;
    const auto act = mem_governor.ensure_for_batch(
            model, memory.get(), moe_cache.get(), gdev, sched_sz, needed_cells, used_max, n_tokens_all,
            [this]() { synchronize(); });
    if (act.restored_dyn_bank && cparams.n_ubatch < orig_n_ubatch) {
        const uint32_t safe_cap = moe_cache ? moe_cache->max_safe_prefill_ubatch() : UINT32_MAX;
        const uint32_t target_ub = std::min(orig_n_ubatch, safe_cap);
        if (target_ub > cparams.n_ubatch) {
            const uint32_t cur_ub = cparams.n_ubatch;
            std::vector<uint32_t> cands = { target_ub };
            for (uint32_t c : { 256u, 128u, 64u, 32u }) {
                if (c < target_ub && c > cur_ub) {
                    cands.push_back(c);
                }
            }
            const uint32_t restored_ub = probe_safe_prefill_ubatch(gpu_idx, cands, cur_ub, mem_governor.safety_reserve());
            if (restored_ub != cur_ub) {
                LLAMA_LOG_INFO("%s: restoring prefill ubatch %u -> %u after dynamic bank restore\n",
                        __func__, cur_ub, restored_ub);
            }
            cparams.n_ubatch = restored_ub;
        }
    }
    if (act.cap_ubatch < cparams.n_ubatch) {
        LLAMA_LOG_WARN("%s: capping prefill ubatch %u -> %u for dynamic expert bank capacity (%d slots/group)\n",
                __func__, cparams.n_ubatch, std::max<uint32_t>(1, act.cap_ubatch), moe_cache->dyn_slots_per_group());
        cparams.n_ubatch = std::max<uint32_t>(1, act.cap_ubatch);
        invalidate_graph_cache(true);
        sched.reset();
        sched_params_cur = {};
        sched_need_reserve = true;
    }
    if (act.need_re_reserve) {
        invalidate_graph_cache(true);
        sched.reset();
        sched_params_cur = {};
        sched_need_reserve = true;
    }
}

uint32_t llama_context::probe_safe_prefill_ubatch(
        size_t gpu_idx,
        const std::vector<uint32_t> & candidates,
        uint32_t fallback_ubatch,
        size_t reserve_bytes) {
    uint32_t chosen_ub = fallback_ubatch;
    if (!memory || gpu_idx >= backend_ptrs.size()) {
        return chosen_ub;
    }
    size_t free_vram = 0, tot_vram = 0;
    ggml_backend_dev_memory(ggml_backend_get_device(backend_ptrs[gpu_idx]), &free_vram, &tot_vram);

    const size_t max_nodes = this->graph_max_nodes();
    gf_res_reserve->set_max_nodes(max_nodes);
    gf_res_reserve->reset();
    sched_new({ max_nodes, cparams.pipeline_parallel, cparams.op_offload });

    auto probe_mctx = memory->init_full();
    if (!probe_mctx) {
        return chosen_ub;
    }

    uint32_t smallest_valid = 0;
    std::vector<size_t> probe_sizes(backend_ptrs.size(), 0);
    for (uint32_t cand : candidates) {
        if (cand == 0 || cand > cparams.n_ctx || (layer_inp_dev && cand > layer_inp_dev->ne[1])) {
            continue;
        }
        cparams.n_ubatch = cand;
        std::fill(probe_sizes.begin(), probe_sizes.end(), 0);
        auto * pgf = graph_reserve(
                cand, cparams.n_seq_max, std::min(cand, cparams.n_outputs_max),
                probe_mctx.get(), true, probe_sizes.data());
        LLAMA_LOG_DEBUG("%s: probe ub=%u -> vram_need=%.2f MiB, vram_free=%.2f MiB (reserve=%.2f MiB, pgf=%p)\n",
                __func__, cand, probe_sizes[gpu_idx] / 1048576.0, free_vram / 1048576.0,
                reserve_bytes / 1048576.0, (void *) pgf);
        if (pgf != nullptr) {
            if (probe_sizes[gpu_idx] + reserve_bytes <= free_vram) {
                return cand;
            }
            if (probe_sizes[gpu_idx] <= free_vram) {
                smallest_valid = cand;
            }
        }
    }
    return smallest_valid ? smallest_valid : chosen_ub;
}

bool llama_context::enter_prefill_phase(int32_t n_prompt_tokens) {
    const int min_tokens = bel_prefill_min_tokens;
    if (prefill_phase_active || n_prompt_tokens < min_tokens || model.no_alloc() || !cparams.causal_attn || cparams.training) {
        return false;
    }
    if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR || model.hparams.n_expert == 0) {
        return false;
    }

    const bool fixed_layout = moe_cache && moe_cache->has_fixed_layout();
    if (fixed_layout && !mem_governor.is_enabled() &&
            !(moe_cache && moe_cache->has_split_banks()) &&
            bel_env_int("BEL_AUTO_PREFILL_PROBE", 0) == 0) {
        return false;
    }

    const bool phase_borrow = bel_env_int("BEL_PHASE_PREFILL", 1) != 0;
    const bel_prefill_stream_mode stream_mode = bel_prefill_stream_cfg();
    const int ub_cfg = bel_prefill_ubatch;
    if (fixed_layout && n_prompt_tokens <= (int32_t) orig_n_ubatch && ub_cfg <= (int) orig_n_ubatch &&
            (!moe_cache->has_split_banks() || moe_cache->dyn_slots_per_group() >= moe_cache->min_prefill_dyn_slots())) {
        return false;
    }
    if (!fixed_layout) {
        if (!phase_borrow && moe_cache != nullptr) {
            // without releasing decode cache on 12 GiB VRAM there is no room for staging/large ubatch
            return false;
        }
        if (!phase_borrow && stream_mode == BEL_STREAM_OFF && ub_cfg <= (int) orig_n_ubatch) {
            return false;
        }
    }

    // locate GPU backend and host MoE layers assigned to it
    size_t gpu_idx = SIZE_MAX;
    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        if (backend_ptrs[i] == prefill_gpu_backend ||
            (!prefill_gpu_backend && ggml_backend_dev_type(ggml_backend_get_device(backend_ptrs[i])) == GGML_BACKEND_DEVICE_TYPE_GPU)) {
            gpu_idx = i;
            break;
        }
    }
    if (gpu_idx == SIZE_MAX) {
        return false;
    }

    const int64_t t0_us = ggml_time_us();
    synchronize();

    if (!fixed_layout && phase_borrow && moe_cache != nullptr) {
        prefill_cache_snapshot = moe_cache->export_snapshot();
        prefill_has_snapshot   = true;
        moe_cache.reset();
    } else if (fixed_layout) {
        prefill_has_snapshot = false;
    }

    invalidate_graph_cache(true);
    sched.reset();
    sched_params_cur = {};

    if (fixed_layout && moe_cache && moe_cache->has_split_banks() &&
            moe_cache->dyn_slots_per_group() < moe_cache->min_prefill_dyn_slots()) {
        const int32_t want_dyn = moe_cache->min_prefill_dyn_slots();
        const size_t cur_dyn_bytes = moe_cache->dyn_bytes();
        const size_t want_dyn_bytes = moe_cache->estimate_dyn_bytes(want_dyn);
        const size_t extra = want_dyn_bytes > cur_dyn_bytes ? want_dyn_bytes - cur_dyn_bytes : 0;
        size_t free_vram = 0, tot_vram = 0;
        ggml_backend_dev_memory(ggml_backend_get_device(backend_ptrs[gpu_idx]), &free_vram, &tot_vram);
        if (free_vram >= mem_governor.safety_reserve() + extra + (size_t(128) << 20)) {
            moe_cache->resize_dynamic(want_dyn);
        }
    }

    // collect streamable host MoE layers (no per-tensor scale or Hadamard transform)
    struct host_layer {
        int32_t il;
        std::vector<ggml_tensor *> w;
    };
    std::vector<host_layer> host_layers;
    if (!fixed_layout && stream_mode != BEL_STREAM_OFF && prefill_set_plan_fn != nullptr && loras->empty()) {
        ggml_backend_dev_t gpu_dev = ggml_backend_get_device(backend_ptrs[gpu_idx]);
        for (uint32_t il = 0; il < model.layers.size(); ++il) {
            if (model.dev_layer(il) != gpu_dev) {
                continue;
            }
            const auto & ml = model.layers[il];
            std::vector<ggml_tensor *> ts;
            if (ml.ffn_gate_up_exps) {
                ts.push_back(ml.ffn_gate_up_exps);
            } else {
                if (ml.ffn_gate_exps) ts.push_back(ml.ffn_gate_exps);
                if (ml.ffn_up_exps)   ts.push_back(ml.ffn_up_exps);
            }
            if (ml.ffn_down_exps) ts.push_back(ml.ffn_down_exps);
            if (ts.empty() || !std::all_of(ts.begin(), ts.end(), bel_is_host_moe_weight)) {
                continue;
            }
            bool has_extra = false;
            for (const ggml_tensor * w : ts) {
                if (model.w_scales.scale.count(w) > 0 || model.w_scales.input_scale.count(w) > 0 || model.hdmd.rot.count(w) > 0) {
                    has_extra = true;
                }
            }
            if (!has_extra && ts.size() <= 4) {
                host_layers.push_back({ (int32_t) il, std::move(ts) });
            }
        }
    }

    int32_t n_slots = 2;
    size_t stage_bytes = 0;
    if (!host_layers.empty()) {
        ggml_backend_buffer_type_t gpu_buft = backend_buft[gpu_idx];
        const size_t align = ggml_backend_buft_get_alignment(gpu_buft);
        size_t max_slot_bytes = 0;
        for (const auto & hl : host_layers) {
            size_t b = 0;
            for (const ggml_tensor * w : hl.w) {
                b += GGML_PAD(ggml_nbytes(w) + 512, align);
            }
            max_slot_bytes = std::max(max_slot_bytes, b);
        }
        size_t free_mem = 0, tot_mem = 0;
        ggml_backend_dev_memory(ggml_backend_get_device(backend_ptrs[gpu_idx]), &free_mem, &tot_mem);
        // fall back to a single staging slot when the double buffer plus
        // headroom does not fit (e.g. 512K context): streaming without
        // prefetch overlap beats no streaming at all
        const int default_headroom_mib = (model.arch == LLM_ARCH_NEMOCHONK) ? 1792 : 512;
        const size_t headroom_bytes = (size_t) std::max<int>(512, bel_env_int("BEL_PREFILL_HEADROOM_MIB", default_headroom_mib)) * 1024ULL * 1024ULL;
        if ((size_t) n_slots * max_slot_bytes + headroom_bytes > free_mem) {
            n_slots = 1;
        }
        prefill_stream_n_slots = n_slots;
        const size_t need_buf = (size_t) n_slots * max_slot_bytes;
        if (need_buf + headroom_bytes <= free_mem) {
            ggml_backend_buffer_t raw_buf = ggml_backend_buft_alloc_buffer(gpu_buft, need_buf);
            if (raw_buf != nullptr) {
                prefill_stage_buf.reset(raw_buf);
                ggml_backend_buffer_set_usage(prefill_stage_buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                ggml_backend_buffer_clear(prefill_stage_buf.get(), 0);
                stage_bytes = need_buf;

                size_t total_t = 0;
                for (const auto & hl : host_layers) {
                    total_t += hl.w.size();
                }
                ggml_init_params gp = { total_t * ggml_tensor_overhead(), nullptr, true };
                prefill_stage_ctx.reset(ggml_init(gp));
                GGML_ASSERT(prefill_stage_ctx != nullptr);

                uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(prefill_stage_buf.get());
                prefill_stream_layers.resize(host_layers.size());
                prefill_stage_map.clear();

                for (size_t k = 0; k < host_layers.size(); ++k) {
                    const auto & hl = host_layers[k];
                    const int32_t slot = (int32_t) (k % n_slots);
                    auto & sl = prefill_stream_layers[k];
                    sl = {};
                    sl.il        = hl.il;
                    sl.slot      = slot;
                    sl.n_tensors = (int32_t) hl.w.size();
                    sl.n_expert  = hl.w[0]->ne[2];
                    size_t off = 0;
                    for (size_t ti = 0; ti < hl.w.size(); ++ti) {
                        const ggml_tensor * hw = hl.w[ti];
                        ggml_tensor * sw = ggml_new_tensor_3d(prefill_stage_ctx.get(), hw->type, hw->ne[0], hw->ne[1], hw->ne[2]);
                        GGML_ASSERT(sw->nb[2] == hw->nb[2]);
                        ggml_format_name(sw, "prefill_stage.%s", hw->name);
                        sw->buffer = prefill_stage_buf.get();
                        sw->data   = base + (size_t) slot * max_slot_bytes + off;
                        off += GGML_PAD(ggml_nbytes(hw) + 512, align);

                        prefill_stage_map[hw] = sw;
                        sl.tensors[ti]     = sw;
                        sl.hosts[ti]       = hw->data;
                        sl.expert_size[ti] = hw->nb[2];
                        sl.total_bytes[ti] = ggml_nbytes(hw);
                    }
                }
            }
        }
    }

    // select largest microbatch fitting available VRAM without triggering cudaMalloc OOM on exit restore
    const uint32_t bank_cap = moe_cache ? moe_cache->max_safe_prefill_ubatch() : UINT32_MAX;
    std::vector<uint32_t> candidates;
    auto add_cand = [&](uint32_t u) {
        if (u > 0 && u <= cparams.n_ctx && u <= bank_cap &&
                std::find(candidates.begin(), candidates.end(), u) == candidates.end()) {
            candidates.push_back(u);
        }
    };
    if (ub_cfg > 0) {
        add_cand((uint32_t) ub_cfg);
    }
    if (fixed_layout) {
        if (n_prompt_tokens > 1024 || orig_n_ubatch > 1024) {
            add_cand(BEL_PREFILL_UBATCH_MAX_DEFAULT);
        }
        for (uint32_t u : { 1024u, 512u, 256u, 128u }) {
            add_cand(u);
        }
        add_cand(orig_n_ubatch);
        if (candidates.empty()) {
            candidates.push_back(std::max<uint32_t>(1u, std::min(orig_n_ubatch, bank_cap)));
        }
    } else {
        if (ub_cfg <= 0) {
            if (n_prompt_tokens >= 1536) add_cand(BEL_PREFILL_UBATCH_MAX_DEFAULT);
            add_cand(1024u);
        }
        add_cand(BEL_PREFILL_UBATCH_MAX_DEFAULT);
        add_cand(1024u);
        add_cand(orig_n_ubatch);
    }

    const uint32_t fallback_ub = std::max<uint32_t>(1u, std::min(orig_n_ubatch, bank_cap));
    const size_t reserve_bytes = fixed_layout
        ? mem_governor.safety_reserve()
        : std::max<size_t>(mem_governor.safety_reserve(), 256ULL * 1024 * 1024);
    const uint32_t chosen_ub = probe_safe_prefill_ubatch(gpu_idx, candidates, fallback_ub, reserve_bytes);

    cparams.n_ubatch = chosen_ub;
    cparams.n_batch  = std::max(orig_n_batch, chosen_ub);
    sched_need_reserve = true;
    sched_reserve();

    if (fixed_layout && chosen_ub == orig_n_ubatch) {
        LLAMA_LOG_INFO("%s: fixed-layout prefill probe kept ubatch=%u (n_prompt=%d)\n",
                __func__, chosen_ub, n_prompt_tokens);
        return false;
    }

    prefill_phase_active = true;
    prefill_stream_bytes_total = 0;
    prefill_stream_dma_total   = 0;

    const char * mname = prefill_stream_layers.empty() ? "off" :
        (stream_mode == BEL_STREAM_SELECTIVE ? "selective" : "complete");
    LLAMA_LOG_INFO("%s: entered prefill phase in %.2f ms (ubatch %u -> %u, batch %u -> %u, staging=%.2f MiB, layers=%zu, stream=%s)\n",
        __func__, (ggml_time_us() - t0_us) / 1000.0, orig_n_ubatch, cparams.n_ubatch, orig_n_batch, cparams.n_batch,
        stage_bytes / 1024.0 / 1024.0, prefill_stream_layers.size(), mname);
    return true;
}

void llama_context::exit_prefill_phase() {
    if (!prefill_phase_active) {
        return;
    }

    const int64_t t0_us = ggml_time_us();
    synchronize();

    const size_t up_bytes = prefill_stream_bytes_total;
    const size_t up_dmas  = prefill_stream_dma_total;

    prefill_stage_map.clear();
    prefill_stream_layers.clear();
    prefill_stage_ctx.reset();
    prefill_stage_buf.reset();

    cparams.n_batch  = orig_n_batch;
    const uint32_t safe_cap = moe_cache ? moe_cache->max_safe_prefill_ubatch() : UINT32_MAX;
    cparams.n_ubatch = std::min(orig_n_ubatch, safe_cap);

    invalidate_graph_cache(true);
    sched.reset();
    sched_params_cur = {};

    if (!moe_cache && cparams.moe_cache_size > 0) {
        size_t restore_cache_size = cparams.moe_cache_size;
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend_ptrs[i]);
            if (backend_ptrs[i] == prefill_gpu_backend ||
                (!prefill_gpu_backend && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU)) {
                size_t free_vram = 0, tot_vram = 0;
                ggml_backend_dev_memory(dev, &free_vram, &tot_vram);
                const size_t min_headroom = 264ULL * 1024 * 1024;
                if (free_vram <= min_headroom) {
                    restore_cache_size = 0;
                } else if (restore_cache_size + min_headroom > free_vram) {
                    restore_cache_size = free_vram - min_headroom;
                    LLAMA_LOG_WARN("%s: clamping restored moe_cache %.2f -> %.2f MiB (free VRAM %.2f MiB)\n",
                        __func__, cparams.moe_cache_size / 1024.0 / 1024.0, restore_cache_size / 1024.0 / 1024.0,
                        free_vram / 1024.0 / 1024.0);
                }
                break;
            }
        }
        if (restore_cache_size > 0) {
            moe_cache = std::make_unique<llama_moe_cache>(model, model.no_alloc(), backend_ptrs, backend_buft, restore_cache_size, cparams.moe_cache_cpu_share);
            if (prefill_has_snapshot) {
                moe_cache->restore_snapshot(prefill_cache_snapshot);
            }
        }
    }
    prefill_has_snapshot   = false;
    prefill_cache_snapshot = {};

    sched_need_reserve = true;
    sched_reserve();

    prefill_phase_active = false;

    LLAMA_LOG_INFO("%s: exited prefill phase in %.2f ms (restored ubatch=%u, batch=%u, streamed=%.2f GiB in %zu DMAs)\n",
        __func__, (ggml_time_us() - t0_us) / 1000.0, cparams.n_ubatch, cparams.n_batch,
        up_bytes / (1024.0 * 1024.0 * 1024.0), up_dmas);
}

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    data.n_reallocs_same = n_reallocs_same;
    data.n_reallocs_diff = n_reallocs_diff;

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;

    // note: the reallocation counters are not reset - they track the lifetime totals for this context
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (moe_cache) {
        for (const auto & [buft, size] : moe_cache->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (model.no_alloc()) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += backend_buf_exp_size[i];
        }
    } else {
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
    }
    return ret;
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    if (cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: disabling flash attention, FLASH_ATTN_EXT has no backward pass\n", __func__);
        cparams.flash_attn = false;
    }

    // gradients cannot flow through the KV cache, so the attention reads the K and V of the current ubatch directly
    if (n_ubatch == cparams.n_ctx) {
        cparams.training = true;
    } else {
        LLAMA_LOG_WARN("%s: n_ubatch (%u) != n_ctx (%u), the K and V projections will not receive gradients\n", __func__, n_ubatch, cparams.n_ctx);
    }

    // the training graph is different, need to reserve again
    sched_need_reserve = true;
    sched_reserve();

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch_ext                & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.clear();
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            const int32_t   idx = batch.add_token(0);
            const llama_pos pos = pos_ctx + pos_batch;
            if (idx < 0 || !batch.set_token_id(idx, tokens[pos_ctx + pos_batch])) {
                LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
                return;
            }
            batch.set_token_pos(idx, &pos);
            batch.set_output(idx, true);
        }

        if (!balloc->init(batch, model.vocab, true)) {
            LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
            return;
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            invalidate_graph_cache(false);
            if (!gf_res_cache[0].res) {
                gf_res_cache[0].res = std::make_unique<llm_graph_result>(this->graph_max_nodes());
            }
            auto * res = gf_res_cache[0].res.get();

            const auto gparams = graph_params(res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type));

            // the optimizer graph is allocated outside sched, so the next decode must rebuild
            res->reset();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            copy_experts.reset();
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    llama_batch_ext batch(this);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.n_outputs_max               =*/ 0,
        /*.n_outputs_max_per_seq       =*/ 1,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.moe_direct_io               =*/ false,
        /*.moe_slots                   =*/ 0,
        /*.moe_gguf_path               =*/ nullptr,
        /*.moe_pack_dir                =*/ nullptr,
        /*.moe_chunk_max               =*/ 0,
        /*.moe_profile_path            =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.moe_cache_size              =*/ 0,
        /*.moe_cache_cpu_share         =*/ 0.0f,
        /*.kv_host_mib                 =*/ 0,
        /*.kv_hot_mib                  =*/ 0,
        /*.kv_gpu_resident             =*/ -1,
        /*.prefill_min_tokens          =*/ 0,
        /*.prefill_ubatch              =*/ 0,
        /*.cuda_graph_min_free_mib     =*/ -1,
        /*.canonical_arithmetic        =*/ -1,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.ctx_other                   =*/ nullptr,
    };

    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (model->get_split_state_ud.n_devices == 1) {
            LLAMA_LOG_WARN("%s: SPLIT_MODE_TENSOR being used for a single device is not recommended\n", __func__);
        }
    }

    if ((model->hparams.is_mla() || model->arch == LLM_ARCH_DEEPSEEK4 || model->arch == LLM_ARCH_DEEPSEEK41) && params.type_k != params.type_v) {
        LLAMA_LOG_ERROR("%s: model does not support different K (%s) and V (%s) cache types\n", __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
        return nullptr;
    }

    const bool fp8_cache = params.type_k == GGML_TYPE_F8_E4M3 || params.type_v == GGML_TYPE_F8_E4M3;
    // Direct cache consumers do not use the shared attention scaling helpers.
    if (fp8_cache && (model->hparams.is_mla() ||
            model->arch == LLM_ARCH_DEEPSEEK32 ||
            model->arch == LLM_ARCH_DEEPSEEK4 ||
            model->arch == LLM_ARCH_DEEPSEEK41 ||
            model->arch == LLM_ARCH_GLM_DSA ||
            model->arch == LLM_ARCH_GLM5_NEXT ||
            model->arch == LLM_ARCH_DOTS3NOTE ||
            model->arch == LLM_ARCH_MISTRAL_LARGE4 ||
            model->arch == LLM_ARCH_HY_V4 ||
            model->arch == LLM_ARCH_MINIMAX_M3 ||
            model->arch == LLM_ARCH_QWEN4EXP ||
            model->arch == LLM_ARCH_DFLASH)) {
        LLAMA_LOG_ERROR("%s: FP8 cache is not supported for architecture '%s'\n", __func__, llm_arch_name(model->arch));
        return nullptr;
    }

    if (fp8_cache) {
        for (uint32_t il = 0; il < model->hparams.n_layer_all; ++il) {
            if (!model->hparams.has_kv(il)) {
                continue;
            }

            for (ggml_tensor * scale : { model->layers[il].k_cache_s, model->layers[il].v_cache_s }) {
                if (!scale || !scale->data) {
                    continue;
                }

                float value;
                ggml_backend_tensor_get(scale, &value, 0, sizeof(value));
                if (!std::isfinite(value) || value == 0.0f) {
                    LLAMA_LOG_ERROR("%s: FP8 cache scale '%s' must be finite and nonzero\n", __func__, ggml_get_name(scale));
                    return nullptr;
                }
            }
        }
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_k(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_v(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    // router_layer >= 0 means n_layer_nextn is repurposed for a router layer, not real MTP
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        (model->hparams.n_layer_nextn == 0 || model->hparams.router_layer >= 0)) {
        LLAMA_LOG_WARN("%s: context type MTP requested but model doesn't contain MTP layers\n", __func__);
        return nullptr;
    }

    try {
        auto * ctx = new llama_context(*model, params);
        const auto & cparams = ctx->get_cparams();

        if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN && cparams.rope_freq_scale != model->hparams.rope_freq_scale_train) {
            LLAMA_LOG_INFO("%s: custom YaRN scaling detected, re-adjusting n_ctx_train(%u)...\n", __func__, model->hparams.n_ctx_train);
            model->hparams.n_ctx_train = cparams.n_ctx_orig_yarn / cparams.rope_freq_scale;
            LLAMA_LOG_INFO("%s: n_ctx_train adjusted to %u\n", __func__, model->hparams.n_ctx_train);
        }

        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

bool llama_prefill_phase_begin(llama_context * ctx, int32_t n_prompt_tokens) {
    return ctx->enter_prefill_phase(n_prompt_tokens);
}

void llama_prefill_phase_end(llama_context * ctx) {
    ctx->exit_prefill_phase();
}

bool llama_in_prefill_phase(const llama_context * ctx) {
    return ctx->in_prefill_phase();
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

bool llama_get_causal_attn(const llama_context * ctx) {
    return ctx->get_causal_attn();
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_logits();
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

float * llama_get_embeddings_pool_span(llama_context * ctx, int32_t span) {
    ctx->synchronize();

    return ctx->get_embeddings_span(span);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

bool llama_set_embeddings_nextn_dev(llama_context * ctx, bool value) {
    return ctx->set_embeddings_nextn_dev(value);
}

bool llama_get_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, float * out) {
    return ctx->get_h_nextn_rows(row0, n_rows, out);
}

bool llama_set_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, const float * data) {
    return ctx->set_h_nextn_rows(row0, n_rows, data);
}

bool llama_set_ctx_state_src(llama_context * ctx, llama_context * ctx_src) {
    return ctx->set_ctx_state_src(ctx_src);
}

void llama_set_embeddings_layer_inp_dev(llama_context * ctx, bool value) {
    ctx->set_embeddings_layer_inp_dev(value);
}

bool llama_supports_embd_row(const llama_context * ctx) {
    return ctx->supports_embd_row();
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

void llama_set_embeddings_layer_inp_attn(llama_context * ctx, bool value) {
    ctx->set_embeddings_layer_inp_attn(value);
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }

    return ctx->get_memory();
}

bool llama_state_seq_io_supported(const struct llama_context * ctx) {
    return ctx && ctx->get_memory() && ctx->get_memory()->supports_state_io();
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn_ith(i);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize();

    return ctx->get_embeddings_layer_inp(lid);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->clear(data);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    return mem->seq_rm(seq_id, p0, p1);
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

// llama state API

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}
size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

bool llama_recurrent_snapshot_get(llama_context * ctx, llama_seq_id seq_id, std::vector<uint8_t> & out) {
    auto * hybrid = dynamic_cast<llama_memory_hybrid *>(ctx->get_memory());
    if (!hybrid) {
        return false;
    }
    ctx->synchronize();
    try {
        llama_io_write_dummy dummy(false);
        hybrid->get_mem_recr()->state_write(dummy, seq_id, 0);
        out.assign(dummy.n_bytes(), 0);
        llama_io_write_host writer(out.data(), out.size());
        hybrid->get_mem_recr()->state_write(writer, seq_id, 0);
    } catch (const std::exception & err) {
        LLAMA_LOG_WARN("%s: recurrent snapshot save failed: %s\n", __func__, err.what());
        out.clear();
        return false;
    }
    return !out.empty();
}

bool llama_recurrent_snapshot_set(llama_context * ctx, llama_seq_id seq_id, const uint8_t * data, size_t size) {
    auto * hybrid = dynamic_cast<llama_memory_hybrid *>(ctx->get_memory());
    if (!hybrid || !data || !size) {
        return false;
    }
    ctx->synchronize();
    try {
        llama_io_read_host reader(data, size);
        hybrid->get_mem_recr()->state_read(reader, seq_id, 0);
    } catch (const std::exception & err) {
        LLAMA_LOG_WARN("%s: recurrent snapshot restore failed: %s\n", __func__, err.what());
        return false;
    }
    return true;
}

bool llama_attn_seq_rm(llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    if (auto * hidx = dynamic_cast<llama_memory_hybrid_idx *>(ctx->get_memory())) {
        return hidx->seq_rm_attn_only(seq_id, p0, p1);
    }
    auto * hybrid = dynamic_cast<llama_memory_hybrid *>(ctx->get_memory());
    if (!hybrid) {
        return false;
    }
    return hybrid->get_mem_attn()->seq_rm(seq_id, p0, p1);
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

// compat: llama_batch -> llama_batch_ext -> encode/decode

int llama_context::encode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp, model.hparams.n_embd_inp_enc());
    return encode(*compat.batch_ext);
}

int llama_context::decode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp);
    return decode(*compat.batch_ext);
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->decode(batch);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
    LLAMA_LOG_INFO("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

int32_t llama_decode_solospec(llama_context * ctx, llama_batch_ext * batch, llama_adapter_lora * adapter, int32_t depth, bool draft_only) {
    if (!ctx || !batch || !adapter || !llama_solo_layout::valid(depth)) {
        return -1;
    }
    return ctx->decode(*batch, !draft_only, {depth, adapter, draft_only});
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    switch (type) {
        case LLAMA_PROCESS_TYPE_ENCODE: return ctx->encode(*batch);
        case LLAMA_PROCESS_TYPE_DECODE: return ctx->decode(*batch);
        case LLAMA_PROCESS_TYPE_VERIFY: return ctx->decode(*batch, true);
    }
    return -1;
}

int32_t llama_process_moe_draft_verify(llama_context * ctx, llama_batch_ext * batch) {
    ctx->moe.draft_verify.store(true, std::memory_order_relaxed);
    const int32_t ret = ctx->decode(*batch);
    ctx->synchronize();
    ctx->moe.draft_verify.store(false, std::memory_order_relaxed);
    return ret;
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}
