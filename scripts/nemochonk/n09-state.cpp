// Local single-slot diagnostic. Sampling graph nodes adds synchronization and can change fusion.
#include "ggml-backend.h"
#include <openssl/sha.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <vector>

static ggml_backend_sched_eval_callback original;
static void * original_data;

static bool observe(ggml_tensor * t, bool ask, void *) {
    const bool pass = original && original(t, true, original_data);
    const char * name = t->name;
    const bool capture = t->op == GGML_OP_GATED_DELTA_NET || t->op == GGML_OP_SSM_CONV ||
        t->op == GGML_OP_FLASH_ATTN_EXT || t->op == GGML_OP_LIGHTNING_INDEXER ||
        !strncmp(name, "indexer_", 8) || !strncmp(name, "new_state-", 10) || !strncmp(name, "l_out-", 6) ||
        !strcmp(name, "ffn_up-0") || !strcmp(name, "ffn_down-0") || !strcmp(name, "result_output");
    if (ask) {
        return pass || capture;
    }
    if (capture) {
        static const char * path = getenv("N09_STATE");
        static FILE * out = path ? fopen(path, "wx") : nullptr;
        if (!out) {
            abort();
        }
        auto hash = [&](const char * label, ggml_tensor * v, const void * data, size_t size) {
            unsigned char sha[SHA256_DIGEST_LENGTH];
            SHA256(static_cast<const unsigned char *>(data), size, sha);
            fprintf(out, "%s %s %zu ", label, ggml_backend_buffer_name(v->buffer), size);
            for (auto c : sha) {
                fprintf(out, "%02x", c);
            }
            fprintf(out, "\n");
        };
        auto dump = [&](const char * label, ggml_tensor * v) {
            if (!ggml_is_contiguous(v)) {
                return;
            }
            std::vector<unsigned char> data(ggml_nbytes(v));
            ggml_backend_tensor_get(v, data.data(), 0, data.size());
            hash(label, v, data.data(), data.size());
            if (getenv("N09_ACTIVATIONS") && (!strcmp(label, "up_input") || !strcmp(label, "ffn_up-0"))) {
                FILE * file = fopen(label, "ab");
                if (!file || fwrite(data.data(), 1, data.size(), file) != data.size()) {
                    abort();
                }
                fclose(file);
            }
        };
        if (!strcmp(name, "ffn_up-0")) {
            dump("up_input", t->src[t->op == GGML_OP_MUL_MAT ? 1 : 0]);
        }
        dump(!strncmp(name, "node_", 5) ? ggml_op_name(t->op) : name, t);
        if (t->op == GGML_OP_FLASH_ATTN_EXT && t->src[3]) {
            dump("attention_mask", t->src[3]);
        }
        if (t->op == GGML_OP_TOP_K && !strncmp(name, "indexer_top_k-", 14)) {
            // Sparse attention consumes a set. Keep raw IDs above and check effective membership separately.
            auto * scores = t->src[0];
            if (t->type != GGML_TYPE_I32 || scores->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || !ggml_is_contiguous(scores)) {
                abort();
            }
            std::vector<int32_t> ids(ggml_nelements(t));
            std::vector<float> values(ggml_nelements(scores));
            ggml_backend_tensor_get(t, ids.data(), 0, ggml_nbytes(t));
            ggml_backend_tensor_get(scores, values.data(), 0, ggml_nbytes(scores));
            for (int64_t row = 0; row < ggml_nrows(t); ++row) {
                auto first = ids.begin() + row*t->ne[0];
                auto last = first + t->ne[0];
                std::sort(first, last);
                if (*first < 0 || last[-1] >= scores->ne[0] || std::adjacent_find(first, last) != last) {
                    abort();
                }
            }
            hash("indexer_set", t, ids.data(), ggml_nbytes(t));
            for (size_t i = 0; i < ids.size(); ++i) {
                const float score = values[(i/t->ne[0])*scores->ne[0] + ids[i]];
                if (std::isnan(score)) {
                    abort();
                }
                if (score == -INFINITY) {
                    ids[i] = -1;
                }
            }
            hash("indexer_finite", t, ids.data(), ggml_nbytes(t));
        }
        fflush(out);
    }
    return !pass || original(t, false, original_data);
}

extern "C" void ggml_backend_sched_set_eval_callback(ggml_backend_sched_t sched, ggml_backend_sched_eval_callback cb, void * data) {
    static auto set = reinterpret_cast<decltype(&ggml_backend_sched_set_eval_callback)>(dlsym(RTLD_NEXT, "ggml_backend_sched_set_eval_callback"));
    original = cb;
    original_data = data;
    set(sched, observe, nullptr);
}
