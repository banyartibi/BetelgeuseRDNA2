// Diagnostic only. Count exact zeros at the native input to the down projection.
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <vector>

static ggml_backend_sched_eval_callback original;
static void * original_data;

static bool observe(ggml_tensor * t, bool ask, void *) {
    const bool pass = original && original(t, true, original_data);
    const bool capture = !std::strncmp(t->name, "ffn_moe_relu_sqr-", 17) && t->ne[2] == 1;
    if (ask) {
        return pass || capture;
    }
    if (capture) {
        static const char * path = std::getenv("N11_ACTIVITY");
        static FILE * out = path ? std::fopen(path, "wx") : nullptr;
        if (!out || t->type != GGML_TYPE_F32 || t->ne[0] != 4096 || t->ne[1] != 10 || !ggml_is_contiguous(t)) {
            std::abort();
        }
        std::vector<float> data(ggml_nelements(t));
        ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
        std::fprintf(out, "%s", t->name);
        for (int width : {1, 8, 16, 32}) {
            int empty = 0;
            for (size_t i = 0; i < data.size(); i += width) {
                int j = 0;
                while (j < width && data[i + j] == 0) {
                    ++j;
                }
                empty += (j == width);
            }
            std::fprintf(out, " %d", empty);
        }
        std::fprintf(out, "\n");
    }
    return !pass || original(t, false, original_data);
}

extern "C" void ggml_backend_sched_set_eval_callback(ggml_backend_sched_t sched, ggml_backend_sched_eval_callback cb, void * data) {
    static auto set = reinterpret_cast<decltype(&ggml_backend_sched_set_eval_callback)>(dlsym(RTLD_NEXT, "ggml_backend_sched_set_eval_callback"));
    original = cb;
    original_data = data;
    set(sched, observe, nullptr);
}
