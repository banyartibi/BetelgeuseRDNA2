// Local single-slot, greedy Nano audit only. Capture before substituting the teacher's next token.
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>

extern "C" float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    static auto get = reinterpret_cast<decltype(&llama_get_logits_ith)>(dlsym(RTLD_NEXT, "llama_get_logits_ith"));
    static const char * source = std::getenv("N09_TEACHER");
    static FILE * teacher = source ? fopen(source, "rb") : nullptr;
    static const char * path = std::getenv("N09_LOGITS");
    static FILE * out = path ? fopen(path, "wbx") : nullptr;
    const int n = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    float * logits = get(ctx, i);
    if (n != 262144 || !logits || !out || fwrite(logits, sizeof(float), n, out) != size_t(n)) {
        std::abort();
    }
    if (source) {
        int32_t token;
        if (!teacher || fread(&token, sizeof(token), 1, teacher) != 1 || token < 0 || token >= n) {
            std::abort();
        }
        logits[token] = 1e10f;
    }
    return logits;
}
