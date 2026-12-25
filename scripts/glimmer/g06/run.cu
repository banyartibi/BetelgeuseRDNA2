#include "../g04/verify.cuh"
#include "../g04/dflash.h"
#include "basin.cuh"
#include <chrono>
#include <fstream>
#include <sstream>
#include <sys/resource.h>

using namespace g02e;
using namespace g03;
using namespace g04;
using namespace g06;
using tokens = std::vector<llama_token>;
constexpr int mask = 201818;

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void mem_snapshot(const char * tag) {
    size_t free_b = 0, total_b = 0;
    CU(cudaMemGetInfo(&free_b, &total_b));
    long avail_kib = -1, hwm_kib = -1, anon_kib = -1;
    std::string line;
    {
        std::ifstream f("/proc/meminfo");
        while (std::getline(f, line)) {
            if (line.rfind("MemAvailable:", 0) == 0) sscanf(line.c_str(), "MemAvailable: %ld", &avail_kib);
        }
    }
    {
        std::ifstream f("/proc/self/status");
        while (std::getline(f, line)) {
            if (line.rfind("VmHWM:", 0) == 0) sscanf(line.c_str(), "VmHWM: %ld", &hwm_kib);
            else if (line.rfind("RssAnon:", 0) == 0) sscanf(line.c_str(), "RssAnon: %ld", &anon_kib);
        }
    }
    printf("mem tag=%s vram_used_mib=%.2f vram_free_mib=%.2f rss_hwm_mib=%.2f anon_mib=%.2f avail_mib=%.2f\n",
           tag, (total_b - free_b) / mib, free_b / mib, hwm_kib / 1024.0, anon_kib / 1024.0, avail_kib / 1024.0);
}

static tokens tokenize(const llama_vocab * v, const std::string & s, bool bos = false) {
    tokens t(s.size() + 32);
    int n = llama_tokenize(v, s.c_str(), s.size(), t.data(), t.size(), bos, true);
    GGML_ASSERT(n > 0);
    t.resize(n);
    return t;
}

static tokens suffix_for(const llama_vocab * v, const std::string & task) {
    if (task == "math") return tokenize(v, "\nQuestion: Solve 3x + 7 = 28. Show the calculation.\nAnswer:");
    if (task == "code") return tokenize(v, "\nImplement binary search in Python.\n```python\ndef binary_search(arr, target):\n    low, high =");
    if (task == "qa") return tokenize(v, "\nQuestion: What is the capital of France? Answer:");
    if (task == "prose") return tokenize(v, "\nWrite a concise technical explanation of how virtual memory paging works.\nExplanation:");
    if (task == "key") return tokenize(v, "\nQuestion: What is the secret passkey?\nAnswer: The secret passkey is");
    if (task == "key_alpha") return tokenize(v, "\nQuestion: What is passkey alpha?\nAnswer: Passkey alpha is");
    if (task == "key_beta") return tokenize(v, "\nQuestion: What is passkey beta?\nAnswer: Passkey beta is");
    if (task == "key_gamma") return tokenize(v, "\nQuestion: What is passkey gamma?\nAnswer: Passkey gamma is");
    GGML_ABORT("unknown task %s", task.c_str());
}

static tokens make_filler(const llama_vocab * v, int pp, bool multi_needle) {
    tokens result;
    result.reserve(pp + 64);
    for (int i = 0; int(result.size()) < pp; ++i) {
        auto line = tokenize(v, "Record " + std::to_string(i) + ": A scheduler batches queued tokens into contiguous segments while preserving strict causal dependencies across attention windows.\n", i == 0);
        result.insert(result.end(), line.begin(), line.end());
    }
    result.resize(pp);
    if (multi_needle && pp >= 65536) {
        auto n1 = tokenize(v, "\nRemember this fact: passkey alpha is 724913.\n");
        auto n2 = tokenize(v, "\nRemember this fact: passkey beta is 391847.\n");
        auto n3 = tokenize(v, "\nRemember this fact: passkey gamma is 608251.\n");
        std::copy(n1.begin(), n1.end(), result.begin() + pp / 10);
        std::copy(n2.begin(), n2.end(), result.begin() + pp / 2);
        std::copy(n3.begin(), n3.end(), result.begin() + (int64_t(pp) * 9) / 10);
    } else if (pp >= 4096) {
        auto n1 = tokenize(v, "\nRemember this: the secret passkey is 724913.\n");
        std::copy(n1.begin(), n1.end(), result.begin() + pp / 4);
    }
    return result;
}

static tokens make_prompt(const llama_vocab * v, int pp, const std::string & task) {
    tokens result = make_filler(v, pp, false);
    if (task != "key" && pp >= 4096) {
        // Keep exact G05 single-needle only for key.
        result.clear();
        for (int i = 0; int(result.size()) < pp; ++i) {
            auto line = tokenize(v, "Record " + std::to_string(i) + ": A scheduler batches queued tokens into contiguous segments while preserving strict causal dependencies across attention windows.\n", i == 0);
            result.insert(result.end(), line.begin(), line.end());
        }
        result.resize(pp);
    }
    auto tail = suffix_for(v, task);
    std::copy(tail.begin(), tail.end(), result.end() - tail.size());
    return result;
}

// Qwen4 be41e92d7 adaptive controller: expected committed prefix per ms, measured cost EMA, switching penalty.
struct controller {
    static constexpr int widths[] = {1, 2, 4, 6, 8, 10, 12, 15};
    double cost[16] = {}, survival[16] = {}, switch_ms = 0;
    int last = -1, cooldown = 0;
    void update(int width, int accepted, double ms) {
        if (!cost[width]) cost[width] = ms;
        else if (last == width) cost[width] = .92 * cost[width] + .08 * ms;
        else switch_ms = .92 * switch_ms + .08 * std::max(0., ms - cost[width]);
        for (int k = 1; k <= width; ++k) survival[k] = .8 * survival[k] + .2 * (k <= accepted);
        last = width;
    }
    int choose_dflash(const double * p) const {
        if (!cost[15]) return 15;
        double expected = 1., prod = 1., best = cost[0] ? 1. / cost[0] : 0.;
        int selected = cost[0] ? 0 : 15;
        for (int k = 1; k <= 15; ++k) {
            prod *= p[k];
            expected += prod;
            if (!cost[k]) continue;
            double rate = expected / (cost[k] + (last == k ? 0. : .8 * switch_ms));
            if (rate > best) { selected = k; best = rate; }
        }
        return selected;
    }
    int choose_dflash_margin(const double * p, double thresh) const {
        double prod = 1.;
        int keep = 0;
        for (int k = 1; k <= 15; ++k) {
            prod *= p[k];
            if (prod >= thresh) keep = k;
        }
        return keep <= 7 ? 7 : 15;
    }
};

struct session {
    llama_context * ctx;
    const llama_vocab * vocab;
    llama_batch_ext * b;
    int nv;
    controller policy;
    g04_assistant dft;
    double adapt_thresh = 0.25;
    bool gpu_pick = false;
    bool df = false;

    void submit(int pos, const tokens & ids) {
        llama_batch_ext_clear(b);
        for (int i = 0; i < int(ids.size()); ++i) {
            int p = pos + i;
            GGML_ASSERT(llama_batch_ext_add_token(b, 0, ids[i]) == i);
            GGML_ASSERT(llama_batch_ext_set_pos(b, i, &p));
            GGML_ASSERT(llama_batch_ext_set_output_logits(b, i, true));
        }
        int rc = llama_process(ctx, ids.size() > 1 ? LLAMA_PROCESS_TYPE_VERIFY : LLAMA_PROCESS_TYPE_DECODE, b);
        GGML_ASSERT(rc == 0);
        llama_synchronize(ctx);
    }

    llama_token pick(int row) {
        if (gpu_pick) {
            const auto id = llama_get_sampled_token_ith(ctx, row);
            GGML_ASSERT(id >= 0 && id < nv);
            return id;
        }
        auto * logits = llama_get_logits_ith(ctx, row);
        GGML_ASSERT(logits);
        auto * top = std::max_element(logits, logits + nv);
        GGML_ASSERT(std::isfinite(*top));
        return top - logits;
    }

    void rollback(int end) {
        auto mem = llama_get_memory(ctx);
        GGML_ASSERT(llama_memory_seq_rm(mem, 0, end, -1));
        GGML_ASSERT(llama_memory_seq_pos_max(mem, 0) == end - 1);
    }

    double prefill_range(const llama_token * data, int start, int end, int total_for_draft, bool report_inc) {
        double t0 = now_ms(), seg_t0 = t0;
        int seg_n = 0;
        int step_report = (end - start) >= 131072 ? 65536 : 16384;
        for (int i = start; i < end; i += gws.ubatch) {
            int n = std::min(gws.ubatch, end - i);
            llama_batch_ext_clear(b);
            for (int j = 0; j < n; ++j) {
                int p = i + j;
                GGML_ASSERT(llama_batch_ext_add_token(b, 0, data[p]) == j);
                GGML_ASSERT(llama_batch_ext_set_pos(b, j, &p));
                GGML_ASSERT(llama_batch_ext_set_output_logits(b, j, i + n == end && j == n - 1));
            }
            g6basin.begin(i, n, true);
            GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0);
            if (g6basin.pending) {
                llama_synchronize(ctx);
                g6basin.finish(n);
            }
            if (df && total_for_draft > 0) {
                int skip = std::max(0, total_for_draft - 2048 - i);
                if (skip < n) dft.inject(i, n, skip);
            }
            seg_n += n;
            if (report_inc && (seg_n >= step_report || i + n == end)) {
                double now = now_ms();
                printf("inc_pp pos=%d/%d chunk_toks=%d chunk_ms=%.2f chunk_tps=%.2f cum_tps=%.2f\n",
                       i + n, end, seg_n, now - seg_t0, seg_n * 1e3 / (now - seg_t0),
                       (i + n - start) * 1e3 / (now - t0));
                if ((i + n) % (step_report * 2) == 0 || i + n == end) mem_snapshot("pp");
                seg_t0 = now;
                seg_n = 0;
            }
        }
        llama_synchronize(ctx);
        GGML_ASSERT(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == end - 1);
        return now_ms() - t0;
    }

    tokens generate_from_anchor(int pp, llama_token anchor, int limit, const std::string & mode,
                                const tokens & reference, const char * task_tag, double pp_ms) {
        const bool adaptive = mode == "da" || mode == "da2";
        const bool use_df = mode[0] == 'd';
        int fixed = adaptive || mode == "base" ? 0 : std::stoi(mode.substr(1));
        tokens result;
        int rounds = 0, offered = 0, rows = 0, matches = 0;
        int hist[16] = {}, used[16] = {};
        double draft_ms = 0, verify_ms = 0, prop_ms = 0, inj_ms = 0, pick_ms = 0, rb_ms = 0, basin_ms = 0;
        double t1 = now_ms();
        while (int(result.size()) < limit) {
            const int pos = pp + int(result.size());
            int w = adaptive ? 15 : fixed;
            const double start = now_ms();
            tokens ids(1, anchor);
            if (use_df) {
                dft.propose(pos, w, ids);
                if (mode == "da") {
                    w = policy.choose_dflash(dft.confidence);
                    ids.resize(w + 1);
                } else if (mode == "da2") {
                    w = policy.choose_dflash_margin(dft.confidence, adapt_thresh);
                    ids.resize(w + 1);
                }
            }
            double verify = now_ms();
            if (use_df) { draft_ms += verify - start; prop_ms += verify - start; }
            g6basin.begin(pos, int(ids.size()), false);
            submit(pos, ids);
            double post_v = now_ms();
            verify_ms += post_v - verify;
            rows += int(ids.size());
            offered += w;
            result.push_back(anchor);
            int accepted = 0;
            while (true) {
                anchor = pick(accepted);
                if (accepted == w || anchor != ids[accepted + 1] || int(result.size()) >= limit || llama_vocab_is_eog(vocab, result.back())) break;
                ++accepted;
                result.push_back(anchor);
            }
            double post_p = now_ms();
            pick_ms += post_p - post_v;
            if (w) rollback(pos + 1 + accepted);
            double post_r = now_ms();
            rb_ms += post_r - post_p;
            g6basin.finish(accepted + 1);
            double post_b = now_ms();
            basin_ms += post_b - post_r;
            if (use_df) {
                const double inject_start = now_ms();
                policy.update(w, accepted, post_v - verify);
                dft.inject(pos, accepted + 1);
                double dt = now_ms() - inject_start;
                draft_ms += dt;
                inj_ms += dt;
            }
            ++rounds;
            ++hist[accepted];
            ++used[w];
            if (llama_vocab_is_eog(vocab, result.back())) break;
        }
        double total = now_ms() - t1;
        for (size_t i = 0; i < std::min(result.size(), reference.size()); ++i) matches += result[i] == reference[i];
        size_t prefix = 0;
        while (prefix < std::min(reference.size(), result.size()) && reference[prefix] == result[prefix]) ++prefix;
        std::vector<char> text(16384);
        int n = llama_detokenize(vocab, result.data(), result.size(), text.data(), text.size(), false, true);
        GGML_ASSERT(n >= 0);
        // Flatten newlines in text for clean single-line log grepping.
        for (int i = 0; i < n; ++i) if (text[i] == '\n' || text[i] == '\r') text[i] = ' ';
        printf("task=%s mode=%s pp=%d pp_ms=%.3f pp_tps=%.3f emitted=%zu ms=%.3f tps=%.3f rounds=%d proposed=%d accepted=%zu commit=%.3f draft_ms=%.3f prop_ms=%.3f inj_ms=%.3f verify_ms=%.3f pick_ms=%.3f rb_ms=%.3f basin_ms=%.3f rows=%d matches=%d/%zu exact=%d prefix=%zu hist=",
               task_tag, mode.c_str(), pp, pp_ms, pp_ms > 0 ? pp * 1e3 / pp_ms : 0.0,
               result.size(), total, result.size() * 1e3 / total, rounds, offered, result.size() - rounds,
               double(result.size()) / rounds, draft_ms, prop_ms, inj_ms, verify_ms, pick_ms, rb_ms, basin_ms,
               rows, matches, reference.size(), reference.empty() ? -1 : int(reference == result), prefix);
        for (int i = 0; i <= 15; ++i) if (hist[i]) printf("%d:%d,", i, hist[i]);
        printf(" widths=");
        for (int i = 0; i <= 15; ++i) if (used[i]) printf("%d:%d,", i, used[i]);
        if (prefix < std::min(reference.size(), result.size())) printf(" mismatch=%d/%d", reference[prefix], result[prefix]);
        printf("\ntext=%.*s\n", n, text.data());
        return result;
    }

    tokens run_full(tokens & input, int limit, const std::string & mode, const tokens & reference, const char * task_tag, bool report_inc = false) {
        if (df) llama_memory_clear(llama_get_memory(dft.ctx), true);
        llama_memory_clear(llama_get_memory(ctx), true);
        g6basin.reset();
        const int pp = int(input.size());
        double pp_ms = prefill_range(input.data(), 0, pp, pp, report_inc);
        llama_token anchor = pick(-1);
        return generate_from_anchor(pp, anchor, limit, mode, reference, task_tag, pp_ms);
    }

    // Save/restore target SWA state (global KV is external in BasinKV) + draft SWA state for zero-reprefill probes.
    void probe_on_prefix(int prefix_len, const std::vector<uint8_t> & tgt_snap, const std::vector<uint8_t> & dft_snap,
                         const std::string & task, const std::string & modes_csv, int limit) {
        auto sfx = suffix_for(vocab, task);
        tokens reference;
        std::stringstream modes(modes_csv);
        std::string mode;
        while (std::getline(modes, mode, ',')) {
            // Restore exact prefix state on target SWA, BasinKV, and draft SWA.
            g6basin.truncate(prefix_len);
            size_t rt = llama_state_seq_set_data(ctx, tgt_snap.data(), tgt_snap.size(), 0);
            GGML_ASSERT(rt == tgt_snap.size());
            GGML_ASSERT(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == prefix_len - 1);
            if (df) {
                size_t rd = llama_state_seq_set_data(dft.ctx, dft_snap.data(), dft_snap.size(), 0);
                GGML_ASSERT(rd == dft_snap.size());
                GGML_ASSERT(llama_memory_seq_pos_max(llama_get_memory(dft.ctx), 0) == prefix_len - 1);
            }
            // Append suffix tokens cleanly (<= 64 tokens, always single batch!).
            GGML_ASSERT(int(sfx.size()) <= gws.ubatch);
            double t0 = now_ms();
            llama_batch_ext_clear(b);
            for (int j = 0; j < int(sfx.size()); ++j) {
                int p = prefix_len + j;
                GGML_ASSERT(llama_batch_ext_add_token(b, 0, sfx[j]) == j);
                GGML_ASSERT(llama_batch_ext_set_pos(b, j, &p));
                GGML_ASSERT(llama_batch_ext_set_output_logits(b, j, j == int(sfx.size()) - 1));
            }
            g6basin.begin(prefix_len, int(sfx.size()), true);
            GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0);
            if (g6basin.pending) {
                llama_synchronize(ctx);
                g6basin.finish(int(sfx.size()));
            }
            if (df) dft.inject(prefix_len, int(sfx.size()), 0);
            llama_synchronize(ctx);
            double sfx_ms = now_ms() - t0;
            llama_token anchor = pick(-1);
            auto out = generate_from_anchor(prefix_len + int(sfx.size()), anchor, limit, mode, reference, task.c_str(), sfx_ms);
            if (mode == "base") reference = out;
        }
        // Restore exact prefix state before resuming prefill.
        g6basin.truncate(prefix_len);
        size_t rt = llama_state_seq_set_data(ctx, tgt_snap.data(), tgt_snap.size(), 0);
        GGML_ASSERT(rt == tgt_snap.size());
        if (df) {
            size_t rd = llama_state_seq_set_data(dft.ctx, dft_snap.data(), dft_snap.size(), 0);
            GGML_ASSERT(rd == dft_snap.size());
        }
    }

    void teacher(int pp, int limit, const std::string & task) {
        GGML_ASSERT(df && !gpu_pick && limit >= 2);
        const auto input = make_prompt(vocab, pp, task);
        auto reset = [&]() {
            llama_memory_clear(llama_get_memory(dft.ctx), true);
            llama_memory_clear(llama_get_memory(ctx), true);
            g6basin.reset();
            prefill_range(input.data(), 0, pp, pp, false);
            return pick(-1);
        };
        tokens reference(1, reset());
        std::vector<float> logits(size_t(limit - 1) * nv);
        for (int i = 0; i + 1 < limit; ++i) {
            g6basin.begin(pp + i, 1, false);
            submit(pp + i, {reference.back()});
            reference.push_back(pick(0));
            std::copy_n(llama_get_logits_ith(ctx, 0), nv, logits.data() + size_t(i) * nv);
            g6basin.finish(1);
        }
        for (int replay = 0; replay < 2; ++replay) {
            GGML_ASSERT(reset() == reference.front());
            int mismatches = 0, first = -1, first_delta = -1, rounds = 0;
            float peak = 0;
            double verify_ms = 0;
            for (int i = 0; i + 1 < limit;) {
                const int pos = pp + i;
                tokens ids(1, reference[i]);
                if (replay == 0) {
                    dft.propose(pos, 15, ids);
                    ids.resize(1 + policy.choose_dflash_margin(dft.confidence, adapt_thresh));
                } else {
                    ids.assign(reference.begin() + i, reference.begin() + std::min(i + 8, limit - 1));
                }
                const double begin = now_ms();
                g6basin.begin(pos, int(ids.size()), false);
                submit(pos, ids);
                verify_ms += now_ms() - begin;
                ++rounds;
                int n = 0;
                // Compare only rows with the exact ordinary prefix, even after a different argmax.
                while (n < int(ids.size()) && i + 1 < limit && ids[n] == reference[i]) {
                    const float * a = logits.data() + size_t(i) * nv;
                    const float * b = llama_get_logits_ith(ctx, n);
                    const auto got = pick(n);
                    const auto want = reference[++i];
                    float delta = 0;
                    for (int v = 0; v < nv; ++v) {
                        GGML_ASSERT(std::isfinite(a[v]) && std::isfinite(b[v]));
                        delta = std::max(delta, fabsf(a[v] - b[v]));
                    }
                    if (delta && first_delta < 0) first_delta = i;
                    if (got != want) {
                        if (first < 0) first = i;
                        ++mismatches;
                    }
                    if (got != want || i <= 2 || i == 86) {
                        printf("teacher pos=%d rows=%zu row=%d max_abs=%.8g want=%d got=%d base=%.6f/%.6f verify=%.6f/%.6f\n",
                               i, ids.size(), n, delta, want, got, a[want], a[got], b[want], b[got]);
                    }
                    peak = std::max(peak, delta);
                    ++n;
                }
                if (n < int(ids.size())) rollback(pos + n);
                g6basin.finish(n);
                if (!replay) dft.inject(pos, n);
            }
            printf("teacher mode=%s task=%s compared=%d first_delta=%d max_abs=%.8g first_argmax=%d mismatches=%d verify_ms=%.3f\n",
                   replay ? "fixed8" : "da2", task.c_str(), limit - 1, first_delta, peak, first, mismatches, verify_ms / rounds);
            if (getenv("G06_ASSERT_PARITY")) GGML_ASSERT(first_delta < 0);
        }
    }

    // Debug top-5 logits at mismatch positions for Phase F prose investigation.
    void prose_debug(int pp, int limit) {
        auto input = make_prompt(vocab, pp, "prose");
        auto run_and_dump = [&](const std::string & mode, std::vector<std::pair<int, std::string>> & trace) {
            if (df) llama_memory_clear(llama_get_memory(dft.ctx), true);
            llama_memory_clear(llama_get_memory(ctx), true);
            g6basin.reset();
            prefill_range(input.data(), 0, pp, pp, false);
            llama_token anchor = pick(-1);
            tokens result;
            const bool use_df = mode[0] == 'd';
            const bool adaptive = mode == "da2";
            int fixed = adaptive || mode == "base" ? 0 : std::stoi(mode.substr(1));
            while (int(result.size()) < limit) {
                const int pos = pp + int(result.size());
                int w = adaptive ? 15 : fixed;
                tokens ids(1, anchor);
                if (use_df) {
                    dft.propose(pos, w, ids);
                    if (adaptive) { w = policy.choose_dflash_margin(dft.confidence, adapt_thresh); ids.resize(w + 1); }
                }
                g6basin.begin(pos, int(ids.size()), false);
                submit(pos, ids);
                result.push_back(anchor);
                int accepted = 0;
                while (true) {
                    anchor = pick(accepted);
                    auto * logits = llama_get_logits_ith(ctx, accepted);
                    if (logits && int(result.size()) >= 80 && int(result.size()) <= 92) {
                        std::vector<int> idx(5, 0);
                        std::vector<float> vals(5, -1e30f);
                        for (int i = 0; i < nv; ++i) {
                            if (logits[i] > vals[4]) {
                                vals[4] = logits[i]; idx[4] = i;
                                for (int k = 4; k > 0 && vals[k] > vals[k - 1]; --k) {
                                    std::swap(vals[k], vals[k - 1]); std::swap(idx[k], idx[k - 1]);
                                }
                            }
                        }
                        char buf[256];
                        snprintf(buf, sizeof(buf), "batch=%zu row=%d w=%d top=%d:%.6f %d:%.6f %d:%.6f",
                                 ids.size(), accepted, w, idx[0], vals[0], idx[1], vals[1], idx[2], vals[2]);
                        trace.push_back({int(result.size()), std::string(buf)});
                    }
                    if (accepted == w || anchor != ids[accepted + 1] || int(result.size()) >= limit || llama_vocab_is_eog(vocab, result.back())) break;
                    ++accepted;
                    result.push_back(anchor);
                }
                if (w) rollback(pos + 1 + accepted);
                g6basin.finish(accepted + 1);
                if (use_df) dft.inject(pos, accepted + 1);
                if (llama_vocab_is_eog(vocab, result.back())) break;
            }
            return result;
        };
        std::vector<std::pair<int, std::string>> tb, td;
        auto rb = run_and_dump("base", tb);
        auto rd = run_and_dump("da2", td);
        size_t prefix = 0;
        while (prefix < std::min(rb.size(), rd.size()) && rb[prefix] == rd[prefix]) ++prefix;
        printf("prose_debug len=%zu/%zu prefix=%zu\n", rb.size(), rd.size(), prefix);
        for (size_t i = 0; i < tb.size(); ++i) {
            if (tb[i].first >= int(prefix) - 2 && tb[i].first <= int(prefix) + 2)
                printf("  base pos=%d %s tok=%d\n", tb[i].first, tb[i].second.c_str(), rb[tb[i].first]);
        }
        for (size_t i = 0; i < td.size(); ++i) {
            if (td[i].first >= int(prefix) - 2 && td[i].first <= int(prefix) + 2)
                printf("  da2  pos=%d %s tok=%d\n", td[i].first, td[i].second.c_str(), rd[td[i].first]);
        }
    }
};

int main(int argc, char ** argv) {
    if (argc != 9 && argc != 10) {
        fprintf(stderr, "usage: run target.gguf draft.gguf|- pp tg task modes spill ubatch [draft_ngl]\n");
        return 1;
    }
    setbuf(stdout, nullptr);
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);
    setenv("BEL_GRAPH_CACHE_SLOTS", "4", 0);
    const int pp = std::stoi(argv[3]), tg = std::stoi(argv[4]);
    gws.gate_spill = getenv("G05_GATE_SPILL") != nullptr;
    gws.offload = std::stoi(argv[7]);
    gws.ubatch = std::stoi(argv[8]);
    GGML_ASSERT(pp >= 64 && pp <= 1048576 && tg > 0 && tg <= 2048 && gws.offload >= 0 && gws.offload <= 170 && gws.ubatch >= 64 && gws.ubatch <= 2048);
    auto * model = open_model(argv[1], false, false);
    auto * vocab = llama_model_get_vocab(model);
    GGML_ASSERT(llama_vocab_n_tokens(vocab) == 202048 && !strcmp(llama_vocab_get_text(vocab, mask), "<|reserved_special_token_1818|>"));
    mem_snapshot("model");
    residency data;
    double capacity = 11445. - 11.30 * std::min(104, gws.offload) - (gws.gate_spill ? 11. : 55.) * std::max(0, gws.offload - 104);
    if (const char * cap_s = getenv("G04_ARENA_MIB")) capacity = atof(cap_s);
    data.load(model, false, g04_matmul, size_t(capacity * mib), g04_place);
    gws.init(data);
    mem_snapshot("packed");
    const bool df = argc == 10;
    auto cp = llama_context_default_params();
    cp.n_ctx = std::max(4096, pp + tg + 256);
    cp.swa_full = false;
    cp.n_batch = cp.n_ubatch = gws.ubatch;
    cp.n_threads = cp.n_threads_batch = 6;
    cp.n_outputs_max = cp.n_outputs_max_per_seq = df ? 16 : 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_Q4_0;
    if (const char * bits = getenv("G03_BASIN")) {
        g6basin.init(model, cp.n_ctx, std::stoi(bits), g6_stage_kv);
        mem_snapshot("basin");
    }
    llama_sampler_seq_config greedy = {};
    if (getenv("G05_GPU_PICK")) {
        greedy.sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(greedy.sampler, llama_sampler_init_greedy());
        cp.samplers = &greedy;
        cp.n_samplers = 1;
    }
    auto * ctx = llama_init_from_model(model, cp);
    GGML_ASSERT(ctx);
    mem_snapshot("context");
    session s{ctx, vocab, llama_batch_ext_init(ctx), llama_vocab_n_tokens(vocab), {}, {}, 0.25, greedy.sampler != nullptr, df};
    printf("gpu_pick=%d gate_spill=%d ubatch=%d n_ctx=%u\n", s.gpu_pick, gws.gate_spill, gws.ubatch, cp.n_ctx);
    if (const char * th = getenv("G04_ADAPT_THRESH")) s.adapt_thresh = atof(th);
    if (df) {
        s.dft.init(argv[2], ctx, std::stoi(argv[9]));
        mem_snapshot("draft");
    }
    // Warmup both ordinary and speculative shapes (and BasinKV commit path).
    auto warm = make_prompt(vocab, 64, "qa");
    s.run_full(warm, 3, "base", {}, "warm");
    if (df && getenv("G04_WARM_DF")) s.run_full(warm, 3, "d15", {}, "warm");
    mem_snapshot("post_warm");

    if (getenv("G06_PREFLIGHT")) {
        printf("PREFLIGHT_OK pp=%d n_ctx=%u\n", pp, cp.n_ctx);
    } else if (getenv("G06_TEACHER")) {
        s.teacher(pp, tg, argv[5]);
    } else if (getenv("G06_PROSE_DEBUG")) {
        s.prose_debug(pp, tg);
    } else if (const char * ckpts_env = getenv("G06_CKPTS")) {
        // Single continuous prefill with snapshot/rollback probes at each checkpoint!
        std::vector<int> ckpts;
        std::stringstream cs(ckpts_env);
        std::string tok;
        while (std::getline(cs, tok, ',')) ckpts.push_back(std::stoi(tok));
        GGML_ASSERT(!ckpts.empty() && ckpts.back() <= pp);
        const bool multi_needle = getenv("G06_MULTI_NEEDLE") != nullptr;
        auto filler = make_filler(vocab, pp, multi_needle);
        if (df) llama_memory_clear(llama_get_memory(s.dft.ctx), true);
        llama_memory_clear(llama_get_memory(ctx), true);
        g6basin.reset();
        int cur = 0;
        const std::string modes_csv = argv[6];
        for (int ck : ckpts) {
            printf("=== PREFILL %d -> %d ===\n", cur, ck);
            // Note: draft only needs final 2048 tokens before ck (always cleared & refreshed if jump > 2048).
            if (df && ck - cur > 0) llama_memory_clear(llama_get_memory(s.dft.ctx), true);
            double seg_ms = s.prefill_range(filler.data(), cur, ck, ck, true);
            printf("ckpt_prefill_done pos=%d seg_toks=%d seg_ms=%.2f seg_tps=%.2f\n",
                   ck, ck - cur, seg_ms, (ck - cur) * 1e3 / seg_ms);
            cur = ck;
            mem_snapshot("ckpt_pre");
            size_t tsz = llama_state_seq_get_size(ctx, 0);
            std::vector<uint8_t> tgt_snap(tsz);
            GGML_ASSERT(llama_state_seq_get_data(ctx, tgt_snap.data(), tsz, 0) == tsz);
            std::vector<uint8_t> dft_snap;
            if (df) {
                size_t dsz = llama_state_seq_get_size(s.dft.ctx, 0);
                dft_snap.resize(dsz);
                GGML_ASSERT(llama_state_seq_get_data(s.dft.ctx, dft_snap.data(), dsz, 0) == dsz);
                printf("snap_sizes tgt_swa_mib=%.2f dft_swa_mib=%.2f\n", tsz / mib, dsz / mib);
            } else {
                printf("snap_sizes tgt_swa_mib=%.2f\n", tsz / mib);
            }
            const char * tasks_str = (ck == ckpts.back() && getenv("G06_FINAL_TASKS")) ? getenv("G06_FINAL_TASKS") : argv[5];
            std::stringstream ts(tasks_str);
            std::string task;
            while (std::getline(ts, task, ',')) {
                int lim = (ck == ckpts.back() && getenv("G06_FINAL_TG")) ? atoi(getenv("G06_FINAL_TG")) : tg;
                s.probe_on_prefix(ck, tgt_snap, dft_snap, task, modes_csv, lim);
            }
            mem_snapshot("ckpt_post");
        }
    } else {
        std::stringstream tasks(argv[5]);
        std::string task;
        while (std::getline(tasks, task, ',')) {
            auto input = make_prompt(vocab, pp, task);
            tokens reference;
            std::stringstream modes(argv[6]);
            std::string mode;
            while (std::getline(modes, mode, ',')) {
                auto out = s.run_full(input, tg, mode, reference, task.c_str(), pp >= 65536);
                if (mode == "base") reference = out;
                mem_snapshot("post_mode");
            }
        }
    }

    s.dft.release();
    llama_batch_ext_free(s.b);
    llama_free(ctx);
    if (greedy.sampler) llama_sampler_free(greedy.sampler);
    g6basin.release();
    gws.release();
    llama_model_free(model);
    llama_backend_free();
    rusage r{};
    getrusage(RUSAGE_SELF, &r);
    printf("peak_rss_mib=%.2f\n", r.ru_maxrss / 1024.0);
}
