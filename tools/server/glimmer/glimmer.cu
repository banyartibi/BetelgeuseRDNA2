#include "glimmer.h"
#include "ngram-map.h"
#include "phases.h"
#include "gguf.h"
#include "g04/verify.cuh"
#include "g04/dflash.h"
#include "g06/basin.cuh"
#include "g10/iq3_spill.cuh"
#include "ggml-backend.h"
#include <sys/mman.h>
#include <unordered_set>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <sys/stat.h>

using namespace g02e;
using namespace g03;
using namespace g04;
using namespace g06;
using namespace g10;
using tokens = std::vector<llama_token>;
void llama_internal_glimmer_reserve(llama_context * ctx, uint32_t rows);
void llama_internal_ctx_invalidate_scheduler(llama_context * ctx);
constexpr int mask = 201818;

// Test a block in parallel, then resolve improvements in token order to keep the first maximum.
static const float * first_max(const float * begin, const float * end) {
    const float * best = begin;
    while (end - begin >= 16) {
        unsigned better = 0;
        for (int i = 0; i < 16; ++i) better |= begin[i] > *best;
        if (better) {
            for (int i = 0; i < 16; ++i) {
                if (begin[i] > *best) best = begin + i;
            }
        }
        begin += 16;
    }
    for (; begin != end; ++begin) {
        if (*begin > *best) best = begin;
    }
    return best;
}

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Qwen4 be41e92d7 adaptive controller: expected committed prefix per ms, measured cost EMA, switching penalty.
struct controller {
    double cost[16] = {}, switch_ms = 0;
    int last = -1;
    void update(int width, double ms) {
        if (!cost[width]) cost[width] = ms;
        else if (last == width) cost[width] = .92 * cost[width] + .08 * ms;
        else switch_ms = .92 * switch_ms + .08 * std::max(0., ms - cost[width]);
        last = width;
    }
    int choose_dflash(const double * p) const {
        if (!cost[15]) return 15;
        if (!cost[7]) return 7;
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

namespace {
// The MT12 kernels and BasinKV callbacks share device workspace.
std::mutex workspace_mutex;

void check_file(const std::string & path, int64_t bytes, const char * description) {
    struct stat st{};
    if (stat(path.c_str(), &st) || st.st_size != bytes) {
        throw std::runtime_error(std::string("expected ") + description + ": " + path);
    }
}

#if GLIMMER_HIP
double file_mib(const std::string & path) {
    struct stat st{};
    return stat(path.c_str(), &st) ? 0. : st.st_size / mib;
}

// VRAM this process may use: the card minus what the desktop holds, or minus desktop_mib if that is
// more, so the desktop can still grow. hipMemGetInfo ignores other processes; the kernel driver does not.
double vram_budget_mib(int device, double desktop_mib) {
    size_t free_b = 0, total_b = 0;
    CU(cudaMemGetInfo(&free_b, &total_b));
    double total = total_b / mib, used = (total_b - free_b) / mib;
    char pci[64] = {};
    if (hipDeviceGetPCIBusId(pci, sizeof(pci), device) == hipSuccess) {
        const std::string dir = std::string("/sys/bus/pci/devices/") + pci;
        std::ifstream ft(dir + "/mem_info_vram_total"), fu(dir + "/mem_info_vram_used");
        size_t t = 0, u = 0;
        // our own HIP context already holds about 200 MiB of the used figure
        if (ft >> t && fu >> u && t > u) { total = t / mib; used = std::max(0., u / mib - 200); }
    }
    return total - std::max(used, desktop_mib);
}
#endif

void save_state(llama_context * ctx, std::vector<uint8_t> & data) {
    data.resize(llama_state_seq_get_size(ctx, 0));
    GGML_ASSERT(llama_state_seq_get_data(ctx, data.data(), data.size(), 0) == data.size());
}

void restore_state(llama_context * ctx, const std::vector<uint8_t> & data) {
    GGML_ASSERT(llama_state_seq_set_data(ctx, data.data(), data.size(), 0) == data.size());
}
} // namespace

static llama_model * open_model_iq3(const char * path, const std::vector<std::string> & spill_names, bool all_cpu = false) {
    llama_backend_init();
    auto mp = llama_model_default_params();
    std::map<std::string, std::vector<int>> by_kind;
    for (const auto & n : spill_names) {
        int layer = 0;
        char kind[64] = {};
        if (sscanf(n.c_str(), "blk.%d.%63s", &layer, kind) == 2) by_kind[kind].push_back(layer);
    }
    std::vector<std::unique_ptr<std::string>> patterns;
    std::vector<llama_model_tensor_buft_override> rules;
    auto add_rule = [&](const std::string & pat) {
        patterns.push_back(std::make_unique<std::string>(pat));
        rules.push_back({patterns.back()->c_str(), ggml_backend_cpu_buffer_type()});
    };
    if (all_cpu) {
        add_rule("^.*$");
        rules.push_back({nullptr, nullptr});
        mp.tensor_buft_overrides = rules.data();
        mp.load_mode = LLAMA_LOAD_MODE_MMAP;
        mp.n_gpu_layers = 0;
        return llama_model_load_from_file(path, mp);
    }
    add_rule("^token_embd\\.weight$");
    for (auto & kv : by_kind) {
        std::string kind = kv.first;
        for (auto & ch : kind) if (ch == '.') ch = ';';
        // kind like attn_q.weight -> attn_q;.weight (semicolon placeholder replaced below)
        std::string pat = "^blk\\.(";
        for (size_t i = 0; i < kv.second.size(); ++i) {
            if (i) pat += "|";
            pat += std::to_string(kv.second[i]);
        }
        pat += ")\\.";
        for (char ch : kind) {
            if (ch == ';') pat += "\\.";
            else pat += ch;
        }
        pat += "$";
        add_rule(pat);
    }
    rules.push_back({nullptr, nullptr});
    mp.tensor_buft_overrides = rules.data();
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.n_gpu_layers = 53;
    return llama_model_load_from_file(path, mp);
}

struct glimmer_engine::impl {
    std::unique_lock<std::mutex> owner{workspace_mutex, std::try_to_lock};
    residency data;
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    llama_adapter_lora * adapter = nullptr;
    llama_batch_ext * b = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_sampler_seq_config greedy = {};
    g04_assistant dft;
    int nv = 202048;
    int capacity = 0;
    std::string mode;
    std::string draft_name = "none";
    int basin_bits = 0;
    bool ngram = false;
    bool trace = false;
    bool df = false;
    bool gpu_pick = false;
    bool cached_greedy = false;
    bool workspace = false;
    bool split = false;
    bool iq3 = false;
    int iq3_ubatch = 0;
    uint64_t iq3_total_iq3_bytes = 0;
    uint64_t iq3_resident_bytes = 0;
    std::vector<std::string> iq3_spill_names;
    int mmproj_mode = 0;
    struct mig_tensor {
        ggml_tensor * t = nullptr;
        ggml_backend_buffer_t cpu_buf = nullptr;
        void * cpu_ptr = nullptr;
        size_t bytes = 0;
        size_t group_off = 0;
        std::string name;
    };
    struct mig_group {
        std::vector<int> idxs;
        ggml_backend_buffer_t gpu_buf = nullptr;
        size_t bytes = 0;
        bool evicted = false;
    };
    std::vector<mig_tensor> mig_target;
    std::vector<mig_tensor> mig_draft;
    std::vector<mig_group> mig_target_groups;
    std::vector<mig_group> mig_draft_groups;
    bool dyn_active = false;
    bool draft_released = false;
    std::string draft_path_store;
    std::vector<uint8_t> draft_saved_state;
    int prefill_ubatch_rows = 0;
    std::atomic<int> t_mm_phase{0};
    std::atomic<int> t_mm_backend{0};
    std::atomic<int> t_mm_idx{0};
    std::atomic<int> t_mm_total{0};
    std::atomic<int> t_mm_tokens{0};
    std::atomic<double> t_mm_phase_start{0.0};
    std::atomic<double> t_mm_pre_total{0.0}, t_mm_evict_total{0.0}, t_mm_load_total{0.0};
    std::atomic<double> t_mm_encode_total{0.0}, t_mm_unload_total{0.0}, t_mm_restore_total{0.0};
    std::atomic<double> t_mm_last_pre{0.0}, t_mm_last_evict{0.0}, t_mm_last_load{0.0};
    std::atomic<double> t_mm_last_encode{0.0}, t_mm_last_unload{0.0}, t_mm_last_restore{0.0};
    std::atomic<uint64_t> t_mm_images{0}, t_mm_gpu_enc{0}, t_mm_cpu_enc{0}, t_mm_cache_hits{0};
    std::atomic<uint64_t> t_mm_evicted_bytes{0};
    std::atomic<double> t_mm_vram_free{0.0};
    u32 * extra = nullptr;
    static constexpr int small_batch = 64;
    tokens prefix, continuation;
    std::vector<glimmer_media> prefix_media;
    llama_token first = LLAMA_TOKEN_NULL;
    std::vector<uint8_t> target_state, draft_state;

    // Static compression / KV residency snapshots set once in init().
    std::string draft_type = "none";
    uint64_t s_mt12_raw_bytes = 0;
    uint64_t s_mt12_stored_bytes = 0;
    uint64_t s_mt12_pinned_bytes = 0;
    uint64_t s_mt12_arena_bytes = 0;
    uint64_t s_mt12_arena_slack_bytes = 0;
    uint64_t s_mt12_packed_tensors = 0;
    int s_spilled_tensors = 0;
    int s_dma_slots = 0;
    uint64_t s_dma_stage_bytes = 0;
    bool s_zip_verify = false;
    int s_basin_hot_len = 0;
    int s_basin_layers = 0;
    uint64_t s_basin_gpu_hot_bytes = 0;
    uint64_t s_basin_gpu_index_bytes = 0;
    uint64_t s_basin_gpu_meta_bytes = 0;
    uint64_t s_basin_gpu_total_bytes = 0;
    uint64_t s_basin_host_pinned_bytes = 0;

    // Lock-free telemetry counters updated at chunk/round boundaries.
    std::atomic<int> t_phase{0}; // 0=idle, 1=prefill, 2=decode
    std::atomic<int> t_pos{0};
    std::atomic<int> t_ubatch{0};
    std::atomic<int> t_promoted{0};
    std::atomic<int> t_last_width{0};
    std::atomic<int> t_last_drafter{0}; // 0=base, 1=dflash, 2=solo, 3=ngram
    std::atomic<int> t_last_token_phase{0}; // glimmer_phases::phase
    std::atomic<uint64_t> t_requests{0};
    std::atomic<uint64_t> t_prompt_tokens_total{0};
    std::atomic<uint64_t> t_prompt_cached_total{0};
    std::atomic<uint64_t> t_continuation_reuses{0};
    std::atomic<uint64_t> t_emitted_total{0};
    std::atomic<uint64_t> t_current_generated{0};
    std::atomic<uint64_t> t_reasoning_tokens_total{0};
    std::atomic<uint64_t> t_output_tokens_total{0};
    std::atomic<uint64_t> t_rounds_total{0};
    std::atomic<uint64_t> t_proposed_total{0};
    std::atomic<uint64_t> t_accepted_total{0};
    std::atomic<uint64_t> t_ngram_rounds_total{0};
    std::atomic<double> t_prompt_ms_total{0.0};
    std::atomic<double> t_decode_ms_total{0.0};
    std::atomic<double> t_proposal_ms_total{0.0};
    std::atomic<double> t_verify_ms_total{0.0};
    std::atomic<double> t_reasoning_ms_total{0.0};
    std::atomic<double> t_output_ms_total{0.0};
    std::atomic<double> t_rolling_decode_tps{0.0};
    std::atomic<double> t_rolling_prefill_tps{0.0};
    std::atomic<double> t_last_round_tps{0.0};
    std::atomic<double> t_last_prefill_tps{0.0};
    std::atomic<double> t_last_req_prompt_tps{0.0};
    std::atomic<double> t_last_req_decode_tps{0.0};
    std::atomic<int> t_last_req_generated{0};
    std::atomic<int> t_last_prompt_tokens{0};
    std::atomic<int> t_last_cached_tokens{0};
    std::atomic<int> t_last_prefill_done{0};
    std::atomic<int> t_last_committed{0};
    std::atomic<double> t_last_proposal_ms{0.0};
    std::atomic<double> t_last_verify_ms{0.0};
    std::atomic<double> t_last_round_ms{0.0};
    std::atomic<double> t_last_free_mib{0.0};

    static void atomic_add(std::atomic<double> & dst, double delta) {
        double cur = dst.load(std::memory_order_relaxed);
        while (!dst.compare_exchange_weak(cur, cur + delta, std::memory_order_relaxed)) {}
    }

    ~impl() {
        if (!owner.owns_lock()) return;
        if (!mig_target_groups.empty() || !mig_draft_groups.empty()) {
            CU(cudaDeviceSynchronize());
            for (auto & g : mig_target_groups) if (g.gpu_buf) ggml_backend_buffer_free(g.gpu_buf);
            for (auto & g : mig_draft_groups) if (g.gpu_buf) ggml_backend_buffer_free(g.gpu_buf);
            mig_target_groups.clear();
            mig_draft_groups.clear();
        }
        if (g6basin.pending) g6basin.check(g6basin.pool.sync_background());
        dft.release();
        if (b) llama_batch_ext_free(b);
        if (ctx) llama_free(ctx);
        if (greedy.sampler) llama_sampler_free(greedy.sampler);
        if (adapter) llama_adapter_lora_free(adapter);
        g6basin.release();
        if (extra) CU(cudaFree(extra));
        if (iq3) {
            g10ws.release();
        } else if (workspace) {
            gws.release();
            gws = g04_workspace{};
        }
        if (model) llama_model_free(model);
    }

    void init(const std::string & path, int capacity, const glimmer_config & cfg) {
        if (!owner.owns_lock()) throw std::runtime_error("only one Glimmer engine is supported");
        mode = cfg.mode;
        mmproj_mode = cfg.mmproj_mode;
        ngram = cfg.ngram;
        trace = cfg.trace;
        this->capacity = capacity;
        const bool solo = mode == "solo";
        df = mode == "da" || mode == "da2" || mode == "agent";
        if (!df && !solo && mode != "base") throw std::runtime_error("invalid --glimmer-mode (expected base, da2, agent, solo, or da)");
        if (capacity < 256 || capacity > 1056768) throw std::runtime_error("Glimmer needs -c 256..1056768");
        const auto & draft = cfg.draft_path;
        if (cfg.basin_bits != 0 && cfg.basin_bits != 4 && cfg.basin_bits != 8) {
            throw std::runtime_error("--glimmer-basin must be 4 or 8");
        }
        const bool cold = capacity > 4096 || cfg.basin_bits != 0;
        const int bits = cfg.basin_bits == 4 ? 4 : 8;
        basin_bits = cold ? bits : 0;
        const auto & lora = cfg.solo_path;
        if (solo) {
            check_file(lora, 235297504, "--glimmer-solo (Muse-Glimmer-SoloSpec-F16.gguf)");
            draft_name = std::filesystem::path(lora).filename().string();
        }
        struct meta_t { std::string name; int type = 0; int64_t size = 0; int64_t ne0 = 0, ne1 = 0; };
        std::vector<meta_t> meta_tensors;
        {
            std::unique_ptr<gguf_context, decltype(&gguf_free)> meta(gguf_init_from_file(path.c_str(), {true, nullptr}), gguf_free);
            if (!meta) throw std::runtime_error("cannot read target GGUF metadata");
            int n_iq3 = 0;
            for (int64_t i = 0; i < gguf_get_n_tensors(meta.get()); ++i) {
                meta_t mt;
                mt.name = gguf_get_tensor_name(meta.get(), i);
                mt.type = int(gguf_get_tensor_type(meta.get(), i));
                mt.size = (int64_t) gguf_get_tensor_size(meta.get(), i);
                const int64_t * ne = gguf_get_tensor_ne(meta.get(), i);
                mt.ne0 = ne[0];
                mt.ne1 = ne[1];
                if (mt.type == GGML_TYPE_IQ3_XXS) ++n_iq3;
                meta_tensors.push_back(std::move(mt));
            }
            iq3 = n_iq3 > 0;
            if (iq3 && n_iq3 != 312) throw std::runtime_error("expected the Muse Glimmer IQ3_XXS target (312 IQ3 tensors)");
            if (iq3 && solo) throw std::runtime_error("--glimmer-mode solo requires the FQ4_G256 target");
        }
        if (iq3) check_file(path, 11285113248LL, "Muse Glimmer 1.5 30B IQ3_XXS");
        else check_file(path, 14381453504LL, "Muse Glimmer 1.5 30B FQ4-G256");
        bool mix = false;
        if (df) {
            struct stat st{};
            const bool exists = stat(draft.c_str(), &st) == 0;
            mix = exists && st.st_size == 1109625280;
            const bool edge_q3 = mode == "agent" && exists && st.st_size == 1190615488;
            if (iq3) {
                if (!exists || st.st_size < 50 * 1024 * 1024) throw std::runtime_error("invalid DFlash draft for IQ3 target");
            } else if (!mix && !edge_q3) check_file(draft, 1337020864, "--glimmer-draft (43224/mix, or 32223 for agent)");
            draft_name = std::filesystem::path(draft).filename().string();
        }
        if (df) {
            std::unique_ptr<gguf_context, decltype(&gguf_free)> meta(gguf_init_from_file(draft.c_str(), {true, nullptr}), gguf_free);
            if (!meta || gguf_find_tensor(meta.get(), "fc.weight") < 0) throw std::runtime_error("invalid DFlash draft");
            for (int64_t i = 0; i < gguf_get_n_tensors(meta.get()); ++i) {
                if (gguf_get_tensor_type(meta.get(), i) == GGML_TYPE_FQ4_G256) throw std::runtime_error("DFlash requires a native MMQ draft");
            }
        }
        size_t free_b, total_b;
        CU(cudaMemGetInfo(&free_b, &total_b));
        int device = 0;
        CU(cudaGetDevice(&device));
        cudaDeviceProp prop{};
        CU(cudaGetDeviceProperties(&prop, device));
#if GLIMMER_HIP
        // RDNA (wave32) port: the packed kernels use 32-lane logical warps and dp4a emulation of
        // the SM86 Tensor-Core paths. gfx1030 (RX 6800/6900) is the reference target.
        const std::string arch = prop.gcnArchName;
        if (iq3) throw std::runtime_error("the IQ3_XXS target is not supported on RDNA; use the FQ4_G256 target");
        if (prop.warpSize != 32 || arch.rfind("gfx1", 0) != 0 || free_b < 11600 * mib) {
            throw std::runtime_error("Glimmer (HIP) requires an idle >= 12 GiB wave32 RDNA device (gfx10/11/12), found " + arch);
        }
#else
        if (prop.major != 8 || prop.minor != 6 || (!iq3 && free_b < 11600 * mib) || (iq3 && free_b < 6000 * mib)) {
            throw std::runtime_error("Glimmer requires an idle 12 GiB SM86 device");
        }
#endif
        if (!iq3 && free_b < (11600 + cfg.vram_reserve_mib) * mib) {
            throw std::runtime_error("not enough GPU memory for the image projector: use --no-mmproj-offload");
        }
        if (!iq3) { std::ifstream info("/proc/meminfo");
        std::string line;
        while (std::getline(info, line)) {
            long available;
            if (sscanf(line.c_str(), "MemAvailable: %ld", &available) == 1) {
                const double kv = cold ? double(std::max(capacity, 8448)) * (bits == 8 ? 6864 : 3536) / mib : 0;
                if (available / 1024. < kv + 1828 + 1024 + 2560 + cfg.projector_mib) throw std::runtime_error("insufficient host memory for Glimmer and KV reserve");
                break;
            }
        } }
        if (iq3) {
            auto env_i64 = [](const char * k, long long dflt) { const char * v = getenv(k); return v ? atoll(v) : dflt; };
            const double headroom_mib = double(env_i64("G10_HEADROOM_MIB", 256));
            const double compute_mib = double(env_i64("G10_COMPUTE_MIB", 256));
            double draft_reserve_mib = 0;
            if (df) {
                struct stat st {};
                if (stat(draft.c_str(), &st) == 0) draft_reserve_mib = st.st_size / mib + 160;
            }
            const double basin_gpu_mib = cold ? (104.0 + 125.0 * std::min(capacity, 1048576) / 1048576.0 + 16.0) : 0;
            const double budget_mib = free_b / mib - headroom_mib - draft_reserve_mib - basin_gpu_mib -
                                      compute_mib - cfg.vram_reserve_mib - 96 /*slots*/ - 16 /*act*/;
            struct cand { std::string name; int layer = 0; int kind_rank = 99; int sel_rank = 99; int64_t bytes = 0; };
            auto parse_kind = [](const std::string & name, int & layer, std::string & kind) {
                char kb[64] = {};
                if (sscanf(name.c_str(), "blk.%d.%63s", &layer, kb) != 2) return false;
                kind = kb;
                return true;
            };
            auto ranks = [](const std::string & kind, int & kind_rank, int & sel_rank) {
                if (kind == "attn_q.weight") { kind_rank = 0; sel_rank = 0; }
                else if (kind == "attn_output.weight") { kind_rank = 2; sel_rank = 1; }
                else if (kind == "attn_gate.weight") { kind_rank = 1; sel_rank = 2; }
                else if (kind == "ffn_gate.weight") { kind_rank = 3; sel_rank = 3; }
                else if (kind == "ffn_down.weight") { kind_rank = 5; sel_rank = 3; }
                else if (kind == "ffn_up.weight") { kind_rank = 4; sel_rank = 4; }
                else { kind_rank = 99; sel_rank = 99; }
            };
            std::vector<cand> cands;
            uint64_t resident = 0, iq3_total = 0;
            for (const auto & mt : meta_tensors) {
                if (mt.name == "token_embd.weight") continue;
                resident += uint64_t(mt.size);
                if (mt.type != GGML_TYPE_IQ3_XXS) continue;
                iq3_total += uint64_t(mt.size);
                int layer = 0;
                std::string kind;
                if (!parse_kind(mt.name, layer, kind)) continue;
                cand c;
                c.name = mt.name;
                c.layer = layer;
                ranks(kind, c.kind_rank, c.sel_rank);
                c.bytes = mt.size;
                if (c.sel_rank < 99) cands.push_back(c);
            }
            std::vector<const cand *> order;
            for (auto & c : cands) order.push_back(&c);
            std::sort(order.begin(), order.end(), [](const cand * a, const cand * b) {
                if (a->sel_rank != b->sel_rank) return a->sel_rank < b->sel_rank;
                if (a->sel_rank == 3) return (a->layer * 25) % 52 < (b->layer * 25) % 52;
                return a->layer < b->layer;
            });
            const long long force_mib = env_i64("G10_SPILL_MIB", 0);
            const long long force_n = env_i64("G10_SPILL_N", -1);
            std::unordered_set<std::string> selected;
            uint64_t spill_bytes = 0;
            for (const cand * c : order) {
                const bool need = force_n >= 0 ? (static_cast<long long>(selected.size()) < force_n)
                                               : (static_cast<double>(resident) > budget_mib * mib || static_cast<double>(spill_bytes) < static_cast<double>(force_mib) * mib);
                if (!need) break;
                selected.insert(c->name);
                resident -= uint64_t(c->bytes);
                spill_bytes += uint64_t(c->bytes);
            }
            if (double(resident) > budget_mib * mib && force_n < 0 && force_mib == 0)
                fprintf(stderr, "glimmer iq3 warning: resident %.1f MiB exceeds budget %.1f MiB after max spill; set G10_SPILL_MIB to spill more\n",
                        resident / mib, budget_mib);
            std::vector<const cand *> sel;
            for (auto & c : cands) if (selected.count(c.name)) sel.push_back(&c);
            std::sort(sel.begin(), sel.end(), [](const cand * a, const cand * b) {
                if (a->layer != b->layer) return a->layer < b->layer;
                return a->kind_rank < b->kind_rank;
            });
            for (const cand * c : sel) iq3_spill_names.push_back(c->name);
            iq3_total_iq3_bytes = iq3_total;
            iq3_resident_bytes = resident;
            iq3_ubatch = (int) env_i64("G10_UBATCH", (cold && capacity >= 1048576) ? 256 : 512);
            {
                std::ifstream info("/proc/meminfo");
                std::string line;
                while (std::getline(info, line)) {
                    long available = 0;
                    if (sscanf(line.c_str(), "MemAvailable: %ld", &available) == 1) {
                        const double kv = cold ? double(std::max(capacity, 8448)) * (bits == 8 ? 6864 : 3536) / mib : 0;
                        if (available / 1024. < kv + spill_bytes / mib + 1024 + 2560 + cfg.projector_mib)
                            throw std::runtime_error("insufficient host memory for IQ3 Glimmer and KV reserve");
                        break;
                    }
                }
            }
            fprintf(stderr, "glimmer iq3 plan: resident_mib=%.1f budget_mib=%.1f spill=%zu tensors %.1f MiB ubatch=%d free_mib=%.1f headroom_mib=%.0f\n",
                    resident / mib, budget_mib, iq3_spill_names.size(), spill_bytes / mib, iq3_ubatch, free_b / mib, headroom_mib);
        }
        setenv("BEL_GRAPH_CACHE_SLOTS", "4", 0);
        gws.gate_spill = true;
        gws.offload = cold ? 156 : df ? 121 : solo ? 52 : 24;
        gws.ubatch = cold ? (mix ? 512 : 256) : df || solo ? 128 : 512;
        double arena = cold ? 9625 : df ? 10040 : solo ? 10870 : 11174;
        if (iq3) {
            arena = 0;
            gws.ubatch = iq3_ubatch;
            split = (mode == "agent");
        }
        if (mode == "agent") {
            if (capacity <= 4096 || capacity > 262144 || bits != 8) {
                throw std::runtime_error("--glimmer-mode agent needs -c 4097..262144 and INT8 BasinKV; use --glimmer-mode da2 for other profiles");
            }
            split = true;
            gws.wide_zip = true;
            gws.ubatch = 512;
        }
        if (ngram && !split) {
            throw std::runtime_error("--glimmer-ngram requires --glimmer-mode agent");
        }
        if (cold && solo) {
            gws.offload = 72;
            arena = 10620;
        }
        // Layers in separate buffers, so that a dynamic image projector can evict them.
#if GLIMMER_HIP
        int fq4_evict_layers = cfg.mmproj_mode == 2 ? 8 : 0; // the arena packs tighter and can hold unpacked weights
#else
        int fq4_evict_layers = 8;
#endif
        if (const char * v = getenv("G11_FQ4_EVICT_LAYERS")) fq4_evict_layers = atoi(v);
        // 16 GiB cards (e.g. RX 6800 XT): the whole MT12 arena (~11.45 GiB) stays resident, so no
        // projection is spilled to pinned host memory and no per-token PCIe DMA is needed.
        // GLIMMER_OFFLOAD / GLIMMER_ARENA_MIB override the automatic choice.
        if (!iq3 && free_b >= size_t(15000 * mib)) {
            gws.offload = 0;
            arena = 11776;
            gws.ubatch = std::max(gws.ubatch, 512); // 1024 gains ~5% prefill but its buffers cost ~10% decode
        }
        if (const char * v = getenv("GLIMMER_UBATCH")) gws.ubatch = std::min(2048, std::max(128, atoi(v)));
#if GLIMMER_HIP
        // Whatever VRAM is left goes to projections that skip the MT12 decode (all of them: 13064 MiB).
        // GLIMMER_DESKTOP_MIB is the share of the card kept for everything else.
        if (gws.offload == 0) {
            const char * v = getenv("GLIMMER_RAW");
            data.allow_raw = !v || atoi(v) != 0;
            v = getenv("GLIMMER_DESKTOP_MIB");
            const double budget = vram_budget_mib(device, v ? atof(v) : 2048.);
            // measured: runtime, KV, BasinKV index, target and draft compute buffers, plus ~80 MiB slack
            const double overhead = 700 + 0.62 * gws.ubatch + capacity / 8192. + (df ? file_mib(draft) : solo ? file_mib(lora) : 0) +
                                    cfg.vram_reserve_mib + (fq4_evict_layers ? 130 : 0); // evictable layers use looser allocations
            constexpr double packed = 11464; // all projections as MT12
            arena = std::min(data.allow_raw ? 13064. : packed, budget - overhead);
            if (arena < packed) {
                fprintf(stderr, "glimmer: %.0f MiB over the VRAM budget; free VRAM, lower GLIMMER_DESKTOP_MIB or use a smaller draft\n", packed - arena);
                arena = packed;
            }
        }
#endif
        if (const char * v = getenv("GLIMMER_OFFLOAD")) gws.offload = std::max(0, atoi(v));
        if (const char * v = getenv("GLIMMER_ARENA_MIB")) arena = std::max(1024.0, atof(v));
        model = iq3 ? open_model_iq3(path.c_str(), iq3_spill_names, cfg.mmproj_mode == 2) : open_model(path.c_str(), false, false);
        if (!model || llama_model_n_layer(model) != 52 || llama_model_n_embd(model) != 6656) throw std::runtime_error("invalid Glimmer model");
        vocab = llama_model_get_vocab(model);
        if (llama_vocab_n_tokens(vocab) != nv || strcmp(llama_vocab_get_text(vocab, mask), "<|reserved_special_token_1818|>")) {
            throw std::runtime_error("wrong Glimmer vocabulary");
        }
        if (iq3) {
            int n_iq3 = 0;
            for (const auto & item : llama_internal_get_tensor_map(model)) {
                if (item.second->type == GGML_TYPE_IQ3_XXS) ++n_iq3;
            }
            if (n_iq3 != 312) throw std::runtime_error("expected the native IQ3_XXS target");
            std::unordered_set<std::string> spill_set(iq3_spill_names.begin(), iq3_spill_names.end());
            std::map<std::string, int> id_of;
            for (int i = 0; i < int(iq3_spill_names.size()); ++i) id_of[iq3_spill_names[i]] = i;
            for (const auto & item : llama_internal_get_tensor_map(model)) {
                if (!spill_set.count(item.first)) continue;
                ggml_tensor * t = item.second;
                GGML_ASSERT(t->type == GGML_TYPE_IQ3_XXS && ggml_is_matrix(t) && ggml_is_contiguous(t) && t->data && !t->extra);
                GGML_ASSERT(ggml_backend_buffer_is_host(t->buffer));
                auto proj = std::make_unique<iq3_projection>();
                proj->k = int(t->ne[0]);
                proj->rows = int(t->ne[1]);
                const size_t bytes = ggml_nbytes(t);
                void * pinned = nullptr;
                CU(cudaMallocHost(&pinned, bytes));
                memcpy(pinned, t->data, bytes);
                const size_t page = sysconf(_SC_PAGESIZE);
                uintptr_t start_a = (uintptr_t(t->data) + page - 1) & ~(uintptr_t(page) - 1);
                uintptr_t end_a = (uintptr_t(t->data) + ggml_nbytes(t)) & ~(uintptr_t(page) - 1);
                if (end_a > start_a) madvise((void *) start_a, end_a - start_a, MADV_DONTNEED);
                const int id = id_of[item.first];
                proj->dispatch = {iq3_matmul, proj.get(), false};
                t->extra = &proj->dispatch;
                t->op_params[0] = IQ3_MAGIC;
                g10ws.index.emplace(proj.get(), id);
                g10ws.host.emplace(id, iq3_spill{pinned, bytes});
                g10ws.pinned += bytes;
                g10ws.largest = std::max(g10ws.largest, bytes);
                g10ws.owned.push_back(std::move(proj));
            }
            if (g10ws.host.size() != iq3_spill_names.size()) throw std::runtime_error("IQ3 spill registration incomplete");
            if (cfg.mmproj_mode == 2) {
                std::unordered_set<std::string> skip_names = spill_set;
                skip_names.insert("token_embd.weight");
                register_migration(mig_target, llama_internal_get_tensor_map(model), &skip_names);
                build_groups(mig_target, mig_target_groups);
                for (auto & g : mig_target_groups) migrate_group(mig_target, g);
                uint64_t mig_total = 0;
                for (auto & m : mig_target) mig_total += m.bytes;
                fprintf(stderr, "glimmer iq3 dynamic: migrated %zu resident tensors (%.1f MiB) to per-tensor GPU buffers\n",
                        mig_target.size(), mig_total / mib);
            }
            for (const auto & kv : g10ws.owned) g10ws.panel_bytes = std::max(g10ws.panel_bytes, size_t(kv->rows) * size_t(kv->k));
            const char * slots_env = getenv("G10_DMA_SLOTS");
            g10ws.init(gws.ubatch, slots_env ? atoi(slots_env) : 0);
            workspace = true;
        } else {
            int projections = 0;
            for (const auto & item : llama_internal_get_tensor_map(model)) {
                if (item.second->type == GGML_TYPE_FQ4_G256) ++projections;
            }
            if (projections != 418) throw std::runtime_error("expected the native FQ4_G256 target");
            data.load(model, false, g04_matmul, size_t(arena * mib), g04_place, fq4_evict_layers);
            gws.init(data);
            workspace = true;
        }
        if (solo) {
            adapter = llama_adapter_lora_init(model, lora.c_str());
            if (!adapter) throw std::runtime_error("cannot load SoloSpec adapter");
        }
        auto cp = llama_context_default_params();
        cp.n_ctx = std::max(4096, capacity);
        cp.swa_full = false;
        cp.n_batch = cp.n_ubatch = gws.ubatch;
        cp.n_threads = cp.n_threads_batch = 6;
        cp.n_outputs_max = cp.n_outputs_max_per_seq = df || solo ? 16 : 1;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k = cp.type_v = GGML_TYPE_Q4_0;
        if (cold) {
            g6basin.async_decode = true;
            g6basin.init(model, cp.n_ctx, bits, g6_stage_kv);
        }
        gpu_pick = !solo;
        if (gpu_pick) {
            greedy.sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
            llama_sampler_chain_add(greedy.sampler, llama_sampler_init_greedy());
            cp.samplers = &greedy;
            cp.n_samplers = 1;
        }
        ctx = llama_init_from_model(model, cp);
        if (!ctx) throw std::runtime_error("cannot create packed target context");
        b = llama_batch_ext_init(ctx);
        prefill_ubatch_rows = int(llama_n_ubatch(ctx));
        if (df) {
            if (cfg.mmproj_mode == 2 && iq3) init_draft_dynamic(draft.c_str());
            else {
                dft.init(draft.c_str(), ctx, 6, GGML_TYPE_Q4_0);
                if (cfg.mmproj_mode == 2) draft_path_store = draft;
            }
        }
        CU(cudaMemGetInfo(&free_b, &total_b));
        draft_type = df ? "dflash" : (solo ? "solospec" : "none");
        if (iq3) {
            s_mt12_raw_bytes = iq3_total_iq3_bytes;
            s_mt12_stored_bytes = iq3_resident_bytes;
            s_mt12_pinned_bytes = g10ws.pinned;
            s_mt12_arena_bytes = uint64_t(g10ws.largest) * uint64_t(g10ws.n_slots);
            s_mt12_arena_slack_bytes = 0;
            s_mt12_packed_tensors = 312 - g10ws.host.size();
            s_spilled_tensors = int(g10ws.host.size());
            s_dma_slots = g10ws.n_slots;
            s_dma_stage_bytes = s_mt12_arena_bytes;
            s_zip_verify = false;
        } else {
            s_mt12_raw_bytes = data.logical;
            s_mt12_stored_bytes = data.stored + data.ev_packed_bytes();
            s_mt12_pinned_bytes = gws.pinned;
            s_mt12_arena_bytes = data.capacity + data.ev_alloc_bytes();
            s_mt12_arena_slack_bytes = s_mt12_arena_bytes > s_mt12_stored_bytes ? s_mt12_arena_bytes - s_mt12_stored_bytes : 0;
            s_mt12_packed_tensors = data.weights.size();
            s_spilled_tensors = int(gws.host.size());
            s_dma_slots = gws.n_slots;
            s_dma_stage_bytes = uint64_t(gws.largest) * uint64_t(gws.n_slots);
            s_zip_verify = gws.use_zv;
        }
        if (cold) {
            const auto est = oasiskv::OasisGgmlPool::estimate_memory_footprint(g6basin.cfg);
            s_basin_hot_len = g6basin.cfg.hot_kv_len();
            s_basin_layers = g6basin.layers;
            s_basin_gpu_hot_bytes = est.gpu_hot_kv_bytes;
            s_basin_gpu_index_bytes = est.gpu_index_bytes;
            s_basin_gpu_meta_bytes = est.gpu_metadata_bytes;
            s_basin_gpu_total_bytes = est.gpu_total_bytes;
            s_basin_host_pinned_bytes = est.host_pinned_kv_bytes;
        }
        t_ubatch.store(gws.ubatch, std::memory_order_relaxed);
        t_last_free_mib.store(free_b / mib, std::memory_order_relaxed);
        fprintf(stderr, "glimmer: MT12 mode=%s context=%d batch=%d basin=%d DMA=%d ZipVerify=%d draft=%s ngram=%d trace=%d\n",
                mode.c_str(), capacity, gws.ubatch, cold ? bits : 0, gws.n_slots, gws.use_zv,
                draft_name.c_str(), ngram ? 1 : 0, trace ? 1 : 0);
        if (iq3) {
            CU(cudaMemGetInfo(&free_b, &total_b));
            fprintf(stderr, "glimmer iq3: resident_mib=%.2f pinned_mib=%.2f slots=%d free_mib=%.2f\n",
                    iq3_resident_bytes / mib, double(g10ws.pinned) / mib, g10ws.n_slots, free_b / mib);
        }
    }

    static ggml_backend_buffer_type_t cuda_buft_cached() {
        static ggml_backend_buffer_type_t buft = [] {
            auto * dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
            return dev ? ggml_backend_dev_buffer_type(dev) : nullptr;
        }();
        return buft;
    }

    void migrate_group(std::vector<mig_tensor> & reg, mig_group & g) {
        if (g.gpu_buf) return;
        auto * buft = cuda_buft_cached();
        GGML_ASSERT(buft && g.bytes > 0);
        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, g.bytes);
        if (!buf) throw std::runtime_error("dynamic projector: GPU tensor allocation failed");
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        void * base = ggml_backend_buffer_get_base(buf);
        for (int idx : g.idxs) {
            auto & m = reg[idx];
            CU(cudaMemcpy((char *) base + m.group_off, m.cpu_ptr, m.bytes, cudaMemcpyHostToDevice));
            m.t->data = (char *) base + m.group_off;
            m.t->buffer = buf;
        }
        g.gpu_buf = buf;
        g.evicted = false;
    }

    void evict_group(std::vector<mig_tensor> & reg, mig_group & g) {
        if (!g.gpu_buf) return;
        ggml_backend_buffer_free(g.gpu_buf);
        g.gpu_buf = nullptr;
        for (int idx : g.idxs) {
            auto & m = reg[idx];
            m.t->data = m.cpu_ptr;
            m.t->buffer = m.cpu_buf;
        }
        g.evicted = true;
    }

    static std::string mig_group_key(const std::string & name) {
        if (name.rfind("blk.", 0) == 0) {
            const size_t p = name.find('.', 4);
            return p == std::string::npos ? name : name.substr(0, p);
        }
        const size_t p = name.find('.');
        return p == std::string::npos ? name : name.substr(0, p);
    }

    void build_groups(std::vector<mig_tensor> & reg, std::vector<mig_group> & groups) {
        std::map<std::string, int> by_key;
        for (int i = 0; i < int(reg.size()); ++i) {
            const std::string key = mig_group_key(reg[i].name);
            auto it = by_key.find(key);
            int gi = 0;
            if (it == by_key.end()) {
                gi = int(groups.size());
                by_key[key] = gi;
                groups.push_back(mig_group{});
            } else {
                gi = it->second;
            }
            auto & g = groups[gi];
            const size_t off = (g.bytes + 63) & ~size_t(63);
            reg[i].group_off = off;
            g.bytes = off + reg[i].bytes;
            g.idxs.push_back(i);
        }
        for (auto & g : groups) g.bytes = (g.bytes + 63) & ~size_t(63);
        std::sort(groups.begin(), groups.end(), [](const mig_group & a, const mig_group & b) { return a.bytes > b.bytes; });
    }

    void register_migration(std::vector<mig_tensor> & reg, const std::vector<std::pair<std::string, ggml_tensor *>> & tensors,
                            const std::unordered_set<std::string> * skip_names) {
        std::unordered_set<const ggml_tensor *> seen;
        for (const auto & item : tensors) {
            ggml_tensor * t = item.second;
            if (!t || !t->data || !seen.insert(t).second) continue;
            if (skip_names && skip_names->count(item.first)) continue;
            if (ggml_nbytes(t) == 0) continue;
            mig_tensor m;
            m.t = t;
            m.cpu_ptr = t->data;
            m.cpu_buf = t->buffer;
            m.bytes = ggml_nbytes(t);
            m.name = item.first;
            reg.push_back(m);
        }
    }

    void invalidate_target_graphs() {
        if (!ctx) return;
        const int cur = int(llama_n_ubatch(ctx));
        const int want = prefill_ubatch_rows > 0 ? prefill_ubatch_rows : cur;
        const int alt = cur == 64 ? 256 : 64;
        const int nb = int(llama_n_batch(ctx));
        if (alt > nb) return;
        llama_internal_glimmer_reserve(ctx, uint32_t(alt));
        if (want != alt) llama_internal_glimmer_reserve(ctx, uint32_t(want));
    }

    void init_draft_ctx() {
        auto cp = llama_context_default_params();
        cp.ctx_other = ctx;
        cp.n_ctx = 2304;
        cp.swa_full = false;
        cp.n_batch = cp.n_ubatch = 64;
        cp.n_threads = cp.n_threads_batch = 6;
        cp.n_outputs_max = cp.n_outputs_max_per_seq = 16;
        cp.offload_kqv = cp.op_offload = true;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k = cp.type_v = GGML_TYPE_Q4_0;
        dft.ctx = llama_init_from_model(dft.model, cp);
        GGML_ASSERT(dft.ctx);
        if (dft.batch) llama_batch_ext_free(dft.batch);
        dft.batch = llama_batch_ext_init(dft.ctx);
        dft.target = ctx;
        dft.taps = llama_model_target_layer_ids(dft.model);
        GGML_ASSERT(llama_model_n_embd(dft.model) == g04_assistant::hidden && llama_model_target_layer_ids_n(dft.model) == 5);
        for (int i = 0; i < 5; ++i) {
            GGML_ASSERT(dft.taps[i] == 2 + 12 * i);
            llama_set_embeddings_layer_inp(ctx, dft.taps[i], true);
        }
        llama_set_embeddings_layer_inp_dev(ctx, true);
        dft.device = llama_supports_embd_row(dft.ctx);
        if (!dft.device) llama_set_embeddings_layer_inp_dev(ctx, false);
        if (!dft.device) dft.features.resize(64 * size_t(g04_assistant::inputs));
        llama_set_embeddings_nextn(dft.ctx, true, false);
        llama_set_causal_attn(dft.ctx, false);
        printf("dflash(dynamic) draft_ctx=%d kv=%s device_features=%d\n", int(llama_n_ctx(dft.ctx)), ggml_type_name(cp.type_k), int(dft.device));
    }

    void init_draft_dynamic(const char * path) {
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        mp.load_mode = LLAMA_LOAD_MODE_MMAP;
        dft.model = llama_model_load_from_file(path, mp);
        GGML_ASSERT(dft.model && llama_model_dflash_variant(dft.model) == LLAMA_DFLASH_VARIANT_DFLASH2);
        GGML_ASSERT(llama_model_dflash_selector_top_k(dft.model) == g04_assistant::top);
        GGML_ASSERT(llama_vocab_n_tokens(llama_model_get_vocab(dft.model)) == 202048);
        register_migration(mig_draft, llama_internal_get_tensor_map(dft.model), nullptr);
        build_groups(mig_draft, mig_draft_groups);
        for (auto & g : mig_draft_groups) migrate_group(mig_draft, g);
        init_draft_ctx();
    }

    void mmproj_phase_begin(int phase, int backend, int image_index, int image_total, int tokens) {
        if (t_mm_phase.load(std::memory_order_relaxed) != 0 && phase != t_mm_phase.load(std::memory_order_relaxed)) mmproj_phase_end();
        t_mm_phase.store(phase, std::memory_order_relaxed);
        t_mm_backend.store(backend, std::memory_order_relaxed);
        t_mm_idx.store(image_index, std::memory_order_relaxed);
        t_mm_total.store(image_total, std::memory_order_relaxed);
        t_mm_tokens.store(tokens, std::memory_order_relaxed);
        t_mm_phase_start.store(now_ms(), std::memory_order_relaxed);
        size_t fb = 0, tb = 0;
        if (cudaMemGetInfo(&fb, &tb) == cudaSuccess) t_mm_vram_free.store(fb / mib, std::memory_order_relaxed);
    }

    void mmproj_phase_end() {
        const int ph = t_mm_phase.load(std::memory_order_relaxed);
        if (ph == 0) return;
        double el = now_ms() - t_mm_phase_start.load(std::memory_order_relaxed);
        if (el < 0) el = 0;
        switch (ph) {
            case GLIMMER_MMPROJ_PREPROCESSING: atomic_add(t_mm_pre_total, el); t_mm_last_pre.store(el); break;
            case GLIMMER_MMPROJ_EVICTING: atomic_add(t_mm_evict_total, el); t_mm_last_evict.store(el); break;
            case GLIMMER_MMPROJ_LOADING: atomic_add(t_mm_load_total, el); t_mm_last_load.store(el); break;
            case GLIMMER_MMPROJ_ENCODING:
                atomic_add(t_mm_encode_total, el); t_mm_last_encode.store(el);
                t_mm_images.fetch_add(1, std::memory_order_relaxed);
                if (t_mm_backend.load(std::memory_order_relaxed) == 2) t_mm_gpu_enc.fetch_add(1, std::memory_order_relaxed);
                else if (t_mm_backend.load(std::memory_order_relaxed) == 1) t_mm_cpu_enc.fetch_add(1, std::memory_order_relaxed);
                break;
            case GLIMMER_MMPROJ_UNLOADING: atomic_add(t_mm_unload_total, el); t_mm_last_unload.store(el); break;
            case GLIMMER_MMPROJ_RESTORING: atomic_add(t_mm_restore_total, el); t_mm_last_restore.store(el); break;
            default: break;
        }
        t_mm_phase.store(0, std::memory_order_relaxed);
    }

    bool prepare_projector_gpu_impl(size_t needed_mib) {
        if (mmproj_phase_active()) return true;
        if (!iq3) needed_mib += 560; // FQ4 encode graph headroom (observed 862 MiB peak)
        if (mig_target_groups.empty() && mig_draft_groups.empty() && draft_path_store.empty()) return false;
        llama_synchronize(ctx);
        if (dft.ctx) llama_synchronize(dft.ctx);
        CU(cudaDeviceSynchronize());
        mmproj_phase_begin(GLIMMER_MMPROJ_EVICTING, 2, t_mm_idx.load(std::memory_order_relaxed),
                           t_mm_total.load(std::memory_order_relaxed), t_mm_tokens.load(std::memory_order_relaxed));
        dyn_active = true;
        if (extra) {
            CU(cudaFree(extra));
            extra = nullptr;
            if (iq3) g10ws.promoted.clear();
        }
        uint64_t evicted = 0;
        if (!mig_draft_groups.empty()) {
            if (dft.ctx) {
                fprintf(stderr, "glimmer mmproj: prepare step invalidate_draft_sched\n");
                llama_internal_ctx_invalidate_scheduler(dft.ctx);
                fprintf(stderr, "glimmer mmproj: prepare step draft_sched_invalidated\n");
            }
            for (auto & g : mig_draft_groups) {
                if (!g.evicted && g.gpu_buf) { evict_group(mig_draft, g); evicted += g.bytes; }
            }
        } else if (dft.ctx && dft.model) {
            // FQ4 path: no per-tensor migration (MT12 arena is monolithic). Free the
            // whole draft model+ctx (single loader buffer) and shrink target compute
            // buffers via a ubatch-16 reserve switch to make room for the projector.
            if (prefill_ubatch_rows > 16) llama_internal_glimmer_reserve(ctx, 16);
            const int draft_pos_max = llama_memory_seq_pos_max(llama_get_memory(dft.ctx), 0);
            if (draft_pos_max >= 0) save_state(dft.ctx, draft_saved_state);
            if (dft.batch) { llama_batch_ext_free(dft.batch); dft.batch = nullptr; }
            llama_free(dft.ctx);
            dft.ctx = nullptr;
            llama_model_free(dft.model);
            dft.model = nullptr;
            draft_released = true;
            fprintf(stderr, "glimmer mmproj: prepare step draft_released pos_max=%d state_bytes=%zu\n", draft_pos_max, draft_saved_state.size());
            evicted += data.evict_buffers_to(needed_mib);
            fprintf(stderr, "glimmer mmproj: prepare step fq4_buffers_evicted bytes=%zu\n", evicted);
        }
        auto free_mib_now = [] {
            size_t fb = 0, tb = 0;
            CU(cudaMemGetInfo(&fb, &tb));
            return double(fb) / mib;
        };
        for (auto & g : mig_target_groups) {
            if (free_mib_now() >= double(needed_mib)) break;
            if (!g.evicted && g.gpu_buf) { evict_group(mig_target, g); evicted += g.bytes; }
        }
        if (!iq3 && free_mib_now() < double(needed_mib) && getenv("G11_ENABLE_LINEAR_EV") && atoi(getenv("G11_ENABLE_LINEAR_EV")) != 0) {
            const double before = free_mib_now();
            const size_t freed_linear = data.evict_device_to(double(needed_mib));
            if (freed_linear) {
                evicted += freed_linear;
                gws.arena = data.device;
                fprintf(stderr, "glimmer mmproj: linear arena evicted bytes=%zu free_mib=%.1f (was %.1f)\n",
                        freed_linear, free_mib_now(), before);
            }
        }
        const double free_mib = free_mib_now();
        t_mm_evicted_bytes.store(evicted, std::memory_order_relaxed);
        t_mm_vram_free.store(free_mib_now(), std::memory_order_relaxed);
        mmproj_phase_end();
        fprintf(stderr, "glimmer mmproj: evicted %.1f MiB free_mib=%.1f needed_mib=%zu ok=%d\n",
                evicted / mib, free_mib_now(), needed_mib, int(free_mib_now() >= needed_mib));
        return free_mib_now() >= needed_mib;
    }

    bool mmproj_phase_active() const {
        return dyn_active;
    }

    void restore_projector_gpu_impl() {
        bool any = dyn_active;
        if (!any) {
            for (auto & g : mig_target_groups) if (g.evicted) { any = true; break; }
            for (auto & g : mig_draft_groups) if (g.evicted) { any = true; break; }
        }
        if (!any) return;
        CU(cudaDeviceSynchronize());
        mmproj_phase_begin(GLIMMER_MMPROJ_RESTORING, 2, t_mm_idx.load(std::memory_order_relaxed),
                           t_mm_total.load(std::memory_order_relaxed), t_mm_tokens.load(std::memory_order_relaxed));
        data.restore_device();
        gws.arena = data.device;
        data.restore_buffers();
        for (auto & g : mig_target_groups) if (g.evicted) migrate_group(mig_target, g);
        for (auto & g : mig_draft_groups) if (g.evicted) migrate_group(mig_draft, g);
        if (draft_released) {
            dft.init(draft_path_store.c_str(), ctx, 6, GGML_TYPE_Q4_0);
            if (!draft_saved_state.empty()) restore_state(dft.ctx, draft_saved_state);
            draft_saved_state.clear();
            draft_released = false;
        }
        invalidate_target_graphs();
        CU(cudaDeviceSynchronize());
        dyn_active = false;
        mmproj_phase_end();
        size_t fb = 0, tb = 0;
        CU(cudaMemGetInfo(&fb, &tb));
        t_mm_vram_free.store(fb / mib, std::memory_order_relaxed);
        fprintf(stderr, "glimmer mmproj: restored target+draft residency free_mib=%.1f\n", fb / mib);
    }

    static constexpr uint32_t SESSION_MAGIC = 0x31534742; // BGS1
    static constexpr uint32_t SESSION_VERSION = 1;

    bool session_save_impl(const std::string & path, int & n_tokens) {
        n_tokens = 0;
        if (prefix.empty() || target_state.empty()) return false;
        llama_synchronize(ctx);
        if (dft.ctx) llama_synchronize(dft.ctx);
        std::vector<uint8_t> basin_bytes;
        if (g6basin.pending) {
            const int32_t seq_len = g6basin.pool.slot_pool(0)->layer_state(0).seq_len;
            if (seq_len < int32_t(prefix.size())) return false;
            if (seq_len > int32_t(prefix.size())) g6basin.truncate(int(prefix.size()));
            g6basin.check(g6basin.pool.sync_background());
            g6basin.check(g6basin.pool.export_slot_state(0, basin_bytes));
            if (basin_bytes.empty()) return false;
        }
        const std::string tmp = path + ".tmp";
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        auto wr = [&](const void * p, size_t n) { ofs.write(static_cast<const char *>(p), n); };
        const uint32_t magic = SESSION_MAGIC, version = SESSION_VERSION;
        const uint32_t n_ctx = uint32_t(llama_n_ctx(ctx));
        const uint64_t n_tok = prefix.size(), n_med = prefix_media.size();
        const uint64_t tgt_size = target_state.size(), dft_size = df ? draft_state.size() : 0, basin_size = basin_bytes.size();
        wr(&magic, sizeof(magic)); wr(&version, sizeof(version)); wr(&n_ctx, sizeof(n_ctx));
        wr(&n_tok, sizeof(n_tok));
        wr(prefix.data(), prefix.size() * sizeof(llama_token));
        wr(&n_med, sizeof(n_med));
        for (const auto & m : prefix_media) {
            const int32_t pos = m.pos, cnt = m.count;
            const uint64_t id_len = m.id.size();
            wr(&pos, sizeof(pos)); wr(&cnt, sizeof(cnt)); wr(&id_len, sizeof(id_len));
            wr(m.id.data(), m.id.size());
        }
        wr(&tgt_size, sizeof(tgt_size)); wr(target_state.data(), target_state.size());
        wr(&dft_size, sizeof(dft_size)); if (dft_size) wr(draft_state.data(), draft_state.size());
        wr(&basin_size, sizeof(basin_size)); if (basin_size) wr(basin_bytes.data(), basin_bytes.size());
        ofs.flush();
        if (!ofs) { std::remove(tmp.c_str()); return false; }
        ofs.close();
        if (std::rename(tmp.c_str(), path.c_str()) != 0) { std::remove(tmp.c_str()); return false; }
        n_tokens = int(prefix.size());
        fprintf(stderr, "glimmer session: saved %zu tokens to %s (tgt %.1f MiB, draft %.1f MiB, basin %.1f MiB)\n",
                prefix.size(), path.c_str(), tgt_size / mib, double(dft_size) / mib, basin_size / mib);
        return true;
    }

    bool session_restore_impl(const std::string & path, std::vector<llama_token> & out_tokens) {
        out_tokens.clear();
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;
        auto rd = [&](void * p, size_t n) -> bool {
            return bool(ifs.read(static_cast<char *>(p), n)) && size_t(ifs.gcount()) == n;
        };
        uint32_t magic = 0, version = 0, n_ctx = 0;
        if (!rd(&magic, sizeof(magic)) || magic != SESSION_MAGIC) return false;
        if (!rd(&version, sizeof(version)) || version != SESSION_VERSION) return false;
        if (!rd(&n_ctx, sizeof(n_ctx)) || n_ctx != uint32_t(llama_n_ctx(ctx))) return false;
        uint64_t n_tok = 0;
        if (!rd(&n_tok, sizeof(n_tok)) || n_tok > llama_n_ctx(ctx)) return false;
        std::vector<llama_token> toks;
        toks.resize(size_t(n_tok));
        if (n_tok && !rd(toks.data(), size_t(n_tok) * sizeof(llama_token))) return false;
        uint64_t n_med = 0;
        if (!rd(&n_med, sizeof(n_med)) || n_med > 4096) return false;
        std::vector<glimmer_media> media;
        for (uint64_t i = 0; i < n_med; ++i) {
            int32_t pos = 0, cnt = 0;
            uint64_t id_len = 0;
            if (!rd(&pos, sizeof(pos)) || !rd(&cnt, sizeof(cnt)) || !rd(&id_len, sizeof(id_len))) return false;
            if (pos < 0 || cnt <= 0 || uint64_t(pos) + uint64_t(cnt) > n_tok || id_len > 4096) return false;
            glimmer_media m;
            m.pos = pos; m.count = cnt;
            m.id.resize(size_t(id_len));
            if (id_len && !rd(m.id.data(), size_t(id_len))) return false;
            media.push_back(std::move(m));
        }
        auto rd_blob = [&](std::vector<uint8_t> & out) -> bool {
            uint64_t sz = 0;
            if (!rd(&sz, sizeof(sz)) || sz > (8ULL << 30)) return false;
            out.resize(size_t(sz));
            return sz == 0 || rd(out.data(), size_t(sz));
        };
        std::vector<uint8_t> tgt, dft_blob, basin_bytes;
        if (!rd_blob(tgt) || tgt.empty()) return false;
        if (!rd_blob(dft_blob)) return false;
        if (!rd_blob(basin_bytes)) return false;
        if (g6basin.pending && basin_bytes.empty()) return false;
        llama_synchronize(ctx);
        if (dft.ctx) llama_synchronize(dft.ctx);
        restore_state(ctx, tgt);
        target_state = std::move(tgt);
        draft_state = std::move(dft_blob);
        if (df && dft.ctx && !draft_state.empty()) restore_state(dft.ctx, draft_state);
        if (g6basin.pending) {
            g6basin.reset();
            g6basin.check(g6basin.pool.import_slot_state(0, basin_bytes.data(), basin_bytes.size()));
            if (g6basin.pool.slot_pool(0)->layer_state(0).seq_len != int32_t(toks.size())) {
                prefix.clear(); prefix_media.clear(); target_state.clear(); draft_state.clear();
                continuation.clear(); cached_greedy = false;
                g6basin.reset();
                llama_memory_clear(llama_get_memory(ctx), true);
                if (dft.ctx) llama_memory_clear(llama_get_memory(dft.ctx), true);
                return false;
            }
        }
        prefix = toks;
        prefix_media = std::move(media);
        continuation.clear();
        cached_greedy = false;
        t_pos.store(int(prefix.size()), std::memory_order_relaxed);
        t_last_prefill_done.store(int(prefix.size()), std::memory_order_relaxed);
        out_tokens = std::move(toks);
        fprintf(stderr, "glimmer session: restored %zu tokens from %s\n", out_tokens.size(), path.c_str());
        return true;
    }

    void submit(int pos, const tokens & ids, int depth) {
        llama_batch_ext_clear(b);
        for (int i = 0; i < int(ids.size()); ++i) {
            int p = pos + i;
            GGML_ASSERT(llama_batch_ext_add_token(b, 0, ids[i]) == i);
            GGML_ASSERT(llama_batch_ext_set_pos(b, i, &p));
            GGML_ASSERT(llama_batch_ext_set_output_logits(b, i, true));
        }
        int rc = depth ? llama_decode_solospec(ctx, b, adapter, depth, false) :
                 llama_process(ctx, ids.size() > 1 ? LLAMA_PROCESS_TYPE_VERIFY : LLAMA_PROCESS_TYPE_DECODE, b);
        GGML_ASSERT(rc == 0);
        llama_synchronize(ctx);
    }

    llama_token pick(int row, bool proposal = false) {
        if (gpu_pick) {
            const auto id = llama_get_sampled_token_ith(ctx, row);
            GGML_ASSERT(!proposal && id >= 0 && id < nv);
            return id;
        }
        auto * logits = llama_get_logits_ith(ctx, row);
        GGML_ASSERT(logits);
        auto * top = first_max(logits, logits + nv);
        if (proposal && top - logits == mask) {
            auto * left = first_max(logits, logits + mask);
            auto * right = first_max(logits + mask + 1, logits + nv);
            top = *left >= *right ? left : right;
        }
        GGML_ASSERT(std::isfinite(*top));
        return top - logits;
    }

    void rollback(int end) {
        auto mem = llama_get_memory(ctx);
        GGML_ASSERT(llama_memory_seq_rm(mem, 0, end, -1));
        GGML_ASSERT(llama_memory_seq_pos_max(mem, 0) == end - 1);
    }

    void set_phase_iq3(bool decode) {
        const int rows = decode ? small_batch : iq3_ubatch;
        if (int(llama_n_ubatch(ctx)) == rows) return;
        const double start = now_ms();
        llama_synchronize(ctx);
        if (g10ws.dma) CU(cudaStreamSynchronize(g10ws.dma));
        if (extra) {
            CU(cudaFree(extra));
            extra = nullptr;
            g10ws.promoted.clear();
        }
        llama_internal_glimmer_reserve(ctx, rows);
        size_t free_b, total_b;
        CU(cudaMemGetInfo(&free_b, &total_b));
        int count = 0;
        const char * ge = getenv("G10_PROMOTE_GUARD_MIB");
        const size_t guard_mib = ge ? size_t(atoll(ge)) : 256;
        if (decode && free_b > guard_mib * mib && !g10ws.host.empty() && g10ws.dma) {
            const size_t budget = free_b - guard_mib * mib;
            std::vector<int> picks;
            size_t total = 0;
            for (const auto & kv : g10ws.host) {
                if (picks.size() + 1 >= g10ws.host.size()) break;
                const size_t b = (kv.second.bytes + 255) & ~size_t(255);
                if (total + b > budget) break;
                picks.push_back(kv.first);
                total += b;
            }
            count = int(picks.size());
            if (count && cudaMalloc(&extra, total) != cudaSuccess) {
                cudaGetLastError();
                count = 0;
            }
            size_t off = 0;
            for (int id : picks) {
                const auto & h = g10ws.host.at(id);
                const size_t b = (h.bytes + 255) & ~size_t(255);
                auto * dstp = reinterpret_cast<uint8_t *>(extra) + off;
                CU(cudaMemcpyAsync(dstp, h.pinned, h.bytes, cudaMemcpyHostToDevice, g10ws.dma));
                g10ws.promoted[id] = dstp;
                off += b;
            }
            if (count) CU(cudaStreamSynchronize(g10ws.dma));
        }
        if (g10ws.n_slots) g10ws.reset_ring();
        t_ubatch.store(rows, std::memory_order_relaxed);
        t_promoted.store(count, std::memory_order_relaxed);
        t_last_free_mib.store(free_b / mib, std::memory_order_relaxed);
        if (trace) fprintf(stderr, "glimmer_phase(iq3): rows=%d promoted=%d free_before=%.2f ms=%.2f\n", rows, count, free_b / mib, now_ms() - start);
    }

    void set_phase(bool decode) {
        if (iq3) { set_phase_iq3(decode); return; }
        const int rows = decode ? small_batch : gws.ubatch;
        if (!split || int(llama_n_ubatch(ctx)) == rows) return;
        const double start = now_ms();
        llama_synchronize(ctx);
        CU(cudaStreamSynchronize(gws.dma));
        if (extra) {
            CU(cudaFree(extra));
            extra = nullptr;
            std::fill_n(gws.promoted, 4 * 52, nullptr);
        }
        llama_internal_glimmer_reserve(ctx, rows);
        size_t free_b, total_b;
        CU(cudaMemGetInfo(&free_b, &total_b));
        int count = 0;
        constexpr size_t guard_mib = 96;
        if (decode && free_b > guard_mib * mib) {
            // Promote spilled tensors across layers in round-robin order using exact tensor sizes.
            const size_t budget = free_b - guard_mib * mib;
            std::vector<int> pick_ids;
            size_t total_bytes = 0;
            // Prioritize gates first (spread evenly), then q/o if VRAM remains.
            for (int kind : {1, 0, 2}) {
                std::vector<int> cands;
                for (const auto & kv : gws.host) {
                    if ((kv.first & 3) == kind) cands.push_back(kv.first);
                }
                if (cands.empty()) continue;
                const size_t n = cands.size();
                for (size_t i = 0; i < n; ++i) {
                    const int id = cands[(i * 25) % n];
                    const size_t b = (gws.host.at(id).bytes + 255) & ~size_t(255);
                    if (total_bytes + b > budget) break;
                    pick_ids.push_back(id);
                    total_bytes += b;
                }
            }
            // The transfer ring needs at least one tensor that is not promoted.
            if (!pick_ids.empty() && pick_ids.size() == gws.host.size()) {
                total_bytes -= (gws.host.at(pick_ids.back()).bytes + 255) & ~size_t(255);
                pick_ids.pop_back();
            }
            count = int(pick_ids.size());
            if (count && cudaMalloc(&extra, total_bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                count = 0;
            }
            size_t off = 0;
            for (int i = 0; i < count; ++i) {
                const int id = pick_ids[i];
                const auto & h = gws.host.at(id);
                const size_t b = (h.bytes + 255) & ~size_t(255);
                auto * dst = extra + off / sizeof(u32);
                CU(cudaMemcpyAsync(dst, h.pinned, h.bytes, cudaMemcpyHostToDevice, gws.dma));
                gws.promoted[id] = dst;
                off += b;
            }
        }
        gws.ring_head = 0;
        gws.ring_enq = -1;
        for (int i = 0; i < gws.n_slots; ++i) {
            gws.ring_enq = gws.next_after(gws.ring_enq);
            gws.prefetch_into(i, gws.ring_enq);
        }
        CU(cudaStreamSynchronize(gws.dma));
        t_ubatch.store(rows, std::memory_order_relaxed);
        t_promoted.store(count, std::memory_order_relaxed);
        t_last_free_mib.store(free_b / mib, std::memory_order_relaxed);
        if (trace) fprintf(stderr, "glimmer_phase: rows=%d promoted=%d free_before=%.2f ms=%.2f\n", rows, count, free_b / mib, now_ms() - start);
    }

    int reuse_continuation(const tokens & input) {
        const int start = int(prefix.size());
        int end = start;
        // Leave one token to produce fresh next-token logits.
        while (end + 1 < int(input.size()) && end - start < int(continuation.size()) &&
               input[end] == continuation[end - start]) ++end;
        if (end == start) return 0;
        auto covers = [&](llama_context * context, int window) {
            const auto mem = llama_get_memory(context);
            const auto first_pos = llama_memory_seq_pos_min(mem, 0);
            return first_pos >= 0 && first_pos <= std::max(0, end - window) &&
                   llama_memory_seq_pos_max(mem, 0) == start + int(continuation.size()) - 1;
        };
        if (!covers(ctx, llama_model_n_swa(model)) || !covers(dft.ctx, 2048)) return 0;
        if (end < start + int(continuation.size())) {
            g6basin.truncate(end);
            rollback(end);
            GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(dft.ctx), 0, end, -1));
        }
        return end;
    }

    // The rows of an image are not tokens: compare its content, or a new picture of the same size would hit the old KV.
    bool same_prefix(const tokens & input, const std::vector<glimmer_media> & media) const {
        if (prefix.empty() || input.size() < prefix.size() || media.size() < prefix_media.size()) return false;
        if (!std::equal(prefix.begin(), prefix.end(), input.begin())) return false;
        for (size_t i = 0; i < prefix_media.size(); ++i) {
            if (!media[i].same(prefix_media[i])) return false;
        }
        return media.size() == prefix_media.size() || media[prefix_media.size()].pos >= int(prefix.size());
    }

    bool prefill(const tokens & input, const std::vector<glimmer_media> & media, int start, const std::function<bool()> & cancelled) {
        const int end = int(input.size());
        const llama_token * data = input.data();
        if (df && end - start >= 2048) llama_memory_clear(llama_get_memory(dft.ctx), true);
        const int hidden = llama_model_n_embd(model);
        size_t next_media = 0;
        while (next_media < media.size() && media[next_media].end() <= start) ++next_media;
        const float * rows = nullptr;
        for (int i = start, n = 0; i < end; i += n) {
            if (cancelled()) return false;
            // Text and image rows never share a batch.
            const glimmer_media * image = nullptr;
            n = std::min(gws.ubatch, end - i);
            if (next_media < media.size()) {
                const auto & m = media[next_media];
                if (i < m.pos) {
                    n = std::min(n, m.pos - i);
                } else {
                    image = &m;
                    n = std::min(n, m.end() - i);
                    if (!rows && !(rows = m.encode())) throw std::runtime_error("failed to encode image");
                }
            }
            const double chunk_t0 = now_ms();
            llama_batch_ext_clear(b);
            for (int j = 0; j < n; ++j) {
                int p = i + j;
                if (image) {
                    GGML_ASSERT(llama_batch_ext_add_embd(b, 0, {rows + size_t(p - image->pos) * hidden, 1, size_t(hidden)}) == j);
                } else {
                    GGML_ASSERT(llama_batch_ext_add_token(b, 0, data[p]) == j);
                }
                GGML_ASSERT(llama_batch_ext_set_pos(b, j, &p));
                GGML_ASSERT(llama_batch_ext_set_output_logits(b, j, i + n == end && j == n - 1));
            }
            g6basin.begin(i, n, true);
            GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0);
            if (g6basin.pending) {
                llama_synchronize(ctx);
                g6basin.finish(n);
            }
            if (df) {
                int skip = std::max(0, end - 2048 - i);
                if (skip < n) dft.inject(i, n, skip);
            }
            if (image && i + n == image->end()) {
                llama_synchronize(ctx); // the rows must outlive the decode
                rows = nullptr;
                ++next_media;
            }
            const double chunk_ms = now_ms() - chunk_t0;
            if (chunk_ms > 0.0) {
                const double chunk_tps = 1000.0 * n / chunk_ms;
                t_last_prefill_tps.store(chunk_tps, std::memory_order_relaxed);
                const double prev = t_rolling_prefill_tps.load(std::memory_order_relaxed);
                t_rolling_prefill_tps.store(prev > 0.0 ? 0.35 * chunk_tps + 0.65 * prev : chunk_tps, std::memory_order_relaxed);
            }
            t_last_prefill_done.store(i + n, std::memory_order_relaxed);
            t_pos.store(i + n, std::memory_order_relaxed);
        }
        llama_synchronize(ctx);
        return true;
    }
};

glimmer_engine::glimmer_engine(const std::string & path, int capacity, const glimmer_config & cfg) : state(new impl) {
    state->init(path, capacity, cfg);
}

glimmer_engine::~glimmer_engine() = default;
llama_model * glimmer_engine::model() const { return state->model; }
llama_context * glimmer_engine::context() const { return state->ctx; }

glimmer_telemetry glimmer_engine::telemetry() const {
    const auto & s = *state;
    glimmer_telemetry out;
    out.active = true;
    out.mode = s.mode;
    out.draft_name = s.draft_name;
    out.draft_type = s.draft_type;
    const int p = s.t_phase.load(std::memory_order_relaxed);
    out.phase = p == 1 ? "prefill" : (p == 2 ? "decode" : "idle");
    const int dr = s.t_last_drafter.load(std::memory_order_relaxed);
    out.last_drafter = dr == 1 ? "dflash" : (dr == 2 ? "solo" : (dr == 3 ? "ngram" : "base"));
    const int tp = s.t_last_token_phase.load(std::memory_order_relaxed);
    out.last_token_phase = glimmer_phases::name(static_cast<glimmer_phases::phase>(tp >= 0 && tp <= 6 ? tp : 0));
    out.capacity = s.capacity;
    out.pos = s.t_pos.load(std::memory_order_relaxed);
    out.basin_bits = s.basin_bits;
    out.basin_hot_len = s.s_basin_hot_len;
    out.basin_layers = s.s_basin_layers;
    out.ubatch = s.t_ubatch.load(std::memory_order_relaxed);
    out.promoted = s.t_promoted.load(std::memory_order_relaxed);
    out.last_width = s.t_last_width.load(std::memory_order_relaxed);
    out.spilled_tensors = s.s_spilled_tensors;
    out.dma_slots = s.s_dma_slots;
    out.zip_verify = s.s_zip_verify;
    out.ngram = s.ngram;
    out.mt12_raw_bytes = s.s_mt12_raw_bytes;
    out.mt12_stored_bytes = s.s_mt12_stored_bytes;
    out.mt12_pinned_bytes = s.s_mt12_pinned_bytes;
    out.mt12_arena_bytes = s.s_mt12_arena_bytes;
    out.mt12_arena_slack_bytes = s.s_mt12_arena_slack_bytes;
    out.mt12_packed_tensors = s.s_mt12_packed_tensors;
    out.dma_stage_bytes = s.s_dma_stage_bytes;
    out.basin_gpu_hot_bytes = s.s_basin_gpu_hot_bytes;
    out.basin_gpu_index_bytes = s.s_basin_gpu_index_bytes;
    out.basin_gpu_meta_bytes = s.s_basin_gpu_meta_bytes;
    out.basin_gpu_total_bytes = s.s_basin_gpu_total_bytes;
    out.basin_host_pinned_bytes = s.s_basin_host_pinned_bytes;
    out.requests = s.t_requests.load(std::memory_order_relaxed);
    out.prompt_tokens_total = s.t_prompt_tokens_total.load(std::memory_order_relaxed);
    out.prompt_tokens_cached_total = s.t_prompt_cached_total.load(std::memory_order_relaxed);
    out.continuation_reuses = s.t_continuation_reuses.load(std::memory_order_relaxed);
    out.emitted_total = s.t_emitted_total.load(std::memory_order_relaxed);
    out.current_generated_tokens = s.t_current_generated.load(std::memory_order_relaxed);
    out.reasoning_tokens_total = s.t_reasoning_tokens_total.load(std::memory_order_relaxed);
    out.output_tokens_total = s.t_output_tokens_total.load(std::memory_order_relaxed);
    out.rounds_total = s.t_rounds_total.load(std::memory_order_relaxed);
    out.proposed_total = s.t_proposed_total.load(std::memory_order_relaxed);
    out.accepted_total = s.t_accepted_total.load(std::memory_order_relaxed);
    out.ngram_rounds_total = s.t_ngram_rounds_total.load(std::memory_order_relaxed);
    out.prompt_ms_total = s.t_prompt_ms_total.load(std::memory_order_relaxed);
    out.decode_ms_total = s.t_decode_ms_total.load(std::memory_order_relaxed);
    out.proposal_ms_total = s.t_proposal_ms_total.load(std::memory_order_relaxed);
    out.verify_ms_total = s.t_verify_ms_total.load(std::memory_order_relaxed);
    out.reasoning_ms_total = s.t_reasoning_ms_total.load(std::memory_order_relaxed);
    out.output_ms_total = s.t_output_ms_total.load(std::memory_order_relaxed);
    out.rolling_decode_tps = s.t_rolling_decode_tps.load(std::memory_order_relaxed);
    out.rolling_prefill_tps = s.t_rolling_prefill_tps.load(std::memory_order_relaxed);
    out.last_round_tps = s.t_last_round_tps.load(std::memory_order_relaxed);
    out.last_prefill_tps = s.t_last_prefill_tps.load(std::memory_order_relaxed);
    out.last_req_prompt_tps = s.t_last_req_prompt_tps.load(std::memory_order_relaxed);
    out.last_req_decode_tps = s.t_last_req_decode_tps.load(std::memory_order_relaxed);
    out.last_req_generated_tokens = s.t_last_req_generated.load(std::memory_order_relaxed);
    out.last_prompt_tokens = s.t_last_prompt_tokens.load(std::memory_order_relaxed);
    out.last_cached_tokens = s.t_last_cached_tokens.load(std::memory_order_relaxed);
    out.last_prefill_done = s.t_last_prefill_done.load(std::memory_order_relaxed);
    out.last_committed = s.t_last_committed.load(std::memory_order_relaxed);
    out.last_proposal_ms = s.t_last_proposal_ms.load(std::memory_order_relaxed);
    out.last_verify_ms = s.t_last_verify_ms.load(std::memory_order_relaxed);
    out.last_round_ms = s.t_last_round_ms.load(std::memory_order_relaxed);
    out.last_free_mib = s.t_last_free_mib.load(std::memory_order_relaxed);
    out.iq3_target = s.iq3;
    out.mmproj_mode = s.mmproj_mode;
    out.mmproj_phase = s.t_mm_phase.load(std::memory_order_relaxed);
    {
        static const char * names[] = {"idle", "preprocessing", "evicting", "loading", "encoding", "unloading", "restoring"};
        const int ph = out.mmproj_phase;
        out.mmproj_phase_name = (ph >= 0 && ph < 7) ? names[ph] : "unknown";
    }
    out.mmproj_backend = s.t_mm_backend.load(std::memory_order_relaxed);
    out.mmproj_image_index = s.t_mm_idx.load(std::memory_order_relaxed);
    out.mmproj_image_total = s.t_mm_total.load(std::memory_order_relaxed);
    out.mmproj_tokens = s.t_mm_tokens.load(std::memory_order_relaxed);
    out.mmproj_elapsed_ms = out.mmproj_phase ? std::max(0.0, now_ms() - s.t_mm_phase_start.load(std::memory_order_relaxed)) : 0.0;
    out.mmproj_preprocess_ms_total = s.t_mm_pre_total.load(std::memory_order_relaxed);
    out.mmproj_evict_ms_total = s.t_mm_evict_total.load(std::memory_order_relaxed);
    out.mmproj_load_ms_total = s.t_mm_load_total.load(std::memory_order_relaxed);
    out.mmproj_encode_ms_total = s.t_mm_encode_total.load(std::memory_order_relaxed);
    out.mmproj_unload_ms_total = s.t_mm_unload_total.load(std::memory_order_relaxed);
    out.mmproj_restore_ms_total = s.t_mm_restore_total.load(std::memory_order_relaxed);
    out.mmproj_last_preprocess_ms = s.t_mm_last_pre.load(std::memory_order_relaxed);
    out.mmproj_last_evict_ms = s.t_mm_last_evict.load(std::memory_order_relaxed);
    out.mmproj_last_load_ms = s.t_mm_last_load.load(std::memory_order_relaxed);
    out.mmproj_last_encode_ms = s.t_mm_last_encode.load(std::memory_order_relaxed);
    out.mmproj_last_unload_ms = s.t_mm_last_unload.load(std::memory_order_relaxed);
    out.mmproj_last_restore_ms = s.t_mm_last_restore.load(std::memory_order_relaxed);
    out.mmproj_images_total = s.t_mm_images.load(std::memory_order_relaxed);
    out.mmproj_gpu_encodes = s.t_mm_gpu_enc.load(std::memory_order_relaxed);
    out.mmproj_cpu_encodes = s.t_mm_cpu_enc.load(std::memory_order_relaxed);
    out.mmproj_cache_hits = s.t_mm_cache_hits.load(std::memory_order_relaxed);
    out.mmproj_evicted_bytes = s.t_mm_evicted_bytes.load(std::memory_order_relaxed);
    out.mmproj_vram_free_mib = s.t_mm_vram_free.load(std::memory_order_relaxed);
    return out;
}

bool glimmer_engine::prepare_projector_gpu(size_t needed_mib) { return state->prepare_projector_gpu_impl(needed_mib); }
void glimmer_engine::restore_projector_gpu() { state->restore_projector_gpu_impl(); }
bool glimmer_engine::session_save(const std::string & path, int & n_tokens) { return state->session_save_impl(path, n_tokens); }
bool glimmer_engine::session_restore(const std::string & path, std::vector<llama_token> & out_tokens) { return state->session_restore_impl(path, out_tokens); }

double glimmer_engine::vram_free_mib() {
    size_t fb = 0, tb = 0;
    if (cudaMemGetInfo(&fb, &tb) != cudaSuccess) return 0.0;
    return (double)fb / (1024.0 * 1024.0);
}
bool glimmer_engine::projector_eviction_active() const { return state->dyn_active; }
void glimmer_engine::mmproj_phase_begin(int phase, int backend, int image_index, int image_total, int tokens) {
    state->mmproj_phase_begin(phase, backend, image_index, image_total, tokens);
}
void glimmer_engine::mmproj_phase_end() { state->mmproj_phase_end(); }
void glimmer_engine::mmproj_cache_hit() { state->t_mm_cache_hits.fetch_add(1, std::memory_order_relaxed); }

glimmer_stats glimmer_engine::generate(const tokens & prompt, const std::vector<glimmer_media> & media, int limit, bool cache,
                                        const std::function<bool(llama_token)> & emit, const std::function<bool()> & cancelled,
                                        const std::function<llama_token(int)> & sample) {
    auto & s = *state;
    glimmer_stats stats;
    if (prompt.empty() || limit <= 0) return stats;
    const double start = now_ms();
    const bool gpu = !sample && !s.adapter;
    if (gpu != s.gpu_pick) {
        if (gpu) {
            llama_sampler_free(s.greedy.sampler);
            s.greedy.sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
            llama_sampler_chain_add(s.greedy.sampler, llama_sampler_init_greedy());
        }
        GGML_ASSERT(llama_set_sampler(s.ctx, 0, gpu ? s.greedy.sampler : nullptr));
        s.gpu_pick = gpu;
    }
    auto target_pick = [&](int row) { return sample ? sample(row) : s.pick(row); };
    const int pp = int(prompt.size());
    s.t_requests.fetch_add(1, std::memory_order_relaxed);
    s.t_last_prompt_tokens.store(pp, std::memory_order_relaxed);
    s.t_current_generated.store(0, std::memory_order_relaxed);
    s.t_phase.store(1, std::memory_order_relaxed);
    const bool reusable = prompt.size() > s.prefix.size() || (prompt.size() == s.prefix.size() && s.cached_greedy && !sample);
    if (s.adapter && !media.empty()) throw std::runtime_error("--glimmer-mode solo does not support images");
    if (cache && reusable && s.same_prefix(prompt, media)) {
        if (s.split) {
            stats.cached = s.reuse_continuation(prompt);
            if (stats.cached) s.t_continuation_reuses.fetch_add(1, std::memory_order_relaxed);
        }
        if (!stats.cached) {
            stats.cached = int(s.prefix.size());
            g6basin.truncate(stats.cached);
            restore_state(s.ctx, s.target_state);
            if (s.df) restore_state(s.dft.ctx, s.draft_state);
        }
    } else {
        s.prefix.clear();
        g6basin.reset();
        llama_memory_clear(llama_get_memory(s.ctx), true);
        if (s.df) llama_memory_clear(llama_get_memory(s.dft.ctx), true);
    }
    s.t_last_cached_tokens.store(stats.cached, std::memory_order_relaxed);
    s.t_last_prefill_done.store(stats.cached, std::memory_order_relaxed);
    s.t_pos.store(stats.cached, std::memory_order_relaxed);
    s.continuation.clear();
    if (stats.cached < pp) {
        if (pp - stats.cached > s.small_batch) s.set_phase(false);
        bool done = false;
        try {
            done = s.prefill(prompt, media, stats.cached, cancelled);
        } catch (...) {
            // The KV holds part of this prompt: drop the cache so the next request starts clean.
            s.prefix.clear();
            llama_synchronize(s.ctx);
            s.t_phase.store(0, std::memory_order_relaxed);
            throw;
        }
        if (!done) {
            s.prefix.clear();
            llama_synchronize(s.ctx);
            s.t_phase.store(0, std::memory_order_relaxed);
            return stats;
        }
        s.first = target_pick(-1);
        s.cached_greedy = !sample;
        if (cache) {
            save_state(s.ctx, s.target_state);
            if (s.df) save_state(s.dft.ctx, s.draft_state);
            s.prefix = prompt;
            s.prefix_media = media;
            for (auto & m : s.prefix_media) m.encode = nullptr; // it refers to the finished request
        }
    }
    s.set_phase(true);
    s.t_phase.store(2, std::memory_order_relaxed);
    const double begin = now_ms();
    stats.prompt_ms = begin - start;
    impl::atomic_add(s.t_prompt_ms_total, stats.prompt_ms);
    s.t_prompt_tokens_total.fetch_add(uint64_t(pp - stats.cached), std::memory_order_relaxed);
    s.t_prompt_cached_total.fetch_add(uint64_t(stats.cached), std::memory_order_relaxed);
    if (stats.prompt_ms > 0.0 && pp > stats.cached) {
        s.t_last_req_prompt_tps.store(1000.0 * (pp - stats.cached) / stats.prompt_ms, std::memory_order_relaxed);
    }
    const bool trace = s.trace;
    const bool lookup = s.split && s.ngram;
    glimmer_phases phases;
    for (int i = std::max(0, pp - 64); i < pp; ++i) {
        if (prompt[i] != LLAMA_TOKEN_NULL) phases.observe(s.vocab, prompt[i]);
    }
    tokens history;
    if (lookup) {
        history.assign(prompt.end() - std::min(pp, 16384), prompt.end());
        history.erase(std::remove(history.begin(), history.end(), LLAMA_TOKEN_NULL), history.end());
    }
    int retry = 0;
    controller policy;
    int emitted = 0;
    tokens next;
    auto anchor = s.first;
    while (emitted < limit && !cancelled()) {
        const int pos = pp + emitted;
        const int room = s.capacity - pos;
        const double t = now_ms();
        tokens ids(1, anchor);
        bool copied = false;
        constexpr int depth = 4;
        const bool joint = s.adapter && room >= 3 * depth + 2;
        if (joint) {
            ids.insert(ids.end(), next.begin(), next.end());
            ids.resize(depth + 1, mask);
        } else if (s.df && room >= 16) {
            if (lookup && phases.code && !retry) {
                const auto match = common_ngram_simple_draft({12, 15}, history, anchor);
                // Never copy through a Glimmer recipient or turn delimiter.
                if (match.size() == 15 && std::none_of(match.begin(), match.end(), [](llama_token id) { return id >= 200000; })) {
                    ids.insert(ids.end(), match.begin(), match.end());
                    copied = true;
                }
            }
            if (!copied) {
                s.dft.propose(pos, 15, ids);
                const int width = s.mode == "da" ? policy.choose_dflash(s.dft.confidence) : policy.choose_dflash_margin(s.dft.confidence, [] { const char * e = getenv("G11_DFLASH_MARGIN"); return e ? atof(e) : 0.25; }());
                ids.resize(width + 1);
            }
        }
        const int width = int(ids.size()) - 1;
        if (joint) {
            ids.resize(3 * depth + 2, mask);
        }
        const double verify = now_ms();
        stats.proposal_ms += verify - t;
        g6basin.begin(pos, int(ids.size()), false, joint ? depth : 0);
        s.submit(pos, ids, joint ? depth : 0);
        const double elapsed = now_ms() - verify;
        stats.verify_ms += elapsed;
        stats.proposed += width;
        ++stats.rounds;
        auto phase = glimmer_phases::transition;
        int committed = 0;
        int rd_reasoning = 0;
        int rd_output = 0;
        int rd_last_phase = int(phases.channel);
        bool stop = false;
        do {
            const auto current = phases.observe(s.vocab, anchor);
            if (!committed) phase = current;
            else if (phase != current) phase = glimmer_phases::transition;
            if (current == glimmer_phases::reasoning) ++rd_reasoning;
            else if (current != glimmer_phases::transition) ++rd_output;
            rd_last_phase = int(current);
            if (cache && s.split) s.continuation.push_back(anchor);
            ++committed;
            ++emitted;
            stop = !emit(anchor) || llama_vocab_is_eog(s.vocab, anchor) || emitted == limit;
            if (!stop) anchor = target_pick(committed - 1);
        } while (!stop && committed <= width && anchor == ids[committed]);
        stats.accepted += committed - 1;
        next.clear();
        // Only the causal prefix enters KV. Mask rows predict candidates for the next round.
        if (joint && !stop) {
            for (int k = 0; k < depth; ++k) next.push_back(s.pick(depth + 1 + committed + k, true));
        }
        if (committed < int(ids.size())) s.rollback(pos + committed);
        g6basin.finish(committed);
        if (s.df) {
            policy.update(width, elapsed);
            s.dft.inject(pos, committed);
        }
        if (lookup) {
            history.insert(history.end(), ids.begin(), ids.begin() + committed);
            if (history.size() > 32768) history.erase(history.begin(), history.begin() + 16384);
            if (retry) --retry;
            if (copied && committed < 8) retry = 4;
        }
        const double round_end = now_ms();
        const double rd_ms = round_end - t;
        const double rd_tps = rd_ms > 0.0 ? 1000.0 * committed / rd_ms : 0.0;
        const double prev_rd_tps = s.t_rolling_decode_tps.load(std::memory_order_relaxed);
        if (rd_tps > 0.0) {
            s.t_last_round_tps.store(rd_tps, std::memory_order_relaxed);
            s.t_rolling_decode_tps.store(prev_rd_tps > 0.0 ? 0.25 * rd_tps + 0.75 * prev_rd_tps : rd_tps, std::memory_order_relaxed);
        }
        if (rd_reasoning > 0 && committed > 0) {
            const double slice_ms = rd_ms * double(rd_reasoning) / committed;
            stats.reasoning_tokens += rd_reasoning;
            stats.reasoning_ms += slice_ms;
            s.t_reasoning_tokens_total.fetch_add(uint64_t(rd_reasoning), std::memory_order_relaxed);
            impl::atomic_add(s.t_reasoning_ms_total, slice_ms);
        }
        if (rd_output > 0 && committed > 0) {
            const double slice_ms = rd_ms * double(rd_output) / committed;
            stats.output_tokens += rd_output;
            stats.output_ms += slice_ms;
            s.t_output_tokens_total.fetch_add(uint64_t(rd_output), std::memory_order_relaxed);
            impl::atomic_add(s.t_output_ms_total, slice_ms);
        }
        s.t_rounds_total.fetch_add(1, std::memory_order_relaxed);
        s.t_proposed_total.fetch_add(uint64_t(width), std::memory_order_relaxed);
        s.t_accepted_total.fetch_add(uint64_t(committed - 1), std::memory_order_relaxed);
        s.t_emitted_total.fetch_add(uint64_t(committed), std::memory_order_relaxed);
        s.t_current_generated.store(uint64_t(emitted), std::memory_order_relaxed);
        s.t_last_width.store(width, std::memory_order_relaxed);
        s.t_last_drafter.store(joint ? 2 : copied ? 3 : width ? 1 : 0, std::memory_order_relaxed);
        s.t_last_token_phase.store(rd_last_phase, std::memory_order_relaxed);
        if (copied) s.t_ngram_rounds_total.fetch_add(1, std::memory_order_relaxed);
        impl::atomic_add(s.t_proposal_ms_total, verify - t);
        impl::atomic_add(s.t_verify_ms_total, elapsed);
        impl::atomic_add(s.t_decode_ms_total, rd_ms);
        s.t_pos.store(pos + committed, std::memory_order_relaxed);
        s.t_last_committed.store(committed, std::memory_order_relaxed);
        s.t_last_proposal_ms.store(verify - t, std::memory_order_relaxed);
        s.t_last_verify_ms.store(elapsed, std::memory_order_relaxed);
        s.t_last_round_ms.store(rd_ms, std::memory_order_relaxed);
        if (trace) {
            fprintf(stderr, "glimmer_round: phase=%s drafter=%s pos=%d width=%d rows=%zu committed=%d accepted=%d acceptance=%.5f proposal_ms=%.3f verify_ms=%.3f total_ms=%.3f tps=%.2f\n",
                    phases.name(phase), joint ? "solo" : copied ? "ngram" : width ? "dflash" : "base", pos, width, ids.size(), committed, committed - 1,
                    width ? double(committed - 1) / width : 0., verify - t, elapsed, rd_ms, committed * 1000. / rd_ms);
        }
        if (stop) break;
    }
    stats.emitted = emitted;
    stats.decode_ms = now_ms() - begin;
    s.t_last_req_generated.store(emitted, std::memory_order_relaxed);
    if (stats.decode_ms > 0.0 && emitted > 0) {
        s.t_last_req_decode_tps.store(1000.0 * emitted / stats.decode_ms, std::memory_order_relaxed);
    }
    s.t_phase.store(0, std::memory_order_relaxed);
    const int rounds = std::max(1, stats.rounds);
    size_t free_b, total_b;
    CU(cudaMemGetInfo(&free_b, &total_b));
    s.t_last_free_mib.store(free_b / mib, std::memory_order_relaxed);
    fprintf(stderr, "glimmer: mode=%s pp=%d cached=%d pp_ms=%.2f emitted=%d rounds=%d commit=%.3f proposal_ms/rd=%.3f verify_ms/rd=%.3f decode_ms=%.2f free_mib=%.2f\n",
            s.mode.c_str(), pp, stats.cached, stats.prompt_ms, emitted, stats.rounds, double(emitted) / rounds,
            stats.proposal_ms / rounds, stats.verify_ms / rounds, stats.decode_ms, free_b / mib);
    return stats;
}
