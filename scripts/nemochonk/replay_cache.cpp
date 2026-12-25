// Phase E standalone cache replay and theoretical bounds simulator for NemoChonk Nano (NCT1 traces).
// Supports global and per-layer capacity allocation, separate VRAM + RAM tiers (exclusive or inclusive),
// baseline policies (static_global, static_per_layer, lru, lfu_age, hot_plus_lru, belady),
// compulsory vs capacity misses, cold-start vs steady-state reporting, and SSD/H2D bandwidth feasibility.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#pragma pack(push, 1)
struct nct1_header {
    char     magic[4]; // "NCT1"
    uint32_t version;  // 1
    uint32_t hdr_bytes;
    uint32_t flags;    // bit0=scores, bit1=events, bit2=token_id
    uint16_t n_blocks;
    uint16_t n_moe_layers;
    uint16_t n_expert;
    uint16_t topk;
    uint32_t expert_bytes;
    uint32_t session_id;
    uint64_t n_records;
    uint64_t reserved[3];
};

struct nct1_rec_base {
    uint32_t session_id;
    uint32_t request_id;
    int32_t  pos;
    int32_t  token_id;
    uint16_t layer;
    uint8_t  phase; // 0=decode, 1=prefill
    uint8_t  flags;
    uint16_t ids[10];
};
#pragma pack(pop)

struct route_step {
    uint32_t session_id;
    uint32_t request_id;
    int32_t  pos;
    int32_t  token_id;
    uint16_t moe_idx; // 0..27
    uint16_t block_id;
    uint8_t  phase;
    uint16_t ids[10];
};

struct trace_data {
    nct1_header hdr{};
    std::vector<uint16_t> moe_blocks;
    std::vector<int32_t> block_to_moe;
    std::vector<route_step> steps;
    size_t n_tokens = 0;
};

static trace_data load_nct1(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open trace: " + path);
    trace_data td;
    if (!f.read(reinterpret_cast<char *>(&td.hdr), sizeof(td.hdr))) {
        throw std::runtime_error("short NCT1 header: " + path);
    }
    if (std::memcmp(td.hdr.magic, "NCT1", 4) != 0 || td.hdr.version != 1 || td.hdr.topk != 10) {
        throw std::runtime_error("invalid NCT1 header: " + path);
    }
    td.moe_blocks.resize(td.hdr.n_moe_layers);
    if (!f.read(reinterpret_cast<char *>(td.moe_blocks.data()), td.moe_blocks.size() * sizeof(uint16_t))) {
        throw std::runtime_error("short NCT1 moe_blocks table");
    }
    td.block_to_moe.assign(td.hdr.n_blocks, -1);
    for (uint16_t i = 0; i < td.hdr.n_moe_layers; ++i) {
        td.block_to_moe[td.moe_blocks[i]] = i;
    }
    const bool has_scores = (td.hdr.flags & 1u) != 0;
    const size_t rec_bytes = sizeof(nct1_rec_base) + (has_scores ? td.hdr.topk * sizeof(float) : 0);
    std::vector<uint8_t> buf(rec_bytes);
    size_t seen_layer0 = 0;
    while (f.read(reinterpret_cast<char *>(buf.data()), (std::streamsize) rec_bytes)) {
        nct1_rec_base r;
        std::memcpy(&r, buf.data(), sizeof(r));
        if (r.layer >= td.hdr.n_blocks || td.block_to_moe[r.layer] < 0) {
            continue;
        }
        const int32_t midx = td.block_to_moe[r.layer];
        route_step st;
        st.session_id = r.session_id;
        st.request_id = r.request_id;
        st.pos = r.pos;
        st.token_id = r.token_id;
        st.moe_idx = (uint16_t) midx;
        st.block_id = r.layer;
        st.phase = r.phase;
        for (int k = 0; k < 10; ++k) {
            if (r.ids[k] >= td.hdr.n_expert) {
                throw std::runtime_error("expert id out of range in NCT1");
            }
            st.ids[k] = r.ids[k];
        }
        td.steps.push_back(st);
        if (midx == 0) seen_layer0++;
    }
    td.n_tokens = seen_layer0;
    return td;
}

static std::vector<int32_t> build_static_rank_global(const trace_data & train) {
    const int L = train.hdr.n_moe_layers;
    const int E = train.hdr.n_expert;
    const int N = L * E;
    std::vector<uint64_t> cnt(N, 0);
    for (const auto & s : train.steps) {
        const int base = s.moe_idx * E;
        for (int k = 0; k < 10; ++k) cnt[base + s.ids[k]]++;
    }
    std::vector<int32_t> order(N);
    for (int i = 0; i < N; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        return cnt[a] != cnt[b] ? cnt[a] > cnt[b] : a < b;
    });
    return order;
}

static std::vector<std::vector<int32_t>> build_static_rank_per_layer(const trace_data & train) {
    const int L = train.hdr.n_moe_layers;
    const int E = train.hdr.n_expert;
    std::vector<std::vector<int32_t>> orders(L);
    for (int l = 0; l < L; ++l) {
        std::vector<uint64_t> cnt(E, 0);
        for (const auto & s : train.steps) {
            if (s.moe_idx == l) {
                for (int k = 0; k < 10; ++k) cnt[s.ids[k]]++;
            }
        }
        orders[l].resize(E);
        for (int e = 0; e < E; ++e) orders[l][e] = e;
        std::stable_sort(orders[l].begin(), orders[l].end(), [&](int32_t a, int32_t b) {
            return cnt[a] != cnt[b] ? cnt[a] > cnt[b] : a < b;
        });
    }
    return orders;
}

struct metrics {
    uint64_t refs = 0;
    uint64_t vram_hits = 0;
    uint64_t ram_hits = 0;
    uint64_t ssd_misses = 0;
    uint64_t compulsory_misses = 0;
    uint64_t capacity_misses = 0;
    uint64_t vram_admits = 0;
    uint64_t vram_evicts = 0;
    uint64_t ram_admits = 0;
    uint64_t ram_evicts = 0;
    uint64_t h2d_bytes = 0;
    uint64_t ssd_bytes = 0;
    uint64_t tokens = 0;
    uint64_t max_unique_res = 0;
    uint64_t max_duplicates = 0;
};

// Simple O(log C) or O(1) indexed LRU / LFU-age / Belady pool for one partition (either global or one layer).
struct tier_pool {
    int cap = 0;
    int fixed = 0;
    std::string policy;
    std::vector<uint8_t> in_cache;
    std::vector<uint8_t> is_fixed;
    std::vector<uint64_t> last_use;
    std::vector<double> crf;
    std::vector<uint64_t> crf_ts;
    int resident = 0;
    uint64_t clock = 0;

    // For LRU: min-heap (last_use, key) with lazy deletion.
    using pq_min = std::priority_queue<std::pair<uint64_t, int32_t>, std::vector<std::pair<uint64_t, int32_t>>, std::greater<>>;
    pq_min lru_pq;
    // For LFU-age (CRF half-life 128 tokens * 28? Use token-step clock): max/min heap of score? Small cap: scan if <= 1024, else bucketed min-heap.
    struct lfu_ent {
        double score;
        uint64_t ts;
        int32_t key;
        bool operator>(const lfu_ent & o) const {
            return score != o.score ? score > o.score : ts > o.ts;
        }
    };
    std::priority_queue<lfu_ent, std::vector<lfu_ent>, std::greater<>> lfu_pq;
    // For Belady: max-heap (next_use, key) with lazy deletion.
    std::priority_queue<std::pair<uint32_t, int32_t>> belady_pq;
    std::vector<uint32_t> cur_next_use;
    double half_life_steps = 128.0 * 28.0;

    void init(int n_keys, int capacity, int n_fixed, const std::string & pol, double hl_steps) {
        cap = capacity;
        fixed = std::min(n_fixed, capacity);
        policy = pol;
        half_life_steps = hl_steps;
        in_cache.assign(n_keys, 0);
        is_fixed.assign(n_keys, 0);
        last_use.assign(n_keys, 0);
        crf.assign(n_keys, 0.0);
        crf_ts.assign(n_keys, 0);
        cur_next_use.assign(n_keys, UINT32_MAX);
        resident = 0;
        while (!lru_pq.empty()) lru_pq.pop();
        while (!lfu_pq.empty()) lfu_pq.pop();
        while (!belady_pq.empty()) belady_pq.pop();
    }

    void pin_key(int32_t key) {
        if (resident >= cap || in_cache[key]) return;
        in_cache[key] = 1;
        is_fixed[key] = 1;
        resident++;
    }

    void touch(int32_t key, uint32_t next_use) {
        clock++;
        last_use[key] = clock;
        if (policy == "lru" || policy == "hot_plus_lru") {
            if (!is_fixed[key]) lru_pq.push({ clock, key });
        } else if (policy == "lfu_age") {
            double dt = (double) (clock - crf_ts[key]);
            double val = crf[key] * std::exp2(-dt / half_life_steps) + 1.0;
            crf[key] = val;
            crf_ts[key] = clock;
            if (!is_fixed[key]) lfu_pq.push({ val, clock, key });
        } else if (policy == "belady") {
            cur_next_use[key] = next_use;
            if (!is_fixed[key]) belady_pq.push({ next_use, key });
        }
    }

    int32_t evict_one() {
        if (policy == "lru" || policy == "hot_plus_lru") {
            while (!lru_pq.empty()) {
                auto [ts, k] = lru_pq.top();
                lru_pq.pop();
                if (in_cache[k] && !is_fixed[k] && last_use[k] == ts) {
                    in_cache[k] = 0;
                    resident--;
                    return k;
                }
            }
        } else if (policy == "lfu_age") {
            while (!lfu_pq.empty()) {
                auto e = lfu_pq.top();
                lfu_pq.pop();
                if (in_cache[e.key] && !is_fixed[e.key] && crf_ts[e.key] == e.ts) {
                    in_cache[e.key] = 0;
                    resident--;
                    return e.key;
                }
            }
        } else if (policy == "belady") {
            while (!belady_pq.empty()) {
                auto [nu, k] = belady_pq.top();
                belady_pq.pop();
                if (in_cache[k] && !is_fixed[k] && cur_next_use[k] == nu) {
                    in_cache[k] = 0;
                    resident--;
                    return k;
                }
            }
        }
        return -1;
    }

    bool can_admit_dynamic() const {
        return cap > fixed;
    }
};

struct sim_result {
    std::string policy;
    std::string scope; // global or per_layer
    std::string tier_mode; // exclusive or inclusive
    int vram_slots;
    int ram_slots;
    double hot_frac;
    metrics total;
    metrics cold;
    metrics steady;
};

static sim_result run_sim(
    const trace_data & eval,
    const std::vector<int32_t> & global_rank,
    const std::vector<std::vector<int32_t>> & layer_rank,
    const std::vector<uint32_t> * next_use_arr, // flat [eval.steps.size() * 10]
    const std::string & policy,
    const std::string & scope,
    const std::string & tier_mode,
    int vram_slots,
    int ram_slots,
    double hot_frac,
    size_t warmup_tokens,
    double nvme_gb_s,
    double h2d_gb_s) {

    const int L = eval.hdr.n_moe_layers;
    const int E = eval.hdr.n_expert;
    const int N_ALL = L * E;
    const uint64_t exp_b = eval.hdr.expert_bytes;
    const bool is_global = (scope == "global");
    const bool is_static = (policy == "static_global" || policy == "static_per_layer");
    const bool inclusive = (tier_mode == "inclusive");
    const int n_part = is_global ? 1 : L;
    const int keys_per_part = is_global ? N_ALL : E;

    std::vector<tier_pool> vram(n_part), ram(n_part);
    for (int p = 0; p < n_part; ++p) {
        const int vcap = is_global ? vram_slots : (vram_slots / L + (p < (vram_slots % L) ? 1 : 0));
        const int rcap = is_global ? ram_slots : (ram_slots / L + (p < (ram_slots % L) ? 1 : 0));
        const int vfix = is_static ? vcap : (policy == "hot_plus_lru" ? (int) std::llround(vcap * hot_frac) : 0);
        const int rfix = is_static ? rcap : 0;
        const double hl = is_global ? (128.0 * 28.0 * 10.0) : (128.0 * 10.0);
        const std::string ram_pol = (policy == "hot_plus_lru") ? "lru" : policy;
        vram[p].init(keys_per_part, vcap, vfix, policy, hl);
        ram[p].init(keys_per_part, rcap, rfix, ram_pol, hl);

        if (vfix > 0) {
            if (is_global) {
                if (policy == "static_per_layer") {
                    // Fill per-layer round-robin rank into global pool.
                    int added = 0;
                    for (int rk = 0; rk < E && added < vfix; ++rk) {
                        for (int l = 0; l < L && added < vfix; ++l) {
                            vram[0].pin_key(l * E + layer_rank[l][rk]);
                            added++;
                        }
                    }
                } else {
                    for (int i = 0; i < vfix && i < N_ALL; ++i) vram[0].pin_key(global_rank[i]);
                }
            } else {
                for (int i = 0; i < vfix && i < E; ++i) vram[p].pin_key(layer_rank[p][i]);
            }
        }
        if (rfix > 0) {
            if (is_global) {
                int added = 0;
                if (policy == "static_per_layer") {
                    for (int rk = 0; rk < E && added < rfix; ++rk) {
                        for (int l = 0; l < L && added < rfix; ++l) {
                            int32_t k = l * E + layer_rank[l][rk];
                            if (!inclusive && vram[0].in_cache[k]) continue;
                            ram[0].pin_key(k);
                            added++;
                        }
                    }
                } else {
                    for (int i = 0; i < N_ALL && added < rfix; ++i) {
                        int32_t k = global_rank[i];
                        if (!inclusive && vram[0].in_cache[k]) continue;
                        ram[0].pin_key(k);
                        added++;
                    }
                }
            } else {
                int added = 0;
                for (int i = 0; i < E && added < rfix; ++i) {
                    int32_t k = layer_rank[p][i];
                    if (!inclusive && vram[p].in_cache[k]) continue;
                    ram[p].pin_key(k);
                    added++;
                }
            }
        }
    }

    std::vector<uint8_t> ever_seen(N_ALL, 0);
    sim_result res;
    res.policy = policy;
    res.scope = scope;
    res.tier_mode = tier_mode;
    res.vram_slots = vram_slots;
    res.ram_slots = ram_slots;
    res.hot_frac = hot_frac;

    size_t tok_seen = 0;
    for (size_t si = 0; si < eval.steps.size(); ++si) {
        const auto & st = eval.steps[si];
        if (st.moe_idx == 0) tok_seen++;
        const bool is_cold = (tok_seen <= warmup_tokens);
        metrics & m = is_cold ? res.cold : res.steady;
        if (st.moe_idx == 0) {
            m.tokens++;
            res.total.tokens++;
        }
        const int p = is_global ? 0 : (int) st.moe_idx;
        tier_pool & vp = vram[p];
        tier_pool & rp = ram[p];

        for (int k = 0; k < 10; ++k) {
            const int32_t gkey = (int32_t) st.moe_idx * E + st.ids[k];
            const int32_t key = is_global ? gkey : (int32_t) st.ids[k];
            const uint32_t nu = next_use_arr ? (*next_use_arr)[si * 10 + k] : UINT32_MAX;
            const bool compulsory = !ever_seen[gkey];
            ever_seen[gkey] = 1;

            m.refs++;
            res.total.refs++;
            if (vp.in_cache[key]) {
                m.vram_hits++;
                res.total.vram_hits++;
                vp.touch(key, nu);
                if (inclusive && rp.in_cache[key]) rp.touch(key, nu);
                continue;
            }
            if (rp.cap > 0 && rp.in_cache[key]) {
                m.ram_hits++;
                res.total.ram_hits++;
                // Promote from RAM to VRAM (if dynamic VRAM enabled).
                if (!is_static && vp.can_admit_dynamic()) {
                    if (!inclusive) {
                        rp.in_cache[key] = 0;
                        rp.resident--;
                    } else {
                        rp.touch(key, nu);
                    }
                    int32_t ev = -1;
                    if (vp.resident >= vp.cap) {
                        ev = vp.evict_one();
                        if (ev >= 0) {
                            m.vram_evicts++;
                            res.total.vram_evicts++;
                            if (!inclusive && rp.can_admit_dynamic()) {
                                if (rp.resident >= rp.cap) {
                                    if (rp.evict_one() >= 0) {
                                        m.ram_evicts++;
                                        res.total.ram_evicts++;
                                    }
                                }
                                rp.in_cache[ev] = 1;
                                rp.resident++;
                                rp.touch(ev, vp.cur_next_use[ev]);
                                m.ram_admits++;
                                res.total.ram_admits++;
                            }
                        }
                    }
                    vp.in_cache[key] = 1;
                    vp.resident++;
                    vp.touch(key, nu);
                    m.vram_admits++;
                    res.total.vram_admits++;
                    m.h2d_bytes += exp_b;
                    res.total.h2d_bytes += exp_b;
                } else {
                    // Static mode: stream transiently over H2D without altering resident bank.
                    rp.touch(key, nu);
                    m.h2d_bytes += exp_b;
                    res.total.h2d_bytes += exp_b;
                }
                continue;
            }
            // SSD miss!
            m.ssd_misses++;
            res.total.ssd_misses++;
            if (compulsory) {
                m.compulsory_misses++;
                res.total.compulsory_misses++;
            } else {
                m.capacity_misses++;
                res.total.capacity_misses++;
            }
            m.ssd_bytes += exp_b;
            res.total.ssd_bytes += exp_b;
            m.h2d_bytes += exp_b;
            res.total.h2d_bytes += exp_b;

            if (!is_static && vp.can_admit_dynamic()) {
                int32_t ev = -1;
                if (vp.resident >= vp.cap) {
                    ev = vp.evict_one();
                    if (ev >= 0) {
                        m.vram_evicts++;
                        res.total.vram_evicts++;
                        if (!inclusive && rp.can_admit_dynamic()) {
                            if (rp.resident >= rp.cap) {
                                if (rp.evict_one() >= 0) {
                                    m.ram_evicts++;
                                    res.total.ram_evicts++;
                                }
                            }
                            rp.in_cache[ev] = 1;
                            rp.resident++;
                            rp.touch(ev, UINT32_MAX);
                            m.ram_admits++;
                            res.total.ram_admits++;
                        }
                    }
                }
                vp.in_cache[key] = 1;
                vp.resident++;
                vp.touch(key, nu);
                m.vram_admits++;
                res.total.vram_admits++;
                if (inclusive && rp.can_admit_dynamic()) {
                    if (rp.resident >= rp.cap) {
                        if (rp.evict_one() >= 0) {
                            m.ram_evicts++;
                            res.total.ram_evicts++;
                        }
                    }
                    rp.in_cache[key] = 1;
                    rp.resident++;
                    rp.touch(key, nu);
                    m.ram_admits++;
                    res.total.ram_admits++;
                }
            } else if (!is_static && rp.can_admit_dynamic()) {
                if (rp.resident >= rp.cap) {
                    if (rp.evict_one() >= 0) {
                        m.ram_evicts++;
                        res.total.ram_evicts++;
                    }
                }
                rp.in_cache[key] = 1;
                rp.resident++;
                rp.touch(key, nu);
                m.ram_admits++;
                res.total.ram_admits++;
            }
        }
    }

    // Exact end-of-trace unique resident & duplicate counts across all tiers.
    uint64_t uniq = 0, dup = 0;
    for (int p = 0; p < n_part; ++p) {
        for (int k = 0; k < keys_per_part; ++k) {
            bool iv = vram[p].in_cache[k];
            bool ir = ram[p].in_cache[k];
            if (iv || ir) uniq++;
            if (iv && ir) dup++;
        }
    }
    res.total.max_unique_res = uniq;
    res.total.max_duplicates = dup;
    (void) nvme_gb_s;
    (void) h2d_gb_s;
    return res;
}

static std::vector<uint32_t> compute_next_use(const trace_data & eval) {
    const int L = eval.hdr.n_moe_layers;
    const int E = eval.hdr.n_expert;
    std::vector<uint32_t> last(L * E, UINT32_MAX);
    const size_t n = eval.steps.size();
    std::vector<uint32_t> nu(n * 10, UINT32_MAX);
    for (size_t i = n; i-- > 0;) {
        const auto & st = eval.steps[i];
        const int base = st.moe_idx * E;
        for (int k = 9; k >= 0; --k) {
            const uint32_t pos = (uint32_t) (i * 10 + (size_t) k);
            nu[pos] = last[base + st.ids[k]];
            last[base + st.ids[k]] = pos;
        }
    }
    return nu;
}

static std::vector<int> parse_ints(const std::string & s) {
    std::vector<int> res;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) res.push_back(std::stoi(tok));
    }
    return res;
}

int main(int argc, char ** argv) {
    std::string train_path, eval_path, out_json = "research/nemochonk/replay_results.json";
    std::string caps_str = "320,640,960,1280,1600,1920,2560,3200";
    std::string tier_mode = "exclusive";
    int vram_slots_fixed = 640;
    size_t warmup_tokens = 2048;
    double nvme_gb_s = 1.7;
    double h2d_gb_s = 10.0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--train") train_path = next();
        else if (a == "--eval") eval_path = next();
        else if (a == "--out") out_json = next();
        else if (a == "--caps-slots") caps_str = next();
        else if (a == "--vram-slots") vram_slots_fixed = std::stoi(next());
        else if (a == "--tier-mode") tier_mode = next();
        else if (a == "--warmup-tokens") warmup_tokens = (size_t) std::stoull(next());
        else if (a == "--nvme-gb-s") nvme_gb_s = std::stod(next());
        else if (a == "--h2d-gb-s") h2d_gb_s = std::stod(next());
        else {
            fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 1;
        }
    }
    if (eval_path.empty()) {
        fprintf(stderr, "Usage: %s --train TRAIN.nct1 --eval EVAL.nct1 [--caps-slots ...] [--vram-slots N] [--tier-mode exclusive|inclusive] [--warmup-tokens N] [--nvme-gb-s X] [--h2d-gb-s X] [--out FILE]\n", argv[0]);
        return 1;
    }
    if (train_path.empty()) train_path = eval_path;

    auto train = load_nct1(train_path);
    auto eval = load_nct1(eval_path);
    printf("Loaded train=%zu steps (%zu toks), eval=%zu steps (%zu toks), expert_bytes=%u\n",
           train.steps.size(), train.n_tokens, eval.steps.size(), eval.n_tokens, eval.hdr.expert_bytes);

    auto g_rank = build_static_rank_global(train);
    auto l_rank = build_static_rank_per_layer(train);
    auto next_use = compute_next_use(eval);

    auto caps = parse_ints(caps_str);
    FILE * jf = fopen(out_json.c_str(), "w");
    fprintf(jf, "{\n  \"train_path\": \"%s\",\n  \"eval_path\": \"%s\",\n  \"eval_tokens\": %zu,\n"
                "  \"warmup_tokens\": %zu,\n  \"expert_bytes\": %u,\n  \"tier_mode\": \"%s\",\n"
                "  \"vram_slots_fixed\": %d,\n  \"nvme_gb_s\": %.4f,\n  \"h2d_gb_s\": %.4f,\n"
                "  \"note\": \"Belady is a future-aware demand-cache bound under the specified cache model; not deployable and not a universal bound for arbitrary prefetching.\",\n"
                "  \"results\": [\n",
            train_path.c_str(), eval_path.c_str(), eval.n_tokens, warmup_tokens, eval.hdr.expert_bytes,
            tier_mode.c_str(), vram_slots_fixed, nvme_gb_s, h2d_gb_s);
    bool first = true;

    auto emit_r = [&](const sim_result & r) {
        auto write_m = [&](const metrics & m) {
            const double hit_vram = m.refs ? (double) m.vram_hits / m.refs : 0.0;
            const double hit_ram = m.refs ? (double) m.ram_hits / m.refs : 0.0;
            const double hit_tot = hit_vram + hit_ram;
            const double ssd_bpt = m.tokens ? (double) m.ssd_bytes / m.tokens : 0.0;
            const double h2d_bpt = m.tokens ? (double) m.h2d_bytes / m.tokens : 0.0;
            const double ssd_ms = ssd_bpt / (nvme_gb_s * 1e6);
            const double h2d_ms = h2d_bpt / (h2d_gb_s * 1e6);
            const double ssd_max_tps = ssd_ms > 0 ? 1000.0 / ssd_ms : 1e9;
            fprintf(jf,
                "{\"tokens\":%llu,\"refs\":%llu,\"vram_hit\":%.6f,\"ram_hit\":%.6f,\"total_hit\":%.6f,"
                "\"compulsory\":%llu,\"capacity\":%llu,\"ssd_bpt\":%.1f,\"h2d_bpt\":%.1f,"
                "\"ssd_ms_tok\":%.3f,\"h2d_ms_tok\":%.3f,\"ssd_only_max_tps\":%.4f,"
                "\"vram_admits\":%llu,\"vram_evicts\":%llu,\"ram_admits\":%llu,\"ram_evicts\":%llu}",
                (unsigned long long) m.tokens, (unsigned long long) m.refs,
                hit_vram, hit_ram, hit_tot,
                (unsigned long long) m.compulsory_misses, (unsigned long long) m.capacity_misses,
                ssd_bpt, h2d_bpt, ssd_ms, h2d_ms, ssd_max_tps,
                (unsigned long long) m.vram_admits, (unsigned long long) m.vram_evicts,
                (unsigned long long) m.ram_admits, (unsigned long long) m.ram_evicts);
        };
        if (!first) fprintf(jf, ",\n");
        first = false;
        const double total_gib = (double) (r.vram_slots + r.ram_slots) * eval.hdr.expert_bytes / (1024.0 * 1024.0 * 1024.0);
        fprintf(jf, "    {\"policy\":\"%s\",\"scope\":\"%s\",\"tier_mode\":\"%s\","
                    "\"vram_slots\":%d,\"ram_slots\":%d,\"total_slots\":%d,\"total_gib\":%.3f,\"hot_frac\":%.2f,"
                    "\"unique_end\":%llu,\"dup_end\":%llu,\"cold\":",
                r.policy.c_str(), r.scope.c_str(), r.tier_mode.c_str(),
                r.vram_slots, r.ram_slots, r.vram_slots + r.ram_slots, total_gib, r.hot_frac,
                (unsigned long long) r.total.max_unique_res, (unsigned long long) r.total.max_duplicates);
        write_m(r.cold);
        fprintf(jf, ",\"steady\":");
        write_m(r.steady);
        fprintf(jf, ",\"total\":");
        write_m(r.total);
        fprintf(jf, "}");

        const double st_hit = r.steady.refs ? (double) (r.steady.vram_hits + r.steady.ram_hits) / r.steady.refs : 0.0;
        const double st_ssd_mib = r.steady.tokens ? (double) r.steady.ssd_bytes / r.steady.tokens / 1048576.0 : 0.0;
        const double max_tps = st_ssd_mib > 0 ? (nvme_gb_s * 1000.0 / 1.048576) / st_ssd_mib : 9999.0;
        printf("  %-17s %-9s cap=%5d (v=%4d,r=%5d,%.2fGiB) hot=%.2f steady_hit=%.2f%% ssd=%.1fMiB/tok ssd_ceil=%.2f tok/s\n",
               r.policy.c_str(), r.scope.c_str(), r.vram_slots + r.ram_slots, r.vram_slots, r.ram_slots, total_gib, r.hot_frac,
               100.0 * st_hit, st_ssd_mib, max_tps);
    };

    const std::vector<std::string> policies = {
        "static_global", "static_per_layer", "lru", "lfu_age", "hot_plus_lru", "belady"
    };
    for (int cap : caps) {
        const int vs = std::min(cap, vram_slots_fixed);
        const int rs = std::max(0, cap - vs);
        for (const auto & scope : { std::string("global"), std::string("per_layer") }) {
            for (const auto & pol : policies) {
                if (pol == "static_global" && scope == "per_layer") continue;
                if (pol == "hot_plus_lru") {
                    for (double hf : { 0.25, 0.50, 0.75 }) {
                        emit_r(run_sim(eval, g_rank, l_rank, &next_use, pol, scope, tier_mode, vs, rs, hf, warmup_tokens, nvme_gb_s, h2d_gb_s));
                    }
                } else {
                    const std::vector<uint32_t> * nu = (pol == "belady") ? &next_use : nullptr;
                    emit_r(run_sim(eval, g_rank, l_rank, nu, pol, scope, tier_mode, vs, rs, 0.0, warmup_tokens, nvme_gb_s, h2d_gb_s));
                }
            }
        }
    }

    fprintf(jf, "\n  ]\n}\n");
    fclose(jf);
    printf("Wrote %s\n", out_json.c_str());
    return 0;
}
