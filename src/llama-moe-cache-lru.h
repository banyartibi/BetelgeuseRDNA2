#pragma once

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens
struct moe_cache_lru {
    static constexpr int   n_class       = 8;     // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7
    static constexpr float crf_half_life = 128.0f; // tokens

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t fixed    = 0; // permanent slots at the start of the bank
    int32_t n_filled = 0; // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert]
    std::vector<int64_t> clock;    // [n_layer]

    // prefill seeding (opt-in): experts selected repeatedly by prefill plans
    // keep an age-discounted retention bonus until seed_until (layer clock)
    bool              seed_protect   = false;
    int64_t           seed_window    = 2048; // tokens of decode-side grace after a prefill plan
    int32_t           seed_min_count = 2;    // prefill plans (ubatches) an expert must appear in
    int64_t           seed_age_div   = 2;    // effective-age divisor while seeded
    std::vector<int64_t> seed_until;         // [n_layer*n_expert], -1 = unseeded
    std::vector<int32_t> pf_count;           // [n_layer*n_expert] prefill-appearance count

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if selected in current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t>  uniq;
    std::vector<int32_t>  misses;
    std::vector<uint64_t> token_zero;

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = n_slots > 0 ? 0 : -1;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        seed_until.assign((size_t) n_layer*n_expert, -1);
        pf_count.assign((size_t) n_layer*n_expert, 0);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
    }

    void set_fixed(int32_t n_fixed) {
        GGML_ASSERT(n_fixed >= 0 && n_fixed <= n_slots);
        fixed = n_filled = n_fixed;
        if (fixed < n_slots) {
            head[0] = fixed;
            prev[fixed] = -1;
        } else {
            head[0] = -1;
            tail[0] = -1;
        }
    }

    // Reset and resize only the replaceable dynamic tail [fixed, new_n_slots), keeping permanent slots [0, fixed) intact.
    void resize_dynamic(int32_t new_n_slots) {
        GGML_ASSERT(new_n_slots >= fixed);
        const int32_t old_empty = empty;
        empty = new_n_slots;
        for (int32_t * sm : slot_map) {
            if (!sm) continue;
            for (int32_t e = 0; e < n_expert; ++e) {
                if (sm[e] >= fixed || sm[e] == old_empty) {
                    sm[e] = empty;
                }
            }
        }
        n_slots = new_n_slots;
        key_of.resize(n_slots, -1);
        for (int32_t s = fixed; s < n_slots; ++s) {
            key_of[s] = -1;
        }
        prev.resize(n_slots);
        next.resize(n_slots);
        list_of.assign(n_slots, 0);
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        for (int32_t s = fixed; s < n_slots; ++s) {
            prev[s] = s > fixed ? s - 1 : -1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        n_filled = fixed;
        if (fixed < n_slots) {
            head[0] = fixed;
            tail[0] = n_slots - 1;
        }
    }

    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    int class_of(int32_t key) const {
        return std::min(n_class - 1, (int) std::log2(crf[key]));
    }

    float decayed_crf(int32_t il, int32_t key) const {
        return crf[key]*std::exp2(-(clock[il] - last_use[key])/crf_half_life);
    }

    void use(int32_t il, int32_t key) {
        crf[key]      = decayed_crf(il, key) + 1.0f;
        last_use[key] = clock[il];
    }

    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false;
        }
        if (key_layer(key) != il) {
            return false;
        }
        return seen[key_expert(key)] == seen_gen;
    }

    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (s >= fixed && !is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    bool seed_active_now = false; // true only while planning a decode ubatch

    int64_t eff_age(int32_t key) const {
        int64_t age = clock[key_layer(key)] - last_use[key];
        if (seed_active_now && clock[key_layer(key)] < seed_until[key]) {
            age /= seed_age_div;
        }
        return age;
    }

    // Optional short-lived replicas. The pager still owns the backing copy.
    std::vector<int32_t> recyclable;

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s;
            }
            const int64_t age   = eff_age(key);
            const double  score = std::ldexp((double) age, -c);
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        seed_active_now = seed_protect && n_tokens == 1;
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            seed_active_now = false;
            return false;
        }

        int32_t * slots = slot_map[il];

        misses.clear();
        size_t n_dyn_hits = 0;
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (seed_protect && n_tokens > 1) {
                if (++pf_count[key] >= seed_min_count) {
                    seed_until[key] = clock[il] + n_tokens + seed_window;
                }
            }
            if (slots[e] < n_slots) {
                if (slots[e] >= fixed) {
                    move(slots[e], class_of(key));
                    n_dyn_hits++;
                }
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        const int32_t dyn_cap = n_slots - fixed;
        if (n_zero == 0 && n_dyn_hits + misses.size() > (size_t) dyn_cap) {
            seed_active_now = false;
            return false;
        }

        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        if (n_dyn_hits + misses.size() > (size_t) dyn_cap) {
            seed_active_now = false;
            return false;
        }

        std::sort(misses.begin(), misses.end());
        GGML_ASSERT(n_dyn_hits + misses.size() <= (size_t) dyn_cap);
        for (int32_t e : misses) {
            int32_t s = -1;
            while (n_tokens == 1 && !recyclable.empty()) {
                const int32_t slot = recyclable.back();
                recyclable.pop_back();
                if (slot >= fixed && slot < n_slots && !is_selected(il, key_of[slot])) {
                    s = slot;
                    break;
                }
            }
            if (s < 0) {
                s = victim(il);
            }
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        seed_active_now = false;
        return true;
    }

    int32_t victim_for_prefetch(int32_t tgt_il, int32_t active_il, const uint8_t * pf_mask) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            int32_t cand_s = -1;
            for (int32_t s = head[c]; s >= 0; s = next[s]) {
                const int32_t key = key_of[s];
                if (key < 0) {
                    return s;
                }
                const int32_t kl = key_layer(key);
                const int32_t ke = key_expert(key);
                if (kl == active_il && seen[ke] == seen_gen) {
                    continue;
                }
                if (kl == tgt_il && pf_mask[ke]) {
                    continue;
                }
                cand_s = s;
                break;
            }
            if (cand_s < 0) {
                continue;
            }
            const int32_t key = key_of[cand_s];
            const int64_t age = eff_age(key);
            const double score = std::ldexp((double) age, -c);
            if (score > res_score) {
                res = cand_s;
                res_score = score;
            }
        }
        return res;
    }

    void prefetch(int32_t tgt_il, int32_t active_il, const std::vector<int32_t> & cand, std::vector<fill> & out_fills) {
        out_fills.clear();
        if (cand.empty() || n_slots <= 0) {
            return;
        }
        int32_t * slots = slot_map[tgt_il];
        if (slots == nullptr) {
            return;
        }
        std::vector<uint8_t> pf_mask(n_expert, 0);
        for (int32_t e : cand) {
            if (e >= 0 && e < n_expert) {
                pf_mask[e] = 1;
            }
        }
        for (int32_t e : cand) {
            if (slots[e] < n_slots) {
                continue;
            }
            const int32_t s = victim_for_prefetch(tgt_il, active_il, pf_mask.data());
            if (s < 0) {
                break;
            }
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(tgt_il, e);
            key_of[s] = key;
            slots[e] = s;
            last_use[key] = clock[tgt_il];
            move(s, 0);
            out_fills.push_back({ e, s });
        }
    }
};
