#pragma once

#include "llama-moe-cache-lru.h"

#include <array>
#include <fstream>
#include <stdexcept>

// N11R stores a prior group per pair and conditional reuse probabilities from n11_profile.py.
struct llama_nemo_reuse {
    static constexpr int groups = 24;
    static constexpr int bursts = 8;
    static constexpr int ages = 10;

    struct history {
        int64_t last = -10000;
        float recent = 0;
        int feature = 0;
    };

    std::vector<history> state;
    std::vector<uint8_t> prior;
    std::array<uint8_t, ages * groups * bursts> rates{};
    std::vector<std::pair<int, int>> loans; // GPU slot and key with a host backing copy

    void load(const char * path, const moe_cache_lru & lru) {
        std::ifstream in(path, std::ios::binary);
        char magic[4];
        prior.resize(40 * 512);
        if (lru.n_expert != 512 || lru.crf.size() != prior.size() ||
            !in.read(magic, 4) || std::string(magic, 4) != "N11R" ||
            !in.read(reinterpret_cast<char *>(prior.data()), prior.size()) ||
            !in.read(reinterpret_cast<char *>(rates.data()), rates.size()) ||
            in.peek() != EOF || *std::max_element(prior.begin(), prior.end()) >= groups) {
            throw std::runtime_error("Invalid Nemo N11R reuse profile");
        }
        state.resize(prior.size());
    }

    void observe(const moe_cache_lru & lru, int layer) {
        for (int expert : lru.uniq) {
            const int key = lru.make_key(layer, expert);
            history & h = state[key];
            const int64_t t = lru.clock[layer];
            const float v = 1 + h.recent * std::exp2((h.last - t) / 16.0f);
            h.last = t;
            h.recent = v;
            h.feature = prior[key] * bursts + (v >= 1.01f) + (v >= 1.25f) + (v >= 1.6f) + (v >= 2) + (v >= 2.75f) + (v >= 4) + (v >= 7);
        }
    }

    bool borrow(int key) const {
        return loans.size() < 10 && rates[state[key].feature] < 100;
    }

    double eviction_score(const moe_cache_lru & lru, int key) const {
        const history & h = state[key];
        const int64_t age = std::max<int64_t>(1, lru.clock[lru.key_layer(key)] - h.last);
        const int bin = 1 + (age >= 2) + (age >= 4) + (age >= 8) + (age >= 16) + (age >= 32) + (age >= 48) + (age >= 64) + (age >= 96);
        const double weight = 1 + rates[bin * groups * bursts + h.feature] / 32.0;
        return (age + 8) / (weight * weight * weight * weight);
    }

    void recycle(moe_cache_lru & lru, const std::vector<int> & directory) {
        lru.recyclable.clear();
        size_t used = 0;
        for (auto [slot, key] : loans) {
            if (lru.key_of[slot] == key && directory[key] >= 0) {
                loans[used++] = {slot, key};
                lru.recyclable.push_back(slot);
            }
        }
        loans.resize(used);
    }
};
