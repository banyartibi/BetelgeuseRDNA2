// Replay just the decode calls, starting with the empty bank after exit_prefill_phase().
#include "llama-moe-cache-lru.h"
#include <cstdio>
#include <vector>

int main() {
    std::vector<int> map(40*512);
    for (int slots : {79, 1002, 1400, 4400}) {
        moe_cache_lru lru;
        lru.init(40, 512, slots);
        std::fill(map.begin(), map.end(), slots);
        for (int i = 0; i < 40; ++i) {
            lru.slot_map[i] = &map[512*i];
        }
        std::vector<moe_cache_lru::fill> fills, cpu;
        size_t hits = 0, misses = 0;
        int32_t layer, ids[10];
        while (std::scanf("%d", &layer) == 1 && layer != -1) {
            if (layer < 0 || layer >= 40) {
                return 1;
            }
            for (int & id : ids) {
                if (std::scanf("%d", &id) != 1 || id < 0 || id >= 512) {
                    return 1;
                }
            }
            size_t n_hit = 0;
            if (!lru.plan(layer, ids, 10, 1, 10, 0, [](size_t) { return size_t(0); }, fills, cpu, n_hit)) {
                return 1;
            }
            hits += n_hit;
            misses += fills.size();
        }
        std::printf("%d %zu %zu\n", slots, hits, misses);
    }
}
