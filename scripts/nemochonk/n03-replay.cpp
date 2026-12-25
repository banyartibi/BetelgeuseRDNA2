// Replay recorded routing (jsonl -> stdin plans) through production ClassLRU.
// stdin: "slots seed_protect seed_min_count seed_age_div seed_window expert_bytes"
//        then plans: "phase il n_tokens n_ids" + n_ids expert ids
// stdout: per-phase hits/misses/fill MiB
#include "llama-moe-cache-lru.h"
#include <cstdio>
#include <vector>

int main() {
    int slots, seed_protect, seed_min_count;
    int64_t seed_age_div, seed_window, expert_bytes;
    if (std::scanf("%d %d %d %lld %lld %lld", &slots, &seed_protect, &seed_min_count,
                   (long long *) &seed_age_div, (long long *) &seed_window, (long long *) &expert_bytes) != 6) {
        return 1;
    }
    moe_cache_lru lru;
    lru.init(40, 512, slots);
    lru.seed_protect   = seed_protect != 0;
    lru.seed_min_count = seed_min_count;
    lru.seed_age_div   = seed_age_div;
    lru.seed_window    = seed_window;
    std::vector<int> map(40 * 512);
    std::fill(map.begin(), map.end(), slots);
    for (int i = 0; i < 40; ++i) {
        lru.slot_map[i] = &map[512 * i];
    }
    std::vector<moe_cache_lru::fill> fills, cpu;
    size_t hits[2] = {}, misses[2] = {};
    uint64_t fill_bytes[2] = {};
    int phase, il;
    int64_t n_tokens;
    int n_ids;
    while (std::scanf("%d %d %lld %d", &phase, &il, (long long *) &n_tokens, &n_ids) == 4) {
        std::vector<int32_t> ids((size_t) n_ids);
        for (int i = 0; i < n_ids; ++i) {
            int v;
            if (std::scanf("%d", &v) != 1) return 1;
            ids[(size_t) i] = v;
        }
        size_t n_hit = 0;
        if (!lru.plan(il, ids.data(), ids.size(), n_tokens, 10, 0,
                      [](size_t) { return size_t(0); }, fills, cpu, n_hit)) {
            // server falls back to host-resident experts for this ubatch: every
            // unique expert is read from the backing file, nothing is cached
            std::vector<int32_t> seen(512, 0);
            size_t uniq = 0;
            for (int32_t id : ids) {
                if (!seen[(size_t) id]) { seen[(size_t) id] = 1; uniq++; }
            }
            misses[phase] += uniq;
            fill_bytes[phase] += uniq * (uint64_t) expert_bytes;
            continue;
        }
        hits[phase] += n_hit;
        misses[phase] += fills.size();
        fill_bytes[phase] += fills.size() * (uint64_t) expert_bytes;
    }
    std::printf("slots=%d seed=%d mincnt=%d div=%lld win=%lld | prefill hits=%zu misses=%zu MiB=%.1f | decode hits=%zu misses=%zu MiB=%.1f\n",
                slots, seed_protect, seed_min_count, (long long) seed_age_div, (long long) seed_window,
                hits[0], misses[0], fill_bytes[0] / 1048576.0,
                hits[1], misses[1], fill_bytes[1] / 1048576.0);
    return 0;
}
