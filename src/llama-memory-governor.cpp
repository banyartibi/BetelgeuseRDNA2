#include "llama-memory-governor.h"

#include "llama-impl.h"
#include "llama-memory-hybrid.h"
#include "llama-model.h"
#include "llama-moe-cache.h"

#if defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP) // CUDA-only Betelgeuse path
#include "qsa-host-store.h"
#endif

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace {

bool is_gpu_buft(ggml_backend_buffer_type_t buft, ggml_backend_dev_t gpu_dev) {
    if (!buft || ggml_backend_buft_is_host(buft)) return false;
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (!dev) return false;
    if (gpu_dev) return dev == gpu_dev;
    const auto dt = ggml_backend_dev_type(dev);
    return dt == GGML_BACKEND_DEVICE_TYPE_GPU || dt == GGML_BACKEND_DEVICE_TYPE_IGPU;
}

uint32_t env_u32(const char * name, uint32_t def) {
    const char * v = std::getenv(name);
    if (!v || !*v) return def;
    const long parsed = std::strtol(v, nullptr, 10);
    return parsed > 0 ? (uint32_t) parsed : def;
}

} // namespace

void bel_memory_governor::init(size_t reserve_bytes, uint32_t kv_step_cells) {
    safety_reserve_bytes = reserve_bytes;
    step_cells = kv_step_cells > 0 ? kv_step_cells : env_u32("BEL_QSA_KV_STEP_CELLS", 8192);
    const char * gov_env = std::getenv("BEL_MEM_GOVERNOR");
    const char * d_env = std::getenv("BEL_QSA_DIRECT");
    const char * gh_env = std::getenv("BEL_QSA_GPU_HISTORY_MIB");
    enabled = (gov_env && std::strcmp(gov_env, "1") == 0) ||
              (d_env && std::strcmp(d_env, "1") == 0) ||
              (gh_env && *gh_env && std::strcmp(gh_env, "0") != 0);
}

bel_memory_ledger bel_memory_governor::snapshot(
        const llama_model & model,
        llama_memory_i * memory,
        llama_moe_cache * moe_cache,
        ggml_backend_dev_t gpu_dev,
        size_t sched_compute_bytes,
        const char * reason) {
    bel_memory_ledger ledger;
    ledger.step_id = ++step_counter;
    ledger.reason = reason ? reason : "update";
    ledger.safety_reserve_bytes = safety_reserve_bytes;
    ledger.sched_compute_bytes = sched_compute_bytes;

    if (gpu_dev) {
        ggml_backend_dev_memory(gpu_dev, &ledger.vram_free_bytes, &ledger.vram_total_bytes);
    }

    for (const auto & [buft, bytes] : model.memory_breakdown()) {
        if (is_gpu_buft(buft, gpu_dev)) {
            ledger.model_bytes += bytes;
        }
    }

    if (memory) {
        for (const auto & [buft, bytes] : memory->memory_breakdown()) {
            if (is_gpu_buft(buft, gpu_dev)) {
                ledger.idx_recr_bytes += bytes;
            }
        }
        if (const auto * hyb = dynamic_cast<const llama_memory_hybrid *>(memory)) {
            ledger.kv_logical_cells = hyb->get_kv_size();
#if defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP) // CUDA-only Betelgeuse path
            if (const auto * store = hyb->get_host_store()) {
                const auto st = store->statistics();
                ledger.kv_gpu_mapped_bytes = st.gpu_hot_bytes + st.gpu_work_bytes;
                ledger.kv_gpu_reserved_bytes = st.gpu_hot_reserved_bytes;
                if (store->direct()) {
                    ledger.kv_mapped_cells = st.direct_mapped_cells;
                    ledger.kv_mode = st.direct_vmm ? "direct-vmm" : "direct-realloc";
                } else {
                    ledger.overflowed = st.overflowed;
                    ledger.kv_mode = st.overflowed ? "host-overflow" : "host-backed";
                }
            }
#endif
        }
    }

    if (moe_cache) {
        ledger.perm_slots = moe_cache->perm_slots_per_group();
        ledger.dyn_slots = moe_cache->dyn_slots_per_group();
        ledger.dyn_floor_slots = moe_cache->min_prefill_dyn_slots();
        if (moe_cache->has_split_banks()) {
            ledger.perm_bank_bytes = moe_cache->perm_bytes();
            ledger.dyn_bank_bytes = moe_cache->dyn_bytes();
        } else {
            for (const auto & [buft, bytes] : moe_cache->memory_breakdown()) {
                if (is_gpu_buft(buft, gpu_dev)) {
                    ledger.dyn_bank_bytes += bytes;
                }
            }
        }
    }

    last = ledger;
    return ledger;
}

void bel_memory_governor::log_ledger(const bel_memory_ledger & l) const {
    const double mib = 1048576.0;
    const double headroom = ((double) l.vram_free_bytes - (double) l.safety_reserve_bytes)/mib;
    LLAMA_LOG_INFO(
        "memory_governor[%llu %s]: mode=%s vram=%.1f/%.1f MiB (headroom=%.1f MiB above %.1f MiB reserve) "
        "model=%.1f perm_bank=%.1f (%d) dyn_bank=%.1f (%d, floor=%d) kv_gpu=%.1f/%.1f (%u/%u cells) "
        "idx_recr=%.1f sched=%.1f%s\n",
        (unsigned long long) l.step_id, l.reason.c_str(), l.kv_mode.c_str(),
        l.vram_free_bytes/mib, l.vram_total_bytes/mib, headroom, l.safety_reserve_bytes/mib,
        l.model_bytes/mib, l.perm_bank_bytes/mib, l.perm_slots,
        l.dyn_bank_bytes/mib, l.dyn_slots, l.dyn_floor_slots,
        l.kv_gpu_mapped_bytes/mib, l.kv_gpu_reserved_bytes/mib,
        l.kv_mapped_cells, l.kv_logical_cells,
        l.idx_recr_bytes/mib, l.sched_compute_bytes/mib,
        l.overflowed ? " [OVERFLOW]" : "");
}

bel_governor_action bel_memory_governor::ensure_for_batch(
        const llama_model & model,
        llama_memory_i * memory,
        llama_moe_cache * moe_cache,
        ggml_backend_dev_t gpu_dev,
        size_t sched_compute_bytes,
        uint32_t needed_cells,
        uint32_t populated_hint,
        uint32_t n_batch_tokens,
        const std::function<void()> & sync_fn) {
    bel_governor_action act;
    if (!gpu_dev || !memory) {
        return act;
    }

    size_t free_vram = 0;
    size_t total_vram = 0;

    // Preserve dynamic-capacity invariant if decode shrunk dynamic bank below prefill floor.
    if (moe_cache && moe_cache->has_split_banks() && n_batch_tokens > moe_cache->max_safe_prefill_ubatch()) {
        const int32_t prefill_floor = moe_cache->min_prefill_dyn_slots();
        const size_t cur_dyn_bytes = moe_cache->dyn_bytes();
        const size_t want_dyn_bytes = moe_cache->estimate_dyn_bytes(prefill_floor);
        const size_t need_extra = want_dyn_bytes > cur_dyn_bytes ? want_dyn_bytes - cur_dyn_bytes : 0;
        ggml_backend_dev_memory(gpu_dev, &free_vram, &total_vram);
        if (free_vram >= safety_reserve_bytes + need_extra) {
            if (sync_fn) sync_fn();
            if (moe_cache->resize_dynamic(prefill_floor)) {
                act.need_re_reserve = true;
                act.restored_dyn_bank = true;
            } else {
                act.cap_ubatch = moe_cache->max_safe_prefill_ubatch();
            }
        } else {
            act.cap_ubatch = moe_cache->max_safe_prefill_ubatch();
        }
    }

#if defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP) // CUDA-only Betelgeuse path
    auto * hyb = dynamic_cast<llama_memory_hybrid *>(memory);
    qsa_host::store * store = hyb ? hyb->get_host_store() : nullptr;
    if (!store || !store->direct()) {
        if (act.need_re_reserve) {
            log_ledger(snapshot(model, memory, moe_cache, gpu_dev, sched_compute_bytes, "bank-restore"));
        }
        return act;
    }

    const uint32_t mapped = store->direct_mapped_cells();
    const uint32_t max_cells = store->direct_max_cells();
    const uint32_t req_cells = std::min(needed_cells, max_cells);
    if (req_cells <= mapped) {
        if (act.need_re_reserve) {
            log_ledger(snapshot(model, memory, moe_cache, gpu_dev, sched_compute_bytes, "bank-restore"));
        }
        return act;
    }

    const uint32_t padded_target = std::min(max_cells, (uint32_t) GGML_PAD(req_cells, step_cells));
    const uint32_t tight_target  = std::min(max_cells, (uint32_t) GGML_PAD(req_cells, 256));
    uint32_t chosen_target = padded_target;
    size_t need_bytes = store->estimate_grow_direct_bytes(chosen_target);

    ggml_backend_dev_memory(gpu_dev, &free_vram, &total_vram);
    if (free_vram < safety_reserve_bytes + need_bytes && tight_target < padded_target && tight_target > mapped) {
        const size_t tight_bytes = store->estimate_grow_direct_bytes(tight_target);
        if (free_vram >= safety_reserve_bytes + tight_bytes) {
            chosen_target = tight_target;
            need_bytes = tight_bytes;
        }
    }

    // Priority 1: grow GPU history from available VRAM above safety reserve.
    if (free_vram >= safety_reserve_bytes + need_bytes) {
        try {
            if (store->grow_direct(chosen_target, nullptr)) {
                act.need_re_reserve = true;
            }
            act.grew_kv = true;
            log_ledger(snapshot(model, memory, moe_cache, gpu_dev, sched_compute_bytes, "kv-grow"));
            return act;
        } catch (const std::exception & err) {
            LLAMA_LOG_WARN("%s: direct KV grow failed (%s), checking bank shrink/overflow\n", __func__, err.what());
        }
    }

    // Priority 2: reclaim dynamic expert capacity down to allowed floor.
    if (moe_cache && moe_cache->has_split_banks()) {
        const bool is_prefill = n_batch_tokens > 1 && act.cap_ubatch == UINT32_MAX;
        const int32_t floor_slots = is_prefill ? moe_cache->min_prefill_dyn_slots() : moe_cache->min_decode_dyn_slots();
        const int32_t cur_dyn = moe_cache->dyn_slots_per_group();
        if (cur_dyn > floor_slots) {
            const size_t cur_dyn_bytes = moe_cache->dyn_bytes();
            auto try_reclaim_for = [&](uint32_t cand_target) -> bool {
                const size_t cand_bytes = store->estimate_grow_direct_bytes(cand_target);
                const size_t min_dyn_bytes = moe_cache->estimate_dyn_bytes(floor_slots);
                const size_t max_reclaim = cur_dyn_bytes > min_dyn_bytes ? cur_dyn_bytes - min_dyn_bytes : 0;
                if (free_vram + max_reclaim < safety_reserve_bytes + cand_bytes) {
                    return false;
                }
                int32_t chosen_dyn = floor_slots;
                for (int32_t d = cur_dyn - 64; d > floor_slots; d -= 64) {
                    const size_t d_bytes = moe_cache->estimate_dyn_bytes(d);
                    const size_t reclaimed = cur_dyn_bytes > d_bytes ? cur_dyn_bytes - d_bytes : 0;
                    if (free_vram + reclaimed >= safety_reserve_bytes + cand_bytes) {
                        chosen_dyn = d;
                        break;
                    }
                }
                if (sync_fn) sync_fn();
                if (!moe_cache->resize_dynamic(chosen_dyn)) {
                    return false;
                }
                act.need_re_reserve = true;
                act.shrunk_dyn_bank = true;
                if (store->grow_direct(cand_target, nullptr)) {
                    act.need_re_reserve = true;
                }
                act.grew_kv = true;
                return true;
            };
            if (try_reclaim_for(padded_target) ||
                    (tight_target < padded_target && tight_target > mapped && try_reclaim_for(tight_target))) {
                log_ledger(snapshot(model, memory, moe_cache, gpu_dev, sched_compute_bytes, "bank-shrink+kv-grow"));
                return act;
            }
        }
    }

    // Priority 3: overflow to existing host-backed NVFP4 store with large GPU hot cache.
    if (sync_fn) sync_fn();
    ggml_backend_dev_memory(gpu_dev, &free_vram, &total_vram);
    if (moe_cache && moe_cache->has_split_banks()) {
        const bool is_prefill = n_batch_tokens > 1 && act.cap_ubatch == UINT32_MAX;
        const int32_t floor_slots = is_prefill ? moe_cache->min_prefill_dyn_slots() : moe_cache->min_decode_dyn_slots();
        if (moe_cache->dyn_slots_per_group() > floor_slots) {
            const size_t overflow_work = store->estimate_overflow_work_bytes();
            const size_t freed_vmm = store->statistics().gpu_hot_bytes;
            if (free_vram + freed_vmm < safety_reserve_bytes + overflow_work + (size_t(64) << 20)) {
                moe_cache->resize_dynamic(floor_slots);
                act.shrunk_dyn_bank = true;
                ggml_backend_dev_memory(gpu_dev, &free_vram, &total_vram);
            }
        }
    }
    const auto st = store->statistics();
    const size_t freed_vmm = st.gpu_hot_bytes;
    const size_t overflow_work = store->estimate_overflow_work_bytes();
    const size_t total_avail = free_vram + freed_vmm;
    const size_t hot_budget = total_avail > safety_reserve_bytes + overflow_work + (size_t(16) << 20)
        ? std::min(total_avail - safety_reserve_bytes - overflow_work, st.history_bytes)
        : (size_t(16) << 20);
    const auto occ = hyb->get_cell_occupancy();
    const uint32_t copy_cells = std::min<uint32_t>(mapped, std::max<uint32_t>(populated_hint, (uint32_t) occ.size()));
    store->transition_direct_to_host(hot_budget, copy_cells, occ.data(), occ.size());
    act.overflowed_to_host = true;
    act.need_re_reserve = true;
    log_ledger(snapshot(model, memory, moe_cache, gpu_dev, sched_compute_bytes, "host-overflow"));
#else
    GGML_UNUSED(model);
    GGML_UNUSED(sched_compute_bytes);
    GGML_UNUSED(needed_cells);
    GGML_UNUSED(populated_hint);
    GGML_UNUSED(n_batch_tokens);
    GGML_UNUSED(sync_fn);
#endif
    return act;
}
