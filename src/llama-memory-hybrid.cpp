#include "llama-memory-hybrid.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-context.h"

#if defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP) // CUDA-only Betelgeuse path
#include "qsa-host-store.h"
#endif

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

//
// llama_memory_hybrid
//

llama_memory_hybrid::llama_memory_hybrid(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
                     bool   host_attn,
                   size_t   host_budget,
                     bool   host_uva,
                 uint32_t   host_write_rows,
                 uint32_t   host_kv_format,
                 int32_t    kv_hot_mib,
                 int32_t    kv_gpu_resident) :
    hparams(model.hparams),
    mem_attn(new llama_kv_cache(
        model,
        no_alloc,
        model.hparams,
        type_k,
        type_v,
        v_trans,
        // Host history has a one-cell placeholder. Its buffer also places the FWHT rotations.
        offload && (!host_attn || [] {
            const char * v = std::getenv("BEL_QSA_ROTATIONS");
            return v && std::strcmp(v, "1") == 0;
        }()),
        unified,
        kv_size,
        n_seq_max,
        n_swa,
        swa_type,
        nullptr,
        filter_attn == nullptr ?
            [&](int32_t il) { return !hparams.is_recr(il); }
            : filter_attn,
        nullptr,
        nullptr,
        "",
        false,
        host_attn
    )),
    mem_recr(new llama_memory_recurrent(
        model,
        no_alloc,
        type_r,
        type_s,
        offload,
        rs_size,
        n_seq_max,
        n_rs_seq,
        rs_replay,
        filter_recr == nullptr ?
            [&](int32_t il) { return hparams.is_recr(il); }
            : filter_recr
    )) {
    if (!host_attn) return;

#if defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP) // CUDA-only Betelgeuse path
    const auto layer_ids = mem_attn->get_layer_ids();
    if (layer_ids.empty() || !host_budget || !kv_size) throw std::invalid_argument("invalid QSA host store geometry");
    const size_t k_row_bytes = ggml_row_size(type_k, hparams.n_embd_k_gqa(layer_ids.front()));
    const size_t v_row_bytes = ggml_row_size(type_v, hparams.n_embd_v_gqa(layer_ids.front()));
    for (const uint32_t il : layer_ids) {
        if (ggml_row_size(type_k, hparams.n_embd_k_gqa(il)) != k_row_bytes ||
                ggml_row_size(type_v, hparams.n_embd_v_gqa(il)) != v_row_bytes) {
            throw std::invalid_argument("QSA host store requires uniform K/V row sizes");
        }
    }
    const size_t mib = size_t(1) << 20;
    const uint32_t block_rows = 16;
    const size_t layer_blocks = (size_t(kv_size) + block_rows - 1)/block_rows;
    const size_t total_blocks = layer_blocks*layer_ids.size();
    const size_t block_bytes = size_t(block_rows)* (k_row_bytes + v_row_bytes);
    // Tile unions are capped by the graph builders (FAST dense <= 32768 cells,
    // LONG adaptive <= 131328 cells), so workspace beyond that is wasted
    // VRAM/pinned RAM at large contexts. Cap tile_rows there.
    const uint32_t tile_rows = (uint32_t) GGML_PAD(std::min<uint64_t>(kv_size, 131328), 256);
    const char * hot_env = std::getenv("BEL_QSA_HOT_MIB");
    const char * gpu_hist_env = std::getenv("BEL_QSA_GPU_HISTORY_MIB");
    size_t hot_budget = 0;
    if (kv_hot_mib > 0) {
        if (kv_hot_mib > 8192) {
            throw std::invalid_argument("--kv-hot-mib must be an integer from 1 to 8192");
        }
        hot_budget = size_t(kv_hot_mib)*mib;
    } else if (hot_env && *hot_env) {
        const std::string value(hot_env);
        if (value.size() > 5 || value.find_first_not_of("0123456789") != std::string::npos) {
            throw std::invalid_argument("BEL_QSA_HOT_MIB must be an integer from 1 to 8192");
        }
        const auto requested_mib = std::stoul(value);
        if (requested_mib == 0 || requested_mib > 8192) {
            throw std::invalid_argument("BEL_QSA_HOT_MIB must be an integer from 1 to 8192");
        }
        hot_budget = size_t(requested_mib)*mib;
    }
    bool gpu_hist_auto = false;
    bool gpu_hist_all  = false;
    if (gpu_hist_env && *gpu_hist_env) {
        const std::string value(gpu_hist_env);
        if (value == "auto") {
            gpu_hist_auto = true;
        } else if (value == "all") {
            gpu_hist_all = true;
        } else {
            if (value.size() > 5 || value.find_first_not_of("0123456789") != std::string::npos) {
                throw std::invalid_argument("BEL_QSA_GPU_HISTORY_MIB must be auto, all, or 0..8192");
            }
            const auto requested_mib = std::stoul(value);
            if (requested_mib > 8192) {
                throw std::invalid_argument("BEL_QSA_GPU_HISTORY_MIB must be auto, all, or 0..8192");
            }
            if (requested_mib > 0) {
                hot_budget = size_t(requested_mib)*mib;
            }
        }
    }
    const size_t default_hot_budget = size_t(96)*mib;
    const size_t effective_hot_budget = hot_budget ? hot_budget : default_hot_budget;
    const char * direct_env = std::getenv("BEL_QSA_DIRECT");
    const bool direct_requested = (direct_env && std::strcmp(direct_env, "1") == 0) || gpu_hist_auto || gpu_hist_all ||
            (hot_budget >= total_blocks*block_bytes);
    const char * nvme_path = std::getenv("BEL_QSA_NVME_PATH");
    const char * nvme_mib_env = std::getenv("BEL_QSA_NVME_MIB");
    const bool nvme_path_set = nvme_path && *nvme_path;
    const bool nvme_budget_set = nvme_mib_env && *nvme_mib_env;
    if (nvme_path_set != nvme_budget_set) throw std::invalid_argument("BEL_QSA_NVME_PATH and BEL_QSA_NVME_MIB must be set together");
    size_t nvme_budget = 0;
    if (nvme_budget_set) {
        const std::string value(nvme_mib_env);
        if (value.size() > 6 || value.find_first_not_of("0123456789") != std::string::npos) {
            throw std::invalid_argument("BEL_QSA_NVME_MIB must be an integer from 1 to 262144");
        }
        const auto nvme_mib = std::stoul(value);
        if (!nvme_mib || nvme_mib > 262144) throw std::invalid_argument("BEL_QSA_NVME_MIB must be an integer from 1 to 262144");
        nvme_budget = nvme_mib*mib;
    }
    const bool direct = direct_requested && host_kv_format == qsa_host::KV_NVFP4 &&
            model.arch == LLM_ARCH_QWEN4EXP && model.n_devices() == 1 && offload && n_seq_max == 1 &&
            !host_uva && !nvme_path_set;
    const size_t hot_blocks_size = direct ? total_blocks : std::min(total_blocks, effective_hot_budget/block_bytes);
    const uint32_t hot_blocks = (uint32_t) std::max<size_t>(1, hot_blocks_size);
    uint32_t direct_init_cells = kv_size;
    if (direct) {
        const char * eager_env = std::getenv("BEL_QSA_DIRECT_EAGER");
        if (!eager_env || std::strcmp(eager_env, "1") != 0) {
            uint32_t init_step = 8192;
            if (const char * init_env = std::getenv("BEL_QSA_KV_INIT_CELLS"); init_env && *init_env) {
                const int parsed = std::atoi(init_env);
                if (parsed > 0) init_step = (uint32_t) parsed;
            }
            direct_init_cells = std::min<uint32_t>(kv_size, init_step);
        }
        LLAMA_LOG_INFO("%s: direct NVFP4 history (max=%u cells/layer, initial=%u cells/layer)\n",
                __func__, kv_size, direct_init_cells);
    }
    // Pin budget must cover the DMA staging buffers (including block admit staging
    // up to tile_rows/4 blocks), which scale with tile_rows and hot_blocks.
    const size_t tile_stage_bytes = std::min(size_t(hot_blocks)*block_bytes,
            (size_t(tile_rows)/4 + 1)*block_bytes);
    const size_t pin_budget = std::max<size_t>(size_t(256)*mib,
            size_t(tile_rows) * (k_row_bytes + v_row_bytes) +
            tile_stage_bytes +
            size_t(tile_rows) * 16 + size_t(64)*mib);
    const qsa_host::config cfg{
        (uint32_t) layer_ids.size(), kv_size, block_rows, hot_blocks, tile_rows, 4,
        k_row_bytes + v_row_bytes, host_budget, pin_budget, host_uva,
        std::min(kv_size, host_write_rows ? host_write_rows : kv_size),
        2304*16,
        nvme_path_set ? nvme_path : nullptr,
        nvme_budget,
        host_kv_format,
        kv_gpu_resident >= 0 ? (bool) kv_gpu_resident
                             : [] { const char * e = std::getenv("BEL_QSA_GPU_RESIDENT"); return e && *e && std::strcmp(e, "0") != 0; }(),
        direct,
        direct ? direct_init_cells : 0,
    };
    size_t free_before = 0;
    size_t total_vram = 0;
    const auto cuda_status = cudaMemGetInfo(&free_before, &total_vram);
    if (cuda_status != cudaSuccess) {
        throw std::runtime_error(std::string("QSA host CUDA memory query failed: ") + cudaGetErrorString(cuda_status));
    }
    const size_t init_layer_bytes = direct ? size_t(direct_init_cells)*(k_row_bytes + v_row_bytes) : 0;
    const size_t hot_bytes = direct ? layer_ids.size()*init_layer_bytes : size_t(hot_blocks)*block_bytes;
    const size_t rows_bytes = size_t(tile_rows)*(k_row_bytes + v_row_bytes);
    const size_t words = (size_t(kv_size) + 31)/32;
    const size_t bitmap_work_bytes = (2*words + 2 + tile_rows)*sizeof(uint32_t);
    const size_t descriptor_bytes = std::max(size_t(tile_rows)*sizeof(void *), bitmap_work_bytes);
    const size_t write_bytes = size_t(std::min(kv_size, host_write_rows ? host_write_rows : kv_size))*(k_row_bytes + v_row_bytes);
    const size_t device_required = direct ? hot_bytes + descriptor_bytes :
            hot_bytes + rows_bytes + descriptor_bytes + write_bytes + (host_uva ? 0 : rows_bytes);
    if (device_required > free_before) {
        throw std::runtime_error(format("QSA host store needs %.2f MiB of CUDA memory but only %.2f MiB is free",
                device_required/(1024.0*1024.0), free_before/(1024.0*1024.0)));
    }
    host_store = std::make_shared<qsa_host::store>(cfg);
    host_layer_map.assign(hparams.n_layer_all, -1);
    for (uint32_t i = 0; i < layer_ids.size(); ++i) host_layer_map[layer_ids[i]] = i;
    mem_attn->set_host_store(host_store.get());
    const auto stats = host_store->statistics();
    LLAMA_LOG_INFO("%s: QSA host store mode=%s%s history=%.2f MiB RAM-history=%.2f MiB metadata=%.2f MiB NVMe-capacity=%.2f MiB pinned=%.2f MiB GPU-hot=%.2f MiB (reserved=%.2f MiB mapped=%u/%u) GPU-work=%.2f MiB hot-budget=%zuMiB available-before=%.2f/%.2f MiB\n",
            __func__, direct ? "direct" : host_uva ? "uva" : (nvme_path_set ? "dma+nvme" : "dma"),
            direct ? (stats.direct_vmm ? "-vmm" : "-realloc") : "",
            stats.history_bytes/(1024.0*1024.0),
            stats.ram_history_bytes/(1024.0*1024.0), stats.host_metadata_bytes/(1024.0*1024.0),
            stats.nvme_capacity_bytes/(1024.0*1024.0),
            stats.pinned_bytes/(1024.0*1024.0), stats.gpu_hot_bytes/(1024.0*1024.0),
            stats.gpu_hot_reserved_bytes/(1024.0*1024.0), stats.direct_mapped_cells, kv_size,
            stats.gpu_work_bytes/(1024.0*1024.0),
            effective_hot_budget/mib, free_before/(1024.0*1024.0), total_vram/(1024.0*1024.0));
#else
    GGML_UNUSED(host_budget);
    GGML_UNUSED(host_uva);
    throw std::runtime_error("QSA host store requires CUDA");
#endif
}

llama_memory_hybrid::~llama_memory_hybrid() {
#if defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP) // CUDA-only Betelgeuse path
    if (host_store) {
        const auto stats = host_store->statistics();
        const double hit_rate = stats.block_hits + stats.block_misses == 0 ? 0.0 :
            100.0*stats.block_hits/(stats.block_hits + stats.block_misses);
        LLAMA_LOG_INFO("%s: QSA host store hits=%llu misses=%llu hit-rate=%.2f%% evictions=%llu clean-evictions=%llu dirty-evictions=%llu invalidations=%llu writebacks=%llu cell-reuses=%llu KV-H2D=%llu MiB UVA=%llu MiB KV-D2H=%llu MiB selector-D2H=%.3f MiB selector-work=%.3f ms lease-wait=%.3f ms sync-wait=%.3f ms writes=%.3f ms gathers=%.3f ms copy-to-host=%.3f ms\n",
                __func__, (unsigned long long) stats.block_hits, (unsigned long long) stats.block_misses, hit_rate,
                (unsigned long long) stats.evictions, (unsigned long long) stats.clean_evictions,
                (unsigned long long) stats.dirty_evictions, (unsigned long long) stats.ownership_invalidations,
                (unsigned long long) stats.writebacks, (unsigned long long) stats.cell_reuses,
                (unsigned long long) (stats.h2d_bytes/(1024*1024)),
                (unsigned long long) (stats.uva_bytes/(1024*1024)),
                (unsigned long long) (stats.d2h_bytes/(1024*1024)),
                stats.d2h_selector_bytes/(1024.0*1024.0), stats.selector_ns/1e6,
                stats.lease_wait_ns/1e6, stats.sync_wait_ns/1e6, stats.write_ns/1e6, stats.gather_ns/1e6, stats.copy_to_host_ns/1e6);
        LLAMA_LOG_INFO("%s: QSA transfers write-input=%llu MiB write-block-load=%llu MiB gather-block=%llu MiB gather-row=%llu MiB metadata=%llu MiB writeback-D2H=%llu MiB gather-D2H=%llu MiB selector-list-D2H=%.3f MiB repeated-same-hash=%llu repeated-changed-hash=%llu\n",
                __func__, (unsigned long long) (stats.h2d_write_input_bytes/(1024*1024)),
                (unsigned long long) (stats.h2d_write_block_load_bytes/(1024*1024)),
                (unsigned long long) (stats.h2d_gather_block_bytes/(1024*1024)),
                (unsigned long long) (stats.h2d_gather_row_bytes/(1024*1024)),
                (unsigned long long) (stats.h2d_metadata_bytes/(1024*1024)),
                (unsigned long long) (stats.d2h_writeback_bytes/(1024*1024)),
                (unsigned long long) (stats.d2h_gather_bytes/(1024*1024)),
                stats.d2h_selector_bytes/(1024.0*1024.0),
                (unsigned long long) stats.repeated_write_same_hash,
                (unsigned long long) stats.repeated_write_changed_hash);
        LLAMA_LOG_INFO("%s: QSA history RAM=%.2f MiB NVMe-resident=%.2f/%.2f MiB NVMe-allocated=%.2f MiB reads=%llu/%.2f MiB %.3f ms writes=%llu/%.2f MiB %.3f ms RAM-hit/miss=%llu/%llu\n",
                __func__, stats.ram_history_bytes/(1024.0*1024.0), stats.nvme_resident_bytes/(1024.0*1024.0),
                stats.nvme_capacity_bytes/(1024.0*1024.0), stats.nvme_allocated_bytes/(1024.0*1024.0),
                (unsigned long long) stats.nvme_read_ops, stats.nvme_read_bytes/(1024.0*1024.0), stats.nvme_read_ns/1e6,
                (unsigned long long) stats.nvme_write_ops, stats.nvme_write_bytes/(1024.0*1024.0), stats.nvme_write_ns/1e6,
                (unsigned long long) stats.ram_history_hits, (unsigned long long) stats.ram_history_misses);
    }
#endif
}

llama_memory_context_ptr llama_memory_hybrid::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    do {
        balloc.split_reset();

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<llama_ubatch> ubatches;

        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                const bool unified = (mem_attn->get_n_stream() == 1);

                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                const uint32_t n_rs_seq = mem_recr->n_rs_seq;

                ubatch = balloc.split_equal(n_ubatch, !unified, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // prepare the recurrent batches first
        if (!mem_recr->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // prepare the attention cache
        auto heads_attn = mem_attn->prepare(ubatches);
        if (heads_attn.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        return std::make_unique<llama_memory_hybrid_context>(
                this, std::move(heads_attn), std::move(ubatches));
    } while(false);

    return std::make_unique<llama_memory_hybrid_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid::init_full() {
    return std::make_unique<llama_memory_hybrid_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_context>(this, lctx, optimize);
}

bool llama_memory_hybrid::get_can_shift() const {
    // Shifting is trivially supported for recurrent
    return mem_attn->get_can_shift();
}

void llama_memory_hybrid::clear(bool data) {
    mem_attn->clear(data);
    mem_recr->clear(data);
}

bool llama_memory_hybrid::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // Try removing from the recurrent cache first since it may fail. If it
    // does fail, no cache may have been mutated yet: in particular the host
    // store cell release (prepare_host_seq_rm) invalidates generations and
    // must only run once the removal is known to proceed. The recurrent
    // partial-rollback failure paths return before any mutation.
    if (!mem_recr->seq_rm(seq_id, p0, p1)) {
        return false;
    }
    prepare_host_seq_rm(seq_id, p0, p1);
    return mem_attn->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    mem_attn->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    mem_recr->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_hybrid::seq_keep(llama_seq_id seq_id) {
    mem_attn->seq_keep(seq_id);
    mem_recr->seq_keep(seq_id);
}

void llama_memory_hybrid::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    mem_attn->seq_add(seq_id, p0, p1, shift);
    mem_recr->seq_add(seq_id, p0, p1, shift);
}

void llama_memory_hybrid::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    mem_attn->seq_div(seq_id, p0, p1, d);
    mem_recr->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_hybrid::seq_pos_min(llama_seq_id seq_id) const {
    // the min of the total cache is the max of the two caches' min values
    return std::max(mem_attn->seq_pos_min(seq_id), mem_recr->seq_pos_min(seq_id));
}

llama_pos llama_memory_hybrid::seq_pos_max(llama_seq_id seq_id) const {
    // the max of the total cache is the min of the two caches' max values
    return std::min(mem_attn->seq_pos_max(seq_id), mem_recr->seq_pos_max(seq_id));
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = mem_attn->memory_breakdown();
    for (const auto & buft_size : mem_recr->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    return mb;
}

void llama_memory_hybrid::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    mem_attn->state_write(io, seq_id, flags);
    mem_recr->state_write(io, seq_id, flags);
}

void llama_memory_hybrid::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    mem_attn->state_read(io, seq_id, flags);

    try {
        mem_recr->state_read(io, seq_id, flags);
    } catch (...) {
        // a failed restore leaves the sequence empty in both caches
        mem_attn->state_clear(seq_id);

        throw;
    }
}

llama_kv_cache * llama_memory_hybrid::get_mem_attn() const {
    return mem_attn.get();
}

llama_memory_recurrent * llama_memory_hybrid::get_mem_recr() const {
    return mem_recr.get();
}

qsa_host::store * llama_memory_hybrid::get_host_store() const {
    return host_store.get();
}

uint32_t llama_memory_hybrid::get_host_store_layer(int32_t il) const {
    if (!host_store || il < 0 || (size_t) il >= host_layer_map.size() || host_layer_map[il] < 0) {
        throw std::logic_error("QSA layer is not mapped to the host store");
    }
    return host_layer_map[il];
}

void llama_memory_hybrid::prepare_host_seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    if (host_store) mem_attn->prepare_host_seq_rm(seq_id, p0, p1);
}

llama_memory_hybrid_context::llama_memory_hybrid_context(llama_memory_status status) : status(status) {}

llama_memory_hybrid_context::llama_memory_hybrid_context(llama_memory_hybrid * mem) :
    ctx_attn(mem->get_mem_attn()->init_full()),
    ctx_recr(mem->get_mem_recr()->init_full()),
    status(llama_memory_status_combine(ctx_attn->get_status(), ctx_recr->get_status())) {
}

llama_memory_hybrid_context::llama_memory_hybrid_context(
        llama_memory_hybrid * mem,
              llama_context * lctx,
                       bool   optimize) :
    ctx_attn(mem->get_mem_attn()->init_update(lctx, optimize)),
    ctx_recr(mem->get_mem_recr()->init_update(lctx, optimize)),
    status(llama_memory_status_combine(ctx_attn->get_status(), ctx_recr->get_status())) {
}

llama_memory_hybrid_context::llama_memory_hybrid_context(
              llama_memory_hybrid * mem,
                  slot_info_vec_t   sinfos_attn,
        std::vector<llama_ubatch>   ubatches) :
    ubatches(std::move(ubatches)),
    // note: here we copy the ubatches. not sure if this is ideal
    ctx_attn(new llama_kv_cache_context(mem->get_mem_attn(), std::move(sinfos_attn), this->ubatches)),
    ctx_recr(new llama_memory_recurrent_context(mem->get_mem_recr(), this->ubatches)),
    status(llama_memory_status_combine(ctx_attn->get_status(), ctx_recr->get_status())) {
}

bool llama_memory_hybrid_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    ctx_attn->next();
    ctx_recr->next();

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_memory_hybrid_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    bool res = true;

    res = res & ctx_attn->apply();
    res = res & ctx_recr->apply();

    return res;
}

llama_memory_status llama_memory_hybrid_context::get_status() const {
    return status;
}

const llama_ubatch & llama_memory_hybrid_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);
    return ubatches[i_next];
}

const llama_kv_cache_context * llama_memory_hybrid_context::get_attn() const {
    return static_cast<const llama_kv_cache_context *>(ctx_attn.get());
}

const llama_memory_recurrent_context * llama_memory_hybrid_context::get_recr() const {
    return static_cast<const llama_memory_recurrent_context *>(ctx_recr.get());
}
