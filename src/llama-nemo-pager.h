#pragma once

#include "llama-model.h"
#include "llama-nemo-reuse.h"
#include "llama-moe-cache-lru.h"
#include "llama-nemochonk-trace.h"

#include <cuda_runtime_api.h>
#include <fcntl.h>
#include <liburing.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

// One pager per CUDA context. The scheduler fences the previous layer before plan().
struct llama_nemo_pager {
    static constexpr size_t projection = BEL_NEMO_EXPERT_BYTES / 2;
    static constexpr size_t page = 4096;
    static constexpr size_t stride = projection + page;
    static constexpr size_t nss_data_off = 4096;
    static constexpr int depth = 32;
    static constexpr int nss_depth = 16;
    static constexpr int pf_experts = 16;
    static constexpr uint64_t PF_TAG = 1ULL << 63;
    static_assert(projection % page == 0);

    int fd = -1;
    int nss_fd = -1;
    bool use_nss = false;
    std::unique_ptr<llama_nemo_reuse> reuse;
    std::vector<char *> landing;
    std::array<int, nss_depth> exchange;
    int exchanges = 0;
    std::array<int32_t, 256> nss_moe_idx{};
    std::vector<std::array<size_t, 2>> offsets;
    std::array<char *, 2> banks;
    std::vector<int> directory, keys, free_slots;
    std::vector<uint8_t> second_chance;
    std::vector<uint8_t> shadow;
    size_t shadow_hand = 0;
    size_t shadow_count = 0;
    size_t shadow_limit = 0;
    int host_policy = 0; // 0=clock, 1=lru_fifo, 2=score_sample
    int pf_demand_gate = 0; // >0: skip prefetch if current layer issued > gate demand SSD reads
    bool pressure = false;
    bool probation = false;
    bool keep_evicted = false;
    uint32_t disk_history = 0;
    size_t hand = 0;
    size_t bytes = 0;
    char * memory = nullptr;
    bool registered = false;
    cudaStream_t stream = nullptr;
    io_uring ring{};
    bool initialized = false;

    struct transfer {
        char * device;
        char * source;
        unsigned length;
        bool is_nss_pair = false;
        int slot = -1;
    };
    std::array<transfer, depth> reads;
    int pending = 0;

    // Dedicated async prefetch staging ring (never evicts GPU slots on mispredict).
    // pf_state: 0=free, 1=inflight_unbound, 2=ready_unbound, 3=copying_to_gpu, 4=inflight_bound_to_demand
    std::array<uint8_t, pf_experts> pf_state{};
    std::array<uint8_t, pf_experts> pf_parts_done{};
    std::array<uint8_t, pf_experts> pf_parts_issued{};
    std::array<int32_t, pf_experts> pf_key{};
    std::array<std::array<char *, 2>, pf_experts> pf_dst{};
    std::array<std::array<unsigned, 2>, pf_experts> pf_len{};
    std::array<std::array<unsigned, 2>, pf_experts> pf_pad{};
    std::array<std::array<bool, 2>, pf_experts> pf_part_ok{};
    std::vector<int32_t> pf_dir;
    int pf_inflight = 0;
    int pf_demand_wait = 0;
    uint64_t pf_submitted = 0;
    uint64_t pf_bytes = 0;
    uint64_t pf_hits = 0;
    uint64_t pf_ontime = 0;
    uint64_t pf_late = 0;
    uint64_t pf_wasted = 0;
    uint64_t pf_gated = 0;
    size_t host_hits = 0;
    size_t saves = 0;
    size_t read_bytes = 0;
    uint64_t completed_reads = 0;
    uint64_t completed_bytes = 0;

    ~llama_nemo_pager() {
        if (initialized) io_uring_queue_exit(&ring);
        if (stream) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
        if (registered) cudaHostUnregister(memory);
        if (memory) munmap(memory, bytes);
        if (nss_fd >= 0) close(nss_fd);
    }

    bool try_open_nss(const char * path, const moe_cache_lru & lru) {
        struct nns1_hdr {
            char magic[4];
            uint32_t version;
            uint32_t n_moe;
            uint32_t n_expert;
            uint64_t proj_bytes;
            uint64_t expert_bytes;
            uint64_t data_offset;
            uint64_t checksum;
            int32_t moe_blocks[28];
        };
        int nfd = open(path, O_RDONLY | O_DIRECT);
        if (nfd < 0) {
            LLAMA_LOG_WARN("Nemo NSS: failed to open %s with O_DIRECT (errno=%d)\n", path, errno);
            return false;
        }
        alignas(4096) uint8_t hdr_buf[4096] = {};
        if (pread(nfd, hdr_buf, sizeof(hdr_buf), 0) != (ssize_t) sizeof(hdr_buf)) {
            close(nfd);
            LLAMA_LOG_WARN("Nemo NSS: failed to read header from %s\n", path);
            return false;
        }
        nns1_hdr h{};
        std::memcpy(&h, hdr_buf, sizeof(h));
        struct stat st{};
        if (std::memcmp(h.magic, "NNS1", 4) != 0 || h.version != 1 ||
            h.n_moe != 28 || h.n_expert != (uint32_t) lru.n_expert ||
            h.proj_bytes != projection || h.expert_bytes != BEL_NEMO_EXPERT_BYTES ||
            h.data_offset != nss_data_off || fstat(nfd, &st) != 0 ||
            (uint64_t) st.st_size < nss_data_off + uint64_t(h.n_moe) * h.n_expert * h.expert_bytes) {
            close(nfd);
            LLAMA_LOG_WARN("Nemo NSS: invalid NNS1 header/size in %s\n", path);
            return false;
        }
        nss_moe_idx.fill(-1);
        for (int32_t m = 0; m < 28; ++m) {
            if (h.moe_blocks[m] >= 0 && h.moe_blocks[m] < (int32_t) nss_moe_idx.size()) {
                nss_moe_idx[h.moe_blocks[m]] = m;
            }
        }
        nss_fd = nfd;
        use_nss = true;
        LLAMA_LOG_INFO("Nemo NSS: enabled 4K-aligned 1-SQE sidecar %s (checksum=0x%016llx)\n",
                path, (unsigned long long) h.checksum);
        return true;
    }

    size_t nss_offset(int il, int expert) const {
        const int32_t m = nss_moe_idx[il];
        GGML_ASSERT(m >= 0);
        return nss_data_off + (size_t(m) * 512 + size_t(expert)) * BEL_NEMO_EXPERT_BYTES;
    }

    void init(size_t mib, const moe_cache_lru & lru, const std::vector<ggml_tensor *> & pool) {
        if (fd < 0 || pool.size() != 2 || mib < 2048 || mib > 65536) {
            throw std::runtime_error("Nemo pager needs mapped experts and a victim budget of 2048..65536 MiB");
        }
        for (size_t i = 0; i < 2; ++i) {
            banks[i] = static_cast<char *>(pool[i]->data);
        }
        if (const char * nss_path = std::getenv("BEL_NEMO_NSS"); nss_path && *nss_path) {
            if (!try_open_nss(nss_path, lru)) {
                throw std::runtime_error("Nemo BEL_NEMO_NSS requested but failed to validate");
            }
        }
        bytes = mib * 1024 * 1024;
        const size_t stage_bytes = use_nss
                ? (nss_depth + pf_experts) * BEL_NEMO_EXPERT_BYTES
                : (depth + pf_experts * 2) * stride;
        const int slots = (bytes - stage_bytes) / BEL_NEMO_EXPERT_BYTES;
        directory.assign(lru.crf.size(), -1);
        pf_dir.assign(lru.crf.size(), -1);
        pf_key.fill(-1);
        pf_state.fill(0);
        pf_parts_done.fill(0);
        pf_parts_issued.fill(0);
        keys.assign(slots, -1);
        second_chance.resize(slots);
        const char * flag = std::getenv("BEL_NEMO_SHADOW");
        const char * nosh = std::getenv("BEL_NEMO_NO_SHADOW");
        if (flag && std::atoi(flag) != 0 && !(nosh && std::atoi(nosh) != 0)) {
            shadow_limit = std::min(lru.n_slots / 3, slots / 8);
            shadow.resize(slots);
            const char * mode = std::getenv("BEL_NEMO_PRESSURE");
            pressure = mode && std::atoi(mode) != 0;
            probation = mode && std::atoi(mode) == 2;
        }
        if (const char * path = std::getenv("BEL_NEMO_REUSE"); path && *path) {
            if (!use_nss || shadow_limit) {
                throw std::runtime_error("Nemo reuse needs NNS1 and shadows disabled");
            }
            reuse = std::make_unique<llama_nemo_reuse>();
            reuse->load(path, lru);
        }
        if (const char * hp = std::getenv("BEL_NEMO_HOST_POLICY"); hp && *hp) {
            if (std::strcmp(hp, "lru") == 0) host_policy = 1;
            else if (std::strcmp(hp, "score") == 0) host_policy = 2;
            else host_policy = 0;
        }
        if (const char * pg = std::getenv("BEL_NEMO_PF_DEMAND_GATE"); pg && *pg) {
            pf_demand_gate = std::max(0, std::atoi(pg));
        }
        const char * ke = std::getenv("BEL_NEMO_KEEP_EVICTED");
        keep_evicted = ke && std::atoi(ke) != 0;
        for (int i = slots - 1; i >= 0; --i) free_slots.push_back(i);
        if (io_uring_queue_init(depth + pf_experts * 2, &ring, 0) < 0) {
            throw std::runtime_error("Nemo io_uring setup failed");
        }
        initialized = true;
        void * base = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_ANONYMOUS | MAP_PRIVATE, -1, 0);
        if (base == MAP_FAILED) throw std::runtime_error("Nemo victim allocation failed");
        memory = static_cast<char *>(base);
        if (reuse) {
            exchange.fill(-1);
            for (int i = 0; i < nss_depth; ++i) {
                landing.push_back(memory + size_t(i) * BEL_NEMO_EXPERT_BYTES);
            }
            for (int i = 0; i < slots; ++i) {
                landing.push_back(memory + stage_bytes + size_t(i) * BEL_NEMO_EXPERT_BYTES);
            }
        }
        if (cudaHostRegister(memory, bytes, cudaHostRegisterDefault) != cudaSuccess) {
            throw std::runtime_error("Nemo victim registration failed");
        }
        registered = true;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            throw std::runtime_error("Nemo DMA stream creation failed");
        }
        LLAMA_LOG_INFO("Nemo pager: GPU %d, host %d slots, %d projection stages (nss=%d host_pol=%d pf_gate=%d)\n",
                lru.n_slots, slots, depth, (int) use_nss, host_policy, pf_demand_gate);
    }

    char * host(int slot, int part) const {
        if (reuse) {
            return landing[nss_depth + slot] + size_t(part) * projection;
        }
        const size_t stage_bytes = use_nss
                ? (nss_depth + pf_experts) * BEL_NEMO_EXPERT_BYTES
                : (depth + pf_experts * 2) * stride;
        return memory + stage_bytes + (size_t(slot) * 2 + part) * projection;
    }

    char * nss_stage(int idx) const {
        return reuse ? landing[idx] : memory + size_t(idx) * BEL_NEMO_EXPERT_BYTES;
    }

    char * pf_stage(int pf_slot, int part) const {
        if (use_nss) {
            return memory + (nss_depth + size_t(pf_slot)) * BEL_NEMO_EXPERT_BYTES + size_t(part) * projection;
        }
        return memory + (depth + size_t(pf_slot) * 2 + part) * stride;
    }

    void handle_pf_cqe(uint64_t tag, int res) {
        const int ps = int((tag & ~PF_TAG) >> 1);
        const int part = int(tag & 1);
        const unsigned exp_len = use_nss ? unsigned(BEL_NEMO_EXPERT_BYTES) : pf_len[ps][part];
        if (res != int(exp_len)) GGML_ABORT("Nemo PF short read: %d / %u", res, exp_len);
        ++completed_reads;
        completed_bytes += res;
        if (use_nss) {
            for (int p = 0; p < 2; ++p) {
                pf_part_ok[ps][p] = true;
                if (pf_dst[ps][p] != nullptr) {
                    check(cudaMemcpyAsync(pf_dst[ps][p], pf_stage(ps, p), projection, cudaMemcpyHostToDevice, stream));
                    pf_dst[ps][p] = nullptr;
                    --pf_demand_wait;
                }
            }
            pf_parts_done[ps] = pf_parts_issued[ps];
        } else {
            pf_part_ok[ps][part] = true;
            pf_parts_done[ps]++;
            if (pf_dst[ps][part] != nullptr) {
                check(cudaMemcpyAsync(pf_dst[ps][part], pf_stage(ps, part) + pf_pad[ps][part], projection, cudaMemcpyHostToDevice, stream));
                pf_dst[ps][part] = nullptr;
                --pf_demand_wait;
            }
        }
        if (pf_parts_done[ps] == pf_parts_issued[ps]) {
            --pf_inflight;
            if (pf_state[ps] == 1) {
                pf_state[ps] = 2; // ready (unbound)
            } else if (pf_state[ps] == 4) {
                pf_state[ps] = 3; // bound demand H2D queued; free only after stream sync in finish()
            }
        }
    }

    void poll_pf_cqes() {
        io_uring_cqe * cqe = nullptr;
        while (io_uring_peek_cqe(&ring, &cqe) == 0 && cqe != nullptr) {
            const uint64_t tag = io_uring_cqe_get_data64(cqe);
            if (!(tag & PF_TAG)) break; // leave demand CQEs for finish()
            handle_pf_cqe(tag, cqe->res);
            io_uring_cqe_seen(&ring, cqe);
            cqe = nullptr;
        }
    }

    void prefetch_submit(int active_il, int tgt_il, const moe_cache_lru & lru, const int32_t * pred_ids,
                         const float * pred_scores, int n_pred, float tau, int budget) {
        poll_pf_cqes();
        // Reclaim ONLY unbound ready buffers whose target layer already passed (fixes h>=2!).
        for (int s = 0; s < pf_experts; ++s) {
            if (pf_state[s] == 2 && pf_key[s] >= 0) {
                const int pl = lru.key_layer(pf_key[s]);
                if (pl <= active_il || pl > tgt_il) {
                    pf_dir[pf_key[s]] = -1;
                    pf_key[s] = -1;
                    pf_state[s] = 0;
                    ++pf_wasted;
                }
            }
        }
        // Bandwidth-aware admission: don't pile speculative reads onto saturated demand I/O.
        if (pf_demand_gate > 0) {
            const size_t dem_exps = read_bytes / BEL_NEMO_EXPERT_BYTES;
            if (dem_exps > (size_t) pf_demand_gate) {
                ++pf_gated;
                return;
            }
        }
        int issued = 0;
        for (int i = 0; i < n_pred && issued < budget; ++i) {
            if (pred_scores && pred_scores[i] < tau) continue;
            const int e = pred_ids[i];
            if (e < 0 || e >= lru.n_expert) continue;
            if (lru.slot_map[tgt_il][e] < lru.n_slots) continue; // already in GPU
            const int key = lru.make_key(tgt_il, e);
            if (directory[key] >= 0) continue;                   // already in host RAM
            if (pf_dir[key] >= 0) continue;                      // already in prefetch ring
            int ps = -1;
            for (int s = 0; s < pf_experts; ++s) {
                if (pf_state[s] == 0) { ps = s; break; }
            }
            if (ps < 0) break;
            pf_state[ps] = 1;
            pf_key[ps] = key;
            pf_parts_done[ps] = 0;
            pf_dst[ps][0] = pf_dst[ps][1] = nullptr;
            pf_part_ok[ps][0] = pf_part_ok[ps][1] = false;
            pf_dir[key] = ps;
            if (use_nss) {
                pf_parts_issued[ps] = 1;
                pf_len[ps][0] = unsigned(BEL_NEMO_EXPERT_BYTES);
                pf_pad[ps][0] = pf_pad[ps][1] = 0;
                auto * sqe = io_uring_get_sqe(&ring);
                if (!sqe) { pf_state[ps] = 0; pf_dir[key] = -1; pf_key[ps] = -1; return; }
                io_uring_prep_read(sqe, nss_fd, pf_stage(ps, 0), unsigned(BEL_NEMO_EXPERT_BYTES), nss_offset(tgt_il, e));
                io_uring_sqe_set_data64(sqe, PF_TAG | (uint64_t(ps) << 1));
                pf_bytes += BEL_NEMO_EXPERT_BYTES;
            } else {
                pf_parts_issued[ps] = 2;
                for (int part = 0; part < 2; ++part) {
                    const size_t offset = offsets[tgt_il][part] + size_t(e) * projection;
                    const size_t pad = offset % page;
                    const unsigned len = pad ? stride : projection;
                    pf_len[ps][part] = len;
                    pf_pad[ps][part] = pad;
                    auto * sqe = io_uring_get_sqe(&ring);
                    if (!sqe) { pf_state[ps] = 0; pf_dir[key] = -1; pf_key[ps] = -1; return; }
                    io_uring_prep_read(sqe, fd, pf_stage(ps, part), len, offset - pad);
                    io_uring_sqe_set_data64(sqe, PF_TAG | (uint64_t(ps) << 1) | uint64_t(part));
                    pf_bytes += len;
                }
            }
            ++pf_inflight;
            ++pf_submitted;
            ++issued;
        }
        if (issued > 0) submit();
    }

    double eviction_score(const moe_cache_lru & lru, int key) const {
        if (reuse) {
            return reuse->eviction_score(lru, key);
        }
        const double age = lru.eff_age(key);
        return (pressure || host_policy == 2) ? age / std::sqrt(std::max(1.0, 2.0 * lru.crf[key] - 1.0)) : age;
    }

    int reserve(const moe_cache_lru & lru, int layer, int key, bool promotion) {
        // Keep shadows for cheap promotions until disk misses compete for capacity.
        const size_t limit = pressure && disk_history ? std::min<size_t>(shadow_limit, 16) : shadow_limit;
        int slot;
        if (!free_slots.empty()) {
            slot = free_slots.back();
            free_slots.pop_back();
        } else if (shadow_count > (promotion ? limit : limit / 2)) {
            // Reclaim duplicates first under SSD pressure. Their H2Ds precede this save on the same stream.
            while (!shadow[shadow_hand]) {
                shadow_hand = (shadow_hand + 1) % keys.size();
            }
            slot = shadow_hand;
            shadow_hand = (shadow_hand + 1) % keys.size();
            directory[keys[slot]] = -1;
        } else if (reuse || shadow_limit || host_policy == 2) {
            // Sample last demand times, not the order in which pairs left the GPU.
            double oldest = -1;
            slot = -1;
            for (int i = 0; i < 64 || slot < 0; ++i) {
                const int candidate = hand;
                hand = (hand + 1) % keys.size();
                const int cached = keys[candidate];
                if (lru.is_selected(layer, cached) || (shadow_limit && shadow[candidate])) {
                    continue;
                }
                const double age = eviction_score(lru, cached);
                if (age > oldest) {
                    oldest = age;
                    slot = candidate;
                }
            }
            if (!keep_evicted && pressure && eviction_score(lru, key) >= oldest) {
                return -1;
            }
            directory[keys[slot]] = -1;
        } else if (host_policy == 1) {
            // Pure FIFO/LRU ring (no second-chance bit)
            for (;;) {
                slot = hand;
                hand = (hand + 1) % keys.size();
                if (!lru.is_selected(layer, keys[slot])) break;
            }
            directory[keys[slot]] = -1;
        } else {
            // A second chance for recurring experts. Never evict a pending promotion.
            for (;;) {
                slot = hand;
                hand = (hand + 1) % keys.size();
                if (lru.is_selected(layer, keys[slot])) continue;
                if (!second_chance[slot]) break;
                second_chance[slot] = 0;
            }
            directory[keys[slot]] = -1;
        }
        if (shadow_limit && shadow[slot]) {
            shadow[slot] = 0;
            --shadow_count;
        }
        GGML_ASSERT(directory[key] == -1);
        directory[key] = slot;
        keys[slot] = key;
        second_chance[slot] = lru.crf[key] >= 1.5f;
        return slot;
    }

    static void check(cudaError_t status) {
        if (status != cudaSuccess) GGML_ABORT("Nemo DMA: %s", cudaGetErrorString(status));
    }

    void submit() {
        while (io_uring_sq_ready(&ring)) {
            const int n = io_uring_submit(&ring);
            if (n <= 0 && n != -EINTR) GGML_ABORT("Nemo submission failed: %d", n);
        }
    }

    void finish() {
        while (pending || pf_demand_wait) {
            io_uring_cqe * cqe = nullptr;
            const int rc = io_uring_wait_cqe(&ring, &cqe);
            if (rc == -EINTR) continue;
            if (rc < 0) GGML_ABORT("Nemo completion failed: %d", rc);
            const uint64_t tag = io_uring_cqe_get_data64(cqe);
            if (tag & PF_TAG) {
                handle_pf_cqe(tag, cqe->res);
                io_uring_cqe_seen(&ring, cqe);
                continue;
            }
            const transfer & t = reads[tag];
            if (cqe->res != int(t.length)) GGML_ABORT("Nemo short read: %d / %u", cqe->res, t.length);
            ++completed_reads;
            completed_bytes += cqe->res;
            if (t.is_nss_pair) {
                check(cudaMemcpyAsync(banks[0] + size_t(t.slot) * projection, t.source, projection, cudaMemcpyHostToDevice, stream));
                check(cudaMemcpyAsync(banks[1] + size_t(t.slot) * projection, t.source + projection, projection, cudaMemcpyHostToDevice, stream));
            } else {
                check(cudaMemcpyAsync(t.device, t.source, projection, cudaMemcpyHostToDevice, stream));
            }
            io_uring_cqe_seen(&ring, cqe);
            --pending;
        }
        check(cudaStreamSynchronize(stream));
        // Both the landing buffer and the old host slot may still be H2D sources until this fence.
        for (int i = 0; i < exchanges; ++i) {
            if (exchange[i] >= 0) {
                std::swap(landing[i], landing[nss_depth + exchange[i]]);
                exchange[i] = -1;
            }
        }
        exchanges = 0;
        for (int s = 0; s < pf_experts; ++s) {
            if (pf_state[s] == 3) {
                if (pf_key[s] >= 0) pf_dir[pf_key[s]] = -1;
                pf_key[s] = -1;
                pf_state[s] = 0;
            }
        }
    }

    void start(int layer, moe_cache_lru & lru, const std::vector<moe_cache_lru::fill> & fills,
               const std::vector<int32_t> & previous, bool overlap, bool decode) {
        host_hits = saves = read_bytes = 0;
        GGML_ASSERT(pending == 0);
        if (reuse) {
            reuse->observe(lru, layer);
            reuse->recycle(lru, directory);
        }
        for (const auto & f : fills) {
            const int key = lru.make_key(layer, f.expert);
            const int src = directory[key];
            const int victim = previous[f.slot];
            const bool borrow = reuse && decode && lru.n_filled == lru.n_slots && reuse->borrow(key);
            int dst = -1;
            if (victim >= 0 && directory[victim] >= 0) {
                // The immutable pair still has its original host copy.
                const int slot = directory[victim];
                if (!reuse) {
                    GGML_ASSERT(shadow_limit && shadow[slot]);
                    shadow[slot] = 0;
                    --shadow_count;
                }
                second_chance[slot] = lru.crf[victim] >= 1.5f;
            } else if (victim >= 0) {
                dst = reserve(lru, layer, victim, src >= 0);
            }
            if (dst >= 0) ++saves;
            if (src >= 0) ++host_hits;
            if (dst >= 0) {
                for (int part = 0; part < 2; ++part) {
                    char * gpu = banks[part] + f.slot * projection;
                    check(cudaMemcpyAsync(host(dst, part), gpu, projection, cudaMemcpyDeviceToHost, stream));
                }
            }
            if (src >= 0) {
                for (int part = 0; part < 2; ++part) {
                    char * gpu = banks[part] + f.slot * projection;
                    check(cudaMemcpyAsync(gpu, host(src, part), projection, cudaMemcpyHostToDevice, stream));
                }
            } else if (const int ps = pf_dir[key]; ps >= 0 && (pf_state[ps] == 1 || pf_state[ps] == 2 || pf_state[ps] == 4)) {
                ++pf_hits;
                const bool ok0 = pf_part_ok[ps][0];
                const bool ok1 = pf_part_ok[ps][1];
                if (ok0 && ok1) ++pf_ontime;
                else ++pf_late;
                for (int part = 0; part < 2; ++part) {
                    char * gpu = banks[part] + f.slot * projection;
                    if (pf_part_ok[ps][part]) {
                        check(cudaMemcpyAsync(gpu, pf_stage(ps, part) + pf_pad[ps][part], projection, cudaMemcpyHostToDevice, stream));
                    } else {
                        pf_dst[ps][part] = gpu;
                        ++pf_demand_wait;
                    }
                }
                pf_state[ps] = (pf_parts_done[ps] == pf_parts_issued[ps]) ? 3 : 4;
                pf_dir[key] = -1; // demand now owns this buffer until finish() syncs
            } else if (use_nss) {
                if (borrow) {
                    exchange[pending] = reserve(lru, layer, key, false);
                    exchanges = pending + 1;
                    reuse->loans.emplace_back(f.slot, key);
                }
                char * stage = nss_stage(pending);
                const unsigned len = unsigned(BEL_NEMO_EXPERT_BYTES);
                auto * sqe = io_uring_get_sqe(&ring);
                GGML_ASSERT(sqe);
                io_uring_prep_read(sqe, nss_fd, stage, len, nss_offset(layer, f.expert));
                io_uring_sqe_set_data64(sqe, pending);
                reads[pending++] = { nullptr, stage, len, true, f.slot };
                read_bytes += len;
                if (pending == nss_depth) {
                    submit();
                    finish();
                }
            } else {
                for (int part = 0; part < 2; ++part) {
                    char * gpu = banks[part] + f.slot * projection;
                    const size_t offset = offsets[layer][part] + f.expert * projection;
                    const size_t pad = offset % page;
                    char * stage = memory + pending * stride;
                    const unsigned len = pad ? stride : projection;
                    auto * sqe = io_uring_get_sqe(&ring);
                    GGML_ASSERT(sqe);
                    io_uring_prep_read(sqe, fd, stage, len, offset - pad);
                    io_uring_sqe_set_data64(sqe, pending);
                    reads[pending++] = { gpu, stage + pad, len, false, -1 };
                    read_bytes += len;
                    if (pending == depth) {
                        submit();
                        finish();
                    }
                }
            }
            // A later D2H on the same stream can reuse this slot after both H2Ds.
            if (src >= 0 && borrow) {
                reuse->loans.emplace_back(f.slot, key);
            } else if (src >= 0 && shadow_limit) {
                GGML_ASSERT(!shadow[src]);
                shadow[src] = 1;
                second_chance[src] = 0;
                ++shadow_count;
            } else if (src >= 0) {
                directory[key] = -1;
                keys[src] = -1;
                free_slots.push_back(src);
            }
        }
        disk_history = (disk_history << 1) | (read_bytes != 0);
        if (reuse) {
            reuse->recycle(lru, directory);
        } else {
            lru.recyclable.clear();
        }
        if (probation && disk_history && lru.n_filled == lru.n_slots && fills.size() <= BEL_NEMO_TOPK) {
            // Recycle low-frequency promotions before paying for another GPU eviction.
            for (const auto & f : fills) {
                const int key = lru.make_key(layer, f.expert);
                if (directory[key] >= 0 && lru.crf[key] < 8.0f) {
                    lru.recyclable.push_back(f.slot);
                }
            }
        }
        submit();
        if (!overlap && !fills.empty()) finish();
    }
};
