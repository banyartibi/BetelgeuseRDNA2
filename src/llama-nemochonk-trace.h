#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

// Opt-in compact binary trace formats for NemoChonk Nano (disabled unless BEL_NEMO_TRACE is set).
// NCT1: route trace records (40 B without scores, 80 B with float32 scores).
// NCE1: MoE cache tier/admission/eviction/timing events (sidecar <path>.events.bin).

static constexpr uint32_t BEL_NEMO_EXPERT_BYTES = 3342336u;
static constexpr uint16_t BEL_NEMO_N_EXPERT     = 512u;
static constexpr uint16_t BEL_NEMO_TOPK         = 10u;
static constexpr uint32_t BEL_NEMO_FLAG_SCORES  = 1u << 0;
static constexpr uint32_t BEL_NEMO_FLAG_EVENTS  = 1u << 1;
static constexpr uint32_t BEL_NEMO_FLAG_TOKID   = 1u << 2;

#pragma pack(push, 1)
struct bel_nct1_header {
    char     magic[4]; // "NCT1"
    uint32_t version;  // 1
    uint32_t hdr_bytes;
    uint32_t flags;
    uint16_t n_blocks;
    uint16_t n_moe_layers;
    uint16_t n_expert;
    uint16_t topk;
    uint32_t expert_bytes;
    uint32_t session_id;
    uint64_t n_records;
    uint64_t reserved[3];
};

struct bel_nct1_rec_base {
    uint32_t session_id;
    uint32_t request_id;
    int32_t  pos;
    int32_t  token_id;
    uint16_t layer;
    uint8_t  phase; // 0 = decode (n_tokens == 1), 1 = prefill (n_tokens > 1)
    uint8_t  flags;
    uint16_t ids[BEL_NEMO_TOPK];
};

struct bel_nce1_header {
    char     magic[4]; // "NCE1"
    uint32_t version;  // 1
    uint32_t rec_bytes;
    uint64_t n_events;
    uint64_t reserved[3];
};

struct bel_nce1_event {
    uint32_t session_id;
    uint32_t request_id;
    int32_t  layer;
    uint16_t expert_id;
    uint16_t slot;
    uint16_t evicted_layer; // 0xffff if none
    uint16_t evicted_expert;
    uint32_t tier;          // 0 = GPU hit, 1 = RAM/page-cache hit, 2 = SSD miss, 3 = CPU compute
    uint32_t flags;         // bit0 = admit, bit1 = evict, bit2 = overlap_fill
    uint64_t phys_bytes_read;
    uint64_t t_route_ready_ns;
    uint64_t t_lookup_start_ns;
    uint64_t t_read_done_ns;
    uint64_t t_h2d_done_ns;
    uint64_t t_fill_wait_ns;
    uint64_t minor_faults;
    uint64_t major_faults;
};
#pragma pack(pop)

static_assert(sizeof(bel_nct1_header) == 64, "bel_nct1_header must be 64 bytes");
static_assert(sizeof(bel_nct1_rec_base) == 40, "bel_nct1_rec_base must be 40 bytes");
static_assert(sizeof(bel_nce1_header) == 44, "bel_nce1_header must be 44 bytes");

// Shared hooks implemented in llama-context.cpp and called from llama-moe-cache.cpp when active.
bool bel_nemo_events_enabled();
void bel_nemo_event_ctx(uint32_t & session_id, uint32_t & request_id);
void bel_nemo_emit_event(const bel_nce1_event & ev);

// Clean interfaces for future residency policies, async I/O scheduling, and heterogeneous execution.
struct bel_expert_key {
    int32_t layer;
    int32_t expert;
};

struct bel_expert_tier_decision {
    enum target_tier : uint8_t {
        TIER_GPU_HIT   = 0,
        TIER_RAM_STAGE = 1,
        TIER_SSD_FETCH = 2,
        TIER_CPU_EXEC  = 3,
    };
    bel_expert_key key;
    target_tier    tier;
    int32_t        gpu_slot;     // destination slot on GPU, or -1 if executed on CPU
    bel_expert_key evicted;      // {-1, -1} if no eviction
};

class bel_residency_policy {
public:
    virtual ~bel_residency_policy() = default;
    virtual void on_route_ready(int32_t layer, int64_t token_pos, const int32_t * expert_ids, int32_t n_used) = 0;
    virtual std::vector<bel_expert_tier_decision> plan(int32_t layer, const int32_t * expert_ids, int32_t n_ids, int64_t n_tokens, int32_t n_used) = 0;
    virtual void on_evict_complete(bel_expert_key key, int32_t slot) = 0;
};

class bel_async_io_scheduler {
public:
    struct io_request {
        bel_expert_key key;
        uint64_t       file_offset;
        uint64_t       n_bytes;
        void         * dst_buf;
        uint32_t       priority;
        uint64_t       tag;
    };
    virtual ~bel_async_io_scheduler() = default;
    virtual bool submit(const io_request & req) = 0;
    virtual void flush() = 0;
    virtual bool wait_tag(uint64_t tag, uint64_t * phys_bytes_out, uint64_t * latency_ns_out) = 0;
};

class bel_heterogeneous_expert_backend {
public:
    virtual ~bel_heterogeneous_expert_backend() = default;
    virtual bool can_run_cpu(int32_t layer, int32_t n_miss, int64_t n_tokens) const = 0;
    virtual double estimate_cpu_us(int32_t layer, int32_t n_experts, int64_t n_tokens) const = 0;
    virtual double estimate_gpu_after_h2d_us(int32_t layer, int32_t n_experts, int64_t n_tokens) const = 0;
};
