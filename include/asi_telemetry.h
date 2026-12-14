#ifndef ASI_TELEMETRY_H
#define ASI_TELEMETRY_H

/*
 * ASI Engine Telemetry ABI (v1)
 *
 * Pure C11, UI-free, non-blocking observability interface for the ASI inference
 * engine. Initially hosted in exp_v27_stack/telemetry/ and designed for direct
 * promotion into source/engine/asi/ without duplication.
 *
 * Runtime Safety Guarantees:
 *   - Disabled by default (bus == NULL or level == ASI_TEL_OFF).
 *   - Fast-path check asi_tel_wants(bus, cat) is a single predicted-not-taken branch.
 *   - Wait-free bounded MPSC ring buffer: asi_tel_emit() NEVER allocates heap
 *     memory, NEVER performs I/O, and NEVER blocks inference threads.
 *   - When full, asi_tel_emit() atomically increments dropped_events and returns.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ASI_TELEMETRY_ABI_VERSION 1U
#define ASI_TEL_SCHEMA_VERSION    "1.0"
#define ASI_TEL_DEFAULT_RING_CAP  4096U
#define ASI_TEL_TOPK_MAX          16U

/* Instrumentation verbosity tiers */
typedef enum {
    ASI_TEL_OFF        = 0, /* Zero hooks, zero ring writes */
    ASI_TEL_LIGHT      = 1, /* Lifecycle, tokenize, step, sample, OS memory, Sieve/Die-Bing summaries */
    ASI_TEL_DETAILED   = 2, /* + Per-layer timings, FLOPs/bytes, Sieve stages, Die-Bing trees, Anchor, Storage */
    ASI_TEL_DIAGNOSTIC = 3, /* + Live activation tensor stats (L2/RMS/min/max/zeros/NaN) */
} AsiTelLevel;

/* Category filter bitmask */
#define ASI_TEL_CAT_LIFECYCLE (1ULL << 0)
#define ASI_TEL_CAT_TOKENIZE  (1ULL << 1)
#define ASI_TEL_CAT_STEP      (1ULL << 2)
#define ASI_TEL_CAT_SAMPLE    (1ULL << 3)
#define ASI_TEL_CAT_MEMORY    (1ULL << 4)
#define ASI_TEL_CAT_LAYER     (1ULL << 5)
#define ASI_TEL_CAT_MATH      (1ULL << 6)
#define ASI_TEL_CAT_KERNEL    (1ULL << 7)
#define ASI_TEL_CAT_SIEVE     (1ULL << 8)
#define ASI_TEL_CAT_DIEBING   (1ULL << 9)
#define ASI_TEL_CAT_ANCHOR    (1ULL << 10)
#define ASI_TEL_CAT_GRAMMAR   (1ULL << 11)
#define ASI_TEL_CAT_STORAGE   (1ULL << 12)
#define ASI_TEL_CAT_DIAG      (1ULL << 13)

#define ASI_TEL_MASK_NONE 0ULL
#define ASI_TEL_MASK_LIGHT \
    (ASI_TEL_CAT_LIFECYCLE | ASI_TEL_CAT_TOKENIZE | ASI_TEL_CAT_STEP | \
     ASI_TEL_CAT_SAMPLE | ASI_TEL_CAT_MEMORY | ASI_TEL_CAT_KERNEL | ASI_TEL_CAT_DIAG)
#define ASI_TEL_MASK_DETAILED \
    (ASI_TEL_MASK_LIGHT | ASI_TEL_CAT_LAYER | ASI_TEL_CAT_SIEVE | \
     ASI_TEL_CAT_DIEBING | ASI_TEL_CAT_ANCHOR | ASI_TEL_CAT_GRAMMAR | ASI_TEL_CAT_STORAGE)
#define ASI_TEL_MASK_DIAGNOSTIC \
    (ASI_TEL_MASK_DETAILED | ASI_TEL_CAT_MATH)

/* Signal classification (never fabricate measurements) */
typedef enum {
    ASI_SIG_MEASURED    = 0, /* Direct clock/counter/OS/tensor measurement */
    ASI_SIG_CALCULATED  = 1, /* Exact arithmetic derivation from measured values */
    ASI_SIG_ESTIMATED   = 2, /* Heuristic/model-based estimate */
    ASI_SIG_UNAVAILABLE = 3, /* Blocked by OS/hardware/architecture */
} AsiTelProvenance;

/* Event types */
typedef enum {
    ASI_TEL_EVT_NONE           = 0,
    ASI_TEL_EVT_MODEL_OPEN     = 1,
    ASI_TEL_EVT_MODEL_CLOSE    = 2,
    ASI_TEL_EVT_SESSION_CREATE = 3,
    ASI_TEL_EVT_SESSION_RESET  = 4,
    ASI_TEL_EVT_SESSION_FREE   = 5,
    ASI_TEL_EVT_TOKENIZE       = 6,
    ASI_TEL_EVT_PREFILL_STEP   = 7,
    ASI_TEL_EVT_DECODE_STEP    = 8,
    ASI_TEL_EVT_SAMPLE_STEP    = 9,
    ASI_TEL_EVT_MEMORY_SAMPLE  = 10,
    ASI_TEL_EVT_KERNEL_INFO    = 11,
    ASI_TEL_EVT_LAYER_EXEC     = 12,
    ASI_TEL_EVT_OP_MATH        = 13,
    ASI_TEL_EVT_SIEVE_STEP     = 14,
    ASI_TEL_EVT_SIEVE_VERIFY   = 15,
    ASI_TEL_EVT_DIEBING_STEP   = 16,
    ASI_TEL_EVT_ANCHOR_OP      = 17,
    ASI_TEL_EVT_GRAMMAR_STEP   = 18,
    ASI_TEL_EVT_STORAGE_EVENT  = 19,
    ASI_TEL_EVT_DIAG_NOTICE    = 20,
} AsiTelEventType;

/* Sub-enums */
typedef enum {
    ASI_TEL_LAYER_DELTANET  = 0,
    ASI_TEL_LAYER_FULL_ATTN = 1,
    ASI_TEL_LAYER_DENSE     = 2,
    ASI_TEL_LAYER_VM_GRAPH  = 3,
} AsiTelLayerKind;

typedef enum {
    ASI_TEL_OP_EMBED        = 0,
    ASI_TEL_OP_RMSNORM      = 1,
    ASI_TEL_OP_DELTANET     = 2,
    ASI_TEL_OP_FULL_ATTN    = 3,
    ASI_TEL_OP_FFN          = 4,
    ASI_TEL_OP_FINAL_NORM   = 5,
    ASI_TEL_OP_LM_HEAD      = 6,
    ASI_TEL_OP_VM_NODE      = 7,
} AsiTelOpKind;

typedef enum {
    ASI_TEL_DB_CACHE_HIT    = 0,
    ASI_TEL_DB_GATE_SKIP    = 1,
    ASI_TEL_DB_VERIFY_BATCH = 2,
} AsiTelDieBingKind;

typedef enum {
    ASI_TEL_ANCHOR_FORK         = 0,
    ASI_TEL_ANCHOR_RESTORE      = 1,
    ASI_TEL_ANCHOR_DELETE       = 2,
    ASI_TEL_ANCHOR_COMMIT       = 3,
    ASI_TEL_ANCHOR_ABANDON      = 4,
    ASI_TEL_ANCHOR_SAVE_FILE    = 5,
    ASI_TEL_ANCHOR_LOAD_FILE    = 6,
    ASI_TEL_ANCHOR_WAL_CKPT     = 7,
    ASI_TEL_ANCHOR_WAL_RESUME   = 8,
    ASI_TEL_ANCHOR_PREFIX_SAVE  = 9,
    ASI_TEL_ANCHOR_PREFIX_LOAD  = 10,
} AsiTelAnchorOp;

typedef enum {
    ASI_TEL_STOR_MADV_WILLNEED = 0,
    ASI_TEL_STOR_MADV_DONTNEED = 1,
    ASI_TEL_STOR_PLANNER_INIT  = 2,
    ASI_TEL_STOR_WAFER_READ    = 3,
    ASI_TEL_STOR_MINCORE_PROBE = 4,
} AsiTelStorageOp;

/* Static inspection structs */
typedef struct {
    uint32_t abi_version;
    uint32_t n_cpus_online;
    uint64_t host_mem_total_bytes;
    uint64_t host_mem_avail_bytes;
    int32_t  perf_event_paranoid; /* >= 2 means unprivileged HW PMU unavailable */
    uint8_t  hw_pmu_available;    /* 0 on WSL2 with perf_event_paranoid >= 2 */
    uint8_t  has_avx2;
    uint8_t  has_fma;
    uint8_t  has_f16c;
    uint8_t  o_direct_supported;
    uint8_t  mincore_supported;
    uint8_t  reserved[2];
    char     cpu_features[128];
    char     hw_pmu_reason[96];
} AsiTelCapabilities;

typedef struct {
    char     name[40];
    uint32_t index;
    uint32_t quant_type;
    uint32_t layout_flags;
    uint64_t shape[2];
    uint64_t data_offset;
    uint64_t data_size;
} AsiTelTensorInfo;

typedef struct {
    char     isa_features[128];
    char     arch_name[32];
    char     lmhead_mode[24];
    uint32_t n_threads;
    uint32_t lmhead_k;
    uint8_t  avx2_fma_f16c;
    uint8_t  blis_prefill;
    uint8_t  chunkwy_enabled;
    uint8_t  q6k_dot2;
    uint8_t  q4k_dot2;
    uint8_t  has_q4_repack;
    uint8_t  fp32_ref;
    uint8_t  speculative;
    uint8_t  spec_gate;
    uint8_t  stream_evict;
    uint8_t  reserved[2];
    float    ffn_sparse_keep;
} AsiTelKernelInfo;

typedef struct {
    uint64_t vm_rss_bytes;
    uint64_t vm_hwm_bytes;
    uint64_t vm_size_bytes;
    uint64_t pss_bytes;
    uint64_t minor_faults;
    uint64_t major_faults;
    uint64_t io_read_bytes;
    uint64_t io_write_bytes;
    uint64_t user_cpu_us;
    uint64_t sys_cpu_us;
    uint32_t thread_count;
    uint32_t reserved;
} AsiTelMemorySnapshot;

/* Fixed-size POD telemetry event (zero heap pointers) */
typedef struct {
    uint64_t seq;
    uint64_t ts_ns;
    uint64_t dur_ns;
    uint32_t session_id;
    int32_t  token_idx;
    int32_t  layer_idx;
    uint32_t event_type;  /* AsiTelEventType */
    uint64_t category;    /* ASI_TEL_CAT_* */
    uint32_t level;       /* AsiTelLevel */
    uint32_t provenance;  /* AsiTelProvenance */
    int32_t  status;      /* 0 = ok, <0 = error */
    uint32_t reserved;
    union {
        struct {
            uint32_t arch_id;
            uint32_t n_layers;
            uint32_t hidden_size;
            uint32_t intermediate_size;
            uint32_t vocab_size;
            uint32_t n_tensors;
            uint32_t n_sections;
            uint32_t flags;
            uint64_t file_size_bytes;
            uint64_t weights_bytes;
            uint8_t  has_sieve_section;
            uint8_t  has_graph_section;
            uint8_t  sig_present;
            uint8_t  reserved_m[5];
            char     model_name[64];
        } model;

        struct {
            uint32_t max_ctx;
            uint32_t n_threads;
            uint32_t sieve_mode;
            uint32_t sieve_k;
            uint64_t kv_state_bytes;
            uint64_t ssm_state_bytes;
            uint64_t sieve_sketch_bytes;
            double   sieve_build_ms;
            uint8_t  stream_evict;
            uint8_t  speculative;
            uint8_t  reserved_s[6];
        } session;

        struct {
            uint32_t is_decode; /* 0 = encode, 1 = decode */
            uint32_t flags;
            uint32_t input_bytes;
            uint32_t output_tokens;
            uint32_t output_bytes;
            uint32_t vocab_size;
        } tokenize;

        struct {
            uint32_t pos;
            uint32_t n_tokens;
            int32_t  token_id;
            uint32_t is_prefill;
            uint32_t is_speculative;
            uint32_t cache_hit;
            double   tok_per_sec;
            double   eff_bw_gbps;
        } step;

        struct {
            int32_t  token_id;
            float    temperature;
            uint32_t top_k;
            float    top_p;
            float    top1_logit;
            float    top2_logit;
            float    margin;
            float    top1_logprob;
            float    entropy_nats;
            uint32_t n_finite;
            uint32_t topk_count;
            int32_t  topk_ids[ASI_TEL_TOPK_MAX];
            float    topk_logits[ASI_TEL_TOPK_MAX];
            float    topk_probs[ASI_TEL_TOPK_MAX];
            char     token_text[32];
        } sample;

        AsiTelMemorySnapshot memory;

        AsiTelKernelInfo kernel;

        struct {
            uint32_t layer_kind; /* AsiTelLayerKind */
            uint32_t pos;
            uint32_t batch_size;
            uint32_t hidden_size;
            uint64_t attn_proj_ns;
            uint64_t ssm_or_gqa_ns;
            uint64_t ffn_ns;
            uint64_t weight_bytes;
            uint64_t est_flops;
            float    ffn_sparse_keep;
            float    reserved_f;
        } layer;

        struct {
            uint32_t op_kind; /* AsiTelOpKind */
            uint32_t quant_type;
            uint32_t dim_in;
            uint32_t dim_out;
            uint32_t batch_size;
            uint32_t zero_count;
            uint32_t nan_inf_count;
            uint32_t total_elems;
            double   l2_norm;
            double   rms;
            float    min_val;
            float    max_val;
            char     op_name[32];
        } math;

        struct {
            uint32_t mode;
            uint32_t top_k;
            uint32_t batch_size;
            uint32_t candidates_eval;
            uint8_t  is_spec;
            uint8_t  reserved_sv[3];
            uint64_t stage1_ns;
            uint64_t stage2_ns;
            uint64_t coarse_bytes;
            uint64_t fine_bytes;
        } sieve;

        struct {
            uint32_t top_k;
            int32_t  exact_top1_id;
            int32_t  sieve_top1_id;
            float    exact_top1_logit;
            float    sieve_top1_logit;
            uint32_t true_top1_coarse_rank;
            uint32_t top10_recall_count;
            uint32_t top64_recall_count;
            uint8_t  top1_match;
            uint8_t  reserved_sv2[3];
            double   kl_divergence;
            double   bandwidth_reduction_ratio;
            uint64_t exact_ns;
            uint64_t sieve_ns;
        } sieve_verify;

        struct {
            uint32_t kind; /* AsiTelDieBingKind */
            uint32_t pos;
            int32_t  token_id;
            uint32_t draft_kind;
            uint32_t draft_len;
            uint32_t accepted_count;
            uint32_t accepted_mask;
            int32_t  drafted_ids[4];
            int32_t  first_reject_pred_id;
            uint32_t cooldown;
            uint32_t consec_misses;
            uint64_t total_eval_calls;
            uint64_t total_cache_hits;
            uint64_t total_batches;
            uint64_t total_drafted;
            uint64_t total_accepted;
            uint64_t total_misses;
            uint64_t total_gate_skips;
        } diebing;

        struct {
            uint32_t op; /* AsiTelAnchorOp */
            uint32_t cp_id;
            uint32_t parent_cp_id;
            uint32_t n_tokens;
            uint32_t branch_status;
            uint32_t live_slots;
            uint32_t physical_kv_pages;
            uint32_t logical_kv_pages;
            uint32_t shared_kv_pages;
            uint64_t cow_reuses;
            uint64_t cow_allocs;
            char     label[32];
        } anchor;

        struct {
            uint32_t dispatch_mode;
            uint32_t n_legal_tokens;
            uint64_t total_calls;
            uint64_t sparse_calls;
        } grammar;

        struct {
            uint32_t op; /* AsiTelStorageOp */
            uint32_t plan_mode; /* 0 = in_ram, 1 = larger_than_ram */
            uint32_t o_direct_active;
            uint32_t n_tensors_pinned;
            uint32_t n_tensors_cold;
            uint32_t recommended_batch;
            uint64_t quartz_pinned_bytes;
            uint64_t wafer_ring_bytes;
            uint64_t ssd_bytes_read;
            uint64_t ssd_read_ns;
            uint64_t wafer_reads;
            uint64_t quartz_hits;
            uint64_t quartz_lookups;
            double   cold_pagecache_pct;
        } storage;

        struct {
            uint32_t code;
            uint32_t is_error;
            char     signal_name[32];
            char     message[128];
        } diag;
    } data;
} AsiTelEvent;

/* Public prefix of AsiTelBus for zero-overhead inline hot-path filtering */
typedef struct AsiTelBus {
    volatile uint32_t level;
    volatile uint64_t mask;
    /* Internal ring state follows in asi_telemetry.c */
} AsiTelBus;

typedef struct {
    uint64_t emitted;
    uint64_t delivered;
    uint64_t dropped;
    uint32_t ring_capacity;
    uint32_t ring_occupancy;
} AsiTelBusStats;

/* Fast hot-path filter: returns 0 with a single predicted-not-taken branch when OFF */
static inline int asi_tel_wants(const AsiTelBus *bus, uint64_t category)
{
    if (__builtin_expect(bus == NULL, 1)) return 0;
    return __builtin_expect(bus->level > ASI_TEL_OFF && (bus->mask & category) != 0ULL, 0);
}

/* Bus lifecycle & configuration */
AsiTelBus *asi_tel_bus_create(uint32_t ring_capacity, AsiTelLevel level, uint64_t mask);
void       asi_tel_bus_destroy(AsiTelBus *bus);
void       asi_tel_bus_configure(AsiTelBus *bus, AsiTelLevel level, uint64_t mask);
uint64_t   asi_tel_default_mask_for_level(AsiTelLevel level);

/* Non-blocking event emission & polling */
int  asi_tel_emit(AsiTelBus *bus, AsiTelEvent *ev);
int  asi_tel_poll(AsiTelBus *bus, AsiTelEvent *out_ev);
void asi_tel_stats(const AsiTelBus *bus, AsiTelBusStats *out_stats);

/* OS & host capability probes */
int asi_tel_query_capabilities(AsiTelCapabilities *out);
int asi_tel_sample_os_memory(AsiTelMemorySnapshot *out);

/* Thread-safe NDJSON serialization (run on consumer/drain thread, NEVER hot path) */
int asi_tel_event_to_ndjson(const AsiTelEvent *ev, char *buf, size_t cap);
int asi_tel_event_to_outerflow_ndjson(const AsiTelEvent *ev,
                                      uint64_t dropped_total,
                                      char *buf,
                                      size_t cap);
int asi_tel_build_outerflow_handshake(const AsiTelCapabilities *caps,
                                      const char *default_08b_path,
                                      const char *default_27b_path,
                                      char *buf,
                                      size_t cap);
const char *asi_tel_event_type_name(uint32_t event_type);
const char *asi_tel_provenance_name(uint32_t provenance);
const char *asi_tel_level_name(uint32_t level);

#ifdef __cplusplus
}
#endif

#endif /* ASI_TELEMETRY_H */
