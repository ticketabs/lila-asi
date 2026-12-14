#ifndef ASI_PLANNER_H
#define ASI_PLANNER_H

#include <stddef.h>
#include <stdint.h>
#include "asi_graph_vm.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    ASI_PLAN_IN_RAM          = 0,
    ASI_PLAN_LARGER_THAN_RAM = 1
} AsiPlanMode;

typedef enum {
    ASI_PIN_OFF      = 0,
    ASI_PIN_AUTO     = 1,
    ASI_PIN_EXPLICIT = 2
} AsiPinMode;

typedef struct {
    AsiPlanMode mode;
    AsiPinMode  pin_mode;
    uint64_t    host_mem_total_bytes;
    uint64_t    host_mem_avail_bytes;
    uint64_t    cg_limit_bytes;
    uint64_t    cg_high_bytes;
    uint64_t    cg_current_bytes;
    double      psi_mem_some_avg10;
    uint64_t    effective_limit_bytes;
    uint64_t    effective_avail_bytes;
    uint64_t    estimated_overhead_bytes;
    uint64_t    safety_reserve_bytes;
    uint64_t    ram_budget_bytes;
    uint64_t    pin_budget_bytes;
    uint64_t    total_weights_bytes;
    uint64_t    quartz_pinned_bytes;
    uint64_t    wafer_ring_bytes;
    uint32_t    n_tensors_total;
    uint32_t    n_tensors_pinned;
    uint32_t    n_tensors_cold;
    uint32_t    physical_cores;
    uint32_t    recommended_batch;
    uint32_t    o_direct_active;
    uint64_t    init_ssd_bytes_read;
    uint64_t    ssd_bytes_read;
    uint64_t    ssd_read_ns;
    uint64_t    wafer_reads;
    uint64_t    quartz_hits;
    uint64_t    quartz_lookups;
    uint64_t    quartz_pinned_hit_bytes;
    uint64_t    quartz_ring_hit_bytes;
    uint64_t    quartz_total_bytes;
    uint64_t    wafer_prefetch_hits;
    uint64_t    wafer_prefetch_hit_bytes;
    uint64_t    wafer_prefetch_reqs;
    uint64_t    active_bytes_per_token;
    uint64_t    file_size_bytes;
    double      cold_pagecache_pct; /* Measured via mincore() */
    char        pin_reason[192];
} AsiPlannerStats;

typedef struct AsiPlanner AsiPlanner;
typedef struct AsiTelBus AsiTelBus;

void asi_planner_set_telemetry(AsiPlanner *p, AsiTelBus *bus, uint32_t session_id);

AsiPlanner *asi_planner_create(const char *asi_path,
                               uint64_t ram_budget_mb,
                               uint32_t max_ctx,
                               uint32_t force_batch,
                               uint32_t n_threads,
                               char *err_buf,
                               size_t err_cap);

AsiPlanner *asi_planner_create_ex(const char *asi_path,
                                  uint64_t ram_budget_mb,
                                  uint32_t max_ctx,
                                  uint32_t force_batch,
                                  uint32_t n_threads,
                                  int mmap_stream,
                                  char *err_buf,
                                  size_t err_cap);

AsiPlanner *asi_planner_create_pin(const char *asi_path,
                                   uint64_t ram_budget_mb,
                                   uint64_t pin_budget_mb,
                                   uint32_t max_ctx,
                                   uint32_t force_batch,
                                   uint32_t n_threads,
                                   int mmap_stream,
                                   char *err_buf,
                                   size_t err_cap);

AsiPlanner *asi_planner_create_adaptive(const char *asi_path,
                                        uint64_t ram_budget_mb,
                                        AsiPinMode pin_mode,
                                        uint64_t explicit_pin_mb,
                                        uint32_t max_ctx,
                                        uint32_t force_batch,
                                        uint32_t n_threads,
                                        int mmap_stream,
                                        int expect_sieve,
                                        char *err_buf,
                                        size_t err_cap);

AsiPlanner *asi_planner_create_adaptive_ex(const char *asi_path,
                                           uint64_t ram_budget_mb,
                                           AsiPinMode pin_mode,
                                           uint64_t explicit_pin_mb,
                                           uint32_t max_ctx,
                                           uint32_t force_batch,
                                           uint32_t n_threads,
                                           int mmap_stream,
                                           int expect_sieve,
                                           uint32_t expected_gen_tokens,
                                           char *err_buf,
                                           size_t err_cap);

void asi_planner_reset_decode_stats(AsiPlanner *p);
void asi_planner_free(AsiPlanner *p);

/* Safe token-boundary adaptive hooks (call only when no layer slots are held): */
size_t asi_planner_check_pressure(AsiPlanner *p);
int    asi_planner_rebalance_hot_slots(AsiPlanner *p);
void   asi_planner_test_inject_hits(AsiPlanner *p, uint32_t tensor_idx, uint64_t hits);

const AsiV2Cartridge *asi_planner_cartridge(const AsiPlanner *p);
AsiGraphVM           *asi_planner_vm(AsiPlanner *p);
void                  asi_planner_get_stats(const AsiPlanner *p, AsiPlannerStats *out);

/* Measure Linux page-cache residency (%) of all cold tensors via mincore(). */
double asi_planner_measure_cold_pagecache(AsiPlanner *p);

#ifdef __cplusplus
}
#endif

#endif /* ASI_PLANNER_H */
