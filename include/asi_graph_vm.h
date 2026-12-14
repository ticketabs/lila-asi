#ifndef ASI_GRAPH_VM_H
#define ASI_GRAPH_VM_H

#include <stddef.h>
#include <stdint.h>
#include "asi_v2.h"
#include "asi_pool.h"
#include "lila_lm_head_candidate.h"
#include "asi_graph_v2.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Weight resolution callback for Layer 3 (Quartz Runner / Wafer-Stream).
 * Given a tensor index, returns a pointer to the tensor data in memory.
 * If out_size is non-NULL, optionally receives tensor byte size. */
typedef const uint8_t *(*AsiVmResolveWeightFn)(void *ctx, int32_t weight_idx);
typedef const uint8_t *(*AsiVmResolveEmbedRowFn)(void *ctx, int32_t weight_idx, int32_t token_id, size_t row_bytes);

/* Optional lifecycle hooks around each layer/node for Wafer-Stream prefetch & release. */
typedef void (*AsiVmPrefetchNodeFn)(void *ctx, uint32_t node_idx, const AsiGraphV2Node *nodes, uint32_t n_nodes);
typedef void (*AsiVmReleaseWeightFn)(void *ctx, int32_t weight_idx);

typedef struct {
    AsiVmResolveWeightFn   resolve_weight;
    AsiVmResolveEmbedRowFn resolve_embed_row;
    AsiVmPrefetchNodeFn    prefetch_node;
    AsiVmReleaseWeightFn   release_weight;
    void                  *provider_ctx;
} AsiVmWeightProvider;

typedef struct AsiGraphVM AsiGraphVM;
typedef struct AsiTelBus AsiTelBus;

void asi_graph_vm_set_telemetry(AsiGraphVM *vm, AsiTelBus *bus, uint32_t session_id);

typedef struct {
    uint32_t n_nodes;
    uint32_t n_slots;
    uint32_t n_state_slots;
    uint32_t graph_from_section; /* 1 if loaded from ASI_SEC_GRAPH, 0 if auto-built */
    uint64_t eval_tokens;
    double   last_token_ms;
} AsiGraphVmStats;

/* Create VM from an opened AsiV2Cartridge.
 * If ASI_SEC_GRAPH (0x0F) is present, validates and loads ASIG0002.
 * Otherwise, auto-constructs an ASIG0002 graph purely from tensor table & config.
 * weight_provider may be NULL (defaults to direct cart->weights_data pointers). */
AsiGraphVM *asi_graph_vm_create(const AsiV2Cartridge *cart,
                                uint32_t max_ctx,
                                uint32_t max_batch,
                                uint32_t n_threads,
                                const AsiVmWeightProvider *provider,
                                char *err_buf,
                                size_t err_cap);

void asi_graph_vm_free(AsiGraphVM *vm);
void asi_graph_vm_reset(AsiGraphVM *vm);

/* Accessors for Planner / CLI */
const AsiGraphV2Header *asi_graph_vm_header(const AsiGraphVM *vm);
const AsiGraphV2Node   *asi_graph_vm_nodes(const AsiGraphVM *vm);
void                    asi_graph_vm_get_stats(const AsiGraphVM *vm, AsiGraphVmStats *out);

/* Enable/disable Sieve LM head screening (uses ASI_SEC_SIEVE_SKETCH if present, or builds it). */
int asi_graph_vm_enable_sieve(AsiGraphVM *vm, LilaLhcMode mode, uint32_t top_k);

/* Execute single-token forward pass through ASIG0002 bytecode.
 * Updates recurrent/KV states at position `pos`. */
int asi_graph_vm_forward_token(AsiGraphVM *vm, int32_t token_id, uint32_t pos, float *out_logits);

/* Execute batched forward pass (B <= max_batch) through ASIG0002 bytecode in a single pass.
 * If branch_mode != 0 (Die-Bing parallel branches), all B tokens read state at `pos_start`
 * without mutating the base state (each branch evaluates from the same prefix state).
 * If branch_mode == 0 (sequential prefill/decode), tokens advance pos_start .. pos_start + B - 1.
 * out_logits must have size B * vocab_size (or NULL if only updating state for prefix). */
int asi_graph_vm_forward_batch(AsiGraphVM *vm,
                               const int32_t *token_ids,
                               uint32_t B,
                               uint32_t pos_start,
                               int branch_mode,
                               float *out_logits);

#ifdef __cplusplus
}
#endif

#endif /* ASI_GRAPH_VM_H */
