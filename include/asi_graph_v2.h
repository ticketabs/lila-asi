#ifndef ASI_GRAPH_V2_H
#define ASI_GRAPH_V2_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ASI_GRAPH_V2_MAGIC          "ASIG0002"
#define ASI_GRAPH_V2_FORMAT_VERSION 2u
#define ASI_WAFER_ALIGN             262144u /* 256 KiB optimal storage tile */

/* Graph header flags */
#define ASI_GRAPH_F_WAFER_ALIGNED_256K (1u << 0)
#define ASI_GRAPH_F_HAS_SIEVE          (1u << 1)

/* Node flags */
#define ASI_NODE_F_FUSED_RMSNORM (1u << 0) /* Apply RMSNorm before MATVEC_FUSED (weight_idx[3] = norm_w) */
#define ASI_NODE_F_SILU_MUL      (1u << 1) /* Compute out[0] = SiLU(out[0]) * out[1] inside MATVEC_FUSED */
#define ASI_NODE_F_HOT_PIN       (1u << 2) /* Hint to Quartz Runner: pin weights in RAM */
#define ASI_NODE_F_ADD_RESIDUAL  (1u << 3) /* Accumulate result into in_slots[1] / residual */

/* Universal ~18 coarse pure-C11 LLM opcodes */
typedef enum {
    ASI_V2_OP_NOP            = 0,
    ASI_V2_OP_EMBED_LOOKUP   = 1,  /* in_slots: token_id; weight_idx[0]=token_embd; out_slots[0]=x; f_params[0]=embed_scale */
    ASI_V2_OP_RMSNORM        = 2,  /* in_slots[0]=x; weight_idx[0]=norm_w; out_slots[0]=x_norm; f_params[0]=eps */
    ASI_V2_OP_MATVEC_FUSED   = 3,  /* 1..4 mats sharing in_slots[0]; weight_idx[0..3] (or [3]=norm_w if FUSED_RMSNORM & n_mats<=2); out_slots[0..3]; i_params[0]=n_mats */
    ASI_V2_OP_ADD_RESIDUAL   = 4,  /* out_slots[0] = in_slots[0] + in_slots[1]; i_params[0]=len */
    ASI_V2_OP_SILU_MUL       = 5,  /* out_slots[0] = SiLU(in_slots[0]) * in_slots[1]; i_params[0]=len */
    ASI_V2_OP_ROPE_1D        = 6,  /* in_slots[0]=q, in_slots[1]=k; i_params: n_heads, n_kv, head_dim, rope_dim, mode; f_params[0]=theta */
    ASI_V2_OP_KV_GQA_ATTN    = 7,  /* in_slots[0]=q, [1]=k, [2]=v; out_slots[0]=attn_out; i_params: layer_idx, n_heads, n_kv, head_dim */
    ASI_V2_OP_CONV1D_STATE   = 8,  /* in_slots[0]=qkv; weight_idx[0]=ssm_conv1d; out_slots[0]=qkv; i_params: state_idx, qkv_dim, k_conv */
    ASI_V2_OP_DELTANET_STEP  = 9,  /* in_slots: qkv,z,alpha,beta; weight_idx: ssm_a, dt_bias, ssm_norm; out_slots[0]=attn_out; i_params: state_idx, n_heads, k_dim, v_dim, inner, qkv_dim; f_params[0]=eps */
    ASI_V2_OP_TOPK_ROUTER    = 10, /* in_slots[0]=x; weight_idx[0]=router_w; out_slots[0]=expert_ids_f32, out_slots[1]=expert_weights; i_params: n_experts, top_k */
    ASI_V2_OP_MOE_DISPATCH   = 11, /* in_slots[0]=x, [1]=expert_ids_f32, [2]=expert_weights; weight_idx[0]=gate_bank, [1]=up_bank, [2]=down_bank; out_slots[0]=y; i_params: n_experts, top_k, hidden, inter */
    ASI_V2_OP_LOOP_BEGIN     = 12, /* i_params[0]=trip_count (0 => use i_params[1] or slot); i_params[1]=loop_reg */
    ASI_V2_OP_LOOP_END       = 13, /* i_params[0]=target_node_idx (jump back to LOOP_BEGIN+1 while iter < trip_count) */
    ASI_V2_OP_GATED_RESIDUAL = 14, /* out_slots[0] = in_slots[0] + gate * in_slots[1]; f_params[0]=gate (or in_slots[2]=gate_vec) */
    ASI_V2_OP_SIEVE_LM_HEAD  = 15, /* in_slots[0]=x_norm; weight_idx[0]=output_w; out_slots[0]=logits; i_params: vocab_size, hidden_size */
    ASI_V2_OP_QK_NORM        = 16, /* in_slots[0]=q, [1]=k; weight_idx[0]=q_norm_w, [1]=k_norm_w; i_params: n_heads, n_kv, head_dim; f_params[0]=eps */
    ASI_V2_OP_COPY_SLOT      = 17, /* out_slots[0] = in_slots[0]; i_params[0]=len */
    ASI_V2_OP_MAX_SUPPORTED
} AsiV2GraphOpCode;

/* 64-byte ASIG0002 header stored at start of ASI_SEC_GRAPH (0x0F). */
typedef struct {
    char     magic[8];          /* "ASIG0002" */
    uint32_t format_version;    /* 2 */
    uint32_t n_slots;           /* Total activation tensor slots */
    uint32_t n_nodes;           /* Total execution nodes */
    uint32_t n_state_slots;     /* Total recurrent/KV state slots */
    uint32_t input_slot;        /* Token / input slot */
    uint32_t output_slot;       /* Output logits slot */
    uint32_t flags;             /* ASI_GRAPH_F_* */
    uint32_t min_kernel_abi;    /* 2 */
    uint32_t reserved[6];
} AsiGraphV2Header;

/* 96-byte ASIG0002 execution node. */
typedef struct {
    uint32_t op_code;           /* AsiV2GraphOpCode */
    uint32_t flags;             /* ASI_NODE_F_* */
    int32_t  in_slots[4];       /* -1 = unused */
    int32_t  out_slots[4];      /* -1 = unused */
    int32_t  weight_idx[4];     /* Tensor table index, -1 = unused */
    int32_t  i_params[6];       /* Integer parameters */
    float    f_params[2];       /* Float parameters */
    uint32_t reserved[2];       /* Pad to 96 bytes */
} AsiGraphV2Node;

#ifdef __cplusplus
static_assert(sizeof(AsiGraphV2Header) == 64, "AsiGraphV2Header must be 64 bytes");
static_assert(sizeof(AsiGraphV2Node) == 96, "AsiGraphV2Node must be 96 bytes");
#else
_Static_assert(sizeof(AsiGraphV2Header) == 64, "AsiGraphV2Header must be 64 bytes");
_Static_assert(sizeof(AsiGraphV2Node) == 96, "AsiGraphV2Node must be 96 bytes");
#endif

#ifdef __cplusplus
}
#endif

#endif /* ASI_GRAPH_V2_H */
