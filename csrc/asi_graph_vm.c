#include "asi_graph_vm.h"

#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "asi_cpu.h"
#include "asi_v2.h"
#include "q4k.h"
#include "asi_telemetry.h"

#define VM_MAX_LOOP_DEPTH 16
#define VM_MAX_MATVEC_MATS 4

typedef struct {
    float *conv_state; /* [conv_hist, qkv_dim] */
    float *ssm_state;  /* [n_heads, v_dim, k_dim] */
    uint32_t conv_hist;
    uint32_t qkv_dim;
    uint32_t ssm_elems;
} VmDeltaNetState;

typedef struct {
    uint16_t *k_cache; /* [max_ctx, kv_dim] FP16 */
    uint16_t *v_cache; /* [max_ctx, kv_dim] FP16 */
    uint32_t kv_dim;
} VmKvState;

struct AsiGraphVM {
    const AsiV2Cartridge *cart;
    AsiVmWeightProvider   provider;
    int                   has_provider;

    AsiGraphV2Header      header;
    AsiGraphV2Node       *nodes;
    uint32_t              graph_from_section;

    uint32_t              max_ctx;
    uint32_t              max_batch;
    uint32_t              n_threads;
    AsiThreadPool        *pool;

    /* Activation slots: slots[s] has capacity slot_caps[s] * max_batch floats */
    float               **slots;
    size_t               *slot_caps;

    /* Recurrent / KV states indexed by state_idx (0 .. n_state_slots - 1) */
    VmDeltaNetState      *dn_states;
    VmKvState            *kv_states;

    /* Precomputed RoPE inv_freq */
    float                *rope_inv_freq;
    uint32_t              rope_inv_dim;

    /* Quantized activation scratch for B * cols */
    LilaQ8KBlock         *qx_k;
    size_t                qx_k_cap;
    LilaQ8_64Block       *qx_64;
    size_t                qx_64_cap;
    float                *x_norm_buf;
    size_t                x_norm_cap;

    /* MoE scratch */
    float                *moe_gate;
    float                *moe_up;
    float                *moe_out;
    size_t                moe_inter_cap;
    size_t                moe_hidden_cap;

    /* Attention scratch */
    float                *attn_scores_buf;
    size_t                attn_scores_cap;

    /* Optional Sieve LM Head */
    LilaLhcIndex         *sieve_idx;
    LilaLhcWorkspace     *sieve_ws;
    LilaLhcMode           sieve_mode;
    uint32_t              sieve_k;

    /* Stats */
    uint64_t              eval_tokens;
    double                last_token_ms;

    /* Optional Telemetry */
    AsiTelBus            *tel_bus;
    uint32_t              tel_session_id;
};

void asi_graph_vm_set_telemetry(AsiGraphVM *vm, AsiTelBus *bus, uint32_t session_id)
{
    if (!vm) return;
    vm->tel_bus = bus;
    vm->tel_session_id = session_id;
}

static double vm_now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void *vm_aligned_alloc(size_t align, size_t size)
{
    if (size == 0) size = align;
    void *p = NULL;
    if (posix_memalign(&p, align, size) != 0) return NULL;
    memset(p, 0, size);
    return p;
}

static const uint8_t *vm_get_weight(const AsiGraphVM *vm, int32_t weight_idx)
{
    if (weight_idx < 0 || (uint32_t)weight_idx >= vm->cart->n_tensors) return NULL;
    if (vm->has_provider && vm->provider.resolve_weight) {
        return vm->provider.resolve_weight(vm->provider.provider_ctx, weight_idx);
    }
    const AsiV2TensorEntry *t = &vm->cart->tensors[weight_idx];
    return vm->cart->weights_data + t->data_offset;
}

static void vm_lhc_dispatch(void *pool_opaque, LilaLhcTaskFn fn, void *ctx)
{
    AsiThreadPool *pool = (AsiThreadPool *)pool_opaque;
    if (pool && pool->n_threads > 1) {
        asi_pool_run(pool, (AsiTaskFn)fn, ctx);
    } else {
        fn(0, 1, ctx);
    }
}

/* --- Fast math helpers --- */

static inline float vm_fast_silu(float x)
{
    return x / (1.0f + expf(-x));
}

static inline float vm_fast_sigmoid(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

static inline float vm_fast_softplus(float x)
{
    return (x > 20.0f) ? x : log1pf(expf(x));
}

static inline uint16_t vm_fp32_to_fp16(float f)
{
#if defined(__F16C__)
    __m128 vf = _mm_set_ss(f);
    __m128i vh = _mm_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return (uint16_t)_mm_extract_epi16(vh, 0);
#else
    return lila_fp32_to_fp16_bits(f);
#endif
}

static inline float vm_fp16_to_fp32(uint16_t h)
{
#if defined(__F16C__)
    __m128i vh = _mm_cvtsi32_si128((int)h);
    __m128 vf = _mm_cvtph_ps(vh);
    return _mm_cvtss_f32(vf);
#else
    return lila_fp16_to_fp32_bits(h);
#endif
}

static void vm_rmsnorm(float *out, const float *x, const float *w, uint32_t n, float eps)
{
    float ss = 0.0f;
#if defined(__AVX2__)
    if ((n & 7u) == 0u) {
        __m256 vss = _mm256_setzero_ps();
        for (uint32_t i = 0; i < n; i += 8) {
            __m256 vx = _mm256_loadu_ps(x + i);
            vss = _mm256_fmadd_ps(vx, vx, vss);
        }
        ss = lila_hsum_f32_avx2(vss);
        float inv = 1.0f / sqrtf(ss / (float)n + eps);
        __m256 vinv = _mm256_set1_ps(inv);
        for (uint32_t i = 0; i < n; i += 8) {
            __m256 vx = _mm256_loadu_ps(x + i);
            __m256 vw = w ? _mm256_loadu_ps(w + i) : _mm256_set1_ps(1.0f);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
        }
        return;
    }
#endif
    for (uint32_t i = 0; i < n; ++i) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (uint32_t i = 0; i < n; ++i) {
        out[i] = x[i] * inv * (w ? w[i] : 1.0f);
    }
}

static void vm_add_vec(float *out, const float *a, const float *b, uint32_t n)
{
    uint32_t i = 0;
#if defined(__AVX2__)
    for (; i + 7 < n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        _mm256_storeu_ps(out + i, _mm256_add_ps(va, vb));
    }
#endif
    for (; i < n; ++i) out[i] = a[i] + b[i];
}

static void vm_silu_mul_vec(float *out, const float *gate, const float *up, uint32_t n)
{
    for (uint32_t i = 0; i < n; ++i) {
        out[i] = vm_fast_silu(gate[i]) * up[i];
    }
}

static void vm_apply_rope_neox_partial(float *vec, uint32_t rope_dim, uint32_t pos,
                                       float theta, const float *inv_freq)
{
    uint32_t half = rope_dim / 2u;
    for (uint32_t i = 0; i < half; ++i) {
        float freq = inv_freq ? inv_freq[i] : (1.0f / powf(theta, (float)(2u * i) / (float)rope_dim));
        float ang = (float)pos * freq;
        float cs = cosf(ang);
        float sn = sinf(ang);
        float x0 = vec[i];
        float x1 = vec[i + half];
        vec[i]        = x0 * cs - x1 * sn;
        vec[i + half] = x0 * sn + x1 * cs;
    }
}

/* --- Multi-threaded AVX2 Matvec / Fused Matvec --- */

typedef struct {
    const uint8_t        *w[VM_MAX_MATVEC_MATS];
    float                *out[VM_MAX_MATVEC_MATS];
    int                   rows[VM_MAX_MATVEC_MATS];
    uint32_t              quant_type[VM_MAX_MATVEC_MATS];
    int                   is_repacked[VM_MAX_MATVEC_MATS];
    int                   is_col_major[VM_MAX_MATVEC_MATS];
    size_t                row_bytes[VM_MAX_MATVEC_MATS];
    int                   n_mats;
    int                   cols;
    int                   bpr;
    int                   n_blk64;
    int                   B;
    const LilaQ8KBlock   *qx_k;
    const LilaQ8_64Block *qx_64;
    const float          *x_f32;
    _Alignas(64) atomic_int next_row[VM_MAX_MATVEC_MATS];
} VmMatvecCtx;

static float vm_dot_f32_avx2(const float *a, const float *b, int n)
{
    float sum = 0.0f;
    int i = 0;
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 7 < n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    sum = lila_hsum_f32_avx2(acc);
#endif
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

static void vm_matvec_range(const VmMatvecCtx *ctx, int m, int start, int end)
{
    uint32_t qt = ctx->quant_type[m];
    int repacked = ctx->is_repacked[m];
    const uint8_t *w = ctx->w[m];
    int cols = ctx->cols;
    int rows = ctx->rows[m];
    size_t rb = ctx->row_bytes[m];
    const char *fp32_env = getenv("ASI_PASS2_FP32_DOT");
    int force_fp32 = (fp32_env && fp32_env[0] == '1');

    if (ctx->B > 1 && (force_fp32 || qt == 8u)) {
        float row_stack[8192];
        float *row_f = (cols <= 8192) ? row_stack : (float *)malloc((size_t)cols * sizeof(float));
        if (row_f) {
            for (int i = start; i < end; ++i) {
                lila_dequant_row(row_f, w + (size_t)i * rb, cols, qt, repacked);
                for (int t = 0; t < ctx->B; ++t) {
                    const float *x = ctx->x_f32 + (size_t)t * (size_t)cols;
                    ctx->out[m][(size_t)t * (size_t)rows + (size_t)i] = vm_dot_f32_avx2(row_f, x, cols);
                }
            }
            if (row_f != row_stack) free(row_f);
        }
        return;
    }

    if (ctx->B > 1 && !force_fp32 && qt == 2u && !ctx->is_col_major[m]) {
        const LilaQ8_32x2Block *qx32 = (const LilaQ8_32x2Block *)ctx->qx_64;
        for (int t = 0; t < ctx->B; ++t) {
            q4_0_matvec_range(ctx->out[m] + (size_t)t * (size_t)rows, w,
                              qx32 + (size_t)t * (size_t)ctx->n_blk64,
                              start, end, cols);
        }
        return;
    }

    if (ctx->B > 1 && !force_fp32 && qt == ASI_QUANT_ID_Q4_0X2 && !ctx->is_col_major[m]) {
        const LilaQ8_32x2Block *qx32 = (const LilaQ8_32x2Block *)ctx->qx_64;
        for (int t = 0; t < ctx->B; ++t) {
            q4_0x2_matvec_range(ctx->out[m] + (size_t)t * (size_t)rows, w,
                                qx32 + (size_t)t * (size_t)ctx->n_blk64,
                                start, end, ctx->n_blk64);
        }
        return;
    }

    for (int t = 0; t < ctx->B; ++t) {
        float *out = ctx->out[m] + (size_t)t * (size_t)rows;
        if (!force_fp32 && qt == ASI_QUANT_Q4_REPACK && ctx->is_col_major[m]) {
            const float *x = ctx->x_f32 + (size_t)t * (size_t)cols;
            q4_repack_col_major_matvec_range(out, w, x, start, end, rows, cols, NULL, cols);
        } else if (!force_fp32 && qt == ASI_QUANT_Q4_REPACK && !ctx->is_col_major[m]) {
            const LilaQ8_64Block *qx64 = ctx->qx_64 + (size_t)t * (size_t)ctx->n_blk64;
            q4_repack_matvec_range(out, w, qx64, start, end, ctx->n_blk64);
        } else if (!force_fp32 && qt == 2u && !ctx->is_col_major[m]) {
            const LilaQ8_32x2Block *qx32 = (const LilaQ8_32x2Block *)ctx->qx_64 + (size_t)t * (size_t)ctx->n_blk64;
            q4_0_matvec_range(out, w, qx32, start, end, cols);
        } else if (!force_fp32 && qt == ASI_QUANT_ID_Q4_0X2 && !ctx->is_col_major[m]) {
            const LilaQ8_32x2Block *qx32 = (const LilaQ8_32x2Block *)ctx->qx_64 + (size_t)t * (size_t)ctx->n_blk64;
            q4_0x2_matvec_range(out, w, qx32, start, end, ctx->n_blk64);
        } else if (!force_fp32 && qt == 14 /* Q6_K */ && !repacked) {
            const LilaQ8KBlock *qx = ctx->qx_k + (size_t)t * (size_t)ctx->bpr;
            int i = start;
#if defined(__AVX2__)
            for (; i + 1 < end; i += 2) {
                const uint8_t *rp = w + (size_t)i * rb;
                if (i + 3 < end) {
                    LILA_PREFETCH(rp + 2 * rb);
                    LILA_PREFETCH(rp + 3 * rb);
                }
                q6k_dot2_q8k_avx2(rp, rp + rb, qx, ctx->bpr, &out[i], &out[i + 1]);
            }
#endif
            for (; i < end; ++i) {
                out[i] = q6k_dot_q8k_simd(w + (size_t)i * rb, qx, ctx->bpr);
            }
        } else if (!force_fp32 && qt == 12 /* Q4_K */ && !repacked) {
            const LilaQ8KBlock *qx = ctx->qx_k + (size_t)t * (size_t)ctx->bpr;
            int i = start;
#if defined(__AVX2__)
            for (; i + 1 < end; i += 2) {
                const uint8_t *rp = w + (size_t)i * rb;
                if (i + 3 < end) {
                    LILA_PREFETCH(rp + 2 * rb);
                    LILA_PREFETCH(rp + 3 * rb);
                }
                q4k_dot2_q8k_avx2(rp, rp + rb, qx, ctx->bpr, &out[i], &out[i + 1]);
            }
#endif
            for (; i < end; ++i) {
                out[i] = q4k_dot_q8k_simd(w + (size_t)i * rb, qx, ctx->bpr);
            }
        } else if (qt == 0 /* F32 */) {
            const float *x = ctx->x_f32 + (size_t)t * (size_t)cols;
            for (int i = start; i < end; ++i) {
                const float *row_f = (const float *)(w + (size_t)i * (size_t)cols * sizeof(float));
                out[i] = vm_dot_f32_avx2(row_f, x, cols);
            }
        } else {
            const float *x = ctx->x_f32 + (size_t)t * (size_t)cols;
            float row_stack[8192];
            float *row_f = (cols <= 8192) ? row_stack : (float *)malloc((size_t)cols * sizeof(float));
            if (row_f) {
                for (int i = start; i < end; ++i) {
                    lila_dequant_row(row_f, w + (size_t)i * rb, cols, qt, repacked);
                    out[i] = vm_dot_f32_avx2(row_f, x, cols);
                }
                if (row_f != row_stack) free(row_f);
            }
        }
    }
}

static void vm_matvec_worker(int tid, int n_threads, void *vctx)
{
    (void)tid;
    VmMatvecCtx *ctx = (VmMatvecCtx *)vctx;
    if (n_threads <= 1) {
        for (int m = 0; m < ctx->n_mats; ++m) {
            vm_matvec_range(ctx, m, 0, ctx->rows[m]);
        }
        return;
    }
    for (int m = 0; m < ctx->n_mats; ++m) {
        int rows = ctx->rows[m];
        const int chunk = (rows >= 16384) ? 256 : 64;
        for (;;) {
            int start = atomic_fetch_add_explicit(&ctx->next_row[m], chunk, memory_order_relaxed);
            if (start >= rows) break;
            int end = start + chunk;
            if (end > rows) end = rows;
            vm_matvec_range(ctx, m, start, end);
        }
    }
}

static int vm_ensure_quant_scratch(AsiGraphVM *vm, int B, int cols)
{
    int bpr = (cols + QK_K - 1) / QK_K;
    int n_blk64 = (cols + Q4_REPACK_GROUP_SIZE - 1) / Q4_REPACK_GROUP_SIZE;
    size_t need_k = (size_t)B * (size_t)bpr;
    size_t need_64 = (size_t)B * (size_t)n_blk64;
    size_t need_f = (size_t)B * (size_t)cols;

    if (need_k > vm->qx_k_cap) {
        free(vm->qx_k);
        vm->qx_k = lila_q8k_alloc(need_k);
        if (!vm->qx_k) return -1;
        vm->qx_k_cap = need_k;
    }
    if (need_64 > vm->qx_64_cap) {
        lila_q8_32x2_free(vm->qx_64);
        vm->qx_64 = (LilaQ8_64Block *)lila_q8_32x2_alloc(need_64);
        if (!vm->qx_64) return -1;
        vm->qx_64_cap = need_64;
    }
    if (need_f > vm->x_norm_cap) {
        free(vm->x_norm_buf);
        vm->x_norm_buf = (float *)vm_aligned_alloc(32, need_f * sizeof(float));
        if (!vm->x_norm_buf) return -1;
        vm->x_norm_cap = need_f;
    }
    return 0;
}

static int vm_run_matvec_fused(AsiGraphVM *vm,
                               const AsiGraphV2Node *node,
                               int B,
                               const float *x_in,
                               const float *norm_w,
                               float **outs)
{
    int n_mats = node->i_params[0];
    if (n_mats < 1 || n_mats > VM_MAX_MATVEC_MATS) return -1;

    int cols = (int)vm->cart->tensors[node->weight_idx[0]].shape[0];
    if (vm_ensure_quant_scratch(vm, B, cols) != 0) return -1;

    int bpr = (cols + QK_K - 1) / QK_K;
    int n_blk64 = (cols + Q4_REPACK_GROUP_SIZE - 1) / Q4_REPACK_GROUP_SIZE;

    int need_q8k = 0;
    int need_q8_64 = 0;
    int need_q8_32x2 = 0;
    int need_f32 = 0;

    VmMatvecCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.n_mats = n_mats;
    ctx.cols = cols;
    ctx.bpr = bpr;
    ctx.n_blk64 = n_blk64;
    ctx.B = B;

    int max_rows = 0;
    for (int m = 0; m < n_mats; ++m) {
        int32_t widx = node->weight_idx[m];
        if (widx < 0 || (uint32_t)widx >= vm->cart->n_tensors) return -1;
        const AsiV2TensorEntry *t = &vm->cart->tensors[widx];
        ctx.w[m] = vm_get_weight(vm, widx);
        if (!ctx.w[m]) return -1;
        ctx.out[m] = outs[m];
        ctx.rows[m] = (int)t->shape[1];
        if (ctx.rows[m] > max_rows) max_rows = ctx.rows[m];
        ctx.quant_type[m] = t->quant_type;
        ctx.is_repacked[m] = (t->layout_flags & ASI_TENSOR_LAYOUT_AVX2_REPACK) ? 1 : 0;
        ctx.is_col_major[m] = (t->layout_flags & ASI_TENSOR_LAYOUT_COL_MAJOR) ? 1 : 0;
        ctx.row_bytes[m] = lila_quant_row_bytes(cols, t->quant_type, ctx.is_repacked[m]);
        atomic_init(&ctx.next_row[m], 0);

        const char *fp32_env = getenv("ASI_PASS2_FP32_DOT");
        int force_fp32 = (fp32_env && fp32_env[0] == '1');
        if (force_fp32) {
            need_f32 = 1;
        } else if (ctx.quant_type[m] == ASI_QUANT_Q4_REPACK && !ctx.is_col_major[m]) {
            need_q8_64 = 1;
        } else if ((ctx.quant_type[m] == 2u || ctx.quant_type[m] == ASI_QUANT_ID_Q4_0X2) && !ctx.is_col_major[m]) {
            need_q8_32x2 = 1;
        } else if (ctx.quant_type[m] == ASI_QUANT_Q4_REPACK && ctx.is_col_major[m]) {
            need_f32 = 1;
        } else if ((ctx.quant_type[m] == 12 || ctx.quant_type[m] == 14) && !ctx.is_repacked[m]) {
            need_q8k = 1;
        } else {
            need_f32 = 1;
        }
    }

    int use_fused_norm = ((node->flags & ASI_NODE_F_FUSED_RMSNORM) != 0u && norm_w != NULL);
    float eps = node->f_params[0] > 0.0f ? node->f_params[0] : 1e-6f;
    const float *x_src = x_in;
    if (use_fused_norm && need_f32) {
        for (int t = 0; t < B; ++t) {
            vm_rmsnorm(vm->x_norm_buf + (size_t)t * (size_t)cols,
                       x_in + (size_t)t * (size_t)cols, norm_w, (uint32_t)cols, eps);
        }
        x_src = vm->x_norm_buf;
    }

    for (int t = 0; t < B; ++t) {
        const float *xt = x_in + (size_t)t * (size_t)cols;
        if (need_q8k) {
            if (use_fused_norm) {
                lila_rmsnorm_quantize_q8k(vm->qx_k + (size_t)t * (size_t)bpr, xt, norm_w, cols, eps);
            } else {
                quantize_vec_q8k(vm->qx_k + (size_t)t * (size_t)bpr, xt, cols);
            }
        }
        if (need_q8_64) {
            if (use_fused_norm) {
                lila_rmsnorm_quantize_q8_64(vm->qx_64 + (size_t)t * (size_t)n_blk64, xt, norm_w, cols, eps);
            } else {
                quantize_vec_q8_64(vm->qx_64 + (size_t)t * (size_t)n_blk64, xt, cols);
            }
        }
        if (need_q8_32x2) {
            LilaQ8_32x2Block *qx32 = (LilaQ8_32x2Block *)vm->qx_64 + (size_t)t * (size_t)n_blk64;
            if (use_fused_norm) {
                lila_rmsnorm_quantize_q8_32x2(qx32, xt, norm_w, cols, eps);
            } else {
                quantize_vec_q8_32x2(qx32, xt, cols);
            }
        }
    }

    ctx.qx_k = vm->qx_k;
    ctx.qx_64 = vm->qx_64;
    ctx.x_f32 = x_src;

    if (vm->pool && vm->pool->n_threads > 1 && max_rows >= 64) {
        asi_pool_run(vm->pool, vm_matvec_worker, &ctx);
    } else {
        vm_matvec_worker(0, 1, &ctx);
    }

    if ((node->flags & ASI_NODE_F_SILU_MUL) && n_mats >= 2) {
        int rows0 = ctx.rows[0];
        for (int t = 0; t < B; ++t) {
            float *o0 = outs[0] + (size_t)t * (size_t)rows0;
            const float *o1 = outs[1] + (size_t)t * (size_t)rows0;
            vm_silu_mul_vec(o0, o0, o1, (uint32_t)rows0);
        }
    }
    return 0;
}

/* --- Auto-construct ASIG0002 purely from tensor table (zero model-brand branches) --- */

static int32_t find_tensor_idx(const AsiV2Cartridge *cart, const char *name)
{
    for (uint32_t i = 0; i < cart->n_tensors; ++i) {
        if (strcmp(cart->tensors[i].name, name) == 0) return (int32_t)i;
    }
    return -1;
}

static AsiGraphV2Node make_empty_node(uint32_t op)
{
    AsiGraphV2Node n;
    memset(&n, 0, sizeof(n));
    n.op_code = op;
    for (int k = 0; k < 4; ++k) {
        n.in_slots[k] = -1;
        n.out_slots[k] = -1;
        n.weight_idx[k] = -1;
    }
    return n;
}

static int vm_autoconstruct_graph(AsiGraphVM *vm)
{
    const AsiV2Cartridge *cart = vm->cart;
    const AsiV2ModelConfig *c = &cart->config;

    enum {
        SLOT_TOK = 0, SLOT_X = 1, SLOT_NORM = 2,
        SLOT_Q = 3, SLOT_K = 4, SLOT_V = 5, SLOT_BETA = 6,
        SLOT_ATTN_OUT = 7, SLOT_PROJ_OUT = 8,
        SLOT_FFN_GATE = 9, SLOT_FFN_UP = 10,
        SLOT_ROUTER_IDS = 11, SLOT_ROUTER_W = 12,
        SLOT_LOGITS = 13, N_SLOTS = 14
    };

    uint32_t cap = c->n_layers * 12u + 8u;
    AsiGraphV2Node *nodes = (AsiGraphV2Node *)calloc(cap, sizeof(AsiGraphV2Node));
    if (!nodes) return -1;
    uint32_t nn = 0;

    float eps = c->rms_norm_eps > 0.0f ? c->rms_norm_eps : 1e-6f;
    uint32_t H = c->hidden_size;

    int32_t w_emb = find_tensor_idx(cart, "token_embd.weight");
    if (w_emb >= 0) {
        AsiGraphV2Node n = make_empty_node(ASI_V2_OP_EMBED_LOOKUP);
        n.in_slots[0] = SLOT_TOK;
        n.out_slots[0] = SLOT_X;
        n.weight_idx[0] = w_emb;
        n.f_params[0] = c->embed_scale;
        nodes[nn++] = n;
    }

    char name[128];
    for (uint32_t i = 0; i < c->n_layers; ++i) {
        snprintf(name, sizeof(name), "blk.%u.attn_norm.weight", i);
        int32_t w_anorm = find_tensor_idx(cart, name);

        snprintf(name, sizeof(name), "blk.%u.ssm_conv1d.weight", i);
        int32_t w_conv = find_tensor_idx(cart, name);
        snprintf(name, sizeof(name), "blk.%u.ssm_a", i);
        int32_t w_a = find_tensor_idx(cart, name);

        if (w_conv >= 0 && w_a >= 0) {
            snprintf(name, sizeof(name), "blk.%u.attn_qkv.weight", i);
            int32_t w_qkv = find_tensor_idx(cart, name);
            snprintf(name, sizeof(name), "blk.%u.attn_gate.weight", i);
            int32_t w_gate = find_tensor_idx(cart, name);
            snprintf(name, sizeof(name), "blk.%u.ssm_alpha.weight", i);
            int32_t w_alpha = find_tensor_idx(cart, name);
            snprintf(name, sizeof(name), "blk.%u.ssm_beta.weight", i);
            int32_t w_beta = find_tensor_idx(cart, name);
            snprintf(name, sizeof(name), "blk.%u.ssm_dt.bias", i);
            int32_t w_dt = find_tensor_idx(cart, name);
            snprintf(name, sizeof(name), "blk.%u.ssm_norm.weight", i);
            int32_t w_snorm = find_tensor_idx(cart, name);
            snprintf(name, sizeof(name), "blk.%u.ssm_out.weight", i);
            int32_t w_sout = find_tensor_idx(cart, name);

            int32_t in_s = SLOT_X;
            if (w_anorm >= 0) {
                AsiGraphV2Node rn = make_empty_node(ASI_V2_OP_RMSNORM);
                rn.in_slots[0] = SLOT_X;
                rn.out_slots[0] = SLOT_NORM;
                rn.weight_idx[0] = w_anorm;
                rn.f_params[0] = eps;
                nodes[nn++] = rn;
                in_s = SLOT_NORM;
            }
            {
                AsiGraphV2Node mv = make_empty_node(ASI_V2_OP_MATVEC_FUSED);
                mv.in_slots[0] = in_s;
                mv.out_slots[0] = SLOT_Q;
                mv.out_slots[1] = SLOT_K;
                mv.out_slots[2] = SLOT_V;
                mv.out_slots[3] = SLOT_BETA;
                mv.weight_idx[0] = w_qkv;
                mv.weight_idx[1] = w_gate;
                mv.weight_idx[2] = w_alpha;
                mv.weight_idx[3] = w_beta;
                mv.i_params[0] = 4;
                nodes[nn++] = mv;
            }
            uint32_t qkv_dim = (uint32_t)cart->tensors[w_conv].shape[1];
            uint32_t k_conv = c->ssm_conv_kernel > 0 ? c->ssm_conv_kernel : (uint32_t)cart->tensors[w_conv].shape[0];
            {
                AsiGraphV2Node cv = make_empty_node(ASI_V2_OP_CONV1D_STATE);
                cv.in_slots[0] = SLOT_Q;
                cv.out_slots[0] = SLOT_Q;
                cv.weight_idx[0] = w_conv;
                cv.i_params[0] = (int32_t)i;
                cv.i_params[1] = (int32_t)qkv_dim;
                cv.i_params[2] = (int32_t)k_conv;
                nodes[nn++] = cv;
            }
            uint32_t ssm_groups = c->ssm_group_count;
            uint32_t ssm_state = c->ssm_state_size;
            uint32_t ssm_inner = c->ssm_inner_size;
            uint32_t v_dim = (ssm_groups > 0) ? (ssm_inner / ssm_groups) : 0u;
            {
                AsiGraphV2Node dn = make_empty_node(ASI_V2_OP_DELTANET_STEP);
                dn.in_slots[0] = SLOT_Q;
                dn.in_slots[1] = SLOT_K;
                dn.in_slots[2] = SLOT_V;
                dn.in_slots[3] = SLOT_BETA;
                dn.out_slots[0] = SLOT_ATTN_OUT;
                dn.weight_idx[0] = w_a;
                dn.weight_idx[1] = w_dt;
                dn.weight_idx[2] = w_snorm;
                dn.i_params[0] = (int32_t)i;
                dn.i_params[1] = (int32_t)ssm_groups;
                dn.i_params[2] = (int32_t)ssm_state;
                dn.i_params[3] = (int32_t)v_dim;
                dn.i_params[4] = (int32_t)ssm_inner;
                dn.i_params[5] = (int32_t)qkv_dim;
                dn.f_params[0] = eps;
                nodes[nn++] = dn;
            }
            if (w_sout >= 0) {
                AsiGraphV2Node mo = make_empty_node(ASI_V2_OP_MATVEC_FUSED);
                mo.in_slots[0] = SLOT_ATTN_OUT;
                mo.out_slots[0] = SLOT_PROJ_OUT;
                mo.weight_idx[0] = w_sout;
                mo.i_params[0] = 1;
                nodes[nn++] = mo;

                AsiGraphV2Node ar = make_empty_node(ASI_V2_OP_ADD_RESIDUAL);
                ar.in_slots[0] = SLOT_X;
                ar.in_slots[1] = SLOT_PROJ_OUT;
                ar.out_slots[0] = SLOT_X;
                ar.i_params[0] = (int32_t)H;
                nodes[nn++] = ar;
            }
        } else {
            snprintf(name, sizeof(name), "blk.%u.attn_q.weight", i);
            int32_t w_q = find_tensor_idx(cart, name);
            snprintf(name, sizeof(name), "blk.%u.attn_k.weight", i);
            int32_t w_k = find_tensor_idx(cart, name);
            snprintf(name, sizeof(name), "blk.%u.attn_v.weight", i);
            int32_t w_v = find_tensor_idx(cart, name);
            snprintf(name, sizeof(name), "blk.%u.attn_output.weight", i);
            int32_t w_o = find_tensor_idx(cart, name);
            if (w_q >= 0 && w_k >= 0 && w_v >= 0) {
                AsiGraphV2Node mv = make_empty_node(ASI_V2_OP_MATVEC_FUSED);
                mv.flags = (w_anorm >= 0) ? ASI_NODE_F_FUSED_RMSNORM : 0u;
                mv.in_slots[0] = SLOT_X;
                mv.out_slots[0] = SLOT_Q;
                mv.out_slots[1] = SLOT_K;
                mv.out_slots[2] = SLOT_V;
                mv.weight_idx[0] = w_q;
                mv.weight_idx[1] = w_k;
                mv.weight_idx[2] = w_v;
                mv.weight_idx[3] = w_anorm;
                mv.i_params[0] = 3;
                mv.f_params[0] = eps;
                nodes[nn++] = mv;

                snprintf(name, sizeof(name), "blk.%u.attn_q_norm.weight", i);
                int32_t w_qn = find_tensor_idx(cart, name);
                snprintf(name, sizeof(name), "blk.%u.attn_k_norm.weight", i);
                int32_t w_kn = find_tensor_idx(cart, name);
                if (w_qn >= 0 && w_kn >= 0) {
                    AsiGraphV2Node qkn = make_empty_node(ASI_V2_OP_QK_NORM);
                    qkn.in_slots[0] = SLOT_Q;
                    qkn.in_slots[1] = SLOT_K;
                    qkn.out_slots[0] = SLOT_Q;
                    qkn.out_slots[1] = SLOT_K;
                    qkn.weight_idx[0] = w_qn;
                    qkn.weight_idx[1] = w_kn;
                    qkn.i_params[0] = (int32_t)c->n_heads;
                    qkn.i_params[1] = (int32_t)c->n_kv_heads;
                    qkn.i_params[2] = (int32_t)c->head_dim;
                    qkn.f_params[0] = eps;
                    nodes[nn++] = qkn;
                }
                {
                    AsiGraphV2Node rp = make_empty_node(ASI_V2_OP_ROPE_1D);
                    rp.in_slots[0] = SLOT_Q;
                    rp.in_slots[1] = SLOT_K;
                    rp.out_slots[0] = SLOT_Q;
                    rp.out_slots[1] = SLOT_K;
                    rp.i_params[0] = (int32_t)c->n_heads;
                    rp.i_params[1] = (int32_t)c->n_kv_heads;
                    rp.i_params[2] = (int32_t)c->head_dim;
                    rp.i_params[3] = (int32_t)c->rope_dim;
                    rp.f_params[0] = c->rope_theta;
                    nodes[nn++] = rp;
                }
                {
                    AsiGraphV2Node gqa = make_empty_node(ASI_V2_OP_KV_GQA_ATTN);
                    gqa.in_slots[0] = SLOT_Q;
                    gqa.in_slots[1] = SLOT_K;
                    gqa.in_slots[2] = SLOT_V;
                    gqa.out_slots[0] = SLOT_ATTN_OUT;
                    gqa.i_params[0] = (int32_t)i;
                    gqa.i_params[1] = (int32_t)c->n_heads;
                    gqa.i_params[2] = (int32_t)c->n_kv_heads;
                    gqa.i_params[3] = (int32_t)c->head_dim;
                    nodes[nn++] = gqa;
                }
                if (w_o >= 0) {
                    AsiGraphV2Node mo = make_empty_node(ASI_V2_OP_MATVEC_FUSED);
                    mo.in_slots[0] = SLOT_ATTN_OUT;
                    mo.out_slots[0] = SLOT_PROJ_OUT;
                    mo.weight_idx[0] = w_o;
                    mo.i_params[0] = 1;
                    nodes[nn++] = mo;

                    AsiGraphV2Node ar = make_empty_node(ASI_V2_OP_ADD_RESIDUAL);
                    ar.in_slots[0] = SLOT_X;
                    ar.in_slots[1] = SLOT_PROJ_OUT;
                    ar.out_slots[0] = SLOT_X;
                    ar.i_params[0] = (int32_t)H;
                    nodes[nn++] = ar;
                }
            }
        }

        snprintf(name, sizeof(name), "blk.%u.post_attention_norm.weight", i);
        int32_t w_fnorm = find_tensor_idx(cart, name);
        if (w_fnorm < 0) {
            snprintf(name, sizeof(name), "blk.%u.ffn_norm.weight", i);
            w_fnorm = find_tensor_idx(cart, name);
        }
        snprintf(name, sizeof(name), "blk.%u.ffn_gate_inp.weight", i);
        int32_t w_router = find_tensor_idx(cart, name);
        if (w_router >= 0) {
            int32_t in_s = SLOT_X;
            if (w_fnorm >= 0) {
                AsiGraphV2Node rn = make_empty_node(ASI_V2_OP_RMSNORM);
                rn.in_slots[0] = SLOT_X;
                rn.out_slots[0] = SLOT_NORM;
                rn.weight_idx[0] = w_fnorm;
                rn.f_params[0] = eps;
                nodes[nn++] = rn;
                in_s = SLOT_NORM;
            }
            uint32_t n_exp = (uint32_t)cart->tensors[w_router].shape[1];
            AsiGraphV2Node rt = make_empty_node(ASI_V2_OP_TOPK_ROUTER);
            rt.in_slots[0] = in_s;
            rt.out_slots[0] = SLOT_ROUTER_IDS;
            rt.out_slots[1] = SLOT_ROUTER_W;
            rt.weight_idx[0] = w_router;
            rt.i_params[0] = (int32_t)n_exp;
            rt.i_params[1] = 2;
            nodes[nn++] = rt;

            AsiGraphV2Node md = make_empty_node(ASI_V2_OP_MOE_DISPATCH);
            md.in_slots[0] = in_s;
            md.in_slots[1] = SLOT_ROUTER_IDS;
            md.in_slots[2] = SLOT_ROUTER_W;
            md.out_slots[0] = SLOT_PROJ_OUT;
            snprintf(name, sizeof(name), "blk.%u.ffn_gate_exps.weight", i);
            md.weight_idx[0] = find_tensor_idx(cart, name);
            snprintf(name, sizeof(name), "blk.%u.ffn_up_exps.weight", i);
            md.weight_idx[1] = find_tensor_idx(cart, name);
            snprintf(name, sizeof(name), "blk.%u.ffn_down_exps.weight", i);
            md.weight_idx[2] = find_tensor_idx(cart, name);
            md.i_params[0] = (int32_t)n_exp;
            md.i_params[1] = 2;
            md.i_params[2] = (int32_t)H;
            md.i_params[3] = (int32_t)c->intermediate_size;
            nodes[nn++] = md;

            AsiGraphV2Node ar = make_empty_node(ASI_V2_OP_ADD_RESIDUAL);
            ar.in_slots[0] = SLOT_X;
            ar.in_slots[1] = SLOT_PROJ_OUT;
            ar.out_slots[0] = SLOT_X;
            ar.i_params[0] = (int32_t)H;
            nodes[nn++] = ar;
        } else {
            snprintf(name, sizeof(name), "blk.%u.ffn_gate.weight", i);
            int32_t w_fg = find_tensor_idx(cart, name);
            snprintf(name, sizeof(name), "blk.%u.ffn_up.weight", i);
            int32_t w_fu = find_tensor_idx(cart, name);
            snprintf(name, sizeof(name), "blk.%u.ffn_down.weight", i);
            int32_t w_fd = find_tensor_idx(cart, name);
            if (w_fg >= 0 && w_fu >= 0 && w_fd >= 0) {
                AsiGraphV2Node gu = make_empty_node(ASI_V2_OP_MATVEC_FUSED);
                gu.flags = ASI_NODE_F_SILU_MUL | ((w_fnorm >= 0) ? ASI_NODE_F_FUSED_RMSNORM : 0u);
                gu.in_slots[0] = SLOT_X;
                gu.out_slots[0] = SLOT_FFN_GATE;
                gu.out_slots[1] = SLOT_FFN_UP;
                gu.weight_idx[0] = w_fg;
                gu.weight_idx[1] = w_fu;
                gu.weight_idx[3] = w_fnorm;
                gu.i_params[0] = 2;
                gu.f_params[0] = eps;
                nodes[nn++] = gu;

                AsiGraphV2Node dn = make_empty_node(ASI_V2_OP_MATVEC_FUSED);
                dn.in_slots[0] = SLOT_FFN_GATE;
                dn.out_slots[0] = SLOT_PROJ_OUT;
                dn.weight_idx[0] = w_fd;
                dn.i_params[0] = 1;
                nodes[nn++] = dn;

                AsiGraphV2Node ar = make_empty_node(ASI_V2_OP_ADD_RESIDUAL);
                ar.in_slots[0] = SLOT_X;
                ar.in_slots[1] = SLOT_PROJ_OUT;
                ar.out_slots[0] = SLOT_X;
                ar.i_params[0] = (int32_t)H;
                nodes[nn++] = ar;
            }
        }
    }

    int32_t w_onorm = find_tensor_idx(cart, "output_norm.weight");
    if (w_onorm >= 0) {
        AsiGraphV2Node rn = make_empty_node(ASI_V2_OP_RMSNORM);
        rn.in_slots[0] = SLOT_X;
        rn.out_slots[0] = SLOT_NORM;
        rn.weight_idx[0] = w_onorm;
        rn.f_params[0] = eps;
        nodes[nn++] = rn;
    }
    int32_t w_lm = find_tensor_idx(cart, "output.weight");
    if (w_lm < 0) w_lm = find_tensor_idx(cart, "token_embd.weight");
    if (w_lm >= 0) {
        AsiGraphV2Node lm = make_empty_node(ASI_V2_OP_SIEVE_LM_HEAD);
        lm.in_slots[0] = (w_onorm >= 0) ? SLOT_NORM : SLOT_X;
        lm.out_slots[0] = SLOT_LOGITS;
        lm.weight_idx[0] = w_lm;
        lm.i_params[0] = (int32_t)c->vocab_size;
        lm.i_params[1] = (int32_t)H;
        nodes[nn++] = lm;
    }

    memset(&vm->header, 0, sizeof(vm->header));
    memcpy(vm->header.magic, ASI_GRAPH_V2_MAGIC, 8);
    vm->header.format_version = ASI_GRAPH_V2_FORMAT_VERSION;
    vm->header.n_slots = N_SLOTS;
    vm->header.n_nodes = nn;
    vm->header.n_state_slots = c->n_layers;
    vm->header.input_slot = SLOT_TOK;
    vm->header.output_slot = SLOT_LOGITS;
    vm->header.min_kernel_abi = 2u;
    vm->nodes = nodes;
    vm->graph_from_section = 0;
    return 0;
}

static size_t vm_infer_slot_dim(const AsiGraphVM *vm, int32_t slot_idx)
{
    const AsiV2ModelConfig *c = &vm->cart->config;
    size_t max_dim = c->hidden_size;
    if (c->intermediate_size > max_dim) max_dim = c->intermediate_size;
    if (c->vocab_size > max_dim && slot_idx == (int32_t)vm->header.output_slot) {
        max_dim = c->vocab_size;
    }
    for (uint32_t i = 0; i < vm->header.n_nodes; ++i) {
        const AsiGraphV2Node *n = &vm->nodes[i];
        if (n->op_code == ASI_V2_OP_MATVEC_FUSED) {
            int nm = n->i_params[0];
            for (int m = 0; m < nm && m < VM_MAX_MATVEC_MATS; ++m) {
                if (n->out_slots[m] == slot_idx && n->weight_idx[m] >= 0 &&
                    (uint32_t)n->weight_idx[m] < vm->cart->n_tensors) {
                    size_t r = (size_t)vm->cart->tensors[n->weight_idx[m]].shape[1];
                    if (r > max_dim) max_dim = r;
                }
            }
        } else if (n->op_code == ASI_V2_OP_SIEVE_LM_HEAD && n->out_slots[0] == slot_idx) {
            size_t v = (size_t)n->i_params[0];
            if (v > max_dim) max_dim = v;
        } else if (n->op_code == ASI_V2_OP_TOPK_ROUTER &&
                   (n->out_slots[0] == slot_idx || n->out_slots[1] == slot_idx)) {
            size_t k = (size_t)(n->i_params[1] > 0 ? n->i_params[1] : 2);
            if (k > max_dim) max_dim = k;
        } else if (n->op_code == ASI_V2_OP_DELTANET_STEP && n->out_slots[0] == slot_idx) {
            size_t inner = (size_t)n->i_params[4];
            if (inner > max_dim) max_dim = inner;
        } else if (n->op_code == ASI_V2_OP_KV_GQA_ATTN && n->out_slots[0] == slot_idx) {
            size_t ad = (size_t)n->i_params[1] * (size_t)n->i_params[3];
            if (ad > max_dim) max_dim = ad;
        }
    }
    return max_dim;
}

AsiGraphVM *asi_graph_vm_create(const AsiV2Cartridge *cart,
                                uint32_t max_ctx,
                                uint32_t max_batch,
                                uint32_t n_threads,
                                const AsiVmWeightProvider *provider,
                                char *err_buf,
                                size_t err_cap)
{
    if (!cart) return NULL;
    if (max_ctx == 0) max_ctx = 2048u;
    if (max_batch == 0) max_batch = 1u;

    AsiGraphVM *vm = (AsiGraphVM *)calloc(1, sizeof(AsiGraphVM));
    if (!vm) return NULL;
    vm->cart = cart;
    vm->max_ctx = max_ctx;
    vm->max_batch = max_batch;
    if (provider) {
        vm->provider = *provider;
        vm->has_provider = 1;
    }

    if (n_threads == 0) {
        int procs = asi_num_procs();
        n_threads = (procs > 2) ? (uint32_t)(procs / 2) : (uint32_t)procs;
        if (n_threads == 0) n_threads = 1;
    }
    vm->n_threads = n_threads;
    vm->pool = asi_pool_create((int)n_threads);

    /* Load ASIG0002 from ASI_SEC_GRAPH if present */
    const AsiV2SectionEntry *gsec = asi_v2_find_section(cart, ASI_SEC_GRAPH);
    if (gsec && gsec->size >= sizeof(AsiGraphV2Header) && cart->base) {
        const uint8_t *gp = cart->base + gsec->offset;
        memcpy(&vm->header, gp, sizeof(AsiGraphV2Header));
        if (memcmp(vm->header.magic, ASI_GRAPH_V2_MAGIC, 8) != 0 ||
            vm->header.format_version != ASI_GRAPH_V2_FORMAT_VERSION ||
            vm->header.n_nodes == 0 || vm->header.n_slots == 0 ||
            gsec->size < sizeof(AsiGraphV2Header) + (size_t)vm->header.n_nodes * sizeof(AsiGraphV2Node)) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "invalid ASIG0002 header/size");
            asi_graph_vm_free(vm);
            return NULL;
        }
        vm->nodes = (AsiGraphV2Node *)malloc((size_t)vm->header.n_nodes * sizeof(AsiGraphV2Node));
        if (!vm->nodes) { asi_graph_vm_free(vm); return NULL; }
        memcpy(vm->nodes, gp + sizeof(AsiGraphV2Header),
               (size_t)vm->header.n_nodes * sizeof(AsiGraphV2Node));
        vm->graph_from_section = 1;
    } else {
        if (vm_autoconstruct_graph(vm) != 0) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "failed to auto-construct ASIG0002 graph");
            asi_graph_vm_free(vm);
            return NULL;
        }
    }

    /* Validate all node opcodes, slots, and weights */
    for (uint32_t i = 0; i < vm->header.n_nodes; ++i) {
        const AsiGraphV2Node *n = &vm->nodes[i];
        if (n->op_code >= ASI_V2_OP_MAX_SUPPORTED) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "unsupported opcode %u at node %u", n->op_code, i);
            asi_graph_vm_free(vm);
            return NULL;
        }
        for (int k = 0; k < 4; ++k) {
            if (n->in_slots[k] >= (int32_t)vm->header.n_slots ||
                n->out_slots[k] >= (int32_t)vm->header.n_slots) {
                if (err_buf && err_cap) snprintf(err_buf, err_cap, "slot out of range at node %u", i);
                asi_graph_vm_free(vm);
                return NULL;
            }
            if (n->weight_idx[k] >= (int32_t)cart->n_tensors) {
                if (err_buf && err_cap) snprintf(err_buf, err_cap, "weight_idx out of range at node %u", i);
                asi_graph_vm_free(vm);
                return NULL;
            }
        }
    }

    /* Allocate activation slots */
    vm->slots = (float **)calloc(vm->header.n_slots, sizeof(float *));
    vm->slot_caps = (size_t *)calloc(vm->header.n_slots, sizeof(size_t));
    if (!vm->slots || !vm->slot_caps) { asi_graph_vm_free(vm); return NULL; }
    for (uint32_t s = 0; s < vm->header.n_slots; ++s) {
        size_t dim = vm_infer_slot_dim(vm, (int32_t)s);
        if (dim < 64) dim = 64;
        vm->slot_caps[s] = dim;
        vm->slots[s] = (float *)vm_aligned_alloc(32, dim * max_batch * sizeof(float));
        if (!vm->slots[s]) { asi_graph_vm_free(vm); return NULL; }
    }

    /* Allocate recurrent / KV states purely from graph nodes */
    uint32_t ns = vm->header.n_state_slots > 0 ? vm->header.n_state_slots : cart->config.n_layers;
    if (ns > 0) {
        vm->dn_states = (VmDeltaNetState *)calloc(ns, sizeof(VmDeltaNetState));
        vm->kv_states = (VmKvState *)calloc(ns, sizeof(VmKvState));
        if (!vm->dn_states || !vm->kv_states) { asi_graph_vm_free(vm); return NULL; }
    }

    for (uint32_t i = 0; i < vm->header.n_nodes; ++i) {
        const AsiGraphV2Node *n = &vm->nodes[i];
        if (n->op_code == ASI_V2_OP_CONV1D_STATE) {
            uint32_t si = (uint32_t)n->i_params[0];
            uint32_t qkv_dim = (uint32_t)n->i_params[1];
            uint32_t k_conv = (uint32_t)n->i_params[2];
            uint32_t hist = (k_conv > 1) ? (k_conv - 1u) : 0u;
            if (si < ns && hist > 0 && !vm->dn_states[si].conv_state) {
                vm->dn_states[si].conv_hist = hist;
                vm->dn_states[si].qkv_dim = qkv_dim;
                vm->dn_states[si].conv_state = (float *)vm_aligned_alloc(32, (size_t)hist * qkv_dim * sizeof(float));
            }
        } else if (n->op_code == ASI_V2_OP_DELTANET_STEP) {
            uint32_t si = (uint32_t)n->i_params[0];
            uint32_t nh = (uint32_t)n->i_params[1];
            uint32_t kd = (uint32_t)n->i_params[2];
            uint32_t vd = (uint32_t)n->i_params[3];
            if (si < ns && !vm->dn_states[si].ssm_state) {
                vm->dn_states[si].ssm_elems = nh * vd * kd;
                vm->dn_states[si].ssm_state = (float *)vm_aligned_alloc(32, (size_t)nh * vd * kd * sizeof(float));
            }
        } else if (n->op_code == ASI_V2_OP_KV_GQA_ATTN) {
            uint32_t si = (uint32_t)n->i_params[0];
            uint32_t n_kv = (uint32_t)n->i_params[2];
            uint32_t hd = (uint32_t)n->i_params[3];
            uint32_t kv_dim = n_kv * hd;
            if (si < ns && !vm->kv_states[si].k_cache) {
                vm->kv_states[si].kv_dim = kv_dim;
                vm->kv_states[si].k_cache = (uint16_t *)vm_aligned_alloc(32, (size_t)max_ctx * kv_dim * sizeof(uint16_t));
                vm->kv_states[si].v_cache = (uint16_t *)vm_aligned_alloc(32, (size_t)max_ctx * kv_dim * sizeof(uint16_t));
            }
        } else if (n->op_code == ASI_V2_OP_ROPE_1D && !vm->rope_inv_freq) {
            uint32_t rdim = (uint32_t)n->i_params[3];
            float theta = n->f_params[0] > 0.0f ? n->f_params[0] : 10000.0f;
            if (rdim >= 2) {
                uint32_t half = rdim / 2u;
                vm->rope_inv_dim = rdim;
                vm->rope_inv_freq = (float *)malloc((size_t)half * sizeof(float));
                if (vm->rope_inv_freq) {
                    for (uint32_t k = 0; k < half; ++k) {
                        vm->rope_inv_freq[k] = 1.0f / powf(theta, (float)(2u * k) / (float)rdim);
                    }
                }
            }
        }
    }

    return vm;
}

void asi_graph_vm_free(AsiGraphVM *vm)
{
    if (!vm) return;
    if (vm->sieve_ws) lila_lhc_workspace_free(vm->sieve_ws);
    if (vm->sieve_idx) lila_lhc_free(vm->sieve_idx);
    if (vm->slots) {
        for (uint32_t s = 0; s < vm->header.n_slots; ++s) free(vm->slots[s]);
        free(vm->slots);
    }
    free(vm->slot_caps);
    uint32_t ns = vm->header.n_state_slots > 0 ? vm->header.n_state_slots : vm->cart->config.n_layers;
    if (vm->dn_states) {
        for (uint32_t i = 0; i < ns; ++i) {
            free(vm->dn_states[i].conv_state);
            free(vm->dn_states[i].ssm_state);
        }
        free(vm->dn_states);
    }
    if (vm->kv_states) {
        for (uint32_t i = 0; i < ns; ++i) {
            free(vm->kv_states[i].k_cache);
            free(vm->kv_states[i].v_cache);
        }
        free(vm->kv_states);
    }
    free(vm->rope_inv_freq);
    free(vm->qx_k);
    lila_q8_64_free(vm->qx_64);
    free(vm->x_norm_buf);
    free(vm->moe_gate);
    free(vm->moe_up);
    free(vm->moe_out);
    free(vm->attn_scores_buf);
    free(vm->nodes);
    if (vm->pool) asi_pool_destroy(vm->pool);
    free(vm);
}

void asi_graph_vm_reset(AsiGraphVM *vm)
{
    if (!vm) return;
    uint32_t ns = vm->header.n_state_slots > 0 ? vm->header.n_state_slots : vm->cart->config.n_layers;
    for (uint32_t i = 0; i < ns; ++i) {
        if (vm->dn_states && vm->dn_states[i].conv_state) {
            memset(vm->dn_states[i].conv_state, 0,
                   (size_t)vm->dn_states[i].conv_hist * vm->dn_states[i].qkv_dim * sizeof(float));
        }
        if (vm->dn_states && vm->dn_states[i].ssm_state) {
            memset(vm->dn_states[i].ssm_state, 0,
                   (size_t)vm->dn_states[i].ssm_elems * sizeof(float));
        }
    }
}

const AsiGraphV2Header *asi_graph_vm_header(const AsiGraphVM *vm) { return vm ? &vm->header : NULL; }
const AsiGraphV2Node   *asi_graph_vm_nodes(const AsiGraphVM *vm)  { return vm ? vm->nodes : NULL; }

void asi_graph_vm_get_stats(const AsiGraphVM *vm, AsiGraphVmStats *out)
{
    if (!vm || !out) return;
    out->n_nodes = vm->header.n_nodes;
    out->n_slots = vm->header.n_slots;
    out->n_state_slots = vm->header.n_state_slots;
    out->graph_from_section = vm->graph_from_section;
    out->eval_tokens = vm->eval_tokens;
    out->last_token_ms = vm->last_token_ms;
}

int asi_graph_vm_enable_sieve(AsiGraphVM *vm, LilaLhcMode mode, uint32_t top_k)
{
    if (!vm || mode == LILA_LHC_MODE_OFF) return 0;
    const AsiV2Cartridge *cart = vm->cart;
    const AsiV2ModelConfig *c = &cart->config;
    if (c->hidden_size == 0u || (c->hidden_size % 64u) != 0u || c->vocab_size == 0u) return -1;

    int32_t lm_idx = -1;
    int32_t onorm_idx = -1;
    for (uint32_t i = 0; i < vm->header.n_nodes; ++i) {
        if (vm->nodes[i].op_code == ASI_V2_OP_SIEVE_LM_HEAD) {
            lm_idx = vm->nodes[i].weight_idx[0];
        } else if (vm->nodes[i].op_code == ASI_V2_OP_RMSNORM) {
            onorm_idx = vm->nodes[i].weight_idx[0];
        }
    }
    if (lm_idx < 0) return -1;
    const AsiV2TensorEntry *lm_head = &cart->tensors[lm_idx];
    if (lm_head->quant_type != 14u && lm_head->quant_type != 12u && lm_head->quant_type != 102u) return -1;
    int lm_repacked = (lm_head->layout_flags & ASI_TENSOR_LAYOUT_AVX2_REPACK) ? 1 : 0;

    if (vm->sieve_ws) { lila_lhc_workspace_free(vm->sieve_ws); vm->sieve_ws = NULL; }
    if (vm->sieve_idx) { lila_lhc_free(vm->sieve_idx); vm->sieve_idx = NULL; }

    /* build pool directly via lila_lhc_build_q6k_pool */
    if (!vm->sieve_idx) {
        const uint8_t *w_lm = vm_get_weight(vm, lm_idx);
        const float *onorm_w = (onorm_idx >= 0) ? (const float *)vm_get_weight(vm, onorm_idx) : NULL;
        if (!w_lm) return -1;
        if (vm->pool) asi_pool_begin(vm->pool);
        vm->sieve_idx = (lm_head->quant_type == 14u)
            ? lila_lhc_build_q6k_pool(mode, w_lm, lm_repacked, c->vocab_size, onorm_w, vm_lhc_dispatch, vm->pool)
            : NULL;
        if (vm->pool) asi_pool_end(vm->pool);
    }
    if (!vm->sieve_idx) return -1;
    if (top_k > c->vocab_size) top_k = c->vocab_size;
    vm->sieve_ws = lila_lhc_workspace_create(c->vocab_size, top_k, vm->n_threads, vm->max_batch);
    if (!vm->sieve_ws) {
        lila_lhc_free(vm->sieve_idx);
        vm->sieve_idx = NULL;
        return -1;
    }
    vm->sieve_mode = mode;
    vm->sieve_k = top_k;
    return 0;
}

/* --- Opcode Execution --- */

typedef struct {
    float       *qkvb;
    float       *cs;
    const float *w;
    uint32_t     B;
    uint32_t     qkv_dim;
    uint32_t     k_conv;
    uint32_t     hist;
    int          branch_mode;
} VmConv1dCtx;

static void vm_conv1d_worker(int tid, int n_threads, void *vctx)
{
    const VmConv1dCtx *ctx = (const VmConv1dCtx *)vctx;
    uint32_t qkv_dim = ctx->qkv_dim;
    uint32_t k_conv = ctx->k_conv;
    uint32_t hist = ctx->hist;
    uint32_t ch0 = (uint32_t)(((uint64_t)qkv_dim * (uint64_t)tid) / (uint64_t)n_threads);
    uint32_t ch1 = (uint32_t)(((uint64_t)qkv_dim * (uint64_t)(tid + 1)) / (uint64_t)n_threads);

    if (!ctx->cs || hist == 0) {
        for (uint32_t t = 0; t < ctx->B; ++t) {
            float *qkv = ctx->qkvb + (size_t)t * qkv_dim;
            for (uint32_t ch = ch0; ch < ch1; ++ch) {
                qkv[ch] = vm_fast_silu(ctx->w[(size_t)ch * k_conv + (k_conv - 1u)] * qkv[ch]);
            }
        }
        return;
    }

    if (ctx->branch_mode) {
        for (uint32_t t = 0; t < ctx->B; ++t) {
            float *qkv = ctx->qkvb + (size_t)t * qkv_dim;
            for (uint32_t ch = ch0; ch < ch1; ++ch) {
                const float *wc = ctx->w + (size_t)ch * k_conv;
                float sum = wc[k_conv - 1u] * qkv[ch];
                for (uint32_t k = 0; k < hist; ++k) {
                    sum += wc[k] * ctx->cs[(size_t)k * qkv_dim + ch];
                }
                qkv[ch] = vm_fast_silu(sum);
            }
        }
    } else {
        for (uint32_t t = 0; t < ctx->B; ++t) {
            float *qkv = ctx->qkvb + (size_t)t * qkv_dim;
            for (uint32_t ch = ch0; ch < ch1; ++ch) {
                const float *wc = ctx->w + (size_t)ch * k_conv;
                float x = qkv[ch];
                float sum = wc[k_conv - 1u] * x;
                for (uint32_t k = 0; k < hist; ++k) {
                    sum += wc[k] * ctx->cs[(size_t)k * qkv_dim + ch];
                }
                for (uint32_t k = 0; k + 1 < hist; ++k) {
                    ctx->cs[(size_t)k * qkv_dim + ch] = ctx->cs[(size_t)(k + 1) * qkv_dim + ch];
                }
                ctx->cs[(size_t)(hist - 1u) * qkv_dim + ch] = x;
                qkv[ch] = vm_fast_silu(sum);
            }
        }
    }
}

static int vm_exec_conv1d(AsiGraphVM *vm, const AsiGraphV2Node *n, uint32_t B, int branch_mode)
{
    uint32_t si = (uint32_t)n->i_params[0];
    uint32_t qkv_dim = (uint32_t)n->i_params[1];
    uint32_t k_conv = (uint32_t)n->i_params[2];
    uint32_t hist = (k_conv > 1) ? (k_conv - 1u) : 0u;
    const float *w = (const float *)vm_get_weight(vm, n->weight_idx[0]);
    float *qkvb = vm->slots[n->out_slots[0]];
    if (!w || !qkvb) return -1;

    float *cs = (si < vm->header.n_state_slots) ? vm->dn_states[si].conv_state : NULL;
    VmConv1dCtx cctx = { qkvb, cs, w, B, qkv_dim, k_conv, hist, branch_mode };
    if (vm->pool && vm->pool->n_threads > 1) {
        asi_pool_run(vm->pool, vm_conv1d_worker, &cctx);
    } else {
        vm_conv1d_worker(0, 1, &cctx);
    }
    return 0;
}

typedef struct {
    float       *ssm_state;
    const float *qkvb;
    const float *zb;
    const float *ab;
    const float *bb;
    float       *aob;
    const float *ssm_a;
    const float *dt_bias;
    const float *ssm_norm_w;
    uint32_t     B;
    uint32_t     n_heads;
    uint32_t     n_qk_heads;
    uint32_t     k_dim;
    uint32_t     v_dim;
    uint32_t     inner;
    uint32_t     qkv_dim;
    float        q_scale;
    float        rms_eps;
    int          branch_mode;
    atomic_uint  next_h;
} VmDeltaNetCtx;

static void vm_deltanet_worker(int tid, int n_threads, void *vctx)
{
    (void)tid;
    VmDeltaNetCtx *ctx = (VmDeltaNetCtx *)vctx;
    uint32_t n_heads = ctx->n_heads;
    uint32_t k_dim = ctx->k_dim;
    uint32_t v_dim = ctx->v_dim;

    for (;;) {
        uint32_t h = (n_threads <= 1)
            ? (uint32_t)atomic_fetch_add_explicit(&ctx->next_h, 1u, memory_order_relaxed)
            : (uint32_t)atomic_fetch_add_explicit(&ctx->next_h, 1u, memory_order_relaxed);
        if (h >= n_heads) break;

        float *S = ctx->ssm_state + (size_t)h * v_dim * k_dim;
        float dt_bias_val = ctx->dt_bias ? ctx->dt_bias[h] : 0.0f;
        float ssm_a_val = ctx->ssm_a ? ctx->ssm_a[h] : -1.0f;

        uint32_t qk_total = ctx->n_qk_heads * k_dim;
        uint32_t qk_h = (ctx->n_qk_heads > 0) ? (h % ctx->n_qk_heads) : h;

        for (uint32_t t = 0; t < ctx->B; ++t) {
            const float *qkv = ctx->qkvb + (size_t)t * ctx->qkv_dim;
            const float *qh = qkv + (size_t)qk_h * k_dim;
            const float *kh = qkv + qk_total + (size_t)qk_h * k_dim;
            const float *vh = qkv + 2u * qk_total + (size_t)h * v_dim;
            float *oh = ctx->aob + (size_t)t * ctx->inner + (size_t)h * v_dim;
            const float *zh = ctx->zb + (size_t)t * ctx->inner + (size_t)h * v_dim;

            float qn[512], kn[512], out_v[1024];
            float q_ss = 0.0f, k_ss = 0.0f;
            for (uint32_t i = 0; i < k_dim; ++i) {
                q_ss += qh[i] * qh[i];
                k_ss += kh[i] * kh[i];
            }
            float q_inv = ctx->q_scale / sqrtf(q_ss + 1e-6f);
            float k_inv = 1.0f / sqrtf(k_ss + 1e-6f);
            for (uint32_t i = 0; i < k_dim; ++i) {
                qn[i] = qh[i] * q_inv;
                kn[i] = kh[i] * k_inv;
            }

            float dt = vm_fast_softplus(ctx->ab[(size_t)t * n_heads + h] + dt_bias_val);
            float g = expf(ssm_a_val * dt);
            float beta = vm_fast_sigmoid(ctx->bb[(size_t)t * n_heads + h]);

            for (uint32_t j = 0; j < v_dim; ++j) {
                const float *Sj_ro = S + (size_t)j * k_dim;
                float *Sj = S + (size_t)j * k_dim;
                if (ctx->branch_mode) {
                    float pred = 0.0f, outv = 0.0f, kq = 0.0f;
#if defined(__AVX2__)
                    __m256 vpred = _mm256_setzero_ps();
                    __m256 vout = _mm256_setzero_ps();
                    __m256 vkq = _mm256_setzero_ps();
                    uint32_t i = 0;
                    for (; i + 7 < k_dim; i += 8) {
                        __m256 vs = _mm256_loadu_ps(Sj_ro + i);
                        __m256 vk = _mm256_loadu_ps(kn + i);
                        __m256 vq = _mm256_loadu_ps(qn + i);
                        vpred = _mm256_fmadd_ps(vs, vk, vpred);
                        vout  = _mm256_fmadd_ps(vs, vq, vout);
                        vkq   = _mm256_fmadd_ps(vk, vq, vkq);
                    }
                    pred = lila_hsum_f32_avx2(vpred);
                    outv = lila_hsum_f32_avx2(vout);
                    kq   = lila_hsum_f32_avx2(vkq);
                    for (; i < k_dim; ++i) {
                        pred += Sj_ro[i] * kn[i];
                        outv += Sj_ro[i] * qn[i];
                        kq   += kn[i] * qn[i];
                    }
#else
                    for (uint32_t i = 0; i < k_dim; ++i) {
                        pred += Sj_ro[i] * kn[i];
                        outv += Sj_ro[i] * qn[i];
                        kq   += kn[i] * qn[i];
                    }
#endif
                    float d = beta * (vh[j] - g * pred);
                    out_v[j] = g * outv + d * kq;
                } else {
                    float pred = 0.0f;
#if defined(__AVX2__)
                    __m256 vg = _mm256_set1_ps(g);
                    __m256 vpred = _mm256_setzero_ps();
                    uint32_t i = 0;
                    for (; i + 7 < k_dim; i += 8) {
                        __m256 vs = _mm256_mul_ps(_mm256_loadu_ps(Sj + i), vg);
                        _mm256_storeu_ps(Sj + i, vs);
                        vpred = _mm256_fmadd_ps(vs, _mm256_loadu_ps(kn + i), vpred);
                    }
                    pred = lila_hsum_f32_avx2(vpred);
                    for (; i < k_dim; ++i) {
                        Sj[i] *= g;
                        pred += Sj[i] * kn[i];
                    }
                    float d = beta * (vh[j] - pred);
                    __m256 vd = _mm256_set1_ps(d);
                    __m256 vout = _mm256_setzero_ps();
                    i = 0;
                    for (; i + 7 < k_dim; i += 8) {
                        __m256 vs = _mm256_fmadd_ps(vd, _mm256_loadu_ps(kn + i), _mm256_loadu_ps(Sj + i));
                        _mm256_storeu_ps(Sj + i, vs);
                        vout = _mm256_fmadd_ps(vs, _mm256_loadu_ps(qn + i), vout);
                    }
                    float outv = lila_hsum_f32_avx2(vout);
                    for (; i < k_dim; ++i) {
                        Sj[i] += d * kn[i];
                        outv += Sj[i] * qn[i];
                    }
                    out_v[j] = outv;
#else
                    for (uint32_t i = 0; i < k_dim; ++i) { Sj[i] *= g; pred += Sj[i] * kn[i]; }
                    float d = beta * (vh[j] - pred), outv = 0.0f;
                    for (uint32_t i = 0; i < k_dim; ++i) { Sj[i] += d * kn[i]; outv += Sj[i] * qn[i]; }
                    out_v[j] = outv;
#endif
                }
            }
            vm_rmsnorm(oh, out_v, ctx->ssm_norm_w, v_dim, ctx->rms_eps);
            vm_silu_mul_vec(oh, zh, oh, v_dim);
        }
    }
}

static int vm_exec_deltanet(AsiGraphVM *vm, const AsiGraphV2Node *n, uint32_t B, int branch_mode)
{
    uint32_t si = (uint32_t)n->i_params[0];
    uint32_t n_qk_heads = (uint32_t)n->i_params[1];
    uint32_t k_dim = (uint32_t)n->i_params[2];
    uint32_t v_dim = (uint32_t)n->i_params[3];
    uint32_t inner = (uint32_t)n->i_params[4];
    uint32_t qkv_dim = (uint32_t)n->i_params[5];
    uint32_t n_heads = n_qk_heads;
    if (n->weight_idx[0] >= 0 && (uint32_t)n->weight_idx[0] < vm->cart->n_tensors) {
        uint32_t sa_dim = (uint32_t)vm->cart->tensors[n->weight_idx[0]].shape[0];
        if (sa_dim > 0 && inner > 0 && (inner % sa_dim) == 0u) {
            n_heads = sa_dim;
            v_dim = inner / n_heads;
        }
    }
    if (k_dim > 512u || v_dim > 1024u) return -1;
    if (si >= vm->header.n_state_slots || !vm->dn_states[si].ssm_state) return -1;

    VmDeltaNetCtx dctx;
    memset(&dctx, 0, sizeof(dctx));
    dctx.ssm_state = vm->dn_states[si].ssm_state;
    dctx.qkvb = vm->slots[n->in_slots[0]];
    dctx.zb   = vm->slots[n->in_slots[1]];
    dctx.ab   = vm->slots[n->in_slots[2]];
    dctx.bb   = vm->slots[n->in_slots[3]];
    dctx.aob  = vm->slots[n->out_slots[0]];
    dctx.ssm_a      = (const float *)vm_get_weight(vm, n->weight_idx[0]);
    dctx.dt_bias    = (const float *)vm_get_weight(vm, n->weight_idx[1]);
    dctx.ssm_norm_w = (const float *)vm_get_weight(vm, n->weight_idx[2]);
    dctx.B = B;
    dctx.n_heads = n_heads;
    dctx.n_qk_heads = n_qk_heads;
    dctx.k_dim = k_dim;
    dctx.v_dim = v_dim;
    dctx.inner = inner;
    dctx.qkv_dim = qkv_dim;
    dctx.q_scale = 1.0f / sqrtf((float)k_dim);
    dctx.rms_eps = n->f_params[0] > 0.0f ? n->f_params[0] : 1e-6f;
    dctx.branch_mode = branch_mode;
    atomic_init(&dctx.next_h, 0u);

    if (vm->pool && vm->pool->n_threads > 1) {
        asi_pool_run(vm->pool, vm_deltanet_worker, &dctx);
    } else {
        vm_deltanet_worker(0, 1, &dctx);
    }
    return 0;
}

static int vm_q_has_gate(const AsiGraphVM *vm, int32_t q_slot, uint32_t n_heads, uint32_t hd)
{
    size_t cap = vm->slot_caps[q_slot];
    return (cap >= (size_t)n_heads * 2u * hd) ? 1 : 0;
}

static int vm_exec_qk_norm(AsiGraphVM *vm, const AsiGraphV2Node *n, uint32_t B)
{
    uint32_t n_heads = (uint32_t)n->i_params[0];
    uint32_t n_kv = (uint32_t)n->i_params[1];
    uint32_t hd = (uint32_t)n->i_params[2];
    float eps = n->f_params[0] > 0.0f ? n->f_params[0] : 1e-6f;
    int q_gated = vm_q_has_gate(vm, n->in_slots[0], n_heads, hd);
    uint32_t q_stride = q_gated ? (2u * hd) : hd;

    float *qb = vm->slots[n->in_slots[0]];
    float *kb = vm->slots[n->in_slots[1]];
    const float *qn_w = (const float *)vm_get_weight(vm, n->weight_idx[0]);
    const float *kn_w = (const float *)vm_get_weight(vm, n->weight_idx[1]);

    for (uint32_t t = 0; t < B; ++t) {
        float *q = qb + (size_t)t * n_heads * q_stride;
        float *k = kb + (size_t)t * n_kv * hd;
        if (qn_w) {
            for (uint32_t h = 0; h < n_heads; ++h) {
                vm_rmsnorm(q + (size_t)h * q_stride, q + (size_t)h * q_stride, qn_w, hd, eps);
            }
        }
        if (kn_w) {
            for (uint32_t h = 0; h < n_kv; ++h) {
                vm_rmsnorm(k + (size_t)h * hd, k + (size_t)h * hd, kn_w, hd, eps);
            }
        }
    }
    return 0;
}

static int vm_exec_rope_1d(AsiGraphVM *vm, const AsiGraphV2Node *n, uint32_t B, uint32_t pos_start, int branch_mode)
{
    uint32_t n_heads = (uint32_t)n->i_params[0];
    uint32_t n_kv = (uint32_t)n->i_params[1];
    uint32_t hd = (uint32_t)n->i_params[2];
    uint32_t rdim = (uint32_t)n->i_params[3];
    float theta = n->f_params[0] > 0.0f ? n->f_params[0] : 10000.0f;
    const float *inv_freq = (rdim == vm->rope_inv_dim) ? vm->rope_inv_freq : NULL;

    int q_gated = vm_q_has_gate(vm, n->in_slots[0], n_heads, hd);
    uint32_t q_stride = q_gated ? (2u * hd) : hd;

    float *qb = vm->slots[n->in_slots[0]];
    float *kb = vm->slots[n->in_slots[1]];

    for (uint32_t t = 0; t < B; ++t) {
        uint32_t pos = branch_mode ? pos_start : (pos_start + t);
        float *q = qb + (size_t)t * n_heads * q_stride;
        float *k = kb + (size_t)t * n_kv * hd;
        for (uint32_t h = 0; h < n_heads; ++h) {
            vm_apply_rope_neox_partial(q + (size_t)h * q_stride, rdim, pos, theta, inv_freq);
        }
        for (uint32_t h = 0; h < n_kv; ++h) {
            vm_apply_rope_neox_partial(k + (size_t)h * hd, rdim, pos, theta, inv_freq);
        }
    }
    return 0;
}

static int vm_exec_kv_gqa_attn(AsiGraphVM *vm, const AsiGraphV2Node *n, uint32_t B, uint32_t pos_start, int branch_mode)
{
    uint32_t si = (uint32_t)n->i_params[0];
    uint32_t n_heads = (uint32_t)n->i_params[1];
    uint32_t n_kv = (uint32_t)n->i_params[2];
    uint32_t hd = (uint32_t)n->i_params[3];
    if (si >= vm->header.n_state_slots || !vm->kv_states[si].k_cache) return -1;

    uint32_t kv_dim = n_kv * hd;
    uint32_t n_rep = n_heads / n_kv;
    int q_gated = vm_q_has_gate(vm, n->in_slots[0], n_heads, hd);
    uint32_t q_stride = q_gated ? (2u * hd) : hd;
    float scale = 1.0f / sqrtf((float)hd);

    const float *qb = vm->slots[n->in_slots[0]];
    const float *kb = vm->slots[n->in_slots[1]];
    const float *vb = vm->slots[n->in_slots[2]];
    float *aob = vm->slots[n->out_slots[0]];
    VmKvState *kv = &vm->kv_states[si];

    if (!branch_mode) {
        for (uint32_t t = 0; t < B; ++t) {
            uint32_t pos = pos_start + t;
            uint16_t *k_dst = kv->k_cache + (size_t)pos * kv_dim;
            uint16_t *v_dst = kv->v_cache + (size_t)pos * kv_dim;
            const float *kt = kb + (size_t)t * kv_dim;
            const float *vt = vb + (size_t)t * kv_dim;
            for (uint32_t i = 0; i < kv_dim; ++i) {
                k_dst[i] = vm_fp32_to_fp16(kt[i]);
                v_dst[i] = vm_fp32_to_fp16(vt[i]);
            }
        }
    }

    uint32_t max_pos = branch_mode ? (pos_start + 1u) : (pos_start + B);
    if (max_pos > vm->attn_scores_cap) {
        free(vm->attn_scores_buf);
        vm->attn_scores_buf = (float *)malloc((size_t)max_pos * sizeof(float));
        if (!vm->attn_scores_buf) return -1;
        vm->attn_scores_cap = max_pos;
    }
    float *scores = vm->attn_scores_buf;
    _Alignas(32) float k_f32[512], o_acc[512];
    if (hd > 512u) return -1;

    for (uint32_t t = 0; t < B; ++t) {
        uint32_t pos = branch_mode ? pos_start : (pos_start + t);
        uint32_t attend_len = pos + 1u;
        const float *qt = qb + (size_t)t * n_heads * q_stride;
        float *aot = aob + (size_t)t * n_heads * hd;

        for (uint32_t h = 0; h < n_heads; ++h) {
            uint32_t kvh = h / n_rep;
            const float *qh = qt + (size_t)h * q_stride;
            float max_s = -1e30f;

            for (uint32_t p = 0; p < attend_len; ++p) {
                float s = 0.0f;
                if (branch_mode && p == pos) {
                    const float *kp = kb + (size_t)t * kv_dim + (size_t)kvh * hd;
                    s = vm_dot_f32_avx2(qh, kp, (int)hd) * scale;
                } else {
                    const uint16_t *kp16 = kv->k_cache + (size_t)p * kv_dim + (size_t)kvh * hd;
                    for (uint32_t d = 0; d < hd; ++d) k_f32[d] = vm_fp16_to_fp32(kp16[d]);
                    s = vm_dot_f32_avx2(qh, k_f32, (int)hd) * scale;
                }
                scores[p] = s;
                if (s > max_s) max_s = s;
            }

            float sum_e = 0.0f;
            for (uint32_t p = 0; p < attend_len; ++p) {
                scores[p] = expf(scores[p] - max_s);
                sum_e += scores[p];
            }
            float inv_sum = 1.0f / sum_e;
            memset(o_acc, 0, (size_t)hd * sizeof(float));

            for (uint32_t p = 0; p < attend_len; ++p) {
                float w = scores[p] * inv_sum;
                if (branch_mode && p == pos) {
                    const float *vp = vb + (size_t)t * kv_dim + (size_t)kvh * hd;
                    for (uint32_t d = 0; d < hd; ++d) o_acc[d] += w * vp[d];
                } else {
                    const uint16_t *vp16 = kv->v_cache + (size_t)p * kv_dim + (size_t)kvh * hd;
                    for (uint32_t d = 0; d < hd; ++d) o_acc[d] += w * vm_fp16_to_fp32(vp16[d]);
                }
            }

            float *oh = aot + (size_t)h * hd;
            if (q_gated) {
                const float *gh = qh + hd;
                for (uint32_t d = 0; d < hd; ++d) oh[d] = o_acc[d] * vm_fast_sigmoid(gh[d]);
            } else {
                memcpy(oh, o_acc, (size_t)hd * sizeof(float));
            }
        }
    }

    return 0;
}

static int vm_exec_topk_router(AsiGraphVM *vm, const AsiGraphV2Node *n, uint32_t B)
{
    uint32_t n_exp = (uint32_t)n->i_params[0];
    uint32_t top_k = (uint32_t)n->i_params[1];
    if (n_exp == 0 || top_k == 0 || top_k > n_exp) return -1;

    float *logits = (float *)malloc((size_t)B * n_exp * sizeof(float));
    if (!logits) return -1;

    AsiGraphV2Node mv = *n;
    mv.op_code = ASI_V2_OP_MATVEC_FUSED;
    mv.flags = 0u;
    mv.i_params[0] = 1;
    float *outs[1] = {logits};
    if (vm_run_matvec_fused(vm, &mv, (int)B, vm->slots[n->in_slots[0]], NULL, outs) != 0) {
        free(logits);
        return -1;
    }

    float *ids_out = vm->slots[n->out_slots[0]];
    float *w_out   = vm->slots[n->out_slots[1]];

    for (uint32_t t = 0; t < B; ++t) {
        const float *lt = logits + (size_t)t * n_exp;
        float *it = ids_out + (size_t)t * top_k;
        float *wt = w_out + (size_t)t * top_k;

        /* Top-k selection */
        for (uint32_t k = 0; k < top_k; ++k) {
            int32_t best_id = -1;
            float best_val = -1e30f;
            for (uint32_t e = 0; e < n_exp; ++e) {
                int already = 0;
                for (uint32_t j = 0; j < k; ++j) {
                    if ((uint32_t)it[j] == e) { already = 1; break; }
                }
                if (!already && lt[e] > best_val) {
                    best_val = lt[e];
                    best_id = (int32_t)e;
                }
            }
            it[k] = (float)best_id;
            wt[k] = best_val;
        }
        /* Softmax over top_k */
        float mx = wt[0];
        for (uint32_t k = 1; k < top_k; ++k) if (wt[k] > mx) mx = wt[k];
        float sum = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) { wt[k] = expf(wt[k] - mx); sum += wt[k]; }
        float inv = 1.0f / sum;
        for (uint32_t k = 0; k < top_k; ++k) wt[k] *= inv;
    }
    free(logits);
    return 0;
}

static int vm_exec_moe_dispatch(AsiGraphVM *vm, const AsiGraphV2Node *n, uint32_t B)
{
    uint32_t n_exp = (uint32_t)n->i_params[0];
    uint32_t top_k = (uint32_t)n->i_params[1];
    uint32_t H     = (uint32_t)n->i_params[2];
    uint32_t inter = (uint32_t)n->i_params[3];
    if (n_exp == 0 || top_k == 0 || H == 0 || inter == 0) return -1;

    if (inter > vm->moe_inter_cap) {
        free(vm->moe_gate); free(vm->moe_up);
        vm->moe_gate = (float *)vm_aligned_alloc(32, inter * sizeof(float));
        vm->moe_up   = (float *)vm_aligned_alloc(32, inter * sizeof(float));
        if (!vm->moe_gate || !vm->moe_up) return -1;
        vm->moe_inter_cap = inter;
    }
    if (H > vm->moe_hidden_cap) {
        free(vm->moe_out);
        vm->moe_out = (float *)vm_aligned_alloc(32, H * sizeof(float));
        if (!vm->moe_out) return -1;
        vm->moe_hidden_cap = H;
    }

    const AsiV2TensorEntry *tg = &vm->cart->tensors[n->weight_idx[0]];
    const AsiV2TensorEntry *tu = &vm->cart->tensors[n->weight_idx[1]];
    const AsiV2TensorEntry *td = &vm->cart->tensors[n->weight_idx[2]];
    const uint8_t *wg_base = vm_get_weight(vm, n->weight_idx[0]);
    const uint8_t *wu_base = vm_get_weight(vm, n->weight_idx[1]);
    const uint8_t *wd_base = vm_get_weight(vm, n->weight_idx[2]);
    if (!wg_base || !wu_base || !wd_base) return -1;

    int g_rep = (tg->layout_flags & ASI_TENSOR_LAYOUT_AVX2_REPACK) ? 1 : 0;
    int u_rep = (tu->layout_flags & ASI_TENSOR_LAYOUT_AVX2_REPACK) ? 1 : 0;
    int d_rep = (td->layout_flags & ASI_TENSOR_LAYOUT_AVX2_REPACK) ? 1 : 0;
    size_t g_ebytes = (size_t)inter * lila_quant_row_bytes((int)H, tg->quant_type, g_rep);
    size_t u_ebytes = (size_t)inter * lila_quant_row_bytes((int)H, tu->quant_type, u_rep);
    size_t d_ebytes = (size_t)H * lila_quant_row_bytes((int)inter, td->quant_type, d_rep);

    const float *xb = vm->slots[n->in_slots[0]];
    const float *ids_b = vm->slots[n->in_slots[1]];
    const float *w_b = vm->slots[n->in_slots[2]];
    float *yb = vm->slots[n->out_slots[0]];

    for (uint32_t t = 0; t < B; ++t) {
        const float *x = xb + (size_t)t * H;
        const float *ids = ids_b + (size_t)t * top_k;
        const float *ws = w_b + (size_t)t * top_k;
        float *y = yb + (size_t)t * H;
        memset(y, 0, (size_t)H * sizeof(float));

        for (uint32_t k = 0; k < top_k; ++k) {
            uint32_t eid = (uint32_t)ids[k];
            if (eid >= n_exp) continue;
            float ew = ws[k];

            /* Gate + Up matvec for expert eid */
            VmMatvecCtx mgu;
            memset(&mgu, 0, sizeof(mgu));
            mgu.n_mats = 2;
            mgu.cols = (int)H;
            mgu.bpr = ((int)H + QK_K - 1) / QK_K;
            mgu.n_blk64 = ((int)H + Q4_REPACK_GROUP_SIZE - 1) / Q4_REPACK_GROUP_SIZE;
            mgu.B = 1;
            mgu.w[0] = wg_base + (size_t)eid * g_ebytes;
            mgu.w[1] = wu_base + (size_t)eid * u_ebytes;
            mgu.out[0] = vm->moe_gate;
            mgu.out[1] = vm->moe_up;
            mgu.rows[0] = (int)inter;
            mgu.rows[1] = (int)inter;
            mgu.quant_type[0] = tg->quant_type;
            mgu.quant_type[1] = tu->quant_type;
            mgu.is_repacked[0] = g_rep;
            mgu.is_repacked[1] = u_rep;
            mgu.row_bytes[0] = lila_quant_row_bytes((int)H, tg->quant_type, g_rep);
            mgu.row_bytes[1] = lila_quant_row_bytes((int)H, tu->quant_type, u_rep);
            mgu.x_f32 = x;
            if (vm_ensure_quant_scratch(vm, 1, (int)H) != 0) return -1;
            quantize_vec_q8k(vm->qx_k, x, (int)H);
            quantize_vec_q8_64(vm->qx_64, x, (int)H);
            mgu.qx_k = vm->qx_k;
            mgu.qx_64 = vm->qx_64;
            vm_matvec_worker(0, 1, &mgu);

            vm_silu_mul_vec(vm->moe_gate, vm->moe_gate, vm->moe_up, inter);

            /* Down matvec for expert eid */
            VmMatvecCtx mdn;
            memset(&mdn, 0, sizeof(mdn));
            mdn.n_mats = 1;
            mdn.cols = (int)inter;
            mdn.bpr = ((int)inter + QK_K - 1) / QK_K;
            mdn.n_blk64 = ((int)inter + Q4_REPACK_GROUP_SIZE - 1) / Q4_REPACK_GROUP_SIZE;
            mdn.B = 1;
            mdn.w[0] = wd_base + (size_t)eid * d_ebytes;
            mdn.out[0] = vm->moe_out;
            mdn.rows[0] = (int)H;
            mdn.quant_type[0] = td->quant_type;
            mdn.is_repacked[0] = d_rep;
            mdn.row_bytes[0] = lila_quant_row_bytes((int)inter, td->quant_type, d_rep);
            mdn.x_f32 = vm->moe_gate;
            if (vm_ensure_quant_scratch(vm, 1, (int)inter) != 0) return -1;
            quantize_vec_q8k(vm->qx_k, vm->moe_gate, (int)inter);
            quantize_vec_q8_64(vm->qx_64, vm->moe_gate, (int)inter);
            mdn.qx_k = vm->qx_k;
            mdn.qx_64 = vm->qx_64;
            vm_matvec_worker(0, 1, &mdn);

            for (uint32_t i = 0; i < H; ++i) y[i] += ew * vm->moe_out[i];
        }
    }
    return 0;
}

int asi_graph_vm_forward_batch(AsiGraphVM *vm,
                               const int32_t *token_ids,
                               uint32_t B,
                               uint32_t pos_start,
                               int branch_mode,
                               float *out_logits)
{
    if (!vm || !token_ids || B == 0 || B > vm->max_batch) return -1;
    if (!branch_mode && (pos_start + B > vm->max_ctx)) return -1;
    if (branch_mode && (pos_start >= vm->max_ctx)) return -1;

    double t0 = vm_now_ms();
    if (vm->pool) asi_pool_begin(vm->pool);

    uint32_t loop_sp = 0;
    uint32_t loop_iter[VM_MAX_LOOP_DEPTH];
    uint32_t loop_trip[VM_MAX_LOOP_DEPTH];

    uint32_t pc = 0;
    const int want_vm_node = asi_tel_wants(vm->tel_bus, ASI_TEL_CAT_LAYER);
    while (pc < vm->header.n_nodes) {
        const AsiGraphV2Node *n = &vm->nodes[pc];
        uint64_t tn0 = want_vm_node ? asi_monotonic_ns() : 0ULL;

        if (vm->has_provider && vm->provider.prefetch_node) {
            vm->provider.prefetch_node(vm->provider.provider_ctx, pc, vm->nodes, vm->header.n_nodes);
        }

        switch ((AsiV2GraphOpCode)n->op_code) {
            case ASI_V2_OP_NOP:
                break;

            case ASI_V2_OP_EMBED_LOOKUP: {
                const AsiV2TensorEntry *te = &vm->cart->tensors[n->weight_idx[0]];
                uint32_t H = (uint32_t)te->shape[0];
                int is_rep = (te->layout_flags & ASI_TENSOR_LAYOUT_AVX2_REPACK) ? 1 : 0;
                size_t rb = lila_quant_row_bytes((int)H, te->quant_type, is_rep);
                float *dst = vm->slots[n->out_slots[0]];
                float scale = n->f_params[0];
                const uint8_t *ebase = (vm->has_provider && vm->provider.resolve_embed_row)
                    ? NULL
                    : vm_get_weight(vm, n->weight_idx[0]);
                if (!ebase && !(vm->has_provider && vm->provider.resolve_embed_row)) goto fail;
                for (uint32_t t = 0; t < B; ++t) {
                    int32_t tok = token_ids[t];
                    if (tok < 0 || (uint64_t)tok >= te->shape[1]) goto fail;
                    const uint8_t *row_ptr = (vm->has_provider && vm->provider.resolve_embed_row)
                        ? vm->provider.resolve_embed_row(vm->provider.provider_ctx, n->weight_idx[0], tok, rb)
                        : (ebase + (size_t)tok * rb);
                    if (!row_ptr) goto fail;
                    float *dt = dst + (size_t)t * H;
                    lila_dequant_row(dt, row_ptr, (int)H, te->quant_type, is_rep);
                    if (scale != 0.0f && scale != 1.0f) {
                        for (uint32_t i = 0; i < H; ++i) dt[i] *= scale;
                    }
                }
                break;
            }

            case ASI_V2_OP_RMSNORM: {
                const float *w = (const float *)vm_get_weight(vm, n->weight_idx[0]);
                uint32_t H = (uint32_t)vm->cart->tensors[n->weight_idx[0]].shape[0];
                float eps = n->f_params[0] > 0.0f ? n->f_params[0] : 1e-6f;
                const float *in = vm->slots[n->in_slots[0]];
                float *out = vm->slots[n->out_slots[0]];
                for (uint32_t t = 0; t < B; ++t) {
                    vm_rmsnorm(out + (size_t)t * H, in + (size_t)t * H, w, H, eps);
                }
                break;
            }

            case ASI_V2_OP_MATVEC_FUSED: {
                int nm = n->i_params[0];
                float *outs[VM_MAX_MATVEC_MATS] = {NULL, NULL, NULL, NULL};
                for (int m = 0; m < nm && m < VM_MAX_MATVEC_MATS; ++m) {
                    outs[m] = vm->slots[n->out_slots[m]];
                }
                const float *norm_w = ((n->flags & ASI_NODE_F_FUSED_RMSNORM) && n->weight_idx[3] >= 0)
                    ? (const float *)vm_get_weight(vm, n->weight_idx[3])
                    : NULL;
                if (vm_run_matvec_fused(vm, n, (int)B, vm->slots[n->in_slots[0]], norm_w, outs) != 0) {
                    goto fail;
                }
                break;
            }

            case ASI_V2_OP_ADD_RESIDUAL: {
                uint32_t len = (uint32_t)n->i_params[0];
                const float *a = vm->slots[n->in_slots[0]];
                const float *b = vm->slots[n->in_slots[1]];
                float *out = vm->slots[n->out_slots[0]];
                vm_add_vec(out, a, b, B * len);
                break;
            }

            case ASI_V2_OP_SILU_MUL: {
                uint32_t len = (uint32_t)n->i_params[0];
                const float *g = vm->slots[n->in_slots[0]];
                const float *u = vm->slots[n->in_slots[1]];
                float *out = vm->slots[n->out_slots[0]];
                vm_silu_mul_vec(out, g, u, B * len);
                break;
            }

            case ASI_V2_OP_QK_NORM:
                if (vm_exec_qk_norm(vm, n, B) != 0) goto fail;
                break;

            case ASI_V2_OP_ROPE_1D:
                if (vm_exec_rope_1d(vm, n, B, pos_start, branch_mode) != 0) goto fail;
                break;

            case ASI_V2_OP_KV_GQA_ATTN:
                if (vm_exec_kv_gqa_attn(vm, n, B, pos_start, branch_mode) != 0) goto fail;
                break;

            case ASI_V2_OP_CONV1D_STATE:
                if (vm_exec_conv1d(vm, n, B, branch_mode) != 0) goto fail;
                break;

            case ASI_V2_OP_DELTANET_STEP:
                if (vm_exec_deltanet(vm, n, B, branch_mode) != 0) goto fail;
                break;

            case ASI_V2_OP_TOPK_ROUTER:
                if (vm_exec_topk_router(vm, n, B) != 0) goto fail;
                break;

            case ASI_V2_OP_MOE_DISPATCH:
                if (vm_exec_moe_dispatch(vm, n, B) != 0) goto fail;
                break;

            case ASI_V2_OP_LOOP_BEGIN:
                if (loop_sp >= VM_MAX_LOOP_DEPTH) goto fail;
                loop_iter[loop_sp] = 0u;
                loop_trip[loop_sp] = (uint32_t)(n->i_params[0] > 0 ? n->i_params[0] : 1);
                loop_sp++;
                break;

            case ASI_V2_OP_LOOP_END:
                if (loop_sp == 0) goto fail;
                loop_iter[loop_sp - 1]++;
                if (loop_iter[loop_sp - 1] < loop_trip[loop_sp - 1]) {
                    uint32_t target = (uint32_t)n->i_params[0];
                    if (target >= vm->header.n_nodes) goto fail;
                    pc = target + 1u;
                    continue;
                } else {
                    loop_sp--;
                }
                break;

            case ASI_V2_OP_GATED_RESIDUAL: {
                uint32_t len = (uint32_t)n->i_params[0];
                const float *a = vm->slots[n->in_slots[0]];
                const float *b = vm->slots[n->in_slots[1]];
                float *out = vm->slots[n->out_slots[0]];
                if (n->in_slots[2] >= 0) {
                    const float *gv = vm->slots[n->in_slots[2]];
                    for (uint32_t i = 0; i < B * len; ++i) out[i] = a[i] + gv[i] * b[i];
                } else {
                    float g = n->f_params[0];
                    for (uint32_t i = 0; i < B * len; ++i) out[i] = a[i] + g * b[i];
                }
                break;
            }

            case ASI_V2_OP_COPY_SLOT: {
                uint32_t len = (uint32_t)n->i_params[0];
                memcpy(vm->slots[n->out_slots[0]], vm->slots[n->in_slots[0]], (size_t)B * len * sizeof(float));
                break;
            }

            case ASI_V2_OP_SIEVE_LM_HEAD: {
                if (!out_logits) break;
                uint32_t V = (uint32_t)n->i_params[0];
                const float *x_norm = vm->slots[n->in_slots[0]];
                const uint8_t *w_lm = vm_get_weight(vm, n->weight_idx[0]);
                if (!w_lm) goto fail;
                if (vm->sieve_idx && vm->sieve_ws) {
                    uint32_t H = vm->cart->config.hidden_size;
                    for (uint32_t t = 0; t < B; ++t) {
                        if (lila_lhc_forward_pool(vm->sieve_idx, vm->sieve_ws, vm_lhc_dispatch, vm->pool,
                                                  w_lm, x_norm + (size_t)t * H, out_logits + (size_t)t * V, 0) != 0) goto fail;
                    }
#ifdef LILA_LHC_HAS_LAST_CALL
                    if (asi_tel_wants(vm->tel_bus, ASI_TEL_CAT_SIEVE)) {
                        LilaLhcLastCall lc;
                        if (lila_lhc_get_last_call(vm->sieve_ws, &lc) == 0) {
                            AsiTelEvent sev;
                            memset(&sev, 0, sizeof(sev));
                            sev.dur_ns = lc.stage1_ns + lc.stage2_ns;
                            sev.session_id = vm->tel_session_id;
                            sev.token_idx = (int32_t)pos_start;
                            sev.layer_idx = -1;
                            sev.event_type = ASI_TEL_EVT_SIEVE_STEP;
                            sev.category = ASI_TEL_CAT_SIEVE;
                            sev.level = ASI_TEL_DETAILED;
                            sev.provenance = ASI_SIG_MEASURED;
                            sev.data.sieve.mode = lc.mode;
                            sev.data.sieve.top_k = lc.top_k;
                            sev.data.sieve.batch_size = lc.batch_size;
                            sev.data.sieve.candidates_eval = lc.candidates_eval;
                            sev.data.sieve.is_spec = lc.is_spec;
                            sev.data.sieve.stage1_ns = lc.stage1_ns;
                            sev.data.sieve.stage2_ns = lc.stage2_ns;
                            sev.data.sieve.coarse_bytes = lc.coarse_bytes;
                            sev.data.sieve.fine_bytes = lc.fine_bytes;
                            asi_tel_emit(vm->tel_bus, &sev);
                        }
                    }
#endif
                } else {
                    AsiGraphV2Node mv = *n;
                    mv.op_code = ASI_V2_OP_MATVEC_FUSED;
                    mv.flags = 0u;
                    mv.i_params[0] = 1;
                    float *outs[1] = {out_logits};
                    if (vm_run_matvec_fused(vm, &mv, (int)B, x_norm, NULL, outs) != 0) goto fail;
                }
                break;
            }

            default:
                goto fail;
        }

        if (vm->has_provider && vm->provider.release_weight) {
            for (int k = 0; k < 4; ++k) {
                if (n->weight_idx[k] >= 0) {
                    vm->provider.release_weight(vm->provider.provider_ctx, n->weight_idx[k]);
                }
            }
        }
        if (want_vm_node && n->op_code != ASI_V2_OP_LOOP_BEGIN && n->op_code != ASI_V2_OP_LOOP_END) {
            uint64_t tn1 = asi_monotonic_ns();
            AsiTelEvent nev;
            memset(&nev, 0, sizeof(nev));
            nev.ts_ns = tn1;
            nev.dur_ns = tn1 - tn0;
            nev.session_id = vm->tel_session_id;
            nev.token_idx = (int32_t)pos_start;
            nev.layer_idx = (int32_t)pc;
            nev.event_type = ASI_TEL_EVT_LAYER_EXEC;
            nev.category = ASI_TEL_CAT_LAYER;
            nev.level = ASI_TEL_DETAILED;
            nev.provenance = ASI_SIG_MEASURED;
            nev.data.layer.layer_kind = ASI_TEL_LAYER_VM_GRAPH;
            nev.data.layer.pos = pos_start;
            nev.data.layer.batch_size = B;
            nev.data.layer.hidden_size = vm->cart->config.hidden_size;
            asi_tel_emit(vm->tel_bus, &nev);
        }
        pc++;
    }

    if (vm->pool) asi_pool_end(vm->pool);
    vm->eval_tokens += B;
    vm->last_token_ms = vm_now_ms() - t0;
    return 0;

fail:
    if (vm->pool) asi_pool_end(vm->pool);
    return -1;
}

int asi_graph_vm_forward_token(AsiGraphVM *vm, int32_t token_id, uint32_t pos, float *out_logits)
{
    return asi_graph_vm_forward_batch(vm, &token_id, 1u, pos, 0, out_logits);
}
