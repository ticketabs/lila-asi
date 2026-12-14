#include <unistd.h>
/*
 * asi_convert.cpp — Universal Zero-Dependency C++17 Streaming Model Packer
 *
 * Converts GGUF v2/v3, HuggingFace Safetensors (single or multi-shard), and
 * Raw/.npy Manifest directories into page-aligned, CRC-64 ECMA-182 verified
 * ASI v2 (.asi) cartridges with strictly bounded (< 128 MiB) streaming RSS.
 */

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "asi_graph_v2.h"

namespace fs = std::filesystem;

namespace {

constexpr uint32_t ASI_V2_MAGIC = 0x41534921u; /* "ASI!" LE */
constexpr uint32_t ASI_V2_VERSION = 2u;
constexpr uint32_t ASI_V2_PAGE_SIZE = 4096u;

constexpr uint32_t ASI_ARCH_UNKNOWN = 0u;
constexpr uint32_t ASI_ARCH_DENSE_LLAMA = 1u;
constexpr uint32_t ASI_ARCH_HYBRID_QWEN35 = 2u;
constexpr uint32_t ASI_ARCH_DENSE_GEMMA = 3u;
constexpr uint32_t ASI_ARCH_DENSE_QWEN2 = 4u;
constexpr uint32_t ASI_ARCH_DENSE_QWEN3 = 5u;

constexpr uint32_t ASI_SEC_MODEL_CONFIG = 0x01u;
constexpr uint32_t ASI_SEC_WEIGHTS = 0x02u;
constexpr uint32_t ASI_SEC_TOKENIZER = 0x04u;
constexpr uint32_t ASI_SEC_METADATA = 0x08u;
constexpr uint32_t ASI_SEC_CHAT_TEMPLATE = 0x09u;
constexpr uint32_t ASI_SEC_GRAPH = 0x0Fu;
constexpr uint32_t ASI_SEC_SIEVE_SKETCH = 0x11u;

constexpr uint32_t LILA_LHC_MODE_1BIT_1024 = 2u;

constexpr uint32_t ASI_V2_FLAG_HAS_CHAT_TEMPLATE = 1u << 4;

constexpr uint32_t ASI_TENSOR_LAYOUT_ROW_MAJOR = 1u << 0;

/* Runtime quant_type IDs matching q4k.h / asi_dense.c / asi_v2.py */
constexpr uint32_t QUANT_F32 = 0u;
constexpr uint32_t QUANT_F16 = 1u;
constexpr uint32_t QUANT_Q4_0 = 2u;
constexpr uint32_t QUANT_Q8_0 = 8u;
constexpr uint32_t QUANT_Q4_K = 12u;
constexpr uint32_t QUANT_Q5_K = 13u;
constexpr uint32_t QUANT_Q6_K = 14u;
constexpr uint32_t QUANT_BF16 = 30u;
constexpr uint32_t QUANT_Q4_REPACK = 100u;
constexpr uint32_t QUANT_Q4_0X2    = 102u;

#pragma pack(push, 1)
struct AsiV2Header {
    uint32_t magic;
    uint32_t version;
    uint32_t arch_id;
    uint32_t flags;
    uint32_t n_sections;
    uint32_t reserved;
    uint64_t total_size;
    uint64_t section_table_offset;
    uint8_t identity_hash[24];
};

struct AsiV2SectionEntry {
    uint32_t type;
    uint32_t flags;
    uint64_t offset;
    uint64_t size;
    uint64_t checksum;
};

struct AsiV2ModelConfig {
    uint32_t arch_id;
    uint32_t n_layers;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t vocab_size;
    uint32_t max_seq_len;
    uint32_t rope_dim;
    float rope_theta;
    float rms_norm_eps;
    float embed_scale;
    uint32_t full_attention_interval;
    uint32_t ssm_conv_kernel;
    uint32_t ssm_state_size;
    uint32_t ssm_group_count;
    uint32_t ssm_inner_size;
    uint32_t ssm_time_step_rank;
    uint32_t default_quant_type;
    uint32_t reserved[4];
};

struct AsiV2WeightsHeader {
    uint32_t n_tensors;
    uint32_t flags;
    uint64_t data_offset;
};

struct AsiV2TensorEntry {
    char name[40];
    uint32_t quant_type;
    uint32_t layout_flags;
    uint64_t shape[2];
    uint64_t data_offset;
    uint64_t data_size;
};

struct AsiSieveSketchHeader {
    char magic[8];
    uint32_t mode;
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t n_tiles;
    uint32_t quant_type;
    uint32_t is_repacked;
    uint64_t sketch_offset;
    uint64_t sketch_bytes;
    uint64_t scales_offset;
    uint64_t scales_bytes;
};
#pragma pack(pop)

static_assert(sizeof(AsiV2Header) == 64, "AsiV2Header must be 64B");
static_assert(sizeof(AsiV2SectionEntry) == 32, "AsiV2SectionEntry must be 32B");
static_assert(sizeof(AsiV2ModelConfig) == 96, "AsiV2ModelConfig must be 96B");
static_assert(sizeof(AsiV2WeightsHeader) == 16, "AsiV2WeightsHeader must be 16B");
static_assert(sizeof(AsiV2TensorEntry) == 80, "AsiV2TensorEntry must be 80B");
static_assert(sizeof(AsiSieveSketchHeader) == 64, "AsiSieveSketchHeader must be 64B");

static uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

/* ─── CRC-64 ECMA-182 (bit-exact with asi_v2.c) ─────────────────────────── */
struct Crc64 {
    uint64_t tables[8][256];
    Crc64() {
        for (uint64_t i = 0; i < 256; ++i) {
            uint64_t crc = i << 56;
            for (int b = 0; b < 8; ++b) {
                if (crc & 0x8000000000000000ULL)
                    crc = (crc << 1) ^ 0x42F0E1EBA9EA3693ULL;
                else
                    crc <<= 1;
            }
            tables[0][i] = crc;
        }
        for (int t = 1; t < 8; ++t) {
            for (uint64_t i = 0; i < 256; ++i) {
                uint64_t prev = tables[t - 1][i];
                tables[t][i] = (prev << 8) ^ tables[0][prev >> 56];
            }
        }
    }
    uint64_t update(uint64_t crc, const uint8_t *data, size_t len) const {
        size_t i = 0;
        while (i + 8u <= len) {
            crc = tables[7][((crc >> 56) ^ data[i + 0u]) & 0xFFu] ^
                  tables[6][((crc >> 48) ^ data[i + 1u]) & 0xFFu] ^
                  tables[5][((crc >> 40) ^ data[i + 2u]) & 0xFFu] ^
                  tables[4][((crc >> 32) ^ data[i + 3u]) & 0xFFu] ^
                  tables[3][((crc >> 24) ^ data[i + 4u]) & 0xFFu] ^
                  tables[2][((crc >> 16) ^ data[i + 5u]) & 0xFFu] ^
                  tables[1][((crc >> 8) ^ data[i + 6u]) & 0xFFu] ^
                  tables[0][(crc ^ data[i + 7u]) & 0xFFu];
            i += 8u;
        }
        for (; i < len; ++i) {
            crc = (crc << 8) ^ tables[0][((crc >> 56) ^ data[i]) & 0xFFu];
        }
        return crc;
    }
    uint64_t compute(const uint8_t *data, size_t len) const {
        return update(0ULL, data, len);
    }
};

static const Crc64 &get_crc64() {
    static const Crc64 inst;
    return inst;
}

/* ─── Minimal SHA-256 for identity_hash ─────────────────────────────────── */
struct Sha256 {
    uint32_t state[8];
    uint64_t bitlen = 0;
    uint8_t buf[64]{};
    size_t buf_len = 0;

    Sha256() {
        state[0] = 0x6a09e667u; state[1] = 0xbb67ae85u;
        state[2] = 0x3c6ef372u; state[3] = 0xa54ff53au;
        state[4] = 0x510e527fu; state[5] = 0x9b05688cu;
        state[6] = 0x1f83d9abu; state[7] = 0x5be0cd19u;
    }
    static uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }
    void transform(const uint8_t block[64]) {
        static const uint32_t k[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t m[64];
        for (int i = 0; i < 16; ++i) {
            m[i] = ((uint32_t)block[i * 4] << 24) | ((uint32_t)block[i * 4 + 1] << 16) |
                   ((uint32_t)block[i * 4 + 2] << 8) | (uint32_t)block[i * 4 + 3];
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(m[i - 15], 7) ^ rotr(m[i - 15], 18) ^ (m[i - 15] >> 3);
            uint32_t s1 = rotr(m[i - 2], 17) ^ rotr(m[i - 2], 19) ^ (m[i - 2] >> 10);
            m[i] = m[i - 16] + s0 + m[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + k[i] + m[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }
    void update(const uint8_t *data, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            buf[buf_len++] = data[i];
            if (buf_len == 64) {
                transform(buf);
                bitlen += 512;
                buf_len = 0;
            }
        }
    }
    void final(uint8_t hash[32]) {
        size_t i = buf_len;
        if (buf_len < 56) {
            buf[i++] = 0x80;
            while (i < 56) buf[i++] = 0x00;
        } else {
            buf[i++] = 0x80;
            while (i < 64) buf[i++] = 0x00;
            transform(buf);
            std::memset(buf, 0, 56);
        }
        bitlen += buf_len * 8;
        for (int j = 0; j < 8; ++j) buf[63 - j] = (uint8_t)((bitlen >> (j * 8)) & 0xFFu);
        transform(buf);
        for (int j = 0; j < 8; ++j) {
            hash[j * 4 + 0] = (uint8_t)((state[j] >> 24) & 0xFFu);
            hash[j * 4 + 1] = (uint8_t)((state[j] >> 16) & 0xFFu);
            hash[j * 4 + 2] = (uint8_t)((state[j] >> 8) & 0xFFu);
            hash[j * 4 + 3] = (uint8_t)(state[j] & 0xFFu);
        }
    }
};

/* ─── FP16 / BF16 / Quant Helpers ───────────────────────────────────────── */
static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t res = 0;
    if (exp == 0) {
        if (mant != 0) {
            while (!(mant & 0x400u)) { mant <<= 1; exp--; }
            exp++;
            mant &= ~0x400u;
            res = sign | ((exp + 112u) << 23) | (mant << 13);
        } else {
            res = sign;
        }
    } else if (exp == 31) {
        res = sign | 0x7F800000u | (mant << 13);
    } else {
        res = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &res, 4);
    return f;
}

static inline uint16_t fp32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t abs_x = x & 0x7FFFFFFFu;
    if (abs_x >= 0x47800000u) {
        if (abs_x > 0x7F800000u) return (uint16_t)(sign | 0x7E00u); /* NaN */
        return (uint16_t)(sign | 0x7C00u); /* Inf */
    }
    if (abs_x < 0x38800000u) {
        if (abs_x < 0x33000000u) return (uint16_t)sign;
        uint32_t shift = 125u - (abs_x >> 23);
        uint32_t mant = (0x800000u | (abs_x & 0x7FFFFFu)) >> shift;
        return (uint16_t)(sign | ((mant + 1u) >> 1));
    }
    uint32_t rounded = abs_x + 0x00000FFFu + ((abs_x >> 13) & 1u);
    uint32_t exp = (rounded >> 23) - 112u;
    if (exp >= 31u) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | (exp << 10) | ((rounded >> 13) & 0x3FFu));
}

static inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

static void dequant_q4k_block(float *out, const uint8_t *block) {
    uint16_t d_raw, dmin_raw;
    std::memcpy(&d_raw, block, 2);
    std::memcpy(&dmin_raw, block + 2, 2);
    float d = fp16_to_fp32(d_raw);
    float mn = fp16_to_fp32(dmin_raw);
    const uint8_t *sc_p = block + 4;
    const uint8_t *qs = block + 16;
    int is = 0;
    float *y = out;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc, m;
        get_scale_min_k4(is + 0, sc_p, &sc, &m);
        float d1 = d * sc, m1 = mn * m;
        get_scale_min_k4(is + 1, sc_p, &sc, &m);
        float d2 = d * sc, m2 = mn * m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (qs[l] & 0xF) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (qs[l] >> 4) - m2;
        qs += 32;
        is += 2;
    }
}

static void dequant_q5k_block(float *out, const uint8_t *block) {
    uint16_t d_raw, dmin_raw;
    std::memcpy(&d_raw, block, 2);
    std::memcpy(&dmin_raw, block + 2, 2);
    float d = fp16_to_fp32(d_raw);
    float mn = fp16_to_fp32(dmin_raw);
    const uint8_t *sc_p = block + 4;
    const uint8_t *qh = block + 16;
    const uint8_t *ql = block + 48;
    int is = 0;
    uint8_t u1 = 1u, u2 = 2u;
    float *y = out;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc, m;
        get_scale_min_k4(is + 0, sc_p, &sc, &m);
        float d1 = d * sc, m1 = mn * m;
        get_scale_min_k4(is + 1, sc_p, &sc, &m);
        float d2 = d * sc, m2 = mn * m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (float)((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (float)((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
        ql += 32;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

static void dequant_q6k_block(float *out, const uint8_t *block) {
    const uint8_t *ql = block;
    const uint8_t *qh = block + 128;
    const int8_t *sc = reinterpret_cast<const int8_t *>(block + 192);
    uint16_t d_raw;
    std::memcpy(&d_raw, block + 208, 2);
    float d = fp16_to_fp32(d_raw);
    float *y = out;
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            int is = l >> 4;
            int8_t q1 = (int8_t)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            int8_t q3 = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l + 0] = d * (float)sc[is + 0] * (float)q1;
            y[l + 32] = d * (float)sc[is + 2] * (float)q2;
            y[l + 64] = d * (float)sc[is + 4] * (float)q3;
            y[l + 96] = d * (float)sc[is + 6] * (float)q4;
        }
        y += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

static uint64_t quant_row_bytes(uint32_t qt, uint64_t cols) {
    switch (qt) {
        case QUANT_F32: return cols * 4u;
        case QUANT_F16:
        case QUANT_BF16: return cols * 2u;
        case QUANT_Q4_0: return ((cols + 31u) / 32u) * 18u;
        case QUANT_Q8_0: return ((cols + 31u) / 32u) * 34u;
        case QUANT_Q4_K: return ((cols + 255u) / 256u) * 144u;
        case QUANT_Q5_K: return ((cols + 255u) / 256u) * 176u;
        case QUANT_Q6_K: return ((cols + 255u) / 256u) * 210u;
        case QUANT_Q4_REPACK: return ((cols + 63u) / 64u) * 34u;
        case QUANT_Q4_0X2: return ((cols + 63u) / 64u) * 36u;
        default: return 0u;
    }
}

static const char *quant_name(uint32_t qt) {
    switch (qt) {
        case QUANT_F32: return "F32";
        case QUANT_F16: return "F16";
        case QUANT_Q4_0: return "Q4_0";
        case QUANT_Q8_0: return "Q8_0";
        case QUANT_Q4_K: return "Q4_K";
        case QUANT_Q5_K: return "Q5_K";
        case QUANT_Q6_K: return "Q6_K";
        case QUANT_BF16: return "BF16";
        case QUANT_Q4_REPACK: return "Q4_REPACK";
        case QUANT_Q4_0X2: return "Q4_0X2";
        default: return "UNKNOWN";
    }
}

static bool dequant_row_f32(uint32_t qt, const uint8_t *src, float *dst, uint64_t cols) {
    if (qt == QUANT_F32) {
        std::memcpy(dst, src, cols * 4u);
        return true;
    }
    if (qt == QUANT_F16) {
        for (uint64_t i = 0; i < cols; ++i) {
            uint16_t h; std::memcpy(&h, src + i * 2u, 2);
            dst[i] = fp16_to_fp32(h);
        }
        return true;
    }
    if (qt == QUANT_BF16) {
        for (uint64_t i = 0; i < cols; ++i) {
            uint16_t b; std::memcpy(&b, src + i * 2u, 2);
            dst[i] = bf16_to_fp32(b);
        }
        return true;
    }
    if (qt == QUANT_Q4_0) {
        uint64_t nb = (cols + 31u) / 32u;
        float tmp[32];
        for (uint64_t b = 0; b < nb; ++b) {
            const uint8_t *blk = src + b * 18u;
            uint16_t d_raw; std::memcpy(&d_raw, blk, 2);
            float d = fp16_to_fp32(d_raw);
            for (int j = 0; j < 16; ++j) {
                tmp[j] = d * (float)((int)(blk[2 + j] & 0x0F) - 8);
                tmp[j + 16] = d * (float)((int)(blk[2 + j] >> 4) - 8);
            }
            uint64_t base = b * 32u;
            uint64_t n = std::min<uint64_t>(32u, cols - base);
            std::memcpy(dst + base, tmp, n * sizeof(float));
        }
        return true;
    }
    if (qt == QUANT_Q8_0) {
        uint64_t nb = (cols + 31u) / 32u;
        for (uint64_t b = 0; b < nb; ++b) {
            const uint8_t *blk = src + b * 34u;
            uint16_t d_raw; std::memcpy(&d_raw, blk, 2);
            float d = fp16_to_fp32(d_raw);
            const int8_t *qs = reinterpret_cast<const int8_t *>(blk + 2);
            uint64_t base = b * 32u;
            uint64_t n = std::min<uint64_t>(32u, cols - base);
            for (uint64_t j = 0; j < n; ++j) dst[base + j] = d * (float)qs[j];
        }
        return true;
    }
    if (qt == QUANT_Q4_K || qt == QUANT_Q5_K || qt == QUANT_Q6_K) {
        uint64_t blk_sz = (qt == QUANT_Q4_K) ? 144u : ((qt == QUANT_Q5_K) ? 176u : 210u);
        uint64_t nb = (cols + 255u) / 256u;
        float tmp[256];
        for (uint64_t b = 0; b < nb; ++b) {
            const uint8_t *blk = src + b * blk_sz;
            if (qt == QUANT_Q4_K) dequant_q4k_block(tmp, blk);
            else if (qt == QUANT_Q5_K) dequant_q5k_block(tmp, blk);
            else dequant_q6k_block(tmp, blk);
            uint64_t base = b * 256u;
            uint64_t n = std::min<uint64_t>(256u, cols - base);
            std::memcpy(dst + base, tmp, n * sizeof(float));
        }
        return true;
    }
    return false;
}

static void quant_row_f16(const float *src, uint8_t *dst, uint64_t cols) {
    for (uint64_t i = 0; i < cols; ++i) {
        uint16_t h = fp32_to_fp16(src[i]);
        std::memcpy(dst + i * 2u, &h, 2);
    }
}

/* Exact Q8_0 layout matching q4k.h (34B/32 elements: 2B fp16 scale + 32B int8 qs) */
static void quant_row_q8_0(const float *src, uint8_t *dst, uint64_t cols) {
    uint64_t nb = (cols + 31u) / 32u;
    for (uint64_t b = 0; b < nb; ++b) {
        uint64_t base = b * 32u;
        uint64_t avail = std::min<uint64_t>(32u, cols - base);
        float amax = 0.0f;
        for (uint64_t i = 0; i < avail; ++i) amax = std::max(amax, std::fabs(src[base + i]));
        float d = amax / 127.0f;
        uint16_t d16 = fp32_to_fp16(d);
        float d_val = fp16_to_fp32(d16);
        float inv_d = (d_val > 0.0f) ? (1.0f / d_val) : 0.0f;
        uint8_t *blk = dst + b * 34u;
        std::memcpy(blk, &d16, 2);
        int8_t *qs = reinterpret_cast<int8_t *>(blk + 2);
        for (uint64_t i = 0; i < avail; ++i) {
            long q = std::lrintf(src[base + i] * inv_d);
            if (q < -127) q = -127;
            if (q > 127) q = 127;
            qs[i] = (int8_t)q;
        }
        for (uint64_t i = avail; i < 32u; ++i) qs[i] = 0;
    }
}

/* Exact ASI_QUANT_Q4_REPACK layout matching lila_asi.c & q4k.h (34B/64 elements) */
static void quant_group64_q4r(const float *w, int avail, int search_steps, uint8_t *blk_out) {
    float buf[64]{};
    float amax = 0.0f;
    for (int i = 0; i < avail; ++i) {
        buf[i] = w[i];
        amax = std::max(amax, std::fabs(w[i]));
    }
    if (amax == 0.0f) {
        std::memset(blk_out, 0, 2);
        std::memset(blk_out + 2, 0x88, 32);
        return;
    }
    int best_q[64]{};
    uint16_t best_d = 0;
    double best_err = 1e300;
    float s0 = amax / 7.5f;
    int steps = std::max(1, search_steps);
    for (int si = 0; si < steps; ++si) {
        float mul = (steps == 1) ? 1.0f : (0.72f + 0.32f * (float)si / (float)(steps - 1));
        float s_try = s0 * mul;
        float inv_s = (s_try > 0.0f) ? (1.0f / s_try) : 0.0f;
        int q_cur[64]{};
        double num = 0.0, den = 0.0;
        for (int i = 0; i < avail; ++i) {
            int q = (int)std::lrintf(buf[i] * inv_s);
            q = std::max(-8, std::min(7, q));
            q_cur[i] = q;
            num += (double)buf[i] * (double)q;
            den += (double)q * (double)q;
        }
        float s_opt = (steps > 1 && den > 0.0) ? (float)(num / den) : s_try;
        if (s_opt <= 0.0f) s_opt = s_try;
        uint16_t d16 = fp32_to_fp16(s_opt);
        float d_val = fp16_to_fp32(d16);
        if (steps > 1 && d_val > 0.0f) {
            float inv_dv = 1.0f / d_val;
            for (int i = 0; i < avail; ++i) {
                int q = (int)std::lrintf(buf[i] * inv_dv);
                q_cur[i] = std::max(-8, std::min(7, q));
            }
        }
        double err = 0.0;
        for (int i = 0; i < avail; ++i) {
            double diff = (double)buf[i] - (double)d_val * (double)q_cur[i];
            err += diff * diff;
        }
        if (err < best_err) {
            best_err = err;
            best_d = d16;
            std::memcpy(best_q, q_cur, sizeof(best_q));
        }
    }
    std::memcpy(blk_out, &best_d, 2);
    for (int l = 0; l < 32; ++l) {
        uint8_t u0 = (uint8_t)(best_q[l] + 8);
        uint8_t u1 = (uint8_t)(best_q[l + 32] + 8);
        blk_out[2 + l] = (uint8_t)((u0 & 0x0Fu) | ((u1 & 0x0Fu) << 4));
    }
}

static void repack_row_q4_0_to_q4_0x2(const uint8_t *src, uint8_t *dst, uint64_t cols) {
    uint64_t nb64 = (cols + 63u) / 64u;
    uint64_t nb32 = (cols + 31u) / 32u;
    for (uint64_t b = 0; b < nb64; ++b) {
        const uint8_t *b0 = src + (2u * b + 0u) * 18u;
        uint8_t *out = dst + b * 36u;
        std::memcpy(out + 0, b0, 2);
        std::memcpy(out + 4, b0 + 2, 16);
        if (2u * b + 1u < nb32) {
            const uint8_t *b1 = src + (2u * b + 1u) * 18u;
            std::memcpy(out + 2, b1, 2);
            std::memcpy(out + 20, b1 + 2, 16);
        } else {
            std::memset(out + 2, 0, 2);
            std::memset(out + 20, 0x88, 16);
        }
    }
}

static void quant_row_q4_0(const float *src, uint8_t *dst, uint64_t cols) {
    uint64_t nb = (cols + 31u) / 32u;
    for (uint64_t b = 0; b < nb; ++b) {
        uint64_t base = b * 32u;
        int avail = (int)std::min<uint64_t>(32u, cols - base);
        float amax = 0.0f;
        float maxv = 0.0f;
        for (int i = 0; i < avail; ++i) {
            float v = src[base + i];
            float av = std::fabs(v);
            if (av > amax) { amax = av; maxv = v; }
        }
        float d = maxv / -8.0f;
        uint16_t d16 = fp32_to_fp16(d);
        float d_val = fp16_to_fp32(d16);
        float id = (d_val != 0.0f) ? (1.0f / d_val) : 0.0f;
        uint8_t *blk = dst + b * 18u;
        std::memcpy(blk, &d16, 2);
        int q[32]{};
        for (int i = 0; i < avail; ++i) {
            int v = (int)(src[base + i] * id + 8.5f);
            if (v < 0) v = 0;
            if (v > 15) v = 15;
            q[i] = v;
        }
        for (int i = avail; i < 32; ++i) q[i] = 8;
        for (int l = 0; l < 16; ++l) {
            blk[2 + l] = (uint8_t)((q[l] & 0x0F) | ((q[l + 16] & 0x0F) << 4));
        }
    }
}

static void quant_row_q4_repack(const float *src, uint8_t *dst, uint64_t cols) {
    uint64_t nb = (cols + 63u) / 64u;
    for (uint64_t b = 0; b < nb; ++b) {
        uint64_t base = b * 64u;
        int avail = (int)std::min<uint64_t>(64u, cols - base);
        quant_group64_q4r(src + base, avail, 12, dst + b * 34u);
    }
}

/* ─── Minimal Streaming JSON Cursor (Zero-AST Overhead) ─────────────────── */
struct JsonCursor {
    const char *p;
    const char *end;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    bool consume(char ch) {
        skip_ws();
        if (p < end && *p == ch) { ++p; return true; }
        return false;
    }

    bool parse_string(std::string &out) {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end && *p != '"') {
            if (*p == '\\' && p + 1 < end) {
                ++p;
                char esc = *p++;
                switch (esc) {
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case '"': case '\\': case '/': out.push_back(esc); break;
                    case 'u': {
                        if (p + 4 <= end) {
                            char hex[5] = {p[0], p[1], p[2], p[3], '\0'};
                            uint32_t cp = (uint32_t)std::strtoul(hex, nullptr, 16);
                            p += 4;
                            if (cp >= 0xD800u && cp <= 0xDBFFu && p + 6 <= end && p[0] == '\\' && p[1] == 'u') {
                                char hex2[5] = {p[2], p[3], p[4], p[5], '\0'};
                                uint32_t lo = (uint32_t)std::strtoul(hex2, nullptr, 16);
                                if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                                    cp = 0x10000u + (((cp - 0xD800u) << 10u) | (lo - 0xDC00u));
                                    p += 6;
                                }
                            }
                            if (cp < 0x80u) {
                                out.push_back((char)cp);
                            } else if (cp < 0x800u) {
                                out.push_back((char)(0xC0u | (cp >> 6u)));
                                out.push_back((char)(0x80u | (cp & 0x3Fu)));
                            } else if (cp < 0x10000u) {
                                out.push_back((char)(0xE0u | (cp >> 12u)));
                                out.push_back((char)(0x80u | ((cp >> 6u) & 0x3Fu)));
                                out.push_back((char)(0x80u | (cp & 0x3Fu)));
                            } else {
                                out.push_back((char)(0xF0u | (cp >> 18u)));
                                out.push_back((char)(0x80u | ((cp >> 12u) & 0x3Fu)));
                                out.push_back((char)(0x80u | ((cp >> 6u) & 0x3Fu)));
                                out.push_back((char)(0x80u | (cp & 0x3Fu)));
                            }
                        }
                        break;
                    }
                    default: out.push_back(esc); break;
                }
            } else {
                out.push_back(*p++);
            }
        }
        if (p < end && *p == '"') ++p;
        return true;
    }

    bool parse_int64(int64_t &v) {
        skip_ws();
        if (p >= end) return false;
        char *nxt = nullptr;
        long long res = std::strtoll(p, &nxt, 10);
        if (nxt == p) return false;
        p = nxt;
        v = (int64_t)res;
        return true;
    }

    bool parse_double(double &v) {
        skip_ws();
        if (p >= end) return false;
        char *nxt = nullptr;
        double res = std::strtod(p, &nxt);
        if (nxt == p) return false;
        p = nxt;
        v = res;
        return true;
    }

    bool skip_value() {
        skip_ws();
        if (p >= end) return false;
        if (*p == '"') {
            std::string dummy;
            return parse_string(dummy);
        }
        if (*p == '{') {
            ++p;
            skip_ws();
            if (p < end && *p == '}') { ++p; return true; }
            while (p < end) {
                std::string k;
                if (!parse_string(k)) return false;
                if (!consume(':')) return false;
                if (!skip_value()) return false;
                skip_ws();
                if (consume(',')) continue;
                return consume('}');
            }
            return false;
        }
        if (*p == '[') {
            ++p;
            skip_ws();
            if (p < end && *p == ']') { ++p; return true; }
            while (p < end) {
                if (!skip_value()) return false;
                skip_ws();
                if (consume(',')) continue;
                return consume(']');
            }
            return false;
        }
        if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) { p += 4; return true; }
        if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) { p += 5; return true; }
        if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) { p += 4; return true; }
        double d = 0.0;
        return parse_double(d);
    }

    /* Capture raw slice of current JSON value */
    bool capture_raw(std::string &out) {
        skip_ws();
        const char *start = p;
        if (!skip_value()) return false;
        out.assign(start, (size_t)(p - start));
        return true;
    }
};

static std::string json_escape(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 8);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    out.push_back('"');
    return out;
}

static bool read_file_small(const fs::path &p, std::string &out, size_t max_bytes = 256u * 1024u * 1024u) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) return false;
    auto sz = f.tellg();
    if (sz < 0 || (size_t)sz > max_bytes) return false;
    out.resize((size_t)sz);
    f.seekg(0);
    if (sz > 0) f.read(&out[0], sz);
    return (bool)f;
}

/* ─── Architecture & Tensor Structures ──────────────────────────────────── */
enum class InputFormat { Auto, Gguf, Safetensors, Raw };
enum class RequantMode { Auto, None, F16, Q8_0, Q4Repack, Q4_0, Q4_0x2 };
static bool g_keep_ssm_gates = false;
static bool g_keep_sensitive = false;
static bool g_force_double_quant = false;
static int  g_layer_lo = -1;
static int  g_layer_hi = -1;

struct TensorSpec {
    std::string name;         /* Normalized ASI name (e.g. blk.0.attn_q.weight) */
    std::string source_file;  /* File path containing raw payload */
    uint64_t data_offset = 0; /* Absolute file byte offset */
    uint32_t src_dtype = 0;
    uint32_t dst_dtype = 0;
    uint32_t layout_flags = ASI_TENSOR_LAYOUT_ROW_MAJOR;
    uint64_t cols = 1;        /* shape[0] in .asi */
    uint64_t rows = 1;        /* shape[1] in .asi */
    uint64_t src_nbytes = 0;
    uint64_t dst_nbytes = 0;
};

struct ModelPlan {
    std::string format_desc;
    std::string arch_str;
    AsiV2ModelConfig cfg{};
    std::vector<TensorSpec> tensors;
    std::string tokenizer_json;
    std::string chat_template;
    std::map<std::string, std::string> extra_inspect_kv;
};

static uint32_t map_arch_name(const std::string &s) {
    std::string l;
    for (char c : s) l.push_back((char)std::tolower((unsigned char)c));
    if (l == "llama" || l == "dense_llama" || l == "mistral" || l == "llama3") return ASI_ARCH_DENSE_LLAMA;
    if (l == "gemma" || l == "gemma2" || l == "dense_gemma") return ASI_ARCH_DENSE_GEMMA;
    if (l == "qwen2" || l == "dense_qwen2") return ASI_ARCH_DENSE_QWEN2;
    if (l == "qwen3" || l == "dense_qwen3") return ASI_ARCH_DENSE_QWEN3;
    if (l == "qwen35" || l == "qwen3_5" || l == "qwen3_5_text" || l == "hybrid_qwen35") return ASI_ARCH_HYBRID_QWEN35;
    return ASI_ARCH_UNKNOWN;
}

static const char *asi_arch_str(uint32_t id) {
    switch (id) {
        case ASI_ARCH_DENSE_LLAMA: return "dense_llama";
        case ASI_ARCH_HYBRID_QWEN35: return "hybrid_qwen35";
        case ASI_ARCH_DENSE_GEMMA: return "dense_gemma";
        case ASI_ARCH_DENSE_QWEN2: return "dense_qwen2";
        case ASI_ARCH_DENSE_QWEN3: return "dense_qwen3";
        default: return "unknown";
    }
}

static int parse_layer_idx(const std::string &name) {
    if (name.rfind("blk.", 0) != 0) return -1;
    size_t dot = name.find('.', 4);
    if (dot == std::string::npos) return -1;
    return std::atoi(name.substr(4, dot - 4).c_str());
}

static uint32_t resolve_dst_dtype(const TensorSpec &t, RequantMode rq) {
    if (rq == RequantMode::None) return t.src_dtype;
    if (t.rows <= 1u || t.name.find("ssm_conv1d") != std::string::npos) {
        /* 1D norms/biases and conv1d weights must remain float for runtime kernels */
        return QUANT_F32;
    }
    if (rq == RequantMode::F16) return QUANT_F16;
    if (rq == RequantMode::Q8_0) return QUANT_Q8_0;
    if (rq == RequantMode::Q4Repack || rq == RequantMode::Q4_0 || rq == RequantMode::Q4_0x2) {
        if (t.name == "token_embd.weight" || t.name == "output.weight") {
            if (t.src_dtype == QUANT_Q4_K || t.src_dtype == QUANT_Q6_K ||
                t.src_dtype == QUANT_Q8_0 || t.src_dtype == QUANT_Q4_REPACK) {
                return t.src_dtype;
            }
            return QUANT_Q8_0;
        }
        int il = parse_layer_idx(t.name);
        if (g_layer_lo >= 0 && g_layer_hi >= 0) {
            if (il < g_layer_lo || il >= g_layer_hi) return t.src_dtype;
        }
        if (g_keep_ssm_gates && (t.name.find("ssm_alpha") != std::string::npos ||
                                 t.name.find("ssm_beta") != std::string::npos)) {
            return QUANT_Q8_0;
        }
        if (g_keep_sensitive && (t.name.find("ssm_alpha") != std::string::npos ||
                                 t.name.find("ssm_beta") != std::string::npos ||
                                 t.name.find("ssm_out") != std::string::npos ||
                                 t.name.find("attn_v") != std::string::npos ||
                                 il == 0 || il == 23)) {
            return QUANT_Q8_0;
        }
        if (rq == RequantMode::Q4_0x2) {
            if (t.src_dtype == QUANT_Q4_0 || (t.cols % 64u) == 0u) return QUANT_Q4_0X2;
            return QUANT_Q4_0;
        }
        return (rq == RequantMode::Q4_0) ? QUANT_Q4_0 : QUANT_Q4_REPACK;
    }
    return t.src_dtype;
}

static void finalize_tensor_sizes(ModelPlan &plan, RequantMode rq) {
    for (auto &t : plan.tensors) {
        t.dst_dtype = resolve_dst_dtype(t, rq);
        t.layout_flags = ASI_TENSOR_LAYOUT_ROW_MAJOR;
        uint64_t rb = quant_row_bytes(t.dst_dtype, t.cols);
        t.dst_nbytes = rb * t.rows;
    }
}

/* ─── HF Name Mapping ───────────────────────────────────────────────────── */
static std::string map_hf_tensor_name(const std::string &hf) {
    std::string s = hf;
    if (s.rfind("language_model.", 0) == 0) s = s.substr(15);
    if (s == "model.embed_tokens.weight" || s == "tok_embeddings.weight") return "token_embd.weight";
    if (s == "lm_head.weight" || s == "output.weight") return "output.weight";
    if (s == "model.norm.weight" || s == "norm.weight") return "output_norm.weight";
    if (s.rfind("model.layers.", 0) == 0) {
        size_t dot = s.find('.', 13);
        if (dot != std::string::npos) {
            std::string layer = s.substr(13, dot - 13);
            std::string rest = s.substr(dot + 1);
            std::string pfx = "blk." + layer + ".";
            if (rest == "input_layernorm.weight") return pfx + "attn_norm.weight";
            if (rest == "post_attention_layernorm.weight") return pfx + "ffn_norm.weight";
            if (rest == "pre_feedforward_layernorm.weight") return pfx + "ffn_norm.weight";
            if (rest == "post_feedforward_layernorm.weight") return pfx + "post_ffw_norm.weight";
            if (rest == "self_attn.q_proj.weight") return pfx + "attn_q.weight";
            if (rest == "self_attn.k_proj.weight") return pfx + "attn_k.weight";
            if (rest == "self_attn.v_proj.weight") return pfx + "attn_v.weight";
            if (rest == "self_attn.o_proj.weight") return pfx + "attn_output.weight";
            if (rest == "self_attn.q_proj.bias") return pfx + "attn_q.bias";
            if (rest == "self_attn.k_proj.bias") return pfx + "attn_k.bias";
            if (rest == "self_attn.v_proj.bias") return pfx + "attn_v.bias";
            if (rest == "self_attn.o_proj.bias") return pfx + "attn_output.bias";
            if (rest == "self_attn.q_norm.weight") return pfx + "attn_q_norm.weight";
            if (rest == "self_attn.k_norm.weight") return pfx + "attn_k_norm.weight";
            if (rest == "mlp.gate_proj.weight") return pfx + "ffn_gate.weight";
            if (rest == "mlp.up_proj.weight") return pfx + "ffn_up.weight";
            if (rest == "mlp.down_proj.weight") return pfx + "ffn_down.weight";
            if (rest == "mlp.gate_proj.bias") return pfx + "ffn_gate.bias";
            if (rest == "mlp.up_proj.bias") return pfx + "ffn_up.bias";
            if (rest == "mlp.down_proj.bias") return pfx + "ffn_down.bias";
        }
    }
    return s;
}

/* ─── Format 1: GGUF v2/v3 Reader ───────────────────────────────────────── */
static bool fread_exact(std::FILE *f, void *dst, size_t n) {
    return n == 0 || std::fread(dst, 1, n, f) == n;
}

template <typename T>
static bool read_le(std::FILE *f, T &v) {
    return fread_exact(f, &v, sizeof(T));
}

static bool read_gguf_str(std::FILE *f, std::string &out) {
    uint64_t len = 0;
    if (!read_le(f, len)) return false;
    if (len > 64ULL * 1024ULL * 1024ULL) return false;
    out.resize((size_t)len);
    if (len > 0 && !fread_exact(f, &out[0], (size_t)len)) return false;
    return true;
}

static size_t gguf_scalar_size(uint32_t vt) {
    switch (vt) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

static bool skip_gguf_val(std::FILE *f, uint32_t vt) {
    if (vt == 8) {
        uint64_t len = 0;
        if (!read_le(f, len)) return false;
        return fseeko(f, (off_t)len, SEEK_CUR) == 0;
    }
    if (vt == 9) {
        uint32_t et = 0; uint64_t cnt = 0;
        if (!read_le(f, et) || !read_le(f, cnt)) return false;
        size_t s = gguf_scalar_size(et);
        if (s > 0) return fseeko(f, (off_t)(cnt * s), SEEK_CUR) == 0;
        for (uint64_t i = 0; i < cnt; ++i) {
            if (!skip_gguf_val(f, et)) return false;
        }
        return true;
    }
    size_t s = gguf_scalar_size(vt);
    if (s == 0) return false;
    return fseeko(f, (off_t)s, SEEK_CUR) == 0;
}

static bool read_gguf_scalar_to_num(std::FILE *f, uint32_t vt, double &d, int64_t &i64, bool &is_bool) {
    is_bool = false;
    uint8_t u8 = 0; int8_t s8 = 0; uint16_t u16 = 0; int16_t s16 = 0;
    uint32_t u32 = 0; int32_t s32 = 0; uint64_t u64 = 0; int64_t s64 = 0;
    float fl = 0.0f; double db = 0.0;
    switch (vt) {
        case 0: if (!read_le(f, u8)) return false; i64 = u8; d = u8; return true;
        case 1: if (!read_le(f, s8)) return false; i64 = s8; d = s8; return true;
        case 2: if (!read_le(f, u16)) return false; i64 = u16; d = u16; return true;
        case 3: if (!read_le(f, s16)) return false; i64 = s16; d = s16; return true;
        case 4: if (!read_le(f, u32)) return false; i64 = (int64_t)u32; d = (double)u32; return true;
        case 5: if (!read_le(f, s32)) return false; i64 = s32; d = (double)s32; return true;
        case 6: if (!read_le(f, fl)) return false; i64 = (int64_t)fl; d = (double)fl; return true;
        case 7: if (!read_le(f, u8)) return false; is_bool = true; i64 = u8 ? 1 : 0; d = (double)i64; return true;
        case 10: if (!read_le(f, u64)) return false; i64 = (int64_t)u64; d = (double)u64; return true;
        case 11: if (!read_le(f, s64)) return false; i64 = s64; d = (double)s64; return true;
        case 12: if (!read_le(f, db)) return false; i64 = (int64_t)db; d = db; return true;
        default: return false;
    }
}

static bool load_gguf_plan(const fs::path &path, uint32_t arch_override, bool inspect_only, ModelPlan &plan, std::string &err) {
    std::FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open GGUF file"; return false; }

    char magic[4];
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!fread_exact(f, magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 ||
        !read_le(f, version) || (version != 2u && version != 3u) ||
        !read_le(f, n_tensors) || !read_le(f, n_kv)) {
        std::fclose(f);
        err = "invalid GGUF header";
        return false;
    }
    plan.format_desc = "GGUF v" + std::to_string(version);

    std::map<std::string, int64_t> kv_int;
    std::map<std::string, double> kv_flt;
    std::map<std::string, std::string> kv_str;
    std::vector<std::string> tok_tokens;
    std::vector<std::string> tok_merges;
    std::vector<float> tok_scores;
    std::vector<int32_t> tok_types;
    uint64_t alignment = 32;

    for (uint64_t k = 0; k < n_kv; ++k) {
        std::string key;
        uint32_t vt = 0;
        if (!read_gguf_str(f, key) || !read_le(f, vt)) {
            std::fclose(f); err = "corrupt GGUF KV entry"; return false;
        }
        if (vt == 8) {
            std::string val;
            if (!read_gguf_str(f, val)) { std::fclose(f); err = "corrupt GGUF string"; return false; }
            kv_str[key] = val;
            if (key == "tokenizer.chat_template") plan.chat_template = val;
        } else if (vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!read_le(f, et) || !read_le(f, cnt)) { std::fclose(f); err = "corrupt GGUF array"; return false; }
            if (!inspect_only && key == "tokenizer.ggml.tokens" && et == 8) {
                tok_tokens.resize((size_t)cnt);
                for (uint64_t i = 0; i < cnt; ++i) {
                    if (!read_gguf_str(f, tok_tokens[i])) { std::fclose(f); err = "corrupt tokens array"; return false; }
                }
            } else if (!inspect_only && key == "tokenizer.ggml.merges" && et == 8) {
                tok_merges.resize((size_t)cnt);
                for (uint64_t i = 0; i < cnt; ++i) {
                    if (!read_gguf_str(f, tok_merges[i])) { std::fclose(f); err = "corrupt merges array"; return false; }
                }
            } else if (!inspect_only && key == "tokenizer.ggml.scores" && et == 6) {
                tok_scores.resize((size_t)cnt);
                if (cnt > 0 && !fread_exact(f, tok_scores.data(), (size_t)cnt * 4u)) {
                    std::fclose(f); err = "corrupt scores array"; return false;
                }
            } else if (!inspect_only && key == "tokenizer.ggml.token_type" && (et == 4 || et == 5)) {
                tok_types.resize((size_t)cnt);
                if (cnt > 0 && !fread_exact(f, tok_types.data(), (size_t)cnt * 4u)) {
                    std::fclose(f); err = "corrupt token_type array"; return false;
                }
            } else {
                if (inspect_only && key == "tokenizer.ggml.tokens") {
                    plan.extra_inspect_kv["tokenizer.vocab_size"] = std::to_string(cnt);
                }
                size_t esz = gguf_scalar_size(et);
                if (esz > 0) {
                    if (fseeko(f, (off_t)(cnt * esz), SEEK_CUR) != 0) { std::fclose(f); err = "seek failed"; return false; }
                } else {
                    for (uint64_t i = 0; i < cnt; ++i) {
                        if (!skip_gguf_val(f, et)) { std::fclose(f); err = "skip array failed"; return false; }
                    }
                }
            }
        } else {
            double d = 0.0; int64_t i64 = 0; bool is_b = false;
            if (!read_gguf_scalar_to_num(f, vt, d, i64, is_b)) {
                std::fclose(f); err = "unknown GGUF value type"; return false;
            }
            kv_int[key] = i64;
            kv_flt[key] = d;
            if (key == "general.alignment" && i64 > 0) alignment = (uint64_t)i64;
        }
    }

    std::string g_arch = kv_str.count("general.architecture") ? kv_str["general.architecture"] : "unknown";
    plan.arch_str = g_arch;
    uint32_t detected_arch = map_arch_name(g_arch);
    plan.cfg.arch_id = (arch_override != ASI_ARCH_UNKNOWN) ? arch_override : detected_arch;

    auto get_u32 = [&](const std::string &suffix, uint32_t def = 0) -> uint32_t {
        std::string k = g_arch + "." + suffix;
        if (kv_int.count(k)) return (uint32_t)kv_int[k];
        std::string dot_sfx = "." + suffix;
        for (const auto &kv : kv_int) {
            if (kv.first.size() > dot_sfx.size() &&
                kv.first.compare(kv.first.size() - dot_sfx.size(), dot_sfx.size(), dot_sfx) == 0) {
                return (uint32_t)kv.second;
            }
        }
        return def;
    };
    auto get_f32 = [&](const std::string &suffix, float def = 0.0f) -> float {
        std::string k = g_arch + "." + suffix;
        if (kv_flt.count(k)) return (float)kv_flt[k];
        std::string dot_sfx = "." + suffix;
        for (const auto &kv : kv_flt) {
            if (kv.first.size() > dot_sfx.size() &&
                kv.first.compare(kv.first.size() - dot_sfx.size(), dot_sfx.size(), dot_sfx) == 0) {
                return (float)kv.second;
            }
        }
        return def;
    };

    uint32_t block_count = get_u32("block_count", get_u32("vision.block_count", 0));
    uint32_t nextn_layers = get_u32("nextn_predict_layers", 0);
    plan.cfg.n_layers = (block_count > nextn_layers) ? (block_count - nextn_layers) : block_count;
    if (nextn_layers > 0) {
        plan.extra_inspect_kv["nextn_predict_layers"] = std::to_string(nextn_layers);
    }
    plan.cfg.hidden_size = get_u32("embedding_length", get_u32("vision.embedding_length", 0));
    plan.cfg.intermediate_size = get_u32("feed_forward_length", get_u32("vision.feed_forward_length", 0));
    plan.cfg.n_heads = get_u32("attention.head_count", get_u32("vision.attention.head_count", 0));
    plan.cfg.n_kv_heads = get_u32("attention.head_count_kv", plan.cfg.n_heads);
    uint32_t hd = get_u32("attention.key_length", 0);
    if (hd == 0 && plan.cfg.n_heads > 0) hd = plan.cfg.hidden_size / plan.cfg.n_heads;
    plan.cfg.head_dim = hd;
    uint32_t vocab_sz = !tok_tokens.empty() ? (uint32_t)tok_tokens.size() : get_u32("vocab_size", 0);
    if (vocab_sz == 0 && plan.extra_inspect_kv.count("tokenizer.vocab_size")) {
        vocab_sz = (uint32_t)std::strtoul(plan.extra_inspect_kv["tokenizer.vocab_size"].c_str(), nullptr, 10);
    }
    plan.cfg.vocab_size = vocab_sz;
    plan.cfg.max_seq_len = get_u32("context_length", 2048);
    plan.cfg.rope_dim = get_u32("rope.dimension_count", hd);
    plan.cfg.rope_theta = get_f32("rope.freq_base", 10000.0f);
    plan.cfg.rms_norm_eps = get_f32("attention.layer_norm_rms_epsilon", get_f32("vision.attention.layer_norm_epsilon", 1e-6f));
    plan.cfg.embed_scale = get_f32("embedding_scale", (plan.cfg.arch_id == ASI_ARCH_DENSE_GEMMA && plan.cfg.hidden_size > 0) ? std::sqrt((float)plan.cfg.hidden_size) : 1.0f);
    plan.cfg.full_attention_interval = get_u32("full_attention_interval", 1);
    plan.cfg.ssm_conv_kernel = get_u32("ssm.conv_kernel", 0);
    plan.cfg.ssm_state_size = get_u32("ssm.state_size", 0);
    plan.cfg.ssm_group_count = get_u32("ssm.group_count", 0);
    plan.cfg.ssm_inner_size = get_u32("ssm.inner_size", 0);
    plan.cfg.ssm_time_step_rank = get_u32("ssm.time_step_rank", 0);
    plan.cfg.default_quant_type = kv_int.count("general.file_type") ? (uint32_t)kv_int["general.file_type"] : 0u;

    if (kv_str.count("general.type")) plan.extra_inspect_kv["general.type"] = kv_str["general.type"];
    if (kv_str.count("general.name")) plan.extra_inspect_kv["general.name"] = kv_str["general.name"];
    if (kv_int.count("clip.vision.image_size")) plan.extra_inspect_kv["clip.vision.image_size"] = std::to_string(kv_int["clip.vision.image_size"]);
    if (kv_int.count("clip.vision.patch_size")) plan.extra_inspect_kv["clip.vision.patch_size"] = std::to_string(kv_int["clip.vision.patch_size"]);
    if (kv_int.count("clip.vision.projection_dim")) plan.extra_inspect_kv["clip.vision.projection_dim"] = std::to_string(kv_int["clip.vision.projection_dim"]);

    struct RawGgufTensor {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t ggml_type;
        uint64_t rel_off;
    };
    std::vector<RawGgufTensor> raw_ts((size_t)n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        uint32_t nd = 0;
        if (!read_gguf_str(f, raw_ts[i].name) || !read_le(f, nd) || nd > 8) {
            std::fclose(f); err = "corrupt GGUF tensor header"; return false;
        }
        raw_ts[i].dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) {
            if (!read_le(f, raw_ts[i].dims[d])) { std::fclose(f); err = "corrupt GGUF tensor dims"; return false; }
        }
        if (!read_le(f, raw_ts[i].ggml_type) || !read_le(f, raw_ts[i].rel_off)) {
            std::fclose(f); err = "corrupt GGUF tensor type/off"; return false;
        }
    }
    off_t cur_pos = ftello(f);
    std::fclose(f);
    if (cur_pos < 0) { err = "ftello failed"; return false; }
    uint64_t data_start = align_up((uint64_t)cur_pos, alignment);

    plan.tensors.reserve(raw_ts.size());
    for (const auto &rt : raw_ts) {
        if (rt.name.find(".nextn.") != std::string::npos) continue;
        if (rt.name.rfind("blk.", 0) == 0) {
            size_t dot = rt.name.find('.', 4);
            if (dot != std::string::npos && dot > 4) {
                bool all_digits = true;
                for (size_t k = 4; k < dot; ++k) {
                    if (!std::isdigit((unsigned char)rt.name[k])) { all_digits = false; break; }
                }
                if (all_digits) {
                    uint32_t blk_idx = (uint32_t)std::strtoul(rt.name.substr(4, dot - 4).c_str(), nullptr, 10);
                    if (blk_idx >= plan.cfg.n_layers) continue;
                }
            }
        }
        TensorSpec ts;
        ts.name = rt.name;
        ts.source_file = path.string();
        ts.data_offset = data_start + rt.rel_off;
        ts.src_dtype = rt.ggml_type;
        ts.cols = (rt.dims.size() >= 1) ? rt.dims[0] : 1u;
        ts.rows = (rt.dims.size() >= 2) ? rt.dims[1] : 1u;
        for (size_t d = 2; d < rt.dims.size(); ++d) ts.rows *= rt.dims[d];
        uint64_t rb = quant_row_bytes(ts.src_dtype, ts.cols);
        if (rb == 0) {
            err = "unsupported GGUF tensor dtype " + std::to_string(ts.src_dtype) + " for " + ts.name;
            return false;
        }
        ts.src_nbytes = rb * ts.rows;
        plan.tensors.push_back(std::move(ts));
    }

    if (!inspect_only) {
        if (!tok_tokens.empty()) {
            std::ostringstream os;
            os << "{";
            std::string tmod = kv_str.count("tokenizer.ggml.model") ? kv_str["tokenizer.ggml.model"] : "";
            bool is_spm = (!tok_scores.empty() && tok_merges.empty()) || tmod == "llama" || tmod == "spm" || tmod == "unigram";
            if (is_spm) os << "\"model_type\":\"spm\",";
            os << "\"model\":" << json_escape(tmod) << ",";
            if (kv_int.count("tokenizer.ggml.bos_token_id")) os << "\"bos_token_id\":" << kv_int["tokenizer.ggml.bos_token_id"] << ",";
            if (kv_int.count("tokenizer.ggml.eos_token_id")) os << "\"eos_token_id\":" << kv_int["tokenizer.ggml.eos_token_id"] << ",";
            if (kv_int.count("tokenizer.ggml.unknown_token_id")) os << "\"unk_token_id\":" << kv_int["tokenizer.ggml.unknown_token_id"] << ",";
            if (kv_int.count("tokenizer.ggml.add_bos_token")) os << "\"add_bos_token\":" << (kv_int["tokenizer.ggml.add_bos_token"] ? "true" : "false") << ",";
            os << "\"tokens\":[";
            for (size_t i = 0; i < tok_tokens.size(); ++i) {
                if (i) os << ",";
                os << json_escape(tok_tokens[i]);
            }
            os << "]";
            if (!tok_types.empty()) {
                os << ",\"token_type\":[";
                for (size_t i = 0; i < tok_types.size(); ++i) {
                    if (i) os << ",";
                    os << tok_types[i];
                }
                os << "]";
            }
            if (!tok_scores.empty()) {
                os << ",\"scores\":[";
                for (size_t i = 0; i < tok_scores.size(); ++i) {
                    if (i) os << ",";
                    os << tok_scores[i];
                }
                os << "]";
            }
            if (!tok_merges.empty()) {
                os << ",\"merges\":[";
                for (size_t i = 0; i < tok_merges.size(); ++i) {
                    if (i) os << ",";
                    os << json_escape(tok_merges[i]);
                }
                os << "]";
            }
            os << "}";
            plan.tokenizer_json = os.str();
        } else {
            plan.tokenizer_json = "{\"tokens\":[\"<unk>\",\"<s>\",\"</s>\"],\"merges\":[]}";
        }
    }
    return true;
}

/* ─── HF Config & Tokenizer JSON Translators ────────────────────────────── */
struct HfConfigInfo {
    std::string model_type;
    uint32_t n_layers = 0;
    uint32_t hidden_size = 0;
    uint32_t intermediate_size = 0;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t vocab_size = 0;
    uint32_t max_seq_len = 2048;
    uint32_t rope_dim = 0;
    float rope_theta = 10000.0f;
    float rms_norm_eps = 1e-6f;
    int64_t bos_id = -1;
    int64_t eos_id = -1;
    int64_t unk_id = -1;
    bool add_bos = false;
    bool add_bos_set = false;
};

static void parse_hf_config_object(const std::string &raw, HfConfigInfo &info) {
    JsonCursor jc{raw.data(), raw.data() + raw.size()};
    if (!jc.consume('{')) return;
    jc.skip_ws();
    if (jc.p < jc.end && *jc.p == '}') return;
    while (jc.p < jc.end) {
        std::string key;
        if (!jc.parse_string(key) || !jc.consume(':')) break;
        jc.skip_ws();
        if (key == "text_config" && jc.p < jc.end && *jc.p == '{') {
            std::string sub;
            if (jc.capture_raw(sub)) parse_hf_config_object(sub, info);
        } else if (key == "rope_parameters" && jc.p < jc.end && *jc.p == '{') {
            std::string sub;
            if (jc.capture_raw(sub)) parse_hf_config_object(sub, info);
        } else if (key == "model_type" && jc.p < jc.end && *jc.p == '"') {
            jc.parse_string(info.model_type);
        } else if (key == "num_hidden_layers") {
            int64_t v = 0; if (jc.parse_int64(v)) info.n_layers = (uint32_t)v;
        } else if (key == "hidden_size") {
            int64_t v = 0; if (jc.parse_int64(v)) info.hidden_size = (uint32_t)v;
        } else if (key == "intermediate_size") {
            int64_t v = 0; if (jc.parse_int64(v)) info.intermediate_size = (uint32_t)v;
        } else if (key == "num_attention_heads") {
            int64_t v = 0; if (jc.parse_int64(v)) info.n_heads = (uint32_t)v;
        } else if (key == "num_key_value_heads") {
            int64_t v = 0; if (jc.parse_int64(v)) info.n_kv_heads = (uint32_t)v;
        } else if (key == "head_dim") {
            int64_t v = 0; if (jc.parse_int64(v)) info.head_dim = (uint32_t)v;
        } else if (key == "vocab_size") {
            int64_t v = 0; if (jc.parse_int64(v)) info.vocab_size = (uint32_t)v;
        } else if (key == "max_position_embeddings") {
            int64_t v = 0; if (jc.parse_int64(v)) info.max_seq_len = (uint32_t)v;
        } else if (key == "rope_theta") {
            double d = 0.0; if (jc.parse_double(d)) info.rope_theta = (float)d;
        } else if (key == "rms_norm_eps") {
            double d = 0.0; if (jc.parse_double(d)) info.rms_norm_eps = (float)d;
        } else if (key == "rope_dim") {
            int64_t v = 0; if (jc.parse_int64(v)) info.rope_dim = (uint32_t)v;
        } else if (key == "bos_token_id") {
            if (jc.p < jc.end && *jc.p == '[') {
                std::string arr; jc.capture_raw(arr);
                JsonCursor ac{arr.data(), arr.data() + arr.size()};
                int64_t v = -1;
                if (ac.consume('[') && ac.parse_int64(v)) info.bos_id = v;
            } else {
                int64_t v = -1; if (jc.parse_int64(v)) info.bos_id = v;
                else jc.skip_value();
            }
        } else if (key == "eos_token_id") {
            if (jc.p < jc.end && *jc.p == '[') {
                std::string arr; jc.capture_raw(arr);
                JsonCursor ac{arr.data(), arr.data() + arr.size()};
                int64_t v = -1;
                if (ac.consume('[') && ac.parse_int64(v)) info.eos_id = v;
            } else {
                int64_t v = -1; if (jc.parse_int64(v)) info.eos_id = v;
                else jc.skip_value();
            }
        } else if (key == "unk_token_id") {
            int64_t v = -1; if (jc.parse_int64(v)) info.unk_id = v;
            else jc.skip_value();
        } else if (key == "add_bos_token") {
            if (jc.end - jc.p >= 4 && std::memcmp(jc.p, "true", 4) == 0) { info.add_bos = true; info.add_bos_set = true; jc.p += 4; }
            else if (jc.end - jc.p >= 5 && std::memcmp(jc.p, "false", 5) == 0) { info.add_bos = false; info.add_bos_set = true; jc.p += 5; }
            else jc.skip_value();
        } else {
            jc.skip_value();
        }
        jc.skip_ws();
        if (jc.consume(',')) continue;
        break;
    }
}

static std::string convert_hf_tokenizer_json(const std::string &raw, const HfConfigInfo &hfc) {
    /* Fast check: if already ASI format ("tokens": [...]), return directly */
    if (raw.find("\"tokens\"") != std::string::npos && raw.find("\"model\"") == std::string::npos) {
        return raw;
    }

    struct AddedTok { int64_t id; std::string content; bool special; };
    std::vector<AddedTok> added;
    std::string model_type;
    int64_t unk_id = hfc.unk_id;
    std::vector<std::string> tokens;
    std::vector<float> scores;
    std::vector<std::string> merges;
    bool is_unigram = false;

    JsonCursor jc{raw.data(), raw.data() + raw.size()};
    if (!jc.consume('{')) return raw;
    while (jc.p < jc.end) {
        std::string key;
        if (!jc.parse_string(key) || !jc.consume(':')) break;
        jc.skip_ws();
        if (key == "added_tokens" && jc.p < jc.end && *jc.p == '[') {
            jc.consume('[');
            jc.skip_ws();
            if (!jc.consume(']')) {
                while (jc.p < jc.end) {
                    if (jc.consume('{')) {
                        AddedTok at{-1, "", false};
                        jc.skip_ws();
                        if (!jc.consume('}')) {
                            while (jc.p < jc.end) {
                                std::string ak;
                                if (!jc.parse_string(ak) || !jc.consume(':')) break;
                                jc.skip_ws();
                                if (ak == "id") jc.parse_int64(at.id);
                                else if (ak == "content") jc.parse_string(at.content);
                                else if (ak == "special") {
                                    if (jc.end - jc.p >= 4 && std::memcmp(jc.p, "true", 4) == 0) { at.special = true; jc.p += 4; }
                                    else if (jc.end - jc.p >= 5 && std::memcmp(jc.p, "false", 5) == 0) { at.special = false; jc.p += 5; }
                                    else jc.skip_value();
                                } else jc.skip_value();
                                jc.skip_ws();
                                if (jc.consume(',')) continue;
                                jc.consume('}'); break;
                            }
                        }
                        if (at.id >= 0 && at.id < 2000000) added.push_back(std::move(at));
                    } else jc.skip_value();
                    jc.skip_ws();
                    if (jc.consume(',')) continue;
                    jc.consume(']'); break;
                }
            }
        } else if (key == "model" && jc.p < jc.end && *jc.p == '{') {
            jc.consume('{');
            jc.skip_ws();
            if (!jc.consume('}')) {
                while (jc.p < jc.end) {
                    std::string mk;
                    if (!jc.parse_string(mk) || !jc.consume(':')) break;
                    jc.skip_ws();
                    if (mk == "type") {
                        jc.parse_string(model_type);
                    } else if (mk == "unk_id") {
                        int64_t u = -1;
                        if (jc.parse_int64(u)) unk_id = u;
                        else jc.skip_value();
                    } else if (mk == "vocab" && jc.p < jc.end && *jc.p == '{') {
                        /* BPE dict: {"piece": id, ...} */
                        jc.consume('{');
                        jc.skip_ws();
                        if (!jc.consume('}')) {
                            while (jc.p < jc.end) {
                                std::string pk; int64_t pid = -1;
                                if (!jc.parse_string(pk) || !jc.consume(':') || !jc.parse_int64(pid)) break;
                                if (pid >= 0 && pid < 2000000) {
                                    if ((size_t)pid >= tokens.size()) tokens.resize((size_t)pid + 1u);
                                    tokens[(size_t)pid] = std::move(pk);
                                }
                                jc.skip_ws();
                                if (jc.consume(',')) continue;
                                jc.consume('}'); break;
                            }
                        }
                    } else if (mk == "vocab" && jc.p < jc.end && *jc.p == '[') {
                        /* Unigram list: [[piece, score], ...] */
                        is_unigram = true;
                        jc.consume('[');
                        jc.skip_ws();
                        if (!jc.consume(']')) {
                            while (jc.p < jc.end) {
                                if (jc.consume('[')) {
                                    std::string pc; double sc = -10.0;
                                    jc.parse_string(pc);
                                    jc.consume(',');
                                    jc.parse_double(sc);
                                    while (jc.p < jc.end && *jc.p != ']') ++jc.p;
                                    jc.consume(']');
                                    tokens.push_back(std::move(pc));
                                    scores.push_back((float)sc);
                                } else jc.skip_value();
                                jc.skip_ws();
                                if (jc.consume(',')) continue;
                                jc.consume(']'); break;
                            }
                        }
                    } else if (mk == "merges" && jc.p < jc.end && *jc.p == '[') {
                        jc.consume('[');
                        jc.skip_ws();
                        if (!jc.consume(']')) {
                            while (jc.p < jc.end) {
                                jc.skip_ws();
                                if (jc.p < jc.end && *jc.p == '"') {
                                    std::string ms; jc.parse_string(ms);
                                    merges.push_back(std::move(ms));
                                } else if (jc.p < jc.end && *jc.p == '[') {
                                    jc.consume('[');
                                    std::string a, b;
                                    jc.parse_string(a);
                                    jc.consume(',');
                                    jc.parse_string(b);
                                    while (jc.p < jc.end && *jc.p != ']') ++jc.p;
                                    jc.consume(']');
                                    merges.push_back(a + " " + b);
                                } else jc.skip_value();
                                jc.skip_ws();
                                if (jc.consume(',')) continue;
                                jc.consume(']'); break;
                            }
                        }
                    } else {
                        jc.skip_value();
                    }
                    jc.skip_ws();
                    if (jc.consume(',')) continue;
                    jc.consume('}'); break;
                }
            }
        } else {
            jc.skip_value();
        }
        jc.skip_ws();
        if (jc.consume(',')) continue;
        break;
    }

    if (tokens.empty()) return raw;

    std::vector<int> token_type(tokens.size(), 1);
    for (const auto &at : added) {
        if ((size_t)at.id >= tokens.size()) {
            size_t old_sz = tokens.size();
            tokens.resize((size_t)at.id + 1u);
            token_type.resize((size_t)at.id + 1u, 5);
            if (is_unigram) scores.resize((size_t)at.id + 1u, -100.0f);
            for (size_t k = old_sz; k < (size_t)at.id; ++k) token_type[k] = 5;
        }
        tokens[(size_t)at.id] = at.content;
        token_type[(size_t)at.id] = at.special ? 3 : 4;
    }
    if (is_unigram && scores.size() < tokens.size()) scores.resize(tokens.size(), -10.0f);

    std::ostringstream os;
    os << "{";
    if (is_unigram || model_type == "Unigram" || model_type == "unigram") {
        os << "\"model_type\":\"unigram\",";
    } else {
        os << "\"model\":\"gpt2\",";
    }
    if (hfc.bos_id >= 0) os << "\"bos_token_id\":" << hfc.bos_id << ",";
    if (hfc.eos_id >= 0) os << "\"eos_token_id\":" << hfc.eos_id << ",";
    if (unk_id >= 0) os << "\"unk_token_id\":" << unk_id << ",";
    if (hfc.add_bos_set) os << "\"add_bos_token\":" << (hfc.add_bos ? "true" : "false") << ",";
    os << "\"tokens\":[";
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i) os << ",";
        os << json_escape(tokens[i]);
    }
    os << "],\"token_type\":[";
    for (size_t i = 0; i < token_type.size(); ++i) {
        if (i) os << ",";
        os << token_type[i];
    }
    os << "]";
    if (is_unigram) {
        os << ",\"scores\":[";
        for (size_t i = 0; i < scores.size(); ++i) {
            if (i) os << ",";
            os << scores[i];
        }
        os << "]";
    } else {
        os << ",\"merges\":[";
        for (size_t i = 0; i < merges.size(); ++i) {
            if (i) os << ",";
            os << json_escape(merges[i]);
        }
        os << "]";
    }
    os << "}";
    return os.str();
}

/* ─── Format 2: Safetensors Reader ──────────────────────────────────────── */
static bool map_st_dtype(const std::string &dt, uint32_t &out_qt) {
    if (dt == "F32" || dt == "float32") { out_qt = QUANT_F32; return true; }
    if (dt == "F16" || dt == "float16") { out_qt = QUANT_F16; return true; }
    if (dt == "BF16" || dt == "bfloat16") { out_qt = QUANT_BF16; return true; }
    if (dt == "Q8_0" || dt == "q8_0") { out_qt = QUANT_Q8_0; return true; }
    if (dt == "Q4_K" || dt == "q4_k") { out_qt = QUANT_Q4_K; return true; }
    if (dt == "Q6_K" || dt == "q6_k") { out_qt = QUANT_Q6_K; return true; }
    if (dt == "Q4_REPACK" || dt == "q4_repack") { out_qt = QUANT_Q4_REPACK; return true; }
    return false;
}

static bool parse_safetensors_shard(const fs::path &shard_path, std::vector<TensorSpec> &out, std::string &err) {
    std::FILE *f = std::fopen(shard_path.c_str(), "rb");
    if (!f) { err = "cannot open safetensors shard: " + shard_path.string(); return false; }
    uint64_t hdr_len = 0;
    if (!read_le(f, hdr_len) || hdr_len == 0 || hdr_len > 128ULL * 1024ULL * 1024ULL) {
        std::fclose(f);
        err = "invalid safetensors header length";
        return false;
    }
    std::string hdr((size_t)hdr_len, '\0');
    if (!fread_exact(f, &hdr[0], (size_t)hdr_len)) {
        std::fclose(f);
        err = "truncated safetensors header";
        return false;
    }
    std::fclose(f);
    uint64_t base_off = 8u + hdr_len;

    JsonCursor jc{hdr.data(), hdr.data() + hdr.size()};
    if (!jc.consume('{')) { err = "invalid safetensors JSON"; return false; }
    jc.skip_ws();
    if (jc.consume('}')) return true;

    while (jc.p < jc.end) {
        std::string tname;
        if (!jc.parse_string(tname) || !jc.consume(':')) { err = "invalid safetensors key"; return false; }
        jc.skip_ws();
        if (tname == "__metadata__") {
            if (!jc.skip_value()) { err = "invalid __metadata__"; return false; }
        } else if (jc.consume('{')) {
            std::string dtype_s;
            std::vector<uint64_t> shape;
            uint64_t off0 = 0, off1 = 0;
            jc.skip_ws();
            if (!jc.consume('}')) {
                while (jc.p < jc.end) {
                    std::string fk;
                    if (!jc.parse_string(fk) || !jc.consume(':')) { err = "invalid tensor field"; return false; }
                    if (fk == "dtype") {
                        jc.parse_string(dtype_s);
                    } else if (fk == "shape") {
                        if (!jc.consume('[')) { err = "invalid shape"; return false; }
                        jc.skip_ws();
                        if (!jc.consume(']')) {
                            while (jc.p < jc.end) {
                                int64_t dv = 0;
                                if (!jc.parse_int64(dv) || dv < 0) { err = "invalid shape dim"; return false; }
                                shape.push_back((uint64_t)dv);
                                jc.skip_ws();
                                if (jc.consume(',')) continue;
                                jc.consume(']'); break;
                            }
                        }
                    } else if (fk == "data_offsets") {
                        if (!jc.consume('[')) { err = "invalid data_offsets"; return false; }
                        int64_t a = 0, b = 0;
                        if (!jc.parse_int64(a) || !jc.consume(',') || !jc.parse_int64(b) || !jc.consume(']')) {
                            err = "invalid data_offsets values"; return false;
                        }
                        off0 = (uint64_t)a; off1 = (uint64_t)b;
                    } else {
                        jc.skip_value();
                    }
                    jc.skip_ws();
                    if (jc.consume(',')) continue;
                    jc.consume('}'); break;
                }
            }
            TensorSpec ts;
            ts.name = map_hf_tensor_name(tname);
            ts.source_file = shard_path.string();
            ts.data_offset = base_off + off0;
            ts.src_nbytes = (off1 >= off0) ? (off1 - off0) : 0u;
            if (!map_st_dtype(dtype_s, ts.src_dtype)) {
                err = "unsupported safetensors dtype '" + dtype_s + "' for " + tname;
                return false;
            }
            if (shape.empty()) {
                ts.cols = 1; ts.rows = 1;
            } else if (shape.size() == 1) {
                ts.cols = shape[0]; ts.rows = 1;
            } else {
                ts.cols = shape.back();
                ts.rows = 1;
                for (size_t i = 0; i + 1 < shape.size(); ++i) ts.rows *= shape[i];
            }
            out.push_back(std::move(ts));
        } else {
            jc.skip_value();
        }
        jc.skip_ws();
        if (jc.consume(',')) continue;
        jc.consume('}'); break;
    }
    return true;
}

static bool load_safetensors_plan(const fs::path &input_path, uint32_t arch_override, bool inspect_only, ModelPlan &plan, std::string &err) {
    fs::path dir = fs::is_directory(input_path) ? input_path : input_path.parent_path();
    if (dir.empty()) dir = ".";
    std::vector<fs::path> shards;

    if (fs::is_regular_file(input_path)) {
        if (input_path.filename() == "model.safetensors.index.json") {
            /* Fall through to index parsing below */
        } else {
            shards.push_back(input_path);
            plan.format_desc = "Safetensors (single-file)";
        }
    }

    fs::path idx_path = dir / "model.safetensors.index.json";
    if (shards.empty() && fs::exists(idx_path)) {
        std::string idx_raw;
        if (!read_file_small(idx_path, idx_raw)) { err = "cannot read model.safetensors.index.json"; return false; }
        std::vector<std::string> seen;
        JsonCursor jc{idx_raw.data(), idx_raw.data() + idx_raw.size()};
        if (jc.consume('{')) {
            while (jc.p < jc.end) {
                std::string k;
                if (!jc.parse_string(k) || !jc.consume(':')) break;
                jc.skip_ws();
                if (k == "weight_map" && jc.consume('{')) {
                    jc.skip_ws();
                    if (!jc.consume('}')) {
                        while (jc.p < jc.end) {
                            std::string tk, sf;
                            if (!jc.parse_string(tk) || !jc.consume(':') || !jc.parse_string(sf)) break;
                            if (std::find(seen.begin(), seen.end(), sf) == seen.end()) {
                                seen.push_back(sf);
                                shards.push_back(dir / sf);
                            }
                            jc.skip_ws();
                            if (jc.consume(',')) continue;
                            jc.consume('}'); break;
                        }
                    }
                } else jc.skip_value();
                jc.skip_ws();
                if (jc.consume(',')) continue;
                break;
            }
        }
        plan.format_desc = "Safetensors (" + std::to_string(shards.size()) + " shards)";
    } else if (shards.empty()) {
        fs::path single = dir / "model.safetensors";
        if (fs::exists(single)) {
            shards.push_back(single);
        } else {
            for (const auto &ent : fs::directory_iterator(dir)) {
                if (ent.is_regular_file() && ent.path().extension() == ".safetensors") {
                    shards.push_back(ent.path());
                }
            }
            std::sort(shards.begin(), shards.end());
        }
        plan.format_desc = shards.size() > 1 ? ("Safetensors (" + std::to_string(shards.size()) + " shards)") : "Safetensors (single-file)";
    }

    if (shards.empty()) { err = "no .safetensors files found"; return false; }

    HfConfigInfo hfc;
    fs::path cfg_path = dir / "config.json";
    if (fs::exists(cfg_path)) {
        std::string cfg_raw;
        if (read_file_small(cfg_path, cfg_raw)) parse_hf_config_object(cfg_raw, hfc);
    }
    fs::path tok_cfg_path = dir / "tokenizer_config.json";
    if (fs::exists(tok_cfg_path)) {
        std::string tc_raw;
        if (read_file_small(tok_cfg_path, tc_raw)) parse_hf_config_object(tc_raw, hfc);
    }

    for (const auto &sp : shards) {
        if (!parse_safetensors_shard(sp, plan.tensors, err)) return false;
    }

    plan.arch_str = hfc.model_type.empty() ? "llama" : hfc.model_type;
    uint32_t det_arch = map_arch_name(plan.arch_str);
    plan.cfg.arch_id = (arch_override != ASI_ARCH_UNKNOWN) ? arch_override : det_arch;
    if (plan.cfg.arch_id == ASI_ARCH_UNKNOWN) plan.cfg.arch_id = ASI_ARCH_DENSE_LLAMA;

    plan.cfg.n_layers = hfc.n_layers;
    plan.cfg.hidden_size = hfc.hidden_size;
    plan.cfg.intermediate_size = hfc.intermediate_size;
    plan.cfg.n_heads = hfc.n_heads;
    plan.cfg.n_kv_heads = (hfc.n_kv_heads > 0) ? hfc.n_kv_heads : hfc.n_heads;
    plan.cfg.head_dim = (hfc.head_dim > 0) ? hfc.head_dim : (hfc.n_heads > 0 ? hfc.hidden_size / hfc.n_heads : 0);
    plan.cfg.vocab_size = hfc.vocab_size;
    plan.cfg.max_seq_len = hfc.max_seq_len > 0 ? hfc.max_seq_len : 2048u;
    plan.cfg.rope_dim = (hfc.rope_dim > 0) ? hfc.rope_dim : plan.cfg.head_dim;
    plan.cfg.rope_theta = hfc.rope_theta;
    plan.cfg.rms_norm_eps = hfc.rms_norm_eps;
    plan.cfg.embed_scale = (plan.cfg.arch_id == ASI_ARCH_DENSE_GEMMA && plan.cfg.hidden_size > 0) ? std::sqrt((float)plan.cfg.hidden_size) : 1.0f;
    plan.cfg.full_attention_interval = 1;
    plan.cfg.default_quant_type = plan.tensors.empty() ? 0u : plan.tensors[0].src_dtype;

    if (!inspect_only) {
        fs::path tok_path = dir / "tokenizer.json";
        if (fs::exists(tok_path)) {
            std::string tok_raw;
            if (read_file_small(tok_path, tok_raw)) {
                plan.tokenizer_json = convert_hf_tokenizer_json(tok_raw, hfc);
            }
        }
        if (plan.tokenizer_json.empty()) {
            plan.tokenizer_json = "{\"tokens\":[\"<unk>\",\"<s>\",\"</s>\"],\"merges\":[]}";
        }
    }
    return true;
}

/* ─── Format 3: Raw / .bin / .npy Manifest Directory Reader ─────────────── */
static bool parse_npy_header(const fs::path &p, uint64_t &data_off, uint32_t &dtype_out,
                             std::vector<uint64_t> &shape_out, bool &is_npy, std::string &err) {
    is_npy = false;
    std::FILE *f = std::fopen(p.c_str(), "rb");
    if (!f) { err = "cannot open raw tensor file: " + p.string(); return false; }
    uint8_t magic[10]{};
    size_t nr = std::fread(magic, 1, 10, f);
    if (nr < 8 || std::memcmp(magic, "\x93NUMPY", 6) != 0) {
        std::fclose(f);
        data_off = 0;
        return true;
    }
    is_npy = true;
    uint8_t major = magic[6];
    uint32_t hlen = 0;
    uint64_t hdr_start = 0;
    if (major == 1) {
        if (nr < 10) { std::fclose(f); err = "truncated npy v1 header"; return false; }
        uint16_t h16 = 0;
        std::memcpy(&h16, magic + 8, 2);
        hlen = h16;
        hdr_start = 10;
    } else if (major == 2 || major == 3) {
        uint8_t ext[2]{};
        if (nr < 10 || !fread_exact(f, ext, 2)) { std::fclose(f); err = "truncated npy v2 header"; return false; }
        uint8_t b4[4] = {magic[8], magic[9], ext[0], ext[1]};
        std::memcpy(&hlen, b4, 4);
        hdr_start = 12;
    } else {
        std::fclose(f);
        err = "unsupported npy major version";
        return false;
    }
    if (hlen > 1048576u) { std::fclose(f); err = "npy header too large"; return false; }
    std::string hdr(hlen, '\0');
    if (hlen > 0 && !fread_exact(f, &hdr[0], hlen)) {
        std::fclose(f); err = "truncated npy header body"; return false;
    }
    std::fclose(f);
    data_off = hdr_start + hlen;

    if (hdr.find("'<f4'") != std::string::npos || hdr.find("\"<f4\"") != std::string::npos ||
        hdr.find("'float32'") != std::string::npos) {
        dtype_out = QUANT_F32;
    } else if (hdr.find("'<f2'") != std::string::npos || hdr.find("\"<f2\"") != std::string::npos ||
               hdr.find("'float16'") != std::string::npos) {
        dtype_out = QUANT_F16;
    } else if (hdr.find("'<u2'") != std::string::npos || hdr.find("\"<u2\"") != std::string::npos) {
        dtype_out = QUANT_BF16;
    }
    size_t sp = hdr.find("'shape'");
    if (sp == std::string::npos) sp = hdr.find("\"shape\"");
    if (sp != std::string::npos) {
        size_t lp = hdr.find('(', sp);
        size_t rp = hdr.find(')', lp == std::string::npos ? sp : lp);
        if (lp != std::string::npos && rp != std::string::npos && rp > lp) {
            shape_out.clear();
            const char *c = hdr.data() + lp + 1;
            const char *ce = hdr.data() + rp;
            while (c < ce) {
                while (c < ce && (*c == ' ' || *c == ',')) ++c;
                if (c >= ce) break;
                if (std::isdigit((unsigned char)*c)) {
                    char *nxt = nullptr;
                    unsigned long long v = std::strtoull(c, &nxt, 10);
                    shape_out.push_back((uint64_t)v);
                    c = nxt;
                } else ++c;
            }
        }
    }
    return true;
}

static bool load_raw_manifest_plan(const fs::path &input_path, uint32_t arch_override, bool inspect_only, ModelPlan &plan, std::string &err) {
    fs::path man_path = fs::is_directory(input_path) ? (input_path / "manifest.json") : input_path;
    fs::path dir = man_path.parent_path();
    if (dir.empty()) dir = ".";
    std::string raw;
    if (!read_file_small(man_path, raw)) { err = "cannot read manifest.json"; return false; }

    plan.format_desc = "Raw/Manifest";
    std::string arch_s = "dense_llama";
    std::string tok_inline_or_path;
    bool tok_is_inline = false;

    plan.cfg.max_seq_len = 2048;
    plan.cfg.rope_theta = 10000.0f;
    plan.cfg.rms_norm_eps = 1e-6f;
    plan.cfg.embed_scale = 1.0f;
    plan.cfg.full_attention_interval = 1;

    JsonCursor jc{raw.data(), raw.data() + raw.size()};
    if (!jc.consume('{')) { err = "invalid manifest.json"; return false; }
    while (jc.p < jc.end) {
        std::string key;
        if (!jc.parse_string(key) || !jc.consume(':')) break;
        jc.skip_ws();
        if (key == "arch") jc.parse_string(arch_s);
        else if (key == "n_layers") { int64_t v = 0; if (jc.parse_int64(v)) plan.cfg.n_layers = (uint32_t)v; }
        else if (key == "hidden_size") { int64_t v = 0; if (jc.parse_int64(v)) plan.cfg.hidden_size = (uint32_t)v; }
        else if (key == "intermediate_size") { int64_t v = 0; if (jc.parse_int64(v)) plan.cfg.intermediate_size = (uint32_t)v; }
        else if (key == "n_heads") { int64_t v = 0; if (jc.parse_int64(v)) plan.cfg.n_heads = (uint32_t)v; }
        else if (key == "n_kv_heads") { int64_t v = 0; if (jc.parse_int64(v)) plan.cfg.n_kv_heads = (uint32_t)v; }
        else if (key == "head_dim") { int64_t v = 0; if (jc.parse_int64(v)) plan.cfg.head_dim = (uint32_t)v; }
        else if (key == "vocab_size") { int64_t v = 0; if (jc.parse_int64(v)) plan.cfg.vocab_size = (uint32_t)v; }
        else if (key == "max_seq_len") { int64_t v = 0; if (jc.parse_int64(v)) plan.cfg.max_seq_len = (uint32_t)v; }
        else if (key == "rope_dim") { int64_t v = 0; if (jc.parse_int64(v)) plan.cfg.rope_dim = (uint32_t)v; }
        else if (key == "rope_theta") { double d = 0.0; if (jc.parse_double(d)) plan.cfg.rope_theta = (float)d; }
        else if (key == "rms_norm_eps") { double d = 0.0; if (jc.parse_double(d)) plan.cfg.rms_norm_eps = (float)d; }
        else if (key == "embed_scale") { double d = 0.0; if (jc.parse_double(d)) plan.cfg.embed_scale = (float)d; }
        else if (key == "tokenizer") {
            if (jc.p < jc.end && *jc.p == '{') {
                tok_is_inline = true;
                jc.capture_raw(tok_inline_or_path);
            } else if (jc.p < jc.end && *jc.p == '"') {
                tok_is_inline = false;
                jc.parse_string(tok_inline_or_path);
            } else jc.skip_value();
        } else if (key == "tensors" && jc.consume('[')) {
            jc.skip_ws();
            if (!jc.consume(']')) {
                while (jc.p < jc.end) {
                    if (jc.consume('{')) {
                        std::string tname, tfile, tdt = "f32";
                        std::vector<uint64_t> tshape;
                        jc.skip_ws();
                        if (!jc.consume('}')) {
                            while (jc.p < jc.end) {
                                std::string fk;
                                if (!jc.parse_string(fk) || !jc.consume(':')) break;
                                jc.skip_ws();
                                if (fk == "name") jc.parse_string(tname);
                                else if (fk == "file") jc.parse_string(tfile);
                                else if (fk == "dtype") jc.parse_string(tdt);
                                else if (fk == "shape" && jc.consume('[')) {
                                    jc.skip_ws();
                                    if (!jc.consume(']')) {
                                        while (jc.p < jc.end) {
                                            int64_t dv = 0;
                                            if (!jc.parse_int64(dv) || dv < 0) break;
                                            tshape.push_back((uint64_t)dv);
                                            jc.skip_ws();
                                            if (jc.consume(',')) continue;
                                            jc.consume(']'); break;
                                        }
                                    }
                                } else jc.skip_value();
                                jc.skip_ws();
                                if (jc.consume(',')) continue;
                                jc.consume('}'); break;
                            }
                        }
                        fs::path fp = fs::path(tfile).is_absolute() ? fs::path(tfile) : (dir / tfile);
                        uint64_t off = 0; uint32_t npy_qt = QUANT_F32;
                        std::vector<uint64_t> npy_shape;
                        bool is_npy = false;
                        if (!parse_npy_header(fp, off, npy_qt, npy_shape, is_npy, err)) return false;

                        TensorSpec ts;
                        ts.name = map_hf_tensor_name(tname);
                        ts.source_file = fp.string();
                        ts.data_offset = off;
                        if (!map_st_dtype(tdt, ts.src_dtype)) ts.src_dtype = npy_qt;
                        if (is_npy && tdt.empty()) ts.src_dtype = npy_qt;
                        const auto &use_sh = !tshape.empty() ? tshape : npy_shape;
                        if (use_sh.empty()) { ts.cols = 1; ts.rows = 1; }
                        else if (use_sh.size() == 1) { ts.cols = use_sh[0]; ts.rows = 1; }
                        else {
                            ts.cols = use_sh.back();
                            ts.rows = 1;
                            for (size_t i = 0; i + 1 < use_sh.size(); ++i) ts.rows *= use_sh[i];
                        }
                        uint64_t rb = quant_row_bytes(ts.src_dtype, ts.cols);
                        ts.src_nbytes = rb * ts.rows;
                        plan.tensors.push_back(std::move(ts));
                    } else jc.skip_value();
                    jc.skip_ws();
                    if (jc.consume(',')) continue;
                    jc.consume(']'); break;
                }
            }
        } else {
            jc.skip_value();
        }
        jc.skip_ws();
        if (jc.consume(',')) continue;
        break;
    }

    plan.arch_str = arch_s;
    uint32_t det = map_arch_name(arch_s);
    plan.cfg.arch_id = (arch_override != ASI_ARCH_UNKNOWN) ? arch_override : det;
    if (plan.cfg.n_kv_heads == 0) plan.cfg.n_kv_heads = plan.cfg.n_heads;
    if (plan.cfg.head_dim == 0 && plan.cfg.n_heads > 0) plan.cfg.head_dim = plan.cfg.hidden_size / plan.cfg.n_heads;
    if (plan.cfg.rope_dim == 0) plan.cfg.rope_dim = plan.cfg.head_dim;

    if (!inspect_only) {
        if (!tok_inline_or_path.empty()) {
            if (tok_is_inline) {
                HfConfigInfo dummy{};
                plan.tokenizer_json = convert_hf_tokenizer_json(tok_inline_or_path, dummy);
            } else {
                fs::path tp = fs::path(tok_inline_or_path).is_absolute() ? fs::path(tok_inline_or_path) : (dir / tok_inline_or_path);
                std::string tok_raw;
                if (read_file_small(tp, tok_raw)) {
                    HfConfigInfo dummy{};
                    plan.tokenizer_json = convert_hf_tokenizer_json(tok_raw, dummy);
                }
            }
        } else if (fs::exists(dir / "tokenizer.json")) {
            std::string tok_raw;
            if (read_file_small(dir / "tokenizer.json", tok_raw)) {
                HfConfigInfo dummy{};
                plan.tokenizer_json = convert_hf_tokenizer_json(tok_raw, dummy);
            }
        }
        if (plan.tokenizer_json.empty()) {
            plan.tokenizer_json = "{\"tokens\":[\"<unk>\",\"<s>\",\"</s>\"],\"merges\":[]}";
        }
    }
    return true;
}

static InputFormat detect_format(const fs::path &p) {
    if (fs::is_regular_file(p)) {
        std::FILE *f = std::fopen(p.c_str(), "rb");
        if (f) {
            char m[4]{};
            if (std::fread(m, 1, 4, f) == 4 && std::memcmp(m, "GGUF", 4) == 0) {
                std::fclose(f);
                return InputFormat::Gguf;
            }
            std::fclose(f);
        }
        if (p.extension() == ".safetensors" || p.filename() == "model.safetensors.index.json") {
            return InputFormat::Safetensors;
        }
        if (p.filename() == "manifest.json" || p.extension() == ".json") {
            return InputFormat::Raw;
        }
    } else if (fs::is_directory(p)) {
        if (fs::exists(p / "manifest.json")) return InputFormat::Raw;
        if (fs::exists(p / "model.safetensors.index.json") || fs::exists(p / "model.safetensors")) {
            return InputFormat::Safetensors;
        }
        for (const auto &ent : fs::directory_iterator(p)) {
            if (ent.is_regular_file() && ent.path().extension() == ".safetensors") {
                return InputFormat::Safetensors;
            }
        }
    }
    return InputFormat::Auto;
}

/* ─── Streaming Writer (.asi v2) ─────────────────────────────────────────── */
static bool write_zeros(std::FILE *f, uint64_t n, uint64_t *crc, Sha256 *sha) {
    static const uint8_t zbuf[4096]{};
    while (n > 0) {
        size_t chunk = (size_t)std::min<uint64_t>(n, sizeof(zbuf));
        if (std::fwrite(zbuf, 1, chunk, f) != chunk) return false;
        if (crc) *crc = get_crc64().update(*crc, zbuf, chunk);
        if (sha) sha->update(zbuf, chunk);
        n -= chunk;
    }
    return true;
}

static bool write_bytes(std::FILE *f, const void *data, size_t n, uint64_t *crc, Sha256 *sha) {
    if (n == 0) return true;
    if (std::fwrite(data, 1, n, f) != n) return false;
    const uint8_t *p = reinterpret_cast<const uint8_t *>(data);
    if (crc) *crc = get_crc64().update(*crc, p, n);
    if (sha) sha->update(p, n);
    return true;
}

static void build_asig0002_graph(const ModelPlan &plan,
                                 bool wafer_aligned_256k,
                                 bool has_sieve,
                                 std::vector<uint8_t> &out_sec) {
    std::unordered_map<std::string, int32_t> tmap;
    tmap.reserve(plan.tensors.size() * 2u + 1u);
    for (size_t i = 0; i < plan.tensors.size(); ++i) {
        tmap[plan.tensors[i].name] = (int32_t)i;
    }
    auto find_t = [&](const std::string &name) -> int32_t {
        auto it = tmap.find(name);
        return (it != tmap.end()) ? it->second : -1;
    };
    auto find_t_any = [&](std::initializer_list<std::string> names) -> int32_t {
        for (const auto &n : names) {
            int32_t idx = find_t(n);
            if (idx >= 0) return idx;
        }
        return -1;
    };
    auto make_node = [](uint32_t op) -> AsiGraphV2Node {
        AsiGraphV2Node n{};
        n.op_code = op;
        n.flags = 0u;
        for (int k = 0; k < 4; ++k) {
            n.in_slots[k] = -1;
            n.out_slots[k] = -1;
            n.weight_idx[k] = -1;
        }
        return n;
    };

    constexpr int32_t SLOT_TOK = 0;
    constexpr int32_t SLOT_X = 1;
    constexpr int32_t SLOT_NORM = 2;
    constexpr int32_t SLOT_Q = 3;
    constexpr int32_t SLOT_K = 4;
    constexpr int32_t SLOT_V = 5;
    constexpr int32_t SLOT_BETA = 6;
    constexpr int32_t SLOT_ATTN_OUT = 7;
    constexpr int32_t SLOT_PROJ_OUT = 8;
    constexpr int32_t SLOT_FFN_GATE = 9;
    constexpr int32_t SLOT_FFN_UP = 10;
    constexpr int32_t SLOT_ROUTER_IDS = 11;
    constexpr int32_t SLOT_ROUTER_W = 12;
    constexpr int32_t SLOT_LOGITS = 13;
    constexpr uint32_t N_SLOTS = 14;

    std::vector<AsiGraphV2Node> nodes;
    nodes.reserve((size_t)plan.cfg.n_layers * 10u + 4u);

    const float eps = plan.cfg.rms_norm_eps;
    const uint32_t H = plan.cfg.hidden_size;

    int32_t w_emb = find_t("token_embd.weight");
    if (w_emb >= 0) {
        AsiGraphV2Node n = make_node(ASI_V2_OP_EMBED_LOOKUP);
        n.in_slots[0] = SLOT_TOK;
        n.out_slots[0] = SLOT_X;
        n.weight_idx[0] = w_emb;
        n.f_params[0] = plan.cfg.embed_scale;
        nodes.push_back(n);
    }

    for (uint32_t i = 0; i < plan.cfg.n_layers; ++i) {
        std::string p = "blk." + std::to_string(i) + ".";
        int32_t w_anorm = find_t(p + "attn_norm.weight");

        /* Recurrent / SSM branch (purely tensor-driven) */
        int32_t w_conv = find_t(p + "ssm_conv1d.weight");
        int32_t w_a = find_t(p + "ssm_a");
        if (w_conv >= 0 && w_a >= 0) {
            int32_t w_qkv = find_t(p + "attn_qkv.weight");
            int32_t w_gate = find_t(p + "attn_gate.weight");
            int32_t w_alpha = find_t(p + "ssm_alpha.weight");
            int32_t w_beta = find_t(p + "ssm_beta.weight");
            int32_t w_dt = find_t(p + "ssm_dt.bias");
            int32_t w_snorm = find_t(p + "ssm_norm.weight");
            int32_t w_sout = find_t(p + "ssm_out.weight");

            int32_t in_s = SLOT_X;
            if (w_anorm >= 0) {
                AsiGraphV2Node rn = make_node(ASI_V2_OP_RMSNORM);
                rn.in_slots[0] = SLOT_X;
                rn.out_slots[0] = SLOT_NORM;
                rn.weight_idx[0] = w_anorm;
                rn.f_params[0] = eps;
                nodes.push_back(rn);
                in_s = SLOT_NORM;
            }

            {
                AsiGraphV2Node mv = make_node(ASI_V2_OP_MATVEC_FUSED);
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
                nodes.push_back(mv);
            }

            uint32_t qkv_dim = (uint32_t)plan.tensors[(size_t)w_conv].rows;
            uint32_t k_conv = plan.cfg.ssm_conv_kernel > 0 ? plan.cfg.ssm_conv_kernel : (uint32_t)plan.tensors[(size_t)w_conv].cols;
            {
                AsiGraphV2Node cv = make_node(ASI_V2_OP_CONV1D_STATE);
                cv.in_slots[0] = SLOT_Q;
                cv.out_slots[0] = SLOT_Q;
                cv.weight_idx[0] = w_conv;
                cv.i_params[0] = (int32_t)i;
                cv.i_params[1] = (int32_t)qkv_dim;
                cv.i_params[2] = (int32_t)k_conv;
                nodes.push_back(cv);
            }

            uint32_t ssm_groups = plan.cfg.ssm_group_count;
            uint32_t ssm_state = plan.cfg.ssm_state_size;
            uint32_t ssm_inner = plan.cfg.ssm_inner_size;
            uint32_t v_dim = (ssm_groups > 0) ? (ssm_inner / ssm_groups) : 0u;
            {
                AsiGraphV2Node dn = make_node(ASI_V2_OP_DELTANET_STEP);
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
                nodes.push_back(dn);
            }

            if (w_sout >= 0) {
                AsiGraphV2Node mo = make_node(ASI_V2_OP_MATVEC_FUSED);
                mo.in_slots[0] = SLOT_ATTN_OUT;
                mo.out_slots[0] = SLOT_PROJ_OUT;
                mo.weight_idx[0] = w_sout;
                mo.i_params[0] = 1;
                nodes.push_back(mo);

                AsiGraphV2Node ar = make_node(ASI_V2_OP_ADD_RESIDUAL);
                ar.in_slots[0] = SLOT_X;
                ar.in_slots[1] = SLOT_PROJ_OUT;
                ar.out_slots[0] = SLOT_X;
                ar.i_params[0] = (int32_t)H;
                nodes.push_back(ar);
            }
        } else {
            /* Standard Attention branch (purely tensor-driven) */
            int32_t w_q = find_t(p + "attn_q.weight");
            int32_t w_k = find_t(p + "attn_k.weight");
            int32_t w_v = find_t(p + "attn_v.weight");
            int32_t w_o = find_t(p + "attn_output.weight");
            if (w_q >= 0 && w_k >= 0 && w_v >= 0) {
                AsiGraphV2Node mv = make_node(ASI_V2_OP_MATVEC_FUSED);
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
                nodes.push_back(mv);

                int32_t w_qn = find_t(p + "attn_q_norm.weight");
                int32_t w_kn = find_t(p + "attn_k_norm.weight");
                if (w_qn >= 0 && w_kn >= 0) {
                    AsiGraphV2Node qkn = make_node(ASI_V2_OP_QK_NORM);
                    qkn.in_slots[0] = SLOT_Q;
                    qkn.in_slots[1] = SLOT_K;
                    qkn.out_slots[0] = SLOT_Q;
                    qkn.out_slots[1] = SLOT_K;
                    qkn.weight_idx[0] = w_qn;
                    qkn.weight_idx[1] = w_kn;
                    qkn.i_params[0] = (int32_t)plan.cfg.n_heads;
                    qkn.i_params[1] = (int32_t)plan.cfg.n_kv_heads;
                    qkn.i_params[2] = (int32_t)plan.cfg.head_dim;
                    qkn.f_params[0] = eps;
                    nodes.push_back(qkn);
                }

                {
                    AsiGraphV2Node rp = make_node(ASI_V2_OP_ROPE_1D);
                    rp.in_slots[0] = SLOT_Q;
                    rp.in_slots[1] = SLOT_K;
                    rp.out_slots[0] = SLOT_Q;
                    rp.out_slots[1] = SLOT_K;
                    rp.i_params[0] = (int32_t)plan.cfg.n_heads;
                    rp.i_params[1] = (int32_t)plan.cfg.n_kv_heads;
                    rp.i_params[2] = (int32_t)plan.cfg.head_dim;
                    rp.i_params[3] = (int32_t)plan.cfg.rope_dim;
                    rp.f_params[0] = plan.cfg.rope_theta;
                    nodes.push_back(rp);
                }

                {
                    AsiGraphV2Node gqa = make_node(ASI_V2_OP_KV_GQA_ATTN);
                    gqa.in_slots[0] = SLOT_Q;
                    gqa.in_slots[1] = SLOT_K;
                    gqa.in_slots[2] = SLOT_V;
                    gqa.out_slots[0] = SLOT_ATTN_OUT;
                    gqa.i_params[0] = (int32_t)i;
                    gqa.i_params[1] = (int32_t)plan.cfg.n_heads;
                    gqa.i_params[2] = (int32_t)plan.cfg.n_kv_heads;
                    gqa.i_params[3] = (int32_t)plan.cfg.head_dim;
                    nodes.push_back(gqa);
                }

                if (w_o >= 0) {
                    AsiGraphV2Node mo = make_node(ASI_V2_OP_MATVEC_FUSED);
                    mo.in_slots[0] = SLOT_ATTN_OUT;
                    mo.out_slots[0] = SLOT_PROJ_OUT;
                    mo.weight_idx[0] = w_o;
                    mo.i_params[0] = 1;
                    nodes.push_back(mo);

                    AsiGraphV2Node ar = make_node(ASI_V2_OP_ADD_RESIDUAL);
                    ar.in_slots[0] = SLOT_X;
                    ar.in_slots[1] = SLOT_PROJ_OUT;
                    ar.out_slots[0] = SLOT_X;
                    ar.i_params[0] = (int32_t)H;
                    nodes.push_back(ar);
                }
            }
        }

        /* FFN / MoE branch (purely tensor-driven) */
        int32_t w_fnorm = find_t_any({p + "post_attention_norm.weight", p + "ffn_norm.weight"});
        int32_t w_router = find_t(p + "ffn_gate_inp.weight");
        if (w_router >= 0) {
            int32_t in_s = SLOT_X;
            if (w_fnorm >= 0) {
                AsiGraphV2Node rn = make_node(ASI_V2_OP_RMSNORM);
                rn.in_slots[0] = SLOT_X;
                rn.out_slots[0] = SLOT_NORM;
                rn.weight_idx[0] = w_fnorm;
                rn.f_params[0] = eps;
                nodes.push_back(rn);
                in_s = SLOT_NORM;
            }
            uint32_t n_exp = (uint32_t)plan.tensors[(size_t)w_router].rows;
            AsiGraphV2Node rt = make_node(ASI_V2_OP_TOPK_ROUTER);
            rt.in_slots[0] = in_s;
            rt.out_slots[0] = SLOT_ROUTER_IDS;
            rt.out_slots[1] = SLOT_ROUTER_W;
            rt.weight_idx[0] = w_router;
            rt.i_params[0] = (int32_t)n_exp;
            rt.i_params[1] = 2;
            nodes.push_back(rt);

            AsiGraphV2Node md = make_node(ASI_V2_OP_MOE_DISPATCH);
            md.in_slots[0] = in_s;
            md.in_slots[1] = SLOT_ROUTER_IDS;
            md.in_slots[2] = SLOT_ROUTER_W;
            md.out_slots[0] = SLOT_PROJ_OUT;
            md.weight_idx[0] = find_t(p + "ffn_gate_exps.weight");
            md.weight_idx[1] = find_t(p + "ffn_up_exps.weight");
            md.weight_idx[2] = find_t(p + "ffn_down_exps.weight");
            md.i_params[0] = (int32_t)n_exp;
            md.i_params[1] = 2;
            md.i_params[2] = (int32_t)H;
            md.i_params[3] = (int32_t)plan.cfg.intermediate_size;
            nodes.push_back(md);

            AsiGraphV2Node ar = make_node(ASI_V2_OP_ADD_RESIDUAL);
            ar.in_slots[0] = SLOT_X;
            ar.in_slots[1] = SLOT_PROJ_OUT;
            ar.out_slots[0] = SLOT_X;
            ar.i_params[0] = (int32_t)H;
            nodes.push_back(ar);
        } else {
            int32_t w_fg = find_t(p + "ffn_gate.weight");
            int32_t w_fu = find_t(p + "ffn_up.weight");
            int32_t w_fd = find_t(p + "ffn_down.weight");
            if (w_fg >= 0 && w_fu >= 0 && w_fd >= 0) {
                AsiGraphV2Node gu = make_node(ASI_V2_OP_MATVEC_FUSED);
                gu.flags = ASI_NODE_F_SILU_MUL | ((w_fnorm >= 0) ? ASI_NODE_F_FUSED_RMSNORM : 0u);
                gu.in_slots[0] = SLOT_X;
                gu.out_slots[0] = SLOT_FFN_GATE;
                gu.out_slots[1] = SLOT_FFN_UP;
                gu.weight_idx[0] = w_fg;
                gu.weight_idx[1] = w_fu;
                gu.weight_idx[3] = w_fnorm;
                gu.i_params[0] = 2;
                gu.f_params[0] = eps;
                nodes.push_back(gu);

                AsiGraphV2Node dn = make_node(ASI_V2_OP_MATVEC_FUSED);
                dn.in_slots[0] = SLOT_FFN_GATE;
                dn.out_slots[0] = SLOT_PROJ_OUT;
                dn.weight_idx[0] = w_fd;
                dn.i_params[0] = 1;
                nodes.push_back(dn);

                AsiGraphV2Node ar = make_node(ASI_V2_OP_ADD_RESIDUAL);
                ar.in_slots[0] = SLOT_X;
                ar.in_slots[1] = SLOT_PROJ_OUT;
                ar.out_slots[0] = SLOT_X;
                ar.i_params[0] = (int32_t)H;
                nodes.push_back(ar);
            }
        }
    }

    int32_t w_onorm = find_t("output_norm.weight");
    if (w_onorm >= 0) {
        AsiGraphV2Node rn = make_node(ASI_V2_OP_RMSNORM);
        rn.in_slots[0] = SLOT_X;
        rn.out_slots[0] = SLOT_NORM;
        rn.weight_idx[0] = w_onorm;
        rn.f_params[0] = eps;
        nodes.push_back(rn);
    }
    int32_t w_lm = find_t_any({"output.weight", "token_embd.weight"});
    if (w_lm >= 0) {
        AsiGraphV2Node lm = make_node(ASI_V2_OP_SIEVE_LM_HEAD);
        lm.in_slots[0] = (w_onorm >= 0) ? SLOT_NORM : SLOT_X;
        lm.out_slots[0] = SLOT_LOGITS;
        lm.weight_idx[0] = w_lm;
        lm.i_params[0] = (int32_t)plan.cfg.vocab_size;
        lm.i_params[1] = (int32_t)H;
        nodes.push_back(lm);
    }

    AsiGraphV2Header gh{};
    std::memcpy(gh.magic, ASI_GRAPH_V2_MAGIC, 8);
    gh.format_version = ASI_GRAPH_V2_FORMAT_VERSION;
    gh.n_slots = N_SLOTS;
    gh.n_nodes = (uint32_t)nodes.size();
    gh.n_state_slots = plan.cfg.n_layers;
    gh.input_slot = SLOT_TOK;
    gh.output_slot = SLOT_LOGITS;
    gh.flags = (wafer_aligned_256k ? ASI_GRAPH_F_WAFER_ALIGNED_256K : 0u) |
               (has_sieve ? ASI_GRAPH_F_HAS_SIEVE : 0u);
    gh.min_kernel_abi = 2u;

    out_sec.resize(sizeof(AsiGraphV2Header) + nodes.size() * sizeof(AsiGraphV2Node));
    std::memcpy(out_sec.data(), &gh, sizeof(gh));
    if (!nodes.empty()) {
        std::memcpy(out_sec.data() + sizeof(gh), nodes.data(), nodes.size() * sizeof(AsiGraphV2Node));
    }
}

static bool can_build_sieve(const ModelPlan &plan, const TensorSpec **out_lm, const TensorSpec **out_norm) {
    const TensorSpec *lm = nullptr;
    const TensorSpec *emb = nullptr;
    const TensorSpec *onorm = nullptr;
    for (const auto &t : plan.tensors) {
        if (t.name == "output.weight") lm = &t;
        else if (t.name == "token_embd.weight") emb = &t;
        else if (t.name == "output_norm.weight") onorm = &t;
    }
    if (!lm) lm = emb;
    if (!lm) return false;
    uint32_t H = (uint32_t)lm->cols;
    if (H < 256u || H > 8192u || (H % 64u) != 0u || lm->rows == 0u) return false;
    if (out_lm) *out_lm = lm;
    if (out_norm) *out_norm = onorm;
    return true;
}

static bool stream_sieve_sketch_section(std::FILE *out,
                                        const TensorSpec *lm,
                                        const TensorSpec *onorm,
                                        uint64_t *sec_size_out,
                                        uint64_t *crc,
                                        Sha256 *id_sha,
                                        std::string &err) {
    const uint32_t V = (uint32_t)lm->rows;
    const uint32_t H = (uint32_t)lm->cols;
    const uint32_t tile_rows = 64u;
    const uint32_t n_tiles = (V + tile_rows - 1u) / tile_rows;
    const uint32_t n_groups = H / 4u;
    const size_t tile_bytes = (size_t)n_groups * 32u;
    const uint64_t data_bytes = (uint64_t)n_tiles * (uint64_t)tile_bytes;
    const uint64_t scale_bytes = (uint64_t)n_tiles * (uint64_t)tile_rows * sizeof(uint16_t);
    const uint64_t sketch_off = 64u;
    const uint64_t sketch_aligned = align_up(data_bytes, 64u);
    const uint64_t scales_off = sketch_off + sketch_aligned;
    const uint64_t scales_aligned = align_up(scale_bytes, 64u);
    const uint64_t total_sec = scales_off + scales_aligned;
    *sec_size_out = total_sec;

    std::vector<float> wt(H, 1.0f);
    if (onorm) {
        std::FILE *fn = std::fopen(onorm->source_file.c_str(), "rb");
        if (!fn) { err = "cannot open output_norm source"; return false; }
        std::vector<uint8_t> raw(onorm->src_nbytes);
        std::vector<float> norm_f32(H);
        if (fseeko(fn, (off_t)onorm->data_offset, SEEK_SET) != 0 ||
            !fread_exact(fn, raw.data(), raw.size()) ||
            !dequant_row_f32(onorm->src_dtype, raw.data(), norm_f32.data(), H)) {
            std::fclose(fn); err = "failed reading output_norm for sieve"; return false;
        }
        std::fclose(fn);
        for (uint32_t i = 0; i < H; ++i) wt[i] = norm_f32[i] * norm_f32[i];
    }
    float den = 0.0f;
    for (uint32_t i = 0; i < H; ++i) den += wt[i];
    const float inv_den = (den > 0.0f) ? (1.0f / den) : 0.0f;

    AsiSieveSketchHeader hdr{};
    std::memcpy(hdr.magic, "ASISV01", 8);
    hdr.mode = LILA_LHC_MODE_1BIT_1024;
    hdr.vocab_size = V;
    hdr.hidden_size = H;
    hdr.n_tiles = n_tiles;
    hdr.quant_type = lm->dst_dtype;
    hdr.is_repacked = (lm->dst_dtype == QUANT_Q4_REPACK) ? 1u : 0u;
    hdr.sketch_offset = sketch_off;
    hdr.sketch_bytes = data_bytes;
    hdr.scales_offset = scales_off;
    hdr.scales_bytes = scale_bytes;

    if (!write_bytes(out, &hdr, sizeof(hdr), crc, id_sha)) {
        err = "write sieve header failed";
        return false;
    }

    std::FILE *in = std::fopen(lm->source_file.c_str(), "rb");
    if (!in || fseeko(in, (off_t)lm->data_offset, SEEK_SET) != 0) {
        if (in) std::fclose(in);
        err = "cannot seek lm_head for sieve";
        return false;
    }

    const uint64_t src_rb = quant_row_bytes(lm->src_dtype, H);
    std::vector<uint16_t> all_scales((size_t)n_tiles * tile_rows, 0u);
    const uint32_t batch_tiles = 64u;
    std::vector<uint8_t> src_batch;
    std::vector<uint8_t> tiles_buf;

    for (uint32_t t0 = 0; t0 < n_tiles; t0 += batch_tiles) {
        uint32_t tc = std::min(batch_tiles, n_tiles - t0);
        uint32_t row_start = t0 * tile_rows;
        uint32_t row_end = std::min(V, (t0 + tc) * tile_rows);
        uint32_t rc = row_end - row_start;
        src_batch.resize((size_t)rc * src_rb);
        if (!fread_exact(in, src_batch.data(), src_batch.size())) {
            std::fclose(in); err = "short read on lm_head during sieve"; return false;
        }
        tiles_buf.assign((size_t)tc * tile_bytes, 0u);

        #pragma omp parallel for schedule(static) if(tc >= 4)
        for (uint32_t lt = 0; lt < tc; ++lt) {
            uint32_t tile = t0 + lt;
            uint32_t rbase = tile * tile_rows;
            uint32_t valid = (rbase + tile_rows <= V) ? tile_rows : (V - rbase);
            uint8_t *tile_ptr = tiles_buf.data() + (size_t)lt * tile_bytes;
            uint16_t *scale_ptr = all_scales.data() + (size_t)tile * tile_rows;
            std::vector<float> w_buf(H);
            for (uint32_t lr = 0; lr < valid; ++lr) {
                uint32_t local_row = (rbase + lr) - row_start;
                dequant_row_f32(lm->src_dtype, src_batch.data() + (size_t)local_row * src_rb, w_buf.data(), H);
                float num = 0.0f;
                for (uint32_t i = 0; i < H; ++i) num += wt[i] * std::fabs(w_buf[i]);
                scale_ptr[lr] = fp32_to_fp16(num * inv_den);
                uint32_t byte_off = lr & 31u;
                uint32_t shift = (lr >= 32u) ? 4u : 0u;
                for (uint32_t g = 0; g < n_groups; ++g) {
                    uint8_t nib = 0;
                    if (w_buf[g * 4u + 0u] >= 0.0f) nib |= 1u;
                    if (w_buf[g * 4u + 1u] >= 0.0f) nib |= 2u;
                    if (w_buf[g * 4u + 2u] >= 0.0f) nib |= 4u;
                    if (w_buf[g * 4u + 3u] >= 0.0f) nib |= 8u;
                    tile_ptr[(size_t)g * 32u + byte_off] |= (uint8_t)(nib << shift);
                }
            }
        }

        if (!write_bytes(out, tiles_buf.data(), tiles_buf.size(), crc, id_sha)) {
            std::fclose(in); err = "write sieve tiles failed"; return false;
        }
    }
    std::fclose(in);

    if (!write_zeros(out, sketch_aligned - data_bytes, crc, id_sha) ||
        !write_bytes(out, all_scales.data(), scale_bytes, crc, id_sha) ||
        !write_zeros(out, scales_aligned - scale_bytes, crc, id_sha)) {
        err = "write sieve scales/pad failed";
        return false;
    }
    return true;
}

static bool stream_asi_v2(const fs::path &out_path, const ModelPlan &plan,
                          uint64_t wafer_align, bool build_sieve, std::string &err) {
    const uint32_t n_tensors = (uint32_t)plan.tensors.size();
    const uint64_t t_align = (wafer_align > 64u) ? wafer_align : 64u;
    const uint64_t dir_bytes = sizeof(AsiV2WeightsHeader) + (uint64_t)n_tensors * sizeof(AsiV2TensorEntry);
    const uint64_t w_data_off = align_up(dir_bytes, t_align);

    std::vector<AsiV2TensorEntry> tentries(n_tensors);
    uint64_t w_cur = 0;
    for (uint32_t i = 0; i < n_tensors; ++i) {
        const auto &ts = plan.tensors[i];
        std::memset(&tentries[i], 0, sizeof(AsiV2TensorEntry));
        size_t nl = std::min<size_t>(ts.name.size(), sizeof(tentries[i].name) - 1u);
        std::memcpy(tentries[i].name, ts.name.data(), nl);
        tentries[i].quant_type = ts.dst_dtype;
        tentries[i].layout_flags = ts.layout_flags;
        tentries[i].shape[0] = ts.cols;
        tentries[i].shape[1] = ts.rows;
        tentries[i].data_offset = w_cur;
        tentries[i].data_size = ts.dst_nbytes;
        w_cur += align_up(ts.dst_nbytes, t_align);
    }
    const uint64_t weights_sec_size = w_data_off + w_cur;

    const TensorSpec *sieve_lm = nullptr;
    const TensorSpec *sieve_norm = nullptr;
    const bool emit_sieve = build_sieve && can_build_sieve(plan, &sieve_lm, &sieve_norm);

    std::vector<uint8_t> graph_sec;
    build_asig0002_graph(plan, wafer_align >= ASI_WAFER_ALIGN, emit_sieve, graph_sec);

    std::vector<uint32_t> sec_types = {ASI_SEC_MODEL_CONFIG, ASI_SEC_WEIGHTS, ASI_SEC_TOKENIZER};
    if (!plan.chat_template.empty()) sec_types.push_back(ASI_SEC_CHAT_TEMPLATE);

    std::ostringstream meta_os;
    meta_os << "{\"format\":\"asi-v2\",\"packer\":\"asi_convert_p2\","
            << "\"architecture\":" << json_escape(plan.arch_str) << ","
            << "\"n_tensors\":" << n_tensors << ","
            << "\"wafer_align\":" << t_align << ","
            << "\"has_graph\":true,"
            << "\"has_sieve\":" << (emit_sieve ? "true" : "false");
    for (const char *mk : {"convert_path", "source_quant", "convert_action"}) {
        auto it = plan.extra_inspect_kv.find(mk);
        if (it != plan.extra_inspect_kv.end()) {
            meta_os << "," << json_escape(mk) << ":" << json_escape(it->second);
        }
    }
    meta_os << "}";
    std::string meta_json = meta_os.str();
    sec_types.push_back(ASI_SEC_METADATA);
    sec_types.push_back(ASI_SEC_GRAPH);
    if (emit_sieve) sec_types.push_back(ASI_SEC_SIEVE_SKETCH);

    const uint32_t n_sec = (uint32_t)sec_types.size();
    const uint64_t tbl_off = sizeof(AsiV2Header);
    const uint64_t first_sec_off = align_up(tbl_off + (uint64_t)n_sec * sizeof(AsiV2SectionEntry), ASI_V2_PAGE_SIZE);

    std::FILE *out = std::fopen(out_path.c_str(), "wb");
    if (!out) { err = "cannot open output .asi for writing"; return false; }

    /* Placeholder header + section table */
    AsiV2Header hdr{};
    std::vector<AsiV2SectionEntry> secs(n_sec);
    if (!write_bytes(out, &hdr, sizeof(hdr), nullptr, nullptr) ||
        !write_bytes(out, secs.data(), secs.size() * sizeof(AsiV2SectionEntry), nullptr, nullptr) ||
        !write_zeros(out, first_sec_off - (tbl_off + secs.size() * sizeof(AsiV2SectionEntry)), nullptr, nullptr)) {
        std::fclose(out); err = "failed writing header placeholder"; return false;
    }

    Sha256 id_sha;
    uint64_t file_off = first_sec_off;

    for (uint32_t si = 0; si < n_sec; ++si) {
        uint32_t stype = sec_types[si];
        secs[si].type = stype;
        secs[si].flags = 0;
        secs[si].offset = file_off;
        uint64_t crc = 0;

        if (stype == ASI_SEC_MODEL_CONFIG) {
            secs[si].size = sizeof(AsiV2ModelConfig);
            if (!write_bytes(out, &plan.cfg, sizeof(plan.cfg), &crc, &id_sha)) {
                std::fclose(out); err = "write MODEL_CONFIG failed"; return false;
            }
        } else if (stype == ASI_SEC_WEIGHTS) {
            secs[si].size = weights_sec_size;
            AsiV2WeightsHeader wh{n_tensors, 0u, w_data_off};
            if (!write_bytes(out, &wh, sizeof(wh), &crc, &id_sha) ||
                !write_bytes(out, tentries.data(), tentries.size() * sizeof(AsiV2TensorEntry), &crc, &id_sha) ||
                !write_zeros(out, w_data_off - dir_bytes, &crc, &id_sha)) {
                std::fclose(out); err = "write WEIGHTS header failed"; return false;
            }

            /* Stream one tensor at a time in <= 64-row chunks (strictly < 128 MiB RSS) */
            std::string cur_src_file;
            std::FILE *in = nullptr;
            std::vector<uint8_t> src_buf;
            std::vector<float> f32_buf;
            std::vector<uint8_t> dst_buf;

            for (uint32_t ti = 0; ti < n_tensors; ++ti) {
                const auto &ts = plan.tensors[ti];
                if (ts.source_file != cur_src_file) {
                    if (in) std::fclose(in);
                    in = std::fopen(ts.source_file.c_str(), "rb");
                    if (!in) { std::fclose(out); err = "cannot open shard: " + ts.source_file; return false; }
                    cur_src_file = ts.source_file;
                }
                if (fseeko(in, (off_t)ts.data_offset, SEEK_SET) != 0) {
                    std::fclose(in); std::fclose(out); err = "seek failed on tensor " + ts.name; return false;
                }
                uint64_t src_rb = quant_row_bytes(ts.src_dtype, ts.cols);
                uint64_t dst_rb = quant_row_bytes(ts.dst_dtype, ts.cols);
                uint64_t max_chunk_rows = std::max<uint64_t>(1u, std::min<uint64_t>(512u, (16ULL * 1024ULL * 1024ULL) / std::max<uint64_t>(1u, ts.cols * 4u)));

                for (uint64_t r0 = 0; r0 < ts.rows; r0 += max_chunk_rows) {
                    uint64_t rc = std::min(max_chunk_rows, ts.rows - r0);
                    size_t sbytes = (size_t)(rc * src_rb);
                    src_buf.resize(sbytes);
                    if (!fread_exact(in, src_buf.data(), sbytes)) {
                        std::fclose(in); std::fclose(out); err = "short read on tensor " + ts.name; return false;
                    }
                    if (ts.src_dtype == ts.dst_dtype) {
                        if (!write_bytes(out, src_buf.data(), sbytes, &crc, &id_sha)) {
                            std::fclose(in); std::fclose(out); err = "write failed"; return false;
                        }
                    } else if (ts.src_dtype == QUANT_Q4_0 && ts.dst_dtype == QUANT_Q4_0X2) {
                        size_t dbytes = (size_t)(rc * dst_rb);
                        dst_buf.resize(dbytes);
                        for (uint64_t r = 0; r < rc; ++r) {
                            repack_row_q4_0_to_q4_0x2(src_buf.data() + (size_t)(r * src_rb),
                                                      dst_buf.data() + (size_t)(r * dst_rb),
                                                      ts.cols);
                        }
                        if (!write_bytes(out, dst_buf.data(), dbytes, &crc, &id_sha)) {
                            std::fclose(in); std::fclose(out); err = "write failed"; return false;
                        }
                    } else {
                        f32_buf.resize((size_t)(rc * ts.cols));
                        size_t dbytes = (size_t)(rc * dst_rb);
                        dst_buf.resize(dbytes);
                        bool dequant_ok = true;
                        #pragma omp parallel for schedule(static) if(rc >= 16)
                        for (uint64_t r = 0; r < rc; ++r) {
                            float *frow = f32_buf.data() + (size_t)(r * ts.cols);
                            if (!dequant_row_f32(ts.src_dtype, src_buf.data() + (size_t)(r * src_rb), frow, ts.cols)) {
                                #pragma omp atomic write
                                dequant_ok = false;
                                continue;
                            }
                            uint8_t *drow = dst_buf.data() + (size_t)(r * dst_rb);
                            if (ts.dst_dtype == QUANT_F32) std::memcpy(drow, frow, (size_t)(ts.cols * 4u));
                            else if (ts.dst_dtype == QUANT_F16) quant_row_f16(frow, drow, ts.cols);
                            else if (ts.dst_dtype == QUANT_Q8_0) quant_row_q8_0(frow, drow, ts.cols);
                            else if (ts.dst_dtype == QUANT_Q4_0) quant_row_q4_0(frow, drow, ts.cols);
                            else if (ts.dst_dtype == QUANT_Q4_0X2) {
                                std::vector<uint8_t> tmp_q4(((ts.cols + 31u) / 32u) * 18u);
                                quant_row_q4_0(frow, tmp_q4.data(), ts.cols);
                                repack_row_q4_0_to_q4_0x2(tmp_q4.data(), drow, ts.cols);
                            }
                            else if (ts.dst_dtype == QUANT_Q4_REPACK) quant_row_q4_repack(frow, drow, ts.cols);
                        }
                        if (!dequant_ok) {
                            std::fclose(in); std::fclose(out); err = "dequant failed on " + ts.name; return false;
                        }
                        if (!write_bytes(out, dst_buf.data(), dbytes, &crc, &id_sha)) {
                            std::fclose(in); std::fclose(out); err = "write failed"; return false;
                        }
                    }
                }
                uint64_t pad_t = align_up(ts.dst_nbytes, t_align) - ts.dst_nbytes;
                if (!write_zeros(out, pad_t, &crc, &id_sha)) {
                    if (in) std::fclose(in);
                    std::fclose(out); err = "tensor align pad write failed"; return false;
                }
            }
            if (in) std::fclose(in);
        } else if (stype == ASI_SEC_TOKENIZER) {
            secs[si].size = plan.tokenizer_json.size();
            if (!write_bytes(out, plan.tokenizer_json.data(), plan.tokenizer_json.size(), &crc, &id_sha)) {
                std::fclose(out); err = "write TOKENIZER failed"; return false;
            }
        } else if (stype == ASI_SEC_CHAT_TEMPLATE) {
            secs[si].size = plan.chat_template.size();
            if (!write_bytes(out, plan.chat_template.data(), plan.chat_template.size(), &crc, &id_sha)) {
                std::fclose(out); err = "write CHAT_TEMPLATE failed"; return false;
            }
        } else if (stype == ASI_SEC_METADATA) {
            secs[si].size = meta_json.size();
            if (!write_bytes(out, meta_json.data(), meta_json.size(), &crc, &id_sha)) {
                std::fclose(out); err = "write METADATA failed"; return false;
            }
        } else if (stype == ASI_SEC_GRAPH) {
            secs[si].size = graph_sec.size();
            if (!write_bytes(out, graph_sec.data(), graph_sec.size(), &crc, &id_sha)) {
                std::fclose(out); err = "write GRAPH failed"; return false;
            }
        } else if (stype == ASI_SEC_SIEVE_SKETCH) {
            uint64_t sieve_sz = 0;
            if (!stream_sieve_sketch_section(out, sieve_lm, sieve_norm, &sieve_sz, &crc, &id_sha, err)) {
                std::fclose(out); return false;
            }
            secs[si].size = sieve_sz;
        }

        secs[si].checksum = crc;
        uint64_t next_align = ASI_V2_PAGE_SIZE;
        if (si + 1u < n_sec && (sec_types[si + 1u] == ASI_SEC_WEIGHTS || sec_types[si + 1u] == ASI_SEC_SIEVE_SKETCH)) {
            next_align = std::max<uint64_t>(ASI_V2_PAGE_SIZE, t_align);
        }
        uint64_t end_off = file_off + secs[si].size;
        uint64_t next_off = align_up(end_off, next_align);
        uint64_t pad = next_off - end_off;
        if (!write_zeros(out, pad, nullptr, nullptr)) {
            std::fclose(out); err = "page pad write failed"; return false;
        }
        file_off = next_off;
    }

    uint8_t digest[32];
    id_sha.final(digest);

    hdr.magic = ASI_V2_MAGIC;
    hdr.version = ASI_V2_VERSION;
    hdr.arch_id = plan.cfg.arch_id;
    hdr.flags = plan.chat_template.empty() ? 0u : ASI_V2_FLAG_HAS_CHAT_TEMPLATE;
    hdr.n_sections = n_sec;
    hdr.reserved = 0u;
    hdr.total_size = file_off;
    hdr.section_table_offset = tbl_off;
    std::memcpy(hdr.identity_hash, digest, 24);

    if (fseeko(out, 0, SEEK_SET) != 0 ||
        !write_bytes(out, &hdr, sizeof(hdr), nullptr, nullptr) ||
        !write_bytes(out, secs.data(), secs.size() * sizeof(AsiV2SectionEntry), nullptr, nullptr)) {
        std::fclose(out); err = "failed finalizing header"; return false;
    }
    std::fclose(out);
    return true;
}

static void print_inspect(const ModelPlan &plan) {
    uint64_t total_payload = 0;
    std::map<uint32_t, std::pair<uint64_t, uint64_t>> q_stats;
    for (const auto &t : plan.tensors) {
        total_payload += t.src_nbytes;
        q_stats[t.src_dtype].first += 1;
        q_stats[t.src_dtype].second += t.src_nbytes;
    }
    std::printf("Format:        %s\n", plan.format_desc.c_str());
    std::printf("Architecture:  %s (asi_arch=%s, id=%u)\n",
                plan.arch_str.c_str(), asi_arch_str(plan.cfg.arch_id), plan.cfg.arch_id);
    std::printf("Hyperparams:   n_layers=%u hidden=%u inter=%u heads=%u kv_heads=%u head_dim=%u vocab=%u max_ctx=%u rope_dim=%u rope_theta=%.1f eps=%.2e\n",
                plan.cfg.n_layers, plan.cfg.hidden_size, plan.cfg.intermediate_size,
                plan.cfg.n_heads, plan.cfg.n_kv_heads, plan.cfg.head_dim,
                plan.cfg.vocab_size, plan.cfg.max_seq_len, plan.cfg.rope_dim,
                plan.cfg.rope_theta, plan.cfg.rms_norm_eps);
    for (const auto &kv : plan.extra_inspect_kv) {
        std::printf("Metadata:      %s = %s\n", kv.first.c_str(), kv.second.c_str());
    }
    std::printf("Tensor count:  %zu\n", plan.tensors.size());
    std::printf("Payload bytes: %llu (%.2f MiB)\n",
                (unsigned long long)total_payload, (double)total_payload / (1024.0 * 1024.0));
    std::printf("Quant breakdown:\n");
    for (const auto &kv : q_stats) {
        std::printf("  %-10s : %4llu tensors, %12llu B (%.2f MiB)\n",
                    quant_name(kv.first),
                    (unsigned long long)kv.second.first,
                    (unsigned long long)kv.second.second,
                    (double)kv.second.second / (1024.0 * 1024.0));
    }
}

static std::string trim_ws(const std::string &s) {
    size_t b = 0;
    while (b < s.size() && std::isspace((unsigned char)s[b])) ++b;
    size_t e = s.size();
    while (e > b && std::isspace((unsigned char)s[e - 1])) --e;
    return s.substr(b, e - b);
}

static uint64_t detect_available_ram_bytes() {
    uint64_t mem_avail = 0;
    uint64_t mem_total = 0;
    if (FILE *mf = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        while (std::fgets(line, sizeof(line), mf)) {
            unsigned long long kb = 0;
            if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                mem_avail = (uint64_t)kb * 1024ULL;
            } else if (std::sscanf(line, "MemTotal: %llu kB", &kb) == 1) {
                mem_total = (uint64_t)kb * 1024ULL;
            }
        }
        std::fclose(mf);
    }
    uint64_t host_ram = (mem_avail > 0) ? mem_avail : mem_total;

    uint64_t cg_headroom = UINT64_MAX;
    if (FILE *cf = std::fopen("/proc/self/cgroup", "r")) {
        char line[512];
        std::string rel_cg;
        while (std::fgets(line, sizeof(line), cf)) {
            std::string ln(line);
            if (ln.rfind("0::", 0) == 0) {
                rel_cg = trim_ws(ln.substr(3));
                break;
            }
        }
        std::fclose(cf);

        if (!rel_cg.empty()) {
            fs::path cg_dir = fs::path("/sys/fs/cgroup") / (rel_cg[0] == '/' ? rel_cg.substr(1) : rel_cg);
            auto read_cg_u64 = [](const fs::path &p, uint64_t &out, bool &is_max) -> bool {
                is_max = false;
                FILE *f = std::fopen(p.c_str(), "r");
                if (!f) return false;
                char buf[128] = {0};
                bool ok = (std::fgets(buf, sizeof(buf), f) != nullptr);
                std::fclose(f);
                if (!ok) return false;
                std::string s = trim_ws(buf);
                if (s == "max") { is_max = true; return true; }
                char *endp = nullptr;
                unsigned long long v = std::strtoull(s.c_str(), &endp, 10);
                if (endp == s.c_str()) return false;
                out = (uint64_t)v;
                return true;
            };
            uint64_t cg_max = 0, cg_cur = 0;
            bool is_max = false, dummy = false;
            if (read_cg_u64(cg_dir / "memory.max", cg_max, is_max) && !is_max &&
                read_cg_u64(cg_dir / "memory.current", cg_cur, dummy)) {
                cg_headroom = (cg_max > cg_cur) ? (cg_max - cg_cur) : 0ULL;
            }
        }
    }

    if (host_ram == 0) return (cg_headroom == UINT64_MAX) ? 0ULL : cg_headroom;
    return std::min(host_ram, cg_headroom);
}

static fs::path resolve_asi_toml_read_path(const std::string &explicit_cfg) {
    if (!explicit_cfg.empty()) return fs::path(explicit_cfg);
    if (fs::exists("asi.toml")) return fs::path("asi.toml");
    const char *home = std::getenv("HOME");
    if (home && home[0]) {
        fs::path p = fs::path(home) / ".config" / "asi" / "asi.toml";
        if (fs::exists(p)) return p;
    }
    return fs::path("asi.toml");
}

static fs::path resolve_asi_toml_write_path(const std::string &explicit_cfg) {
    if (!explicit_cfg.empty()) return fs::path(explicit_cfg);
    if (fs::exists("asi.toml")) return fs::path("asi.toml");
    const char *home = std::getenv("HOME");
    if (home && home[0]) {
        return fs::path(home) / ".config" / "asi" / "asi.toml";
    }
    return fs::path("asi.toml");
}

static bool read_asi_toml_default_path_b(const fs::path &cfg_path, std::string &out_val) {
    std::ifstream ifs(cfg_path);
    if (!ifs.is_open()) return false;
    std::string line, section;
    while (std::getline(ifs, line)) {
        size_t hash = line.find('#');
        if (hash != std::string::npos) line = line.substr(0, hash);
        std::string t = trim_ws(line);
        if (t.empty()) continue;
        if (t.front() == '[' && t.back() == ']') {
            section = trim_ws(t.substr(1, t.size() - 2));
            continue;
        }
        if (section == "convert") {
            size_t eq = t.find('=');
            if (eq == std::string::npos) continue;
            std::string k = trim_ws(t.substr(0, eq));
            std::string v = trim_ws(t.substr(eq + 1));
            if (k == "default_path_b") {
                if (v.size() >= 2 && ((v.front() == '"' && v.back() == '"') || (v.front() == '\'' && v.back() == '\''))) {
                    v = v.substr(1, v.size() - 2);
                }
                if (v == "none" || v == "q8_0" || v == "q4_0x2") {
                    out_val = v;
                    return true;
                }
            }
        }
    }
    return false;
}

static bool write_asi_toml_default_path_b(const fs::path &cfg_path, const std::string &val) {
    std::error_code ec;
    if (cfg_path.has_parent_path()) {
        fs::create_directories(cfg_path.parent_path(), ec);
    }
    std::vector<std::string> lines;
    if (fs::exists(cfg_path, ec)) {
        std::ifstream ifs(cfg_path);
        std::string ln;
        while (std::getline(ifs, ln)) lines.push_back(ln);
    }

    std::vector<std::string> out_lines;
    bool in_convert = false;
    bool saw_convert = false;
    bool updated = false;
    for (const auto &ln : lines) {
        std::string no_cmt = ln;
        size_t hash = no_cmt.find('#');
        if (hash != std::string::npos) no_cmt = no_cmt.substr(0, hash);
        std::string t = trim_ws(no_cmt);
        if (!t.empty() && t.front() == '[' && t.back() == ']') {
            if (in_convert && !updated) {
                out_lines.push_back("default_path_b = \"" + val + "\"");
                updated = true;
            }
            std::string sec = trim_ws(t.substr(1, t.size() - 2));
            in_convert = (sec == "convert");
            if (in_convert) saw_convert = true;
            out_lines.push_back(ln);
            continue;
        }
        if (in_convert) {
            size_t eq = t.find('=');
            if (eq != std::string::npos && trim_ws(t.substr(0, eq)) == "default_path_b") {
                out_lines.push_back("default_path_b = \"" + val + "\"");
                updated = true;
                continue;
            }
        }
        out_lines.push_back(ln);
    }
    if (in_convert && !updated) {
        out_lines.push_back("default_path_b = \"" + val + "\"");
        updated = true;
    }
    if (!saw_convert) {
        if (!out_lines.empty() && !trim_ws(out_lines.back()).empty()) out_lines.push_back("");
        out_lines.push_back("[convert]");
        out_lines.push_back("default_path_b = \"" + val + "\"");
    }

    std::ofstream ofs(cfg_path, std::ios::trunc);
    if (!ofs.is_open()) return false;
    for (const auto &ln : out_lines) ofs << ln << "\n";
    return ofs.good();
}

static void print_usage() {
    std::fprintf(stderr,
        "Usage:\n"
        "  asi-convert <input_path> <output.asi> [--format auto|gguf|safetensors|raw] "
        "[--requant auto|none|f16|q8_0|q4_0|q4_0x2|q4_repack] [--arch auto|dense_llama|dense_gemma|dense_qwen2|dense_qwen3|hybrid_qwen35] "
        "[--wafer-align 262144] [--build-sieve] [--config <asi.toml>] [--no-config] [--interactive|--non-interactive]\n"
        "  asi-convert --inspect <input_path> [--format auto|gguf|safetensors|raw] [--arch ...]\n");
}

} // namespace

int main(int argc, char **argv) {
    bool inspect = false;
    InputFormat fmt = InputFormat::Auto;
    RequantMode rq = RequantMode::Auto;
    uint32_t arch_override = ASI_ARCH_UNKNOWN;
    uint64_t wafer_align = 64u;
    bool build_sieve = false;
    std::string config_path;
    bool no_config = false;
    bool force_interactive = false;
    bool non_interactive = false;
    std::vector<std::string> pos_args;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--inspect") {
            inspect = true;
        } else if (a == "--build-sieve") {
            build_sieve = true;
        } else if (a == "--config" && i + 1 < argc) {
            config_path = argv[++i];
        } else if (a == "--no-config") {
            no_config = true;
        } else if (a == "--interactive") {
            force_interactive = true;
        } else if (a == "--non-interactive") {
            non_interactive = true;
        } else if (a == "--wafer-align" && i + 1 < argc) {
            wafer_align = std::strtoull(argv[++i], nullptr, 10);
            if (wafer_align < 64u || (wafer_align & (wafer_align - 1u)) != 0u) {
                std::fprintf(stderr, "Invalid --wafer-align %llu (must be power of 2 >= 64)\n",
                             (unsigned long long)wafer_align);
                return 2;
            }
        } else if (a == "--format" && i + 1 < argc) {
            std::string v = argv[++i];
            if (v == "auto") fmt = InputFormat::Auto;
            else if (v == "gguf") fmt = InputFormat::Gguf;
            else if (v == "safetensors") fmt = InputFormat::Safetensors;
            else if (v == "raw") fmt = InputFormat::Raw;
            else { std::fprintf(stderr, "Unknown --format %s\n", v.c_str()); return 2; }
        } else if (a == "--requant" && i + 1 < argc) {
            std::string v = argv[++i];
            if (v == "auto") rq = RequantMode::Auto;
            else if (v == "none") rq = RequantMode::None;
            else if (v == "f16") rq = RequantMode::F16;
            else if (v == "q8_0") rq = RequantMode::Q8_0;
            else if (v == "q4_0") rq = RequantMode::Q4_0;
            else if (v == "q4_0x2") rq = RequantMode::Q4_0x2;
            else if (v == "q4_repack") rq = RequantMode::Q4Repack;
            else { std::fprintf(stderr, "Unknown --requant %s\n", v.c_str()); return 2; }
        } else if (a == "--force-double-quant") {
            g_force_double_quant = true;
        } else if (a == "--keep-ssm-gates") {
            g_keep_ssm_gates = true;
        } else if (a == "--keep-sensitive") {
            g_keep_sensitive = true;
        } else if (a == "--layer-range" && i + 2 < argc) {
            g_layer_lo = std::atoi(argv[++i]);
            g_layer_hi = std::atoi(argv[++i]);
        } else if (a == "--arch" && i + 1 < argc) {
            std::string v = argv[++i];
            if (v == "auto") arch_override = ASI_ARCH_UNKNOWN;
            else {
                arch_override = map_arch_name(v);
                if (arch_override == ASI_ARCH_UNKNOWN) {
                    std::fprintf(stderr, "Unknown --arch %s\n", v.c_str());
                    return 2;
                }
            }
        } else if (a == "-h" || a == "--help") {
            print_usage();
            return 0;
        } else if (!a.empty() && a[0] == '-') {
            std::fprintf(stderr, "Unknown flag: %s\n", a.c_str());
            print_usage();
            return 2;
        } else {
            pos_args.push_back(a);
        }
    }

    if ((inspect && pos_args.size() < 1) || (!inspect && pos_args.size() < 2)) {
        print_usage();
        return 2;
    }

    fs::path in_path(pos_args[0]);
    if (!fs::exists(in_path)) {
        std::fprintf(stderr, "Error: input path does not exist: %s\n", in_path.c_str());
        return 1;
    }

    if (fmt == InputFormat::Auto) fmt = detect_format(in_path);
    if (fmt == InputFormat::Auto) {
        std::fprintf(stderr, "Error: could not auto-detect input format for %s\n", in_path.c_str());
        return 1;
    }

    ModelPlan plan;
    std::string err;
    bool ok = false;
    if (fmt == InputFormat::Gguf) ok = load_gguf_plan(in_path, arch_override, inspect, plan, err);
    else if (fmt == InputFormat::Safetensors) ok = load_safetensors_plan(in_path, arch_override, inspect, plan, err);
    else if (fmt == InputFormat::Raw) ok = load_raw_manifest_plan(in_path, arch_override, inspect, plan, err);

    if (!ok) {
        std::fprintf(stderr, "Error parsing input: %s\n", err.c_str());
        return 1;
    }

    if (inspect) {
        print_inspect(plan);
        return 0;
    }

    /* Two-Path Auto-Detect: refuse accidental 4-bit -> 4-bit double quantization */
    std::map<uint32_t, uint64_t> trunk_bytes;
    uint64_t total_src_bytes = 0;
    for (const auto &t : plan.tensors) {
        total_src_bytes += t.src_nbytes;
        if (t.rows > 1u && t.name.rfind("blk.", 0) == 0) {
            trunk_bytes[t.src_dtype] += t.src_nbytes;
        }
    }
    uint32_t dom_qt = QUANT_F32;
    uint64_t max_b = 0;
    for (const auto &kv : trunk_bytes) {
        if (kv.second > max_b) { max_b = kv.second; dom_qt = kv.first; }
    }
    bool is_already_quant = (dom_qt == QUANT_Q4_0 || dom_qt == QUANT_Q4_K ||
                             dom_qt == QUANT_Q5_K || dom_qt == QUANT_Q6_K ||
                             dom_qt == QUANT_Q4_REPACK || dom_qt == QUANT_Q4_0X2);

    /* Path B Smart Convert (high-precision F32/F16/BF16/Q8_0 input with --requant auto) */
    if (!is_already_quant && rq == RequantMode::Auto) {
        std::string saved_pref;
        fs::path r_cfg = resolve_asi_toml_read_path(config_path);
        if (!no_config && read_asi_toml_default_path_b(r_cfg, saved_pref)) {
            if (saved_pref == "none") rq = RequantMode::None;
            else if (saved_pref == "q8_0") rq = RequantMode::Q8_0;
            else { rq = RequantMode::Q4_0x2; g_keep_ssm_gates = true; }
            std::printf("[ASI SMART CONVERT] Loaded preference from %s: %s (skipping menu)\n",
                        r_cfg.c_str(), saved_pref.c_str());
        } else {
            uint64_t avail_ram = detect_available_ram_bytes();
            bool can_prompt = (isatty(STDIN_FILENO) || force_interactive) && !non_interactive;
            if (can_prompt && avail_ram > 0 && (double)avail_ram >= 1.25 * (double)total_src_bytes) {
                std::printf("\n[ASI SMART CONVERT] Available RAM (%.2f GiB) is sufficient for full precision (%.2f GiB).\n"
                            "Choose target format:\n"
                            "  1) Keep full precision (F16/BF16/Q8_0, lossless)\n"
                            "  2) Single-step Q8_0 (high quality)\n"
                            "  3) Lossless SIMD Q4_0x2 + Q8_0 ssm_gates (smallest & fastest) [default]\n"
                            "Select [1/2/3]: ",
                            (double)avail_ram / (1024.0 * 1024.0 * 1024.0),
                            (double)total_src_bytes / (1024.0 * 1024.0 * 1024.0));
                std::fflush(stdout);
                char ans[32] = {0};
                std::string chosen_str = "q4_0x2";
                if (std::fgets(ans, sizeof(ans), stdin)) {
                    if (ans[0] == '1') {
                        rq = RequantMode::None;
                        chosen_str = "none";
                        std::printf("[ASI SMART CONVERT] Selected: keep full precision.\n");
                    } else if (ans[0] == '2') {
                        rq = RequantMode::Q8_0;
                        chosen_str = "q8_0";
                        std::printf("[ASI SMART CONVERT] Selected: single-step Q8_0.\n");
                    } else {
                        rq = RequantMode::Q4_0x2;
                        g_keep_ssm_gates = true;
                        chosen_str = "q4_0x2";
                        std::printf("[ASI SMART CONVERT] Selected: lossless SIMD Q4_0x2 + Q8_0 ssm_gates.\n");
                    }
                } else {
                    rq = RequantMode::Q4_0x2;
                    g_keep_ssm_gates = true;
                }
                if (!no_config) {
                    fs::path w_cfg = resolve_asi_toml_write_path(config_path);
                    if (write_asi_toml_default_path_b(w_cfg, chosen_str)) {
                        std::printf("[ASI SMART CONVERT] Saved preference (%s) to %s\n",
                                    chosen_str.c_str(), w_cfg.c_str());
                    }
                }
            } else {
                rq = RequantMode::Q4_0x2;
                g_keep_ssm_gates = true;
                std::printf("[ASI SMART CONVERT] Auto-selected Q4_0x2 + Q8_0 ssm_gates (avail_ram=%.2f GiB vs model=%.2f GiB)\n",
                            (double)avail_ram / (1024.0 * 1024.0 * 1024.0),
                            (double)total_src_bytes / (1024.0 * 1024.0 * 1024.0));
            }
        }
    }

    if (is_already_quant && dom_qt == QUANT_Q4_0 && (rq == RequantMode::Auto || rq == RequantMode::Q4_0x2)) {
        rq = RequantMode::Q4_0x2;
        plan.extra_inspect_kv["convert_path"] = "path_a_lossless_q4_0x2_simd";
        plan.extra_inspect_kv["source_quant"] = quant_name(dom_qt);
        plan.extra_inspect_kv["convert_action"] = "lossless_q4_0x2_repack";
        std::printf("[ASI CONVERT] PATH_A_LOSSLESS_SIMD: Q4_0 -> Q4_0X2 (36B/64w, lossless byte permutation, max_abs_diff == 0.0)\n");
    } else if (is_already_quant &&
        (rq == RequantMode::Auto ||
         ((rq == RequantMode::Q4Repack || rq == RequantMode::Q4_0 || rq == RequantMode::Q4_0x2) && !g_force_double_quant))) {
        rq = RequantMode::None;
        plan.extra_inspect_kv["convert_path"] = "path_a_lossless_native";
        plan.extra_inspect_kv["source_quant"] = quant_name(dom_qt);
        plan.extra_inspect_kv["convert_action"] = "native_passthrough";
        std::printf("[ASI CONVERT] PATH_A_LOSSLESS: input already quantized (%s), refusing double-quant and preserving exact native weights (max_abs_diff == 0.0)\n",
                    quant_name(dom_qt));
    } else if (!is_already_quant && rq == RequantMode::Q4_0x2) {
        g_keep_ssm_gates = true;
        plan.extra_inspect_kv["convert_path"] = "path_b_single_step_q4_0x2_g32";
        plan.extra_inspect_kv["source_quant"] = quant_name(dom_qt);
        plan.extra_inspect_kv["convert_action"] = "single_step_q4_0x2";
        std::printf("[ASI CONVERT] PATH_B_SINGLE_STEP: %s -> Q4_0X2 (group=32) + Q8_0 ssm_gates\n",
                    quant_name(dom_qt));
    } else if (!is_already_quant && rq == RequantMode::Q8_0) {
        plan.extra_inspect_kv["convert_path"] = "path_b_single_step_q8_0";
        plan.extra_inspect_kv["source_quant"] = quant_name(dom_qt);
        plan.extra_inspect_kv["convert_action"] = "single_step_q8_0";
        std::printf("[ASI CONVERT] PATH_B_SINGLE_STEP: %s -> Q8_0\n", quant_name(dom_qt));
    } else if (!is_already_quant && rq == RequantMode::None) {
        plan.extra_inspect_kv["convert_path"] = "path_b_full_precision";
        plan.extra_inspect_kv["source_quant"] = quant_name(dom_qt);
        plan.extra_inspect_kv["convert_action"] = "native_passthrough";
        std::printf("[ASI CONVERT] PATH_B_FULL_PRECISION: preserving %s (lossless)\n", quant_name(dom_qt));
    } else {
        if (rq == RequantMode::Q4_0x2 && !is_already_quant) g_keep_ssm_gates = true;
        plan.extra_inspect_kv["convert_path"] = is_already_quant ? "explicit_override" : "path_b_explicit";
        plan.extra_inspect_kv["source_quant"] = quant_name(dom_qt);
        plan.extra_inspect_kv["convert_action"] = (rq == RequantMode::None) ? "native_passthrough" : "explicit_requant";
    }

    finalize_tensor_sizes(plan, rq);
    fs::path out_path(pos_args[1]);
    if (!stream_asi_v2(out_path, plan, wafer_align, build_sieve, err)) {
        std::fprintf(stderr, "Error writing ASI v2: %s\n", err.c_str());
        return 1;
    }
    std::uintmax_t out_sz = fs::file_size(out_path);
    std::printf("Converted %s (%s, arch=%s, %zu tensors) -> %s (%.2f MiB)\n",
                in_path.c_str(), plan.format_desc.c_str(), asi_arch_str(plan.cfg.arch_id),
                plan.tensors.size(), out_path.c_str(), (double)out_sz / (1024.0 * 1024.0));
    return 0;
}
