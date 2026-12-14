#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "asi_telemetry.h"
#include "asi_cpu.h"
#include "asi_platform.h"

#include <ctype.h>
#include <dirent.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <unistd.h>

typedef struct {
    _Atomic size_t turn;
    AsiTelEvent    ev;
} AsiTelSlot;

typedef struct {
    AsiTelBus          pub; /* MUST be first member */
    uint32_t           cap;
    size_t             cap_mask;
    _Atomic size_t     head;
    size_t             tail; /* single-consumer */
    _Atomic uint64_t   seq_gen;
    _Atomic uint64_t   emitted;
    _Atomic uint64_t   delivered;
    _Atomic uint64_t   dropped;
    AsiTelSlot        *slots;
} AsiTelBusImpl;

uint64_t asi_tel_default_mask_for_level(AsiTelLevel level)
{
    switch (level) {
        case ASI_TEL_OFF:        return ASI_TEL_MASK_NONE;
        case ASI_TEL_LIGHT:      return ASI_TEL_MASK_LIGHT;
        case ASI_TEL_DETAILED:   return ASI_TEL_MASK_DETAILED;
        case ASI_TEL_DIAGNOSTIC: return ASI_TEL_MASK_DIAGNOSTIC;
        default:                 return ASI_TEL_MASK_LIGHT;
    }
}

static uint32_t next_pow2_u32(uint32_t v)
{
    if (v < 16u) return 16u;
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

AsiTelBus *asi_tel_bus_create(uint32_t ring_capacity, AsiTelLevel level, uint64_t mask)
{
    uint32_t cap = next_pow2_u32(ring_capacity ? ring_capacity : ASI_TEL_DEFAULT_RING_CAP);
    AsiTelBusImpl *b = (AsiTelBusImpl *)calloc(1, sizeof(AsiTelBusImpl));
    if (!b) return NULL;
    b->slots = (AsiTelSlot *)calloc(cap, sizeof(AsiTelSlot));
    if (!b->slots) {
        free(b);
        return NULL;
    }
    b->cap = cap;
    b->cap_mask = (size_t)cap - 1u;
    for (uint32_t i = 0; i < cap; ++i) {
        atomic_init(&b->slots[i].turn, (size_t)i);
    }
    atomic_init(&b->head, 0u);
    b->tail = 0u;
    atomic_init(&b->seq_gen, 0ULL);
    atomic_init(&b->emitted, 0ULL);
    atomic_init(&b->delivered, 0ULL);
    atomic_init(&b->dropped, 0ULL);

    b->pub.level = (uint32_t)level;
    b->pub.mask = (mask == 0ULL && level != ASI_TEL_OFF) ? asi_tel_default_mask_for_level(level) : mask;
    return &b->pub;
}

void asi_tel_bus_destroy(AsiTelBus *bus)
{
    if (!bus) return;
    AsiTelBusImpl *b = (AsiTelBusImpl *)bus;
    free(b->slots);
    free(b);
}

void asi_tel_bus_configure(AsiTelBus *bus, AsiTelLevel level, uint64_t mask)
{
    if (!bus) return;
    bus->mask = (mask == 0ULL && level != ASI_TEL_OFF) ? asi_tel_default_mask_for_level(level) : mask;
    bus->level = (uint32_t)level;
}

int asi_tel_emit(AsiTelBus *bus, AsiTelEvent *ev)
{
    if (!bus || !ev) return -1;
    if (!asi_tel_wants(bus, ev->category)) return 0;

    AsiTelBusImpl *b = (AsiTelBusImpl *)bus;
    atomic_fetch_add_explicit(&b->emitted, 1ULL, memory_order_relaxed);

    if (ev->ts_ns == 0ULL) ev->ts_ns = asi_monotonic_ns();
    ev->seq = atomic_fetch_add_explicit(&b->seq_gen, 1ULL, memory_order_relaxed) + 1ULL;

    size_t pos = atomic_load_explicit(&b->head, memory_order_relaxed);
    for (;;) {
        AsiTelSlot *slot = &b->slots[pos & b->cap_mask];
        size_t turn = atomic_load_explicit(&slot->turn, memory_order_acquire);
        intptr_t diff = (intptr_t)turn - (intptr_t)pos;
        if (diff == 0) {
            if (atomic_compare_exchange_weak_explicit(
                    &b->head, &pos, pos + 1u,
                    memory_order_relaxed, memory_order_relaxed)) {
                slot->ev = *ev;
                atomic_store_explicit(&slot->turn, pos + 1u, memory_order_release);
                return 0;
            }
        } else if (diff < 0) {
            /* Ring is full: never block inference, account drop and return */
            atomic_fetch_add_explicit(&b->dropped, 1ULL, memory_order_relaxed);
            return -1;
        } else {
            pos = atomic_load_explicit(&b->head, memory_order_relaxed);
        }
    }
}

int asi_tel_poll(AsiTelBus *bus, AsiTelEvent *out_ev)
{
    if (!bus || !out_ev) return -1;
    AsiTelBusImpl *b = (AsiTelBusImpl *)bus;
    size_t pos = b->tail;
    AsiTelSlot *slot = &b->slots[pos & b->cap_mask];
    size_t turn = atomic_load_explicit(&slot->turn, memory_order_acquire);
    intptr_t diff = (intptr_t)turn - (intptr_t)(pos + 1u);
    if (diff != 0) return 0; /* empty or writer in-flight */

    *out_ev = slot->ev;
    atomic_store_explicit(&slot->turn, pos + b->cap, memory_order_release);
    b->tail = pos + 1u;
    atomic_fetch_add_explicit(&b->delivered, 1ULL, memory_order_relaxed);
    return 1;
}

void asi_tel_stats(const AsiTelBus *bus, AsiTelBusStats *out_stats)
{
    if (!out_stats) return;
    memset(out_stats, 0, sizeof(*out_stats));
    if (!bus) return;
    const AsiTelBusImpl *b = (const AsiTelBusImpl *)bus;
    size_t head = atomic_load_explicit(&((AsiTelBusImpl *)b)->head, memory_order_relaxed);
    size_t tail = b->tail;
    uint64_t occ = (head >= tail) ? (uint64_t)(head - tail) : 0ULL;
    if (occ > b->cap) occ = b->cap;
    out_stats->emitted = atomic_load_explicit(&((AsiTelBusImpl *)b)->emitted, memory_order_relaxed);
    out_stats->delivered = atomic_load_explicit(&((AsiTelBusImpl *)b)->delivered, memory_order_relaxed);
    out_stats->dropped = atomic_load_explicit(&((AsiTelBusImpl *)b)->dropped, memory_order_relaxed);
    out_stats->ring_capacity = b->cap;
    out_stats->ring_occupancy = (uint32_t)occ;
}

int asi_tel_query_capabilities(AsiTelCapabilities *out)
{
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    out->abi_version = ASI_TELEMETRY_ABI_VERSION;
    long nprocs = sysconf(_SC_NPROCESSORS_ONLN);
    out->n_cpus_online = (nprocs > 0) ? (uint32_t)nprocs : 1u;
    asi_cpu_feature_string(out->cpu_features, sizeof(out->cpu_features));

    out->has_avx2 = (strstr(out->cpu_features, "AVX2") != NULL) ? 1u : 0u;
    out->has_fma  = (strstr(out->cpu_features, "FMA") != NULL) ? 1u : 0u;
    out->has_f16c = (strstr(out->cpu_features, "F16C") != NULL) ? 1u : 0u;
    out->o_direct_supported = 1u;
    out->mincore_supported = 1u;

    FILE *fm = fopen("/proc/meminfo", "r");
    if (fm) {
        char line[256];
        while (fgets(line, sizeof(line), fm)) {
            unsigned long long kb = 0ULL;
            if (sscanf(line, "MemTotal: %llu kB", &kb) == 1)
                out->host_mem_total_bytes = kb * 1024ULL;
            else if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1)
                out->host_mem_avail_bytes = kb * 1024ULL;
        }
        fclose(fm);
    }

    out->perf_event_paranoid = 2;
    FILE *fp = fopen("/proc/sys/kernel/perf_event_paranoid", "r");
    if (fp) {
        int val = 2;
        if (fscanf(fp, "%d", &val) == 1) out->perf_event_paranoid = val;
        fclose(fp);
    }
    if (out->perf_event_paranoid <= 0) {
        out->hw_pmu_available = 1u;
        snprintf(out->hw_pmu_reason, sizeof(out->hw_pmu_reason), "available");
    } else {
        out->hw_pmu_available = 0u;
        snprintf(out->hw_pmu_reason, sizeof(out->hw_pmu_reason),
                 "unavailable (perf_event_paranoid=%d; unprivileged HW PMU blocked)",
                 out->perf_event_paranoid);
    }
    return 0;
}

int asi_tel_sample_os_memory(AsiTelMemorySnapshot *out)
{
    if (!out) return -1;
    memset(out, 0, sizeof(*out));

    FILE *fs = fopen("/proc/self/status", "r");
    if (fs) {
        char line[256];
        while (fgets(line, sizeof(line), fs)) {
            unsigned long long kb = 0ULL;
            unsigned int thr = 0u;
            if (sscanf(line, "VmRSS: %llu kB", &kb) == 1) out->vm_rss_bytes = kb * 1024ULL;
            else if (sscanf(line, "VmHWM: %llu kB", &kb) == 1) out->vm_hwm_bytes = kb * 1024ULL;
            else if (sscanf(line, "VmSize: %llu kB", &kb) == 1) out->vm_size_bytes = kb * 1024ULL;
            else if (sscanf(line, "Threads: %u", &thr) == 1) out->thread_count = thr;
        }
        fclose(fs);
    }

    FILE *fsm = fopen("/proc/self/smaps_rollup", "r");
    if (fsm) {
        char line[256];
        while (fgets(line, sizeof(line), fsm)) {
            unsigned long long kb = 0ULL;
            if (sscanf(line, "Pss: %llu kB", &kb) == 1) {
                out->pss_bytes = kb * 1024ULL;
                break;
            }
        }
        fclose(fsm);
    }

    FILE *fio = fopen("/proc/self/io", "r");
    if (fio) {
        char line[256];
        while (fgets(line, sizeof(line), fio)) {
            unsigned long long b = 0ULL;
            if (sscanf(line, "read_bytes: %llu", &b) == 1) out->io_read_bytes = b;
            else if (sscanf(line, "write_bytes: %llu", &b) == 1) out->io_write_bytes = b;
        }
        fclose(fio);
    }

    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        out->minor_faults = (uint64_t)ru.ru_minflt;
        out->major_faults = (uint64_t)ru.ru_majflt;
        out->user_cpu_us = (uint64_t)ru.ru_utime.tv_sec * 1000000ULL + (uint64_t)ru.ru_utime.tv_usec;
        out->sys_cpu_us  = (uint64_t)ru.ru_stime.tv_sec * 1000000ULL + (uint64_t)ru.ru_stime.tv_usec;
    }
    return 0;
}

const char *asi_tel_event_type_name(uint32_t event_type)
{
    switch (event_type) {
        case ASI_TEL_EVT_MODEL_OPEN:     return "MODEL_OPEN";
        case ASI_TEL_EVT_MODEL_CLOSE:    return "MODEL_CLOSE";
        case ASI_TEL_EVT_SESSION_CREATE: return "SESSION_CREATE";
        case ASI_TEL_EVT_SESSION_RESET:  return "SESSION_RESET";
        case ASI_TEL_EVT_SESSION_FREE:   return "SESSION_FREE";
        case ASI_TEL_EVT_TOKENIZE:       return "TOKENIZE";
        case ASI_TEL_EVT_PREFILL_STEP:   return "PREFILL_STEP";
        case ASI_TEL_EVT_DECODE_STEP:    return "DECODE_STEP";
        case ASI_TEL_EVT_SAMPLE_STEP:    return "SAMPLE_STEP";
        case ASI_TEL_EVT_MEMORY_SAMPLE:  return "MEMORY_SAMPLE";
        case ASI_TEL_EVT_KERNEL_INFO:    return "KERNEL_INFO";
        case ASI_TEL_EVT_LAYER_EXEC:     return "LAYER_EXEC";
        case ASI_TEL_EVT_OP_MATH:        return "OP_MATH";
        case ASI_TEL_EVT_SIEVE_STEP:     return "SIEVE_STEP";
        case ASI_TEL_EVT_SIEVE_VERIFY:   return "SIEVE_VERIFY";
        case ASI_TEL_EVT_DIEBING_STEP:   return "DIEBING_STEP";
        case ASI_TEL_EVT_ANCHOR_OP:      return "ANCHOR_OP";
        case ASI_TEL_EVT_GRAMMAR_STEP:   return "GRAMMAR_STEP";
        case ASI_TEL_EVT_STORAGE_EVENT:  return "STORAGE_EVENT";
        case ASI_TEL_EVT_DIAG_NOTICE:    return "DIAG_NOTICE";
        default:                         return "NONE";
    }
}

const char *asi_tel_provenance_name(uint32_t provenance)
{
    switch (provenance) {
        case ASI_SIG_MEASURED:    return "measured";
        case ASI_SIG_CALCULATED:  return "calculated";
        case ASI_SIG_ESTIMATED:   return "estimated";
        case ASI_SIG_UNAVAILABLE: return "unavailable";
        default:                  return "unknown";
    }
}

const char *asi_tel_level_name(uint32_t level)
{
    switch (level) {
        case ASI_TEL_OFF:        return "OFF";
        case ASI_TEL_LIGHT:      return "LIGHT";
        case ASI_TEL_DETAILED:   return "DETAILED";
        case ASI_TEL_DIAGNOSTIC: return "DIAGNOSTIC";
        default:                 return "UNKNOWN";
    }
}

typedef struct {
    char  *buf;
    size_t cap;
    size_t pos;
} JsonWriter;

static void jw_raw(JsonWriter *jw, const char *s)
{
    if (!s || jw->pos >= jw->cap) return;
    size_t rem = jw->cap - jw->pos;
    int n = snprintf(jw->buf + jw->pos, rem, "%s", s);
    if (n > 0) {
        size_t adv = ((size_t)n < rem) ? (size_t)n : (rem - 1u);
        jw->pos += adv;
    }
}

static void jw_str(JsonWriter *jw, const char *s)
{
    if (jw->pos + 2u >= jw->cap) return;
    jw->buf[jw->pos++] = '"';
    if (s) {
        for (const unsigned char *p = (const unsigned char *)s; *p && jw->pos + 8u < jw->cap; ++p) {
            unsigned char c = *p;
            if (c == '"' || c == '\\') {
                jw->buf[jw->pos++] = '\\';
                jw->buf[jw->pos++] = (char)c;
            } else if (c == '\n') {
                jw->buf[jw->pos++] = '\\'; jw->buf[jw->pos++] = 'n';
            } else if (c == '\r') {
                jw->buf[jw->pos++] = '\\'; jw->buf[jw->pos++] = 'r';
            } else if (c == '\t') {
                jw->buf[jw->pos++] = '\\'; jw->buf[jw->pos++] = 't';
            } else if (c < 0x20u) {
                int n = snprintf(jw->buf + jw->pos, jw->cap - jw->pos, "\\u%04x", (unsigned)c);
                if (n > 0) jw->pos += (size_t)n;
            } else {
                jw->buf[jw->pos++] = (char)c;
            }
        }
    }
    if (jw->pos < jw->cap) jw->buf[jw->pos++] = '"';
    if (jw->pos < jw->cap) jw->buf[jw->pos] = '\0';
}

#define JW_FMT(jw, ...) do { \
    if ((jw)->pos < (jw)->cap) { \
        size_t _rem = (jw)->cap - (jw)->pos; \
        int _n = snprintf((jw)->buf + (jw)->pos, _rem, __VA_ARGS__); \
        if (_n > 0) (jw)->pos += ((size_t)_n < _rem) ? (size_t)_n : (_rem - 1u); \
    } \
} while (0)

static double safe_dbl(double v) { return isfinite(v) ? v : 0.0; }

int asi_tel_event_to_ndjson(const AsiTelEvent *ev, char *buf, size_t cap)
{
    if (!ev || !buf || cap < 64u) return -1;
    JsonWriter jw = { buf, cap, 0u };
    buf[0] = '\0';

    JW_FMT(&jw,
           "{\"schema_version\":\"%s\",\"abi_version\":%u,\"seq\":%llu,"
           "\"ts_ns\":%llu,\"dur_ns\":%llu,\"session_id\":%u,"
           "\"token_idx\":%d,\"layer_idx\":%d,\"event_type\":\"%s\","
           "\"category\":%llu,\"level\":\"%s\",\"provenance\":\"%s\","
           "\"status\":%d,\"data\":{",
           ASI_TEL_SCHEMA_VERSION, ASI_TELEMETRY_ABI_VERSION,
           (unsigned long long)ev->seq,
           (unsigned long long)ev->ts_ns,
           (unsigned long long)ev->dur_ns,
           ev->session_id, ev->token_idx, ev->layer_idx,
           asi_tel_event_type_name(ev->event_type),
           (unsigned long long)ev->category,
           asi_tel_level_name(ev->level),
           asi_tel_provenance_name(ev->provenance),
           ev->status);

    switch (ev->event_type) {
        case ASI_TEL_EVT_MODEL_OPEN:
        case ASI_TEL_EVT_MODEL_CLOSE:
            JW_FMT(&jw,
                   "\"arch_id\":%u,\"n_layers\":%u,\"hidden_size\":%u,"
                   "\"intermediate_size\":%u,\"vocab_size\":%u,\"n_tensors\":%u,"
                   "\"n_sections\":%u,\"flags\":%u,\"file_size_bytes\":%llu,"
                   "\"weights_bytes\":%llu,\"has_sieve_section\":%u,"
                   "\"has_graph_section\":%u,\"sig_present\":%u,\"model_name\":",
                   ev->data.model.arch_id, ev->data.model.n_layers, ev->data.model.hidden_size,
                   ev->data.model.intermediate_size, ev->data.model.vocab_size,
                   ev->data.model.n_tensors, ev->data.model.n_sections, ev->data.model.flags,
                   (unsigned long long)ev->data.model.file_size_bytes,
                   (unsigned long long)ev->data.model.weights_bytes,
                   ev->data.model.has_sieve_section, ev->data.model.has_graph_section,
                   ev->data.model.sig_present);
            jw_str(&jw, ev->data.model.model_name);
            break;

        case ASI_TEL_EVT_SESSION_CREATE:
        case ASI_TEL_EVT_SESSION_RESET:
        case ASI_TEL_EVT_SESSION_FREE:
            JW_FMT(&jw,
                   "\"max_ctx\":%u,\"n_threads\":%u,\"sieve_mode\":%u,\"sieve_k\":%u,"
                   "\"kv_state_bytes\":%llu,\"ssm_state_bytes\":%llu,"
                   "\"sieve_sketch_bytes\":%llu,\"sieve_build_ms\":%.3f,"
                   "\"stream_evict\":%u,\"speculative\":%u",
                   ev->data.session.max_ctx, ev->data.session.n_threads,
                   ev->data.session.sieve_mode, ev->data.session.sieve_k,
                   (unsigned long long)ev->data.session.kv_state_bytes,
                   (unsigned long long)ev->data.session.ssm_state_bytes,
                   (unsigned long long)ev->data.session.sieve_sketch_bytes,
                   safe_dbl(ev->data.session.sieve_build_ms),
                   ev->data.session.stream_evict, ev->data.session.speculative);
            break;

        case ASI_TEL_EVT_TOKENIZE:
            JW_FMT(&jw,
                   "\"is_decode\":%u,\"flags\":%u,\"input_bytes\":%u,"
                   "\"output_tokens\":%u,\"output_bytes\":%u,\"vocab_size\":%u",
                   ev->data.tokenize.is_decode, ev->data.tokenize.flags,
                   ev->data.tokenize.input_bytes, ev->data.tokenize.output_tokens,
                   ev->data.tokenize.output_bytes, ev->data.tokenize.vocab_size);
            break;

        case ASI_TEL_EVT_PREFILL_STEP:
        case ASI_TEL_EVT_DECODE_STEP:
            JW_FMT(&jw,
                   "\"pos\":%u,\"n_tokens\":%u,\"token_id\":%d,\"is_prefill\":%u,"
                   "\"is_speculative\":%u,\"cache_hit\":%u,\"tok_per_sec\":%.3f,"
                   "\"eff_bw_gbps\":%.3f",
                   ev->data.step.pos, ev->data.step.n_tokens, ev->data.step.token_id,
                   ev->data.step.is_prefill, ev->data.step.is_speculative,
                   ev->data.step.cache_hit, safe_dbl(ev->data.step.tok_per_sec),
                   safe_dbl(ev->data.step.eff_bw_gbps));
            break;

        case ASI_TEL_EVT_SAMPLE_STEP: {
            JW_FMT(&jw,
                   "\"token_id\":%d,\"temperature\":%.4f,\"top_k\":%u,\"top_p\":%.4f,"
                   "\"top1_logit\":%.4f,\"top2_logit\":%.4f,\"margin\":%.4f,"
                   "\"top1_logprob\":%.5f,\"entropy_nats\":%.5f,\"n_finite\":%u,"
                   "\"token_text\":",
                   ev->data.sample.token_id, safe_dbl(ev->data.sample.temperature),
                   ev->data.sample.top_k, safe_dbl(ev->data.sample.top_p),
                   safe_dbl(ev->data.sample.top1_logit), safe_dbl(ev->data.sample.top2_logit),
                   safe_dbl(ev->data.sample.margin), safe_dbl(ev->data.sample.top1_logprob),
                   safe_dbl(ev->data.sample.entropy_nats), ev->data.sample.n_finite);
            jw_str(&jw, ev->data.sample.token_text);
            jw_raw(&jw, ",\"topk\":[");
            uint32_t k = ev->data.sample.topk_count;
            if (k > ASI_TEL_TOPK_MAX) k = ASI_TEL_TOPK_MAX;
            for (uint32_t i = 0; i < k; ++i) {
                JW_FMT(&jw, "%s{\"id\":%d,\"logit\":%.4f,\"prob\":%.6f}",
                       (i ? "," : ""), ev->data.sample.topk_ids[i],
                       safe_dbl(ev->data.sample.topk_logits[i]),
                       safe_dbl(ev->data.sample.topk_probs[i]));
            }
            jw_raw(&jw, "]");
            break;
        }

        case ASI_TEL_EVT_MEMORY_SAMPLE:
            JW_FMT(&jw,
                   "\"vm_rss_bytes\":%llu,\"vm_hwm_bytes\":%llu,\"vm_size_bytes\":%llu,"
                   "\"pss_bytes\":%llu,\"minor_faults\":%llu,\"major_faults\":%llu,"
                   "\"io_read_bytes\":%llu,\"io_write_bytes\":%llu,"
                   "\"user_cpu_us\":%llu,\"sys_cpu_us\":%llu,\"thread_count\":%u",
                   (unsigned long long)ev->data.memory.vm_rss_bytes,
                   (unsigned long long)ev->data.memory.vm_hwm_bytes,
                   (unsigned long long)ev->data.memory.vm_size_bytes,
                   (unsigned long long)ev->data.memory.pss_bytes,
                   (unsigned long long)ev->data.memory.minor_faults,
                   (unsigned long long)ev->data.memory.major_faults,
                   (unsigned long long)ev->data.memory.io_read_bytes,
                   (unsigned long long)ev->data.memory.io_write_bytes,
                   (unsigned long long)ev->data.memory.user_cpu_us,
                   (unsigned long long)ev->data.memory.sys_cpu_us,
                   ev->data.memory.thread_count);
            break;

        case ASI_TEL_EVT_KERNEL_INFO:
            jw_raw(&jw, "\"isa_features\":");
            jw_str(&jw, ev->data.kernel.isa_features);
            jw_raw(&jw, ",\"arch_name\":");
            jw_str(&jw, ev->data.kernel.arch_name);
            jw_raw(&jw, ",\"lmhead_mode\":");
            jw_str(&jw, ev->data.kernel.lmhead_mode);
            JW_FMT(&jw,
                   ",\"n_threads\":%u,\"lmhead_k\":%u,\"avx2_fma_f16c\":%u,"
                   "\"blis_prefill\":%u,\"chunkwy_enabled\":%u,\"q6k_dot2\":%u,"
                   "\"q4k_dot2\":%u,\"has_q4_repack\":%u,\"fp32_ref\":%u,"
                   "\"speculative\":%u,\"spec_gate\":%u,\"stream_evict\":%u,"
                   "\"ffn_sparse_keep\":%.3f",
                   ev->data.kernel.n_threads, ev->data.kernel.lmhead_k,
                   ev->data.kernel.avx2_fma_f16c, ev->data.kernel.blis_prefill,
                   ev->data.kernel.chunkwy_enabled, ev->data.kernel.q6k_dot2,
                   ev->data.kernel.q4k_dot2, ev->data.kernel.has_q4_repack,
                   ev->data.kernel.fp32_ref, ev->data.kernel.speculative,
                   ev->data.kernel.spec_gate, ev->data.kernel.stream_evict,
                   safe_dbl(ev->data.kernel.ffn_sparse_keep));
            break;

        case ASI_TEL_EVT_LAYER_EXEC:
            JW_FMT(&jw,
                   "\"layer_kind\":%u,\"pos\":%u,\"batch_size\":%u,\"hidden_size\":%u,"
                   "\"attn_proj_ns\":%llu,\"ssm_or_gqa_ns\":%llu,\"ffn_ns\":%llu,"
                   "\"weight_bytes\":%llu,\"est_flops\":%llu,\"ffn_sparse_keep\":%.3f",
                   ev->data.layer.layer_kind, ev->data.layer.pos,
                   ev->data.layer.batch_size, ev->data.layer.hidden_size,
                   (unsigned long long)ev->data.layer.attn_proj_ns,
                   (unsigned long long)ev->data.layer.ssm_or_gqa_ns,
                   (unsigned long long)ev->data.layer.ffn_ns,
                   (unsigned long long)ev->data.layer.weight_bytes,
                   (unsigned long long)ev->data.layer.est_flops,
                   safe_dbl(ev->data.layer.ffn_sparse_keep));
            break;

        case ASI_TEL_EVT_OP_MATH:
            jw_raw(&jw, "\"op_name\":");
            jw_str(&jw, ev->data.math.op_name);
            JW_FMT(&jw,
                   ",\"op_kind\":%u,\"quant_type\":%u,\"dim_in\":%u,\"dim_out\":%u,"
                   "\"batch_size\":%u,\"zero_count\":%u,\"nan_inf_count\":%u,"
                   "\"total_elems\":%u,\"l2_norm\":%.6f,\"rms\":%.6f,"
                   "\"min_val\":%.6f,\"max_val\":%.6f",
                   ev->data.math.op_kind, ev->data.math.quant_type,
                   ev->data.math.dim_in, ev->data.math.dim_out,
                   ev->data.math.batch_size, ev->data.math.zero_count,
                   ev->data.math.nan_inf_count, ev->data.math.total_elems,
                   safe_dbl(ev->data.math.l2_norm), safe_dbl(ev->data.math.rms),
                   safe_dbl(ev->data.math.min_val), safe_dbl(ev->data.math.max_val));
            break;

        case ASI_TEL_EVT_SIEVE_STEP:
            JW_FMT(&jw,
                   "\"mode\":%u,\"top_k\":%u,\"batch_size\":%u,\"candidates_eval\":%u,"
                   "\"is_spec\":%u,\"stage1_ns\":%llu,\"stage2_ns\":%llu,"
                   "\"coarse_bytes\":%llu,\"fine_bytes\":%llu",
                   ev->data.sieve.mode, ev->data.sieve.top_k,
                   ev->data.sieve.batch_size, ev->data.sieve.candidates_eval,
                   ev->data.sieve.is_spec,
                   (unsigned long long)ev->data.sieve.stage1_ns,
                   (unsigned long long)ev->data.sieve.stage2_ns,
                   (unsigned long long)ev->data.sieve.coarse_bytes,
                   (unsigned long long)ev->data.sieve.fine_bytes);
            break;

        case ASI_TEL_EVT_SIEVE_VERIFY:
            JW_FMT(&jw,
                   "\"top_k\":%u,\"exact_top1_id\":%d,\"sieve_top1_id\":%d,"
                   "\"exact_top1_logit\":%.4f,\"sieve_top1_logit\":%.4f,"
                   "\"true_top1_coarse_rank\":%u,\"top10_recall_count\":%u,"
                   "\"top64_recall_count\":%u,\"top1_match\":%u,"
                   "\"kl_divergence\":%.6f,\"bandwidth_reduction_ratio\":%.3f,"
                   "\"exact_ns\":%llu,\"sieve_ns\":%llu",
                   ev->data.sieve_verify.top_k, ev->data.sieve_verify.exact_top1_id,
                   ev->data.sieve_verify.sieve_top1_id,
                   safe_dbl(ev->data.sieve_verify.exact_top1_logit),
                   safe_dbl(ev->data.sieve_verify.sieve_top1_logit),
                   ev->data.sieve_verify.true_top1_coarse_rank,
                   ev->data.sieve_verify.top10_recall_count,
                   ev->data.sieve_verify.top64_recall_count,
                   ev->data.sieve_verify.top1_match,
                   safe_dbl(ev->data.sieve_verify.kl_divergence),
                   safe_dbl(ev->data.sieve_verify.bandwidth_reduction_ratio),
                   (unsigned long long)ev->data.sieve_verify.exact_ns,
                   (unsigned long long)ev->data.sieve_verify.sieve_ns);
            break;

        case ASI_TEL_EVT_DIEBING_STEP:
            JW_FMT(&jw,
                   "\"kind\":%u,\"pos\":%u,\"token_id\":%d,\"draft_kind\":%u,"
                   "\"draft_len\":%u,\"accepted_count\":%u,\"accepted_mask\":%u,"
                   "\"drafted_ids\":[%d,%d,%d,%d],\"first_reject_pred_id\":%d,"
                   "\"cooldown\":%u,\"consec_misses\":%u,"
                   "\"total_eval_calls\":%llu,\"total_cache_hits\":%llu,"
                   "\"total_batches\":%llu,\"total_drafted\":%llu,"
                   "\"total_accepted\":%llu,\"total_misses\":%llu,\"total_gate_skips\":%llu",
                   ev->data.diebing.kind, ev->data.diebing.pos, ev->data.diebing.token_id,
                   ev->data.diebing.draft_kind, ev->data.diebing.draft_len,
                   ev->data.diebing.accepted_count, ev->data.diebing.accepted_mask,
                   ev->data.diebing.drafted_ids[0], ev->data.diebing.drafted_ids[1],
                   ev->data.diebing.drafted_ids[2], ev->data.diebing.drafted_ids[3],
                   ev->data.diebing.first_reject_pred_id,
                   ev->data.diebing.cooldown, ev->data.diebing.consec_misses,
                   (unsigned long long)ev->data.diebing.total_eval_calls,
                   (unsigned long long)ev->data.diebing.total_cache_hits,
                   (unsigned long long)ev->data.diebing.total_batches,
                   (unsigned long long)ev->data.diebing.total_drafted,
                   (unsigned long long)ev->data.diebing.total_accepted,
                   (unsigned long long)ev->data.diebing.total_misses,
                   (unsigned long long)ev->data.diebing.total_gate_skips);
            break;

        case ASI_TEL_EVT_ANCHOR_OP:
            JW_FMT(&jw,
                   "\"op\":%u,\"cp_id\":%u,\"parent_cp_id\":%u,\"n_tokens\":%u,"
                   "\"branch_status\":%u,\"live_slots\":%u,\"physical_kv_pages\":%u,"
                   "\"logical_kv_pages\":%u,\"shared_kv_pages\":%u,"
                   "\"cow_reuses\":%llu,\"cow_allocs\":%llu,\"label\":",
                   ev->data.anchor.op, ev->data.anchor.cp_id, ev->data.anchor.parent_cp_id,
                   ev->data.anchor.n_tokens, ev->data.anchor.branch_status,
                   ev->data.anchor.live_slots, ev->data.anchor.physical_kv_pages,
                   ev->data.anchor.logical_kv_pages, ev->data.anchor.shared_kv_pages,
                   (unsigned long long)ev->data.anchor.cow_reuses,
                   (unsigned long long)ev->data.anchor.cow_allocs);
            jw_str(&jw, ev->data.anchor.label);
            break;

        case ASI_TEL_EVT_GRAMMAR_STEP:
            JW_FMT(&jw,
                   "\"dispatch_mode\":%u,\"n_legal_tokens\":%u,"
                   "\"total_calls\":%llu,\"sparse_calls\":%llu",
                   ev->data.grammar.dispatch_mode, ev->data.grammar.n_legal_tokens,
                   (unsigned long long)ev->data.grammar.total_calls,
                   (unsigned long long)ev->data.grammar.sparse_calls);
            break;

        case ASI_TEL_EVT_STORAGE_EVENT:
            JW_FMT(&jw,
                   "\"op\":%u,\"plan_mode\":%u,\"o_direct_active\":%u,"
                   "\"n_tensors_pinned\":%u,\"n_tensors_cold\":%u,\"recommended_batch\":%u,"
                   "\"quartz_pinned_bytes\":%llu,\"wafer_ring_bytes\":%llu,"
                   "\"ssd_bytes_read\":%llu,\"ssd_read_ns\":%llu,\"wafer_reads\":%llu,"
                   "\"quartz_hits\":%llu,\"quartz_lookups\":%llu,\"cold_pagecache_pct\":%.2f",
                   ev->data.storage.op, ev->data.storage.plan_mode,
                   ev->data.storage.o_direct_active, ev->data.storage.n_tensors_pinned,
                   ev->data.storage.n_tensors_cold, ev->data.storage.recommended_batch,
                   (unsigned long long)ev->data.storage.quartz_pinned_bytes,
                   (unsigned long long)ev->data.storage.wafer_ring_bytes,
                   (unsigned long long)ev->data.storage.ssd_bytes_read,
                   (unsigned long long)ev->data.storage.ssd_read_ns,
                   (unsigned long long)ev->data.storage.wafer_reads,
                   (unsigned long long)ev->data.storage.quartz_hits,
                   (unsigned long long)ev->data.storage.quartz_lookups,
                   safe_dbl(ev->data.storage.cold_pagecache_pct));
            break;

        case ASI_TEL_EVT_DIAG_NOTICE:
            JW_FMT(&jw, "\"code\":%u,\"is_error\":%u,\"signal_name\":",
                   ev->data.diag.code, ev->data.diag.is_error);
            jw_str(&jw, ev->data.diag.signal_name);
            jw_raw(&jw, ",\"message\":");
            jw_str(&jw, ev->data.diag.message);
            break;

        default:
            break;
    }

    jw_raw(&jw, "}}\n");
    return (int)jw.pos;
}

static void jw_sig_num(JsonWriter *jw, int *first, const char *name, double val,
                       const char *unit, const char *status, const char *note)
{
    JW_FMT(jw, "%s\"%s\":{\"value\":%.4f,\"unit\":\"%s\",\"status\":\"%s\"",
           (*first ? "" : ","), name, safe_dbl(val), unit ? unit : "", status ? status : "measured");
    if (note && note[0]) {
        jw_raw(jw, ",\"note\":");
        jw_str(jw, note);
    }
    jw_raw(jw, "}");
    *first = 0;
}

static void jw_sig_str(JsonWriter *jw, int *first, const char *name, const char *val,
                       const char *unit, const char *status)
{
    JW_FMT(jw, "%s\"%s\":{\"value\":", (*first ? "" : ","), name);
    jw_str(jw, val ? val : "");
    JW_FMT(jw, ",\"unit\":\"%s\",\"status\":\"%s\"}", unit ? unit : "", status ? status : "measured");
    *first = 0;
}

static void jw_sig_unavail(JsonWriter *jw, int *first, const char *name,
                           const char *unit, const char *note)
{
    JW_FMT(jw, "%s\"%s\":{\"value\":null,\"unit\":\"%s\",\"status\":\"unavailable\",\"note\":",
           (*first ? "" : ","), name, unit ? unit : "");
    jw_str(jw, note ? note : "unavailable");
    jw_raw(jw, "}");
    *first = 0;
}

int asi_tel_build_outerflow_handshake(const AsiTelCapabilities *caps,
                                      const char *default_08b_path,
                                      const char *default_27b_path,
                                      char *buf,
                                      size_t cap)
{
    if (!buf || cap < 512u) return -1;
    AsiTelCapabilities local_caps;
    if (!caps) {
        asi_tel_query_capabilities(&local_caps);
        caps = &local_caps;
    }
    AsiTelMemorySnapshot mem;
    asi_tel_sample_os_memory(&mem);

    const char *m08 = (default_08b_path && default_08b_path[0])
        ? default_08b_path : "qwen35_08b_v27_vm.asi";
    const char *m27 = (default_27b_path && default_27b_path[0])
        ? default_27b_path : "qwen38_27b_v27_r4.asi";

    JsonWriter jw = { buf, cap, 0u };
    buf[0] = '\0';

    jw_raw(&jw, "{\"type\":\"handshake\",\"schema\":\"outerflow.tel.v1\",\"engine\":\"ASI v2.7\","
                "\"session_id\":\"asi-v27-live\",\"commands\":[");

    jw_raw(&jw, "{\"cmd\":\"generate\",\"label\":\"Run Inference\",\"args\":{\"prompt\":\"Explain CPU cache hierarchy briefly.\",\"max_tokens\":24,\"temperature\":0.0},\"description\":\"Run real ASI v2.7 generation and stream live telemetry\"},");
    jw_raw(&jw, "{\"cmd\":\"configure_telemetry\",\"label\":\"Telemetry: DETAILED\",\"args\":{\"level\":\"DETAILED\"},\"description\":\"Enable per-layer, Sieve, Die-Bing, Anchor & Storage events\"},");
    jw_raw(&jw, "{\"cmd\":\"configure_telemetry\",\"label\":\"Telemetry: DIAGNOSTIC\",\"args\":{\"level\":\"DIAGNOSTIC\"},\"description\":\"Enable live activation tensor L2/RMS/min/max/NaN diagnostics\"},");
    jw_raw(&jw, "{\"cmd\":\"configure_telemetry\",\"label\":\"Telemetry: LIGHT\",\"args\":{\"level\":\"LIGHT\"},\"description\":\"Low-overhead lifecycle, step, sample and OS memory telemetry\"},");
    jw_raw(&jw, "{\"cmd\":\"load_model\",\"label\":\"Load 0.8B v2.7\",\"args\":{\"path\":");
    jw_str(&jw, m08);
    jw_raw(&jw, "},\"description\":\"Load Qwen3.5 0.8B v2.7 cartridge\"},");
    jw_raw(&jw, "{\"cmd\":\"create_session\",\"label\":\"New Session\",\"args\":{\"max_ctx\":2048,\"n_threads\":2},\"description\":\"Create or recreate ASI inference session\"},");
    jw_raw(&jw, "{\"cmd\":\"reset_session\",\"label\":\"Reset KV/SSM\",\"args\":{},\"description\":\"Clear KV cache and DeltaNet recurrent state\"},");
    jw_raw(&jw, "{\"cmd\":\"inspect_kernels\",\"label\":\"Inspect Kernels\",\"args\":{},\"description\":\"Query active AVX2/BLIS/ChunkWY/Sieve kernels\"},");
    jw_raw(&jw, "{\"cmd\":\"anchor_fork\",\"label\":\"Anchor Fork\",\"args\":{\"label\":\"of_branch\"},\"description\":\"Snapshot CoW ASITREE1 checkpoint\"},");
    jw_raw(&jw, "{\"cmd\":\"anchor_stats\",\"label\":\"Anchor Stats\",\"args\":{},\"description\":\"Query CoW KV page sharing and branch provenance\"},");
    jw_raw(&jw, "{\"cmd\":\"load_vm_planner\",\"label\":\"Load 27B Planner\",\"args\":{\"path\":");
    jw_str(&jw, m27);
    jw_raw(&jw, ",\"ram_budget_mb\":1536,\"max_ctx\":128,\"n_threads\":2},\"description\":\"Init 27B Larger-Than-RAM Quartz + Wafer-Stream O_DIRECT planner\"},");
    jw_raw(&jw, "{\"cmd\":\"planner_stats\",\"label\":\"Probe 27B mincore\",\"args\":{\"measure_mincore\":1},\"description\":\"Measure cold tensor page-cache residency via mincore()\"},");
    jw_raw(&jw, "{\"cmd\":\"get_capabilities\",\"label\":\"Host Capabilities\",\"args\":{},\"description\":\"Query CPU ISA, RAM, and PMU availability\"}");

    jw_raw(&jw, "],\"signals\":[");
    JW_FMT(&jw,
           "{\"name\":\"host.cpus\",\"value\":%u,\"unit\":\"cores\",\"status\":\"measured\"},"
           "{\"name\":\"host.mem_avail_gib\",\"value\":%.2f,\"unit\":\"GiB\",\"status\":\"measured\"},"
           "{\"name\":\"memory.vm_rss_mib\",\"value\":%.2f,\"unit\":\"MiB\",\"status\":\"measured\"},"
           "{\"name\":\"host.isa\",\"value\":",
           caps->n_cpus_online,
           (double)caps->host_mem_avail_bytes / (1024.0 * 1024.0 * 1024.0),
           (double)mem.vm_rss_bytes / (1024.0 * 1024.0));
    jw_str(&jw, caps->cpu_features);
    jw_raw(&jw, ",\"unit\":\"\",\"status\":\"measured\"},");
    jw_raw(&jw, "{\"name\":\"hw.pmu.cycles\",\"value\":null,\"unit\":\"cycles\",\"status\":\"unavailable\",\"note\":");
    jw_str(&jw, caps->hw_pmu_reason);
    jw_raw(&jw, "},{\"name\":\"hw.pmu.ipc\",\"value\":null,\"unit\":\"IPC\",\"status\":\"unavailable\",\"note\":");
    jw_str(&jw, caps->hw_pmu_reason);
    jw_raw(&jw, "}]}\n");
    return (int)jw.pos;
}

int asi_tel_event_to_outerflow_ndjson(const AsiTelEvent *ev,
                                      uint64_t dropped_total,
                                      char *buf,
                                      size_t cap)
{
    if (!ev || !buf || cap < 128u) return -1;
    JsonWriter jw = { buf, cap, 0u };
    buf[0] = '\0';

    JW_FMT(&jw,
           "{\"schema\":\"outerflow.tel.v1\",\"engine\":\"ASI v2.7\","
           "\"session_id\":\"asi-%u\",\"seq\":%llu,\"ts_ns\":%llu,"
           "\"dropped_events\":%llu,\"signals\":{",
           ev->session_id,
           (unsigned long long)ev->seq,
           (unsigned long long)ev->ts_ns,
           (unsigned long long)dropped_total);

    int first = 1;
    switch (ev->event_type) {
        case ASI_TEL_EVT_MODEL_OPEN:
            jw_sig_str(&jw, &first, "model.name", ev->data.model.model_name, "", "measured");
            jw_sig_num(&jw, &first, "model.layers", (double)ev->data.model.n_layers, "layers", "measured", NULL);
            jw_sig_num(&jw, &first, "model.hidden_size", (double)ev->data.model.hidden_size, "dim", "measured", NULL);
            jw_sig_num(&jw, &first, "model.tensors", (double)ev->data.model.n_tensors, "count", "measured", NULL);
            jw_sig_num(&jw, &first, "model.size_mib", (double)ev->data.model.file_size_bytes / (1024.0 * 1024.0), "MiB", "measured", NULL);
            jw_sig_num(&jw, &first, "model.load_ms", (double)ev->dur_ns * 1e-6, "ms", "measured", NULL);
            break;

        case ASI_TEL_EVT_SESSION_CREATE:
        case ASI_TEL_EVT_SESSION_RESET:
            jw_sig_num(&jw, &first, "session.max_ctx", (double)ev->data.session.max_ctx, "tok", "measured", NULL);
            jw_sig_num(&jw, &first, "session.n_threads", (double)ev->data.session.n_threads, "threads", "measured", NULL);
            break;

        case ASI_TEL_EVT_TOKENIZE:
            jw_sig_num(&jw, &first, "tokenize.dur_ms", (double)ev->dur_ns * 1e-6, "ms", "measured", NULL);
            jw_sig_num(&jw, &first, "tokenize.tokens", (double)ev->data.tokenize.output_tokens, "tok", "measured", NULL);
            break;

        case ASI_TEL_EVT_PREFILL_STEP:
            jw_sig_num(&jw, &first, "prefill.dur_ms", (double)ev->dur_ns * 1e-6, "ms", "measured", NULL);
            jw_sig_num(&jw, &first, "prefill.tokens", (double)ev->data.step.n_tokens, "tok", "measured", NULL);
            jw_sig_num(&jw, &first, "prefill.tok_per_sec", ev->data.step.tok_per_sec, "tok/s", "calculated", NULL);
            break;

        case ASI_TEL_EVT_DECODE_STEP:
            jw_sig_num(&jw, &first, "decode.ms_per_tok", (double)ev->dur_ns * 1e-6, "ms", "measured", NULL);
            jw_sig_num(&jw, &first, "decode.tok_per_sec", ev->data.step.tok_per_sec, "tok/s", "calculated", NULL);
            jw_sig_num(&jw, &first, "decode.eff_bw_gbps", ev->data.step.eff_bw_gbps, "GB/s", "calculated", NULL);
            jw_sig_num(&jw, &first, "decode.pos", (double)ev->data.step.pos, "pos", "measured", NULL);
            break;

        case ASI_TEL_EVT_SAMPLE_STEP:
            jw_sig_num(&jw, &first, "sample.token_id", (double)ev->data.sample.token_id, "id", "measured", NULL);
            jw_sig_str(&jw, &first, "sample.token_text", ev->data.sample.token_text, "", "measured");
            jw_sig_num(&jw, &first, "sample.entropy_nats", (double)ev->data.sample.entropy_nats, "nats", "measured", "top-64 softmax");
            jw_sig_num(&jw, &first, "sample.margin", (double)ev->data.sample.margin, "logit", "measured", NULL);
            jw_sig_num(&jw, &first, "sample.top1_logit", (double)ev->data.sample.top1_logit, "logit", "measured", NULL);
            jw_sig_num(&jw, &first, "sample.top1_logprob", (double)ev->data.sample.top1_logprob, "logp", "measured", NULL);
            break;

        case ASI_TEL_EVT_MEMORY_SAMPLE:
            jw_sig_num(&jw, &first, "memory.vm_rss_mib", (double)ev->data.memory.vm_rss_bytes / (1024.0 * 1024.0), "MiB", "measured", NULL);
            jw_sig_num(&jw, &first, "memory.vm_hwm_mib", (double)ev->data.memory.vm_hwm_bytes / (1024.0 * 1024.0), "MiB", "measured", NULL);
            jw_sig_num(&jw, &first, "memory.pss_mib", (double)ev->data.memory.pss_bytes / (1024.0 * 1024.0), "MiB", "measured", NULL);
            jw_sig_num(&jw, &first, "memory.major_faults", (double)ev->data.memory.major_faults, "faults", "measured", NULL);
            jw_sig_num(&jw, &first, "memory.minor_faults", (double)ev->data.memory.minor_faults, "faults", "measured", NULL);
            jw_sig_num(&jw, &first, "memory.io_read_mib", (double)ev->data.memory.io_read_bytes / (1024.0 * 1024.0), "MiB", "measured", NULL);
            break;

        case ASI_TEL_EVT_KERNEL_INFO:
            jw_sig_str(&jw, &first, "kernel.arch", ev->data.kernel.arch_name, "", "measured");
            jw_sig_str(&jw, &first, "kernel.lmhead_mode", ev->data.kernel.lmhead_mode, "", "measured");
            jw_sig_num(&jw, &first, "kernel.lmhead_k", (double)ev->data.kernel.lmhead_k, "cands", "measured", NULL);
            jw_sig_num(&jw, &first, "kernel.avx2_fma_f16c", (double)ev->data.kernel.avx2_fma_f16c, "bool", "measured", NULL);
            jw_sig_num(&jw, &first, "kernel.ffn_sparse_keep", (double)ev->data.kernel.ffn_sparse_keep, "ratio", "measured", NULL);
            break;

        case ASI_TEL_EVT_LAYER_EXEC:
            jw_sig_num(&jw, &first, "layer.index", (double)ev->layer_idx, "idx", "measured", NULL);
            jw_sig_num(&jw, &first, "layer.dur_ms", (double)ev->dur_ns * 1e-6, "ms", "measured", NULL);
            if (ev->data.layer.ssm_or_gqa_ns > 0ULL)
                jw_sig_num(&jw, &first, "layer.attn_or_ssm_ms", (double)ev->data.layer.ssm_or_gqa_ns * 1e-6, "ms", "measured", NULL);
            if (ev->data.layer.ffn_ns > 0ULL)
                jw_sig_num(&jw, &first, "layer.ffn_ms", (double)ev->data.layer.ffn_ns * 1e-6, "ms", "measured", NULL);
            if (ev->data.layer.weight_bytes > 0ULL && ev->dur_ns > 0ULL)
                jw_sig_num(&jw, &first, "layer.eff_bw_gbps", (double)ev->data.layer.weight_bytes / (double)ev->dur_ns, "GB/s", "calculated", NULL);
            break;

        case ASI_TEL_EVT_OP_MATH:
            jw_sig_str(&jw, &first, "math.op_name", ev->data.math.op_name, "", "measured");
            jw_sig_num(&jw, &first, "math.l2_norm", ev->data.math.l2_norm, "L2", "measured", NULL);
            jw_sig_num(&jw, &first, "math.rms", ev->data.math.rms, "RMS", "measured", NULL);
            jw_sig_num(&jw, &first, "math.min", (double)ev->data.math.min_val, "val", "measured", NULL);
            jw_sig_num(&jw, &first, "math.max", (double)ev->data.math.max_val, "val", "measured", NULL);
            jw_sig_num(&jw, &first, "math.nan_inf", (double)ev->data.math.nan_inf_count, "count", "measured", NULL);
            break;

        case ASI_TEL_EVT_SIEVE_STEP:
            jw_sig_num(&jw, &first, "sieve.stage1_ms", (double)ev->data.sieve.stage1_ns * 1e-6, "ms", "measured", NULL);
            jw_sig_num(&jw, &first, "sieve.stage2_ms", (double)ev->data.sieve.stage2_ns * 1e-6, "ms", "measured", NULL);
            jw_sig_num(&jw, &first, "sieve.candidates", (double)ev->data.sieve.candidates_eval, "cands", "measured", NULL);
            if (ev->data.sieve.coarse_bytes + ev->data.sieve.fine_bytes > 0ULL)
                jw_sig_num(&jw, &first, "sieve.total_mib", (double)(ev->data.sieve.coarse_bytes + ev->data.sieve.fine_bytes) / (1024.0 * 1024.0), "MiB", "calculated", NULL);
            break;

        case ASI_TEL_EVT_DIEBING_STEP:
            jw_sig_num(&jw, &first, "diebing.draft_len", (double)ev->data.diebing.draft_len, "tok", "measured", NULL);
            jw_sig_num(&jw, &first, "diebing.accepted", (double)ev->data.diebing.accepted_count, "tok", "measured", NULL);
            jw_sig_num(&jw, &first, "diebing.cache_hits", (double)ev->data.diebing.total_cache_hits, "count", "measured", NULL);
            jw_sig_num(&jw, &first, "diebing.batches", (double)ev->data.diebing.total_batches, "count", "measured", NULL);
            if (ev->data.diebing.total_drafted > 0ULL)
                jw_sig_num(&jw, &first, "diebing.accept_rate_pct", 100.0 * (double)ev->data.diebing.total_accepted / (double)ev->data.diebing.total_drafted, "%", "calculated", NULL);
            break;

        case ASI_TEL_EVT_ANCHOR_OP:
            jw_sig_num(&jw, &first, "anchor.cp_id", (double)ev->data.anchor.cp_id, "id", "measured", NULL);
            jw_sig_num(&jw, &first, "anchor.live_slots", (double)ev->data.anchor.live_slots, "slots", "measured", NULL);
            jw_sig_num(&jw, &first, "anchor.shared_kv_pages", (double)ev->data.anchor.shared_kv_pages, "pages", "measured", NULL);
            jw_sig_num(&jw, &first, "anchor.cow_reuses", (double)ev->data.anchor.cow_reuses, "count", "measured", NULL);
            break;

        case ASI_TEL_EVT_STORAGE_EVENT:
            jw_sig_num(&jw, &first, "storage.plan_mode", (double)ev->data.storage.plan_mode, "mode", "measured", NULL);
            jw_sig_num(&jw, &first, "storage.quartz_mib", (double)ev->data.storage.quartz_pinned_bytes / (1024.0 * 1024.0), "MiB", "measured", NULL);
            jw_sig_num(&jw, &first, "storage.wafer_ring_mib", (double)ev->data.storage.wafer_ring_bytes / (1024.0 * 1024.0), "MiB", "measured", NULL);
            jw_sig_num(&jw, &first, "storage.ssd_read_mib", (double)ev->data.storage.ssd_bytes_read / (1024.0 * 1024.0), "MiB", "measured", NULL);
            jw_sig_num(&jw, &first, "storage.cold_pagecache_pct", ev->data.storage.cold_pagecache_pct, "%", "measured", "mincore()");
            break;

        default:
            jw_sig_unavail(&jw, &first, "event.unmapped", "", asi_tel_event_type_name(ev->event_type));
            break;
    }

    jw_raw(&jw, "}}\n");
    return (int)jw.pos;
}
