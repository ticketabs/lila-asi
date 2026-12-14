#include "asi_planner.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "asi_cpu.h"
#include "asi_v2.h"

#define WAFER_RING_SLOTS     16u
#define WAFER_RING_SLOT_SIZE (2u * 1024u * 1024u) /* 16 * 2 MiB = 32 MiB */
#define WAFER_OD_ALIGN       4096u
#define EMBED_CACHE_ROWS     1024u

typedef struct {
    int32_t  weight_idx;
    uint8_t *buf;         /* 4096-aligned base */
    size_t   buf_cap;
    const uint8_t *ptr;   /* buf + alignment_slop */
    int      ready;       /* 1 if loaded, 0 if pending/empty */
    int      in_flight;   /* 1 if worker is reading */
    int      pin_count;
    uint64_t lru_tick;
} WaferSlot;

typedef struct {
    int32_t  token_id;
    uint8_t *row_data;
    uint64_t lru_tick;
    int      valid;
} EmbedCacheEntry;

struct AsiPlanner {
    char           *asi_path;
    AsiV2Cartridge  cart;
    int             owns_meta_bufs; /* 1 in Larger-than-RAM mode (no full-file mmap) */
    uint8_t        *meta_blob;      /* Holds non-weight sections (tokenizer, graph, sieve) */
    size_t          meta_blob_size;
    AsiV2TensorEntry *tensors_copy;
    AsiV2SectionEntry *sections_copy;

    AsiPlannerStats stats;
    AsiGraphVM     *vm;
    int             mmap_stream;

    /* Quartz Runner: pinned buffers per tensor (NULL if cold) */
    uint8_t       **pinned_ptrs;
    uint64_t       *tensor_hits;
    int32_t         embed_tensor_idx;

    /* Small Quartz token_embd row cache (for Larger-than-RAM) */
    EmbedCacheEntry *embed_cache;
    size_t           embed_row_bytes;
    uint8_t         *embed_od_tmp;
    size_t           embed_od_tmp_cap;
    uint64_t         embed_tick;
    pthread_mutex_t  embed_mu;

    /* Wafer-Stream: O_DIRECT fd + QD=16 <=32 MiB ring buffer + async worker */
    int              direct_fd;
    uint64_t         weights_file_base; /* file offset of weights_data */
    WaferSlot        ring[WAFER_RING_SLOTS];
    struct {
        uint8_t *buf;
        size_t   cap;
        int32_t  widx;
        int      pin_count;
        uint64_t lru_tick;
    } large_slots[4];                   /* staging buffers for cold tensors > 2 MiB */
    uint64_t         ring_tick;

    /* Async prefetch queue (QD=16) */
    int32_t          pq[WAFER_RING_SLOTS];
    uint32_t         pq_head;
    uint32_t         pq_tail;
    uint32_t         pq_count;
    int              io_stop;
    pthread_t        io_thread;
    int              io_thread_started;
    pthread_mutex_t  io_mu;
    pthread_cond_t   io_cv;
    pthread_cond_t   io_done_cv;
    AsiTelBus       *tel_bus;
    uint32_t         tel_session_id;
};

#include "asi_telemetry.h"

static void planner_emit_storage(AsiPlanner *p, uint32_t op, uint64_t dur_ns)
{
    if (!p || !asi_tel_wants(p->tel_bus, ASI_TEL_CAT_STORAGE)) return;
    AsiTelEvent ev;
    memset(&ev, 0, sizeof(ev));
    ev.dur_ns = dur_ns;
    ev.session_id = p->tel_session_id;
    ev.token_idx = -1;
    ev.layer_idx = -1;
    ev.event_type = ASI_TEL_EVT_STORAGE_EVENT;
    ev.category = ASI_TEL_CAT_STORAGE;
    ev.level = ASI_TEL_DETAILED;
    ev.provenance = ASI_SIG_MEASURED;
    ev.data.storage.op = op;
    ev.data.storage.plan_mode = (uint32_t)p->stats.mode;
    ev.data.storage.o_direct_active = p->stats.o_direct_active;
    ev.data.storage.n_tensors_pinned = p->stats.n_tensors_pinned;
    ev.data.storage.n_tensors_cold = p->stats.n_tensors_cold;
    ev.data.storage.recommended_batch = p->stats.recommended_batch;
    ev.data.storage.quartz_pinned_bytes = p->stats.quartz_pinned_bytes;
    ev.data.storage.wafer_ring_bytes = p->stats.wafer_ring_bytes;
    ev.data.storage.ssd_bytes_read = p->stats.ssd_bytes_read;
    ev.data.storage.ssd_read_ns = p->stats.ssd_read_ns;
    ev.data.storage.wafer_reads = p->stats.wafer_reads;
    ev.data.storage.quartz_hits = p->stats.quartz_hits;
    ev.data.storage.quartz_lookups = p->stats.quartz_lookups;
    ev.data.storage.cold_pagecache_pct = p->stats.cold_pagecache_pct;
    asi_tel_emit(p->tel_bus, &ev);
}

void asi_planner_set_telemetry(AsiPlanner *p, AsiTelBus *bus, uint32_t session_id)
{
    if (!p) return;
    p->tel_bus = bus;
    p->tel_session_id = session_id;
    if (p->vm) asi_graph_vm_set_telemetry(p->vm, bus, session_id);
    planner_emit_storage(p, ASI_TEL_STOR_PLANNER_INIT, 0ULL);
}

static void read_host_meminfo(uint64_t *total_out, uint64_t *avail_out)
{
    uint64_t total_kb = 0, avail_kb = 0;
    FILE *f = fopen("/proc/meminfo", "r");
    if (f) {
        char line[256];
        while (fgets(line, sizeof(line), f)) {
            unsigned long long v = 0;
            if (sscanf(line, "MemTotal: %llu kB", &v) == 1) total_kb = (uint64_t)v;
            else if (sscanf(line, "MemAvailable: %llu kB", &v) == 1) avail_kb = (uint64_t)v;
        }
        fclose(f);
    }
    *total_out = (total_kb > 0) ? (total_kb * 1024ULL) : (4ULL * 1024ULL * 1024ULL * 1024ULL);
    *avail_out = (avail_kb > 0) ? (avail_kb * 1024ULL) : (*total_out / 2ULL);
}

static uint64_t read_u64_or_max(const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f) return UINT64_MAX;
    char buf[128] = {0};
    if (!fgets(buf, sizeof(buf), f)) { fclose(f); return UINT64_MAX; }
    fclose(f);
    if (strncmp(buf, "max", 3) == 0) return UINT64_MAX;
    unsigned long long v = 0;
    if (sscanf(buf, "%llu", &v) == 1) return (uint64_t)v;
    return UINT64_MAX;
}

static void read_cgroup_mem_limits(uint64_t *cg_max_out,
                                   uint64_t *cg_high_out,
                                   uint64_t *cg_cur_out,
                                   double   *psi_some_avg10_out)
{
    *cg_max_out = UINT64_MAX;
    *cg_high_out = UINT64_MAX;
    *cg_cur_out = 0;
    *psi_some_avg10_out = 0.0;

    FILE *f = fopen("/proc/self/cgroup", "r");
    if (!f) return;
    char line[512];
    char cg_v2_rel[512] = {0};
    char cg_v1_mem_rel[512] = {0};
    while (fgets(line, sizeof(line), f)) {
        char *c1 = strchr(line, ':');
        if (!c1) continue;
        char *c2 = strchr(c1 + 1, ':');
        if (!c2) continue;
        *c1 = '\0';
        *c2 = '\0';
        const char *subsys = c1 + 1;
        char *rel = c2 + 1;
        size_t len = strlen(rel);
        while (len > 0 && (rel[len - 1] == '\n' || rel[len - 1] == '\r')) rel[--len] = '\0';
        if (strcmp(line, "0") == 0 && subsys[0] == '\0') {
            snprintf(cg_v2_rel, sizeof(cg_v2_rel), "%s", rel);
        } else if (strstr(subsys, "memory") != NULL) {
            snprintf(cg_v1_mem_rel, sizeof(cg_v1_mem_rel), "%s", rel);
        }
    }
    fclose(f);

    if (cg_v2_rel[0]) {
        char p_max[640], p_high[640], p_cur[640], p_psi[640];
        snprintf(p_max,  sizeof(p_max),  "/sys/fs/cgroup%s/memory.max", cg_v2_rel);
        snprintf(p_high, sizeof(p_high), "/sys/fs/cgroup%s/memory.high", cg_v2_rel);
        snprintf(p_cur,  sizeof(p_cur),  "/sys/fs/cgroup%s/memory.current", cg_v2_rel);
        snprintf(p_psi,  sizeof(p_psi),  "/sys/fs/cgroup%s/memory.pressure", cg_v2_rel);
        *cg_max_out = read_u64_or_max(p_max);
        *cg_high_out = read_u64_or_max(p_high);
        uint64_t cur = read_u64_or_max(p_cur);
        *cg_cur_out = (cur == UINT64_MAX) ? 0 : cur;
        FILE *pf = fopen(p_psi, "r");
        if (pf) {
            char pl[256];
            while (fgets(pl, sizeof(pl), pf)) {
                double a10 = 0.0;
                if (sscanf(pl, "some avg10=%lf", &a10) == 1) {
                    *psi_some_avg10_out = a10;
                    break;
                }
            }
            fclose(pf);
        }
        return;
    }

    if (cg_v1_mem_rel[0]) {
        char p_lim[640], p_use[640];
        snprintf(p_lim, sizeof(p_lim), "/sys/fs/cgroup/memory%s/memory.limit_in_bytes", cg_v1_mem_rel);
        snprintf(p_use, sizeof(p_use), "/sys/fs/cgroup/memory%s/memory.usage_in_bytes", cg_v1_mem_rel);
        uint64_t lim = read_u64_or_max(p_lim);
        if (lim > (1ULL << 50)) lim = UINT64_MAX;
        *cg_max_out = lim;
        uint64_t use = read_u64_or_max(p_use);
        *cg_cur_out = (use == UINT64_MAX) ? 0 : use;
    }
}

static const AsiV2TensorEntry *find_cart_tensor(const AsiV2Cartridge *cart, const char *name)
{
    for (uint32_t i = 0; i < cart->n_tensors; ++i) {
        if (strcmp(cart->tensors[i].name, name) == 0) return &cart->tensors[i];
    }
    return NULL;
}

static uint64_t estimate_runtime_overhead_bytes(const AsiPlanner *p,
                                              uint32_t max_ctx,
                                              uint32_t max_batch,
                                              int expect_sieve)
{
    const AsiV2Cartridge *cart = &p->cart;
    const AsiV2ModelConfig *c = &cart->config;
    uint32_t H = c->hidden_size > 0 ? c->hidden_size : 4096u;
    uint32_t V = c->vocab_size > 0 ? c->vocab_size : 151936u;
    const AsiV2TensorEntry *fg0 = find_cart_tensor(cart, "blk.0.ffn_gate.weight");
    uint32_t ffn = (fg0 && fg0->shape[1] > 0) ? (uint32_t)fg0->shape[1] : H * 4u;
    uint32_t max_dim = (ffn > H) ? ffn : H;
    if (max_dim < 8192u) max_dim = 8192u;
    uint32_t max_b = (max_batch > 4u) ? max_batch : 4u;

    /* 1. Metadata + process/glibc/OpenMP baseline */
    uint64_t oh = 24ULL * 1024ULL * 1024ULL;
    oh += (uint64_t)p->meta_blob_size;
    oh += (uint64_t)cart->n_tensors * sizeof(AsiV2TensorEntry);
    oh += (uint64_t)cart->header.n_sections * sizeof(AsiV2SectionEntry);

    /* 2. Wafer ring buffer */
    oh += (uint64_t)WAFER_RING_SLOTS * WAFER_RING_SLOT_SIZE;

    /* 3. Partitioned large cold staging slots (> 2 MiB):
     *    slots 0..2 for medium tensors (<= 32 MiB), slot 3 for 1 oversized tensor (> 32 MiB)
     *    + Pass 2 pin staging buffer */
    int has_separate_output = (find_cart_tensor(cart, "output.weight") != NULL);
    uint64_t top3_med[3] = {0, 0, 0};
    uint64_t max_oversize = 0;
    uint64_t max_pinnable = 0;
    uint64_t emb_row_bytes = (uint64_t)H * 2ULL;
    for (uint32_t i = 0; i < cart->n_tensors; ++i) {
        const AsiV2TensorEntry *t = &cart->tensors[i];
        int is_emb = (strcmp(t->name, "token_embd.weight") == 0);
        if (is_emb) {
            if (t->shape[1] > 0) emb_row_bytes = t->data_size / t->shape[1];
            if (has_separate_output) continue; /* Only skip if output.weight is separate */
        }
        if (t->data_size + 2u * WAFER_OD_ALIGN > WAFER_RING_SLOT_SIZE) {
            uint64_t sz = t->data_size + 2u * WAFER_OD_ALIGN;
            if (sz > 32ULL * 1024ULL * 1024ULL) {
                if (sz > max_oversize) max_oversize = sz;
            } else if (sz > top3_med[2]) {
                top3_med[2] = sz;
                for (int k = 2; k > 0 && top3_med[k] > top3_med[k - 1]; --k) {
                    uint64_t tmp = top3_med[k - 1];
                    top3_med[k - 1] = top3_med[k];
                    top3_med[k] = tmp;
                }
            }
        }
        if (strcmp(t->name, "output.weight") != 0 &&
            t->data_size <= 128ULL * 1024ULL * 1024ULL &&
            t->data_size > max_pinnable) {
            max_pinnable = t->data_size;
        }
    }
    for (int k = 0; k < 3; ++k) oh += top3_med[k];
    oh += max_oversize;
    if (max_pinnable > 0) oh += max_pinnable + 2u * WAFER_OD_ALIGN;

    /* 4. KV cache + DeltaNet recurrent states */
    uint32_t n_layers = c->n_layers;
    uint32_t n_kv = c->n_kv_heads > 0 ? c->n_kv_heads : (c->n_heads > 0 ? c->n_heads : 8u);
    uint32_t hd = c->head_dim > 0 ? c->head_dim : (c->n_heads > 0 ? (H / c->n_heads) : 128u);
    char tname[128];
    for (uint32_t l = 0; l < n_layers; ++l) {
        snprintf(tname, sizeof(tname), "blk.%u.ssm_a", l);
        const AsiV2TensorEntry *ta = find_cart_tensor(cart, tname);
        if (ta) {
            snprintf(tname, sizeof(tname), "blk.%u.ssm_conv1d.weight", l);
            const AsiV2TensorEntry *tc = find_cart_tensor(cart, tname);
            snprintf(tname, sizeof(tname), "blk.%u.ssm_out.weight", l);
            const AsiV2TensorEntry *to = find_cart_tensor(cart, tname);
            uint64_t k_conv = (tc && tc->shape[0] > 1) ? (tc->shape[0] - 1u) : 3u;
            uint64_t qkv_dim = (tc && tc->shape[1] > 0) ? tc->shape[1] : H * 2ULL;
            uint64_t nh = (ta->shape[0] > 0) ? ta->shape[0] : 32ULL;
            uint64_t v_total = (to && to->shape[0] > 0) ? to->shape[0] : (nh * 128ULL);
            uint64_t kd = hd > 0 ? hd : 128ULL;
            oh += (k_conv * qkv_dim + v_total * kd) * sizeof(float);
        } else {
            oh += 2ULL * (uint64_t)max_ctx * (uint64_t)n_kv * (uint64_t)hd * sizeof(uint16_t);
        }
    }

    /* 5. Activation slots (including SLOT_LOGITS = max_b * V), Q8 scratch, embed row cache */
    oh += 13ULL * (uint64_t)max_b * (uint64_t)max_dim * sizeof(float);
    oh += (uint64_t)max_b * (uint64_t)V * sizeof(float);
    oh += (uint64_t)max_b * ((uint64_t)(max_dim + 63u) / 64u) * 96ULL;
    oh += (uint64_t)EMBED_CACHE_ROWS * emb_row_bytes;

    /* 6. Sieve 1-bit index + workspace */
    if (expect_sieve) {
        oh += (uint64_t)V * ((uint64_t)(H + 7u) / 8u) + 16ULL * 1024ULL * 1024ULL;
    }

    return oh;
}

static void *planner_aligned_alloc(size_t align, size_t size)
{
    if (size == 0) size = align;
    void *p = NULL;
    if (posix_memalign(&p, align, size) != 0) return NULL;
    memset(p, 0, size);
    return p;
}

static int pread_exact(int fd, void *buf, size_t len, uint64_t off)
{
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < len) {
        ssize_t n = pread(fd, p + got, len - got, (off_t)(off + got));
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return -1;
        }
        got += (size_t)n;
    }
    return 0;
}

/* Read [file_off, file_off + len) via O_DIRECT into 4096-aligned dst (must have >= len + 8192). */
static const uint8_t *odirect_read_aligned(AsiPlanner *p,
                                           uint8_t *dst,
                                           size_t dst_cap,
                                           uint64_t file_off,
                                           size_t len)
{
    uint64_t align_off = file_off & ~((uint64_t)WAFER_OD_ALIGN - 1ULL);
    size_t slop = (size_t)(file_off - align_off);
    size_t read_len = ((slop + len + WAFER_OD_ALIGN - 1u) / WAFER_OD_ALIGN) * WAFER_OD_ALIGN;
    if (read_len > dst_cap) return NULL;

    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);
    size_t got = 0;
    while (got < read_len) {
        ssize_t n = pread(p->direct_fd, dst + got, read_len - got, (off_t)(align_off + got));
        if (n < 0) {
            if (errno == EINTR) continue;
            return NULL;
        }
        if (n == 0) break; /* EOF on last partial block */
        got += (size_t)n;
    }
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    uint64_t dt_ns = (uint64_t)(ts1.tv_sec - ts0.tv_sec) * 1000000000ULL +
                     (uint64_t)(ts1.tv_nsec - ts0.tv_nsec);
    if (got < slop + len) return NULL;
    __sync_fetch_and_add(&p->stats.ssd_bytes_read, (uint64_t)read_len);
    __sync_fetch_and_add(&p->stats.ssd_read_ns, dt_ns);
    uint64_t wr = __sync_add_and_fetch(&p->stats.wafer_reads, 1ULL);
    if ((wr & 15ULL) == 1ULL) planner_emit_storage(p, ASI_TEL_STOR_WAFER_READ, dt_ns);
    return dst + slop;
}

static int wafer_find_slot_locked(AsiPlanner *p, int32_t widx)
{
    for (uint32_t i = 0; i < WAFER_RING_SLOTS; ++i) {
        if (p->ring[i].weight_idx == widx && (p->ring[i].ready || p->ring[i].in_flight)) {
            return (int)i;
        }
    }
    return -1;
}

static int wafer_pick_victim_locked(AsiPlanner *p)
{
    int best = -1;
    uint64_t best_tick = UINT64_MAX;
    for (uint32_t i = 0; i < WAFER_RING_SLOTS; ++i) {
        if (p->ring[i].in_flight || p->ring[i].pin_count > 0) continue;
        if (p->ring[i].weight_idx < 0) return (int)i;
        if (p->ring[i].lru_tick < best_tick) {
            best_tick = p->ring[i].lru_tick;
            best = (int)i;
        }
    }
    return best;
}

static void *wafer_io_worker(void *arg)
{
    AsiPlanner *p = (AsiPlanner *)arg;
    for (;;) {
        pthread_mutex_lock(&p->io_mu);
        while (p->pq_count == 0 && !p->io_stop) {
            pthread_cond_wait(&p->io_cv, &p->io_mu);
        }
        if (p->io_stop) {
            pthread_mutex_unlock(&p->io_mu);
            break;
        }
        int32_t widx = p->pq[p->pq_head];
        p->pq_head = (p->pq_head + 1u) % WAFER_RING_SLOTS;
        p->pq_count--;

        if (widx < 0 || (uint32_t)widx >= p->cart.n_tensors || p->pinned_ptrs[widx] != NULL) {
            pthread_mutex_unlock(&p->io_mu);
            continue;
        }
        const AsiV2TensorEntry *t = &p->cart.tensors[widx];
        if (t->data_size + 2u * WAFER_OD_ALIGN > WAFER_RING_SLOT_SIZE) {
            pthread_mutex_unlock(&p->io_mu);
            continue;
        }
        if (wafer_find_slot_locked(p, widx) >= 0) {
            pthread_mutex_unlock(&p->io_mu);
            continue;
        }
        int slot = wafer_pick_victim_locked(p);
        if (slot < 0) {
            pthread_mutex_unlock(&p->io_mu);
            continue;
        }
        p->ring[slot].weight_idx = widx;
        p->ring[slot].ready = 0;
        p->ring[slot].in_flight = 1;
        p->ring[slot].lru_tick = ++p->ring_tick;
        uint8_t *buf = p->ring[slot].buf;
        size_t cap = p->ring[slot].buf_cap;
        uint64_t foff = p->weights_file_base + t->data_offset;
        size_t dsize = (size_t)t->data_size;
        pthread_mutex_unlock(&p->io_mu);

        const uint8_t *ptr = odirect_read_aligned(p, buf, cap, foff, dsize);

        pthread_mutex_lock(&p->io_mu);
        p->ring[slot].ptr = ptr;
        p->ring[slot].ready = (ptr != NULL) ? 1 : 0;
        p->ring[slot].in_flight = 0;
        if (!ptr) p->ring[slot].weight_idx = -1;
        pthread_cond_broadcast(&p->io_done_cv);
        pthread_mutex_unlock(&p->io_mu);
    }
    return NULL;
}

static void mmap_advise_tensor(AsiPlanner *p, int32_t widx, int advice)
{
    if (!p || widx < 0 || (uint32_t)widx >= p->cart.n_tensors || !p->cart.weights_data) return;
    const AsiV2TensorEntry *t = &p->cart.tensors[widx];
    if (t->data_size <= 512ULL * 1024ULL) return;
    uintptr_t start = (uintptr_t)(p->cart.weights_data + t->data_offset);
    uintptr_t end = start + (uintptr_t)t->data_size;
    uintptr_t p_start = (advice == MADV_DONTNEED) ? ((start + 4095ULL) & ~4095ULL) : (start & ~4095ULL);
    uintptr_t p_end = (advice == MADV_DONTNEED) ? (end & ~4095ULL) : ((end + 4095ULL) & ~4095ULL);
    if (p_end > p_start) {
        madvise((void *)p_start, (size_t)(p_end - p_start), advice);
    }
}

static void mmap_prefetch_node(void *ctx, uint32_t node_idx, const AsiGraphV2Node *nodes, uint32_t n_nodes)
{
    AsiPlanner *p = (AsiPlanner *)ctx;
    uint32_t lookahead = node_idx + 2u;
    if (lookahead > n_nodes) lookahead = n_nodes;
    for (uint32_t i = node_idx + 1u; i < lookahead; ++i) {
        for (int k = 0; k < 4; ++k) {
            if (nodes[i].weight_idx[k] >= 0) mmap_advise_tensor(p, nodes[i].weight_idx[k], MADV_WILLNEED);
        }
    }
}

static void mmap_release_weight(void *ctx, int32_t weight_idx)
{
    mmap_advise_tensor((AsiPlanner *)ctx, weight_idx, MADV_DONTNEED);
}

static const uint8_t *planner_resolve_weight(void *ctx, int32_t weight_idx)
{
    AsiPlanner *p = (AsiPlanner *)ctx;
    if (weight_idx < 0 || (uint32_t)weight_idx >= p->cart.n_tensors) return NULL;
    __sync_fetch_and_add(&p->stats.quartz_lookups, 1ULL);
    if (p->tensor_hits) __sync_fetch_and_add(&p->tensor_hits[weight_idx], 1ULL);
    if (p->pinned_ptrs[weight_idx]) {
        __sync_fetch_and_add(&p->stats.quartz_hits, 1ULL);
        return p->pinned_ptrs[weight_idx];
    }

    const AsiV2TensorEntry *t = &p->cart.tensors[weight_idx];
    uint64_t foff = p->weights_file_base + t->data_offset;
    size_t dsize = (size_t)t->data_size;

    /* Large tensor fallback (> 2 MiB slot):
     *   - Slot 3: dedicated to oversized tensors (> 32 MiB, e.g., output.weight)
     *   - Slots 0..2: medium cold tensors (2 MiB < need <= 32 MiB), best-fit reuse */
    if (dsize + 2u * WAFER_OD_ALIGN > WAFER_RING_SLOT_SIZE) {
        size_t need = dsize + 2u * WAFER_OD_ALIGN;
        int is_oversize = (need > 32ULL * 1024ULL * 1024ULL) ? 1 : 0;
        int s_lo = is_oversize ? 3 : 0;
        int s_hi = is_oversize ? 4 : 3;
        pthread_mutex_lock(&p->io_mu);
        for (int s = s_lo; s < s_hi; ++s) {
            if (p->large_slots[s].widx == weight_idx && p->large_slots[s].buf) {
                __sync_fetch_and_add(&p->stats.quartz_hits, 1ULL);
                p->large_slots[s].pin_count++;
                p->large_slots[s].lru_tick = ++p->ring_tick;
                uint64_t align_off = foff & ~((uint64_t)WAFER_OD_ALIGN - 1ULL);
                const uint8_t *res = p->large_slots[s].buf + (size_t)(foff - align_off);
                pthread_mutex_unlock(&p->io_mu);
                return res;
            }
        }
        int best = -1;
        uint64_t best_tick = UINT64_MAX;
        for (int s = s_lo; s < s_hi; ++s) {
            if (p->large_slots[s].pin_count > 0) continue;
            if (p->large_slots[s].widx < 0) { best = s; break; }
            if (p->large_slots[s].cap >= need && p->large_slots[s].lru_tick < best_tick) {
                best_tick = p->large_slots[s].lru_tick;
                best = s;
            }
        }
        if (best < 0) {
            best_tick = UINT64_MAX;
            for (int s = s_lo; s < s_hi; ++s) {
                if (p->large_slots[s].pin_count > 0) continue;
                if (p->large_slots[s].lru_tick < best_tick) {
                    best_tick = p->large_slots[s].lru_tick;
                    best = s;
                }
            }
        }
        if (best < 0) {
            pthread_mutex_unlock(&p->io_mu);
            return NULL;
        }
        if (need > p->large_slots[best].cap) {
            free(p->large_slots[best].buf);
            p->large_slots[best].buf = (uint8_t *)planner_aligned_alloc(WAFER_OD_ALIGN, need);
            if (!p->large_slots[best].buf) {
                p->large_slots[best].cap = 0;
                p->large_slots[best].widx = -1;
                pthread_mutex_unlock(&p->io_mu);
                return NULL;
            }
            p->large_slots[best].cap = need;
        }
        p->large_slots[best].widx = weight_idx;
        p->large_slots[best].pin_count = 1;
        p->large_slots[best].lru_tick = ++p->ring_tick;
        uint8_t *lbuf = p->large_slots[best].buf;
        size_t lcap = p->large_slots[best].cap;
        pthread_mutex_unlock(&p->io_mu);
        const uint8_t *res = odirect_read_aligned(p, lbuf, lcap, foff, dsize);
        if (!res) {
            pthread_mutex_lock(&p->io_mu);
            p->large_slots[best].widx = -1;
            p->large_slots[best].pin_count = 0;
            pthread_mutex_unlock(&p->io_mu);
        }
        return res;
    }

    pthread_mutex_lock(&p->io_mu);
    for (;;) {
        int slot = wafer_find_slot_locked(p, weight_idx);
        if (slot >= 0) {
            if (p->ring[slot].in_flight) {
                pthread_cond_wait(&p->io_done_cv, &p->io_mu);
                continue;
            }
            __sync_fetch_and_add(&p->stats.quartz_hits, 1ULL);
            p->ring[slot].pin_count++;
            p->ring[slot].lru_tick = ++p->ring_tick;
            const uint8_t *ptr = p->ring[slot].ptr;
            pthread_mutex_unlock(&p->io_mu);
            return ptr;
        }
        /* Not in ring: allocate a slot and read synchronously */
        slot = wafer_pick_victim_locked(p);
        if (slot < 0) {
            pthread_cond_wait(&p->io_done_cv, &p->io_mu);
            continue;
        }
        p->ring[slot].weight_idx = weight_idx;
        p->ring[slot].ready = 0;
        p->ring[slot].in_flight = 1;
        p->ring[slot].pin_count = 1;
        p->ring[slot].lru_tick = ++p->ring_tick;
        uint8_t *buf = p->ring[slot].buf;
        size_t cap = p->ring[slot].buf_cap;
        pthread_mutex_unlock(&p->io_mu);

        const uint8_t *ptr = odirect_read_aligned(p, buf, cap, foff, dsize);

        pthread_mutex_lock(&p->io_mu);
        p->ring[slot].ptr = ptr;
        p->ring[slot].ready = (ptr != NULL) ? 1 : 0;
        p->ring[slot].in_flight = 0;
        if (!ptr) {
            p->ring[slot].weight_idx = -1;
            p->ring[slot].pin_count = 0;
        }
        pthread_cond_broadcast(&p->io_done_cv);
        pthread_mutex_unlock(&p->io_mu);
        return ptr;
    }
}

static void planner_release_weight(void *ctx, int32_t weight_idx)
{
    AsiPlanner *p = (AsiPlanner *)ctx;
    if (weight_idx < 0 || (uint32_t)weight_idx >= p->cart.n_tensors) return;
    if (p->pinned_ptrs[weight_idx]) return;

    pthread_mutex_lock(&p->io_mu);
    for (int s = 0; s < 4; ++s) {
        if (p->large_slots[s].widx == weight_idx && p->large_slots[s].pin_count > 0) {
            p->large_slots[s].pin_count--;
            pthread_mutex_unlock(&p->io_mu);
            return;
        }
    }
    int slot = wafer_find_slot_locked(p, weight_idx);
    if (slot >= 0 && p->ring[slot].pin_count > 0) {
        p->ring[slot].pin_count--;
    }
    pthread_mutex_unlock(&p->io_mu);
}

static void planner_prefetch_node(void *ctx, uint32_t node_idx, const AsiGraphV2Node *nodes, uint32_t n_nodes)
{
    AsiPlanner *p = (AsiPlanner *)ctx;
    if (!p->io_thread_started) return;

    pthread_mutex_lock(&p->io_mu);
    uint32_t lookahead = node_idx + 8u;
    if (lookahead > n_nodes) lookahead = n_nodes;
    for (uint32_t i = node_idx + 1u; i < lookahead && p->pq_count < WAFER_RING_SLOTS; ++i) {
        for (int k = 0; k < 4; ++k) {
            int32_t widx = nodes[i].weight_idx[k];
            if (widx < 0 || (uint32_t)widx >= p->cart.n_tensors) continue;
            if (p->pinned_ptrs[widx]) continue;
            if (p->cart.tensors[widx].data_size + 2u * WAFER_OD_ALIGN > WAFER_RING_SLOT_SIZE) continue;
            if (wafer_find_slot_locked(p, widx) >= 0) continue;
            int queued = 0;
            for (uint32_t q = 0; q < p->pq_count; ++q) {
                if (p->pq[(p->pq_head + q) % WAFER_RING_SLOTS] == widx) { queued = 1; break; }
            }
            if (!queued && p->pq_count < WAFER_RING_SLOTS) {
                p->pq[p->pq_tail] = widx;
                p->pq_tail = (p->pq_tail + 1u) % WAFER_RING_SLOTS;
                p->pq_count++;
            }
        }
    }
    if (p->pq_count > 0) pthread_cond_signal(&p->io_cv);
    pthread_mutex_unlock(&p->io_mu);
}

static const uint8_t *planner_resolve_embed_row(void *ctx, int32_t weight_idx, int32_t token_id, size_t row_bytes)
{
    AsiPlanner *p = (AsiPlanner *)ctx;
    if (weight_idx < 0 || (uint32_t)weight_idx >= p->cart.n_tensors) return NULL;
    if (p->pinned_ptrs[weight_idx]) {
        return p->pinned_ptrs[weight_idx] + (size_t)token_id * row_bytes;
    }

    pthread_mutex_lock(&p->embed_mu);
    if (!p->embed_cache) {
        p->embed_row_bytes = row_bytes;
        p->embed_cache = (EmbedCacheEntry *)calloc(EMBED_CACHE_ROWS, sizeof(EmbedCacheEntry));
        size_t tmp_cap = row_bytes + 2u * WAFER_OD_ALIGN;
        p->embed_od_tmp = (uint8_t *)planner_aligned_alloc(WAFER_OD_ALIGN, tmp_cap);
        p->embed_od_tmp_cap = tmp_cap;
        if (!p->embed_cache || !p->embed_od_tmp) {
            pthread_mutex_unlock(&p->embed_mu);
            return NULL;
        }
    }

    uint32_t idx = (uint32_t)token_id % EMBED_CACHE_ROWS;
    if (p->embed_cache[idx].valid && p->embed_cache[idx].token_id == token_id) {
        p->embed_cache[idx].lru_tick = ++p->embed_tick;
        const uint8_t *res = p->embed_cache[idx].row_data;
        pthread_mutex_unlock(&p->embed_mu);
        return res;
    }

    if (!p->embed_cache[idx].row_data) {
        p->embed_cache[idx].row_data = (uint8_t *)malloc(row_bytes);
        if (!p->embed_cache[idx].row_data) {
            pthread_mutex_unlock(&p->embed_mu);
            return NULL;
        }
    }

    const AsiV2TensorEntry *t = &p->cart.tensors[weight_idx];
    uint64_t foff = p->weights_file_base + t->data_offset + (uint64_t)token_id * row_bytes;
    const uint8_t *ptr = odirect_read_aligned(p, p->embed_od_tmp, p->embed_od_tmp_cap, foff, row_bytes);
    if (!ptr) {
        pthread_mutex_unlock(&p->embed_mu);
        return NULL;
    }
    memcpy(p->embed_cache[idx].row_data, ptr, row_bytes);
    p->embed_cache[idx].token_id = token_id;
    p->embed_cache[idx].valid = 1;
    p->embed_cache[idx].lru_tick = ++p->embed_tick;
    const uint8_t *res = p->embed_cache[idx].row_data;
    pthread_mutex_unlock(&p->embed_mu);
    return res;
}

/* Open metadata-only without mmap-ing cold weights! */
static int open_cartridge_metadata_only(const char *path, AsiPlanner *p, char *err_buf, size_t err_cap)
{
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "cannot open %s", path);
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return -1; }
    p->cart.file_size = (size_t)st.st_size;

    if (pread_exact(fd, &p->cart.header, sizeof(AsiV2Header), 0) != 0) { close(fd); return -1; }
    if (p->cart.header.magic != ASI_V2_MAGIC || p->cart.header.version != ASI_V2_VERSION) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "invalid ASI v2 header");
        close(fd);
        return -1;
    }
    uint32_t ns = p->cart.header.n_sections;
    if (ns == 0 || ns > 64) { close(fd); return -1; }

    p->sections_copy = (AsiV2SectionEntry *)calloc(ns, sizeof(AsiV2SectionEntry));
    if (!p->sections_copy) { close(fd); return -1; }
    if (pread_exact(fd, p->sections_copy, (size_t)ns * sizeof(AsiV2SectionEntry), p->cart.header.section_table_offset) != 0) {
        close(fd);
        return -1;
    }
    p->cart.sections = p->sections_copy;

    const AsiV2SectionEntry *cfg_sec = asi_v2_find_section(&p->cart, ASI_SEC_MODEL_CONFIG);
    if (!cfg_sec || cfg_sec->size < sizeof(AsiV2ModelConfig)) { close(fd); return -1; }
    if (pread_exact(fd, &p->cart.config, sizeof(AsiV2ModelConfig), cfg_sec->offset) != 0) { close(fd); return -1; }

    const AsiV2SectionEntry *w_sec = asi_v2_find_section(&p->cart, ASI_SEC_WEIGHTS);
    if (!w_sec || w_sec->size < sizeof(AsiV2WeightsHeader)) { close(fd); return -1; }
    AsiV2WeightsHeader wh;
    if (pread_exact(fd, &wh, sizeof(wh), w_sec->offset) != 0) { close(fd); return -1; }
    p->cart.n_tensors = wh.n_tensors;
    p->tensors_copy = (AsiV2TensorEntry *)calloc(wh.n_tensors, sizeof(AsiV2TensorEntry));
    if (!p->tensors_copy) { close(fd); return -1; }
    if (pread_exact(fd, p->tensors_copy, (size_t)wh.n_tensors * sizeof(AsiV2TensorEntry),
                    w_sec->offset + sizeof(AsiV2WeightsHeader)) != 0) {
        close(fd);
        return -1;
    }
    p->cart.tensors = p->tensors_copy;
    p->weights_file_base = w_sec->offset + wh.data_offset;
    p->cart.weights_data_size = (size_t)(w_sec->size - wh.data_offset);

    /* Read non-weight sections (GRAPH, SIEVE_SKETCH, TOKENIZER) into a compact heap buffer so cart.base works
     * even when sections are appended after WEIGHTS in multi-GB cartridges. */
    uint64_t total_meta_bytes = 0;
    for (uint32_t i = 0; i < ns; ++i) {
        const AsiV2SectionEntry *s = &p->sections_copy[i];
        if (s->type == ASI_SEC_WEIGHTS || s->type == ASI_SEC_VISION || s->type == ASI_SEC_AUDIO) continue;
        total_meta_bytes += ((s->size + 15ULL) & ~15ULL);
    }
    if (total_meta_bytes > 0) {
        p->meta_blob = (uint8_t *)malloc((size_t)total_meta_bytes);
        p->meta_blob_size = (size_t)total_meta_bytes;
        if (p->meta_blob) {
            uint64_t cur_off = 0;
            for (uint32_t i = 0; i < ns; ++i) {
                AsiV2SectionEntry *s = &p->sections_copy[i];
                if (s->type == ASI_SEC_WEIGHTS || s->type == ASI_SEC_VISION || s->type == ASI_SEC_AUDIO) continue;
                if (s->size > 0 && pread_exact(fd, p->meta_blob + cur_off, (size_t)s->size, s->offset) != 0) {
                    close(fd);
                    return -1;
                }
                s->offset = cur_off;
                cur_off += ((s->size + 15ULL) & ~15ULL);
            }
            p->cart.base = p->meta_blob;
        }
    }

    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    close(fd);
    p->owns_meta_bufs = 1;
    return 0;
}

AsiPlanner *asi_planner_create(const char *asi_path,
                               uint64_t ram_budget_mb,
                               uint32_t max_ctx,
                               uint32_t force_batch,
                               uint32_t n_threads,
                               char *err_buf,
                               size_t err_cap)
{
    return asi_planner_create_ex(asi_path, ram_budget_mb, max_ctx, force_batch, n_threads, 0, err_buf, err_cap);
}

AsiPlanner *asi_planner_create_ex(const char *asi_path,
                                  uint64_t ram_budget_mb,
                                  uint32_t max_ctx,
                                  uint32_t force_batch,
                                  uint32_t n_threads,
                                  int mmap_stream,
                                  char *err_buf,
                                  size_t err_cap)
{
    return asi_planner_create_pin(asi_path, ram_budget_mb, UINT64_MAX, max_ctx, force_batch, n_threads, mmap_stream, err_buf, err_cap);
}

AsiPlanner *asi_planner_create_pin(const char *asi_path,
                                   uint64_t ram_budget_mb,
                                   uint64_t pin_budget_mb,
                                   uint32_t max_ctx,
                                   uint32_t force_batch,
                                   uint32_t n_threads,
                                   int mmap_stream,
                                   char *err_buf,
                                   size_t err_cap)
{
    AsiPinMode mode = (pin_budget_mb == UINT64_MAX) ? ASI_PIN_AUTO
                    : (pin_budget_mb == 0)          ? ASI_PIN_OFF
                                                    : ASI_PIN_EXPLICIT;
    return asi_planner_create_adaptive(asi_path, ram_budget_mb, mode, pin_budget_mb,
                                       max_ctx, force_batch, n_threads, mmap_stream, 1,
                                       err_buf, err_cap);
}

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
                                        size_t err_cap)
{
    return asi_planner_create_adaptive_ex(asi_path, ram_budget_mb, pin_mode, explicit_pin_mb,
                                          max_ctx, force_batch, n_threads, mmap_stream,
                                          expect_sieve, 0u, err_buf, err_cap);
}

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
                                           size_t err_cap)
{
    if (!asi_path) return NULL;
    AsiPlanner *p = (AsiPlanner *)calloc(1, sizeof(AsiPlanner));
    if (!p) return NULL;
    p->asi_path = strdup(asi_path);
    p->mmap_stream = mmap_stream ? 1 : 0;
    p->direct_fd = -1;
    for (int s = 0; s < 4; ++s) p->large_slots[s].widx = -1;
    p->embed_tensor_idx = -1;
    pthread_mutex_init(&p->embed_mu, NULL);
    pthread_mutex_init(&p->io_mu, NULL);
    pthread_cond_init(&p->io_cv, NULL);
    pthread_cond_init(&p->io_done_cv, NULL);

    for (uint32_t i = 0; i < WAFER_RING_SLOTS; ++i) {
        p->ring[i].weight_idx = -1;
    }

    p->stats.pin_mode = pin_mode;
    read_host_meminfo(&p->stats.host_mem_total_bytes, &p->stats.host_mem_avail_bytes);
    read_cgroup_mem_limits(&p->stats.cg_limit_bytes, &p->stats.cg_high_bytes,
                           &p->stats.cg_current_bytes, &p->stats.psi_mem_some_avg10);

    uint64_t cg_cap = p->stats.cg_limit_bytes;
    if (p->stats.cg_high_bytes < cg_cap) cg_cap = p->stats.cg_high_bytes;
    uint64_t cg_avail = (cg_cap < UINT64_MAX)
        ? ((cg_cap > p->stats.cg_current_bytes) ? (cg_cap - p->stats.cg_current_bytes) : 0ULL)
        : UINT64_MAX;
    uint64_t user_cap = (ram_budget_mb > 0) ? (ram_budget_mb * 1024ULL * 1024ULL) : UINT64_MAX;

    uint64_t eff_limit = p->stats.host_mem_total_bytes;
    if (cg_cap < eff_limit) eff_limit = cg_cap;
    if (user_cap < eff_limit) eff_limit = user_cap;

    uint64_t eff_avail = p->stats.host_mem_avail_bytes;
    if (cg_avail < eff_avail) eff_avail = cg_avail;
    if (user_cap < eff_avail) eff_avail = user_cap;

    uint64_t reserve = (eff_limit * 12ULL) / 100ULL;
    if (reserve < 512ULL * 1024ULL * 1024ULL) {
        reserve = (eff_limit > 1024ULL * 1024ULL * 1024ULL)
            ? (512ULL * 1024ULL * 1024ULL)
            : (eff_limit / 4ULL);
    }
    if (p->stats.psi_mem_some_avg10 > 5.0 ||
        (p->stats.host_mem_avail_bytes + (256ULL * 1024ULL * 1024ULL) < eff_limit)) {
        reserve += 256ULL * 1024ULL * 1024ULL;
    }

    p->stats.effective_limit_bytes = eff_limit;
    p->stats.effective_avail_bytes = eff_avail;
    p->stats.safety_reserve_bytes = reserve;
    p->stats.ram_budget_bytes = eff_limit;
    p->stats.physical_cores = (uint32_t)(asi_num_procs() > 1 ? asi_num_procs() / 2 : 1);

    /* Quick metadata probe to decide In-RAM vs Larger-than-RAM BEFORE mmap-ing weights */
    if (open_cartridge_metadata_only(asi_path, p, err_buf, err_cap) != 0) {
        asi_planner_free(p);
        return NULL;
    }

    uint64_t total_w = 0;
    uint32_t q4r_cnt = 0, q6k_cnt = 0;
    for (uint32_t i = 0; i < p->cart.n_tensors; ++i) {
        total_w += p->cart.tensors[i].data_size;
        if (p->cart.tensors[i].quant_type == ASI_QUANT_Q4_REPACK) q4r_cnt++;
        else if (p->cart.tensors[i].quant_type == 14) q6k_cnt++;
    }
    p->stats.total_weights_bytes = total_w;
    p->stats.n_tensors_total = p->cart.n_tensors;

    uint32_t rec_b = force_batch > 0 ? force_batch : ((q4r_cnt >= q6k_cnt) ? 2u : 3u);
    uint64_t est_oh = estimate_runtime_overhead_bytes(p, max_ctx, rec_b, expect_sieve);
    p->stats.estimated_overhead_bytes = est_oh;

    if (p->mmap_stream || (pin_mode != ASI_PIN_OFF && total_w + est_oh + reserve <= eff_avail)) {
        p->stats.mode = p->mmap_stream ? ASI_PLAN_LARGER_THAN_RAM : ASI_PLAN_IN_RAM;
        snprintf(p->stats.pin_reason, sizeof(p->stats.pin_reason),
                 "%s", p->mmap_stream ? "mmap_stream=1" : "total_weights+overhead+reserve <= eff_avail");
        /* Close metadata-only and open via standard mmap cartridge for zero-copy In-RAM */
        free(p->meta_blob); p->meta_blob = NULL;
        free(p->tensors_copy); p->tensors_copy = NULL;
        free(p->sections_copy); p->sections_copy = NULL;
        p->owns_meta_bufs = 0;
        memset(&p->cart, 0, sizeof(p->cart));
        if (asi_v2_open(asi_path, &p->cart, err_buf, err_cap) != 0) {
            asi_planner_free(p);
            return NULL;
        }
        p->pinned_ptrs = (uint8_t **)calloc(p->cart.n_tensors, sizeof(uint8_t *));
        for (uint32_t i = 0; i < p->cart.n_tensors; ++i) {
            p->pinned_ptrs[i] = (uint8_t *)(p->cart.weights_data + p->cart.tensors[i].data_offset);
        }
        p->stats.quartz_pinned_bytes = total_w;
        p->stats.pin_budget_bytes = total_w;
        p->stats.n_tensors_pinned = p->cart.n_tensors;
        p->stats.n_tensors_cold = 0;
        p->stats.recommended_batch = rec_b;
    } else {
        p->stats.mode = ASI_PLAN_LARGER_THAN_RAM;
        p->direct_fd = open(asi_path, O_RDONLY | O_DIRECT);
        if (p->direct_fd < 0) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "O_DIRECT open failed on %s: %s", asi_path, strerror(errno));
            asi_planner_free(p);
            return NULL;
        }
        p->stats.o_direct_active = 1;

        /* Allocate Wafer-Stream <= 32 MiB ring buffer */
        for (uint32_t i = 0; i < WAFER_RING_SLOTS; ++i) {
            p->ring[i].buf = (uint8_t *)planner_aligned_alloc(WAFER_OD_ALIGN, WAFER_RING_SLOT_SIZE);
            p->ring[i].buf_cap = WAFER_RING_SLOT_SIZE;
            if (!p->ring[i].buf) { asi_planner_free(p); return NULL; }
        }
        p->stats.wafer_ring_bytes = (uint64_t)WAFER_RING_SLOTS * WAFER_RING_SLOT_SIZE;

        /* Load-time pinning budget: distinct OFF / AUTO / EXPLICIT modes */
        uint64_t quartz_budget = 0;
        uint64_t required = est_oh + reserve;
        if (pin_mode == ASI_PIN_OFF) {
            quartz_budget = 0;
            snprintf(p->stats.pin_reason, sizeof(p->stats.pin_reason), "mode=off (0 MiB pinned)");
        } else if (pin_mode == ASI_PIN_EXPLICIT) {
            quartz_budget = (explicit_pin_mb == UINT64_MAX) ? 0ULL : (explicit_pin_mb * 1024ULL * 1024ULL);
            if (quartz_budget + est_oh > eff_avail) {
                snprintf(p->stats.pin_reason, sizeof(p->stats.pin_reason),
                         "mode=explicit (%llu MiB; WARNING exceeds eff_avail %.0f MiB)",
                         (unsigned long long)explicit_pin_mb, (double)eff_avail / (1024.0 * 1024.0));
            } else {
                snprintf(p->stats.pin_reason, sizeof(p->stats.pin_reason),
                         "mode=explicit (%llu MiB)", (unsigned long long)explicit_pin_mb);
            }
        } else if (pin_mode == ASI_PIN_AUTO && expected_gen_tokens == 1u) {
            quartz_budget = 0;
            snprintf(p->stats.pin_reason, sizeof(p->stats.pin_reason),
                     "mode=auto (one-shot n=1, skipping upfront pin)");
        } else {
            quartz_budget = (eff_avail > required) ? (eff_avail - required) : 0ULL;
            snprintf(p->stats.pin_reason, sizeof(p->stats.pin_reason),
                     "mode=auto (eff_avail %.0f - overhead %.0f - reserve %.0f)",
                     (double)eff_avail / (1024.0 * 1024.0),
                     (double)est_oh / (1024.0 * 1024.0),
                     (double)reserve / (1024.0 * 1024.0));
        }
        p->stats.pin_budget_bytes = quartz_budget;

        p->pinned_ptrs = (uint8_t **)calloc(p->cart.n_tensors, sizeof(uint8_t *));
        p->tensor_hits = (uint64_t *)calloc(p->cart.n_tensors, sizeof(uint64_t));
        uint64_t pinned_bytes = 0;
        uint32_t pinned_cnt = 0;

        /* Pass 1: Pin all 1D / small tensors (<= 512 KiB, norms, conv1d, routers, biases) */
        uint8_t *od_stage = (uint8_t *)planner_aligned_alloc(WAFER_OD_ALIGN, 2u * 1024u * 1024u);
        for (uint32_t i = 0; i < p->cart.n_tensors; ++i) {
            const AsiV2TensorEntry *t = &p->cart.tensors[i];
            if (t->data_size <= 512ULL * 1024ULL && pinned_bytes + t->data_size <= quartz_budget) {
                uint8_t *buf = (uint8_t *)planner_aligned_alloc(64, (size_t)t->data_size);
                const uint8_t *rd = odirect_read_aligned(p, od_stage, 2u * 1024u * 1024u,
                                                         p->weights_file_base + t->data_offset, (size_t)t->data_size);
                if (buf && rd) {
                    memcpy(buf, rd, (size_t)t->data_size);
                    p->pinned_ptrs[i] = buf;
                    pinned_bytes += t->data_size;
                    pinned_cnt++;
                } else {
                    free(buf);
                }
            }
        }
        free(od_stage);

        /* Pass 2: Pin remaining non-embedding tensors up to quartz_budget */
        for (uint32_t i = 0; i < p->cart.n_tensors; ++i) {
            if (p->pinned_ptrs[i]) continue;
            const AsiV2TensorEntry *t = &p->cart.tensors[i];
            if (strcmp(t->name, "token_embd.weight") == 0) {
                p->embed_tensor_idx = (int32_t)i;
                continue; /* Use Quartz row cache for token_embd */
            }
            if (strcmp(t->name, "output.weight") != 0 &&
                t->data_size <= 128ULL * 1024ULL * 1024ULL &&
                pinned_bytes + t->data_size <= quartz_budget) {
                size_t stage_cap = (size_t)t->data_size + 2u * WAFER_OD_ALIGN;
                uint8_t *stage = (uint8_t *)planner_aligned_alloc(WAFER_OD_ALIGN, stage_cap);
                uint8_t *buf = (uint8_t *)planner_aligned_alloc(64, (size_t)t->data_size);
                const uint8_t *rd = stage ? odirect_read_aligned(p, stage, stage_cap,
                                                                 p->weights_file_base + t->data_offset, (size_t)t->data_size)
                                          : NULL;
                if (buf && rd) {
                    memcpy(buf, rd, (size_t)t->data_size);
                    p->pinned_ptrs[i] = buf;
                    pinned_bytes += t->data_size;
                    pinned_cnt++;
                } else {
                    free(buf);
                }
                free(stage);
            }
        }

        p->stats.quartz_pinned_bytes = pinned_bytes;
        p->stats.n_tensors_pinned = pinned_cnt;
        p->stats.n_tensors_cold = p->cart.n_tensors - pinned_cnt;
        p->stats.recommended_batch = force_batch > 0 ? force_batch : 2u;

        /* Start async QD=16 Wafer-Stream worker */
        if (pthread_create(&p->io_thread, NULL, wafer_io_worker, p) == 0) {
            p->io_thread_started = 1;
        }
    }

    AsiVmWeightProvider prov;
    memset(&prov, 0, sizeof(prov));
    prov.provider_ctx = p;
    prov.resolve_weight = planner_resolve_weight;
    if (p->mmap_stream) {
        prov.prefetch_node = mmap_prefetch_node;
        prov.release_weight = mmap_release_weight;
    } else if (p->stats.mode == ASI_PLAN_LARGER_THAN_RAM) {
        prov.resolve_embed_row = planner_resolve_embed_row;
        prov.prefetch_node = planner_prefetch_node;
        prov.release_weight = planner_release_weight;
    }

    uint32_t max_b = p->stats.recommended_batch > 4u ? p->stats.recommended_batch : 4u;
    p->vm = asi_graph_vm_create(&p->cart, max_ctx, max_b, n_threads, &prov, err_buf, err_cap);
    if (!p->vm) {
        asi_planner_free(p);
        return NULL;
    }
    p->stats.file_size_bytes = (uint64_t)p->cart.file_size;
    p->stats.active_bytes_per_token = total_w;

    {
        const char *mstr = (pin_mode == ASI_PIN_OFF) ? "off"
                         : (pin_mode == ASI_PIN_EXPLICIT) ? "explicit" : "auto";
        const char *pstr = (p->stats.mode == ASI_PLAN_IN_RAM) ? "IN_RAM" : "LARGER_THAN_RAM";
        double cg_lim_mb = (p->stats.cg_limit_bytes < UINT64_MAX)
            ? ((double)p->stats.cg_limit_bytes / (1024.0 * 1024.0)) : -1.0;
        fprintf(stderr,
                "PLANNER_DECISION mode=%s plan=%s host_avail_mb=%.1f cg_limit_mb=%.1f cg_cur_mb=%.1f "
                "psi_avg10=%.2f eff_avail_mb=%.1f est_overhead_mb=%.1f reserve_mb=%.1f "
                "pin_budget_mb=%.1f pinned_mb=%.1f reason=\"%s\"\n",
                mstr, pstr,
                (double)p->stats.host_mem_avail_bytes / (1024.0 * 1024.0),
                cg_lim_mb,
                (double)p->stats.cg_current_bytes / (1024.0 * 1024.0),
                p->stats.psi_mem_some_avg10,
                (double)p->stats.effective_avail_bytes / (1024.0 * 1024.0),
                (double)p->stats.estimated_overhead_bytes / (1024.0 * 1024.0),
                (double)p->stats.safety_reserve_bytes / (1024.0 * 1024.0),
                (double)p->stats.pin_budget_bytes / (1024.0 * 1024.0),
                (double)p->stats.quartz_pinned_bytes / (1024.0 * 1024.0),
                p->stats.pin_reason);
    }

    return p;
}

void asi_planner_free(AsiPlanner *p)
{
    if (!p) return;
    if (p->io_thread_started) {
        pthread_mutex_lock(&p->io_mu);
        p->io_stop = 1;
        pthread_cond_broadcast(&p->io_cv);
        pthread_mutex_unlock(&p->io_mu);
        pthread_join(p->io_thread, NULL);
    }
    if (p->vm) asi_graph_vm_free(p->vm);

    if (p->stats.mode == ASI_PLAN_LARGER_THAN_RAM && !p->mmap_stream && p->pinned_ptrs) {
        for (uint32_t i = 0; i < p->cart.n_tensors; ++i) free(p->pinned_ptrs[i]);
    }
    free(p->pinned_ptrs);
    free(p->tensor_hits);

    if (p->embed_cache) {
        for (uint32_t i = 0; i < EMBED_CACHE_ROWS; ++i) free(p->embed_cache[i].row_data);
        free(p->embed_cache);
    }
    free(p->embed_od_tmp);
    for (int s = 0; s < 4; ++s) free(p->large_slots[s].buf);
    for (uint32_t i = 0; i < WAFER_RING_SLOTS; ++i) free(p->ring[i].buf);
    if (p->direct_fd >= 0) close(p->direct_fd);

    if (p->owns_meta_bufs) {
        free(p->meta_blob);
        free(p->tensors_copy);
        free(p->sections_copy);
    } else {
        asi_v2_close(&p->cart);
    }
    free(p->asi_path);
    pthread_mutex_destroy(&p->embed_mu);
    pthread_mutex_destroy(&p->io_mu);
    pthread_cond_destroy(&p->io_cv);
    pthread_cond_destroy(&p->io_done_cv);
    free(p);
}

const AsiV2Cartridge *asi_planner_cartridge(const AsiPlanner *p) { return p ? &p->cart : NULL; }
AsiGraphVM           *asi_planner_vm(AsiPlanner *p) { return p ? p->vm : NULL; }

void asi_planner_get_stats(const AsiPlanner *p, AsiPlannerStats *out)
{
    if (!p || !out) return;
    *out = p->stats;
}

size_t asi_planner_check_pressure(AsiPlanner *p)
{
    if (!p || p->mmap_stream || p->stats.mode != ASI_PLAN_LARGER_THAN_RAM ||
        p->stats.pin_mode != ASI_PIN_AUTO || !p->pinned_ptrs || p->stats.quartz_pinned_bytes == 0) {
        return 0;
    }
    uint64_t h_tot = 0, h_avail = 0, cg_max = UINT64_MAX, cg_high = UINT64_MAX, cg_cur = 0;
    double psi = 0.0;
    read_host_meminfo(&h_tot, &h_avail);
    read_cgroup_mem_limits(&cg_max, &cg_high, &cg_cur, &psi);

    uint64_t eff_avail = h_avail;
    uint64_t cg_lim = (cg_max < cg_high) ? cg_max : cg_high;
    if (cg_lim < UINT64_MAX) {
        uint64_t cg_free = (cg_lim > cg_cur) ? (cg_lim - cg_cur) : 0ULL;
        if (cg_free < eff_avail) eff_avail = cg_free;
    }
    uint64_t min_free = p->stats.safety_reserve_bytes / 2ULL;
    if (eff_avail >= min_free && psi <= 15.0) return 0;

    uint64_t target_free = (eff_avail < min_free) ? (min_free - eff_avail) : (64ULL * 1024ULL * 1024ULL);
    size_t freed_total = 0;
    uint32_t evicted = 0;
    while (freed_total < target_free) {
        int best = -1;
        uint64_t best_hits = UINT64_MAX;
        uint64_t best_sz = 0;
        for (uint32_t i = 0; i < p->cart.n_tensors; ++i) {
            if (!p->pinned_ptrs[i]) continue;
            uint64_t sz = p->cart.tensors[i].data_size;
            if (sz <= 512ULL * 1024ULL) continue; /* Keep tiny norms/biases */
            uint64_t hits = p->tensor_hits ? p->tensor_hits[i] : 0ULL;
            if (hits < best_hits || (hits == best_hits && sz > best_sz)) {
                best_hits = hits;
                best_sz = sz;
                best = (int)i;
            }
        }
        if (best < 0) break;
        free(p->pinned_ptrs[best]);
        p->pinned_ptrs[best] = NULL;
        p->stats.quartz_pinned_bytes -= best_sz;
        p->stats.n_tensors_pinned--;
        p->stats.n_tensors_cold++;
        freed_total += (size_t)best_sz;
        evicted++;
    }
    if (evicted > 0) {
        fprintf(stderr, "[QUARTZ_PRESSURE_EVICT] evicted=%u freed_mb=%.1f eff_avail_mb=%.1f psi=%.2f\n",
                evicted, (double)freed_total / (1024.0 * 1024.0),
                (double)eff_avail / (1024.0 * 1024.0), psi);
    }
    return freed_total;
}

int asi_planner_rebalance_hot_slots(AsiPlanner *p)
{
    if (!p || p->mmap_stream || p->stats.mode != ASI_PLAN_LARGER_THAN_RAM ||
        p->stats.pin_mode != ASI_PIN_AUTO || !p->pinned_ptrs || !p->tensor_hits ||
        p->stats.quartz_pinned_bytes == 0) {
        return 0;
    }
    /* Find hottest cold pinnable tensor and coldest pinned tensor (> 512 KiB) */
    int hot_cold = -1;
    uint64_t hot_hits = 0;
    for (uint32_t i = 0; i < p->cart.n_tensors; ++i) {
        if (p->pinned_ptrs[i]) continue;
        const AsiV2TensorEntry *t = &p->cart.tensors[i];
        if (strcmp(t->name, "token_embd.weight") == 0 || strcmp(t->name, "output.weight") == 0) continue;
        if (t->data_size > 128ULL * 1024ULL * 1024ULL) continue;
        if (p->tensor_hits[i] > hot_hits) {
            hot_hits = p->tensor_hits[i];
            hot_cold = (int)i;
        }
    }
    if (hot_cold < 0) return 0;

    int cool_pin = -1;
    uint64_t cool_hits = UINT64_MAX;
    uint64_t hot_sz = p->cart.tensors[hot_cold].data_size;
    for (uint32_t i = 0; i < p->cart.n_tensors; ++i) {
        if (!p->pinned_ptrs[i]) continue;
        const AsiV2TensorEntry *t = &p->cart.tensors[i];
        if (t->data_size <= 512ULL * 1024ULL || t->data_size < hot_sz) continue;
        if (p->tensor_hits[i] < cool_hits) {
            cool_hits = p->tensor_hits[i];
            cool_pin = (int)i;
        }
    }
    if (cool_pin < 0 || hot_hits <= 2ULL * cool_hits + 4ULL) return 0;
    if (hot_sz == 0 || hot_sz > 128ULL * 1024ULL * 1024ULL) return 0;

    /* Free cooling pinned tensor FIRST to avoid a 2x RAM spike during swap */
    uint64_t cool_sz = p->cart.tensors[cool_pin].data_size;
    free(p->pinned_ptrs[cool_pin]);
    p->pinned_ptrs[cool_pin] = NULL;
    p->stats.quartz_pinned_bytes -= cool_sz;
    p->stats.n_tensors_pinned--;
    p->stats.n_tensors_cold++;

    size_t stage_cap = (size_t)hot_sz + 2u * WAFER_OD_ALIGN;
    uint8_t *stage = (uint8_t *)planner_aligned_alloc(WAFER_OD_ALIGN, stage_cap);
    uint8_t *buf = (uint8_t *)planner_aligned_alloc(64, (size_t)hot_sz);
    const uint8_t *rd = (stage && buf)
        ? odirect_read_aligned(p, stage, stage_cap,
                               p->weights_file_base + p->cart.tensors[hot_cold].data_offset,
                               (size_t)hot_sz)
        : NULL;
    if (!rd) {
        free(buf);
        free(stage);
        return 0;
    }
    memcpy(buf, rd, (size_t)hot_sz);
    free(stage);
    p->pinned_ptrs[hot_cold] = buf;
    p->stats.quartz_pinned_bytes += hot_sz;
    p->stats.n_tensors_pinned++;
    p->stats.n_tensors_cold--;
    fprintf(stderr, "[QUARTZ_HOT_SWAP] in=%s(hits=%llu) out=%s(hits=%llu)\n",
            p->cart.tensors[hot_cold].name, (unsigned long long)hot_hits,
            p->cart.tensors[cool_pin].name, (unsigned long long)cool_hits);
    return 1;
}

void asi_planner_test_inject_hits(AsiPlanner *p, uint32_t tensor_idx, uint64_t hits)
{
    if (!p || !p->tensor_hits || tensor_idx >= p->cart.n_tensors) return;
    p->tensor_hits[tensor_idx] = hits;
}

double asi_planner_measure_cold_pagecache(AsiPlanner *p)
{
    if (!p || p->stats.mode != ASI_PLAN_LARGER_THAN_RAM || !p->asi_path) return 0.0;
    int fd = open(p->asi_path, O_RDONLY);
    if (fd < 0) return -1.0;

    long ps = sysconf(_SC_PAGESIZE);
    size_t page_sz = (ps > 0) ? (size_t)ps : 4096u;
    uint64_t total_pages = 0;
    uint64_t resident_pages = 0;

    void *map = mmap(NULL, p->cart.file_size, PROT_READ, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) { close(fd); return -1.0; }

    for (uint32_t i = 0; i < p->cart.n_tensors; ++i) {
        if (!p->mmap_stream && p->pinned_ptrs[i]) continue;
        const AsiV2TensorEntry *t = &p->cart.tensors[i];
        if (p->mmap_stream && t->data_size <= 512ULL * 1024ULL) continue;
        uint64_t start = p->weights_file_base + t->data_offset;
        uint64_t end = start + t->data_size;
        uint64_t p_start = (start / page_sz) * page_sz;
        uint64_t p_end = ((end + page_sz - 1u) / page_sz) * page_sz;
        if (p_end > p->cart.file_size) p_end = p->cart.file_size;
        if (p_end <= p_start) continue;
        size_t len = (size_t)(p_end - p_start);
        size_t np = (len + page_sz - 1u) / page_sz;
        unsigned char *vec = (unsigned char *)malloc(np);
        if (!vec) continue;
        if (mincore((uint8_t *)map + p_start, len, vec) == 0) {
            for (size_t k = 0; k < np; ++k) {
                total_pages++;
                if (vec[k] & 1u) resident_pages++;
            }
        }
        free(vec);
    }

    munmap(map, p->cart.file_size);
    close(fd);
    p->stats.cold_pagecache_pct = (total_pages > 0) ? (100.0 * (double)resident_pages / (double)total_pages) : 0.0;
    planner_emit_storage(p, ASI_TEL_STOR_MINCORE_PROBE, 0ULL);
    return p->stats.cold_pagecache_pct;
}


void asi_planner_reset_decode_stats(AsiPlanner *p)
{
    if (!p) return;
    p->stats.ssd_bytes_read = 0;
    p->stats.quartz_pinned_hit_bytes = 0;
    p->stats.wafer_prefetch_hits = 0;
}
