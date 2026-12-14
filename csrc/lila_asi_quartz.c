#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

#include "asi_graph_vm.h"
#include "asi_planner.h"

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void read_proc_io(uint64_t *rchar_out, uint64_t *read_bytes_out)
{
    *rchar_out = 0;
    *read_bytes_out = 0;
    FILE *f = fopen("/proc/self/io", "r");
    if (!f) return;
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        unsigned long long v = 0;
        if (sscanf(line, "rchar: %llu", &v) == 1) *rchar_out = (uint64_t)v;
        else if (sscanf(line, "read_bytes: %llu", &v) == 1) *read_bytes_out = (uint64_t)v;
    }
    fclose(f);
}

static uint64_t read_sdd_bytes(void)
{
    FILE *f = fopen("/sys/block/sdd/stat", "r");
    if (!f) return 0;
    unsigned long long f1 = 0, f2 = 0, sectors = 0;
    if (fscanf(f, " %llu %llu %llu", &f1, &f2, &sectors) != 3) sectors = 0;
    fclose(f);
    return (uint64_t)sectors * 512ULL;
}

static void read_vmstat_swap(uint64_t *pswpin_out, uint64_t *pswpout_out)
{
    *pswpin_out = 0;
    *pswpout_out = 0;
    FILE *f = fopen("/proc/vmstat", "r");
    if (!f) return;
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        unsigned long long v = 0;
        if (sscanf(line, "pswpin %llu", &v) == 1) *pswpin_out = (uint64_t)v;
        else if (sscanf(line, "pswpout %llu", &v) == 1) *pswpout_out = (uint64_t)v;
    }
    fclose(f);
}

static double peak_rss_mb(void)
{
    FILE *f = fopen("/proc/self/status", "r");
    if (f) {
        char line[256];
        unsigned long kb = 0;
        while (fgets(line, sizeof(line), f)) {
            if (sscanf(line, "VmHWM: %lu kB", &kb) == 1) {
                fclose(f);
                return (double)kb / 1024.0;
            }
        }
        fclose(f);
    }
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) return (double)ru.ru_maxrss / 1024.0;
    return 0.0;
}

static long major_faults(void)
{
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) return ru.ru_majflt;
    return -1;
}

static double cgroup_memory_peak_mb(void)
{
    FILE *f = fopen("/proc/self/cgroup", "r");
    if (!f) return -1.0;
    char line[512];
    char cg_path[512] = {0};
    while (fgets(line, sizeof(line), f)) {
        char *c1 = strchr(line, ':');
        if (!c1) continue;
        char *c2 = strchr(c1 + 1, ':');
        if (!c2) continue;
        snprintf(cg_path, sizeof(cg_path), "%s", c2 + 1);
        size_t len = strlen(cg_path);
        while (len > 0 && (cg_path[len - 1] == '\n' || cg_path[len - 1] == '\r')) {
            cg_path[--len] = '\0';
        }
        break;
    }
    fclose(f);
    if (!cg_path[0]) return -1.0;
    char full[768];
    snprintf(full, sizeof(full), "/sys/fs/cgroup%s/memory.peak", cg_path);
    FILE *mf = fopen(full, "r");
    if (!mf) return -1.0;
    unsigned long long bytes = 0;
    if (fscanf(mf, "%llu", &bytes) != 1) bytes = 0;
    fclose(mf);
    return (double)bytes / (1024.0 * 1024.0);
}

static int32_t argmax_f32(const float *v, uint32_t n)
{
    int32_t best = 0;
    float best_v = v[0];
    for (uint32_t i = 1; i < n; ++i) {
        if (v[i] > best_v) {
            best_v = v[i];
            best = (int32_t)i;
        }
    }
    return best;
}

static int cmp_double(const void *a, const void *b)
{
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static int drop_file_cache(const char *path)
{
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    int rc = posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    close(fd);
    return rc;
}

int main(int argc, char **argv)
{
    const char *model_path = NULL;
    uint64_t ram_budget_mb = 0; /* 0 = auto-detect from cgroup + host */
    uint64_t pin_mb = UINT64_MAX;
    const char *pin_mode_str = NULL;
    uint32_t n_threads = 2;
    uint32_t n_tokens = 8;
    uint32_t max_ctx = 128;
    uint32_t batch_sz = 64;
    const char *prompt_csv = "9707";
    const char *sieve_str = "1bit";
    uint32_t sieve_k = 2048;
    int cold_start = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--ram-budget-mb") == 0 && i + 1 < argc) ram_budget_mb = (uint64_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--pin-mb") == 0 && i + 1 < argc) pin_mb = (uint64_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--pin-mode") == 0 && i + 1 < argc) pin_mode_str = argv[++i];
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) n_threads = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--n-tokens") == 0 && i + 1 < argc) n_tokens = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc) max_ctx = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc) batch_sz = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--prompt-tokens") == 0 && i + 1 < argc) prompt_csv = argv[++i];
        else if (strcmp(argv[i], "--sieve") == 0 && i + 1 < argc) sieve_str = argv[++i];
        else if (strcmp(argv[i], "--cold-start") == 0) cold_start = 1;
    }

    if (!model_path) {
        fprintf(stderr, "Usage: %s --model <path.asi> [--ram-budget-mb M] [--pin-mode off|auto|explicit] [--pin-mb P] [--threads 2] [--n-tokens 8] [--prompt-tokens 9707] [--cold-start]\n", argv[0]);
        return 1;
    }

    AsiPinMode pin_mode = ASI_PIN_AUTO;
    if (pin_mode_str) {
        if (strcmp(pin_mode_str, "off") == 0) pin_mode = ASI_PIN_OFF;
        else if (strcmp(pin_mode_str, "explicit") == 0) pin_mode = ASI_PIN_EXPLICIT;
        else if (strcmp(pin_mode_str, "auto") == 0) pin_mode = ASI_PIN_AUTO;
        else { fprintf(stderr, "Unknown --pin-mode: %s\n", pin_mode_str); return 1; }
    } else if (pin_mb == 0) {
        pin_mode = ASI_PIN_OFF;
    } else if (pin_mb != UINT64_MAX) {
        pin_mode = ASI_PIN_EXPLICIT;
    }

    int32_t prompt[256];
    uint32_t n_prompt = 0;
    {
        char buf[2048];
        snprintf(buf, sizeof(buf), "%s", prompt_csv);
        char *tok = strtok(buf, ",");
        while (tok && n_prompt < 256) {
            prompt[n_prompt++] = (int32_t)atoi(tok);
            tok = strtok(NULL, ",");
        }
    }
    if (n_prompt == 0) {
        prompt[0] = 9707;
        n_prompt = 1;
    }

    if (cold_start) {
        drop_file_cache(model_path);
    }

    uint64_t io_rc0 = 0, io_rb0 = 0;
    read_proc_io(&io_rc0, &io_rb0);
    uint64_t sdd0 = read_sdd_bytes();

    LilaLhcMode smode = lila_lhc_parse_mode(sieve_str);
    int expect_sieve = (smode != LILA_LHC_MODE_OFF) ? 1 : 0;

    double t0 = now_sec();
    char err[256] = {0};
    if (batch_sz == 0) batch_sz = 1;
    AsiPlanner *planner = asi_planner_create_adaptive_ex(model_path, ram_budget_mb, pin_mode, pin_mb, max_ctx, batch_sz, n_threads, 0, expect_sieve, n_tokens, err, sizeof(err));
    if (!planner) {
        fprintf(stderr, "planner create failed: %s\n", err);
        return 1;
    }
    AsiGraphVM *vm = asi_planner_vm(planner);
    const AsiV2Cartridge *cart = asi_planner_cartridge(planner);
    if (smode != LILA_LHC_MODE_OFF) {
        if (asi_graph_vm_enable_sieve(vm, smode, sieve_k) != 0) {
            fprintf(stderr, "Warning: Sieve LM head disabled\n");
        }
    }
    double t1 = now_sec();

    uint64_t io_rc1 = 0, io_rb1 = 0;
    read_proc_io(&io_rc1, &io_rb1);
    uint64_t sdd1 = read_sdd_bytes();

    AsiPlannerStats st_init;
    asi_planner_get_stats(planner, &st_init);
    fprintf(stderr, "INIT done in %.3fs: n_prompt=%u pinned=%u/%u (%.2f MiB / %.3f GiB), init_ssd=%.2f MiB, proc_rb=%.2f MiB, sdd=%.2f MiB, vmhwm=%.1f MiB\n",
            t1 - t0, n_prompt, st_init.n_tensors_pinned, st_init.n_tensors_total,
            (double)st_init.quartz_pinned_bytes / (1024.0 * 1024.0),
            (double)st_init.quartz_pinned_bytes / (1024.0 * 1024.0 * 1024.0),
            (double)st_init.init_ssd_bytes_read / (1024.0 * 1024.0),
            (double)(io_rb1 - io_rb0) / (1024.0 * 1024.0),
            (double)(sdd1 - sdd0) / (1024.0 * 1024.0),
            peak_rss_mb());

    uint32_t V = cart->config.vocab_size;
    float *logits = (float *)malloc((size_t)V * sizeof(float));
    double *tok_s = (double *)calloc(n_tokens, sizeof(double));
    int32_t *out_ids = (int32_t *)calloc(n_tokens, sizeof(int32_t));
    if (!logits || !tok_s || !out_ids) return 1;

    /* Prefill */
    double tp0 = now_sec();
    for (uint32_t pos = 0; pos + 1u < n_prompt; ) {
        uint32_t rem = (n_prompt - 1u) - pos;
        uint32_t chunk = (rem > batch_sz) ? batch_sz : rem;
        if (asi_graph_vm_forward_batch(vm, prompt + pos, chunk, pos, 0u, NULL) != 0) {
            fprintf(stderr, "prefill batch failed at pos=%u chunk=%u\n", pos, chunk);
            return 1;
        }
        pos += chunk;
    }
    if (asi_graph_vm_forward_token(vm, prompt[n_prompt - 1u], n_prompt - 1u, logits) != 0) {
        fprintf(stderr, "prefill last token failed\n");
        return 1;
    }
    int32_t cur_tok = argmax_f32(logits, V);
    double tp1 = now_sec();

    /* Reset decode-only counters */
    asi_planner_reset_decode_stats(planner);
    uint64_t io_rc2 = 0, io_rb2 = 0;
    read_proc_io(&io_rc2, &io_rb2);
    uint64_t sdd2 = read_sdd_bytes();
    uint64_t sw_in0 = 0, sw_out0 = 0;
    read_vmstat_swap(&sw_in0, &sw_out0);

    /* Decode B=1 */
    double td0 = now_sec();
    for (uint32_t step = 0; step < n_tokens; ++step) {
        double s0 = now_sec();
        out_ids[step] = cur_tok;
        if (step + 1u < n_tokens) {
            asi_planner_check_pressure(planner);
            asi_planner_rebalance_hot_slots(planner);
            if (asi_graph_vm_forward_token(vm, cur_tok, n_prompt + step, logits) != 0) {
                fprintf(stderr, "decode failed at step %u\n", step);
                return 1;
            }
            cur_tok = argmax_f32(logits, V);
        } else {
            /* Also evaluate last generated token's forward pass? No: prompt's last forward already produced out_ids[0].
             * Wait: to measure exact N full decode sweeps cleanly, evaluate N decode steps starting from out_ids[0]! */
            if (asi_graph_vm_forward_token(vm, cur_tok, n_prompt + step, logits) != 0) {
                fprintf(stderr, "decode failed at step %u\n", step);
                return 1;
            }
        }
        double s1 = now_sec();
        tok_s[step] = s1 - s0;
        fprintf(stderr, "  decode step %u/%u: tok=%d elapsed=%.3fs\n", step + 1u, n_tokens, out_ids[step], tok_s[step]);
    }
    double td1 = now_sec();

    uint64_t io_rc3 = 0, io_rb3 = 0;
    read_proc_io(&io_rc3, &io_rb3);
    uint64_t sdd3 = read_sdd_bytes();
    uint64_t sw_in1 = 0, sw_out1 = 0;
    read_vmstat_swap(&sw_in1, &sw_out1);

    AsiPlannerStats st_dec;
    asi_planner_get_stats(planner, &st_dec);
    double cold_pct = asi_planner_measure_cold_pagecache(planner);

    double dec_total_s = td1 - td0;
    double mean_s = dec_total_s / (double)n_tokens;
    double mean_tps = (double)n_tokens / dec_total_s;

    double *sorted = (double *)malloc(n_tokens * sizeof(double));
    memcpy(sorted, tok_s, n_tokens * sizeof(double));
    qsort(sorted, n_tokens, sizeof(double), cmp_double);
    double med_s = (n_tokens % 2 == 1) ? sorted[n_tokens / 2] : 0.5 * (sorted[n_tokens / 2 - 1] + sorted[n_tokens / 2]);
    double min_s = sorted[0];
    double max_s = sorted[n_tokens - 1];
    free(sorted);

    uint64_t dec_proc_rb = (io_rb3 >= io_rb2) ? (io_rb3 - io_rb2) : 0;
    uint64_t dec_proc_rc = (io_rc3 >= io_rc2) ? (io_rc3 - io_rc2) : 0;
    uint64_t total_proc_rb = (io_rb3 >= io_rb0) ? (io_rb3 - io_rb0) : 0;
    uint64_t total_proc_rc = (io_rc3 >= io_rc0) ? (io_rc3 - io_rc0) : 0;
    uint64_t dec_sdd = (sdd3 >= sdd2) ? (sdd3 - sdd2) : 0;
    uint64_t total_sdd = (sdd3 >= sdd0) ? (sdd3 - sdd0) : 0;
    uint64_t dec_internal = st_dec.ssd_bytes_read;
    const char *pm_str = (st_dec.pin_mode == ASI_PIN_OFF) ? "off"
                       : (st_dec.pin_mode == ASI_PIN_EXPLICIT) ? "explicit" : "auto";

    printf("QUARTZ_RESULT model=%s pin_mode=%s ram_budget_mb=%llu pin_mb=%lld n_prompt=%u pinned_bytes=%llu pinned_tensors=%u/%u "
           "est_overhead_mb=%.1f reserve_mb=%.1f eff_avail_mb=%.1f "
           "load_s=%.6f prefill_s=%.6f decode_s=%.6f total_s=%.6f n_tokens=%u mean_s_tok=%.6f med_s_tok=%.6f min_s_tok=%.6f max_s_tok=%.6f "
           "tok_s=%.6f internal_gb_tok=%.4f proc_rb_gb_tok=%.4f proc_rc_gb_tok=%.4f sdd_gb_tok=%.4f "
           "total_proc_rb_gb=%.4f total_proc_rc_gb=%.4f total_sdd_gb=%.4f "
           "internal_gib_tok=%.4f proc_rb_gib_tok=%.4f sdd_gib_tok=%.4f "
           "quartz_pinned_hit_gb=%.4f wafer_prefetch_hits=%llu eff_ssd_mb_s=%.1f pswpin_delta=%llu pswpout_delta=%llu vmhwm_mb=%.1f cg_peak_mb=%.1f majflt=%ld cold_pct=%.2f tokens=",
           model_path,
           pm_str,
           (unsigned long long)ram_budget_mb,
           (pin_mb == UINT64_MAX) ? -1LL : (long long)pin_mb,
           n_prompt,
           (unsigned long long)st_dec.quartz_pinned_bytes,
           st_dec.n_tensors_pinned, st_dec.n_tensors_total,
           (double)st_dec.estimated_overhead_bytes / (1024.0 * 1024.0),
           (double)st_dec.safety_reserve_bytes / (1024.0 * 1024.0),
           (double)st_dec.effective_avail_bytes / (1024.0 * 1024.0),
           t1 - t0, tp1 - tp0, dec_total_s, td1 - t0, n_tokens,
           mean_s, med_s, min_s, max_s, mean_tps,
           (double)dec_internal / (double)n_tokens / 1e9,
           (double)dec_proc_rb / (double)n_tokens / 1e9,
           (double)dec_proc_rc / (double)n_tokens / 1e9,
           (double)dec_sdd / (double)n_tokens / 1e9,
           (double)total_proc_rb / 1e9,
           (double)total_proc_rc / 1e9,
           (double)total_sdd / 1e9,
           (double)dec_internal / (double)n_tokens / (double)(1ULL << 30),
           (double)dec_proc_rb / (double)n_tokens / (double)(1ULL << 30),
           (double)dec_sdd / (double)n_tokens / (double)(1ULL << 30),
           (double)st_dec.quartz_pinned_hit_bytes / 1e9,
           (unsigned long long)st_dec.wafer_prefetch_hits,
           (double)dec_sdd / dec_total_s / 1e6,
           (unsigned long long)((sw_in1 >= sw_in0) ? (sw_in1 - sw_in0) : 0),
           (unsigned long long)((sw_out1 >= sw_out0) ? (sw_out1 - sw_out0) : 0),
           peak_rss_mb(),
           cgroup_memory_peak_mb(),
           major_faults(),
           cold_pct);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        printf("%s%d", (i ? "," : ""), out_ids[i]);
    }
    printf("\n");

    free(logits);
    free(tok_s);
    free(out_ids);
    asi_planner_free(planner);
    return 0;
}
