#ifndef LILA_ASI_PLATFORM_H
#define LILA_ASI_PLATFORM_H

/*
 * Cross-platform OS primitives for Lila ASI C11 runtime (Linux, macOS, Windows).
 */

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <direct.h>
#  include <io.h>
#  include <malloc.h>
#  include <process.h>
#  include <time.h>
#else
#  include <pthread.h>
#  include <strings.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <time.h>
#  include <unistd.h>
#endif

#if defined(_WIN32) && defined(LILA_ASI_BUILD_DLL)
#  define ASI_API __declspec(dllexport)
#else
#  define ASI_API
#endif

static inline void *asi_aligned_alloc(size_t alignment, size_t size)
{
    if (alignment < sizeof(void *)) alignment = sizeof(void *);
    if (size == 0) size = alignment;
#if defined(_WIN32)
    return _aligned_malloc(size, alignment);
#else
    size_t padded = (size + alignment - 1u) & ~(alignment - 1u);
    return aligned_alloc(alignment, padded);
#endif
}

static inline void asi_aligned_free(void *ptr)
{
    if (!ptr) return;
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

static inline uint64_t asi_monotonic_ns(void)
{
#if defined(_WIN32)
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER counter;
    if (freq.QuadPart == 0)
        QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&counter);
    if (freq.QuadPart <= 0)
        return (uint64_t)GetTickCount64() * 1000000ULL;
    /* Split to avoid uint64 overflow while preserving nanosecond resolution */
    uint64_t q = (uint64_t)counter.QuadPart;
    uint64_t f = (uint64_t)freq.QuadPart;
    return (q / f) * 1000000000ULL + ((q % f) * 1000000000ULL) / f;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static inline int asi_fsync_file(FILE *f)
{
    if (!f) return -1;
#if defined(_WIN32)
    int fd = _fileno(f);
    if (fd < 0) return -1;
    return (_commit(fd) == 0) ? 0 : -1;
#else
    int fd = fileno(f);
    if (fd < 0) return -1;
    if (fsync(fd) != 0 && errno != EINVAL && errno != EROFS)
        return -1;
    return 0;
#endif
}

static inline int asi_mkdir(const char *path)
{
    if (!path || !path[0]) return -1;
#if defined(_WIN32)
    if (_mkdir(path) == 0 || errno == EEXIST)
        return 0;
    return -1;
#else
    if (mkdir(path, 0755) == 0 || errno == EEXIST)
        return 0;
    return -1;
#endif
}

static inline int asi_setenv(const char *key, const char *val)
{
    if (!key || !val) return -1;
#if defined(_WIN32)
    return (_putenv_s(key, val) == 0) ? 0 : -1;
#else
    return setenv(key, val, 1);
#endif
}

static inline char *asi_strtok_r(char *str, const char *delim, char **saveptr)
{
#if defined(_WIN32)
    return strtok_s(str, delim, saveptr);
#else
    return strtok_r(str, delim, saveptr);
#endif
}

static inline int asi_num_procs(void)
{
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return (si.dwNumberOfProcessors > 0) ? (int)si.dwNumberOfProcessors : 1;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return (n > 0) ? (int)n : 1;
#endif
}

static inline long asi_getpid(void)
{
#if defined(_WIN32)
    return (long)_getpid();
#else
    return (long)getpid();
#endif
}

static inline int asi_unlink(const char *path)
{
#if defined(_WIN32)
    return _unlink(path);
#else
    return unlink(path);
#endif
}

static inline int asi_atomic_rename(const char *src, const char *dst)
{
#if defined(_WIN32)
    return MoveFileExA(src, dst, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) ? 0 : -1;
#else
    return rename(src, dst);
#endif
}

static inline int asi_strcasecmp(const char *a, const char *b)
{
#if defined(_WIN32)
    return _stricmp(a, b);
#else
    return strcasecmp(a, b);
#endif
}

static inline const void *asi_memmem(const void *haystack, size_t hlen,
                                     const void *needle, size_t nlen)
{
    if (nlen == 0) return haystack;
    if (!haystack || !needle || hlen < nlen) return NULL;
    const uint8_t *h = (const uint8_t *)haystack;
    const uint8_t *nd = (const uint8_t *)needle;
    size_t limit = hlen - nlen;
    for (size_t i = 0; i <= limit; ++i)
    {
        if (h[i] == nd[0] && memcmp(h + i, nd, nlen) == 0)
            return (const void *)(h + i);
    }
    return NULL;
}

#if defined(_WIN32)
typedef INIT_ONCE AsiOnce;
#define ASI_ONCE_INIT INIT_ONCE_STATIC_INIT

static inline BOOL CALLBACK asi_once_trampoline_(PINIT_ONCE once, PVOID param, PVOID *ctx)
{
    (void)once;
    (void)ctx;
    void (*fn)(void) = (void (*)(void))param;
    if (fn) fn();
    return TRUE;
}

static inline void asi_call_once(AsiOnce *once, void (*fn)(void))
{
    InitOnceExecuteOnce(once, asi_once_trampoline_, (PVOID)fn, NULL);
}
#else
typedef pthread_once_t AsiOnce;
#define ASI_ONCE_INIT PTHREAD_ONCE_INIT

static inline void asi_call_once(AsiOnce *once, void (*fn)(void))
{
    pthread_once(once, fn);
}
#endif

/*
 * E08-E bounded-RAM streaming helpers (Linux madvise; safe no-ops on other platforms)
 * + cross-platform available-RAM auto-detection for LILA_ASI_STREAM_EVICT=auto.
 * Prefetch rounds outward to 4096 B page boundaries; eviction uses strictly interior
 * pages so neighboring tensors/headers sharing boundary pages are never dropped.
 */
static inline int asi_ascii_ieq_(const char *a, const char *b)
{
    if (!a || !b) return 0;
    while (*a && *b)
    {
        unsigned char ca = (unsigned char)*a++;
        unsigned char cb = (unsigned char)*b++;
        if (ca >= 'A' && ca <= 'Z') ca = (unsigned char)(ca + ('a' - 'A'));
        if (cb >= 'A' && cb <= 'Z') cb = (unsigned char)(cb + ('a' - 'A'));
        if (ca != cb) return 0;
    }
    return *a == '\0' && *b == '\0';
}

static inline uint64_t asi_available_ram_bytes(void)
{
#if defined(_WIN32)
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms))
        return (uint64_t)ms.ullAvailPhys;
    return 0ULL;
#elif defined(__linux__)
    FILE *fp = fopen("/proc/meminfo", "r");
    if (fp)
    {
        char line[256];
        uint64_t avail_kb = 0ULL;
        uint64_t free_kb = 0ULL;
        int got_avail = 0;
        int got_free = 0;
        while (fgets(line, sizeof(line), fp))
        {
            if (strncmp(line, "MemAvailable:", 13) == 0)
            {
                avail_kb = (uint64_t)strtoull(line + 13, NULL, 10);
                got_avail = 1;
                break;
            }
            if (!got_free && strncmp(line, "MemFree:", 8) == 0)
            {
                free_kb = (uint64_t)strtoull(line + 8, NULL, 10);
                got_free = 1;
            }
        }
        fclose(fp);
        if (got_avail && avail_kb > 0ULL) return avail_kb * 1024ULL;
        if (got_free && free_kb > 0ULL) return free_kb * 1024ULL;
    }
#if defined(_SC_AVPHYS_PAGES) && defined(_SC_PAGESIZE)
    long pages = sysconf(_SC_AVPHYS_PAGES);
    long psize = sysconf(_SC_PAGESIZE);
    if (pages > 0 && psize > 0)
        return (uint64_t)pages * (uint64_t)psize;
#endif
    return 0ULL;
#else
#if defined(_SC_AVPHYS_PAGES) && defined(_SC_PAGESIZE)
    long pages = sysconf(_SC_AVPHYS_PAGES);
    long psize = sysconf(_SC_PAGESIZE);
    if (pages > 0 && psize > 0)
        return (uint64_t)pages * (uint64_t)psize;
#endif
    return 0ULL;
#endif
}

/* LILA_ASI_STREAM_EVICT=auto (default) | 0 | 1; auto-enables streaming eviction
 * when file-backed weights exceed 70% of LILA_ASI_RAM_BUDGET_MB or free system RAM. */
static inline int asi_resolve_stream_evict(int owns_mmap, size_t weights_bytes)
{
    if (!owns_mmap || weights_bytes <= 4096u) return 0;

    const char *ev = getenv("LILA_ASI_STREAM_EVICT");
    if (ev && ev[0] != '\0' && !asi_ascii_ieq_(ev, "auto"))
    {
        if (strcmp(ev, "0") == 0 || asi_ascii_ieq_(ev, "off") || asi_ascii_ieq_(ev, "false"))
            return 0;
        if (strcmp(ev, "1") == 0 || asi_ascii_ieq_(ev, "on") || asi_ascii_ieq_(ev, "true"))
            return 1;
        return (atoi(ev) != 0) ? 1 : 0;
    }

    uint64_t budget_bytes = 0ULL;
    const char *mb_env = getenv("LILA_ASI_RAM_BUDGET_MB");
    if (mb_env && mb_env[0] != '\0')
    {
        long long mb = strtoll(mb_env, NULL, 10);
        if (mb > 0 && mb <= 16777216LL)
            budget_bytes = (uint64_t)mb * 1024ULL * 1024ULL;
    }
    if (budget_bytes == 0ULL)
        budget_bytes = asi_available_ram_bytes();
    if (budget_bytes == 0ULL)
        return 0;

    uint64_t threshold = (budget_bytes / 10ULL) * 7ULL + ((budget_bytes % 10ULL) * 7ULL) / 10ULL;
    return ((uint64_t)weights_bytes > threshold) ? 1 : 0;
}

static inline void asi_stream_prefetch_pages(const void *ptr, size_t len)
{
#if defined(__linux__) && defined(MADV_WILLNEED)
    if (!ptr || len == 0u) return;
    uintptr_t p0 = (uintptr_t)ptr & ~(uintptr_t)4095u;
    uintptr_t p1 = ((uintptr_t)ptr + len + 4095u) & ~(uintptr_t)4095u;
    if (p1 > p0) madvise((void *)p0, (size_t)(p1 - p0), MADV_WILLNEED);
#else
    (void)ptr;
    (void)len;
#endif
}

static inline void asi_stream_evict_pages(const void *ptr, size_t len)
{
#if defined(__linux__) && defined(MADV_DONTNEED)
    if (!ptr || len <= 4096u) return;
    uintptr_t p0 = ((uintptr_t)ptr + 4095u) & ~(uintptr_t)4095u;
    uintptr_t p1 = ((uintptr_t)ptr + len) & ~(uintptr_t)4095u;
    if (p1 > p0) madvise((void *)p0, (size_t)(p1 - p0), MADV_DONTNEED);
#else
    (void)ptr;
    (void)len;
#endif
}

#endif /* LILA_ASI_PLATFORM_H */
