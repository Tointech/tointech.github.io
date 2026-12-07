/* Memory Hierarchy note: a tiny single-core CPU benchmark (compiled and run by memory_hierarchy.py).
 *   lat  <bytes>          : average latency of a dependent random pointer chase over a working set (ns per load)
 *   bw   <bytes>          : read bandwidth of a streaming sum over a working set (GB/s)
 *   stride <bytes> <step> : useful read bandwidth when only one 8-byte word every <step> bytes is used (GB/s)
 */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}
static uint64_t rng = 88172645463325252ull;
static uint64_t xs(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

static void *alloc(size_t n) {
    void *p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) { perror("mmap"); exit(1); }
    madvise(p, n, MADV_HUGEPAGE);
    memset(p, 1, n);
    return p;
}

int main(int argc, char **argv) {
    const char *mode = argv[1];
    size_t bytes = strtoull(argv[2], NULL, 10);
    volatile uint64_t sink = 0;
    if (!strcmp(mode, "lat")) {
        size_t line = 64, n = bytes / line;               /* one pointer per cache line */
        char *buf = alloc(bytes);
        size_t *perm = malloc(n * sizeof *perm);
        for (size_t i = 0; i < n; i++) perm[i] = i;
        for (size_t i = n - 1; i > 0; i--) { size_t j = xs() % (i + 1); size_t t = perm[i]; perm[i] = perm[j]; perm[j] = t; }
        for (size_t i = 0; i < n; i++) *(void **)(buf + perm[i] * line) = buf + perm[(i + 1) % n] * line;
        free(perm);
        void **p = (void **)buf;
        size_t steps = 20000000;
        for (size_t i = 0; i < n; i++) p = (void **)*p;   /* warm up */
        double t0 = now();
        for (size_t i = 0; i < steps; i++) p = (void **)*p;
        double t = now() - t0;
        sink = (uint64_t)p;
        printf("%.4f\n", 1e9 * t / steps);
    } else if (!strcmp(mode, "bw")) {
        size_t n = bytes / 8;
        uint64_t *a = alloc(bytes);
        size_t reps = (size_t)(4e9 / bytes) + 3;          /* about 4 GB read in total */
        double best = 1e30;
        for (int trial = 0; trial < 3; trial++) {
            uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            double t0 = now();
            for (size_t r = 0; r < reps; r++)
                for (size_t i = 0; i < n; i += 4) { s0 += a[i]; s1 += a[i + 1]; s2 += a[i + 2]; s3 += a[i + 3]; }
            double t = now() - t0;
            sink += s0 + s1 + s2 + s3;
            if (t < best) best = t;
        }
        printf("%.4f\n", (double)bytes * reps / best / 1e9);
    } else if (!strcmp(mode, "stride")) {
        size_t step = strtoull(argv[3], NULL, 10) / 8;   /* in 8-byte words */
        size_t n = bytes / 8;
        uint64_t *a = alloc(bytes);
        double best = 1e30; size_t used = 0;
        for (int trial = 0; trial < 3; trial++) {
            uint64_t s = 0; used = 0;
            double t0 = now();
            for (size_t i = 0; i < n; i += step) { s += a[i]; used++; }
            double t = now() - t0;
            sink += s;
            if (t < best) best = t;
        }
        printf("%.4f\n", 8.0 * used / best / 1e9);
    }
    return (int)(sink & 0);
}
