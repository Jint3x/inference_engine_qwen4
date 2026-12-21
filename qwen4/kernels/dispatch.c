#include "common.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    const q4k_backend_t *backend;
    int (*is_supported)(void);
} backend_entry_t;

static int always_supported(void) {
    return 1;
}

#if defined(__x86_64__) || defined(_M_X64)
static int cpu_supports_avx512_vnni(void) {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("avx512vnni") &&
           __builtin_cpu_supports("fma") &&
           __builtin_cpu_supports("f16c");
}

static int cpu_supports_avx512(void) {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("fma") &&
           __builtin_cpu_supports("f16c");
}

static int cpu_supports_avx2(void) {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") &&
           __builtin_cpu_supports("fma") &&
           __builtin_cpu_supports("f16c");
}
#endif

/* Priority-ordered dispatch table (highest-performance ISA first).
 * Future backends (e.g. x86_amx, arm_neon, arm_dotprod) register here. */
static const backend_entry_t k_backends[] = {
#if defined(__x86_64__) || defined(_M_X64)
    { &q4k_backend_avx512_vnni, cpu_supports_avx512_vnni },
    { &q4k_backend_avx512,      cpu_supports_avx512      },
    { &q4k_backend_avx2,        cpu_supports_avx2        },
#endif
    { &q4k_backend_scalar,      always_supported         },
};

#define N_BACKENDS ((int)(sizeof(k_backends) / sizeof(k_backends[0])))

static const q4k_backend_t *g_active = NULL;
static char g_available_buf[256] = {0};
static char g_compiled_buf[256]  = {0};

#ifdef _OPENMP
static int g_num_threads = 0; /* 0 = lazy init from env / hardware */

static int init_default_threads(void) {
    const char *env = getenv("QWEN4_THREADS");
    if (env && env[0] != '\0') {
        int v = atoi(env);
        if (v >= 1) return v;
    }
    env = getenv("OMP_NUM_THREADS");
    if (env && env[0] != '\0') {
        int v = atoi(env);
        if (v >= 1) return v;
    }
    int max_t = omp_get_max_threads();
    if (max_t < 1) max_t = 1;
    return (max_t > 4) ? 4 : max_t;
}
#endif

int qwen4_has_openmp(void) {
#ifdef _OPENMP
    return 1;
#else
    return 0;
#endif
}

int qwen4_get_num_threads(void) {
#ifdef _OPENMP
    if (__builtin_expect(g_num_threads <= 0, 0)) {
        g_num_threads = init_default_threads();
    }
    return g_num_threads;
#else
    return 1;
#endif
}

int qwen4_set_num_threads(int n) {
#ifdef _OPENMP
    if (n <= 0) {
        g_num_threads = init_default_threads();
    } else {
        g_num_threads = n;
    }
    return g_num_threads;
#else
    (void)n;
    return 1;
#endif
}

static const q4k_backend_t *detect_best_backend(void) {
    for (int i = 0; i < N_BACKENDS; ++i) {
        if (k_backends[i].is_supported()) {
            return k_backends[i].backend;
        }
    }
    return &q4k_backend_scalar;
}

static inline const q4k_backend_t *get_backend(void) {
    if (__builtin_expect(g_active == NULL, 0)) {
        g_active = detect_best_backend();
    }
    return g_active;
}

const char *qwen4_active_isa(void) {
    return get_backend()->name;
}

const char *qwen4_available_isas(void) {
    if (g_available_buf[0] == '\0') {
        size_t pos = 0;
        for (int i = 0; i < N_BACKENDS; ++i) {
            if (!k_backends[i].is_supported()) continue;
            int n = snprintf(g_available_buf + pos, sizeof(g_available_buf) - pos,
                             "%s%s", pos ? "," : "", k_backends[i].backend->name);
            if (n > 0 && pos + (size_t)n < sizeof(g_available_buf)) {
                pos += (size_t)n;
            }
        }
    }
    return g_available_buf;
}

const char *qwen4_compiled_isas(void) {
    if (g_compiled_buf[0] == '\0') {
        size_t pos = 0;
        for (int i = 0; i < N_BACKENDS; ++i) {
            int n = snprintf(g_compiled_buf + pos, sizeof(g_compiled_buf) - pos,
                             "%s%s", pos ? "," : "", k_backends[i].backend->name);
            if (n > 0 && pos + (size_t)n < sizeof(g_compiled_buf)) {
                pos += (size_t)n;
            }
        }
    }
    return g_compiled_buf;
}

int qwen4_set_isa(const char *name) {
    if (name == NULL || strcmp(name, "auto") == 0) {
        g_active = detect_best_backend();
        return 0;
    }
    for (int i = 0; i < N_BACKENDS; ++i) {
        if (strcmp(k_backends[i].backend->name, name) == 0) {
            if (!k_backends[i].is_supported()) {
                return -1;
            }
            g_active = k_backends[i].backend;
            return 0;
        }
    }
    return -1;
}

/* -------------------------------------------------------------------------
 * OpenMP row-partitioning and gating helpers.
 *
 * Aligning row chunk boundaries to 8 or 16 rows ensures that 4-row and 8-row
 * SIMD unrolled loops in every backend execute identically regardless of
 * thread count, guaranteeing 0-ULP determinism across threads=1/2/4 while
 * also keeping 64-byte cache-line alignment on output slices when align=16.
 * ------------------------------------------------------------------------- */
#ifdef _OPENMP
static inline int should_parallelize_matmul(int t, int m, int k, int n_threads) {
    if (n_threads <= 1) return 0;
    const int64_t macs = (int64_t)t * (int64_t)m * (int64_t)k;
    if (t == 1) {
        return (m >= 128) && (macs >= 131072);
    }
    return (m >= 16) && (macs >= 262144);
}

static inline int should_parallelize_swiglu(int t, int m, int k, int n_threads) {
    if (n_threads <= 1 || m < 16 || k < 16) return 0;
    const int64_t macs = (int64_t)3 * (int64_t)t * (int64_t)m * (int64_t)k;
    if (t == 1) {
        return (m >= 64 || k >= 128) && (macs >= 262144);
    }
    return macs >= 262144;
}

static inline int row_chunk_align(int m, int n_threads) {
    return (m >= n_threads * 16) ? 16 : 8;
}

static inline void split_rows(int m, int tid, int nthreads, int align,
                              int *row_start, int *row_end) {
    const int n_units = (m + align - 1) / align;
    const int u_start = (int)(((int64_t)n_units * tid) / nthreads);
    const int u_end   = (int)(((int64_t)n_units * (tid + 1)) / nthreads);
    int rs = u_start * align;
    int re = u_end * align;
    if (rs > m) rs = m;
    if (re > m) re = m;
    *row_start = rs;
    *row_end   = re;
}

static inline void run_q4_k_matmul_chunk(const q4k_backend_t *be,
                                         const block_q4_K *w,
                                         const block_q8_K *x_q,
                                         float *y,
                                         int t, int m_total, int k,
                                         int rs, int re) {
    const int mc = re - rs;
    if (mc <= 0) return;
    const int nb = k / QK_K;
    const block_q4_K *wc = w + (size_t)rs * nb;
    float *yc = y + rs;
    if (t == 1) {
        be->matvec(wc, x_q, yc, mc, k);
    } else {
        be->matmul(wc, x_q, yc, t, mc, k, m_total);
    }
}

static inline void run_q8_0_matmul_chunk(const q4k_backend_t *be,
                                         const block_q8_0 *w,
                                         const block_q8_0_act *x_q,
                                         float *y,
                                         int t, int m_total, int k,
                                         int rs, int re) {
    const int mc = re - rs;
    if (mc <= 0) return;
    const int nb = k / QK8_0;
    const block_q8_0 *wc = w + (size_t)rs * nb;
    float *yc = y + rs;
    if (t == 1) {
        be->q8_0_matvec(wc, x_q, yc, mc, k);
    } else {
        be->q8_0_matmul(wc, x_q, yc, t, mc, k, m_total);
    }
}
#endif /* _OPENMP */

/* -------------------------------------------------------------------------
 * Q4_K x Q8_K public entry points
 * ------------------------------------------------------------------------- */
void qwen4_quantize_row_q8_k(const float *x, block_q8_K *y, int k) {
    get_backend()->quantize_row_q8_k(x, y, k);
}

void qwen4_q4_k_q8_k_matmul(const void *w_q4k, const block_q8_K *x_q8k,
                            float *y_f32, int t, int m, int k) {
    if (t <= 0 || m <= 0 || k <= 0) return;
    const q4k_backend_t *be = get_backend();
    const block_q4_K *w = (const block_q4_K *)w_q4k;

#ifdef _OPENMP
    const int n_threads = qwen4_get_num_threads();
    if (should_parallelize_matmul(t, m, k, n_threads)) {
        const int align = row_chunk_align(m, n_threads);
        #pragma omp parallel num_threads(n_threads)
        {
            const int tid = omp_get_thread_num();
            const int nt  = omp_get_num_threads();
            int rs = 0, re = 0;
            split_rows(m, tid, nt, align, &rs, &re);
            run_q4_k_matmul_chunk(be, w, x_q8k, y_f32, t, m, k, rs, re);
        }
        return;
    }
#endif

    if (t == 1) {
        be->matvec(w, x_q8k, y_f32, m, k);
    } else {
        be->matmul(w, x_q8k, y_f32, t, m, k, m);
    }
}

void qwen4_q4_k_matmul_f32(const void *w_q4k, const float *x_f32,
                           float *y_f32, int t, int m, int k) {
    if (t <= 0 || m <= 0 || k <= 0) return;
    const q4k_backend_t *be = get_backend();
    const block_q4_K *w = (const block_q4_K *)w_q4k;
    const int nb_k = k / QK_K;

    block_q8_K stack_xq[16];
    const size_t n_xq = (size_t)t * (size_t)nb_k;
    block_q8_K *x_q = (n_xq <= 16)
                          ? stack_xq
                          : (block_q8_K *)malloc(n_xq * sizeof(block_q8_K));
    if (!x_q) return;

#ifdef _OPENMP
    const int n_threads = qwen4_get_num_threads();
    if (should_parallelize_matmul(t, m, k, n_threads)) {
        const int align = row_chunk_align(m, n_threads);
        if (t < 4) {
            for (int tok = 0; tok < t; ++tok) {
                be->quantize_row_q8_k(x_f32 + (size_t)tok * k, x_q + (size_t)tok * nb_k, k);
            }
            #pragma omp parallel num_threads(n_threads)
            {
                const int tid = omp_get_thread_num();
                const int nt  = omp_get_num_threads();
                int rs = 0, re = 0;
                split_rows(m, tid, nt, align, &rs, &re);
                run_q4_k_matmul_chunk(be, w, x_q, y_f32, t, m, k, rs, re);
            }
        } else {
            #pragma omp parallel num_threads(n_threads)
            {
                #pragma omp for schedule(static)
                for (int tok = 0; tok < t; ++tok) {
                    be->quantize_row_q8_k(x_f32 + (size_t)tok * k, x_q + (size_t)tok * nb_k, k);
                }
                const int tid = omp_get_thread_num();
                const int nt  = omp_get_num_threads();
                int rs = 0, re = 0;
                split_rows(m, tid, nt, align, &rs, &re);
                run_q4_k_matmul_chunk(be, w, x_q, y_f32, t, m, k, rs, re);
            }
        }
        if (x_q != stack_xq) {
            free(x_q);
        }
        return;
    }
#endif

    for (int tok = 0; tok < t; ++tok) {
        be->quantize_row_q8_k(x_f32 + (size_t)tok * k, x_q + (size_t)tok * nb_k, k);
    }

    if (t == 1) {
        be->matvec(w, x_q, y_f32, m, k);
    } else {
        be->matmul(w, x_q, y_f32, t, m, k, m);
    }

    if (x_q != stack_xq) {
        free(x_q);
    }
}

/* Single-threaded Q4_K SwiGLU operating on already-quantized x_q (T, nb_k).
 * Invoked directly per expert inside qwen4_moe_swiglu_q4_k (zero nested OpenMP). */
static void swiglu_q4_k_from_q8k_st(const q4k_backend_t *be,
                                    const block_q8_K *x_q,
                                    const block_q4_K *w_gate,
                                    const block_q4_K *w_up,
                                    const block_q4_K *w_down,
                                    float *out_f32, int t, int m, int k) {
    const int nb_m = m / QK_K;

    block_q8_K stack_hq[8];
    float      stack_gate[2048];
    float      stack_up[2048];

    const size_t n_hq = (size_t)t * (size_t)nb_m;
    const size_t n_tm = (size_t)t * (size_t)m;

    block_q8_K *h_q  = (n_hq <= 8)    ? stack_hq   : (block_q8_K *)malloc(n_hq * sizeof(block_q8_K));
    float      *gate = (n_tm <= 2048) ? stack_gate : (float *)malloc(n_tm * sizeof(float));
    float      *up   = (n_tm <= 2048) ? stack_up   : (float *)malloc(n_tm * sizeof(float));

    if (!h_q || !gate || !up) {
        if (h_q  && h_q  != stack_hq)   free(h_q);
        if (gate && gate != stack_gate) free(gate);
        if (up   && up   != stack_up)   free(up);
        return;
    }

    if (t == 1) {
        be->matvec(w_gate, x_q, gate, m, k);
        be->matvec(w_up,   x_q, up,   m, k);
    } else {
        be->matmul(w_gate, x_q, gate, t, m, k, m);
        be->matmul(w_up,   x_q, up,   t, m, k, m);
    }

    for (size_t i = 0; i < n_tm; ++i) {
        gate[i] = silu_f32(gate[i]) * up[i];
    }

    for (int tok = 0; tok < t; ++tok) {
        be->quantize_row_q8_k(gate + (size_t)tok * m, h_q + (size_t)tok * nb_m, m);
    }

    if (t == 1) {
        be->matvec(w_down, h_q, out_f32, k, m);
    } else {
        be->matmul(w_down, h_q, out_f32, t, k, m, k);
    }

    if (h_q  != stack_hq)   free(h_q);
    if (gate != stack_gate) free(gate);
    if (up   != stack_up)   free(up);
}

#ifdef _OPENMP
/* Multi-threaded Q4_K SwiGLU operating on already-quantized x_q (T, nb_k),
 * executing gate + up + fused SiLU*up + quantize + down in one parallel region. */
static void swiglu_q4_k_from_q8k_mt(const q4k_backend_t *be,
                                    const block_q8_K *x_q,
                                    const block_q4_K *w_gate,
                                    const block_q4_K *w_up,
                                    const block_q4_K *w_down,
                                    float *out_f32, int t, int m, int k,
                                    int n_threads) {
    if (!should_parallelize_swiglu(t, m, k, n_threads)) {
        swiglu_q4_k_from_q8k_st(be, x_q, w_gate, w_up, w_down, out_f32, t, m, k);
        return;
    }

    const int nb_m = m / QK_K;

    block_q8_K stack_hq[8];
    float      stack_gate[2048];
    float      stack_up[2048];

    const size_t n_hq = (size_t)t * (size_t)nb_m;
    const size_t n_tm = (size_t)t * (size_t)m;

    block_q8_K *h_q  = (n_hq <= 8)    ? stack_hq   : (block_q8_K *)malloc(n_hq * sizeof(block_q8_K));
    float      *gate = (n_tm <= 2048) ? stack_gate : (float *)malloc(n_tm * sizeof(float));
    float      *up   = (n_tm <= 2048) ? stack_up   : (float *)malloc(n_tm * sizeof(float));

    if (!h_q || !gate || !up) {
        if (h_q  && h_q  != stack_hq)   free(h_q);
        if (gate && gate != stack_gate) free(gate);
        if (up   && up   != stack_up)   free(up);
        return;
    }

    const int align_m = row_chunk_align(m, n_threads);
    const int align_k = row_chunk_align(k, n_threads);

    #pragma omp parallel num_threads(n_threads)
    {
        const int tid = omp_get_thread_num();
        const int nt  = omp_get_num_threads();

        int rs = 0, re = 0;
        split_rows(m, tid, nt, align_m, &rs, &re);
        if (rs < re) {
            run_q4_k_matmul_chunk(be, w_gate, x_q, gate, t, m, k, rs, re);
            run_q4_k_matmul_chunk(be, w_up,   x_q, up,   t, m, k, rs, re);
            for (int tok = 0; tok < t; ++tok) {
                float *g_row = gate + (size_t)tok * m;
                const float *u_row = up + (size_t)tok * m;
                for (int r = rs; r < re; ++r) {
                    g_row[r] = silu_f32(g_row[r]) * u_row[r];
                }
            }
        }

        #pragma omp barrier

        if (t == 1) {
            #pragma omp single
            {
                be->quantize_row_q8_k(gate, h_q, m);
            }
        } else {
            #pragma omp for schedule(static)
            for (int tok = 0; tok < t; ++tok) {
                be->quantize_row_q8_k(gate + (size_t)tok * m, h_q + (size_t)tok * nb_m, m);
            }
        }

        int ds = 0, de = 0;
        split_rows(k, tid, nt, align_k, &ds, &de);
        run_q4_k_matmul_chunk(be, w_down, h_q, out_f32, t, k, m, ds, de);
    }

    if (h_q  != stack_hq)   free(h_q);
    if (gate != stack_gate) free(gate);
    if (up   != stack_up)   free(up);
}
#endif /* _OPENMP */

void qwen4_swiglu_q4_k(const float *x_f32,
                       const void *w_gate, const void *w_up, const void *w_down,
                       float *out_f32, int t, int m, int k) {
    if (t <= 0 || m <= 0 || k <= 0) return;
    const q4k_backend_t *be = get_backend();
    const int nb_k = k / QK_K;

    block_q8_K stack_xq[16];
    const size_t n_xq = (size_t)t * (size_t)nb_k;
    block_q8_K *x_q = (n_xq <= 16)
                          ? stack_xq
                          : (block_q8_K *)malloc(n_xq * sizeof(block_q8_K));
    if (!x_q) return;

#ifdef _OPENMP
    const int n_threads = qwen4_get_num_threads();
    if (t >= 4 && n_threads > 1) {
        #pragma omp parallel for schedule(static) num_threads(n_threads)
        for (int tok = 0; tok < t; ++tok) {
            be->quantize_row_q8_k(x_f32 + (size_t)tok * k, x_q + (size_t)tok * nb_k, k);
        }
    } else
#endif
    {
        for (int tok = 0; tok < t; ++tok) {
            be->quantize_row_q8_k(x_f32 + (size_t)tok * k, x_q + (size_t)tok * nb_k, k);
        }
    }

#ifdef _OPENMP
    swiglu_q4_k_from_q8k_mt(be, x_q,
                            (const block_q4_K *)w_gate,
                            (const block_q4_K *)w_up,
                            (const block_q4_K *)w_down,
                            out_f32, t, m, k, n_threads);
#else
    swiglu_q4_k_from_q8k_st(be, x_q,
                            (const block_q4_K *)w_gate,
                            (const block_q4_K *)w_up,
                            (const block_q4_K *)w_down,
                            out_f32, t, m, k);
#endif

    if (x_q != stack_xq) {
        free(x_q);
    }
}

/* Batched multi-expert Q4_K SwiGLU:
 *   1. Quantize x_f32 (T, K) -> x_q (T, nb_k) once upfront.
 *   2. Run all active experts in parallel across OpenMP threads into a disjoint
 *      per-assignment `partial` buffer (no atomics, no nested OpenMP).
 *   3. Accumulate `partial[p] * tok_weights[p]` into `out_f32[tok_ids[p]]` in
 *      strict ascending assignment/expert order for 0-ULP determinism. */
void qwen4_moe_swiglu_q4_k(const float *x_f32,
                           int n_experts,
                           const void *const *w_gate,
                           const void *const *w_up,
                           const void *const *w_down,
                           const int32_t *exp_offsets,
                           const int32_t *tok_ids,
                           const float *tok_weights,
                           float *out_f32,
                           int t, int m, int k) {
    if (t <= 0 || m <= 0 || k <= 0) return;
    memset(out_f32, 0, (size_t)t * (size_t)k * sizeof(float));
    if (n_experts <= 0) return;

    const int total_assign = exp_offsets[n_experts];
    if (total_assign <= 0) return;

    const q4k_backend_t *be = get_backend();
    const int nb_k = k / QK_K;

    block_q8_K stack_xq[16];
    const size_t n_xq = (size_t)t * (size_t)nb_k;
    block_q8_K *x_q = (n_xq <= 16)
                          ? stack_xq
                          : (block_q8_K *)malloc(n_xq * sizeof(block_q8_K));
    if (!x_q) return;

    /* 64 KB stack buffer covers decode (T=1, <=8 experts, K<=2048) with zero mallocs. */
    float stack_partial[16384];
    const size_t n_partial = (size_t)total_assign * (size_t)k;
    float *partial = (n_partial <= 16384)
                         ? stack_partial
                         : (float *)malloc(n_partial * sizeof(float));
    if (!partial) {
        if (x_q != stack_xq) free(x_q);
        return;
    }

    /* 1. Quantize all T input rows once. */
#ifdef _OPENMP
    const int n_threads = qwen4_get_num_threads();
    if (t >= 4 && n_threads > 1) {
        #pragma omp parallel for schedule(static) num_threads(n_threads)
        for (int tok = 0; tok < t; ++tok) {
            be->quantize_row_q8_k(x_f32 + (size_t)tok * k, x_q + (size_t)tok * nb_k, k);
        }
    } else
#endif
    {
        for (int tok = 0; tok < t; ++tok) {
            be->quantize_row_q8_k(x_f32 + (size_t)tok * k, x_q + (size_t)tok * nb_k, k);
        }
    }

    /* 2. Compute each active expert into its disjoint slice of `partial`. */
    if (n_experts == 1) {
        const int p0 = exp_offsets[0];
        const int p1 = exp_offsets[1];
        const int nt = p1 - p0;
        if (nt > 0) {
            block_q8_K stack_exq[16];
            const block_q8_K *ex_q = NULL;
            block_q8_K *ex_q_alloc = NULL;

            if (nt == 1) {
                ex_q = x_q + (size_t)tok_ids[p0] * nb_k;
            } else {
                const size_t need = (size_t)nt * (size_t)nb_k;
                block_q8_K *buf = (need <= 16)
                                      ? stack_exq
                                      : (block_q8_K *)malloc(need * sizeof(block_q8_K));
                if (buf) {
                    for (int j = 0; j < nt; ++j) {
                        memcpy(buf + (size_t)j * nb_k,
                               x_q + (size_t)tok_ids[p0 + j] * nb_k,
                               (size_t)nb_k * sizeof(block_q8_K));
                    }
                    ex_q = buf;
                    if (buf != stack_exq) ex_q_alloc = buf;
                }
            }

            if (ex_q) {
#ifdef _OPENMP
                swiglu_q4_k_from_q8k_mt(be, ex_q,
                                        (const block_q4_K *)w_gate[0],
                                        (const block_q4_K *)w_up[0],
                                        (const block_q4_K *)w_down[0],
                                        partial + (size_t)p0 * k, nt, m, k, n_threads);
#else
                swiglu_q4_k_from_q8k_st(be, ex_q,
                                        (const block_q4_K *)w_gate[0],
                                        (const block_q4_K *)w_up[0],
                                        (const block_q4_K *)w_down[0],
                                        partial + (size_t)p0 * k, nt, m, k);
#endif
            }
            if (ex_q_alloc) free(ex_q_alloc);
        }
    } else {
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads) if(n_threads > 1)
#endif
        for (int e = 0; e < n_experts; ++e) {
            const int p0 = exp_offsets[e];
            const int p1 = exp_offsets[e + 1];
            const int nt = p1 - p0;
            if (nt <= 0) continue;

            block_q8_K stack_exq[16];
            const block_q8_K *ex_q = NULL;
            block_q8_K *ex_q_alloc = NULL;

            if (nt == 1) {
                ex_q = x_q + (size_t)tok_ids[p0] * nb_k;
            } else {
                const size_t need = (size_t)nt * (size_t)nb_k;
                block_q8_K *buf = (need <= 16)
                                      ? stack_exq
                                      : (block_q8_K *)malloc(need * sizeof(block_q8_K));
                if (!buf) continue;
                for (int j = 0; j < nt; ++j) {
                    memcpy(buf + (size_t)j * nb_k,
                           x_q + (size_t)tok_ids[p0 + j] * nb_k,
                           (size_t)nb_k * sizeof(block_q8_K));
                }
                ex_q = buf;
                if (buf != stack_exq) ex_q_alloc = buf;
            }

            swiglu_q4_k_from_q8k_st(be, ex_q,
                                    (const block_q4_K *)w_gate[e],
                                    (const block_q4_K *)w_up[e],
                                    (const block_q4_K *)w_down[e],
                                    partial + (size_t)p0 * k, nt, m, k);

            if (ex_q_alloc) free(ex_q_alloc);
        }
    }

    /* 3. Deterministic weighted accumulation in strict ascending assignment order.
     *    When large (prefill), parallelize across disjoint 256-float column strips
     *    while keeping strict ascending `p` order per (tok, col) element. */
#ifdef _OPENMP
    if ((int64_t)total_assign * (int64_t)k >= 262144 && n_threads > 1) {
        const int n_chunks = (k + 255) / 256;
        #pragma omp parallel for schedule(static) num_threads(n_threads)
        for (int c = 0; c < n_chunks; ++c) {
            const int j0 = c * 256;
            const int j1 = (j0 + 256 < k) ? (j0 + 256) : k;
            for (int p = 0; p < total_assign; ++p) {
                const int tok = tok_ids[p];
                const float wt = tok_weights[p];
                const float *src = partial + (size_t)p * k;
                float *dst = out_f32 + (size_t)tok * k;
                for (int j = j0; j < j1; ++j) {
                    dst[j] += src[j] * wt;
                }
            }
        }
    } else
#endif
    {
        for (int p = 0; p < total_assign; ++p) {
            const int tok = tok_ids[p];
            const float wt = tok_weights[p];
            const float *src = partial + (size_t)p * k;
            float *dst = out_f32 + (size_t)tok * k;
            for (int j = 0; j < k; ++j) {
                dst[j] += src[j] * wt;
            }
        }
    }

    if (partial != stack_partial) free(partial);
    if (x_q != stack_xq) free(x_q);
}

/* -------------------------------------------------------------------------
 * Q8_0 x Q8_0 public entry points
 * ------------------------------------------------------------------------- */
void qwen4_quantize_row_q8_0(const float *x, block_q8_0_act *y, int k) {
    get_backend()->quantize_row_q8_0(x, y, k);
}

void qwen4_q8_0_q8_0_matmul(const void *w_q8_0, const block_q8_0_act *x_q8_0,
                            float *y_f32, int t, int m, int k) {
    if (t <= 0 || m <= 0 || k <= 0) return;
    const q4k_backend_t *be = get_backend();
    const block_q8_0 *w = (const block_q8_0 *)w_q8_0;

#ifdef _OPENMP
    const int n_threads = qwen4_get_num_threads();
    if (should_parallelize_matmul(t, m, k, n_threads)) {
        const int align = row_chunk_align(m, n_threads);
        #pragma omp parallel num_threads(n_threads)
        {
            const int tid = omp_get_thread_num();
            const int nt  = omp_get_num_threads();
            int rs = 0, re = 0;
            split_rows(m, tid, nt, align, &rs, &re);
            run_q8_0_matmul_chunk(be, w, x_q8_0, y_f32, t, m, k, rs, re);
        }
        return;
    }
#endif

    if (t == 1) {
        be->q8_0_matvec(w, x_q8_0, y_f32, m, k);
    } else {
        be->q8_0_matmul(w, x_q8_0, y_f32, t, m, k, m);
    }
}

void qwen4_q8_0_matmul_f32(const void *w_q8_0, const float *x_f32,
                           float *y_f32, int t, int m, int k) {
    if (t <= 0 || m <= 0 || k <= 0) return;
    const q4k_backend_t *be = get_backend();
    const block_q8_0 *w = (const block_q8_0 *)w_q8_0;
    const int nb_k = k / QK8_0;

    /* Zero heap allocations on decode (T=1, K<=8192 -> <=256 blocks = 9 KB). */
    block_q8_0_act stack_xq[256];
    const size_t n_xq = (size_t)t * (size_t)nb_k;
    block_q8_0_act *x_q = (n_xq <= 256)
                              ? stack_xq
                              : (block_q8_0_act *)malloc(n_xq * sizeof(block_q8_0_act));
    if (!x_q) return;

#ifdef _OPENMP
    const int n_threads = qwen4_get_num_threads();
    if (should_parallelize_matmul(t, m, k, n_threads)) {
        const int align = row_chunk_align(m, n_threads);
        if (t < 4) {
            for (int tok = 0; tok < t; ++tok) {
                be->quantize_row_q8_0(x_f32 + (size_t)tok * k, x_q + (size_t)tok * nb_k, k);
            }
            #pragma omp parallel num_threads(n_threads)
            {
                const int tid = omp_get_thread_num();
                const int nt  = omp_get_num_threads();
                int rs = 0, re = 0;
                split_rows(m, tid, nt, align, &rs, &re);
                run_q8_0_matmul_chunk(be, w, x_q, y_f32, t, m, k, rs, re);
            }
        } else {
            #pragma omp parallel num_threads(n_threads)
            {
                #pragma omp for schedule(static)
                for (int tok = 0; tok < t; ++tok) {
                    be->quantize_row_q8_0(x_f32 + (size_t)tok * k, x_q + (size_t)tok * nb_k, k);
                }
                const int tid = omp_get_thread_num();
                const int nt  = omp_get_num_threads();
                int rs = 0, re = 0;
                split_rows(m, tid, nt, align, &rs, &re);
                run_q8_0_matmul_chunk(be, w, x_q, y_f32, t, m, k, rs, re);
            }
        }
        if (x_q != stack_xq) {
            free(x_q);
        }
        return;
    }
#endif

    for (int tok = 0; tok < t; ++tok) {
        be->quantize_row_q8_0(x_f32 + (size_t)tok * k, x_q + (size_t)tok * nb_k, k);
    }

    if (t == 1) {
        be->q8_0_matvec(w, x_q, y_f32, m, k);
    } else {
        be->q8_0_matmul(w, x_q, y_f32, t, m, k, m);
    }

    if (x_q != stack_xq) {
        free(x_q);
    }
}

void qwen4_swiglu_q8_0(const float *x_f32,
                       const void *w_gate, const void *w_up, const void *w_down,
                       float *out_f32, int t, int m, int k) {
    if (t <= 0 || m <= 0 || k <= 0) return;
    const q4k_backend_t *be = get_backend();
    const block_q8_0 *wg = (const block_q8_0 *)w_gate;
    const block_q8_0 *wu = (const block_q8_0 *)w_up;
    const block_q8_0 *wd = (const block_q8_0 *)w_down;
    const int nb_k = k / QK8_0;
    const int nb_m = m / QK8_0;

    /* Fast stack path for decode (T=1, K<=8192, M<=2048): zero heap allocations. */
    block_q8_0_act stack_xq[256];
    block_q8_0_act stack_hq[64];
    float          stack_gate[2048];
    float          stack_up[2048];

    const size_t n_xq = (size_t)t * (size_t)nb_k;
    const size_t n_hq = (size_t)t * (size_t)nb_m;
    const size_t n_tm = (size_t)t * (size_t)m;

    block_q8_0_act *x_q  = (n_xq <= 256)  ? stack_xq   : (block_q8_0_act *)malloc(n_xq * sizeof(block_q8_0_act));
    block_q8_0_act *h_q  = (n_hq <= 64)   ? stack_hq   : (block_q8_0_act *)malloc(n_hq * sizeof(block_q8_0_act));
    float          *gate = (n_tm <= 2048) ? stack_gate : (float *)malloc(n_tm * sizeof(float));
    float          *up   = (n_tm <= 2048) ? stack_up   : (float *)malloc(n_tm * sizeof(float));

    if (!x_q || !h_q || !gate || !up) {
        if (x_q  && x_q  != stack_xq)   free(x_q);
        if (h_q  && h_q  != stack_hq)   free(h_q);
        if (gate && gate != stack_gate) free(gate);
        if (up   && up   != stack_up)   free(up);
        return;
    }

#ifdef _OPENMP
    const int n_threads = qwen4_get_num_threads();
    if (should_parallelize_swiglu(t, m, k, n_threads)) {
        const int align_m = row_chunk_align(m, n_threads);
        const int align_k = row_chunk_align(k, n_threads);

        if (t < 4) {
            for (int tok = 0; tok < t; ++tok) {
                be->quantize_row_q8_0(x_f32 + (size_t)tok * k, x_q + (size_t)tok * nb_k, k);
            }
        }

        #pragma omp parallel num_threads(n_threads)
        {
            if (t >= 4) {
                #pragma omp for schedule(static)
                for (int tok = 0; tok < t; ++tok) {
                    be->quantize_row_q8_0(x_f32 + (size_t)tok * k, x_q + (size_t)tok * nb_k, k);
                }
            }

            const int tid = omp_get_thread_num();
            const int nt  = omp_get_num_threads();

            int rs = 0, re = 0;
            split_rows(m, tid, nt, align_m, &rs, &re);
            if (rs < re) {
                run_q8_0_matmul_chunk(be, wg, x_q, gate, t, m, k, rs, re);
                run_q8_0_matmul_chunk(be, wu, x_q, up,   t, m, k, rs, re);
                for (int tok = 0; tok < t; ++tok) {
                    float *g_row = gate + (size_t)tok * m;
                    const float *u_row = up + (size_t)tok * m;
                    for (int r = rs; r < re; ++r) {
                        g_row[r] = silu_f32(g_row[r]) * u_row[r];
                    }
                }
            }

            #pragma omp barrier

            if (t == 1) {
                #pragma omp single
                {
                    be->quantize_row_q8_0(gate, h_q, m);
                }
            } else {
                #pragma omp for schedule(static)
                for (int tok = 0; tok < t; ++tok) {
                    be->quantize_row_q8_0(gate + (size_t)tok * m, h_q + (size_t)tok * nb_m, m);
                }
            }

            int ds = 0, de = 0;
            split_rows(k, tid, nt, align_k, &ds, &de);
            run_q8_0_matmul_chunk(be, wd, h_q, out_f32, t, k, m, ds, de);
        }

        if (x_q  != stack_xq)   free(x_q);
        if (h_q  != stack_hq)   free(h_q);
        if (gate != stack_gate) free(gate);
        if (up   != stack_up)   free(up);
        return;
    }
#endif

    /* 1. Quantize x (T, K) -> Q8_0 once. */
    for (int tok = 0; tok < t; ++tok) {
        be->quantize_row_q8_0(x_f32 + (size_t)tok * k, x_q + (size_t)tok * nb_k, k);
    }

    /* 2. Compute gate and up directly from quantized x_q and Q8_0 weights. */
    if (t == 1) {
        be->q8_0_matvec(wg, x_q, gate, m, k);
        be->q8_0_matvec(wu, x_q, up,   m, k);
    } else {
        be->q8_0_matmul(wg, x_q, gate, t, m, k, m);
        be->q8_0_matmul(wu, x_q, up,   t, m, k, m);
    }

    /* 3. Fused SiLU(gate) * up in-place into gate. */
    for (size_t i = 0; i < n_tm; ++i) {
        gate[i] = silu_f32(gate[i]) * up[i];
    }

    /* 4. Quantize intermediate (T, M) -> Q8_0 once. */
    for (int tok = 0; tok < t; ++tok) {
        be->quantize_row_q8_0(gate + (size_t)tok * m, h_q + (size_t)tok * nb_m, m);
    }

    /* 5. Compute down projection directly on Q8_0 weights. */
    if (t == 1) {
        be->q8_0_matvec(wd, h_q, out_f32, k, m);
    } else {
        be->q8_0_matmul(wd, h_q, out_f32, t, k, m, k);
    }

    if (x_q  != stack_xq)   free(x_q);
    if (h_q  != stack_hq)   free(h_q);
    if (gate != stack_gate) free(gate);
    if (up   != stack_up)   free(up);
}

void qwen4_deltanet_recurrence(const float *q, const float *k, const float *v,
                               const float *beta, const float *decay,
                               const float *s_in, float *s_out, float *out,
                               int t, int nk, int nv, int dk) {
    if (nv <= 0 || nk <= 0 || dk <= 0) return;
    const size_t head_elems = (size_t)dk * (size_t)dk;
    if (t <= 0) {
        if (s_out != s_in) {
            memcpy(s_out, s_in, (size_t)nv * head_elems * sizeof(float));
        }
        return;
    }

    const q4k_backend_t *be = get_backend();
    const int qk_stride = nk * dk;
    const int v_stride  = nv * dk;

#ifdef _OPENMP
    const int n_threads = qwen4_get_num_threads();
    const int use_omp = (nv > 1 && n_threads > 1 &&
                         (size_t)t * (size_t)nv * head_elems >= 32768u);
    #pragma omp parallel for schedule(static) num_threads(n_threads) if(use_omp)
#endif
    for (int h = 0; h < nv; ++h) {
        const int hk = h % nk;
        be->deltanet_head(
            q + (size_t)hk * dk,
            k + (size_t)hk * dk,
            v + (size_t)h * dk,
            beta + h,
            decay + h,
            s_in + (size_t)h * head_elems,
            s_out + (size_t)h * head_elems,
            out + (size_t)h * dk,
            t, dk, qk_stride, v_stride, nv);
    }
}
