#include "common.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

void qwen4_quantize_row_q8_k(const float *x, block_q8_K *y, int k) {
    get_backend()->quantize_row_q8_k(x, y, k);
}

void qwen4_q4_k_q8_k_matmul(const void *w_q4k, const block_q8_K *x_q8k,
                            float *y_f32, int t, int m, int k) {
    const q4k_backend_t *be = get_backend();
    if (t == 1) {
        be->matvec((const block_q4_K *)w_q4k, x_q8k, y_f32, m, k);
    } else {
        be->matmul((const block_q4_K *)w_q4k, x_q8k, y_f32, t, m, k);
    }
}

void qwen4_q4_k_matmul_f32(const void *w_q4k, const float *x_f32,
                           float *y_f32, int t, int m, int k) {
    if (t <= 0 || m <= 0 || k <= 0) return;
    const q4k_backend_t *be = get_backend();
    const int nb_k = k / QK_K;

    block_q8_K stack_xq[16];
    block_q8_K *x_q = ((size_t)t * (size_t)nb_k <= 16)
                          ? stack_xq
                          : (block_q8_K *)malloc((size_t)t * (size_t)nb_k * sizeof(block_q8_K));
    if (!x_q) return;

    for (int tok = 0; tok < t; ++tok) {
        be->quantize_row_q8_k(x_f32 + (size_t)tok * k, x_q + (size_t)tok * nb_k, k);
    }

    if (t == 1) {
        be->matvec((const block_q4_K *)w_q4k, x_q, y_f32, m, k);
    } else {
        be->matmul((const block_q4_K *)w_q4k, x_q, y_f32, t, m, k);
    }

    if (x_q != stack_xq) {
        free(x_q);
    }
}

void qwen4_swiglu_q4_k(const float *x_f32,
                       const void *w_gate, const void *w_up, const void *w_down,
                       float *out_f32, int t, int m, int k) {
    if (t <= 0 || m <= 0 || k <= 0) return;
    const q4k_backend_t *be = get_backend();
    const int nb_k = k / QK_K;
    const int nb_m = m / QK_K;

    /* Fast stack path for decode (T=1, K<=4096, M<=2048): zero heap allocations. */
    block_q8_K stack_xq[16];
    block_q8_K stack_hq[8];
    float      stack_gate[2048];
    float      stack_up[2048];

    const size_t n_xq = (size_t)t * (size_t)nb_k;
    const size_t n_hq = (size_t)t * (size_t)nb_m;
    const size_t n_tm = (size_t)t * (size_t)m;

    block_q8_K *x_q  = (n_xq <= 16)   ? stack_xq   : (block_q8_K *)malloc(n_xq * sizeof(block_q8_K));
    block_q8_K *h_q  = (n_hq <= 8)    ? stack_hq   : (block_q8_K *)malloc(n_hq * sizeof(block_q8_K));
    float      *gate = (n_tm <= 2048) ? stack_gate : (float *)malloc(n_tm * sizeof(float));
    float      *up   = (n_tm <= 2048) ? stack_up   : (float *)malloc(n_tm * sizeof(float));

    if (!x_q || !h_q || !gate || !up) {
        if (x_q  && x_q  != stack_xq)   free(x_q);
        if (h_q  && h_q  != stack_hq)   free(h_q);
        if (gate && gate != stack_gate) free(gate);
        if (up   && up   != stack_up)   free(up);
        return;
    }

    /* 1. Quantize x (T, K) -> Q8_K once. */
    for (int tok = 0; tok < t; ++tok) {
        be->quantize_row_q8_k(x_f32 + (size_t)tok * k, x_q + (size_t)tok * nb_k, k);
    }

    /* 2. Compute gate and up directly from quantized x_q and Q4_K weights. */
    if (t == 1) {
        be->matvec((const block_q4_K *)w_gate, x_q, gate, m, k);
        be->matvec((const block_q4_K *)w_up,   x_q, up,   m, k);
    } else {
        be->matmul((const block_q4_K *)w_gate, x_q, gate, t, m, k);
        be->matmul((const block_q4_K *)w_up,   x_q, up,   t, m, k);
    }

    /* 3. Fused SiLU(gate) * up in-place into gate. */
    for (size_t i = 0; i < n_tm; ++i) {
        gate[i] = silu_f32(gate[i]) * up[i];
    }

    /* 4. Quantize intermediate (T, M) -> Q8_K once. */
    for (int tok = 0; tok < t; ++tok) {
        be->quantize_row_q8_k(gate + (size_t)tok * m, h_q + (size_t)tok * nb_m, m);
    }

    /* 5. Compute down projection directly on Q4_K weights. */
    if (t == 1) {
        be->matvec((const block_q4_K *)w_down, h_q, out_f32, k, m);
    } else {
        be->matmul((const block_q4_K *)w_down, h_q, out_f32, t, k, m);
    }

    if (x_q  != stack_xq)   free(x_q);
    if (h_q  != stack_hq)   free(h_q);
    if (gate != stack_gate) free(gate);
    if (up   != stack_up)   free(up);
}

void qwen4_quantize_row_q8_0(const float *x, block_q8_0_act *y, int k) {
    get_backend()->quantize_row_q8_0(x, y, k);
}

void qwen4_q8_0_q8_0_matmul(const void *w_q8_0, const block_q8_0_act *x_q8_0,
                            float *y_f32, int t, int m, int k) {
    const q4k_backend_t *be = get_backend();
    if (t == 1) {
        be->q8_0_matvec((const block_q8_0 *)w_q8_0, x_q8_0, y_f32, m, k);
    } else {
        be->q8_0_matmul((const block_q8_0 *)w_q8_0, x_q8_0, y_f32, t, m, k);
    }
}

void qwen4_q8_0_matmul_f32(const void *w_q8_0, const float *x_f32,
                           float *y_f32, int t, int m, int k) {
    if (t <= 0 || m <= 0 || k <= 0) return;
    const q4k_backend_t *be = get_backend();
    const int nb_k = k / QK8_0;

    /* Zero heap allocations on decode (T=1, K<=8192 -> <=256 blocks = 9 KB). */
    block_q8_0_act stack_xq[256];
    const size_t n_xq = (size_t)t * (size_t)nb_k;
    block_q8_0_act *x_q = (n_xq <= 256)
                              ? stack_xq
                              : (block_q8_0_act *)malloc(n_xq * sizeof(block_q8_0_act));
    if (!x_q) return;

    for (int tok = 0; tok < t; ++tok) {
        be->quantize_row_q8_0(x_f32 + (size_t)tok * k, x_q + (size_t)tok * nb_k, k);
    }

    if (t == 1) {
        be->q8_0_matvec((const block_q8_0 *)w_q8_0, x_q, y_f32, m, k);
    } else {
        be->q8_0_matmul((const block_q8_0 *)w_q8_0, x_q, y_f32, t, m, k);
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

    /* 1. Quantize x (T, K) -> Q8_0 once. */
    for (int tok = 0; tok < t; ++tok) {
        be->quantize_row_q8_0(x_f32 + (size_t)tok * k, x_q + (size_t)tok * nb_k, k);
    }

    /* 2. Compute gate and up directly from quantized x_q and Q8_0 weights. */
    if (t == 1) {
        be->q8_0_matvec((const block_q8_0 *)w_gate, x_q, gate, m, k);
        be->q8_0_matvec((const block_q8_0 *)w_up,   x_q, up,   m, k);
    } else {
        be->q8_0_matmul((const block_q8_0 *)w_gate, x_q, gate, t, m, k);
        be->q8_0_matmul((const block_q8_0 *)w_up,   x_q, up,   t, m, k);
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
        be->q8_0_matvec((const block_q8_0 *)w_down, h_q, out_f32, k, m);
    } else {
        be->q8_0_matmul((const block_q8_0 *)w_down, h_q, out_f32, t, k, m);
    }

    if (x_q  != stack_xq)   free(x_q);
    if (h_q  != stack_hq)   free(h_q);
    if (gate != stack_gate) free(gate);
    if (up   != stack_up)   free(up);
}
