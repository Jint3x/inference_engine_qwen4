#ifndef QWEN4_KERNELS_COMMON_H
#define QWEN4_KERNELS_COMMON_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define QK_K 256
#define K_SCALE_SIZE 12
#define QK8_0 32

/* Exact GGUF / ggml Q4_K block layout (144 bytes per 256 weights). */
typedef struct {
    uint16_t d;                    /* fp16 super-block scale */
    uint16_t dmin;                 /* fp16 super-block min scale */
    uint8_t  scales[K_SCALE_SIZE]; /* packed 6-bit scales (8) and mins (8) */
    uint8_t  qs[QK_K / 2];         /* 128 bytes of 4-bit unsigned quants [0..15] */
} block_q4_K;

_Static_assert(sizeof(block_q4_K) == 144, "block_q4_K must be 144 bytes");

/* Quantized activation block (292 bytes per 256 floats), matching ggml block_q8_K. */
typedef struct {
    float   d;                     /* super-block scale: x_i ~= d * qs[i] */
    int8_t  qs[QK_K];              /* 256 signed int8 activations in [-127, 127] */
    int16_t bsums[QK_K / 16];      /* 16 sums of 16 consecutive qs values */
} block_q8_K;

_Static_assert(sizeof(block_q8_K) == 292, "block_q8_K must be 292 bytes");

/* Exact GGUF / ggml Q8_0 block layout (34 bytes per 32 weights). */
typedef struct {
    uint16_t d;                    /* fp16 block scale */
    int8_t   qs[QK8_0];            /* 32 signed int8 quants in [-128, 127] */
} block_q8_0;

_Static_assert(sizeof(block_q8_0) == 34, "block_q8_0 must be 34 bytes");

/* Float32-scaled Q8_0 activation block (36 bytes per 32 floats).
 * Keeps an fp32 scale to avoid fp16 rounding loss on activations while
 * performing exact int8 x int8 dot products against block_q8_0 weights. */
typedef struct {
    float  d;                      /* block scale: x_i ~= d * qs[i] */
    int8_t qs[QK8_0];              /* 32 signed int8 activations in [-127, 127] */
} block_q8_0_act;

_Static_assert(sizeof(block_q8_0_act) == 36, "block_q8_0_act must be 36 bytes");

/* Portable exact IEEE-754 binary16 -> binary32 conversion. */
static inline float fp16_to_fp32_scalar(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int32_t e = 127 - 14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                e--;
            }
            mant &= 0x03FFu;
            bits = sign | ((uint32_t)e << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }

    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

/* Unpack 8 x 6-bit scales and 8 x 6-bit mins from the 12-byte Q4_K scales field. */
static inline void unpack_q4_k_scales(const uint8_t scales[K_SCALE_SIZE],
                                      uint8_t sc[8], uint8_t mn[8]) {
    uint32_t u0, u1, u2;
    memcpy(&u0, scales + 0, 4);
    memcpy(&u1, scales + 4, 4);
    memcpy(&u2, scales + 8, 4);

    uint32_t sc03 = u0 & 0x3F3F3F3Fu;
    uint32_t mn03 = u1 & 0x3F3F3F3Fu;
    uint32_t sc47 = (u2 & 0x0F0F0F0Fu) | ((u0 >> 2) & 0x30303030u);
    uint32_t mn47 = ((u2 >> 4) & 0x0F0F0F0Fu) | ((u1 >> 2) & 0x30303030u);

    memcpy(sc + 0, &sc03, 4);
    memcpy(sc + 4, &sc47, 4);
    memcpy(mn + 0, &mn03, 4);
    memcpy(mn + 4, &mn47, 4);
}

/* Overflow-safe SiLU: x * sigmoid(x), matching qwen4/layers.py. */
static inline float silu_f32(float x) {
    if (x >= 0.0f) {
        return x / (1.0f + expf(-x));
    }
    float ex = expf(x);
    return x * (ex / (1.0f + ex));
}

/* Backend function table so new architectures (AVX2, NEON, AMX, ...) plug in cleanly. */
typedef void (*quantize_row_q8_k_fn)(const float *x, block_q8_K *y, int k);
typedef void (*q4_k_q8_k_matvec_fn)(const block_q4_K *w, const block_q8_K *x,
                                    float *y, int m, int k);
typedef void (*q4_k_q8_k_matmul_fn)(const block_q4_K *w, const block_q8_K *x,
                                    float *y, int t, int m, int k, int ldy);

typedef void (*quantize_row_q8_0_fn)(const float *x, block_q8_0_act *y, int k);
typedef void (*q8_0_matvec_fn)(const block_q8_0 *w, const block_q8_0_act *x,
                               float *y, int m, int k);
typedef void (*q8_0_matmul_fn)(const block_q8_0 *w, const block_q8_0_act *x,
                               float *y, int t, int m, int k, int ldy);

typedef void (*deltanet_head_fn)(
    const float *q_h,
    const float *k_h,
    const float *v_h,
    const float *beta_h,
    const float *decay_h,
    const float *s_in_h,
    float       *s_out_h,
    float       *out_h,
    int t, int dk, int qk_stride, int v_stride, int b_stride);

typedef struct {
    const char          *name;
    quantize_row_q8_k_fn quantize_row_q8_k;
    q4_k_q8_k_matvec_fn  matvec;
    q4_k_q8_k_matmul_fn  matmul;
    quantize_row_q8_0_fn quantize_row_q8_0;
    q8_0_matvec_fn       q8_0_matvec;
    q8_0_matmul_fn       q8_0_matmul;
    deltanet_head_fn     deltanet_head;
} q4k_backend_t;

/* Always-available portable scalar backend. */
extern const q4k_backend_t q4k_backend_scalar;

/* x86_64 SIMD backends (compiled per translation unit with target-specific flags). */
#if defined(__x86_64__) || defined(_M_X64)
extern const q4k_backend_t q4k_backend_avx2;
extern const q4k_backend_t q4k_backend_avx512;
extern const q4k_backend_t q4k_backend_avx512_vnni;

void qwen4_deltanet_head_avx512(
    const float *q_h, const float *k_h, const float *v_h,
    const float *beta_h, const float *decay_h,
    const float *s_in_h, float *s_out_h, float *out_h,
    int t, int dk, int qk_stride, int v_stride, int b_stride);
#endif

/* Public C API exported by dispatch.c */
const char *qwen4_active_isa(void);
const char *qwen4_available_isas(void);
const char *qwen4_compiled_isas(void);
int         qwen4_set_isa(const char *name);

int qwen4_has_openmp(void);
int qwen4_get_num_threads(void);
int qwen4_set_num_threads(int n);

void qwen4_quantize_row_q8_k(const float *x, block_q8_K *y, int k);
void qwen4_q4_k_q8_k_matmul(const void *w_q4k, const block_q8_K *x_q8k,
                            float *y_f32, int t, int m, int k);
void qwen4_q4_k_matmul_f32(const void *w_q4k, const float *x_f32,
                           float *y_f32, int t, int m, int k);
void qwen4_swiglu_q4_k(const float *x_f32,
                       const void *w_gate, const void *w_up, const void *w_down,
                       float *out_f32, int t, int m, int k);
void qwen4_moe_swiglu_q4_k(const float *x_f32,
                           int n_experts,
                           const void *const *w_gate,
                           const void *const *w_up,
                           const void *const *w_down,
                           const int32_t *exp_offsets,
                           const int32_t *tok_ids,
                           const float *tok_weights,
                           float *out_f32,
                           int t, int m, int k);

void qwen4_quantize_row_q8_0(const float *x, block_q8_0_act *y, int k);
void qwen4_q8_0_q8_0_matmul(const void *w_q8_0, const block_q8_0_act *x_q8_0,
                            float *y_f32, int t, int m, int k);
void qwen4_q8_0_matmul_f32(const void *w_q8_0, const float *x_f32,
                           float *y_f32, int t, int m, int k);
void qwen4_swiglu_q8_0(const float *x_f32,
                       const void *w_gate, const void *w_up, const void *w_down,
                       float *out_f32, int t, int m, int k);

void qwen4_deltanet_recurrence(const float *q, const float *k, const float *v,
                               const float *beta, const float *decay,
                               const float *s_in, float *s_out, float *out,
                               int t, int nk, int nv, int dk);

#endif /* QWEN4_KERNELS_COMMON_H */
