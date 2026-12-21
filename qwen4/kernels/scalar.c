#include "common.h"

#include <math.h>

static void quantize_row_q8_k_scalar(const float *x, block_q8_K *y, int k) {
    const int nb = k / QK_K;
    for (int i = 0; i < nb; ++i) {
        const float *xb = x + (size_t)i * QK_K;
        float amax = 0.0f;
        for (int j = 0; j < QK_K; ++j) {
            float ax = fabsf(xb[j]);
            if (ax > amax) {
                amax = ax;
            }
        }
        if (amax == 0.0f) {
            y[i].d = 0.0f;
            memset(y[i].qs, 0, sizeof(y[i].qs));
            memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        const float iscale = 127.0f / amax;
        y[i].d = amax / 127.0f;

        for (int g = 0; g < 16; ++g) {
            int sum = 0;
            for (int l = 0; l < 16; ++l) {
                long v = lrintf(xb[16 * g + l] * iscale);
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                y[i].qs[16 * g + l] = (int8_t)v;
                sum += (int)v;
            }
            y[i].bsums[g] = (int16_t)sum;
        }
    }
}

static inline float vec_dot_q4_k_q8_k_scalar(const block_q4_K *w,
                                             const block_q8_K *x,
                                             int nb) {
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float dx = x[i].d;
        if (dx == 0.0f) {
            continue;
        }
        const float d    = fp16_to_fp32_scalar(w[i].d);
        const float dmin = fp16_to_fp32_scalar(w[i].dmin);

        uint8_t sc[8], mn[8];
        unpack_q4_k_scales(w[i].scales, sc, mn);

        int32_t sum_min = 0;
        for (int j = 0; j < 8; ++j) {
            sum_min += (int32_t)mn[j] *
                       ((int32_t)x[i].bsums[2 * j] + (int32_t)x[i].bsums[2 * j + 1]);
        }

        int32_t sum_pos = 0;
        const uint8_t *q4 = w[i].qs;
        const int8_t  *q8 = x[i].qs;
        for (int g = 0; g < 4; ++g) {
            int32_t d_lo = 0;
            int32_t d_hi = 0;
            const uint8_t *qg   = q4 + 32 * g;
            const int8_t  *x_lo = q8 + 64 * g;
            const int8_t  *x_hi = q8 + 64 * g + 32;
            for (int l = 0; l < 32; ++l) {
                uint8_t b = qg[l];
                d_lo += (int32_t)(b & 0x0Fu) * (int32_t)x_lo[l];
                d_hi += (int32_t)(b >> 4)    * (int32_t)x_hi[l];
            }
            sum_pos += (int32_t)sc[2 * g] * d_lo + (int32_t)sc[2 * g + 1] * d_hi;
        }

        sumf += (d * dx) * (float)sum_pos - (dmin * dx) * (float)sum_min;
    }
    return sumf;
}

static void q4_k_q8_k_matvec_scalar(const block_q4_K *w, const block_q8_K *x,
                                    float *y, int m, int k) {
    const int nb = k / QK_K;
    for (int row = 0; row < m; ++row) {
        y[row] = vec_dot_q4_k_q8_k_scalar(w + (size_t)row * nb, x, nb);
    }
}

static void q4_k_q8_k_matmul_scalar(const block_q4_K *w, const block_q8_K *x,
                                    float *y, int t, int m, int k, int ldy) {
    const int nb = k / QK_K;
    for (int tok = 0; tok < t; ++tok) {
        q4_k_q8_k_matvec_scalar(w, x + (size_t)tok * nb, y + (size_t)tok * ldy, m, k);
    }
}

static void quantize_row_q8_0_scalar(const float *x, block_q8_0_act *y, int k) {
    const int nb = k / QK8_0;
    for (int i = 0; i < nb; ++i) {
        const float *xb = x + (size_t)i * QK8_0;
        float amax = 0.0f;
        for (int j = 0; j < QK8_0; ++j) {
            float ax = fabsf(xb[j]);
            if (ax > amax) {
                amax = ax;
            }
        }
        if (amax == 0.0f) {
            y[i].d = 0.0f;
            memset(y[i].qs, 0, sizeof(y[i].qs));
            continue;
        }
        const float iscale = 127.0f / amax;
        y[i].d = amax / 127.0f;

        for (int j = 0; j < QK8_0; ++j) {
            long v = lrintf(xb[j] * iscale);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            y[i].qs[j] = (int8_t)v;
        }
    }
}

static inline float vec_dot_q8_0_scalar(const block_q8_0 *w,
                                        const block_q8_0_act *x,
                                        int nb) {
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float dx = x[i].d;
        if (dx == 0.0f) {
            continue;
        }
        const float dw = fp16_to_fp32_scalar(w[i].d);
        int32_t sumi = 0;
        const int8_t *wq = w[i].qs;
        const int8_t *xq = x[i].qs;
        for (int j = 0; j < QK8_0; ++j) {
            sumi += (int32_t)wq[j] * (int32_t)xq[j];
        }
        sumf += (dw * dx) * (float)sumi;
    }
    return sumf;
}

static void q8_0_matvec_scalar(const block_q8_0 *w, const block_q8_0_act *x,
                               float *y, int m, int k) {
    const int nb = k / QK8_0;
    for (int row = 0; row < m; ++row) {
        y[row] = vec_dot_q8_0_scalar(w + (size_t)row * nb, x, nb);
    }
}

static void q8_0_matmul_scalar(const block_q8_0 *w, const block_q8_0_act *x,
                               float *y, int t, int m, int k, int ldy) {
    const int nb = k / QK8_0;
    for (int tok = 0; tok < t; ++tok) {
        q8_0_matvec_scalar(w, x + (size_t)tok * nb, y + (size_t)tok * ldy, m, k);
    }
}

static void deltanet_head_scalar(
    const float *q_h, const float *k_h, const float *v_h,
    const float *beta_h, const float *decay_h,
    const float *s_in_h, float *s_out_h, float *out_h,
    int t, int dk, int qk_stride, int v_stride, int b_stride) {
    float stack_buf[512];
    float *delta = (dk <= 512) ? stack_buf : (float *)malloc((size_t)dk * sizeof(float));
    if (!delta) return;

    for (int step = 0; step < t; ++step) {
        const float *src = (step == 0) ? s_in_h : s_out_h;
        float       *dst = s_out_h;
        const float *qt  = q_h + (size_t)step * qk_stride;
        const float *kt  = k_h + (size_t)step * qk_stride;
        const float *vt  = v_h + (size_t)step * v_stride;
        float       *ot  = out_h + (size_t)step * v_stride;
        const float  d   = decay_h[(size_t)step * b_stride];
        const float  b   = beta_h[(size_t)step * b_stride];

        /* Pass 1: kv_mem = k_t^T @ src (read-only over S), then delta = (v_t - d*kv_mem) * beta */
        memset(delta, 0, (size_t)dk * sizeof(float));
        for (int i = 0; i < dk; ++i) {
            const float ki = kt[i];
            const float *row = src + (size_t)i * dk;
            for (int j = 0; j < dk; ++j) {
                delta[j] += ki * row[j];
            }
        }
        for (int j = 0; j < dk; ++j) {
            delta[j] = (vt[j] - d * delta[j]) * b;
        }

        /* Pass 2: S_new = d * src + k_t * delta^T, fused with out_t = q_t^T @ S_new */
        memset(ot, 0, (size_t)dk * sizeof(float));
        for (int i = 0; i < dk; ++i) {
            const float ki = kt[i];
            const float qi = qt[i];
            const float *srow = src + (size_t)i * dk;
            float       *drow = dst + (size_t)i * dk;
            for (int j = 0; j < dk; ++j) {
                const float s_new = d * srow[j] + ki * delta[j];
                drow[j] = s_new;
                ot[j] += qi * s_new;
            }
        }
    }

    if (delta != stack_buf) free(delta);
}

const q4k_backend_t q4k_backend_scalar = {
    .name              = "scalar",
    .quantize_row_q8_k = quantize_row_q8_k_scalar,
    .matvec            = q4_k_q8_k_matvec_scalar,
    .matmul            = q4_k_q8_k_matmul_scalar,
    .quantize_row_q8_0 = quantize_row_q8_0_scalar,
    .q8_0_matvec       = q8_0_matvec_scalar,
    .q8_0_matmul       = q8_0_matmul_scalar,
    .deltanet_head     = deltanet_head_scalar,
};
