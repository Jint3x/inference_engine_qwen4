#include "common.h"

#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>

static void quantize_row_q8_k_avx512(const float *x, block_q8_K *y, int k) {
    const int nb = k / QK_K;
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512i v_min = _mm512_set1_epi32(-127);
    const __m512i v_max = _mm512_set1_epi32(127);

    for (int i = 0; i < nb; ++i) {
        const float *xb = x + (size_t)i * QK_K;
        __m512 vmax0 = _mm512_setzero_ps();
        __m512 vmax1 = _mm512_setzero_ps();
        for (int j = 0; j < QK_K; j += 32) {
            __m512 a0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(xb + j)), abs_mask));
            __m512 a1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(xb + j + 16)), abs_mask));
            vmax0 = _mm512_max_ps(vmax0, a0);
            vmax1 = _mm512_max_ps(vmax1, a1);
        }
        const float amax = _mm512_reduce_max_ps(_mm512_max_ps(vmax0, vmax1));
        if (amax == 0.0f) {
            y[i].d = 0.0f;
            memset(y[i].qs, 0, sizeof(y[i].qs));
            memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        const float iscale = 127.0f / amax;
        y[i].d = amax / 127.0f;
        const __m512 viscale = _mm512_set1_ps(iscale);

        for (int g = 0; g < 16; ++g) {
            __m512 vx = _mm512_mul_ps(_mm512_loadu_ps(xb + 16 * g), viscale);
            __m512i vq = _mm512_cvtps_epi32(vx);
            vq = _mm512_min_epi32(_mm512_max_epi32(vq, v_min), v_max);
            y[i].bsums[g] = (int16_t)_mm512_reduce_add_epi32(vq);
            __m128i q8 = _mm512_cvtepi32_epi8(vq);
            _mm_storeu_si128((__m128i *)(y[i].qs + 16 * g), q8);
        }
    }
}

/* AVX-512 BW dot product using vpmaddubsw (u8 * i8 -> i16, no saturation since
 * q in [0..15] and x in [-127..127] gives |pair sum| <= 3810) followed by
 * vpmaddwd with the 6-bit sub-block scale sc in [0..63] -> exact int32. */
static inline float dot_block_q4_k_q8_k_avx512(const block_q4_K *w,
                                               const __m512i x01, const __m512i x23,
                                               const __m512i x45, const __m512i x67,
                                               const __m128i bsums32,
                                               const float dx) {
    const __m512i m0f = _mm512_set1_epi8(0x0F);

    uint8_t sc[8], mn[8];
    unpack_q4_k_scales(w->scales, sc, mn);

    __m128i vmn   = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)mn));
    __m128i mprod = _mm_madd_epi16(vmn, bsums32);
    mprod = _mm_add_epi32(mprod, _mm_srli_si128(mprod, 8));
    mprod = _mm_add_epi32(mprod, _mm_srli_si128(mprod, 4));
    const int32_t sum_min = _mm_cvtsi128_si32(mprod);

    const __m512i q01 = _mm512_loadu_si512((const __m512i *)(w->qs));
    const __m512i q23 = _mm512_loadu_si512((const __m512i *)(w->qs + 64));

    const __m512i ql02 = _mm512_and_si512(q01, m0f);
    const __m512i qh13 = _mm512_and_si512(_mm512_srli_epi16(q01, 4), m0f);
    const __m512i q_sb01 = _mm512_shuffle_i64x2(ql02, qh13, 0x44);
    const __m512i q_sb23 = _mm512_shuffle_i64x2(ql02, qh13, 0xEE);

    const __m512i ql46 = _mm512_and_si512(q23, m0f);
    const __m512i qh57 = _mm512_and_si512(_mm512_srli_epi16(q23, 4), m0f);
    const __m512i q_sb45 = _mm512_shuffle_i64x2(ql46, qh57, 0x44);
    const __m512i q_sb67 = _mm512_shuffle_i64x2(ql46, qh57, 0xEE);

    const __m512i p01 = _mm512_maddubs_epi16(q_sb01, x01);
    const __m512i p23 = _mm512_maddubs_epi16(q_sb23, x23);
    const __m512i p45 = _mm512_maddubs_epi16(q_sb45, x45);
    const __m512i p67 = _mm512_maddubs_epi16(q_sb67, x67);

    const __m512i sc01 = _mm512_mask_set1_epi16(_mm512_set1_epi16(sc[0]), 0xFFFF0000u, sc[1]);
    const __m512i sc23 = _mm512_mask_set1_epi16(_mm512_set1_epi16(sc[2]), 0xFFFF0000u, sc[3]);
    const __m512i sc45 = _mm512_mask_set1_epi16(_mm512_set1_epi16(sc[4]), 0xFFFF0000u, sc[5]);
    const __m512i sc67 = _mm512_mask_set1_epi16(_mm512_set1_epi16(sc[6]), 0xFFFF0000u, sc[7]);

    __m512i acc = _mm512_madd_epi16(p01, sc01);
    acc = _mm512_add_epi32(acc, _mm512_madd_epi16(p23, sc23));
    acc = _mm512_add_epi32(acc, _mm512_madd_epi16(p45, sc45));
    acc = _mm512_add_epi32(acc, _mm512_madd_epi16(p67, sc67));

    const int32_t sum_pos = _mm512_reduce_add_epi32(acc);
    const float d    = _cvtsh_ss(w->d);
    const float dmin = _cvtsh_ss(w->dmin);
    return (d * dx) * (float)sum_pos - (dmin * dx) * (float)sum_min;
}

static void q4_k_q8_k_matvec_avx512(const block_q4_K *w, const block_q8_K *x,
                                    float *y, int m, int k) {
    const int nb = k / QK_K;
    int row = 0;

    for (; row + 3 < m; row += 4) {
        const block_q4_K *w0 = w + (size_t)(row + 0) * nb;
        const block_q4_K *w1 = w + (size_t)(row + 1) * nb;
        const block_q4_K *w2 = w + (size_t)(row + 2) * nb;
        const block_q4_K *w3 = w + (size_t)(row + 3) * nb;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

        for (int b = 0; b < nb; ++b) {
            const float dx = x[b].d;
            if (dx == 0.0f) continue;

            const __m128i b_lo = _mm_loadu_si128((const __m128i *)(x[b].bsums));
            const __m128i b_hi = _mm_loadu_si128((const __m128i *)(x[b].bsums + 8));
            const __m128i bsums32 = _mm_hadd_epi16(b_lo, b_hi);

            const int8_t *q8 = x[b].qs;
            const __m512i x01 = _mm512_loadu_si512((const __m512i *)(q8 + 0));
            const __m512i x23 = _mm512_loadu_si512((const __m512i *)(q8 + 64));
            const __m512i x45 = _mm512_loadu_si512((const __m512i *)(q8 + 128));
            const __m512i x67 = _mm512_loadu_si512((const __m512i *)(q8 + 192));

            s0 += dot_block_q4_k_q8_k_avx512(w0 + b, x01, x23, x45, x67, bsums32, dx);
            s1 += dot_block_q4_k_q8_k_avx512(w1 + b, x01, x23, x45, x67, bsums32, dx);
            s2 += dot_block_q4_k_q8_k_avx512(w2 + b, x01, x23, x45, x67, bsums32, dx);
            s3 += dot_block_q4_k_q8_k_avx512(w3 + b, x01, x23, x45, x67, bsums32, dx);
        }

        y[row + 0] = s0;
        y[row + 1] = s1;
        y[row + 2] = s2;
        y[row + 3] = s3;
    }

    for (; row < m; ++row) {
        const block_q4_K *wr = w + (size_t)row * nb;
        float s = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const float dx = x[b].d;
            if (dx == 0.0f) continue;

            const __m128i b_lo = _mm_loadu_si128((const __m128i *)(x[b].bsums));
            const __m128i b_hi = _mm_loadu_si128((const __m128i *)(x[b].bsums + 8));
            const __m128i bsums32 = _mm_hadd_epi16(b_lo, b_hi);

            const int8_t *q8 = x[b].qs;
            const __m512i x01 = _mm512_loadu_si512((const __m512i *)(q8 + 0));
            const __m512i x23 = _mm512_loadu_si512((const __m512i *)(q8 + 64));
            const __m512i x45 = _mm512_loadu_si512((const __m512i *)(q8 + 128));
            const __m512i x67 = _mm512_loadu_si512((const __m512i *)(q8 + 192));

            s += dot_block_q4_k_q8_k_avx512(wr + b, x01, x23, x45, x67, bsums32, dx);
        }
        y[row] = s;
    }
}

static void q4_k_q8_k_matmul_avx512(const block_q4_K *w, const block_q8_K *x,
                                    float *y, int t, int m, int k, int ldy) {
    const int nb = k / QK_K;
    for (int tok = 0; tok < t; ++tok) {
        q4_k_q8_k_matvec_avx512(w, x + (size_t)tok * nb, y + (size_t)tok * ldy, m, k);
    }
}

static void quantize_row_q8_0_avx512(const float *x, block_q8_0_act *y, int k) {
    const int nb = k / QK8_0;
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512i v_min = _mm512_set1_epi32(-127);
    const __m512i v_max = _mm512_set1_epi32(127);

    for (int i = 0; i < nb; ++i) {
        const float *xb = x + (size_t)i * QK8_0;
        __m512 v0 = _mm512_loadu_ps(xb + 0);
        __m512 v1 = _mm512_loadu_ps(xb + 16);
        __m512 a0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v0), abs_mask));
        __m512 a1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v1), abs_mask));
        const float amax = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));
        if (amax == 0.0f) {
            y[i].d = 0.0f;
            memset(y[i].qs, 0, sizeof(y[i].qs));
            continue;
        }
        const float iscale = 127.0f / amax;
        y[i].d = amax / 127.0f;
        const __m512 viscale = _mm512_set1_ps(iscale);

        __m512i q0 = _mm512_cvtps_epi32(_mm512_mul_ps(v0, viscale));
        __m512i q1 = _mm512_cvtps_epi32(_mm512_mul_ps(v1, viscale));
        q0 = _mm512_min_epi32(_mm512_max_epi32(q0, v_min), v_max);
        q1 = _mm512_min_epi32(_mm512_max_epi32(q1, v_min), v_max);

        _mm_storeu_si128((__m128i *)(y[i].qs + 0),  _mm512_cvtepi32_epi8(q0));
        _mm_storeu_si128((__m128i *)(y[i].qs + 16), _mm512_cvtepi32_epi8(q1));
    }
}

static inline float hsum_ps_256_512(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

/* Each Q8_0 block is 32 bytes (256 bits) with its own fp16 scale. On AVX-512 BW/VL
 * without VNNI, 256-bit vpabsb + vpsignb + vpmaddubsw + vpmaddwd avoids vinserti64x4,
 * mask-negate port contention, and 512-bit frequency throttling while using all 32 YMM
 * registers (8-row unrolling with zero spills). Exact even when w == -128. */
static inline __m256 acc_block_q8_0_512(__m256 acc, const block_q8_0 *w,
                                        const __m256i xq, const float dx,
                                        const __m256i ones) {
    const __m256i wq  = _mm256_loadu_si256((const __m256i *)w->qs);
    const __m256i aw  = _mm256_abs_epi8(wq);
    const __m256i sx  = _mm256_sign_epi8(xq, wq);
    const __m256i p16 = _mm256_maddubs_epi16(aw, sx);
    const __m256i p32 = _mm256_madd_epi16(p16, ones);
    const __m256  sc  = _mm256_set1_ps(_cvtsh_ss(w->d) * dx);
    return _mm256_fmadd_ps(sc, _mm256_cvtepi32_ps(p32), acc);
}

static inline float vec_dot_q8_0_avx512(const block_q8_0 *w, const block_q8_0_act *x, int nb) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const float dx = x[b].d;
        if (dx == 0.0f) continue;
        const __m256i xq = _mm256_loadu_si256((const __m256i *)x[b].qs);
        acc = acc_block_q8_0_512(acc, w + b, xq, dx, ones);
    }
    return hsum_ps_256_512(acc);
}

static void q8_0_matvec_avx512(const block_q8_0 *w, const block_q8_0_act *x,
                               float *y, int m, int k) {
    const int nb = k / QK8_0;
    const __m256i ones = _mm256_set1_epi16(1);
    int row = 0;

    for (; row + 7 < m; row += 8) {
        const block_q8_0 *w0 = w + (size_t)(row + 0) * nb;
        const block_q8_0 *w1 = w + (size_t)(row + 1) * nb;
        const block_q8_0 *w2 = w + (size_t)(row + 2) * nb;
        const block_q8_0 *w3 = w + (size_t)(row + 3) * nb;
        const block_q8_0 *w4 = w + (size_t)(row + 4) * nb;
        const block_q8_0 *w5 = w + (size_t)(row + 5) * nb;
        const block_q8_0 *w6 = w + (size_t)(row + 6) * nb;
        const block_q8_0 *w7 = w + (size_t)(row + 7) * nb;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        __m256 acc4 = _mm256_setzero_ps(), acc5 = _mm256_setzero_ps();
        __m256 acc6 = _mm256_setzero_ps(), acc7 = _mm256_setzero_ps();

        for (int b = 0; b < nb; ++b) {
            const float dx = x[b].d;
            if (dx == 0.0f) continue;
            const __m256i xq = _mm256_loadu_si256((const __m256i *)x[b].qs);
            acc0 = acc_block_q8_0_512(acc0, w0 + b, xq, dx, ones);
            acc1 = acc_block_q8_0_512(acc1, w1 + b, xq, dx, ones);
            acc2 = acc_block_q8_0_512(acc2, w2 + b, xq, dx, ones);
            acc3 = acc_block_q8_0_512(acc3, w3 + b, xq, dx, ones);
            acc4 = acc_block_q8_0_512(acc4, w4 + b, xq, dx, ones);
            acc5 = acc_block_q8_0_512(acc5, w5 + b, xq, dx, ones);
            acc6 = acc_block_q8_0_512(acc6, w6 + b, xq, dx, ones);
            acc7 = acc_block_q8_0_512(acc7, w7 + b, xq, dx, ones);
        }

        y[row + 0] = hsum_ps_256_512(acc0);
        y[row + 1] = hsum_ps_256_512(acc1);
        y[row + 2] = hsum_ps_256_512(acc2);
        y[row + 3] = hsum_ps_256_512(acc3);
        y[row + 4] = hsum_ps_256_512(acc4);
        y[row + 5] = hsum_ps_256_512(acc5);
        y[row + 6] = hsum_ps_256_512(acc6);
        y[row + 7] = hsum_ps_256_512(acc7);
    }

    for (; row < m; ++row) {
        y[row] = vec_dot_q8_0_avx512(w + (size_t)row * nb, x, nb);
    }
}

static void q8_0_matmul_avx512(const block_q8_0 *w, const block_q8_0_act *x,
                               float *y, int t, int m, int k, int ldy) {
    const int nb = k / QK8_0;
    const __m256i ones = _mm256_set1_epi16(1);

    for (int tok0 = 0; tok0 < t; tok0 += 64) {
        const int tok_end = (tok0 + 64 < t) ? (tok0 + 64) : t;
        for (int row = 0; row < m; ++row) {
            const block_q8_0 *wr = w + (size_t)row * nb;
            int tok = tok0;
            for (; tok + 3 < tok_end; tok += 4) {
                const block_q8_0_act *x0 = x + (size_t)(tok + 0) * nb;
                const block_q8_0_act *x1 = x + (size_t)(tok + 1) * nb;
                const block_q8_0_act *x2 = x + (size_t)(tok + 2) * nb;
                const block_q8_0_act *x3 = x + (size_t)(tok + 3) * nb;
                __m256 acc0 = _mm256_setzero_ps();
                __m256 acc1 = _mm256_setzero_ps();
                __m256 acc2 = _mm256_setzero_ps();
                __m256 acc3 = _mm256_setzero_ps();

                for (int b = 0; b < nb; ++b) {
                    const float d0 = x0[b].d, d1 = x1[b].d, d2 = x2[b].d, d3 = x3[b].d;
                    if (d0 == 0.0f && d1 == 0.0f && d2 == 0.0f && d3 == 0.0f) continue;

                    const __m256i wq = _mm256_loadu_si256((const __m256i *)wr[b].qs);
                    const __m256i aw = _mm256_abs_epi8(wq);
                    const float dw = _cvtsh_ss(wr[b].d);

                    if (d0 != 0.0f) {
                        __m256i sx = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)x0[b].qs), wq);
                        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones);
                        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(dw * d0), _mm256_cvtepi32_ps(p32), acc0);
                    }
                    if (d1 != 0.0f) {
                        __m256i sx = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)x1[b].qs), wq);
                        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones);
                        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(dw * d1), _mm256_cvtepi32_ps(p32), acc1);
                    }
                    if (d2 != 0.0f) {
                        __m256i sx = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)x2[b].qs), wq);
                        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones);
                        acc2 = _mm256_fmadd_ps(_mm256_set1_ps(dw * d2), _mm256_cvtepi32_ps(p32), acc2);
                    }
                    if (d3 != 0.0f) {
                        __m256i sx = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)x3[b].qs), wq);
                        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones);
                        acc3 = _mm256_fmadd_ps(_mm256_set1_ps(dw * d3), _mm256_cvtepi32_ps(p32), acc3);
                    }
                }

                y[(size_t)(tok + 0) * ldy + row] = hsum_ps_256_512(acc0);
                y[(size_t)(tok + 1) * ldy + row] = hsum_ps_256_512(acc1);
                y[(size_t)(tok + 2) * ldy + row] = hsum_ps_256_512(acc2);
                y[(size_t)(tok + 3) * ldy + row] = hsum_ps_256_512(acc3);
            }
            for (; tok < tok_end; ++tok) {
                y[(size_t)tok * ldy + row] = vec_dot_q8_0_avx512(wr, x + (size_t)tok * nb, nb);
            }
        }
    }
}

void qwen4_deltanet_head_avx512(
    const float *q_h, const float *k_h, const float *v_h,
    const float *beta_h, const float *decay_h,
    const float *s_in_h, float *s_out_h, float *out_h,
    int t, int dk, int qk_stride, int v_stride, int b_stride) {
    if (dk == 128) {
        /* Qwen4 exact head_dim=128 fast path:
         * All 8 __m512 accumulators (8 * 16 = 128 floats) for kv_mem, delta,
         * and out_t stay 100% resident in ZMM registers across the entire i=0..127 loop. */
        for (int step = 0; step < t; ++step) {
            const float *src = (step == 0) ? s_in_h : s_out_h;
            float       *dst = s_out_h;
            const float *qt  = q_h + (size_t)step * qk_stride;
            const float *kt  = k_h + (size_t)step * qk_stride;
            const float *vt  = v_h + (size_t)step * v_stride;
            float       *ot  = out_h + (size_t)step * v_stride;
            const __m512 vd  = _mm512_set1_ps(decay_h[(size_t)step * b_stride]);
            const __m512 vb  = _mm512_set1_ps(beta_h[(size_t)step * b_stride]);

            /* Pass 1: kv_mem[0..127] = k_t^T @ src (read-only over 64 KB state) */
            __m512 kv0 = _mm512_setzero_ps(), kv1 = _mm512_setzero_ps();
            __m512 kv2 = _mm512_setzero_ps(), kv3 = _mm512_setzero_ps();
            __m512 kv4 = _mm512_setzero_ps(), kv5 = _mm512_setzero_ps();
            __m512 kv6 = _mm512_setzero_ps(), kv7 = _mm512_setzero_ps();

            for (int i = 0; i < 128; ++i) {
                const __m512 vki = _mm512_set1_ps(kt[i]);
                const float *row = src + (size_t)i * 128;
                kv0 = _mm512_fmadd_ps(vki, _mm512_loadu_ps(row +   0), kv0);
                kv1 = _mm512_fmadd_ps(vki, _mm512_loadu_ps(row +  16), kv1);
                kv2 = _mm512_fmadd_ps(vki, _mm512_loadu_ps(row +  32), kv2);
                kv3 = _mm512_fmadd_ps(vki, _mm512_loadu_ps(row +  48), kv3);
                kv4 = _mm512_fmadd_ps(vki, _mm512_loadu_ps(row +  64), kv4);
                kv5 = _mm512_fmadd_ps(vki, _mm512_loadu_ps(row +  80), kv5);
                kv6 = _mm512_fmadd_ps(vki, _mm512_loadu_ps(row +  96), kv6);
                kv7 = _mm512_fmadd_ps(vki, _mm512_loadu_ps(row + 112), kv7);
            }

            /* delta = (v_t - d * kv_mem) * beta, kept in 8 ZMM registers */
            const __m512 d0 = _mm512_mul_ps(_mm512_fnmadd_ps(vd, kv0, _mm512_loadu_ps(vt +   0)), vb);
            const __m512 d1 = _mm512_mul_ps(_mm512_fnmadd_ps(vd, kv1, _mm512_loadu_ps(vt +  16)), vb);
            const __m512 d2 = _mm512_mul_ps(_mm512_fnmadd_ps(vd, kv2, _mm512_loadu_ps(vt +  32)), vb);
            const __m512 d3 = _mm512_mul_ps(_mm512_fnmadd_ps(vd, kv3, _mm512_loadu_ps(vt +  48)), vb);
            const __m512 d4 = _mm512_mul_ps(_mm512_fnmadd_ps(vd, kv4, _mm512_loadu_ps(vt +  64)), vb);
            const __m512 d5 = _mm512_mul_ps(_mm512_fnmadd_ps(vd, kv5, _mm512_loadu_ps(vt +  80)), vb);
            const __m512 d6 = _mm512_mul_ps(_mm512_fnmadd_ps(vd, kv6, _mm512_loadu_ps(vt +  96)), vb);
            const __m512 d7 = _mm512_mul_ps(_mm512_fnmadd_ps(vd, kv7, _mm512_loadu_ps(vt + 112)), vb);

            /* Pass 2: S_new = d * src + k_t * delta^T, fused with out_t = q_t^T @ S_new */
            __m512 o0 = _mm512_setzero_ps(), o1 = _mm512_setzero_ps();
            __m512 o2 = _mm512_setzero_ps(), o3 = _mm512_setzero_ps();
            __m512 o4 = _mm512_setzero_ps(), o5 = _mm512_setzero_ps();
            __m512 o6 = _mm512_setzero_ps(), o7 = _mm512_setzero_ps();

            for (int i = 0; i < 128; ++i) {
                const __m512 vki = _mm512_set1_ps(kt[i]);
                const __m512 vqi = _mm512_set1_ps(qt[i]);
                const float *srow = src + (size_t)i * 128;
                float       *drow = dst + (size_t)i * 128;

                __m512 s0 = _mm512_fmadd_ps(vki, d0, _mm512_mul_ps(vd, _mm512_loadu_ps(srow +   0)));
                __m512 s1 = _mm512_fmadd_ps(vki, d1, _mm512_mul_ps(vd, _mm512_loadu_ps(srow +  16)));
                __m512 s2 = _mm512_fmadd_ps(vki, d2, _mm512_mul_ps(vd, _mm512_loadu_ps(srow +  32)));
                __m512 s3 = _mm512_fmadd_ps(vki, d3, _mm512_mul_ps(vd, _mm512_loadu_ps(srow +  48)));
                __m512 s4 = _mm512_fmadd_ps(vki, d4, _mm512_mul_ps(vd, _mm512_loadu_ps(srow +  64)));
                __m512 s5 = _mm512_fmadd_ps(vki, d5, _mm512_mul_ps(vd, _mm512_loadu_ps(srow +  80)));
                __m512 s6 = _mm512_fmadd_ps(vki, d6, _mm512_mul_ps(vd, _mm512_loadu_ps(srow +  96)));
                __m512 s7 = _mm512_fmadd_ps(vki, d7, _mm512_mul_ps(vd, _mm512_loadu_ps(srow + 112)));

                _mm512_storeu_ps(drow +   0, s0);
                _mm512_storeu_ps(drow +  16, s1);
                _mm512_storeu_ps(drow +  32, s2);
                _mm512_storeu_ps(drow +  48, s3);
                _mm512_storeu_ps(drow +  64, s4);
                _mm512_storeu_ps(drow +  80, s5);
                _mm512_storeu_ps(drow +  96, s6);
                _mm512_storeu_ps(drow + 112, s7);

                o0 = _mm512_fmadd_ps(vqi, s0, o0);
                o1 = _mm512_fmadd_ps(vqi, s1, o1);
                o2 = _mm512_fmadd_ps(vqi, s2, o2);
                o3 = _mm512_fmadd_ps(vqi, s3, o3);
                o4 = _mm512_fmadd_ps(vqi, s4, o4);
                o5 = _mm512_fmadd_ps(vqi, s5, o5);
                o6 = _mm512_fmadd_ps(vqi, s6, o6);
                o7 = _mm512_fmadd_ps(vqi, s7, o7);
            }

            _mm512_storeu_ps(ot +   0, o0);
            _mm512_storeu_ps(ot +  16, o1);
            _mm512_storeu_ps(ot +  32, o2);
            _mm512_storeu_ps(ot +  48, o3);
            _mm512_storeu_ps(ot +  64, o4);
            _mm512_storeu_ps(ot +  80, o5);
            _mm512_storeu_ps(ot +  96, o6);
            _mm512_storeu_ps(ot + 112, o7);
        }
        return;
    }

    /* Generic dk != 128 path (AVX-512 + scalar tail) */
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
        const __m512 vd  = _mm512_set1_ps(d);
        const __m512 vb  = _mm512_set1_ps(b);

        memset(delta, 0, (size_t)dk * sizeof(float));
        for (int i = 0; i < dk; ++i) {
            const float ki = kt[i];
            const __m512 vki = _mm512_set1_ps(ki);
            const float *row = src + (size_t)i * dk;
            int j = 0;
            for (; j + 15 < dk; j += 16) {
                __m512 a0 = _mm512_loadu_ps(delta + j);
                a0 = _mm512_fmadd_ps(vki, _mm512_loadu_ps(row + j), a0);
                _mm512_storeu_ps(delta + j, a0);
            }
            for (; j < dk; ++j) {
                delta[j] += ki * row[j];
            }
        }
        {
            int j = 0;
            for (; j + 15 < dk; j += 16) {
                __m512 vv = _mm512_loadu_ps(vt + j);
                __m512 vk = _mm512_loadu_ps(delta + j);
                _mm512_storeu_ps(delta + j, _mm512_mul_ps(_mm512_fnmadd_ps(vd, vk, vv), vb));
            }
            for (; j < dk; ++j) {
                delta[j] = (vt[j] - d * delta[j]) * b;
            }
        }

        memset(ot, 0, (size_t)dk * sizeof(float));
        for (int i = 0; i < dk; ++i) {
            const float ki = kt[i];
            const float qi = qt[i];
            const __m512 vki = _mm512_set1_ps(ki);
            const __m512 vqi = _mm512_set1_ps(qi);
            const float *srow = src + (size_t)i * dk;
            float       *drow = dst + (size_t)i * dk;
            int j = 0;
            for (; j + 15 < dk; j += 16) {
                __m512 s0 = _mm512_fmadd_ps(vki, _mm512_loadu_ps(delta + j),
                                            _mm512_mul_ps(vd, _mm512_loadu_ps(srow + j)));
                _mm512_storeu_ps(drow + j, s0);
                _mm512_storeu_ps(ot + j, _mm512_fmadd_ps(vqi, s0, _mm512_loadu_ps(ot + j)));
            }
            for (; j < dk; ++j) {
                const float s_new = d * srow[j] + ki * delta[j];
                drow[j] = s_new;
                ot[j] += qi * s_new;
            }
        }
    }

    if (delta != stack_buf) free(delta);
}

const q4k_backend_t q4k_backend_avx512 = {
    .name              = "avx512",
    .quantize_row_q8_k = quantize_row_q8_k_avx512,
    .matvec            = q4_k_q8_k_matvec_avx512,
    .matmul            = q4_k_q8_k_matmul_avx512,
    .quantize_row_q8_0 = quantize_row_q8_0_avx512,
    .q8_0_matvec       = q8_0_matvec_avx512,
    .q8_0_matmul       = q8_0_matmul_avx512,
    .deltanet_head     = qwen4_deltanet_head_avx512,
};

#endif /* defined(__x86_64__) || defined(_M_X64) */
