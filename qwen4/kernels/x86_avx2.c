#include "common.h"

#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>

static inline float hmax_ps_256(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 m  = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

static inline int32_t hsum_epi32_256(__m256i v) {
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}

static void quantize_row_q8_k_avx2(const float *x, block_q8_K *y, int k) {
    const int nb = k / QK_K;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256i v_min = _mm256_set1_epi32(-127);
    const __m256i v_max = _mm256_set1_epi32(127);

    for (int i = 0; i < nb; ++i) {
        const float *xb = x + (size_t)i * QK_K;
        __m256 vmax0 = _mm256_setzero_ps();
        __m256 vmax1 = _mm256_setzero_ps();
        for (int j = 0; j < QK_K; j += 16) {
            __m256 a0 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + j));
            __m256 a1 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + j + 8));
            vmax0 = _mm256_max_ps(vmax0, a0);
            vmax1 = _mm256_max_ps(vmax1, a1);
        }
        const float amax = hmax_ps_256(_mm256_max_ps(vmax0, vmax1));
        if (amax == 0.0f) {
            y[i].d = 0.0f;
            memset(y[i].qs, 0, sizeof(y[i].qs));
            memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        const float iscale = 127.0f / amax;
        y[i].d = amax / 127.0f;
        const __m256 viscale = _mm256_set1_ps(iscale);

        for (int g = 0; g < 16; ++g) {
            __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + 16 * g), viscale));
            __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + 16 * g + 8), viscale));
            q0 = _mm256_min_epi32(_mm256_max_epi32(q0, v_min), v_max);
            q1 = _mm256_min_epi32(_mm256_max_epi32(q1, v_min), v_max);

            y[i].bsums[g] = (int16_t)hsum_epi32_256(_mm256_add_epi32(q0, q1));

            /* Pack 2 x 8 int32 -> 16 int8 in order */
            __m128i q0_lo = _mm256_castsi256_si128(q0);
            __m128i q0_hi = _mm256_extracti128_si256(q0, 1);
            __m128i q1_lo = _mm256_castsi256_si128(q1);
            __m128i q1_hi = _mm256_extracti128_si256(q1, 1);
            __m128i p0 = _mm_packs_epi32(q0_lo, q0_hi);
            __m128i p1 = _mm_packs_epi32(q1_lo, q1_hi);
            __m128i p8 = _mm_packs_epi16(p0, p1);
            _mm_storeu_si128((__m128i *)(y[i].qs + 16 * g), p8);
        }
    }
}

static inline float dot_block_q4_k_q8_k_avx2(const block_q4_K *w,
                                             const __m256i x0, const __m256i x1,
                                             const __m256i x2, const __m256i x3,
                                             const __m256i x4, const __m256i x5,
                                             const __m256i x6, const __m256i x7,
                                             const __m128i bsums32,
                                             const float dx) {
    const __m256i m0f = _mm256_set1_epi8(0x0F);

    uint8_t sc[8], mn[8];
    unpack_q4_k_scales(w->scales, sc, mn);

    __m128i vmn   = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)mn));
    __m128i mprod = _mm_madd_epi16(vmn, bsums32);
    mprod = _mm_add_epi32(mprod, _mm_srli_si128(mprod, 8));
    mprod = _mm_add_epi32(mprod, _mm_srli_si128(mprod, 4));
    const int32_t sum_min = _mm_cvtsi128_si32(mprod);

    __m256i q, ql, qh, acc;

    q  = _mm256_loadu_si256((const __m256i *)(w->qs + 0));
    ql = _mm256_and_si256(q, m0f);
    qh = _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f);
    acc = _mm256_madd_epi16(_mm256_maddubs_epi16(ql, x0), _mm256_set1_epi16(sc[0]));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(qh, x1), _mm256_set1_epi16(sc[1])));

    q  = _mm256_loadu_si256((const __m256i *)(w->qs + 32));
    ql = _mm256_and_si256(q, m0f);
    qh = _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f);
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(ql, x2), _mm256_set1_epi16(sc[2])));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(qh, x3), _mm256_set1_epi16(sc[3])));

    q  = _mm256_loadu_si256((const __m256i *)(w->qs + 64));
    ql = _mm256_and_si256(q, m0f);
    qh = _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f);
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(ql, x4), _mm256_set1_epi16(sc[4])));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(qh, x5), _mm256_set1_epi16(sc[5])));

    q  = _mm256_loadu_si256((const __m256i *)(w->qs + 96));
    ql = _mm256_and_si256(q, m0f);
    qh = _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f);
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(ql, x6), _mm256_set1_epi16(sc[6])));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(qh, x7), _mm256_set1_epi16(sc[7])));

    const int32_t sum_pos = hsum_epi32_256(acc);
    const float d    = _cvtsh_ss(w->d);
    const float dmin = _cvtsh_ss(w->dmin);
    return (d * dx) * (float)sum_pos - (dmin * dx) * (float)sum_min;
}

static void q4_k_q8_k_matvec_avx2(const block_q4_K *w, const block_q8_K *x,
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
            const __m256i x0 = _mm256_loadu_si256((const __m256i *)(q8 + 0));
            const __m256i x1 = _mm256_loadu_si256((const __m256i *)(q8 + 32));
            const __m256i x2 = _mm256_loadu_si256((const __m256i *)(q8 + 64));
            const __m256i x3 = _mm256_loadu_si256((const __m256i *)(q8 + 96));
            const __m256i x4 = _mm256_loadu_si256((const __m256i *)(q8 + 128));
            const __m256i x5 = _mm256_loadu_si256((const __m256i *)(q8 + 160));
            const __m256i x6 = _mm256_loadu_si256((const __m256i *)(q8 + 192));
            const __m256i x7 = _mm256_loadu_si256((const __m256i *)(q8 + 224));

            s0 += dot_block_q4_k_q8_k_avx2(w0 + b, x0, x1, x2, x3, x4, x5, x6, x7, bsums32, dx);
            s1 += dot_block_q4_k_q8_k_avx2(w1 + b, x0, x1, x2, x3, x4, x5, x6, x7, bsums32, dx);
            s2 += dot_block_q4_k_q8_k_avx2(w2 + b, x0, x1, x2, x3, x4, x5, x6, x7, bsums32, dx);
            s3 += dot_block_q4_k_q8_k_avx2(w3 + b, x0, x1, x2, x3, x4, x5, x6, x7, bsums32, dx);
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
            const __m256i x0 = _mm256_loadu_si256((const __m256i *)(q8 + 0));
            const __m256i x1 = _mm256_loadu_si256((const __m256i *)(q8 + 32));
            const __m256i x2 = _mm256_loadu_si256((const __m256i *)(q8 + 64));
            const __m256i x3 = _mm256_loadu_si256((const __m256i *)(q8 + 96));
            const __m256i x4 = _mm256_loadu_si256((const __m256i *)(q8 + 128));
            const __m256i x5 = _mm256_loadu_si256((const __m256i *)(q8 + 160));
            const __m256i x6 = _mm256_loadu_si256((const __m256i *)(q8 + 192));
            const __m256i x7 = _mm256_loadu_si256((const __m256i *)(q8 + 224));

            s += dot_block_q4_k_q8_k_avx2(wr + b, x0, x1, x2, x3, x4, x5, x6, x7, bsums32, dx);
        }
        y[row] = s;
    }
}

static void q4_k_q8_k_matmul_avx2(const block_q4_K *w, const block_q8_K *x,
                                  float *y, int t, int m, int k, int ldy) {
    const int nb = k / QK_K;
    for (int tok = 0; tok < t; ++tok) {
        q4_k_q8_k_matvec_avx2(w, x + (size_t)tok * nb, y + (size_t)tok * ldy, m, k);
    }
}

static inline float hsum_ps_256(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

static void quantize_row_q8_0_avx2(const float *x, block_q8_0_act *y, int k) {
    const int nb = k / QK8_0;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256i v_min = _mm256_set1_epi32(-127);
    const __m256i v_max = _mm256_set1_epi32(127);

    for (int i = 0; i < nb; ++i) {
        const float *xb = x + (size_t)i * QK8_0;
        __m256 v0 = _mm256_loadu_ps(xb + 0);
        __m256 v1 = _mm256_loadu_ps(xb + 8);
        __m256 v2 = _mm256_loadu_ps(xb + 16);
        __m256 v3 = _mm256_loadu_ps(xb + 24);

        __m256 m01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0),
                                   _mm256_andnot_ps(sign_mask, v1));
        __m256 m23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2),
                                   _mm256_andnot_ps(sign_mask, v3));
        const float amax = hmax_ps_256(_mm256_max_ps(m01, m23));
        if (amax == 0.0f) {
            y[i].d = 0.0f;
            memset(y[i].qs, 0, sizeof(y[i].qs));
            continue;
        }
        const float iscale = 127.0f / amax;
        y[i].d = amax / 127.0f;
        const __m256 viscale = _mm256_set1_ps(iscale);

        __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, viscale));
        __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, viscale));
        __m256i q2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, viscale));
        __m256i q3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, viscale));
        q0 = _mm256_min_epi32(_mm256_max_epi32(q0, v_min), v_max);
        q1 = _mm256_min_epi32(_mm256_max_epi32(q1, v_min), v_max);
        q2 = _mm256_min_epi32(_mm256_max_epi32(q2, v_min), v_max);
        q3 = _mm256_min_epi32(_mm256_max_epi32(q3, v_min), v_max);

        __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(q0), _mm256_extracti128_si256(q0, 1));
        __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(q1), _mm256_extracti128_si256(q1, 1));
        __m128i p2 = _mm_packs_epi32(_mm256_castsi256_si128(q2), _mm256_extracti128_si256(q2, 1));
        __m128i p3 = _mm_packs_epi32(_mm256_castsi256_si128(q3), _mm256_extracti128_si256(q3, 1));

        _mm_storeu_si128((__m128i *)(y[i].qs + 0),  _mm_packs_epi16(p0, p1));
        _mm_storeu_si128((__m128i *)(y[i].qs + 16), _mm_packs_epi16(p2, p3));
    }
}

/* Exact signed int8 x signed int8 block dot into 8 fp32 accumulator lanes:
 * |w| in [0..128] (unsigned via vpabsb), sign(x, w) in [-127..127] (signed),
 * so pair sum in vpmaddubsw has |sum| <= 2 * 128 * 127 = 32512 <= 32767 -> no saturation
 * even when w == -128. */
static inline __m256 acc_block_q8_0_avx2(__m256 acc, const block_q8_0 *w,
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

static inline float vec_dot_q8_0_avx2(const block_q8_0 *w, const block_q8_0_act *x, int nb) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const float dx = x[b].d;
        if (dx == 0.0f) continue;
        const __m256i xq = _mm256_loadu_si256((const __m256i *)x[b].qs);
        acc = acc_block_q8_0_avx2(acc, w + b, xq, dx, ones);
    }
    return hsum_ps_256(acc);
}

static void q8_0_matvec_avx2(const block_q8_0 *w, const block_q8_0_act *x,
                             float *y, int m, int k) {
    const int nb = k / QK8_0;
    const __m256i ones = _mm256_set1_epi16(1);
    int row = 0;

    for (; row + 3 < m; row += 4) {
        const block_q8_0 *w0 = w + (size_t)(row + 0) * nb;
        const block_q8_0 *w1 = w + (size_t)(row + 1) * nb;
        const block_q8_0 *w2 = w + (size_t)(row + 2) * nb;
        const block_q8_0 *w3 = w + (size_t)(row + 3) * nb;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();

        for (int b = 0; b < nb; ++b) {
            const float dx = x[b].d;
            if (dx == 0.0f) continue;
            const __m256i xq = _mm256_loadu_si256((const __m256i *)x[b].qs);
            acc0 = acc_block_q8_0_avx2(acc0, w0 + b, xq, dx, ones);
            acc1 = acc_block_q8_0_avx2(acc1, w1 + b, xq, dx, ones);
            acc2 = acc_block_q8_0_avx2(acc2, w2 + b, xq, dx, ones);
            acc3 = acc_block_q8_0_avx2(acc3, w3 + b, xq, dx, ones);
        }

        y[row + 0] = hsum_ps_256(acc0);
        y[row + 1] = hsum_ps_256(acc1);
        y[row + 2] = hsum_ps_256(acc2);
        y[row + 3] = hsum_ps_256(acc3);
    }

    for (; row < m; ++row) {
        y[row] = vec_dot_q8_0_avx2(w + (size_t)row * nb, x, nb);
    }
}

static void q8_0_matmul_avx2(const block_q8_0 *w, const block_q8_0_act *x,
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

                y[(size_t)(tok + 0) * ldy + row] = hsum_ps_256(acc0);
                y[(size_t)(tok + 1) * ldy + row] = hsum_ps_256(acc1);
                y[(size_t)(tok + 2) * ldy + row] = hsum_ps_256(acc2);
                y[(size_t)(tok + 3) * ldy + row] = hsum_ps_256(acc3);
            }
            for (; tok < tok_end; ++tok) {
                y[(size_t)tok * ldy + row] = vec_dot_q8_0_avx2(wr, x + (size_t)tok * nb, nb);
            }
        }
    }
}

static void deltanet_head_avx2(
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
        const __m256 vd  = _mm256_set1_ps(d);
        const __m256 vb  = _mm256_set1_ps(b);

        /* Pass 1: kv_mem = k_t^T @ src */
        memset(delta, 0, (size_t)dk * sizeof(float));
        for (int i = 0; i < dk; ++i) {
            const float ki = kt[i];
            const __m256 vki = _mm256_set1_ps(ki);
            const float *row = src + (size_t)i * dk;
            int j = 0;
            for (; j + 15 < dk; j += 16) {
                __m256 a0 = _mm256_loadu_ps(delta + j);
                __m256 a1 = _mm256_loadu_ps(delta + j + 8);
                a0 = _mm256_fmadd_ps(vki, _mm256_loadu_ps(row + j), a0);
                a1 = _mm256_fmadd_ps(vki, _mm256_loadu_ps(row + j + 8), a1);
                _mm256_storeu_ps(delta + j, a0);
                _mm256_storeu_ps(delta + j + 8, a1);
            }
            for (; j + 7 < dk; j += 8) {
                __m256 a0 = _mm256_loadu_ps(delta + j);
                a0 = _mm256_fmadd_ps(vki, _mm256_loadu_ps(row + j), a0);
                _mm256_storeu_ps(delta + j, a0);
            }
            for (; j < dk; ++j) {
                delta[j] += ki * row[j];
            }
        }
        {
            int j = 0;
            for (; j + 7 < dk; j += 8) {
                __m256 vv = _mm256_loadu_ps(vt + j);
                __m256 vk = _mm256_loadu_ps(delta + j);
                __m256 dv = _mm256_mul_ps(_mm256_fnmadd_ps(vd, vk, vv), vb);
                _mm256_storeu_ps(delta + j, dv);
            }
            for (; j < dk; ++j) {
                delta[j] = (vt[j] - d * delta[j]) * b;
            }
        }

        /* Pass 2: S_new = d * src + k_t * delta^T, fused with out_t = q_t^T @ S_new */
        memset(ot, 0, (size_t)dk * sizeof(float));
        for (int i = 0; i < dk; ++i) {
            const float ki = kt[i];
            const float qi = qt[i];
            const __m256 vki = _mm256_set1_ps(ki);
            const __m256 vqi = _mm256_set1_ps(qi);
            const float *srow = src + (size_t)i * dk;
            float       *drow = dst + (size_t)i * dk;
            int j = 0;
            for (; j + 15 < dk; j += 16) {
                __m256 s0 = _mm256_fmadd_ps(vki, _mm256_loadu_ps(delta + j),
                                            _mm256_mul_ps(vd, _mm256_loadu_ps(srow + j)));
                __m256 s1 = _mm256_fmadd_ps(vki, _mm256_loadu_ps(delta + j + 8),
                                            _mm256_mul_ps(vd, _mm256_loadu_ps(srow + j + 8)));
                _mm256_storeu_ps(drow + j, s0);
                _mm256_storeu_ps(drow + j + 8, s1);
                _mm256_storeu_ps(ot + j,     _mm256_fmadd_ps(vqi, s0, _mm256_loadu_ps(ot + j)));
                _mm256_storeu_ps(ot + j + 8, _mm256_fmadd_ps(vqi, s1, _mm256_loadu_ps(ot + j + 8)));
            }
            for (; j + 7 < dk; j += 8) {
                __m256 s0 = _mm256_fmadd_ps(vki, _mm256_loadu_ps(delta + j),
                                            _mm256_mul_ps(vd, _mm256_loadu_ps(srow + j)));
                _mm256_storeu_ps(drow + j, s0);
                _mm256_storeu_ps(ot + j, _mm256_fmadd_ps(vqi, s0, _mm256_loadu_ps(ot + j)));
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

const q4k_backend_t q4k_backend_avx2 = {
    .name              = "avx2",
    .quantize_row_q8_k = quantize_row_q8_k_avx2,
    .matvec            = q4_k_q8_k_matvec_avx2,
    .matmul            = q4_k_q8_k_matmul_avx2,
    .quantize_row_q8_0 = quantize_row_q8_0_avx2,
    .q8_0_matvec       = q8_0_matvec_avx2,
    .q8_0_matmul       = q8_0_matmul_avx2,
    .deltanet_head     = deltanet_head_avx2,
};

#endif /* defined(__x86_64__) || defined(_M_X64) */
