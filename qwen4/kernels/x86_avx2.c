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
                                  float *y, int t, int m, int k) {
    const int nb = k / QK_K;
    for (int tok = 0; tok < t; ++tok) {
        q4_k_q8_k_matvec_avx2(w, x + (size_t)tok * nb, y + (size_t)tok * m, m, k);
    }
}

const q4k_backend_t q4k_backend_avx2 = {
    .name              = "avx2",
    .quantize_row_q8_k = quantize_row_q8_k_avx2,
    .matvec            = q4_k_q8_k_matvec_avx2,
    .matmul            = q4_k_q8_k_matmul_avx2,
};

#endif /* defined(__x86_64__) || defined(_M_X64) */
