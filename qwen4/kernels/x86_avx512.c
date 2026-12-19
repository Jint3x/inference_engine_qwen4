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
                                    float *y, int t, int m, int k) {
    const int nb = k / QK_K;
    for (int tok = 0; tok < t; ++tok) {
        q4_k_q8_k_matvec_avx512(w, x + (size_t)tok * nb, y + (size_t)tok * m, m, k);
    }
}

const q4k_backend_t q4k_backend_avx512 = {
    .name              = "avx512",
    .quantize_row_q8_k = quantize_row_q8_k_avx512,
    .matvec            = q4_k_q8_k_matvec_avx512,
    .matmul            = q4_k_q8_k_matmul_avx512,
};

#endif /* defined(__x86_64__) || defined(_M_X64) */
