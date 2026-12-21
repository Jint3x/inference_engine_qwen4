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

const q4k_backend_t q4k_backend_avx512 = {
    .name              = "avx512",
    .quantize_row_q8_k = quantize_row_q8_k_avx512,
    .matvec            = q4_k_q8_k_matvec_avx512,
    .matmul            = q4_k_q8_k_matmul_avx512,
    .quantize_row_q8_0 = quantize_row_q8_0_avx512,
    .q8_0_matvec       = q8_0_matvec_avx512,
    .q8_0_matmul       = q8_0_matmul_avx512,
};

#endif /* defined(__x86_64__) || defined(_M_X64) */
