// src/kernels/cpu/fitq_avx2.cpp - FITQ 2.0 AVX2 kernels (no VNNI required, tuned for Zen 3 / EPYC 7443).
// Bit-identical to fitq_cpu.cpp scalar reference on every code (fq0p5..fq6 and plain8).
#include "basalt/kernels/cpu/fitq_cpu.hpp"
#include "basalt/platform/compiler.hpp"

#include <immintrin.h>
#include <cmath>
#include <cstring>

namespace basalt::kernels::cpu::fitq_detail {
namespace {

BASALT_FORCEINLINE float hsum_f32_avx2(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

BASALT_FORCEINLINE float hmax_f32_avx2(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

BASALT_FORCEINLINE int32_t hsum_i32_avx2(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

BASALT_FORCEINLINE void apply_signs_8(__m256& v, uint32_t mask8) noexcept {
    const __m256i bit = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const __m256i m = _mm256_and_si256(_mm256_set1_epi32((int) mask8), bit);
    const __m256i sgn = _mm256_slli_epi32(_mm256_cmpeq_epi32(m, bit), 31);
    v = _mm256_xor_ps(v, _mm256_castsi256_ps(sgn));
}

// Exact same butterfly order and final scale as fitq_cpu.cpp hadamard128_f32.
BASALT_FORCEINLINE void fwht128_avx2(__m256 r[16]) noexcept {
    const __m256i neg_odd = _mm256_setr_epi32(0, 0x80000000u, 0, 0x80000000u, 0, 0x80000000u, 0, 0x80000000u);
    const __m256i neg_hi2 = _mm256_setr_epi32(0, 0, 0x80000000u, 0x80000000u, 0, 0, 0x80000000u, 0x80000000u);
    const __m256i neg_hi4 = _mm256_setr_epi32(0, 0, 0, 0, 0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u);
    for (int i = 0; i < 16; ++i) {
        __m256 v = r[i];
        // len = 1
        const __m256 p1 = _mm256_permute_ps(v, _MM_SHUFFLE(2, 3, 0, 1));
        v = _mm256_add_ps(_mm256_xor_ps(v, _mm256_castsi256_ps(neg_odd)), p1);
        // len = 2
        const __m256 p2 = _mm256_permute_ps(v, _MM_SHUFFLE(1, 0, 3, 2));
        v = _mm256_add_ps(_mm256_xor_ps(v, _mm256_castsi256_ps(neg_hi2)), p2);
        // len = 4
        const __m256 p4 = _mm256_permute2f128_ps(v, v, 0x01);
        r[i] = _mm256_add_ps(_mm256_xor_ps(v, _mm256_castsi256_ps(neg_hi4)), p4);
    }
    for (int len = 1; len < 16; len <<= 1) {
        for (int i = 0; i < 16; i += len << 1) {
            for (int j = i; j < i + len; ++j) {
                const __m256 a = r[j], c = r[j + len];
                r[j] = _mm256_add_ps(a, c);
                r[j + len] = _mm256_sub_ps(a, c);
            }
        }
    }
    const __m256 scale = _mm256_set1_ps(1.0f / std::sqrt((float) kFitqHad));
    for (int i = 0; i < 16; ++i) r[i] = _mm256_mul_ps(r[i], scale);
}

BASALT_FORCEINLINE int32_t dot16_u8_s8(__m128i qu, __m128i as) noexcept {
    const __m128i p = _mm_maddubs_epi16(qu, as);
    const __m128i s = _mm_madd_epi16(p, _mm_set1_epi16(1));
    const __m128i s2 = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    const __m128i s3 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s3);
}

BASALT_FORCEINLINE int32_t dot16_s8_s8(__m128i qs, __m128i as) noexcept {
    const __m128i qa = _mm_abs_epi8(qs);
    const __m128i sa = _mm_sign_epi8(as, qs);
    const __m128i p = _mm_maddubs_epi16(qa, sa);
    const __m128i s = _mm_madd_epi16(p, _mm_set1_epi16(1));
    const __m128i s2 = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    const __m128i s3 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s3);
}

}  // namespace

void prep_blocks_avx2(const float* x, const uint32_t* sign_in, int b0, int b1, FitqAct& a) {
    __m256 r[16];
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFFu));
    const __m256 vmin = _mm256_set1_ps(-127.0f);
    const __m256 vmax = _mm256_set1_ps(127.0f);
    for (int b = b0; b < b1; ++b) {
        const int off = b * kFitqHad;
        if (sign_in) {
            const uint32_t* sp = sign_in + (off >> 5);
            for (int i = 0; i < 16; ++i) {
                r[i] = _mm256_loadu_ps(x + off + i * 8);
                apply_signs_8(r[i], (sp[i >> 2] >> ((i & 3) * 8)) & 0xFFu);
            }
            fwht128_avx2(r);
        } else {
            for (int i = 0; i < 16; ++i) r[i] = _mm256_loadu_ps(x + off + i * 8);
        }
        __m256 mx = _mm256_setzero_ps();
        for (int i = 0; i < 16; ++i) mx = _mm256_max_ps(mx, _mm256_and_ps(r[i], abs_mask));
        float amax = hmax_f32_avx2(mx);
        if (amax < 1e-8f) amax = 1e-8f;
        const __m256 s_inv = _mm256_set1_ps(127.0f / amax);
        const float sc = amax / 127.0f;
        __m256i sa_v = _mm256_setzero_si256();
        alignas(32) int8_t tmp[kFitqHad];
        for (int i = 0; i < 16; ++i) {
            __m256 qf = _mm256_round_ps(_mm256_mul_ps(r[i], s_inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            qf = _mm256_max_ps(vmin, _mm256_min_ps(vmax, qf));
            const __m256i qi = _mm256_cvtps_epi32(qf);
            sa_v = _mm256_add_epi32(sa_v, qi);
            const __m128i lo = _mm256_castsi256_si128(qi);
            const __m128i hi = _mm256_extracti128_si256(qi, 1);
            const __m128i p16 = _mm_packs_epi32(lo, hi);
            const __m128i p8 = _mm_packs_epi16(p16, p16);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(tmp + i * 8), p8);
        }
        std::memcpy(a.a + off, tmp, kFitqHad);
        a.scale[b] = sc;
        a.sum_a[b] = hsum_i32_avx2(sa_v);
    }
}

void rows_avx2(int type, const uint8_t* w, const float* s_row, float unit, int n_in, const FitqAct* const* a, int nt,
               float* const* out, int r0, int r1) {
    const float c_eff = fitq_c_eff(type);
    const int n_blocks = n_in / kFitqHad;
    const __m256i kOnes = _mm256_set1_epi16(1);
    if (type == kFitqPlain8) {
        const __m256i kXor = _mm256_set1_epi8((char) 0x80u);
        for (int r = r0; r < r1; ++r) {
            const uint8_t* wr = w + (size_t) r * (size_t) n_in;
            float acc[kFitqMaxTokens] = {};
            for (int b = 0; b < n_blocks; ++b) {
                const int off = b * kFitqHad;
                __m256i sum[kFitqMaxTokens];
                for (int t = 0; t < nt; ++t) sum[t] = _mm256_setzero_si256();
                for (int k = 0; k < kFitqHad; k += 32) {
                    const __m256i qs = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + off + k)), kXor);
                    const __m256i qa = _mm256_abs_epi8(qs);
                    for (int t = 0; t < nt; ++t) {
                        const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[t]->a + off + k));
                        const __m256i p = _mm256_maddubs_epi16(qa, _mm256_sign_epi8(av, qs));
                        sum[t] = _mm256_add_epi32(sum[t], _mm256_madd_epi16(p, kOnes));
                    }
                }
                for (int t = 0; t < nt; ++t) acc[t] = std::fmaf((float) hsum_i32_avx2(sum[t]), a[t]->scale[b], acc[t]);
            }
            const float sc = s_row[r] * unit;
            for (int t = 0; t < nt; ++t) out[t][r] = sc * std::fmaf(-c_eff, a[t]->bias_term, acc[t]);
        }
        return;
    }
    const FitqCodeDesc& c = fitq_code_desc(type);
    const bool xor_s8 = c.xor_s8;
    const int kt_n = n_in / 16;
    alignas(32) int8_t qs[256];
    for (int band = r0 / 16; band < r1 / 16; ++band) {
        const uint32_t* wb = reinterpret_cast<const uint32_t*>(w) + (size_t) band * (size_t) kt_n * (size_t) c.W;
        float acc[kFitqMaxTokens][16] = {};
        for (int b = 0; b < n_blocks; ++b) {
            int32_t sum[kFitqMaxTokens][16] = {};
            for (int tk = 0; tk < 8; ++tk) {
                const int kt = b * 8 + tk;
                fitq_decode_ring_s8_256(type, wb + (size_t) kt * (size_t) c.W, qs);
                const int k0 = kt * 16;
                __m128i av[kFitqMaxTokens];
                for (int t = 0; t < nt; ++t) av[t] = _mm_load_si128(reinterpret_cast<const __m128i*>(a[t]->a + k0));
                if (!xor_s8) {
                    for (int rr = 0; rr < 16; ++rr) {
                        const __m128i qv = _mm_load_si128(reinterpret_cast<const __m128i*>(qs + rr * 16));
                        for (int t = 0; t < nt; ++t) sum[t][rr] += dot16_u8_s8(qv, av[t]);
                    }
                } else {
                    for (int rr = 0; rr < 16; ++rr) {
                        const __m128i qv = _mm_load_si128(reinterpret_cast<const __m128i*>(qs + rr * 16));
                        for (int t = 0; t < nt; ++t) sum[t][rr] += dot16_s8_s8(qv, av[t]);
                    }
                }
            }
            for (int rr = 0; rr < 16; ++rr)
                for (int t = 0; t < nt; ++t) acc[t][rr] = std::fmaf((float) sum[t][rr], a[t]->scale[b], acc[t][rr]);
        }
        for (int rr = 0; rr < 16; ++rr) {
            const int r = band * 16 + rr;
            const float sc = s_row[r] * unit;
            for (int t = 0; t < nt; ++t) out[t][r] = sc * std::fmaf(-c_eff, a[t]->bias_term, acc[t][rr]);
        }
    }
}

void finish_avx2(float* v, const uint32_t* sign_out, int r0, int r1) {
    __m256 r[16];
    for (int off = r0; off < r1; off += kFitqHad) {
        for (int i = 0; i < 16; ++i) r[i] = _mm256_loadu_ps(v + off + i * 8);
        fwht128_avx2(r);
        if (sign_out) {
            const uint32_t* sp = sign_out + (off >> 5);
            for (int i = 0; i < 16; ++i) {
                apply_signs_8(r[i], (sp[i >> 2] >> ((i & 3) * 8)) & 0xFFu);
                _mm256_storeu_ps(v + off + i * 8, r[i]);
            }
        } else {
            for (int i = 0; i < 16; ++i) _mm256_storeu_ps(v + off + i * 8, r[i]);
        }
    }
}

}  // namespace basalt::kernels::cpu::fitq_detail
