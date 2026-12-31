// src/kernels/cpu/fitq_avx2.cpp - FITQ 2.0 AVX2 kernels (no VNNI required, tuned for Zen 3 / EPYC 7443).
// Vectorizes ring state extraction, weight decode, and fused dot across all 15 codes (fq0p5..fq6) and plain8.
// Bit-identical to fitq_cpu.cpp scalar reference on every code.
#include "basalt/kernels/cpu/fitq_cpu.hpp"
#include "basalt/platform/compiler.hpp"

#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace basalt::kernels::cpu::fitq_detail {
namespace {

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
        v = _mm256_add_ps(_mm256_xor_ps(v, _mm256_castsi256_ps(neg_odd)), _mm256_permute_ps(v, _MM_SHUFFLE(2, 3, 0, 1)));
        v = _mm256_add_ps(_mm256_xor_ps(v, _mm256_castsi256_ps(neg_hi2)), _mm256_permute_ps(v, _MM_SHUFFLE(1, 0, 3, 2)));
        r[i] = _mm256_add_ps(_mm256_xor_ps(v, _mm256_castsi256_ps(neg_hi4)), _mm256_permute2f128_ps(v, v, 0x01));
    }
    for (int len = 1; len < 16; len <<= 1)
        for (int i = 0; i < 16; i += len << 1)
            for (int j = i; j < i + len; ++j) {
                const __m256 a = r[j], c = r[j + len];
                r[j] = _mm256_add_ps(a, c);
                r[j + len] = _mm256_sub_ps(a, c);
            }
    const __m256 scale = _mm256_set1_ps(1.0f / std::sqrt((float) kFitqHad));
    for (int i = 0; i < 16; ++i) r[i] = _mm256_mul_ps(r[i], scale);
}

// Per-group (g in 0..7) state-extract tables: every step in group g maps into an 8-word window.
// For g == 0, the window is stacked as {w[wc-1], w[0], w[1], ...}; for g >= 1 it starts at w[base].
struct GroupTab {
    int base;
    alignas(32) int32_t hi[8], lo[8], shl[8], shr[8];
};

struct CodeTab {
    int wc;
    GroupTab g[8];
};

CodeTab build_code_tab(int idx) {
    const FitqCodeDesc& c = kFitqCodes[idx];
    const int n_steps = 256 / c.V;
    const int wc = (n_steps * c.kS_c + 31) / 32;
    const int B = n_steps * c.kS_c;
    const int per_g = n_steps / 8;  // 8 for V=4, 4 for V=8, 2 for V=16
    CodeTab t{};
    t.wc = wc;
    for (int g = 0; g < 8; ++g) {
        GroupTab& gt = t.g[g];
        int min_wi = wc;
        for (int j = 0; j < per_g; ++j) {
            const int step = g * per_g + j;
            int s0 = (step + 1) * c.kS_c - c.L;
            if (s0 < 0) s0 += B;
            const int wi = s0 >> 5;
            if (g > 0 && wi < min_wi) min_wi = wi;
        }
        gt.base = (g == 0) ? 0 : std::max(0, std::min(min_wi, wc - 8));
        for (int j = 0; j < per_g; ++j) {
            const int step = g * per_g + j;
            int s0 = (step + 1) * c.kS_c - c.L;
            if (s0 < 0) s0 += B;
            const int wi = s0 >> 5, off = s0 & 31;
            const int lwi = (wi + 1 < wc) ? (wi + 1) : 0;
            const bool drop_lo = (off == 0) || (c.L == 24 && off <= 8);
            const int hi_i = (g == 0) ? ((wi == wc - 1) ? 0 : (wi + 1)) : (wi - gt.base);
            const int lo_i = drop_lo ? hi_i : ((g == 0) ? ((lwi == wc - 1) ? 0 : (lwi + 1)) : (lwi - gt.base));
            gt.hi[j] = hi_i;
            gt.lo[j] = lo_i;
            gt.shl[j] = off;
            gt.shr[j] = 32 - off;
        }
    }
    return t;
}

const CodeTab& code_tab(int idx) {
    static const CodeTab tabs[kFitqCodeCount] = {
        build_code_tab(0),  build_code_tab(1),  build_code_tab(2),  build_code_tab(3),  build_code_tab(4),
        build_code_tab(5),  build_code_tab(6),  build_code_tab(7),  build_code_tab(8),  build_code_tab(9),
        build_code_tab(10), build_code_tab(11), build_code_tab(12), build_code_tab(13), build_code_tab(14),
    };
    return tabs[idx];
}

BASALT_FORCEINLINE __m256i load_win8(const uint32_t* w, int wc, int g, int base) noexcept {
    if (g == 0) {
        if (wc >= 8) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
            const __m256i sh = _mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6));
            return _mm256_blend_epi32(sh, _mm256_set1_epi32((int) w[wc - 1]), 0x01);
        }
        alignas(32) uint32_t w8[8] = {w[wc - 1]};
        const int n = std::min(7, wc - 1);
        std::memcpy(w8 + 1, w, (size_t) n * 4u);
        return _mm256_load_si256(reinterpret_cast<const __m256i*>(w8));
    }
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + base));
}

BASALT_FORCEINLINE __m256i q2_bytes(__m256i x, __m256i k0F) noexcept {
    return _mm256_add_epi8(_mm256_and_si256(x, k0F), _mm256_and_si256(_mm256_srli_epi32(x, 4), k0F));
}

template<int Mode, int FBits>
BASALT_FORCEINLINE __m256i pack_v4_state(const uint32_t* w, int wc, int g, __m256i st, __m256i k0, __m256i k1) noexcept {
    const __m256i k0F = _mm256_set1_epi32(0x0F0F0F0Fu);
    const __m256i A = _mm256_mullo_epi32(st, k0);
    __m256i cw;
    if constexpr (Mode == kFitqModeQ2) {
        cw = q2_bytes(A, k0F);
    } else if constexpr (Mode == kFitqModeQ3) {
        const __m256i Bw = _mm256_mullo_epi32(st, k1);
        cw = _mm256_add_epi8(q2_bytes(A, k0F), _mm256_and_si256(Bw, k0F));
    } else {
        const __m256i Bw = _mm256_mullo_epi32(st, k1);
        cw = _mm256_add_epi8(q2_bytes(A, k0F), q2_bytes(Bw, k0F));
    }
    if constexpr (FBits == 0) {
        return cw;
    } else if constexpr (FBits == 1) {
        const __m256i u = _mm256_set1_epi32((int) w[wc + g]);
        const __m256i fw = _mm256_and_si256(_mm256_srlv_epi32(u, _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)),
                                            _mm256_set1_epi32(0x01010101u));
        return _mm256_add_epi8(cw, _mm256_slli_epi32(fw, 3));
    } else if constexpr (FBits == 2) {
        const __m128i p0 = _mm_set1_epi32((int) w[wc + 2 * g]);
        const __m128i p1 = _mm_set1_epi32((int) w[wc + 2 * g + 1]);
        const __m256i u = _mm256_set_m128i(p1, p0);
        const __m256i fw = _mm256_and_si256(_mm256_srlv_epi32(u, _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6)),
                                            _mm256_set1_epi32(0x03030303u));
        return _mm256_add_epi8(cw, _mm256_slli_epi32(fw, 2));
    } else if constexpr (FBits == 3) {
        const uint32_t* pw = w + wc + 3 * g;
        const int u0 = (int) pw[0], u1 = (int) pw[1], u2 = (int) pw[2];
        const __m256i v = _mm256_setr_epi32(u0, u0, u1, u1, u2, u2, u0, u1);
        const __m256i z = _mm256_setr_epi32(0, 0, 0, 0, 0, 0, u1, u2);
        const __m256i fw_a = _mm256_and_si256(_mm256_srlv_epi32(v, _mm256_setr_epi32(0, 3, 0, 3, 0, 3, 6, 7)),
                                              _mm256_setr_epi32(0x07070707, 0x07070707, 0x07070707, 0x07070707,
                                                                0x07070707, 0x07070707, 0x03030303, 0x01010101));
        const __m256i fw_b = _mm256_and_si256(_mm256_srlv_epi32(z, _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 4, 5)),
                                              _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 0x04040404, 0x06060606));
        const __m256i fw = _mm256_or_si256(fw_a, fw_b);
        const __m256i cw2 = _mm256_add_epi8(cw, cw), cw4 = _mm256_add_epi8(cw2, cw2);
        const __m256i fw2 = _mm256_add_epi8(fw, fw), fw4 = _mm256_add_epi8(fw2, fw2), fw8 = _mm256_add_epi8(fw4, fw4);
        return _mm256_xor_si256(_mm256_add_epi8(cw4, _mm256_sub_epi8(fw8, fw)), _mm256_set1_epi8((char) 0x80u));
    } else {
        const __m128i u4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + wc + 4 * g));
        const __m128i flo = _mm_and_si128(u4, _mm_set1_epi32(0x0F0F0F0Fu));
        const __m128i fhi = _mm_and_si128(_mm_srli_epi32(u4, 4), _mm_set1_epi32(0x0F0F0F0Fu));
        const __m256i fw = _mm256_set_m128i(_mm_unpackhi_epi32(flo, fhi), _mm_unpacklo_epi32(flo, fhi));
        const __m256i cw3 = _mm256_add_epi8(cw, _mm256_add_epi8(cw, cw));
        return _mm256_xor_si256(_mm256_add_epi8(cw3, _mm256_slli_epi32(fw, 2)), _mm256_set1_epi8((char) 0x80u));
    }
}

// Byte-aligned vpshufb state extraction for V=4, kS_c=8, L=32 (wc=16: fq2, fq3, fq4, fq5, fq6).
template<int Mode, int FBits>
BASALT_FORCEINLINE __m256i decode_v4_group_byte8(const uint32_t* w, int g, __m256i k0, __m256i k1) noexcept {
    __m128i w4;
    __m256i shuf;
    if (g == 0) {
        w4 = _mm_set_epi32(0, (int) w[1], (int) w[0], (int) w[15]);
        shuf = _mm256_setr_epi8(
            7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7,
            11, 4, 5, 6, 10, 11, 4, 5, 9, 10, 11, 4, 8, 9, 10, 11);
    } else if (g < 7) {
        w4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 2 * g - 1));
        shuf = _mm256_setr_epi8(
            7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7,
            11, 4, 5, 6, 10, 11, 4, 5, 9, 10, 11, 4, 8, 9, 10, 11);
    } else {
        w4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 12));
        shuf = _mm256_setr_epi8(
            11, 4, 5, 6, 10, 11, 4, 5, 9, 10, 11, 4, 8, 9, 10, 11,
            15, 8, 9, 10, 14, 15, 8, 9, 13, 14, 15, 8, 12, 13, 14, 15);
    }
    const __m256i st = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(w4), shuf);
    return pack_v4_state<Mode, FBits>(w, 16, g, st, k0, k1);
}

template<int Mode, int FBits, int L>
BASALT_FORCEINLINE __m256i decode_v4_group(const uint32_t* w, int wc, int g, int base, __m256i hi_i, __m256i lo_i,
                                           __m256i shl, __m256i shr, __m256i k0, __m256i k1) noexcept {
    const __m256i v8 = load_win8(w, wc, g, base);
    const __m256i hi = _mm256_permutevar8x32_epi32(v8, hi_i);
    const __m256i lo = _mm256_permutevar8x32_epi32(v8, lo_i);
    __m256i st = _mm256_or_si256(_mm256_sllv_epi32(hi, shl), _mm256_srlv_epi32(lo, shr));
    if constexpr (L == 24) st = _mm256_srli_epi32(st, 8);
    return pack_v4_state<Mode, FBits>(w, wc, g, st, k0, k1);
}

template<int Mode>
BASALT_FORCEINLINE __m256i decode_v8_group(const uint32_t* w, int wc, int g, int base, __m256i hi_i, __m256i lo_i,
                                           __m256i shl, __m256i shr, __m256i k0, __m256i k1) noexcept {
    const __m256i k0F = _mm256_set1_epi32(0x0F0F0F0Fu);
    const __m256i v8 = load_win8(w, wc, g, base);
    const __m256i hi = _mm256_permutevar8x32_epi32(v8, hi_i);
    const __m256i lo = _mm256_permutevar8x32_epi32(v8, lo_i);
    const __m256i st = _mm256_or_si256(_mm256_sllv_epi32(hi, shl), _mm256_srlv_epi32(lo, shr));
    const __m128i s4 = _mm256_castsi256_si128(st);
    const __m128i A = _mm_mullo_epi32(s4, _mm256_castsi256_si128(k0));
    const __m128i mF = _mm256_castsi256_si128(k0F);
    __m128i w0, w1;
    if constexpr (Mode == kFitqModeU4V8) {
        w0 = _mm_and_si128(A, mF);
        w1 = _mm_and_si128(_mm_srli_epi32(A, 4), mF);
    } else {
        const __m128i Bw = _mm_mullo_epi32(s4, _mm256_castsi256_si128(k1));
        w0 = _mm_add_epi8(_mm_and_si128(A, mF), _mm_and_si128(_mm_srli_epi32(A, 4), mF));
        w1 = _mm_add_epi8(_mm_and_si128(Bw, mF), _mm_and_si128(_mm_srli_epi32(Bw, 4), mF));
    }
    return _mm256_set_m128i(_mm_unpackhi_epi32(w0, w1), _mm_unpacklo_epi32(w0, w1));
}

template<int Mode>
BASALT_FORCEINLINE __m256i decode_v16_group(const uint32_t* w, int wc, int g, const GroupTab& gt) noexcept {
    uint32_t win[8] = {};
    if (g == 0) {
        win[0] = w[wc - 1];
        std::memcpy(win + 1, w, (size_t) std::min(7, wc - 1) * 4u);
    } else {
        std::memcpy(win, w + gt.base, (size_t) std::min(8, wc - gt.base) * 4u);
    }
    const __m128i sh = _mm_setr_epi32(0, 2, 4, 6);
    const __m128i m3 = _mm_set1_epi32(0x03030303u);
    auto one_row = [&](int j, int ph) -> __m128i {
        const int off = gt.shl[j];
        const uint32_t hi = win[gt.hi[j]], lo = win[gt.lo[j]];
        const uint32_t st = (off == 0) ? hi : ((hi << off) | (lo >> (32 - off)));
        uint32_t A = st * kFitqK0[ph];
        if constexpr (Mode == kFitqModeV16Tern) A = A - ((A >> 1) & 0x55555555u);
        return _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int) A), sh), m3);
    };
    return _mm256_set_m128i(one_row(1, (2 * g + 1) & 3), one_row(0, (2 * g) & 3));
}

// Reduce 8 groups where blk[g] holds row 2*g in low 128b (4 partial sums) and row 2*g+1 in high 128b.
BASALT_FORCEINLINE void reduce8_pairs(const __m256i (&x)[8], __m256i& lo, __m256i& hi) noexcept {
    __m256i q[2];
    for (int h = 0; h < 2; ++h) {
        const __m256i* y = x + 4 * h;
        const __m256i b01 = _mm256_add_epi32(_mm256_unpacklo_epi32(y[0], y[1]), _mm256_unpackhi_epi32(y[0], y[1]));
        const __m256i b23 = _mm256_add_epi32(_mm256_unpacklo_epi32(y[2], y[3]), _mm256_unpackhi_epi32(y[2], y[3]));
        q[h] = _mm256_add_epi32(_mm256_unpacklo_epi64(b01, b23), _mm256_unpackhi_epi64(b01, b23));
    }
    const __m256i ev = _mm256_permute2x128_si256(q[0], q[1], 0x20);
    const __m256i od = _mm256_permute2x128_si256(q[0], q[1], 0x31);
    const __m256i p0 = _mm256_unpacklo_epi32(ev, od);
    const __m256i p1 = _mm256_unpackhi_epi32(ev, od);
    lo = _mm256_permute2x128_si256(p0, p1, 0x20);
    hi = _mm256_permute2x128_si256(p0, p1, 0x31);
}

BASALT_FORCEINLINE void prefetch_next(const uint32_t* wb, const uint32_t* bp, int b, int n_blocks, int band,
                                      int band_end, size_t band_w, size_t blk_w) noexcept {
    const uint32_t* pf = (b + 1 < n_blocks) ? (bp + blk_w) : (band + 1 < band_end ? wb + band_w : nullptr);
    if (pf) {
        const char* p = reinterpret_cast<const char*>(pf);
        const size_t bytes = blk_w * 4u;
        for (size_t off = 0; off < bytes; off += 64) _mm_prefetch(p + off, _MM_HINT_T0);
    }
}

template<int NT, bool XorS8, typename DecodeFn>
BASALT_FORCEINLINE void run_rows_nt(int W, const uint32_t* w, const float* s_row, float unit, float c_eff, int n_in,
                                    const FitqAct* const* a, float* const* out, int r0, int r1, const CodeTab& tab,
                                    DecodeFn&& decode) {
    const int n_blocks = n_in / kFitqHad;
    const int kt_n = n_in / 16;
    const size_t band_w = (size_t) kt_n * (size_t) W;
    const size_t blk_w = (size_t) 8 * (size_t) W;
    const __m256i kOnes = _mm256_set1_epi16(1);
    const __m256 kUnit = _mm256_set1_ps(unit);
    const __m256 kNegC = _mm256_set1_ps(-c_eff);
    const __m256i k0 = _mm256_setr_epi32((int) kFitqK0[0], (int) kFitqK0[1], (int) kFitqK0[2], (int) kFitqK0[3],
                                         (int) kFitqK0[0], (int) kFitqK0[1], (int) kFitqK0[2], (int) kFitqK0[3]);
    const __m256i k1 = _mm256_setr_epi32((int) kFitqK1[0], (int) kFitqK1[1], (int) kFitqK1[2], (int) kFitqK1[3],
                                         (int) kFitqK1[0], (int) kFitqK1[1], (int) kFitqK1[2], (int) kFitqK1[3]);
    const int band_end = r1 / 16;
    for (int band = r0 / 16; band < band_end; ++band) {
        const uint32_t* wb = w + (size_t) band * band_w;
        __m256 facc[NT][2];
        for (int t = 0; t < NT; ++t) facc[t][0] = facc[t][1] = _mm256_setzero_ps();
        for (int b = 0; b < n_blocks; ++b) {
            const uint32_t* bp = wb + (size_t) b * blk_w;
            prefetch_next(wb, bp, b, n_blocks, band, band_end, band_w, blk_w);
            const int b_off = b * kFitqHad;
            const int8_t* ap[NT];
            for (int t = 0; t < NT; ++t) ap[t] = a[t]->a + b_off;
            __m256i blk[NT][8];
            for (int g = 0; g < 8; ++g) {
                const GroupTab& gt = tab.g[g];
                const __m256i hi_i = _mm256_load_si256(reinterpret_cast<const __m256i*>(gt.hi));
                const __m256i lo_i = _mm256_load_si256(reinterpret_cast<const __m256i*>(gt.lo));
                const __m256i shl = _mm256_load_si256(reinterpret_cast<const __m256i*>(gt.shl));
                const __m256i shr = _mm256_load_si256(reinterpret_cast<const __m256i*>(gt.shr));
                __m256i sum[NT];
                for (int t = 0; t < NT; ++t) sum[t] = _mm256_setzero_si256();
                const uint32_t* tp = bp;
                if constexpr (!XorS8) {
                    // For unsigned codes 0..11, max weight <= 57 and |a| <= 127 so 2 * (2 * 57 * 127) = 28,956 < 32,767.
                    for (int tk = 0; tk < 8; tk += 2, tp += 2 * W) {
                        const __m256i qv0 = decode(tp, tab.wc, g, gt, hi_i, lo_i, shl, shr, k0, k1);
                        const __m256i qv1 = decode(tp + W, tab.wc, g, gt, hi_i, lo_i, shl, shr, k0, k1);
                        for (int t = 0; t < NT; ++t) {
                            const __m256i av0 = _mm256_broadcastsi128_si256(
                                _mm_loadu_si128(reinterpret_cast<const __m128i*>(ap[t] + tk * 16)));
                            const __m256i av1 = _mm256_broadcastsi128_si256(
                                _mm_loadu_si128(reinterpret_cast<const __m128i*>(ap[t] + (tk + 1) * 16)));
                            const __m256i p = _mm256_add_epi16(_mm256_maddubs_epi16(qv0, av0),
                                                               _mm256_maddubs_epi16(qv1, av1));
                            sum[t] = _mm256_add_epi32(sum[t], _mm256_madd_epi16(p, kOnes));
                        }
                    }
                } else {
                    for (int tk = 0; tk < 8; ++tk, tp += W) {
                        const __m256i qv = decode(tp, tab.wc, g, gt, hi_i, lo_i, shl, shr, k0, k1);
                        const __m256i qa = _mm256_abs_epi8(qv);
                        for (int t = 0; t < NT; ++t) {
                            const __m256i av = _mm256_broadcastsi128_si256(
                                _mm_loadu_si128(reinterpret_cast<const __m128i*>(ap[t] + tk * 16)));
                            const __m256i sa = _mm256_sign_epi8(av, qv);
                            sum[t] = _mm256_add_epi32(sum[t], _mm256_madd_epi16(_mm256_maddubs_epi16(qa, sa), kOnes));
                        }
                    }
                }
                for (int t = 0; t < NT; ++t) blk[t][g] = sum[t];
            }
            for (int t = 0; t < NT; ++t) {
                __m256i lo, hi;
                reduce8_pairs(blk[t], lo, hi);
                const __m256 sb = _mm256_set1_ps(a[t]->scale[b]);
                facc[t][0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(lo), sb, facc[t][0]);
                facc[t][1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(hi), sb, facc[t][1]);
            }
        }
        const int r_base = band * 16;
        const __m256 sc0 = _mm256_mul_ps(_mm256_loadu_ps(s_row + r_base), kUnit);
        const __m256 sc1 = _mm256_mul_ps(_mm256_loadu_ps(s_row + r_base + 8), kUnit);
        for (int t = 0; t < NT; ++t) {
            const __m256 bt = _mm256_set1_ps(a[t]->bias_term);
            _mm256_storeu_ps(out[t] + r_base, _mm256_mul_ps(sc0, _mm256_fmadd_ps(kNegC, bt, facc[t][0])));
            _mm256_storeu_ps(out[t] + r_base + 8, _mm256_mul_ps(sc1, _mm256_fmadd_ps(kNegC, bt, facc[t][1])));
        }
    }
}

template<bool XorS8, typename DecodeFn>
void dispatch_nt(int nt, int W, const uint32_t* w, const float* s_row, float unit, float c_eff, int n_in,
                 const FitqAct* const* a, float* const* out, int r0, int r1, const CodeTab& tab, DecodeFn&& decode) {
    if (nt == 1) return run_rows_nt<1, XorS8>(W, w, s_row, unit, c_eff, n_in, a, out, r0, r1, tab, decode);
    if (nt == 2) return run_rows_nt<2, XorS8>(W, w, s_row, unit, c_eff, n_in, a, out, r0, r1, tab, decode);
    if (nt == 3) return run_rows_nt<3, XorS8>(W, w, s_row, unit, c_eff, n_in, a, out, r0, r1, tab, decode);
    if (nt == 4) return run_rows_nt<4, XorS8>(W, w, s_row, unit, c_eff, n_in, a, out, r0, r1, tab, decode);
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int chunk = std::min(4, nt - t0);
        if (chunk == 4) run_rows_nt<4, XorS8>(W, w, s_row, unit, c_eff, n_in, a + t0, out + t0, r0, r1, tab, decode);
        else if (chunk == 3) run_rows_nt<3, XorS8>(W, w, s_row, unit, c_eff, n_in, a + t0, out + t0, r0, r1, tab, decode);
        else if (chunk == 2) run_rows_nt<2, XorS8>(W, w, s_row, unit, c_eff, n_in, a + t0, out + t0, r0, r1, tab, decode);
        else run_rows_nt<1, XorS8>(W, w, s_row, unit, c_eff, n_in, a + t0, out + t0, r0, r1, tab, decode);
    }
}

template<int Mode, int FBits, int L, bool XorS8>
void dispatch_v4(int nt, int W, const uint32_t* w, const float* s_row, float unit, float c_eff, int n_in,
                 const FitqAct* const* a, float* const* out, int r0, int r1, const CodeTab& tab) {
    auto dec = [](const uint32_t* tp, int wc, int g, const GroupTab& gt, __m256i hi_i, __m256i lo_i, __m256i shl,
                  __m256i shr, __m256i k0, __m256i k1) noexcept {
        return decode_v4_group<Mode, FBits, L>(tp, wc, g, gt.base, hi_i, lo_i, shl, shr, k0, k1);
    };
    dispatch_nt<XorS8>(nt, W, w, s_row, unit, c_eff, n_in, a, out, r0, r1, tab, dec);
}

template<int Mode, int FBits, bool XorS8>
void dispatch_v4_byte8(int nt, int W, const uint32_t* w, const float* s_row, float unit, float c_eff, int n_in,
                       const FitqAct* const* a, float* const* out, int r0, int r1, const CodeTab& tab) {
    auto dec = [](const uint32_t* tp, int, int g, const GroupTab&, __m256i, __m256i, __m256i, __m256i,
                  __m256i k0, __m256i k1) noexcept {
        return decode_v4_group_byte8<Mode, FBits>(tp, g, k0, k1);
    };
    dispatch_nt<XorS8>(nt, W, w, s_row, unit, c_eff, n_in, a, out, r0, r1, tab, dec);
}

}  // namespace

void prep_blocks_avx2(const float* x, const uint32_t* sign_in, int b0, int b1, FitqAct& a) {
    __m256 r[16];
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFFu));
    const __m256 vmin = _mm256_set1_ps(-127.0f), vmax = _mm256_set1_ps(127.0f);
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
            const __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(qi), _mm256_extracti128_si256(qi, 1));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(tmp + i * 8), _mm_packs_epi16(p16, p16));
        }
        std::memcpy(a.a + off, tmp, kFitqHad);
        a.scale[b] = sc;
        a.sum_a[b] = hsum_i32_avx2(sa_v);
    }
}

void rows_avx2(int type, const uint8_t* w, const float* s_row, float unit, int n_in, const FitqAct* const* a, int nt,
               float* const* out, int r0, int r1) {
    const float c_eff = fitq_c_eff(type);
    if (type == kFitqPlain8) {
        const int n_blocks = n_in / kFitqHad;
        const __m256i kOnes = _mm256_set1_epi16(1), kXor = _mm256_set1_epi8((char) 0x80u);
        for (int r = r0; r < r1; ++r) {
            const uint8_t* wr = w + (size_t) r * (size_t) n_in;
            float acc[kFitqMaxTokens] = {};
            for (int b = 0; b < n_blocks; ++b) {
                const int off = b * kFitqHad;
                __m256i sum[kFitqMaxTokens];
                for (int t = 0; t < nt; ++t) sum[t] = _mm256_setzero_si256();
                for (int k = 0; k < kFitqHad; k += 32) {
                    const __m256i qs = _mm256_xor_si256(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + off + k)), kXor);
                    const __m256i qa = _mm256_abs_epi8(qs);
                    for (int t = 0; t < nt; ++t) {
                        const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[t]->a + off + k));
                        sum[t] = _mm256_add_epi32(
                            sum[t], _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(av, qs)), kOnes));
                    }
                }
                for (int t = 0; t < nt; ++t) acc[t] = std::fmaf((float) hsum_i32_avx2(sum[t]), a[t]->scale[b], acc[t]);
            }
            const float sc = s_row[r] * unit;
            for (int t = 0; t < nt; ++t) out[t][r] = sc * std::fmaf(-c_eff, a[t]->bias_term, acc[t]);
        }
        return;
    }
    const int idx = fitq_code_index(type);
    const FitqCodeDesc& c = kFitqCodes[idx];
    const CodeTab& tab = code_tab(idx);
    const uint32_t* wu = reinterpret_cast<const uint32_t*>(w);
    auto v8_fn = [&](auto mode_tag) {
        constexpr int M = decltype(mode_tag)::value;
        auto dec = [](const uint32_t* tp, int wc, int g, const GroupTab& gt, __m256i hi_i, __m256i lo_i, __m256i shl,
                      __m256i shr, __m256i k0, __m256i k1) noexcept {
            return decode_v8_group<M>(tp, wc, g, gt.base, hi_i, lo_i, shl, shr, k0, k1);
        };
        dispatch_nt<false>(nt, c.W, wu, s_row, unit, c_eff, n_in, a, out, r0, r1, tab, dec);
    };
    auto v16_fn = [&](auto mode_tag) {
        constexpr int M = decltype(mode_tag)::value;
        auto dec = [](const uint32_t* tp, int wc, int g, const GroupTab& gt, __m256i, __m256i, __m256i, __m256i,
                      __m256i, __m256i) noexcept { return decode_v16_group<M>(tp, wc, g, gt); };
        dispatch_nt<false>(nt, c.W, wu, s_row, unit, c_eff, n_in, a, out, r0, r1, tab, dec);
    };
    switch (idx) {
        case 0:  return v16_fn(std::integral_constant<int, kFitqModeV16Lin>{});
        case 1:  return v16_fn(std::integral_constant<int, kFitqModeV16Tern>{});
        case 2:  return v8_fn(std::integral_constant<int, kFitqModeU4V8>{});
        case 3:
        case 4:  return v8_fn(std::integral_constant<int, kFitqModeQ2>{});
        case 5:  return dispatch_v4<kFitqModeQ2, 0, 32, false>(nt, c.W, wu, s_row, unit, c_eff, n_in, a, out, r0, r1, tab);
        case 6:  return dispatch_v4_byte8<kFitqModeQ3, 0, false>(nt, c.W, wu, s_row, unit, c_eff, n_in, a, out, r0, r1, tab);
        case 7:  return dispatch_v4<kFitqModeQ3, 0, 32, false>(nt, c.W, wu, s_row, unit, c_eff, n_in, a, out, r0, r1, tab);
        case 8:  return dispatch_v4_byte8<kFitqModeQ2, 1, false>(nt, c.W, wu, s_row, unit, c_eff, n_in, a, out, r0, r1, tab);
        case 9:  return dispatch_v4<kFitqModeQ2, 2, 24, false>(nt, c.W, wu, s_row, unit, c_eff, n_in, a, out, r0, r1, tab);
        case 10: return dispatch_v4_byte8<kFitqModeQ3, 2, false>(nt, c.W, wu, s_row, unit, c_eff, n_in, a, out, r0, r1, tab);
        case 11: return dispatch_v4<kFitqModeQ3, 2, 32, false>(nt, c.W, wu, s_row, unit, c_eff, n_in, a, out, r0, r1, tab);
        case 12: return dispatch_v4_byte8<kFitqModeQ3, 3, true>(nt, c.W, wu, s_row, unit, c_eff, n_in, a, out, r0, r1, tab);
        case 13: return dispatch_v4<kFitqModeQ3, 4, 24, true>(nt, c.W, wu, s_row, unit, c_eff, n_in, a, out, r0, r1, tab);
        default: return dispatch_v4_byte8<kFitqModeQ4, 4, true>(nt, c.W, wu, s_row, unit, c_eff, n_in, a, out, r0, r1, tab);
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
