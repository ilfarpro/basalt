// src/kernels/cuda/fitq_common.cuh - header-only device helpers for FITQ 2.0 CUDA kernels (no __global__ definitions).
#pragma once

#include "basalt/kernels/cpu/fitq_cpu.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace basalt::kernels::fitq_dev {

constexpr int kHad = 128;

static __device__ __constant__ uint32_t kK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
static __device__ __constant__ uint32_t kK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

struct FitqDevDesc {
    int mode_id, V, L, kS_c, f_bits, sc, delta, W;
    float centre;
};

static __device__ __constant__ FitqDevDesc kDevCodes[15] = {
    {19, 16, 32,  8, 0, 1, 0,  4,   1.5f},
    {17, 16, 32, 12, 0, 1, 0,  6,   1.0f},
    {16,  8, 32,  8, 0, 1, 0,  8,   7.5f},
    { 1,  8, 32, 10, 0, 1, 0, 10,  15.0f},
    { 1,  8, 32, 12, 0, 1, 0, 12,  15.0f},
    { 1,  4, 32,  7, 0, 1, 0, 14,  15.0f},
    { 2,  4, 32,  8, 0, 1, 0, 16,  22.5f},
    { 2,  4, 32, 10, 0, 1, 0, 20,  22.5f},
    { 1,  4, 32,  8, 1, 1, 8, 24,  19.0f},
    { 1,  4, 24,  6, 2, 1, 4, 28,  21.0f},
    { 2,  4, 32,  8, 2, 1, 4, 32,  28.5f},
    { 2,  4, 32, 10, 2, 1, 4, 36,  28.5f},
    { 2,  4, 32,  8, 3, 4, 7, 40, 114.5f},
    { 2,  4, 24,  6, 4, 3, 4, 44,  97.5f},
    { 3,  4, 32,  8, 4, 3, 4, 48, 120.0f},
};

struct FitqExpertTailDev {
    const float* gu_s_row;
    const float* dn_s_row;
    const uint32_t* gu_sign_in;
    const uint32_t* gu_sign_out;
    const uint32_t* dn_sign_in;
    const uint32_t* dn_sign_out;
    float unit_gu;
    float unit_d;
};

__device__ __forceinline__ size_t align16_dev(size_t n) { return (n + 15u) & ~size_t(15u); }
__device__ __forceinline__ size_t sign_bytes_dev(int n) { return align16_dev((size_t) ((n + 31) / 32) * 4u); }

__device__ __forceinline__ FitqExpertTailDev fitq_expert_tail_dev(const uint8_t* tail, int n_embd, int n_ff) {
    FitqExpertTailDev t{};
    size_t off = 0;
    t.gu_s_row = reinterpret_cast<const float*>(tail + off);
    off += align16_dev((size_t) (2 * n_ff) * 4u);
    t.dn_s_row = reinterpret_cast<const float*>(tail + off);
    off += align16_dev((size_t) n_embd * 4u);
    t.gu_sign_in = reinterpret_cast<const uint32_t*>(tail + off);
    off += sign_bytes_dev(n_embd);
    t.gu_sign_out = reinterpret_cast<const uint32_t*>(tail + off);
    off += sign_bytes_dev(2 * n_ff);
    t.dn_sign_in = reinterpret_cast<const uint32_t*>(tail + off);
    off += sign_bytes_dev(n_ff);
    t.dn_sign_out = reinterpret_cast<const uint32_t*>(tail + off);
    off += sign_bytes_dev(n_embd);
    const float* units = reinterpret_cast<const float*>(tail + off);
    t.unit_gu = units[0];
    t.unit_d = units[1];
    return t;
}

template <int CodeIdx>
struct FitqTraits;

#define DEF_FQ_TRAITS(IDX, MODE, VV, LL, KSC, FB, SC, DD, WW, CEN, XOR8) \
    template <> struct FitqTraits<IDX> {                                 \
        static constexpr int mode = MODE;                                \
        static constexpr int V = VV;                                     \
        static constexpr int L = LL;                                     \
        static constexpr int kS_c = KSC;                                 \
        static constexpr int f_bits = FB;                                \
        static constexpr int sc = SC;                                    \
        static constexpr int delta = DD;                                 \
        static constexpr int W = WW;                                     \
        static constexpr int n_steps = 256 / VV;                         \
        static constexpr int wc = (n_steps * KSC + 31) / 32;             \
        static constexpr int B = n_steps * KSC;                          \
        static constexpr float centre = CEN;                             \
        static constexpr bool xor_s8 = XOR8;                             \
        static constexpr float c_eff = XOR8 ? (CEN - 128.0f) : CEN;      \
    };

DEF_FQ_TRAITS(0,  19, 16, 32,  8, 0, 1, 0,  4,   1.5f, false)
DEF_FQ_TRAITS(1,  17, 16, 32, 12, 0, 1, 0,  6,   1.0f, false)
DEF_FQ_TRAITS(2,  16,  8, 32,  8, 0, 1, 0,  8,   7.5f, false)
DEF_FQ_TRAITS(3,   1,  8, 32, 10, 0, 1, 0, 10,  15.0f, false)
DEF_FQ_TRAITS(4,   1,  8, 32, 12, 0, 1, 0, 12,  15.0f, false)
DEF_FQ_TRAITS(5,   1,  4, 32,  7, 0, 1, 0, 14,  15.0f, false)
DEF_FQ_TRAITS(6,   2,  4, 32,  8, 0, 1, 0, 16,  22.5f, false)
DEF_FQ_TRAITS(7,   2,  4, 32, 10, 0, 1, 0, 20,  22.5f, false)
DEF_FQ_TRAITS(8,   1,  4, 32,  8, 1, 1, 8, 24,  19.0f, false)
DEF_FQ_TRAITS(9,   1,  4, 24,  6, 2, 1, 4, 28,  21.0f, false)
DEF_FQ_TRAITS(10,  2,  4, 32,  8, 2, 1, 4, 32,  28.5f, false)
DEF_FQ_TRAITS(11,  2,  4, 32, 10, 2, 1, 4, 36,  28.5f, false)
DEF_FQ_TRAITS(12,  2,  4, 32,  8, 3, 4, 7, 40, 114.5f, true)
DEF_FQ_TRAITS(13,  2,  4, 24,  6, 4, 3, 4, 44,  97.5f, true)
DEF_FQ_TRAITS(14,  3,  4, 32,  8, 4, 3, 4, 48, 120.0f, true)
#undef DEF_FQ_TRAITS

__device__ __forceinline__ float sign_mul_dev(const uint32_t* bits, int i) {
    return ((bits[i >> 5] >> (i & 31)) & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
    return v;
}

__device__ __forceinline__ float warp_sum_f(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    return v;
}

__device__ __forceinline__ int32_t warp_sum_i(int32_t v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    return v;
}

// In-place normalized Sylvester Hadamard-128 in shared memory (128 threads, exact order matching CPU).
__device__ __forceinline__ void hadamard128_smem(float* sm, int tx) {
#pragma unroll
    for (int len = 1; len < kHad; len <<= 1) {
        const float a = sm[tx];
        const float b = sm[tx ^ len];
        __syncthreads();
        sm[tx] = (tx & len) ? (b - a) : (a + b);
        __syncthreads();
    }
    sm[tx] *= 0.08838834764831844f;   // 1.0f / sqrtf(128.0f)
    __syncthreads();
}

__device__ __forceinline__ void mma_s8_m16n8k32(int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <int CodeIdx>
__device__ __forceinline__ uint32_t extract_fine_step(const uint32_t* pw, int t) {
    using T = FitqTraits<CodeIdx>;
    if constexpr (T::f_bits == 0) {
        return 0u;
    } else if constexpr (T::f_bits == 1) {
        return (pw[t >> 3] >> (t & 7)) & 0x01010101u;
    } else if constexpr (T::f_bits == 2) {
        return (pw[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    } else if constexpr (T::f_bits == 4) {
        return (pw[t >> 1] >> (4 * (t & 1))) & 0x0F0F0F0Fu;
    } else {
        const int g = t >> 3, s = t & 7;
        const uint32_t u0 = pw[3 * g + 0], u1 = pw[3 * g + 1], u2 = pw[3 * g + 2];
        switch (s) {
            case 0: return u0 & 0x07070707u;
            case 1: return (u0 >> 3) & 0x07070707u;
            case 2: return u1 & 0x07070707u;
            case 3: return (u1 >> 3) & 0x07070707u;
            case 4: return u2 & 0x07070707u;
            case 5: return (u2 >> 3) & 0x07070707u;
            case 6: return ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            default: return ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
        }
    }
}

// One step t -> V unsigned bytes written at dst[t * V .. (t + 1) * V).
template <int CodeIdx>
__device__ __forceinline__ uint32_t extract_state_ring(const uint32_t* w, int t) {
    using T = FitqTraits<CodeIdx>;
    constexpr uint32_t l_mask = (T::L == 32) ? 0xFFFFFFFFu : ((1u << T::L) - 1u);
    int s0 = (t + 1) * T::kS_c - T::L;
    if (s0 < 0) s0 += T::B;
    const int wi = s0 >> 5;
    const int off = s0 & 31;
    const uint32_t hi = w[wi];
    const uint32_t lo = w[(wi + 1 < T::wc) ? (wi + 1) : 0];
    return (uint32_t) ((((uint64_t) hi << 32) | (uint64_t) lo) >> (64 - off - T::L)) & l_mask;
}

template <int CodeIdx>
__device__ __forceinline__ void decode_step_to_s8(const uint32_t* w, int t, uint8_t* out256) {
    using T = FitqTraits<CodeIdx>;
    const uint32_t st = extract_state_ring<CodeIdx>(w, t);
    const int ph = t & 3;
    const uint32_t A = st * kK0[ph];
    const uint32_t Bw = st * kK1[ph];
    const uint32_t fw = extract_fine_step<CodeIdx>(w + T::wc, t);
    constexpr int nq = T::V / 4;
#pragma unroll
    for (int qi = 0; qi < nq; ++qi) {
        uint32_t cw = 0u;
        if constexpr (T::mode == 1) {
            const uint32_t X = (qi == 0) ? A : Bw;
            cw = X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
        } else if constexpr (T::mode == 2) {
            cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw & 0x0F0F0F0Fu);
        } else if constexpr (T::mode == 3) {
            cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu));
        } else if constexpr (T::mode == 16) {
            cw = (qi == 0) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
        } else if constexpr (T::mode == 17) {
            const uint32_t S = A - ((A >> 1) & 0x55555555u);
            cw = (S >> (2 * qi)) & 0x03030303u;
        } else {
            cw = (A >> (2 * qi)) & 0x03030303u;
        }
        uint32_t packed = 0u;
        if constexpr (T::f_bits > 0) {
            // sc * cv + delta * fv per byte lane (all results fit in 0..240, no byte carry).
            packed = (uint32_t) T::sc * cw + (uint32_t) T::delta * fw;
        } else {
            packed = cw;
        }
        if constexpr (T::xor_s8) packed ^= 0x80808080u;
        *reinterpret_cast<uint32_t*>(out256 + t * T::V + 4 * qi) = packed;
    }
}

// Warp-cooperative decode of one 16x16 tile into shared memory `sm[256]`.
// Caller must pass a warp-uniform `w` and follow with `__syncwarp()`.
template <int CodeIdx>
__device__ __forceinline__ void decode_tile_s8_warp(const uint32_t* w, uint32_t* s_words, uint8_t* sm256, int lane) {
    using T = FitqTraits<CodeIdx>;
    for (int i = lane; i < T::W; i += 32) s_words[i] = w[i];
    __syncwarp();
    for (int t = lane; t < T::n_steps; t += 32) decode_step_to_s8<CodeIdx>(s_words, t, sm256);
    __syncwarp();
}

// Runtime-code variant for dequant kernels (keeps code size small).
__device__ __forceinline__ void decode_ring_u8_rt(int type, const uint32_t* w, uint8_t out256[256]) {
    const FitqDevDesc& c = kDevCodes[type - cpu::kFitqTypeBase];
    const int n_steps = 256 / c.V;
    const int wc = (n_steps * c.kS_c + 31) / 32;
    const int B = n_steps * c.kS_c;
    const uint32_t l_mask = (c.L == 32) ? 0xFFFFFFFFu : ((1u << c.L) - 1u);
    const uint32_t* pw = w + wc;
    for (int t = 0; t < n_steps; ++t) {
        int s0 = (t + 1) * c.kS_c - c.L;
        if (s0 < 0) s0 += B;
        const int wi = s0 >> 5, off = s0 & 31;
        const uint32_t hi = w[wi];
        const uint32_t lo = w[(wi + 1 < wc) ? (wi + 1) : 0];
        const uint32_t st = (uint32_t) ((((uint64_t) hi << 32) | (uint64_t) lo) >> (64 - off - c.L)) & l_mask;
        const int ph = t & 3;
        const uint32_t A = st * kK0[ph];
        const uint32_t Bw = st * kK1[ph];
        uint32_t fw = 0u;
        if (c.f_bits == 1) fw = (pw[t >> 3] >> (t & 7)) & 0x01010101u;
        else if (c.f_bits == 2) fw = (pw[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
        else if (c.f_bits == 4) fw = (pw[t >> 1] >> (4 * (t & 1))) & 0x0F0F0F0Fu;
        else if (c.f_bits == 3) {
            const int g = t >> 3, s = t & 7;
            const uint32_t u0 = pw[3 * g + 0], u1 = pw[3 * g + 1], u2 = pw[3 * g + 2];
            if (s == 0) fw = u0 & 0x07070707u;
            else if (s == 1) fw = (u0 >> 3) & 0x07070707u;
            else if (s == 2) fw = u1 & 0x07070707u;
            else if (s == 3) fw = (u1 >> 3) & 0x07070707u;
            else if (s == 4) fw = u2 & 0x07070707u;
            else if (s == 5) fw = (u2 >> 3) & 0x07070707u;
            else if (s == 6) fw = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            else fw = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
        }
        const int nq = c.V / 4;
        for (int qi = 0; qi < nq; ++qi) {
            uint32_t cw = 0u;
            if (c.mode_id == 1) {
                const uint32_t X = (qi == 0) ? A : Bw;
                cw = X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
            } else if (c.mode_id == 2) {
                cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw & 0x0F0F0F0Fu);
            } else if (c.mode_id == 3) {
                cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu));
            } else if (c.mode_id == 16) {
                cw = (qi == 0) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
            } else if (c.mode_id == 17) {
                const uint32_t S = A - ((A >> 1) & 0x55555555u);
                cw = (S >> (2 * qi)) & 0x03030303u;
            } else {
                cw = (A >> (2 * qi)) & 0x03030303u;
            }
            const uint32_t packed = (c.f_bits > 0) ? ((uint32_t) c.sc * cw + (uint32_t) c.delta * fw) : cw;
            *reinterpret_cast<uint32_t*>(out256 + t * c.V + 4 * qi) = packed;
        }
    }
}

__device__ __forceinline__ int group_of_entry(const int32_t* grp_start, int ng, int e) {
    int lo = 0, hi = ng;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (grp_start[mid + 1] <= e) lo = mid + 1;
        else if (grp_start[mid] > e) hi = mid;
        else return mid;
    }
    return -1;
}

}  // namespace basalt::kernels::fitq_dev
