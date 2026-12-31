// src/kernels/cuda/fitq_rows_impl.cuh - header-only __device__ m16n8k32 INT8 MMA row stages for FITQ 2.0.
// Each warp owns one 16-row output band and loops over 8-token groups in ascending 128-element activation blocks
// so every token's output is bitwise invariant to batch width and token position.
#pragma once

#include "fitq_common.cuh"
#include "basalt/kernels/fitq_kernels.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace basalt::kernels::fitq_dev {

constexpr int kRowsWarps = 4;   // 4 warps = 64 output rows per CTA (128 threads)

// Shared memory layout for one warp: two 16x16 s8 tiles + scratch word ring.
struct WarpTileSmem {
    alignas(16) uint32_t words[48];
    alignas(16) uint8_t q[2][256];
};

// Loads A fragment (16x32) for mma.sync.aligned.m16n8k32 from two decoded 16x16 s8 tiles q0, q1.
__device__ __forceinline__ void load_a_frag_16x32(const uint8_t* q0, const uint8_t* q1, int lane, uint32_t (&a)[4]) {
    const int gid = lane >> 2;
    const int tid = lane & 3;
    a[0] = *reinterpret_cast<const uint32_t*>(q0 + gid * 16 + tid * 4);
    a[1] = *reinterpret_cast<const uint32_t*>(q0 + (gid + 8) * 16 + tid * 4);
    a[2] = *reinterpret_cast<const uint32_t*>(q1 + gid * 16 + tid * 4);
    a[3] = *reinterpret_cast<const uint32_t*>(q1 + (gid + 8) * 16 + tid * 4);
}

template <int CodeIdx>
__device__ __forceinline__ void fitq_band_gemm_warp(const uint32_t* w_band, const float* s_row_band, float unit,
                                                    const int8_t* a_base, const float* sc_base, const float* bias_base,
                                                    int n_in, int act_stride_k, int t0, int n_tok,
                                                    float* y_base, int ld_y, int r_base,
                                                    WarpTileSmem& ws, int lane) {
    using T = FitqTraits<CodeIdx>;
    const int kt_n = n_in / 16;
    const int n_blocks = n_in / kHad;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int n_sc_blocks = act_stride_k / kHad;

    const int valid_tok = min(8, n_tok);
    const bool tok_ok = (gid < valid_tok);
    // Per-lane biases for the two token columns owned by this lane (tid*2 + 0, tid*2 + 1).
    const float b_col0 = (tid * 2 + 0 < valid_tok) ? bias_base[t0 + tid * 2 + 0] : 0.0f;
    const float b_col1 = (tid * 2 + 1 < valid_tok) ? bias_base[t0 + tid * 2 + 1] : 0.0f;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int blk = 0; blk < n_blocks; ++blk) {
        int32_t isum[4] = {0, 0, 0, 0};
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int kt0 = blk * 8 + p * 2;
            const int kt1 = kt0 + 1;
            decode_tile_s8_warp<CodeIdx>(w_band + (size_t) kt0 * (size_t) T::W, ws.words, ws.q[0], lane);
            decode_tile_s8_warp<CodeIdx>(w_band + (size_t) kt1 * (size_t) T::W, ws.words, ws.q[1], lane);
            uint32_t a_frag[4];
            load_a_frag_16x32(ws.q[0], ws.q[1], lane, a_frag);
            uint32_t b0 = 0u, b1 = 0u;
            if (tok_ok) {
                const int8_t* ar = a_base + (size_t) (t0 + gid) * (size_t) act_stride_k + (size_t) kt0 * 16;
                b0 = *reinterpret_cast<const uint32_t*>(ar + tid * 4);
                b1 = *reinterpret_cast<const uint32_t*>(ar + 16 + tid * 4);
            }
            mma_s8_m16n8k32(isum, a_frag, b0, b1);
        }
        const float s0 = (tid * 2 + 0 < valid_tok) ? sc_base[(size_t) (t0 + tid * 2 + 0) * (size_t) n_sc_blocks + blk] : 0.0f;
        const float s1 = (tid * 2 + 1 < valid_tok) ? sc_base[(size_t) (t0 + tid * 2 + 1) * (size_t) n_sc_blocks + blk] : 0.0f;
        acc[0] = fmaf((float) isum[0], s0, acc[0]);
        acc[1] = fmaf((float) isum[1], s1, acc[1]);
        acc[2] = fmaf((float) isum[2], s0, acc[2]);
        acc[3] = fmaf((float) isum[3], s1, acc[3]);
    }
    const float sc_r0 = s_row_band[gid] * unit;
    const float sc_r1 = s_row_band[gid + 8] * unit;
    if (tid * 2 + 0 < valid_tok) {
        y_base[(size_t) (t0 + tid * 2 + 0) * (size_t) ld_y + r_base + gid] = sc_r0 * (acc[0] - T::c_eff * b_col0);
        y_base[(size_t) (t0 + tid * 2 + 0) * (size_t) ld_y + r_base + gid + 8] = sc_r1 * (acc[2] - T::c_eff * b_col0);
    }
    if (tid * 2 + 1 < valid_tok) {
        y_base[(size_t) (t0 + tid * 2 + 1) * (size_t) ld_y + r_base + gid] = sc_r0 * (acc[1] - T::c_eff * b_col1);
        y_base[(size_t) (t0 + tid * 2 + 1) * (size_t) ld_y + r_base + gid + 8] = sc_r1 * (acc[3] - T::c_eff * b_col1);
    }
    (void) kt_n;
}

__device__ __forceinline__ void plain8_band_gemm_warp(const uint8_t* w_band, const float* s_row_band,
                                                      const int8_t* a_base, const float* sc_base,
                                                      int n_in, int act_stride_k, int t0, int n_tok,
                                                      float* y_base, int ld_y, int r_base, int lane) {
    const int n_blocks = n_in / kHad;
    const int n_sc_blocks = act_stride_k / kHad;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int valid_tok = min(8, n_tok);
    const bool tok_ok = (gid < valid_tok);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int blk = 0; blk < n_blocks; ++blk) {
        int32_t isum[4] = {0, 0, 0, 0};
        const int kblk = blk * kHad;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int k0 = kblk + p * 32;
            uint32_t a_frag[4];
            a_frag[0] = *reinterpret_cast<const uint32_t*>(w_band + (size_t) gid * n_in + k0 + tid * 4) ^ 0x80808080u;
            a_frag[1] = *reinterpret_cast<const uint32_t*>(w_band + (size_t) (gid + 8) * n_in + k0 + tid * 4) ^ 0x80808080u;
            a_frag[2] = *reinterpret_cast<const uint32_t*>(w_band + (size_t) gid * n_in + k0 + 16 + tid * 4) ^ 0x80808080u;
            a_frag[3] = *reinterpret_cast<const uint32_t*>(w_band + (size_t) (gid + 8) * n_in + k0 + 16 + tid * 4) ^ 0x80808080u;
            uint32_t b0 = 0u, b1 = 0u;
            if (tok_ok) {
                const int8_t* ar = a_base + (size_t) (t0 + gid) * (size_t) act_stride_k + k0;
                b0 = *reinterpret_cast<const uint32_t*>(ar + tid * 4);
                b1 = *reinterpret_cast<const uint32_t*>(ar + 16 + tid * 4);
            }
            mma_s8_m16n8k32(isum, a_frag, b0, b1);
        }
        const float s0 = (tid * 2 + 0 < valid_tok) ? sc_base[(size_t) (t0 + tid * 2 + 0) * (size_t) n_sc_blocks + blk] : 0.0f;
        const float s1 = (tid * 2 + 1 < valid_tok) ? sc_base[(size_t) (t0 + tid * 2 + 1) * (size_t) n_sc_blocks + blk] : 0.0f;
        acc[0] = fmaf((float) isum[0], s0, acc[0]);
        acc[1] = fmaf((float) isum[1], s1, acc[1]);
        acc[2] = fmaf((float) isum[2], s0, acc[2]);
        acc[3] = fmaf((float) isum[3], s1, acc[3]);
    }
    const float sc_r0 = s_row_band[gid];
    const float sc_r1 = s_row_band[gid + 8];
    if (tid * 2 + 0 < valid_tok) {
        y_base[(size_t) (t0 + tid * 2 + 0) * (size_t) ld_y + r_base + gid] = sc_r0 * acc[0];
        y_base[(size_t) (t0 + tid * 2 + 0) * (size_t) ld_y + r_base + gid + 8] = sc_r1 * acc[2];
    }
    if (tid * 2 + 1 < valid_tok) {
        y_base[(size_t) (t0 + tid * 2 + 1) * (size_t) ld_y + r_base + gid] = sc_r0 * acc[1];
        y_base[(size_t) (t0 + tid * 2 + 1) * (size_t) ld_y + r_base + gid + 8] = sc_r1 * acc[3];
    }
}

template <int CodeIdx>
__device__ __forceinline__ void fitq_expert_rows_stage(unsigned bx, unsigned by, unsigned tx, WarpTileSmem* smem,
                                                       FitqExpertRowsArgs a) {
    using T = FitqTraits<CodeIdx>;
    const int warp = (int) (tx >> 5);
    const int lane = (int) (tx & 31);
    const int g_slot = (int) by;
    if (g_slot >= a.n_groups_launch) return;
    const int g = a.grp_idx ? a.grp_idx[g_slot] : g_slot;
    if (g >= *a.n_groups) return;
    const int e0 = a.grp_start[g];
    const int e1 = a.grp_start[g + 1];
    if (e0 >= e1) return;

    const int band_global = (int) bx * kRowsWarps + warp;
    const int bands_per_mat = a.n_out / 16;
    if (band_global >= a.n_mats * bands_per_mat) return;
    const int m = band_global / bands_per_mat;
    const int band = band_global % bands_per_mat;

    const uint8_t* blob = reinterpret_cast<const uint8_t*>(a.grp_ptr[g]);
    const size_t vec_off = a.grp_vec_off ? (size_t) a.grp_vec_off[g] : a.vec_off;
    const size_t mat_base = (a.grp_mat_off ? (size_t) a.grp_mat_off[g] : a.mat_off) + (size_t) m * a.up_off;
    const FitqExpertTailDev tl = fitq_expert_tail_dev(blob + vec_off, a.n_embd, a.n_ff);
    const float* s_row = (a.n_mats == 2) ? (m == 0 ? tl.gu_s_row : tl.gu_s_row + a.n_ff) : tl.dn_s_row;
    const float unit = (a.n_mats == 2) ? tl.unit_gu : tl.unit_d;
    const int kt_n = a.n_in / 16;
    const uint32_t* w_band = reinterpret_cast<const uint32_t*>(blob + mat_base) + (size_t) band * (size_t) kt_n * (size_t) T::W;
    float* y_base = a.out + (size_t) m * (size_t) a.cap_entries * (size_t) a.n_out;
    for (int t0 = e0; t0 < e1; t0 += 8) {
        fitq_band_gemm_warp<CodeIdx>(w_band, s_row + band * 16, unit, a.act.a, a.act.scale, a.act.bias,
                                     a.n_in, a.n_in, t0, e1 - t0, y_base, a.n_out, band * 16, smem[warp], lane);
    }
}

template <int CodeIdx>
__device__ __forceinline__ void fitq_dense_rows_stage(unsigned bx, unsigned by, unsigned tx, WarpTileSmem* smem,
                                                      FitqDenseRowsArgs a) {
    using T = FitqTraits<CodeIdx>;
    const int warp = (int) (tx >> 5);
    const int lane = (int) (tx & 31);
    const int t0 = (int) by * 8;
    if (t0 >= a.T) return;
    const int total_bands = (a.n_groups * a.n_out) / 16;
    const int band_global = (int) bx * kRowsWarps + warp;
    if (band_global >= total_bands) return;
    const int bands_per_group = a.n_out / 16;
    const int grp = band_global / bands_per_group;
    const int band_in_g = band_global % bands_per_group;
    const int kt_n = a.n_in / 16;
    const uint32_t* w_band = reinterpret_cast<const uint32_t*>(a.w) + (size_t) band_global * (size_t) kt_n * (size_t) T::W;
    const int8_t* a_grp = a.act.a + (size_t) grp * (size_t) a.n_in;
    const float* sc_grp = a.act.scale + (size_t) (grp * a.n_in / kHad);
    const float* b_grp = a.act.bias + (size_t) grp * (size_t) a.T;
    fitq_band_gemm_warp<CodeIdx>(w_band, a.s_row + band_global * 16, a.unit, a_grp, sc_grp, b_grp,
                                 a.n_in, a.act_stride_k, t0, a.T - t0, a.y, a.n_groups * a.n_out,
                                 grp * a.n_out + band_in_g * 16, smem[warp], lane);
}

__device__ __forceinline__ void plain8_dense_rows_stage(unsigned bx, unsigned by, unsigned tx, FitqDenseRowsArgs a) {
    const int warp = (int) (tx >> 5);
    const int lane = (int) (tx & 31);
    const int t0 = (int) by * 8;
    if (t0 >= a.T) return;
    const int total_bands = (a.n_groups * a.n_out) / 16;
    const int band_global = (int) bx * kRowsWarps + warp;
    if (band_global >= total_bands) return;
    const int bands_per_group = a.n_out / 16;
    const int grp = band_global / bands_per_group;
    const int band_in_g = band_global % bands_per_group;
    const uint8_t* w_band = a.w + (size_t) band_global * 16u * (size_t) a.n_in;
    const int8_t* a_grp = a.act.a + (size_t) grp * (size_t) a.n_in;
    const float* sc_grp = a.act.scale + (size_t) (grp * a.n_in / kHad);
    plain8_band_gemm_warp(w_band, a.s_row + band_global * 16, a_grp, sc_grp, a.n_in, a.act_stride_k,
                          t0, a.T - t0, a.y, a.n_groups * a.n_out, grp * a.n_out + band_in_g * 16, lane);
}

}  // namespace basalt::kernels::fitq_dev
