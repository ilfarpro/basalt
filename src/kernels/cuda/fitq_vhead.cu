// src/kernels/cuda/fitq_vhead.cu - see include/basalt/kernels/fitq_vhead.hpp.
//
// Compiled WITHOUT --use_fast_math to match fitq_dense.cu / fitq_rows_hi.cu IEEE-754 arithmetic bit-for-bit.
#include "basalt/kernels/fitq_vhead.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/fitq_kernels.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "fitq_common.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace basalt::kernels {
namespace {

using fitq_dev::kHad;
using fitq_dev::mma_s8_m16n8k32;

constexpr int WARP = 32;
constexpr int VHIST = 1024;          // bins per column of the disjoint-chunk maximum histogram
constexpr float VBIN = 8.0f;         // bins per logit unit, centred on zero
constexpr int VRESCORE = 512;        // threads of a rescoring block (16 warps)
constexpr int VLIST = 8 * VRESCORE;  // candidate list per block (4096 rows: two 2048-row steps max)
constexpr float VDELTA = 5.5f;       // rescored: within this of the column's 64th best (approximate) logit
constexpr int VKEEP = 64;            // the sampler's widest narrow list
constexpr int VTARGET = 2048;        // target disjoint tile-group maxima in the histogram (independent of SM count)

// Per-16-row-band, per-128-K-block bit-plane byte sizes (sum = 768 + 1280 = 2048 B = 16 * 128 B).
constexpr size_t kHi3B76Bytes = 32 * sizeof(uint4);   // 512 B
constexpr size_t kHi3B5Bytes = 32 * sizeof(uint2);    // 256 B
constexpr size_t kHi3BlkBytes = kHi3B76Bytes + kHi3B5Bytes;   // 768 B (37.5% BW)
constexpr size_t kLo5B41Bytes = 32 * sizeof(uint4);   // 512 B each (x2)
constexpr size_t kLo5B0Bytes = 32 * sizeof(uint2);    // 256 B
constexpr size_t kLo5BlkBytes = 2 * kLo5B41Bytes + kLo5B0Bytes;   // 1280 B (62.5% BW)

__host__ __device__ constexpr int v_blocks(int n_in) { return n_in / kHad; }
__host__ __device__ constexpr int v_warps(int n_in) { return n_in >= 4096 ? 8 : 4; }
__host__ __device__ constexpr int v_bpw(int n_in) { return v_blocks(n_in) / v_warps(n_in); }

struct VScratch {   // the scoring kernel's last block leaves its part zeroed for the next call
    unsigned hist[kFitqVheadMaxCols][VHIST];
    float thr[kFitqVheadMaxCols];
    unsigned done_score;
};

__host__ __device__ inline bool shape_ok(int n_in, int n_out) {
    return (n_in == 2048 || n_in == 2560 || n_in == 4096 || n_in == 5120) && n_out > 0 && n_out % 16 == 0 &&
           n_out <= (1 << 18);
}

int cur_device() {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) {
        basalt::log::error("basalt", "fitq_vhead: device %d out of range", dev);
        std::abort();
    }
    return dev;
}

std::mutex& vhead_mutex() {
    static std::mutex m;
    return m;
}

void check_cuda(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// One block of 256 threads per 16-row band: loads raw [16][n_in] uint8 band into shared memory, then repacks it
// in place into [n_blocks * hi3(768B)][n_blocks * lo5(1280B)].
template <int N_IN>
__global__ void __launch_bounds__(256) fitq_plain8_vpack_kernel(uint8_t* __restrict__ w) {
    constexpr int NB = v_blocks(N_IN);
    constexpr size_t kBandBytes = 16u * (size_t) N_IN;
    extern __shared__ __align__(16) uint8_t sbuf[];
    uint8_t* band = w + (size_t) blockIdx.x * kBandBytes;
    const uint4* src = reinterpret_cast<const uint4*>(band);
    uint4* dst = reinterpret_cast<uint4*>(sbuf);
    for (int i = threadIdx.x; i < (int) (kBandBytes / 16u); i += blockDim.x) dst[i] = src[i];
    __syncthreads();
    for (int idx = threadIdx.x; idx < NB * 32; idx += blockDim.x) {
        const int blk = idx >> 5;
        const int lane = idx & 31;
        const int gid = lane >> 2;
        const int tid = lane & 3;
        const int kblk = blk * kHad;
        uint32_t b76_w[4];
        uint32_t w1[4];
        uint32_t lo[4];
        uint32_t hi[4];
        uint32_t w0[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int k0 = kblk + p * 32;
            const uint32_t u0 = *reinterpret_cast<const uint32_t*>(sbuf + (size_t) gid * N_IN + k0 + 4 * tid);
            const uint32_t u1 = *reinterpret_cast<const uint32_t*>(sbuf + (size_t) (gid + 8) * N_IN + k0 + 4 * tid);
            const uint32_t u2 = *reinterpret_cast<const uint32_t*>(sbuf + (size_t) gid * N_IN + k0 + 16 + 4 * tid);
            const uint32_t u3 = *reinterpret_cast<const uint32_t*>(sbuf + (size_t) (gid + 8) * N_IN + k0 + 16 + 4 * tid);
            b76_w[p] = ((u0 >> 6) & 0x03030303u) | (((u1 >> 6) & 0x03030303u) << 2) |
                       (((u2 >> 6) & 0x03030303u) << 4) | (((u3 >> 6) & 0x03030303u) << 6);
            w1[p] = ((u0 >> 5) & 0x01010101u) | (((u1 >> 5) & 0x01010101u) << 1) |
                    (((u2 >> 5) & 0x01010101u) << 2) | (((u3 >> 5) & 0x01010101u) << 3);
            lo[p] = ((u0 >> 1) & 0x0F0F0F0Fu) | (((u1 >> 1) & 0x0F0F0F0Fu) << 4);
            hi[p] = ((u2 >> 1) & 0x0F0F0F0Fu) | (((u3 >> 1) & 0x0F0F0F0Fu) << 4);
            w0[p] = (u0 & 0x01010101u) | ((u1 & 0x01010101u) << 1) |
                    ((u2 & 0x01010101u) << 2) | ((u3 & 0x01010101u) << 3);
        }
        uint8_t* hi3_blk = band + (size_t) blk * kHi3BlkBytes;
        reinterpret_cast<uint4*>(hi3_blk)[lane] = make_uint4(b76_w[0], b76_w[1], b76_w[2], b76_w[3]);
        reinterpret_cast<uint2*>(hi3_blk + kHi3B76Bytes)[lane] = make_uint2(w1[0] | (w1[1] << 4), w1[2] | (w1[3] << 4));
        uint8_t* lo5_blk = band + (size_t) NB * kHi3BlkBytes + (size_t) blk * kLo5BlkBytes;
        reinterpret_cast<uint4*>(lo5_blk)[lane] = make_uint4(lo[0], hi[0], lo[1], hi[1]);
        reinterpret_cast<uint4*>(lo5_blk + kLo5B41Bytes)[lane] = make_uint4(lo[2], hi[2], lo[3], hi[3]);
        reinterpret_cast<uint2*>(lo5_blk + 2 * kLo5B41Bytes)[lane] =
            make_uint2(w0[0] | (w0[1] << 4), w0[2] | (w0[3] << 4));
    }
}

__device__ __forceinline__ void unpack_hi3_a(uint32_t w76, uint32_t w5_4, uint32_t (&a)[4]) {
    a[0] = ((w76 & 0x03030303u) << 1) | (w5_4 & 0x01010101u);
    a[1] = (((w76 >> 2) & 0x03030303u) << 1) | ((w5_4 >> 1) & 0x01010101u);
    a[2] = (((w76 >> 4) & 0x03030303u) << 1) | ((w5_4 >> 2) & 0x01010101u);
    a[3] = (((w76 >> 6) & 0x03030303u) << 1) | ((w5_4 >> 3) & 0x01010101u);
}

__device__ __forceinline__ void unpack_exact_a(uint32_t w76, uint32_t w5_4, uint32_t lo, uint32_t hi, uint32_t w0_4,
                                               uint32_t (&a)[4]) {
    a[0] = (((w76 & 0x03030303u) << 6) | ((w5_4 & 0x01010101u) << 5) | ((lo & 0x0F0F0F0Fu) << 1) |
            (w0_4 & 0x01010101u)) ^ 0x80808080u;
    a[1] = ((((w76 >> 2) & 0x03030303u) << 6) | (((w5_4 >> 1) & 0x01010101u) << 5) | (((lo >> 4) & 0x0F0F0F0Fu) << 1) |
            ((w0_4 >> 1) & 0x01010101u)) ^ 0x80808080u;
    a[2] = ((((w76 >> 4) & 0x03030303u) << 6) | (((w5_4 >> 2) & 0x01010101u) << 5) | ((hi & 0x0F0F0F0Fu) << 1) |
            ((w0_4 >> 2) & 0x01010101u)) ^ 0x80808080u;
    a[3] = ((((w76 >> 6) & 0x03030303u) << 6) | (((w5_4 >> 3) & 0x01010101u) << 5) | (((hi >> 4) & 0x0F0F0F0Fu) << 1) |
            ((w0_4 >> 3) & 0x01010101u)) ^ 0x80808080u;
}

template <int NC>
__device__ __forceinline__ void emit_vscore_max(float& vmax, int lane, int ocol, VScratch* vs) {
#pragma unroll
    for (int o = 8; o; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
    if ((lane & 15) == 0 && ocol < NC && vmax > __int_as_float(0xff800000)) {
        const int bin = min(VHIST - 1, max(0, (int) floorf(vmax * VBIN) + VHIST / 2));
        atomicAdd(&vs->hist[ocol][bin], 1u);
    }
    vmax = __int_as_float(0xff800000);
}

__device__ __forceinline__ void emit_vscore_wide_max(float (&vmax_s)[kFitqVheadMaxCols][16], int nslabs, int ncols,
                                                     int lane, int orow, int ocol, VScratch* vs) {
    for (int sl = 0; sl < nslabs; ++sl) {
        const int col = sl * 8 + ocol;
        float vm = (ocol < 8 && col < ncols) ? vmax_s[col][orow] : __int_as_float(0xff800000);
#pragma unroll
        for (int o = 8; o; o >>= 1) vm = fmaxf(vm, __shfl_xor_sync(0xffffffffu, vm, o));
        if ((lane & 15) == 0 && ocol < 8 && col < ncols && vm > __int_as_float(0xff800000)) {
            const int bin = min(VHIST - 1, max(0, (int) floorf(vm * VBIN) + VHIST / 2));
            atomicAdd(&vs->hist[col][bin], 1u);
        }
        if (ocol < 8 && col < ncols) vmax_s[col][orow] = __int_as_float(0xff800000);
    }
}

template <int WARPS>
__device__ __forceinline__ void finalize_thresholds(int ncols, int warp, int lane, VScratch* vs) {
    for (int c = warp; c < ncols; c += WARPS) {
        unsigned v[VHIST / 32], tot[VHIST / 32];
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) v[i] = __ldcg(&vs->hist[c][i * 32 + lane]);
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) tot[i] = __reduce_add_sync(0xffffffffu, v[i]);
        unsigned run = 0, row_v = 0;
        int row = -1;
#pragma unroll
        for (int i = VHIST / 32 - 1; i >= 0; --i)
            if (row < 0) {
                if (run + tot[i] >= (unsigned) VKEEP) { row = i; row_v = v[i]; }
                else run += tot[i];
            }
        int bin = -1;
        if (row >= 0) {
            unsigned suf = row_v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xffffffffu, run + suf >= (unsigned) VKEEP);
            bin = row * 32 + 31 - __clz((int) m);
        }
        if (lane == 0)
            vs->thr[c] = bin > 0 ? (float) (bin - VHIST / 2) / VBIN - VDELTA : __int_as_float(0xff800000);
        for (int i = lane; i < VHIST; i += 32) vs->hist[c][i] = 0u;
    }
}

// Persistent hi3 scoring kernel for 1..8 columns. Reads only the hi3 region (37.5% BW).
template <int N_IN, int NC>
__global__ void __launch_bounds__(v_warps(N_IN) * WARP)
fitq_plain8_vscore_kernel(const uint8_t* __restrict__ w, const float* __restrict__ s_row, float unit,
                          FitqActBuf act, float* __restrict__ y, int n_out, VScratch* __restrict__ vs,
                          const int* __restrict__ col_from) {
    constexpr int NB = v_blocks(N_IN);
    constexpr int WARPS = v_warps(N_IN);
    constexpr int BPW = v_bpw(N_IN);
    constexpr int THREADS = WARPS * WARP;
    constexpr size_t kBandBytes = 16u * (size_t) N_IN;
    __shared__ float xs[NB][8];
    __shared__ float xb[8];
    __shared__ float red[WARPS][16][9];
    __shared__ bool last;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, t = lane & 3;
    const int n_tiles = n_out / 16;
    int tile = blockIdx.x;
    uint4 cw76[BPW], nw76[BPW];
    uint2 cw5[BPW], nw5[BPW];
    if (tile < n_tiles) {
        const uint8_t* hi3_band = w + (size_t) tile * kBandBytes;
#pragma unroll
        for (int j = 0; j < BPW; ++j) {
            const uint8_t* blk_p = hi3_band + (size_t) (warp * BPW + j) * kHi3BlkBytes;
            cw76[j] = __ldcs(reinterpret_cast<const uint4*>(blk_p) + lane);
            cw5[j] = __ldcs(reinterpret_cast<const uint2*>(blk_p + kHi3B76Bytes) + lane);
        }
    }
    pdl_wait();
    if (col_from != nullptr && *(volatile const int*) col_from >= NC) return;
    for (int i = tid; i < NB * NC; i += THREADS) {
        const int b = i / NC, c = i % NC;
        xs[b][c] = act.scale[(size_t) c * NB + b];
    }
    if (tid < NC) {
        float acc_b = 0.0f;
        const float* sc = act.scale + (size_t) tid * NB;
        const int32_t* sa = act.sum_a + (size_t) tid * NB;
        for (int b = 0; b < NB; ++b) acc_b = fmaf(sc[b], (float) sa[b], acc_b);
        xb[tid] = acc_b;
    }
    uint32_t bf[BPW][4][2];
    if (gid < NC) {
        const int8_t* ar = act.a + (size_t) gid * N_IN;
#pragma unroll
        for (int j = 0; j < BPW; ++j) {
            const int kblk = (warp * BPW + j) * kHad;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int k0 = kblk + p * 32;
                bf[j][p][0] = __ldg(reinterpret_cast<const uint32_t*>(ar + k0 + 4 * t));
                bf[j][p][1] = __ldg(reinterpret_cast<const uint32_t*>(ar + k0 + 16 + 4 * t));
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < BPW; ++j)
#pragma unroll
            for (int p = 0; p < 4; ++p) bf[j][p][0] = bf[j][p][1] = 0u;
    }
    __syncthreads();
    const int orow = tid & 15, ocol = tid >> 4;
    const int chunk = max(1, n_tiles / VTARGET);
    int sub = 0;
    float vmax = __int_as_float(0xff800000);
    for (; tile < n_tiles; tile += gridDim.x) {
        const int nt = tile + gridDim.x;
        if (nt < n_tiles) {
            const uint8_t* nh_band = w + (size_t) nt * kBandBytes;
#pragma unroll
            for (int j = 0; j < BPW; ++j) {
                const uint8_t* blk_p = nh_band + (size_t) (warp * BPW + j) * kHi3BlkBytes;
                nw76[j] = __ldcs(reinterpret_cast<const uint4*>(blk_p) + lane);
                nw5[j] = __ldcs(reinterpret_cast<const uint2*>(blk_p + kHi3B76Bytes) + lane);
            }
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < BPW; ++j) {
            const int b = warp * BPW + j;
            const uint32_t w76[4] = {cw76[j].x, cw76[j].y, cw76[j].z, cw76[j].w};
            int32_t isum[4] = {0, 0, 0, 0};
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t w5_4 = ((p < 2 ? cw5[j].x : cw5[j].y) >> ((p & 1) * 4)) & 0x0F0F0F0Fu;
                uint32_t a[4];
                unpack_hi3_a(w76[p], w5_4, a);
                mma_s8_m16n8k32(isum, a, bf[j][p][0], bf[j][p][1]);
            }
            const float s0 = (t * 2 + 0 < NC) ? xs[b][t * 2 + 0] : 0.0f;
            const float s1 = (t * 2 + 1 < NC) ? xs[b][t * 2 + 1] : 0.0f;
            acc[0] = fmaf((float) isum[0], s0, acc[0]);
            acc[1] = fmaf((float) isum[1], s1, acc[1]);
            acc[2] = fmaf((float) isum[2], s0, acc[2]);
            acc[3] = fmaf((float) isum[3], s1, acc[3]);
        }
        red[warp][gid][2 * t] = acc[0];
        red[warp][gid][2 * t + 1] = acc[1];
        red[warp][gid + 8][2 * t] = acc[2];
        red[warp][gid + 8][2 * t + 1] = acc[3];
        __syncthreads();
        if (ocol < NC) {
            float sum = red[0][orow][ocol];
#pragma unroll
            for (int w_i = 1; w_i < WARPS; ++w_i) sum += red[w_i][orow][ocol];
            const float sr = __ldg(s_row + (size_t) tile * 16 + orow) * unit;
            const float v = sr * fmaf(32.0f, sum, -112.5f * xb[ocol]);
            y[(size_t) ocol * n_out + (size_t) tile * 16 + orow] = v;
            vmax = fmaxf(vmax, v);
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < BPW; ++j) { cw76[j] = nw76[j]; cw5[j] = nw5[j]; }
        if (++sub == chunk) {
            emit_vscore_max<NC>(vmax, lane, ocol, vs);
            sub = 0;
        }
    }
    if (sub > 0) emit_vscore_max<NC>(vmax, lane, ocol, vs);
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicInc(&vs->done_score, gridDim.x - 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    finalize_thresholds<WARPS>(NC, warp, lane, vs);
}

// Persistent wide hi3 scoring kernel for 9..kFitqVheadMaxCols columns: reads each hi3 tile once per block and sweeps
// 8-column slabs over L2-resident FitqActBuf using the exact same grid, tile assignment, and histogram bins as NC<=8.
template <int N_IN>
__global__ void __launch_bounds__(v_warps(N_IN) * WARP)
fitq_plain8_vscore_wide_kernel(const uint8_t* __restrict__ w, const float* __restrict__ s_row, float unit,
                               FitqActBuf act, float* __restrict__ y, int n_out, int ncols,
                               VScratch* __restrict__ vs, const int* __restrict__ col_from) {
    constexpr int NB = v_blocks(N_IN);
    constexpr int WARPS = v_warps(N_IN);
    constexpr int BPW = v_bpw(N_IN);
    constexpr int THREADS = WARPS * WARP;
    constexpr size_t kBandBytes = 16u * (size_t) N_IN;
    __shared__ float xs[kFitqVheadMaxCols][NB];
    __shared__ float xb[kFitqVheadMaxCols];
    __shared__ float red[WARPS][16][9];
    __shared__ float vmax_s[kFitqVheadMaxCols][16];
    __shared__ bool last;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, t = lane & 3;
    const int n_tiles = n_out / 16;
    int tile = blockIdx.x;
    uint4 cw76[BPW], nw76[BPW];
    uint2 cw5[BPW], nw5[BPW];
    if (tile < n_tiles) {
        const uint8_t* hi3_band = w + (size_t) tile * kBandBytes;
#pragma unroll
        for (int j = 0; j < BPW; ++j) {
            const uint8_t* blk_p = hi3_band + (size_t) (warp * BPW + j) * kHi3BlkBytes;
            cw76[j] = __ldcs(reinterpret_cast<const uint4*>(blk_p) + lane);
            cw5[j] = __ldcs(reinterpret_cast<const uint2*>(blk_p + kHi3B76Bytes) + lane);
        }
    }
    pdl_wait();
    if (col_from != nullptr && *(volatile const int*) col_from >= ncols) return;
    const int nslabs = (ncols + 7) >> 3;
    const int orow = tid & 15, ocol = tid >> 4;
    for (int i = tid; i < ncols * NB; i += THREADS) {
        const int c = i / NB, b = i % NB;
        xs[c][b] = act.scale[(size_t) c * NB + b];
    }
    for (int c = tid; c < ncols; c += THREADS) {
        float acc_b = 0.0f;
        const float* sc = act.scale + (size_t) c * NB;
        const int32_t* sa = act.sum_a + (size_t) c * NB;
        for (int b = 0; b < NB; ++b) acc_b = fmaf(sc[b], (float) sa[b], acc_b);
        xb[c] = acc_b;
    }
    for (int i = tid; i < ncols * 16; i += THREADS) vmax_s[i >> 4][i & 15] = __int_as_float(0xff800000);
    __syncthreads();
    const int chunk = max(1, n_tiles / VTARGET);
    int sub = 0;
    for (; tile < n_tiles; tile += gridDim.x) {
        const int nt = tile + gridDim.x;
        if (nt < n_tiles) {
            const uint8_t* nh_band = w + (size_t) nt * kBandBytes;
#pragma unroll
            for (int j = 0; j < BPW; ++j) {
                const uint8_t* blk_p = nh_band + (size_t) (warp * BPW + j) * kHi3BlkBytes;
                nw76[j] = __ldcs(reinterpret_cast<const uint4*>(blk_p) + lane);
                nw5[j] = __ldcs(reinterpret_cast<const uint2*>(blk_p + kHi3B76Bytes) + lane);
            }
        }
        const float sr_o = (ocol < 8) ? (__ldg(s_row + (size_t) tile * 16 + orow) * unit) : 0.0f;
        for (int sl = 0; sl < nslabs; ++sl) {
            const int c0 = sl * 8;
            const int col_g = c0 + gid;
            const bool valid_g = col_g < ncols;
            const int8_t* ar = valid_g ? (act.a + (size_t) col_g * N_IN) : nullptr;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < BPW; ++j) {
                const int b = warp * BPW + j;
                const int kblk = b * kHad;
                const uint32_t w76[4] = {cw76[j].x, cw76[j].y, cw76[j].z, cw76[j].w};
                int32_t isum[4] = {0, 0, 0, 0};
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint32_t w5_4 = ((p < 2 ? cw5[j].x : cw5[j].y) >> ((p & 1) * 4)) & 0x0F0F0F0Fu;
                    uint32_t a[4];
                    unpack_hi3_a(w76[p], w5_4, a);
                    uint32_t b0 = 0u, b1 = 0u;
                    if (valid_g) {
                        const int k0 = kblk + p * 32;
                        b0 = __ldg(reinterpret_cast<const uint32_t*>(ar + k0 + 4 * t));
                        b1 = __ldg(reinterpret_cast<const uint32_t*>(ar + k0 + 16 + 4 * t));
                    }
                    mma_s8_m16n8k32(isum, a, b0, b1);
                }
                const float s0 = (c0 + t * 2 + 0 < ncols) ? xs[c0 + t * 2 + 0][b] : 0.0f;
                const float s1 = (c0 + t * 2 + 1 < ncols) ? xs[c0 + t * 2 + 1][b] : 0.0f;
                acc[0] = fmaf((float) isum[0], s0, acc[0]);
                acc[1] = fmaf((float) isum[1], s1, acc[1]);
                acc[2] = fmaf((float) isum[2], s0, acc[2]);
                acc[3] = fmaf((float) isum[3], s1, acc[3]);
            }
            red[warp][gid][2 * t] = acc[0];
            red[warp][gid][2 * t + 1] = acc[1];
            red[warp][gid + 8][2 * t] = acc[2];
            red[warp][gid + 8][2 * t + 1] = acc[3];
            __syncthreads();
            if (ocol < 8 && c0 + ocol < ncols) {
                float sum = red[0][orow][ocol];
#pragma unroll
                for (int w_i = 1; w_i < WARPS; ++w_i) sum += red[w_i][orow][ocol];
                const float v = sr_o * fmaf(32.0f, sum, -112.5f * xb[c0 + ocol]);
                y[(size_t) (c0 + ocol) * n_out + (size_t) tile * 16 + orow] = v;
                vmax_s[c0 + ocol][orow] = fmaxf(vmax_s[c0 + ocol][orow], v);
            }
            __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < BPW; ++j) { cw76[j] = nw76[j]; cw5[j] = nw5[j]; }
        if (++sub == chunk) {
            emit_vscore_wide_max(vmax_s, nslabs, ncols, lane, orow, ocol, vs);
            sub = 0;
        }
    }
    if (sub > 0) emit_vscore_wide_max(vmax_s, nslabs, ncols, lane, orow, ocol, vs);
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicInc(&vs->done_score, gridDim.x - 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    finalize_thresholds<WARPS>(ncols, warp, lane, vs);
}

// Exact rescoring of surviving rows in 8-column slabs: deduplicates rows across columns in each slab so each
// surviving row's hi3+lo5 weights are read once. Sub-warp sw (0..3) sums K-blocks blk = sw, sw+4, ..., matching
// fitq_plain8_dec_kernel<false>'s exact per-warp and cross-warp reduction order bit-for-bit.
template <int N_IN>
__global__ void __launch_bounds__(VRESCORE)
fitq_plain8_vrescore_kernel(const uint8_t* __restrict__ w, const float* __restrict__ s_row, float unit,
                            FitqActBuf act, float* __restrict__ y, int n_out, int ncols,
                            const VScratch* __restrict__ vs, const int* __restrict__ col_from) {
    constexpr int NB = v_blocks(N_IN);
    constexpr int XI = N_IN / 4;
    constexpr size_t kBandBytes = 16u * (size_t) N_IN;
    const int slab_max = ncols < 8 ? ncols : 8;
    extern __shared__ __align__(16) uint8_t smem[];
    int* sx_i = reinterpret_cast<int*>(smem);
    float* ssc = reinterpret_cast<float*>(sx_i + (size_t) slab_max * XI);
    uint32_t* list = reinterpret_cast<uint32_t*>(ssc + (size_t) slab_max * NB);
    __shared__ float thr[8];
    __shared__ float warp_acc[VRESCORE / 32][4][8];
    __shared__ unsigned count;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int sw = lane >> 3, sl = lane & 7, half_p = sl >> 2, t = sl & 3;
    pdl_wait();
    const int cf = col_from != nullptr ? max(0, *(volatile const int*) col_from) : 0;
    if (cf >= ncols) return;
    const int n4 = n_out / 4;
    constexpr int step = VRESCORE;
    for (int c0 = (cf / 8) * 8; c0 < ncols; c0 += 8) {
        const int sc = min(8, ncols - c0);
        const int sc_from = max(0, cf - c0);
        const int* a_src = reinterpret_cast<const int*>(act.a + (size_t) c0 * N_IN);
        for (int i = tid; i < sc * XI; i += blockDim.x) sx_i[i] = __ldg(a_src + i);
        const float* sc_src = act.scale + (size_t) c0 * NB;
        for (int i = tid; i < sc * NB; i += blockDim.x) ssc[i] = __ldg(sc_src + i);
        if (tid < sc) thr[tid] = __ldcg(&vs->thr[c0 + tid]);
        if (tid == 0) count = 0u;
        __syncthreads();
        for (int r40 = blockIdx.x * step; r40 < n4; r40 += gridDim.x * step) {
            const int r4 = r40 + tid;
            uint32_t m[4] = {0u, 0u, 0u, 0u};
            if (r4 < n4) {
                for (int cc = sc_from; cc < sc; ++cc) {
                    const float4 v = __ldcg(reinterpret_cast<const float4*>(y + (size_t) (c0 + cc) * n_out) + r4);
                    const float th = thr[cc];
                    const uint32_t bit = 1u << cc;
                    if (v.x >= th) m[0] |= bit;
                    if (v.y >= th) m[1] |= bit;
                    if (v.z >= th) m[2] |= bit;
                    if (v.w >= th) m[3] |= bit;
                }
            }
            const int cnt = (m[0] != 0u) + (m[1] != 0u) + (m[2] != 0u) + (m[3] != 0u);
            int pre = cnt;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int u = __shfl_up_sync(0xffffffffu, pre, o);
                if (lane >= o) pre += u;
            }
            const int wtot = __shfl_sync(0xffffffffu, pre, 31);
            bool full = false;
            if (wtot > 0) {
                unsigned base = 0;
                if (lane == 31) base = atomicAdd(&count, (unsigned) wtot);
                base = __shfl_sync(0xffffffffu, base, 31);
                full = base + (unsigned) wtot > (unsigned) (VLIST - 4 * step);
                base += (unsigned) (pre - cnt);
#pragma unroll
                for (int b = 0; b < 4; ++b)
                    if (m[b] != 0u) list[base++] = (m[b] << 18) | (uint32_t) (4 * r4 + b);
            }
            if (__syncthreads_or(full) || r40 + gridDim.x * step >= n4) {
                const unsigned n = count;
                for (unsigned idx = (unsigned) warp; idx < n; idx += VRESCORE / 32) {
                    const uint32_t e = list[idx];
                    const int r = (int) (e & 0x3ffffu);
                    const uint32_t col_mask = e >> 18;
                    const int band = r >> 4;
                    const int hi8 = (r & 15) >> 3;
                    const int mma_lane = (r & 7) * 4 + t;
                    const int m = 2 * half_p + hi8;
                    const uint8_t* hi3_band = w + (size_t) band * kBandBytes;
                    const uint8_t* lo5_band = hi3_band + (size_t) NB * kHi3BlkBytes;
                    if (sl == 0) {
                        uint32_t cm0 = col_mask;
                        while (cm0 != 0u) {
                            const int cc = __ffs((int) cm0) - 1;
                            cm0 &= cm0 - 1u;
                            warp_acc[warp][sw][cc] = 0.0f;
                        }
                    }
                    for (int blk = sw; blk < NB; blk += 4) {
                        const uint8_t* h3 = hi3_band + (size_t) blk * kHi3BlkBytes;
                        const uint8_t* l5 = lo5_band + (size_t) blk * kLo5BlkBytes;
                        const uint4 b76 = __ldg(reinterpret_cast<const uint4*>(h3) + mma_lane);
                        const uint2 b5 = __ldg(reinterpret_cast<const uint2*>(h3 + kHi3B76Bytes) + mma_lane);
                        const uint4 b41_0 = __ldg(reinterpret_cast<const uint4*>(l5) + mma_lane);
                        const uint4 b41_1 = __ldg(reinterpret_cast<const uint4*>(l5 + kLo5B41Bytes) + mma_lane);
                        const uint2 b0 = __ldg(reinterpret_cast<const uint2*>(l5 + 2 * kLo5B41Bytes) + mma_lane);
                        const uint32_t b76_arr[4] = {b76.x, b76.y, b76.z, b76.w};
                        const uint32_t b41_arr[4] = {
                            half_p ? b41_0.y : b41_0.x,
                            half_p ? b41_0.w : b41_0.z,
                            half_p ? b41_1.y : b41_1.x,
                            half_p ? b41_1.w : b41_1.z,
                        };
                        uint32_t w4[4];
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const uint32_t b5_p = ((p < 2 ? b5.x : b5.y) >> ((p & 1) * 4)) & 0x0F0F0F0Fu;
                            const uint32_t b41_p = (b41_arr[p] >> (4 * hi8)) & 0x0F0F0F0Fu;
                            const uint32_t b0_p = ((p < 2 ? b0.x : b0.y) >> ((p & 1) * 4)) & 0x0F0F0F0Fu;
                            w4[p] = ((((b76_arr[p] >> (2 * m)) & 0x03030303u) << 6) |
                                     (((b5_p >> m) & 0x01010101u) << 5) |
                                     (b41_p << 1) |
                                     ((b0_p >> m) & 0x01010101u)) ^ 0x80808080u;
                        }
                        uint32_t cm = col_mask;
                        while (cm != 0u) {
                            const int cc = __ffs((int) cm) - 1;
                            cm &= cm - 1u;
                            const int* xp = sx_i + (size_t) cc * XI + blk * 32 + half_p * 4 + t;
                            int isum = 0;
                            isum = DP4A((int) w4[0], xp[0], isum);
                            isum = DP4A((int) w4[1], xp[8], isum);
                            isum = DP4A((int) w4[2], xp[16], isum);
                            isum = DP4A((int) w4[3], xp[24], isum);
#pragma unroll
                            for (int o = 4; o; o >>= 1) isum += __shfl_xor_sync(0xffffffffu, isum, o);
                            if (sl == 0) {
                                warp_acc[warp][sw][cc] =
                                    fmaf((float) isum, ssc[(size_t) cc * NB + blk], warp_acc[warp][sw][cc]);
                            }
                        }
                    }
                    __syncwarp();
                    if (lane == 0) {
                        const float sr = __ldg(s_row + r) * unit;
                        uint32_t cm = col_mask;
                        while (cm != 0u) {
                            const int cc = __ffs((int) cm) - 1;
                            cm &= cm - 1u;
                            float sum = warp_acc[warp][0][cc] + warp_acc[warp][1][cc];
                            sum += warp_acc[warp][2][cc];
                            sum += warp_acc[warp][3][cc];
                            y[(size_t) (c0 + cc) * n_out + r] = sr * sum;
                        }
                    }
                }
                __syncthreads();
                if (tid == 0) count = 0u;
                __syncthreads();
            }
        }
    }
}

// Exact full-vocab kernel on an in-place packed hi3+lo5 blob: 4 warps/CTA, blk = warp; blk < NB; blk += 4,
// red[3][32][4] warp-0 reduction — bitwise-identical to fitq_plain8_dec_kernel<false>.
template <int N_IN>
__global__ void __launch_bounds__(128)
fitq_plain8_vexact_dec_kernel(const uint8_t* __restrict__ w, const float* __restrict__ s_row, float unit,
                              FitqActBuf act, float* __restrict__ y, int n_out, int ncols) {
    constexpr int NB = v_blocks(N_IN);
    constexpr size_t kBandBytes = 16u * (size_t) N_IN;
    __shared__ float red[3][32][4];
    pdl_wait();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, t = lane & 3;
    const int band = blockIdx.x;
    const int t0 = blockIdx.y * 8;
    if (t0 >= ncols) return;
    const int valid_tok = min(8, ncols - t0);
    const bool tok_ok = (gid < valid_tok);
    const uint8_t* hi3_band = w + (size_t) band * kBandBytes;
    const uint8_t* lo5_band = hi3_band + (size_t) NB * kHi3BlkBytes;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int blk = warp; blk < NB; blk += 4) {
        const uint8_t* h3 = hi3_band + (size_t) blk * kHi3BlkBytes;
        const uint8_t* l5 = lo5_band + (size_t) blk * kLo5BlkBytes;
        const uint4 b76 = __ldg(reinterpret_cast<const uint4*>(h3) + lane);
        const uint2 b5 = __ldg(reinterpret_cast<const uint2*>(h3 + kHi3B76Bytes) + lane);
        const uint4 b41_0 = __ldg(reinterpret_cast<const uint4*>(l5) + lane);
        const uint4 b41_1 = __ldg(reinterpret_cast<const uint4*>(l5 + kLo5B41Bytes) + lane);
        const uint2 b0 = __ldg(reinterpret_cast<const uint2*>(l5 + 2 * kLo5B41Bytes) + lane);
        const uint32_t b76_arr[4] = {b76.x, b76.y, b76.z, b76.w};
        int32_t isum[4] = {0, 0, 0, 0};
        const int kblk = blk * kHad;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t w5_4 = ((p < 2 ? b5.x : b5.y) >> ((p & 1) * 4)) & 0x0F0F0F0Fu;
            const uint32_t w0_4 = ((p < 2 ? b0.x : b0.y) >> ((p & 1) * 4)) & 0x0F0F0F0Fu;
            const uint32_t lo = (p == 0 ? b41_0.x : (p == 1 ? b41_0.z : (p == 2 ? b41_1.x : b41_1.z)));
            const uint32_t hi = (p == 0 ? b41_0.y : (p == 1 ? b41_0.w : (p == 2 ? b41_1.y : b41_1.w)));
            uint32_t a[4];
            unpack_exact_a(b76_arr[p], w5_4, lo, hi, w0_4, a);
            uint32_t bx0 = 0u, bx1 = 0u;
            if (tok_ok) {
                const int8_t* ar = act.a + (size_t) (t0 + gid) * N_IN + kblk + p * 32;
                bx0 = *reinterpret_cast<const uint32_t*>(ar + t * 4);
                bx1 = *reinterpret_cast<const uint32_t*>(ar + 16 + t * 4);
            }
            mma_s8_m16n8k32(isum, a, bx0, bx1);
        }
        const float s0 = (t * 2 + 0 < valid_tok) ? act.scale[(size_t) (t0 + t * 2 + 0) * NB + blk] : 0.0f;
        const float s1 = (t * 2 + 1 < valid_tok) ? act.scale[(size_t) (t0 + t * 2 + 1) * NB + blk] : 0.0f;
        acc[0] = fmaf((float) isum[0], s0, acc[0]);
        acc[1] = fmaf((float) isum[1], s1, acc[1]);
        acc[2] = fmaf((float) isum[2], s0, acc[2]);
        acc[3] = fmaf((float) isum[3], s1, acc[3]);
    }
    if (warp > 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) red[warp - 1][lane][i] = acc[i];
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int w_i = 0; w_i < 3; ++w_i)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] += red[w_i][lane][i];
        const int r_base = band * 16;
        const float sc_r0 = __ldg(s_row + r_base + gid) * unit;
        const float sc_r1 = __ldg(s_row + r_base + gid + 8) * unit;
        if (t * 2 + 0 < valid_tok) {
            float* p0 = y + (size_t) (t0 + t * 2 + 0) * n_out + r_base + gid;
            *p0 = sc_r0 * acc[0];
            *(p0 + 8) = sc_r1 * acc[2];
        }
        if (t * 2 + 1 < valid_tok) {
            float* p1 = y + (size_t) (t0 + t * 2 + 1) * n_out + r_base + gid;
            *p1 = sc_r0 * acc[1];
            *(p1 + 8) = sc_r1 * acc[3];
        }
    }
}

// Weight-stationary exact kernel on an in-place packed hi3+lo5 blob: 4 warps/CTA, 1 band/warp, NT*8 cols/CTA.
// Reads each band's hi3+lo5 weights once per K-block and matches plain8_dense_ws_stage<NT> bit-for-bit.
template <int N_IN, int NT>
__global__ void __launch_bounds__(128)
fitq_plain8_vexact_ws_kernel(const uint8_t* __restrict__ w, const float* __restrict__ s_row, float unit,
                             FitqActBuf act, float* __restrict__ y, int n_out, int ncols) {
    constexpr int NB = v_blocks(N_IN);
    constexpr size_t kBandBytes = 16u * (size_t) N_IN;
    pdl_wait();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, t = lane & 3;
    const int band = (int) blockIdx.x * 4 + warp;
    const int t_base = (int) blockIdx.y * (8 * NT);
    if (band >= n_out / 16 || t_base >= ncols) return;
    const uint8_t* hi3_band = w + (size_t) band * kBandBytes;
    const uint8_t* lo5_band = hi3_band + (size_t) NB * kHi3BlkBytes;
    float acc[NT][4];
    int vtok[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
        vtok[nt] = max(0, min(8, ncols - (t_base + nt * 8)));
    }
    for (int blk = 0; blk < NB; ++blk) {
        const uint8_t* h3 = hi3_band + (size_t) blk * kHi3BlkBytes;
        const uint8_t* l5 = lo5_band + (size_t) blk * kLo5BlkBytes;
        const uint4 b76 = __ldg(reinterpret_cast<const uint4*>(h3) + lane);
        const uint2 b5 = __ldg(reinterpret_cast<const uint2*>(h3 + kHi3B76Bytes) + lane);
        const uint4 b41_0 = __ldg(reinterpret_cast<const uint4*>(l5) + lane);
        const uint4 b41_1 = __ldg(reinterpret_cast<const uint4*>(l5 + kLo5B41Bytes) + lane);
        const uint2 b0 = __ldg(reinterpret_cast<const uint2*>(l5 + 2 * kLo5B41Bytes) + lane);
        const uint32_t b76_arr[4] = {b76.x, b76.y, b76.z, b76.w};
        int32_t isum[NT][4];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) isum[nt][0] = isum[nt][1] = isum[nt][2] = isum[nt][3] = 0;
        const int kblk = blk * kHad;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t w5_4 = ((p < 2 ? b5.x : b5.y) >> ((p & 1) * 4)) & 0x0F0F0F0Fu;
            const uint32_t w0_4 = ((p < 2 ? b0.x : b0.y) >> ((p & 1) * 4)) & 0x0F0F0F0Fu;
            const uint32_t lo = (p == 0 ? b41_0.x : (p == 1 ? b41_0.z : (p == 2 ? b41_1.x : b41_1.z)));
            const uint32_t hi = (p == 0 ? b41_0.y : (p == 1 ? b41_0.w : (p == 2 ? b41_1.y : b41_1.w)));
            uint32_t a[4];
            unpack_exact_a(b76_arr[p], w5_4, lo, hi, w0_4, a);
            const int k0 = kblk + p * 32;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                uint32_t bx0 = 0u, bx1 = 0u;
                if (gid < vtok[nt]) {
                    const int8_t* ar = act.a + (size_t) (t_base + nt * 8 + gid) * N_IN + k0;
                    bx0 = *reinterpret_cast<const uint32_t*>(ar + t * 4);
                    bx1 = *reinterpret_cast<const uint32_t*>(ar + 16 + t * 4);
                }
                mma_s8_m16n8k32(isum[nt], a, bx0, bx1);
            }
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int t0 = t_base + nt * 8;
            const float s0 = (t * 2 + 0 < vtok[nt]) ? act.scale[(size_t) (t0 + t * 2 + 0) * NB + blk] : 0.0f;
            const float s1 = (t * 2 + 1 < vtok[nt]) ? act.scale[(size_t) (t0 + t * 2 + 1) * NB + blk] : 0.0f;
            acc[nt][0] = fmaf((float) isum[nt][0], s0, acc[nt][0]);
            acc[nt][1] = fmaf((float) isum[nt][1], s1, acc[nt][1]);
            acc[nt][2] = fmaf((float) isum[nt][2], s0, acc[nt][2]);
            acc[nt][3] = fmaf((float) isum[nt][3], s1, acc[nt][3]);
        }
    }
    const int r_base = band * 16;
    const float sc_r0 = __ldg(s_row + r_base + gid) * unit;
    const float sc_r1 = __ldg(s_row + r_base + gid + 8) * unit;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int t0 = t_base + nt * 8;
        if (t * 2 + 0 < vtok[nt]) {
            float* p0 = y + (size_t) (t0 + t * 2 + 0) * n_out + r_base + gid;
            *p0 = sc_r0 * acc[nt][0];
            *(p0 + 8) = sc_r1 * acc[nt][2];
        }
        if (t * 2 + 1 < vtok[nt]) {
            float* p1 = y + (size_t) (t0 + t * 2 + 1) * n_out + r_base + gid;
            *p1 = sc_r0 * acc[nt][1];
            *(p1 + 8) = sc_r1 * acc[nt][3];
        }
    }
}

template <int N_IN>
constexpr size_t vrescore_smem(int slab_max) {
    return (size_t) slab_max * ((size_t) N_IN + (size_t) v_blocks(N_IN) * sizeof(float)) +
           (size_t) VLIST * sizeof(uint32_t);
}
static_assert(vrescore_smem<5120>(8) + (VRESCORE / 32) * 4 * 8 * sizeof(float) <= 99u * 1024u,
              "max rescore total smem must fit within 99 KiB opt-in limit");

template <int N_IN>
void ensure_vpack_attr(int dev) {
    static std::atomic<bool> ready[64];
    if (ready[dev].load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(vhead_mutex());
    if (ready[dev].load(std::memory_order_relaxed)) return;
    const cudaError_t e = cudaFuncSetAttribute(
        fitq_plain8_vpack_kernel<N_IN>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) (16u * (size_t) N_IN));
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "fitq_plain8_vpack: shared-memory opt-in failed: %s", cudaGetErrorString(e));
        std::abort();
    }
    ready[dev].store(true, std::memory_order_release);
}

template <int N_IN>
int vscore_grid(int n_out) {
    static std::atomic<int> grid_max[64];
    const int dev = cur_device();
    int gm = grid_max[dev].load(std::memory_order_acquire);
    if (gm == 0) {
        int sms = 0, per_sm = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, fitq_plain8_vscore_kernel<N_IN, 8>,
                                                      v_warps(N_IN) * WARP, 0);
        gm = (sms > 0 ? sms : 1) * (per_sm > 0 ? per_sm : 1);
        grid_max[dev].store(gm, std::memory_order_release);
    }
    const int tiles = n_out / 16;
    return tiles < gm ? tiles : gm;
}

template <int N_IN, int NC>
void vscore_launch(const uint8_t* w, const float* s_row, float unit, FitqActBuf act, float* y, int n_out,
                   VScratch* vs, const int* col_from, cudaStream_t s) {
    const unsigned grid = (unsigned) vscore_grid<N_IN>(n_out);
    launch_pdl(fitq_plain8_vscore_kernel<N_IN, NC>, dim3(grid), dim3(v_warps(N_IN) * WARP), 0, s,
               w, s_row, unit, act, y, n_out, vs, col_from);
}

template <int N_IN>
void vhead_dispatch(const cpu::FitqMatHeader& hdr, const void* blob, const float* x, float* y, int n_out, int ncols,
                    void* act_scratch, VScratch* vs, const int* col_from, cudaStream_t s) {
    static int sms[64] = {};
    static std::atomic<bool> ready[64];
    const int dev = cur_device();
    if (!ready[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(vhead_mutex());
        if (!ready[dev].load(std::memory_order_relaxed)) {
            cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
            const cudaError_t ae = cudaFuncSetAttribute(
                fitq_plain8_vrescore_kernel<N_IN>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                (int) vrescore_smem<N_IN>(8));
            if (ae != cudaSuccess) {
                basalt::log::error("basalt", "fitq_plain8_vhead: shared-memory opt-in failed: %s",
                                   cudaGetErrorString(ae));
                std::abort();
            }
            if (sms[dev] <= 0) sms[dev] = 1;
            ready[dev].store(true, std::memory_order_release);
        }
    }
    fitq_dense_quantize_act(cpu::kFitqPlain8, hdr, blob, x, N_IN, n_out, ncols, act_scratch, s);
    FitqActBuf act = fitq_act_buf_at(act_scratch, N_IN, v_blocks(N_IN), ncols);
    const uint8_t* bp = reinterpret_cast<const uint8_t*>(blob);
    const uint8_t* w = bp + sizeof(cpu::FitqMatHeader);
    const float* s_row = reinterpret_cast<const float*>(bp + cpu::fitq_dense_srow_off(cpu::kFitqPlain8, N_IN, n_out));
    float unit = 1.0f;
    std::memcpy(&unit, &hdr.unit_bits, 4);
    switch (ncols) {
        case 1: vscore_launch<N_IN, 1>(w, s_row, unit, act, y, n_out, vs, col_from, s); break;
        case 2: vscore_launch<N_IN, 2>(w, s_row, unit, act, y, n_out, vs, col_from, s); break;
        case 3: vscore_launch<N_IN, 3>(w, s_row, unit, act, y, n_out, vs, col_from, s); break;
        case 4: vscore_launch<N_IN, 4>(w, s_row, unit, act, y, n_out, vs, col_from, s); break;
        case 5: vscore_launch<N_IN, 5>(w, s_row, unit, act, y, n_out, vs, col_from, s); break;
        case 6: vscore_launch<N_IN, 6>(w, s_row, unit, act, y, n_out, vs, col_from, s); break;
        case 7: vscore_launch<N_IN, 7>(w, s_row, unit, act, y, n_out, vs, col_from, s); break;
        case 8: vscore_launch<N_IN, 8>(w, s_row, unit, act, y, n_out, vs, col_from, s); break;
        default: {
            const unsigned grid = (unsigned) vscore_grid<N_IN>(n_out);
            launch_pdl(fitq_plain8_vscore_wide_kernel<N_IN>, dim3(grid), dim3(v_warps(N_IN) * WARP), 0, s,
                       w, s_row, unit, act, y, n_out, ncols, vs, col_from);
            break;
        }
    }
    const int slab_max = ncols < 8 ? ncols : 8;
    launch_pdl(fitq_plain8_vrescore_kernel<N_IN>, dim3((unsigned) sms[dev]), dim3(VRESCORE),
               vrescore_smem<N_IN>(slab_max), s, w, s_row, unit, act, y, n_out, ncols, (const VScratch*) vs, col_from);
}

template <int N_IN>
void vexact_dispatch(const cpu::FitqMatHeader& hdr, const void* blob, const void* act_scratch, float* y, int n_out,
                     int ncols, cudaStream_t s) {
    FitqActBuf act = fitq_act_buf_at(const_cast<void*>(act_scratch), N_IN, v_blocks(N_IN), ncols);
    const uint8_t* bp = reinterpret_cast<const uint8_t*>(blob);
    const uint8_t* w = bp + sizeof(cpu::FitqMatHeader);
    const float* s_row = reinterpret_cast<const float*>(bp + cpu::fitq_dense_srow_off(cpu::kFitqPlain8, N_IN, n_out));
    float unit = 1.0f;
    std::memcpy(&unit, &hdr.unit_bits, 4);
    const int n_bands = n_out / 16;
    if (ncols <= 8) {
        const dim3 grid((unsigned) n_bands, 1u);
        launch_pdl(fitq_plain8_vexact_dec_kernel<N_IN>, grid, dim3(128), 0, s, w, s_row, unit, act, y, n_out, ncols);
    } else if (ncols <= 32) {
        const dim3 grid((unsigned) ((n_bands + 3) / 4), (unsigned) ((ncols + 31) / 32));
        launch_pdl(fitq_plain8_vexact_ws_kernel<N_IN, 4>, grid, dim3(128), 0, s, w, s_row, unit, act, y, n_out, ncols);
    } else {
        const dim3 grid((unsigned) ((n_bands + 3) / 4), (unsigned) ((ncols + 63) / 64));
        launch_pdl(fitq_plain8_vexact_ws_kernel<N_IN, 8>, grid, dim3(128), 0, s, w, s_row, unit, act, y, n_out, ncols);
    }
}

template <int N_IN>
void vpack_dispatch(void* blob, int64_t n_out, cudaStream_t s) {
    const int dev = cur_device();
    ensure_vpack_attr<N_IN>(dev);
    uint8_t* w = reinterpret_cast<uint8_t*>(blob) + sizeof(cpu::FitqMatHeader);
    fitq_plain8_vpack_kernel<N_IN><<<(unsigned) (n_out / 16), 256, 16u * (size_t) N_IN, s>>>(w);
}

}  // namespace

bool fitq_plain8_vhead_supported(const cpu::FitqMatHeader& hdr, int n_in, int n_out, int ncols) {
    return hdr.magic == cpu::kFitqMatMagic && hdr.rot_out == 1 && hdr.groups == 1 && shape_ok(n_in, n_out) &&
           ncols >= 1 && ncols <= kFitqVheadMaxCols;
}

size_t fitq_plain8_vhead_scratch_bytes() { return sizeof(VScratch); }

void fitq_plain8_vpack(void* blob, const cpu::FitqMatHeader& hdr, int n_in, int64_t n_out, void* stream) {
    if (!blob || !fitq_plain8_vhead_supported(hdr, n_in, (int) n_out, 1) || n_out > (1 << 18)) {
        basalt::log::error("basalt", "fitq_plain8_vpack: unsupported shape (n_in %d, n_out %lld)",
                           n_in, (long long) n_out);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    switch (n_in) {
        case 2048: vpack_dispatch<2048>(blob, n_out, s); break;
        case 2560: vpack_dispatch<2560>(blob, n_out, s); break;
        case 4096: vpack_dispatch<4096>(blob, n_out, s); break;
        case 5120: vpack_dispatch<5120>(blob, n_out, s); break;
        default: std::exit(1);
    }
    check_cuda("fitq_plain8_vpack");
}

void fitq_plain8_vhead(const cpu::FitqMatHeader& hdr, const void* blob, const float* x, float* y, int n_in, int n_out,
                       int ncols, void* act_scratch, void* vhead_scratch, void* stream, const int* col_from) {
    if (!fitq_plain8_vhead_supported(hdr, n_in, n_out, ncols) || !blob || !x || !y || !act_scratch || !vhead_scratch) {
        basalt::log::error("basalt", "fitq_plain8_vhead: unsupported config (n_in %d, n_out %d, ncols %d)",
                           n_in, n_out, ncols);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    VScratch* vs = reinterpret_cast<VScratch*>(vhead_scratch);
    switch (n_in) {
        case 2048: vhead_dispatch<2048>(hdr, blob, x, y, n_out, ncols, act_scratch, vs, col_from, s); break;
        case 2560: vhead_dispatch<2560>(hdr, blob, x, y, n_out, ncols, act_scratch, vs, col_from, s); break;
        case 4096: vhead_dispatch<4096>(hdr, blob, x, y, n_out, ncols, act_scratch, vs, col_from, s); break;
        case 5120: vhead_dispatch<5120>(hdr, blob, x, y, n_out, ncols, act_scratch, vs, col_from, s); break;
        default: std::exit(1);
    }
    check_cuda("fitq_plain8_vhead");
}

void fitq_plain8_vexact_from_act(const cpu::FitqMatHeader& hdr, const void* blob, const void* act_scratch, float* y,
                                 int n_in, int n_out, int ncols, void* stream) {
    if (!blob || !act_scratch || !y || !fitq_plain8_vhead_supported(hdr, n_in, n_out, 1) || ncols < 1) {
        basalt::log::error("basalt", "fitq_plain8_vexact_from_act: unsupported config (n_in %d, n_out %d, ncols %d)",
                           n_in, n_out, ncols);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    switch (n_in) {
        case 2048: vexact_dispatch<2048>(hdr, blob, act_scratch, y, n_out, ncols, s); break;
        case 2560: vexact_dispatch<2560>(hdr, blob, act_scratch, y, n_out, ncols, s); break;
        case 4096: vexact_dispatch<4096>(hdr, blob, act_scratch, y, n_out, ncols, s); break;
        case 5120: vexact_dispatch<5120>(hdr, blob, act_scratch, y, n_out, ncols, s); break;
        default: std::exit(1);
    }
    check_cuda("fitq_plain8_vexact_from_act");
}

void fitq_plain8_vexact(const cpu::FitqMatHeader& hdr, const void* blob, const float* x, float* y, int n_in, int n_out,
                        int ncols, void* act_scratch, void* stream) {
    if (ncols <= 0) return;
    fitq_dense_quantize_act(cpu::kFitqPlain8, hdr, blob, x, n_in, n_out, ncols, act_scratch, stream);
    fitq_plain8_vexact_from_act(hdr, blob, act_scratch, y, n_in, n_out, ncols, stream);
}

}  // namespace basalt::kernels
