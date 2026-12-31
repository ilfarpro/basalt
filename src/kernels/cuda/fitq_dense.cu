// src/kernels/cuda/fitq_dense.cu - FITQ 2.0 dense and block-diagonal grouped GEMM host/kernel entry points.
#include "fitq_act.cuh"
#include "basalt/kernels/fitq_kernels.hpp"
#include "basalt/kernels/cpu/fitq_cpu.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>
#include <cstdlib>
#include <cstring>

namespace basalt::kernels {
namespace {

using fitq_dev::kHad;

constexpr size_t al256(size_t n) { return (n + 255u) & ~size_t(255u); }

void check_cuda(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// Grid: (n_groups * (n_in / 128), T), 128 threads.
__global__ void __launch_bounds__(kHad) fitq_dense_in_kernel(const float* __restrict__ x,
                                                             const uint32_t* __restrict__ sign_in,
                                                             bool do_rot,
                                                             int8_t* __restrict__ out_a,
                                                             float* __restrict__ out_scale,
                                                             int32_t* __restrict__ out_sum,
                                                             int n_in, int n_groups) {
    __shared__ float sm[kHad];
    __shared__ float red4[4];
    const int t = (int) blockIdx.y;
    const int blk_global = (int) blockIdx.x;
    const int blocks_per_grp = n_in / kHad;
    const int grp = blk_global / blocks_per_grp;
    const int blk = blk_global % blocks_per_grp;
    const int total_in = n_groups * n_in;
    const int total_blocks = n_groups * blocks_per_grp;
    fitq_dev::fitq_in_block_stage(x + (size_t) t * (size_t) total_in + (size_t) grp * (size_t) n_in,
                                  sign_in, do_rot, blk, (int) threadIdx.x, sm, red4,
                                  out_a + (size_t) t * (size_t) total_in + (size_t) grp * (size_t) n_in,
                                  out_scale + (size_t) t * (size_t) total_blocks + (size_t) grp * (size_t) blocks_per_grp,
                                  out_sum + (size_t) t * (size_t) total_blocks + (size_t) grp * (size_t) blocks_per_grp);
}

// Lays out bias as [n_groups][T] matching fitq_dense_rows_stage.
// Grid: ((T + 127) / 128, n_groups), 128 threads.
__global__ void __launch_bounds__(128) fitq_dense_bias_kernel(const float* __restrict__ scales,
                                                              const int32_t* __restrict__ sums,
                                                              float* __restrict__ out_bias,
                                                              int blocks_per_grp, int n_groups, int T) {
    const int t = (int) blockIdx.x * 128 + (int) threadIdx.x;
    if (t >= T) return;
    const int grp = (int) blockIdx.y;
    const int total_blocks = n_groups * blocks_per_grp;
    const size_t off = (size_t) t * (size_t) total_blocks + (size_t) grp * (size_t) blocks_per_grp;
    fitq_dev::fitq_bias_reduce_stage(scales + off, sums + off, blocks_per_grp,
                                     out_bias + (size_t) grp * (size_t) T + (size_t) t);
}

// In-place output unrotation for rot_out == 128: y[t][r] = sign_out[r] * H_128(y[t])[r].
// Grid: (n_out / 128, T), 128 threads.
__global__ void __launch_bounds__(kHad) fitq_dense_out_kernel(float* __restrict__ y,
                                                              const uint32_t* __restrict__ sign_out,
                                                              int n_out, int ld_y) {
    __shared__ float sm[kHad];
    const int t = (int) blockIdx.y;
    const int off = (int) blockIdx.x * kHad;
    const int tx = (int) threadIdx.x;
    float* yr = y + (size_t) t * (size_t) ld_y + off;
    sm[tx] = yr[tx];
    __syncthreads();
    fitq_dev::hadamard128_smem(sm, tx);
    yr[tx] = sm[tx] * (sign_out ? fitq_dev::sign_mul_dev(sign_out, off + tx) : 1.0f);
}

void run_dense_gemm(int type, const cpu::FitqMatHeader& hdr, const void* blob, const float* x, float* y,
                    int64_t group_in, int64_t group_out, int n_groups, int T, void* scratch, void* stream) {
    if (T <= 0 || n_groups <= 0) return;
    if (!cpu::fitq_dense_supported(type) || group_in <= 0 || group_out <= 0 ||
        group_in % kHad != 0 || group_out % 16 != 0 || T > 65535) {
        basalt::log::error("basalt", "fitq_dense_gemm: invalid config (type=%d, %lldx%lld, g=%d, T=%d)",
                           type, (long long) group_in, (long long) group_out, n_groups, T);
        std::exit(1);
    }
    if (hdr.magic != cpu::kFitqMatMagic) {
        basalt::log::error("basalt", "fitq_dense_gemm: bad magic 0x%08x", hdr.magic);
        std::exit(1);
    }
    const int64_t total_out = (int64_t) n_groups * group_out;
    const int64_t total_in = (int64_t) n_groups * group_in;
    const int blocks_per_grp = (int) (group_in / kHad);
    const int total_blocks = n_groups * blocks_per_grp;
    const uint8_t* bp = reinterpret_cast<const uint8_t*>(blob);
    const uint8_t* w = bp + sizeof(cpu::FitqMatHeader);
    const float* s_row = reinterpret_cast<const float*>(bp + cpu::fitq_dense_srow_off(type, group_in, total_out));
    const uint32_t* sign_in = (hdr.rot_in > 1)
        ? reinterpret_cast<const uint32_t*>(bp + cpu::fitq_dense_sign_in_off(type, group_in, total_out))
        : nullptr;
    const uint32_t* sign_out = (hdr.rot_out > 1)
        ? reinterpret_cast<const uint32_t*>(bp + cpu::fitq_dense_sign_out_off(type, group_in, total_out, hdr.rot_in))
        : nullptr;
    float unit = 1.0f;
    std::memcpy(&unit, &hdr.unit_bits, 4);

    uint8_t* p = reinterpret_cast<uint8_t*>(scratch);
    const size_t rows = (size_t) T;
    FitqActBuf act{};
    act.a = (int8_t*) p;
    p += al256(rows * (size_t) total_in);
    act.scale = (float*) p;
    p += al256(rows * (size_t) total_blocks * sizeof(float));
    int32_t* sum_a = (int32_t*) p;
    p += al256(rows * (size_t) total_blocks * sizeof(int32_t));
    act.bias = (float*) p;

    cudaStream_t s = (cudaStream_t) stream;
    fitq_dense_in_kernel<<<dim3((unsigned) total_blocks, (unsigned) T), kHad, 0, s>>>(
        x, sign_in, hdr.rot_in > 1, act.a, act.scale, sum_a, (int) group_in, n_groups);
    if (type != cpu::kFitqPlain8) {
        fitq_dense_bias_kernel<<<dim3((unsigned) ((T + 127) / 128), (unsigned) n_groups), 128, 0, s>>>(
            act.scale, sum_a, act.bias, blocks_per_grp, n_groups, T);
    }

    FitqDenseRowsArgs a{w, s_row, unit, act, y, (int) group_in, (int) group_out, n_groups, T, (int) total_in};
    if (!fitq_launch_dense_lo(type, a, stream) && !fitq_launch_dense_hi(type, a, stream)) {
        basalt::log::error("basalt", "fitq_dense_gemm: unsupported type %d", type);
        std::exit(1);
    }
    if (hdr.rot_out > 1) {
        if (total_out % kHad != 0) {
            basalt::log::error("basalt", "fitq_dense_gemm: rot_out=%u requires total_out %% 128 == 0 (%lld)",
                               hdr.rot_out, (long long) total_out);
            std::exit(1);
        }
        fitq_dense_out_kernel<<<dim3((unsigned) (total_out / kHad), (unsigned) T), kHad, 0, s>>>(
            y, sign_out, (int) total_out, (int) total_out);
    }
    check_cuda("fitq_dense_gemm");
}

}  // namespace

size_t fitq_dense_scratch_bytes(int64_t max_k, int max_rows) {
    if (max_k <= 0 || max_rows <= 0) return 0;
    const size_t r = (size_t) max_rows;
    const size_t nb = (size_t) ((max_k + kHad - 1) / kHad);
    // Reserve worst-case bias room for grouped matrices (up to 8 groups per row).
    return al256(r * (size_t) max_k) + al256(r * nb * sizeof(float)) +
           al256(r * nb * sizeof(int32_t)) + al256(r * 8u * sizeof(float));
}

void fitq_dense_gemm(int type, const cpu::FitqMatHeader& hdr, const void* blob, const float* x, float* y,
                     int64_t n_in, int64_t n_out, int T, void* scratch, void* stream) {
    run_dense_gemm(type, hdr, blob, x, y, n_in, n_out, 1, T, scratch, stream);
}

void fitq_dense_grouped_gemm(int type, const cpu::FitqMatHeader& hdr, const void* blob, const float* x, float* y,
                             int64_t group_in, int64_t group_out, int n_groups, int T, void* scratch, void* stream) {
    run_dense_gemm(type, hdr, blob, x, y, group_in, group_out, n_groups, T, scratch, stream);
}

}  // namespace basalt::kernels
