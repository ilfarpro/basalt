// src/kernels/cuda/fitq_dense.cu - FITQ 2.0 dense and block-diagonal grouped GEMM host/kernel entry points.
#include "fitq_act.cuh"
#include "basalt/kernels/fitq_kernels.hpp"
#include "basalt/kernels/cpu/fitq_cpu.hpp"
#include "basalt/kernels/pdl.hpp"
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
                                                             int n_in, int n_groups,
                                                             float* __restrict__ zero_y, int zero_cols) {
    pdl_wait();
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
    if (zero_y != nullptr) {
        float* yr = zero_y + (size_t) t * (size_t) zero_cols;
        for (int i = blk_global * kHad + (int) threadIdx.x; i < zero_cols; i += (int) gridDim.x * kHad)
            yr[i] = 0.0f;
    }
    pdl_launch_dependents();
}

// In-place output unrotation for rot_out == 128: y[t][r] = sign_out[r] * H_128(y[t])[r].
// Grid: (n_out / 128, T), 128 threads.
__global__ void __launch_bounds__(kHad) fitq_dense_out_kernel(float* __restrict__ y,
                                                              const uint32_t* __restrict__ sign_out,
                                                              int n_out, int ld_y) {
    pdl_wait();
    __shared__ float sm[kHad];
    const int t = (int) blockIdx.y;
    const int off = (int) blockIdx.x * kHad;
    const int tx = (int) threadIdx.x;
    float* yr = y + (size_t) t * (size_t) ld_y + off;
    sm[tx] = yr[tx];
    __syncthreads();
    fitq_dev::hadamard128_smem(sm, tx);
    yr[tx] = sm[tx] * (sign_out ? fitq_dev::sign_mul_dev(sign_out, off + tx) : 1.0f);
    pdl_launch_dependents();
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

    FitqActBuf act = fitq_act_buf_at(scratch, total_in, total_blocks, T);

    cudaStream_t s = (cudaStream_t) stream;
    const int bands = (int) (total_out / 16);
    const int split_k = fitq_dense_decode_split_k(bands, (int) group_in, T);
    launch_pdl(fitq_dense_in_kernel, dim3((unsigned) total_blocks, (unsigned) T), dim3(kHad), 0, s,
               x, sign_in, hdr.rot_in > 1, act.a, act.scale, act.sum_a, (int) group_in, n_groups,
               split_k > 1 ? y : nullptr, (int) total_out);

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
        launch_pdl(fitq_dense_out_kernel, dim3((unsigned) (total_out / kHad), (unsigned) T), dim3(kHad), 0, s,
                   y, sign_out, (int) total_out, (int) total_out);
    }
    check_cuda("fitq_dense_gemm");
}

}  // namespace

size_t fitq_dense_scratch_bytes(int64_t max_k, int max_rows) {
    if (max_k <= 0 || max_rows <= 0) return 0;
    const size_t r = (size_t) max_rows;
    const size_t nb = (size_t) ((max_k + kHad - 1) / kHad);
    return al256(r * (size_t) max_k) + al256(r * nb * sizeof(float)) + al256(r * nb * sizeof(int32_t));
}

void fitq_dense_quantize_act(int type, const cpu::FitqMatHeader& hdr, const void* blob, const float* x,
                             int64_t n_in, int64_t n_out, int T, void* scratch, void* stream) {
    if (T <= 0) return;
    if (!cpu::fitq_dense_supported(type) || hdr.magic != cpu::kFitqMatMagic || n_in <= 0 || n_out <= 0 ||
        n_in % kHad != 0 || T > 65535) {
        basalt::log::error("basalt", "fitq_dense_quantize_act: invalid config (type=%d, %lldx%lld, T=%d)",
                           type, (long long) n_in, (long long) n_out, T);
        std::exit(1);
    }
    const uint8_t* bp = reinterpret_cast<const uint8_t*>(blob);
    const uint32_t* sign_in = (hdr.rot_in > 1)
        ? reinterpret_cast<const uint32_t*>(bp + cpu::fitq_dense_sign_in_off(type, n_in, n_out))
        : nullptr;
    const int n_blocks = (int) (n_in / kHad);
    FitqActBuf act = fitq_act_buf_at(scratch, n_in, n_blocks, T);
    cudaStream_t s = (cudaStream_t) stream;
    launch_pdl(fitq_dense_in_kernel, dim3((unsigned) n_blocks, (unsigned) T), dim3(kHad), 0, s,
               x, sign_in, hdr.rot_in > 1, act.a, act.scale, act.sum_a, (int) n_in, 1, nullptr, 0);
    check_cuda("fitq_dense_quantize_act");
}

void fitq_dense_act_slice(const void* src_scratch, int src_rows, int row0, int n_rows, int64_t n_in,
                          void* dst_scratch, void* stream) {
    if (n_rows <= 0) return;
    const int64_t n_blocks = n_in / kHad;
    FitqActBuf src = fitq_act_buf_at(const_cast<void*>(src_scratch), n_in, n_blocks, src_rows);
    FitqActBuf dst = fitq_act_buf_at(dst_scratch, n_in, n_blocks, n_rows);
    cudaStream_t s = (cudaStream_t) stream;
    cudaMemcpyAsync(dst.a, src.a + (size_t) row0 * (size_t) n_in, (size_t) n_rows * (size_t) n_in,
                    cudaMemcpyDeviceToDevice, s);
    cudaMemcpyAsync(dst.scale, src.scale + (size_t) row0 * (size_t) n_blocks,
                    (size_t) n_rows * (size_t) n_blocks * sizeof(float), cudaMemcpyDeviceToDevice, s);
    cudaMemcpyAsync(dst.sum_a, src.sum_a + (size_t) row0 * (size_t) n_blocks,
                    (size_t) n_rows * (size_t) n_blocks * sizeof(int32_t), cudaMemcpyDeviceToDevice, s);
    check_cuda("fitq_dense_act_slice");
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
