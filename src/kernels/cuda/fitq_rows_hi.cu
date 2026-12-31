// src/kernels/cuda/fitq_rows_hi.cu - FITQ 2.0 INT8 MMA row kernels for codes 8..14 (fq3..fq6) and plain8.
#include "fitq_rows_impl.cuh"
#include "basalt/kernels/fitq_kernels.hpp"
#include "basalt/kernels/cpu/fitq_cpu.hpp"

#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {

using fitq_dev::kRowsWarps;
using fitq_dev::WarpTileSmem;

template <int CodeIdx>
__global__ void __launch_bounds__(kRowsWarps * 32) fitq_expert_rows_hi_kernel(FitqExpertRowsArgs a) {
    __shared__ WarpTileSmem smem[kRowsWarps];
    fitq_dev::fitq_expert_rows_stage<CodeIdx>(blockIdx.x, blockIdx.y, threadIdx.x, smem, a);
}

template <int CodeIdx>
__global__ void __launch_bounds__(kRowsWarps * 32) fitq_dense_rows_hi_kernel(FitqDenseRowsArgs a) {
    __shared__ WarpTileSmem smem[kRowsWarps];
    fitq_dev::fitq_dense_rows_stage<CodeIdx>(blockIdx.x, blockIdx.y, threadIdx.x, smem, a);
}

__global__ void __launch_bounds__(kRowsWarps * 32) fitq_plain8_dense_rows_kernel(FitqDenseRowsArgs a) {
    fitq_dev::plain8_dense_rows_stage(blockIdx.x, blockIdx.y, threadIdx.x, a);
}

template <int CodeIdx>
void launch_expert_hi(const FitqExpertRowsArgs& a, cudaStream_t s) {
    const int bands = a.n_mats * (a.n_out / 16);
    const dim3 grid((unsigned) ((bands + kRowsWarps - 1) / kRowsWarps), (unsigned) a.n_groups_launch);
    fitq_expert_rows_hi_kernel<CodeIdx><<<grid, kRowsWarps * 32, 0, s>>>(a);
}

template <int CodeIdx>
void launch_dense_hi(const FitqDenseRowsArgs& a, cudaStream_t s) {
    const int bands = (a.n_groups * a.n_out) / 16;
    const dim3 grid((unsigned) ((bands + kRowsWarps - 1) / kRowsWarps), (unsigned) ((a.T + 7) / 8));
    fitq_dense_rows_hi_kernel<CodeIdx><<<grid, kRowsWarps * 32, 0, s>>>(a);
}

}  // namespace

bool fitq_launch_rows_hi(int type, const FitqExpertRowsArgs& a, void* stream) {
    if (a.n_groups_launch <= 0) return true;
    cudaStream_t s = (cudaStream_t) stream;
    switch (type - cpu::kFitqTypeBase) {
        case 8:  launch_expert_hi<8>(a, s);  return true;
        case 9:  launch_expert_hi<9>(a, s);  return true;
        case 10: launch_expert_hi<10>(a, s); return true;
        case 11: launch_expert_hi<11>(a, s); return true;
        case 12: launch_expert_hi<12>(a, s); return true;
        case 13: launch_expert_hi<13>(a, s); return true;
        case 14: launch_expert_hi<14>(a, s); return true;
        default: return false;
    }
}

bool fitq_launch_dense_hi(int type, const FitqDenseRowsArgs& a, void* stream) {
    if (a.T <= 0) return true;
    cudaStream_t s = (cudaStream_t) stream;
    if (type == cpu::kFitqPlain8) {
        const int bands = (a.n_groups * a.n_out) / 16;
        const dim3 grid((unsigned) ((bands + kRowsWarps - 1) / kRowsWarps), (unsigned) ((a.T + 7) / 8));
        fitq_plain8_dense_rows_kernel<<<grid, kRowsWarps * 32, 0, s>>>(a);
        return true;
    }
    switch (type - cpu::kFitqTypeBase) {
        case 8:  launch_dense_hi<8>(a, s);  return true;
        case 9:  launch_dense_hi<9>(a, s);  return true;
        case 10: launch_dense_hi<10>(a, s); return true;
        case 11: launch_dense_hi<11>(a, s); return true;
        case 12: launch_dense_hi<12>(a, s); return true;
        case 13: launch_dense_hi<13>(a, s); return true;
        case 14: launch_dense_hi<14>(a, s); return true;
        default: return false;
    }
}

}  // namespace basalt::kernels
