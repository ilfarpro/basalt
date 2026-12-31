// src/kernels/cuda/fitq_rows_lo.cu - FITQ 2.0 INT8 MMA row kernels for codes 0..7 (fq0p5..fq2p5).
#include "fitq_rows_impl.cuh"
#include "basalt/kernels/fitq_kernels.hpp"
#include "basalt/kernels/cpu/fitq_cpu.hpp"

#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {

using fitq_dev::kRowsWarps;
using fitq_dev::WarpTileSmem;

template <int CodeIdx>
__global__ void __launch_bounds__(kRowsWarps * 32) fitq_expert_rows_lo_kernel(FitqExpertRowsArgs a) {
    __shared__ WarpTileSmem smem[kRowsWarps];
    fitq_dev::fitq_expert_rows_stage<CodeIdx>(blockIdx.x, blockIdx.y, threadIdx.x, smem, a);
}

template <int CodeIdx>
__global__ void __launch_bounds__(kRowsWarps * 32) fitq_dense_rows_lo_kernel(FitqDenseRowsArgs a) {
    __shared__ WarpTileSmem smem[kRowsWarps];
    fitq_dev::fitq_dense_rows_stage<CodeIdx>(blockIdx.x, blockIdx.y, threadIdx.x, smem, a);
}

template <int CodeIdx>
void launch_expert_lo(const FitqExpertRowsArgs& a, cudaStream_t s) {
    const int bands = a.n_mats * (a.n_out / 16);
    const dim3 grid((unsigned) ((bands + kRowsWarps - 1) / kRowsWarps), (unsigned) a.n_groups_launch);
    fitq_expert_rows_lo_kernel<CodeIdx><<<grid, kRowsWarps * 32, 0, s>>>(a);
}

template <int CodeIdx>
void launch_dense_lo(const FitqDenseRowsArgs& a, cudaStream_t s) {
    const int bands = (a.n_groups * a.n_out) / 16;
    const dim3 grid((unsigned) ((bands + kRowsWarps - 1) / kRowsWarps), (unsigned) ((a.T + 7) / 8));
    fitq_dense_rows_lo_kernel<CodeIdx><<<grid, kRowsWarps * 32, 0, s>>>(a);
}

}  // namespace

bool fitq_launch_rows_lo(int type, const FitqExpertRowsArgs& a, void* stream) {
    if (a.n_groups_launch <= 0) return true;
    cudaStream_t s = (cudaStream_t) stream;
    switch (type - cpu::kFitqTypeBase) {
        case 0: launch_expert_lo<0>(a, s); return true;
        case 1: launch_expert_lo<1>(a, s); return true;
        case 2: launch_expert_lo<2>(a, s); return true;
        case 3: launch_expert_lo<3>(a, s); return true;
        case 4: launch_expert_lo<4>(a, s); return true;
        case 5: launch_expert_lo<5>(a, s); return true;
        case 6: launch_expert_lo<6>(a, s); return true;
        case 7: launch_expert_lo<7>(a, s); return true;
        default: return false;
    }
}

bool fitq_launch_dense_lo(int type, const FitqDenseRowsArgs& a, void* stream) {
    if (a.T <= 0) return true;
    cudaStream_t s = (cudaStream_t) stream;
    switch (type - cpu::kFitqTypeBase) {
        case 0: launch_dense_lo<0>(a, s); return true;
        case 1: launch_dense_lo<1>(a, s); return true;
        case 2: launch_dense_lo<2>(a, s); return true;
        case 3: launch_dense_lo<3>(a, s); return true;
        case 4: launch_dense_lo<4>(a, s); return true;
        case 5: launch_dense_lo<5>(a, s); return true;
        case 6: launch_dense_lo<6>(a, s); return true;
        case 7: launch_dense_lo<7>(a, s); return true;
        default: return false;
    }
}

}  // namespace basalt::kernels
