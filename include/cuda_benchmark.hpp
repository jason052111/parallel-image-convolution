#pragma once

#include "convolution.hpp"

namespace convolution {

struct CudaBenchmarkSamples {
    int block_x = 0;
    int block_y = 0;
    vector<double> h2d_ms;
    vector<double> kernel_ms;
    vector<double> d2h_ms;
    vector<double> end_to_end_ms;
    ErrorMetrics kernel_error{};
    ErrorMetrics end_to_end_error{};
};

// Reuse GPU buffers across all iterations. Allocation, warmups, CPU reference
// computation, and correctness checks are outside all repeated timed regions.
// h2d_ms: host clock around image + weights copies and completion synchronization.
// kernel_ms: CUDA events around only the convolution kernel.
// d2h_ms: host clock around the completed output copy, with the kernel already done.
// end_to_end_ms: host clock around H2D image + weights, kernel, and D2H output.
// Components are sampled in separate phases; their medians are not additive.
CudaBenchmarkSamples benchmark_cuda(const Image& input,
                                    const GaussianKernel& kernel,
                                    Image& output, bool use_shared, int runs);

// Call once in a fresh process, before other explicit CUDA calls.
// Measures cudaSetDevice(0) + cudaDeviceSynchronize, excluding process launch,
// explicit buffer allocations and an actual convolution call.
double measure_cuda_initialization();

}  // namespace convolution
