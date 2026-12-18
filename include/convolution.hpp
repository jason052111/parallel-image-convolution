#pragma once

#include <string>
#include <vector>

namespace convolution {

using namespace std;

// Row-major float pixels. Input/output buffers must not alias.
struct Image {
    int width;
    int height;
    vector<float> pixels;

    Image(int width, int height);
};

struct GaussianKernel {
    int size;
    float sigma;
    vector<float> weights;
};

struct ErrorMetrics {
    double max_absolute;
    double relative_l2;
};

// sigma=0 selects size/6, matching the proposal.
GaussianKernel make_gaussian_kernel(int size, float sigma = 0.0F);
Image make_test_image(int width, int height);

// Shared numerical contract for Serial, OpenMP and CUDA:
// float32, direct 2D convolution, clamp-to-edge, same output dimensions.
// Allocate output before timing. This function does not allocate memory.
void convolve_serial(const Image& input, const GaussianKernel& kernel,
                     Image& output);

void convolve_openmp(const Image& input, const GaussianKernel& kernel,
                     Image& output);

// Basic CUDA correctness version; allocates GPU buffers per call.
void convolve_cuda_basic(const Image& input, const GaussianKernel& kernel,
                         Image& output);

// Shared-memory correctness version; allocates GPU buffers per call.
void convolve_cuda_shared(const Image& input, const GaussianKernel& kernel,
                          Image& output);

// Reject shape mismatches and non-finite values instead of hiding bad output.
ErrorMetrics compare_images(const Image& reference, const Image& actual);
void write_pgm(const Image& image, const string& path);

}  // namespace convolution
