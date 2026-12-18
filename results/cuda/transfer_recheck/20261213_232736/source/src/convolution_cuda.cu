#include "cuda_benchmark.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <stdexcept>
#include <string>

#ifndef CUDA_BLOCK_X
#define CUDA_BLOCK_X 16
#endif

#ifndef CUDA_BLOCK_Y
#define CUDA_BLOCK_Y 16
#endif

static_assert(CUDA_BLOCK_X > 0 && CUDA_BLOCK_Y > 0,
              "Block dimensions must be positive");
static_assert(1LL * CUDA_BLOCK_X * CUDA_BLOCK_Y <= 1024,
              "Too many threads per block");

using namespace std;

namespace convolution {

static void cuda_check(cudaError_t result, const char* operation) {
    if (result != cudaSuccess) {
        throw runtime_error(string(operation) + ": " + cudaGetErrorString(result));
    }
}

double measure_cuda_initialization() {
    const auto start = chrono::steady_clock::now();
    cuda_check(cudaSetDevice(0), "Initialize CUDA device 0");
    cuda_check(cudaDeviceSynchronize(), "Complete CUDA initialization");
    const auto end = chrono::steady_clock::now();
    return chrono::duration<double, milli>(end - start).count();
}

struct DeviceBuffers {
    float* input = nullptr;
    float* output = nullptr;
    float* weights = nullptr;

    ~DeviceBuffers() {
        if (weights) cudaFree(weights);
        if (output) cudaFree(output);
        if (input) cudaFree(input);
    }
};

__device__ static int clamp_index(int value, int length) {
    return value < 0 ? 0 : (value >= length ? length - 1 : value);
}

__global__ void convolution_basic_kernel(
    const float* input, const float* weights, float* output,
    int width, int height, int kernel_size) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const int radius = kernel_size / 2;
    float sum = 0.0F;
    for (int ky = 0; ky < kernel_size; ++ky) {
        const int iy = clamp_index(y + radius - ky, height);
        for (int kx = 0; kx < kernel_size; ++kx) {
            const int ix = clamp_index(x + radius - kx, width);
            const size_t source = static_cast<size_t>(iy) * width + ix;
            const size_t mask = static_cast<size_t>(ky) * kernel_size + kx;
            sum += input[source] * weights[mask];
        }
    }
    output[static_cast<size_t>(y) * width + x] = sum;
}

__global__ void convolution_shared_kernel(
    const float* input, const float* weights, float* output,
    int width, int height, int kernel_size) {
    extern __shared__ float tile[];

    const int radius = kernel_size / 2;
    const int tile_width = static_cast<int>(blockDim.x) + 2 * radius;
    const int tile_height = static_cast<int>(blockDim.y) + 2 * radius;
    const int origin_x = blockIdx.x * blockDim.x;
    const int origin_y = blockIdx.y * blockDim.y;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int thread_index = ty * blockDim.x + tx;
    const int thread_count = blockDim.x * blockDim.y;

    // Load the output tile and its surrounding halo cooperatively.
    for (int i = thread_index; i < tile_width * tile_height; i += thread_count) {
        const int ix = clamp_index(origin_x + i % tile_width - radius, width);
        const int iy = clamp_index(origin_y + i / tile_width - radius, height);
        tile[i] = input[static_cast<size_t>(iy) * width + ix];
    }

    // Even threads outside the image must finish loading and reach this barrier.
    __syncthreads();

    const int x = origin_x + tx;
    const int y = origin_y + ty;
    if (x >= width || y >= height) return;

    float sum = 0.0F;
    for (int ky = 0; ky < kernel_size; ++ky) {
        const int tile_y = ty + 2 * radius - ky;
        for (int kx = 0; kx < kernel_size; ++kx) {
            const int tile_x = tx + 2 * radius - kx;
            const size_t mask = static_cast<size_t>(ky) * kernel_size + kx;
            sum += tile[tile_y * tile_width + tile_x] * weights[mask];
        }
    }
    output[static_cast<size_t>(y) * width + x] = sum;
}

struct CudaConfiguration {
    dim3 block{CUDA_BLOCK_X, CUDA_BLOCK_Y};
    dim3 grid;
    size_t image_bytes = 0;
    size_t kernel_bytes = 0;
    size_t shared_bytes = 0;
};

static CudaConfiguration make_configuration(
    const Image& input, const GaussianKernel& kernel,
    const Image& output, bool use_shared) {
    if (input.width <= 0 || input.height <= 0 ||
        input.width != output.width || input.height != output.height ||
        &input == &output) {
        throw invalid_argument("Invalid CUDA input/output images");
    }
    const size_t count = static_cast<size_t>(input.width) * input.height;
    if (input.pixels.size() != count || output.pixels.size() != count ||
        kernel.size <= 0 || kernel.size % 2 == 0 ||
        kernel.weights.size() != static_cast<size_t>(kernel.size) * kernel.size) {
        throw invalid_argument("Invalid CUDA image or kernel shape");
    }

    CudaConfiguration config;
    config.grid = dim3((input.width - 1) / config.block.x + 1,
                       (input.height - 1) / config.block.y + 1);
    config.image_bytes = count * sizeof(float);
    config.kernel_bytes = kernel.weights.size() * sizeof(float);

    if (use_shared) {
        int device_id = 0;
        cudaDeviceProp properties{};
        cuda_check(cudaGetDevice(&device_id), "Get current GPU");
        cuda_check(cudaGetDeviceProperties(&properties, device_id), "Get GPU properties");
        const size_t tile_width = static_cast<size_t>(config.block.x) + kernel.size - 1;
        const size_t tile_height = static_cast<size_t>(config.block.y) + kernel.size - 1;
        const size_t max_elements = properties.sharedMemPerBlock / sizeof(float);
        if (tile_width > max_elements / tile_height) {
            throw invalid_argument("Kernel requires too much shared memory per block");
        }
        config.shared_bytes = tile_width * tile_height * sizeof(float);
    }
    return config;
}

static void allocate_buffers(DeviceBuffers& device, const CudaConfiguration& config) {
    cuda_check(cudaMalloc(&device.input, config.image_bytes), "Allocate input");
    cuda_check(cudaMalloc(&device.output, config.image_bytes), "Allocate output");
    cuda_check(cudaMalloc(&device.weights, config.kernel_bytes), "Allocate weights");
}

static void copy_input(const Image& input, const GaussianKernel& kernel,
                       const DeviceBuffers& device, const CudaConfiguration& config) {
    cuda_check(cudaMemcpy(device.input, input.pixels.data(), config.image_bytes,
                          cudaMemcpyHostToDevice), "Copy input to GPU");
    cuda_check(cudaMemcpy(device.weights, kernel.weights.data(), config.kernel_bytes,
                          cudaMemcpyHostToDevice), "Copy weights to GPU");
}

static void copy_output(Image& output, const DeviceBuffers& device,
                        const CudaConfiguration& config) {
    // Synchronous D2H copy also waits for the preceding kernel in this stream.
    cuda_check(cudaMemcpy(output.pixels.data(), device.output, config.image_bytes,
                          cudaMemcpyDeviceToHost), "Copy output to CPU");
}

static void launch_convolution(const Image& input, const GaussianKernel& kernel,
                               const DeviceBuffers& device,
                               const CudaConfiguration& config, bool use_shared) {
    if (use_shared) {
        convolution_shared_kernel<<<config.grid, config.block, config.shared_bytes>>>(
            device.input, device.weights, device.output,
            input.width, input.height, kernel.size);
    } else {
        convolution_basic_kernel<<<config.grid, config.block>>>(
            device.input, device.weights, device.output,
            input.width, input.height, kernel.size);
    }
    cuda_check(cudaGetLastError(), "Launch convolution kernel");
}

static void convolve_cuda(const Image& input, const GaussianKernel& kernel,
                          Image& output, bool use_shared) {
    const auto config = make_configuration(input, kernel, output, use_shared);
    DeviceBuffers device;
    allocate_buffers(device, config);
    copy_input(input, kernel, device, config);
    launch_convolution(input, kernel, device, config, use_shared);
    copy_output(output, device, config);
}

void convolve_cuda_basic(const Image& input, const GaussianKernel& kernel,
                         Image& output) {
    convolve_cuda(input, kernel, output, false);
}

void convolve_cuda_shared(const Image& input, const GaussianKernel& kernel,
                          Image& output) {
    convolve_cuda(input, kernel, output, true);
}

struct CudaEvents {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;

    ~CudaEvents() {
        if (stop) cudaEventDestroy(stop);
        if (start) cudaEventDestroy(start);
    }
};

static void require_correct(const ErrorMetrics& error) {
    if (error.max_absolute > 1.0e-4) {
        throw runtime_error("CUDA output differs from serial; benchmark rejected");
    }
}

CudaBenchmarkSamples benchmark_cuda(const Image& input,
                                    const GaussianKernel& kernel,
                                    Image& output, bool use_shared, int runs) {
    if (runs <= 0) {
        throw invalid_argument("Benchmark runs must be positive");
    }
    const auto config = make_configuration(input, kernel, output, use_shared);
    Image reference(input.width, input.height);
    convolve_serial(input, kernel, reference);

    CudaBenchmarkSamples samples;
    samples.block_x = static_cast<int>(config.block.x);
    samples.block_y = static_cast<int>(config.block.y);
    samples.h2d_ms.reserve(static_cast<size_t>(runs));
    samples.kernel_ms.reserve(static_cast<size_t>(runs));
    samples.d2h_ms.reserve(static_cast<size_t>(runs));
    samples.end_to_end_ms.reserve(static_cast<size_t>(runs));

    DeviceBuffers device;
    allocate_buffers(device, config);
    CudaEvents events;
    cuda_check(cudaEventCreate(&events.start), "Create start event");
    cuda_check(cudaEventCreate(&events.stop), "Create stop event");

    // Warm up transfers, both events, kernel execution, and output pages.
    for (int i = 0; i < 3; ++i) {
        copy_input(input, kernel, device, config);
        cuda_check(cudaEventRecord(events.start), "Record warmup start");
        launch_convolution(input, kernel, device, config, use_shared);
        cuda_check(cudaEventRecord(events.stop), "Record warmup stop");
        cuda_check(cudaEventSynchronize(events.stop), "Wait for warmup");
        copy_output(output, device, config);
    }

    // H2D uses ordinary host vectors. Explicit synchronization includes
    // completion of the device transfer, not just an internal staging copy.
    for (int i = 0; i < 3; ++i) {
        copy_input(input, kernel, device, config);
        cuda_check(cudaDeviceSynchronize(), "Warm up H2D transfer");
    }
    for (int i = 0; i < runs; ++i) {
        const auto start = chrono::steady_clock::now();
        copy_input(input, kernel, device, config);
        cuda_check(cudaDeviceSynchronize(), "Complete H2D transfer");
        const auto end = chrono::steady_clock::now();
        samples.h2d_ms.push_back(
            chrono::duration<double, milli>(end - start).count());
    }

    // Input and weights are already on the GPU for kernel-only measurements.
    for (int i = 0; i < runs; ++i) {
        cuda_check(cudaEventRecord(events.start), "Record kernel start");
        launch_convolution(input, kernel, device, config, use_shared);
        cuda_check(cudaEventRecord(events.stop), "Record kernel stop");
        cuda_check(cudaEventSynchronize(events.stop), "Wait for kernel");
        float elapsed_ms = 0.0F;
        cuda_check(cudaEventElapsedTime(&elapsed_ms, events.start, events.stop),
                   "Read kernel time");
        if (elapsed_ms <= 0.0F) {
            throw runtime_error("Kernel time is below timer resolution; use a larger image");
        }
        samples.kernel_ms.push_back(elapsed_ms);
    }
    copy_output(output, device, config);
    samples.kernel_error = compare_images(reference, output);
    require_correct(samples.kernel_error);

    // Finish prior GPU work outside the D2H timer. The synchronous
    // device-to-host copy returns only after the output transfer completes.
    cuda_check(cudaDeviceSynchronize(), "Wait before D2H timing");
    for (int i = 0; i < 3; ++i) {
        copy_output(output, device, config);
    }
    for (int i = 0; i < runs; ++i) {
        const auto start = chrono::steady_clock::now();
        copy_output(output, device, config);
        const auto end = chrono::steady_clock::now();
        samples.d2h_ms.push_back(
            chrono::duration<double, milli>(end - start).count());
    }
    require_correct(compare_images(reference, output));

    // Re-warm transfers after the isolated phases and CPU correctness check.
    for (int i = 0; i < 3; ++i) {
        copy_input(input, kernel, device, config);
        launch_convolution(input, kernel, device, config, use_shared);
        copy_output(output, device, config);
    }
    for (int i = 0; i < runs; ++i) {
        const auto start = chrono::steady_clock::now();
        copy_input(input, kernel, device, config);
        launch_convolution(input, kernel, device, config, use_shared);
        copy_output(output, device, config);
        const auto end = chrono::steady_clock::now();
        samples.end_to_end_ms.push_back(
            chrono::duration<double, milli>(end - start).count());
    }
    samples.end_to_end_error = compare_images(reference, output);
    require_correct(samples.end_to_end_error);
    return samples;
}

}  // namespace convolution
