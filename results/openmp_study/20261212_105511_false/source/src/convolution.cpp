#include "convolution.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <limits>
#include <stdexcept>

using namespace std;

namespace convolution {

static size_t pixel_count(int width, int height) {
    if (width <= 0 || height <= 0) {
        throw invalid_argument("Image dimensions must be positive");
    }
    const auto w = static_cast<size_t>(width);
    const auto h = static_cast<size_t>(height);
    if (w > vector<float>().max_size() / h) {
        throw invalid_argument("Image dimensions are too large");
    }
    return w * h;
}

static void validate_image(const Image& image) {
    if (image.pixels.size() != pixel_count(image.width, image.height)) {
        throw invalid_argument("Image shape does not match its buffer");
    }
}


Image::Image(int w, int h) : width(w), height(h), pixels(pixel_count(w, h)) {}

GaussianKernel make_gaussian_kernel(int size, float sigma) {
    if (size <= 0 || size % 2 == 0) {
        throw invalid_argument("Kernel size must be a positive odd number");
    }
    if (sigma == 0.0F) {
        sigma = static_cast<float>(size) / 6.0F;
    }
    if (!isfinite(sigma) || sigma <= 0.0F) {
        throw invalid_argument("Sigma must be finite and positive");
    }
    GaussianKernel kernel{size, sigma, vector<float>(pixel_count(size, size))};
    const int radius = size / 2;
    double total = 0.0;
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            const double dx = static_cast<double>(x - radius);
            const double dy = static_cast<double>(y - radius);
            const double value = exp(-(dx * dx + dy * dy) /
                                          (2.0 * sigma * sigma));
            const auto index = static_cast<size_t>(y) * size + x;
            kernel.weights[index] = static_cast<float>(value);
            total += value;
        }
    }
    for (auto& weight : kernel.weights) {
        weight = static_cast<float>(weight / total);
    }
    return kernel;
}

Image make_test_image(int width, int height) {
    Image image(width, height);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const float gradient = width == 1 ? 0.0F :
                static_cast<float>(x) / static_cast<float>(width - 1);
            const float checker = ((x / 8 + y / 8) % 2) ? 1.0F : 0.0F;
            image.pixels[static_cast<size_t>(y) * width + x] =
                0.5F * gradient + 0.5F * checker;
        }
    }
    return image;
}

void convolve_serial(const Image& input, const GaussianKernel& kernel,
                     Image& output) {
    validate_image(input);
    validate_image(output);
    if (input.width != output.width || input.height != output.height) {
        throw invalid_argument("Input and output dimensions must match");
    }
    if (&input == &output) {
        throw invalid_argument("Convolution requires a separate output buffer");
    }
    if (kernel.size <= 0 || kernel.size % 2 == 0 ||
        kernel.weights.size() != pixel_count(kernel.size, kernel.size)) {
        throw invalid_argument("Invalid kernel shape");
    }
    const int radius = kernel.size / 2;
    for (int y = 0; y < input.height; ++y) {
        for (int x = 0; x < input.width; ++x) {
            float sum = 0.0F;
            for (int ky = 0; ky < kernel.size; ++ky) {
                // Flip the mask for mathematical convolution. A Gaussian is symmetric.
                const auto iy = clamp(static_cast<long long>(y) + radius - ky,
                                          0LL, static_cast<long long>(input.height - 1));
                for (int kx = 0; kx < kernel.size; ++kx) {
                    const auto ix = clamp(static_cast<long long>(x) + radius - kx,
                                              0LL, static_cast<long long>(input.width - 1));
                    const auto source = static_cast<size_t>(iy) * input.width +
                                        static_cast<size_t>(ix);
                    const auto mask = static_cast<size_t>(ky) * kernel.size + kx;
                    sum += input.pixels[source] * kernel.weights[mask];
                }
            }
            output.pixels[static_cast<size_t>(y) * input.width + x] = sum;
        }
    }
}

void convolve_openmp(const Image& input, const GaussianKernel& kernel,
                     Image& output) {
    validate_image(input);
    validate_image(output);
    if (input.width != output.width || input.height != output.height) {
        throw invalid_argument("Input and output dimensions must match");
    }
    if (&input == &output) {
        throw invalid_argument("Convolution requires a separate output buffer");
    }
    if (kernel.size <= 0 || kernel.size % 2 == 0 ||
        kernel.weights.size() != pixel_count(kernel.size, kernel.size)) {
        throw invalid_argument("Invalid kernel shape");
    }
    const int radius = kernel.size / 2;

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < input.height; ++y) {
        for (int x = 0; x < input.width; ++x) {
            float sum = 0.0F;
            for (int ky = 0; ky < kernel.size; ++ky) {
                // Flip the mask for mathematical convolution. A Gaussian is symmetric.
                const auto iy = clamp(static_cast<long long>(y) + radius - ky,
                                          0LL, static_cast<long long>(input.height - 1));
                for (int kx = 0; kx < kernel.size; ++kx) {
                    const auto ix = clamp(static_cast<long long>(x) + radius - kx,
                                              0LL, static_cast<long long>(input.width - 1));
                    const auto source = static_cast<size_t>(iy) * input.width +
                                        static_cast<size_t>(ix);
                    const auto mask = static_cast<size_t>(ky) * kernel.size + kx;
                    sum += input.pixels[source] * kernel.weights[mask];
                }
            }
            output.pixels[static_cast<size_t>(y) * input.width + x] = sum;
        }
    }
}

ErrorMetrics compare_images(const Image& reference, const Image& actual) {
    validate_image(reference);
    validate_image(actual);
    if (reference.width != actual.width || reference.height != actual.height) {
        throw invalid_argument("Cannot compare different image shapes");
    }
    double maximum = 0.0;
    double squared_error = 0.0;
    double squared_reference = 0.0;
    for (size_t i = 0; i < reference.pixels.size(); ++i) {
        const double expected = reference.pixels[i];
        const double observed = actual.pixels[i];
        if (!isfinite(expected) || !isfinite(observed)) {
            throw invalid_argument("Image comparison encountered NaN or infinity");
        }
        const double difference = observed - expected;
        maximum = max(maximum, abs(difference));
        squared_error += difference * difference;
        squared_reference += expected * expected;
    }
    return {maximum, sqrt(squared_error) /
                     max(sqrt(squared_reference), 1.0e-12)};
}

void write_pgm(const Image& image, const string& path) {
    validate_image(image);
    ofstream output(path, ios::binary);
    if (!output) {
        throw runtime_error("Cannot open output image: " + path);
    }
    output << "P5\n" << image.width << ' ' << image.height << "\n255\n";
    for (float pixel : image.pixels) {
        if (!isfinite(pixel)) {
            throw invalid_argument("Cannot export a non-finite pixel");
        }
        const auto value = static_cast<unsigned char>(
            lround(clamp(pixel, 0.0F, 1.0F) * 255.0F));
        output.put(static_cast<char>(value));
    }
    if (!output) {
        throw runtime_error("Failed to write output image: " + path);
    }
}

}  // namespace convolution
