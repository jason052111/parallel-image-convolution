#include "convolution.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace std;

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw runtime_error(message);
    }
}

template <class Function>
void rejects(Function function, const char* message) {
    try {
        function();
    } catch (const invalid_argument&) {
        return;
    }
    throw runtime_error(message);
}

void check_weights() {
    const auto kernel = convolution::make_gaussian_kernel(7);
    double total = 0.0;
    for (size_t i = 0; i < kernel.weights.size(); ++i) {
        require(kernel.weights[i] >= 0.0F, "Negative Gaussian weight");
        require(abs(kernel.weights[i] -
                         kernel.weights[kernel.weights.size() - 1 - i]) < 1.0e-7F,
                "Gaussian is not symmetric");
        total += kernel.weights[i];
    }
    require(abs(total - 1.0) < 1.0e-6, "Gaussian weights must sum to one");
}

void check_known_rectangular_result() {
    convolution::Image input(3, 2), output(3, 2);
    input.pixels = {0, 1, 2, 3, 4, 5};
    const convolution::GaussianKernel box{3, 1, vector<float>(9, 1.0F / 9.0F)};
    convolution::convolve_serial(input, box, output);
    const float expected[] = {4.0F / 3, 2, 8.0F / 3, 7.0F / 3, 3, 11.0F / 3};
    for (size_t i = 0; i < output.pixels.size(); ++i) {
        require(abs(output.pixels[i] - expected[i]) < 1.0e-6F,
                "Clamp-to-edge result is wrong on a non-square image");
    }
}

void check_constants_and_identity() {
    convolution::Image input(1, 2), output(1, 2);
    fill(input.pixels.begin(), input.pixels.end(), 0.375F);
    convolution::convolve_serial(input, convolution::make_gaussian_kernel(7), output);
    require(convolution::compare_images(input, output).max_absolute < 1.0e-6,
            "A constant image changed when the kernel exceeded the image size");
    input = convolution::make_test_image(11, 7);
    output = convolution::Image(11, 7);
    convolution::convolve_serial(input, convolution::make_gaussian_kernel(1), output);
    require(convolution::compare_images(input, output).max_absolute == 0.0,
            "A 1x1 Gaussian must be an identity operation");
}

void check_true_convolution() {
    convolution::Image input(3, 1), output(3, 1);
    input.pixels = {1, 2, 4};
    // An asymmetric mask catches accidental cross-correlation.
    const convolution::GaussianKernel mask{3, 1, {0, 0, 0, 1, 0, 0, 0, 0, 0}};
    convolution::convolve_serial(input, mask, output);
    require(output.pixels == vector<float>({2, 4, 4}),
            "Mask was not flipped for convolution");
}

void check_invalid_inputs_and_metrics() {
    rejects([] { convolution::Image bad(0, 3); }, "Zero dimensions accepted");
    rejects([] { convolution::make_gaussian_kernel(4); }, "Even kernel accepted");
    rejects([] { convolution::make_gaussian_kernel(3, -1); }, "Negative sigma accepted");
    rejects([] { convolution::make_gaussian_kernel(3, numeric_limits<float>::quiet_NaN()); },
            "NaN sigma accepted");
    convolution::Image image(2, 2), other(2, 2);
    const auto kernel = convolution::make_gaussian_kernel(3);
    rejects([&] { convolution::convolve_serial(image, kernel, image); },
            "In-place convolution accepted");
    const auto zero_error = convolution::compare_images(image, other);
    require(zero_error.max_absolute == 0 && zero_error.relative_l2 == 0,
            "Zero reference produced invalid metrics");
    image.pixels = {1, 0, 0, 0};
    other.pixels = {0, 0, 0, 0};
    const auto error = convolution::compare_images(image, other);
    require(error.max_absolute == 1 && error.relative_l2 == 1, "Incorrect error metrics");
    other.pixels[0] = numeric_limits<float>::infinity();
    rejects([&] { convolution::compare_images(image, other); }, "Non-finite output accepted");
    other = convolution::Image(1, 4);
    rejects([&] { convolution::compare_images(image, other); }, "Mismatched shapes accepted");
}

void check_openmp_matches_serial() {
    const auto input = convolution::make_test_image(23, 17);
    const auto kernel = convolution::make_gaussian_kernel(7);

    convolution::Image serial_output(23, 17);
    convolution::Image openmp_output(23, 17);

    convolution::convolve_serial(input, kernel, serial_output);
    convolution::convolve_openmp(input, kernel, openmp_output);

    const auto error =
        convolution::compare_images(serial_output, openmp_output);

    cout << "OpenMP max_absolute: " << error.max_absolute
         << ", relative_l2: " << error.relative_l2 << '\n';

    require(error.max_absolute <= 1.0e-4,
            "OpenMP output differs from serial");
}

}  // namespace

int main() {
    try {
        check_weights();
        check_known_rectangular_result();
        check_constants_and_identity();
        check_true_convolution();
        check_invalid_inputs_and_metrics();
        check_openmp_matches_serial();
        cout << "PASS: weights, boundaries, identity, convolution, validation and error metrics\n";
        return 0;
    } catch (const exception& error) {
        cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
