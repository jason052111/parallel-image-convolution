#include "convolution.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>

using namespace std;

static void check_cuda(const convolution::Image& input,
                       const convolution::GaussianKernel& kernel,
                       const char* description) {
    convolution::Image reference(input.width, input.height);
    convolution::Image basic(input.width, input.height);
    convolution::Image shared(input.width, input.height);
    convolution::convolve_serial(input, kernel, reference);
    convolution::convolve_cuda_basic(input, kernel, basic);
    convolution::convolve_cuda_shared(input, kernel, shared);

    const auto basic_error = convolution::compare_images(reference, basic);
    const auto shared_error = convolution::compare_images(reference, shared);
    cout << description << ": " << input.width << 'x' << input.height
         << ", kernel=" << kernel.size
         << ", basic_max_absolute=" << basic_error.max_absolute
         << ", shared_max_absolute=" << shared_error.max_absolute
         << ", shared_relative_l2=" << shared_error.relative_l2 << '\n';
    if (basic_error.max_absolute > 1.0e-4 || shared_error.max_absolute > 1.0e-4) {
        throw runtime_error("CUDA output differs from serial");
    }
}

static void check_generated(int width, int height, int kernel_size) {
    const auto input = convolution::make_test_image(width, height);
    const auto kernel = convolution::make_gaussian_kernel(kernel_size);
    check_cuda(input, kernel, "Generated image");
}

int main() {
    try {
        check_generated(23, 17, 7);
        check_generated(17, 19, 31);
        check_generated(1, 17, 7);
        check_generated(19, 1, 7);
        check_generated(23, 17, 1);
        check_generated(33, 31, 15);
        check_generated(512, 512, 7);

        convolution::Image constant(1, 1);
        constant.pixels[0] = 0.625F;
        check_cuda(constant, convolution::make_gaussian_kernel(7), "Nonzero single pixel");

        convolution::Image larger_constant(19, 13);
        fill(larger_constant.pixels.begin(), larger_constant.pixels.end(), 0.625F);
        check_cuda(larger_constant, convolution::make_gaussian_kernel(31), "Constant image");

        convolution::GaussianKernel asymmetric{3, 1.0F, {
            1.0F / 45, 2.0F / 45, 3.0F / 45,
            4.0F / 45, 5.0F / 45, 6.0F / 45,
            7.0F / 45, 8.0F / 45, 9.0F / 45}};
        check_cuda(convolution::make_test_image(23, 17), asymmetric, "Asymmetric mask");

        bool rejected = false;
        try {
            convolution::Image output(1, 1);
            convolution::convolve_cuda_shared(constant,
                convolution::make_gaussian_kernel(1025), output);
        } catch (const invalid_argument&) {
            rejected = true;
        }
        if (!rejected) {
            throw runtime_error("Oversized shared-memory tile was not rejected");
        }
        cout << "PASS: oversized shared-memory tile rejected\n";
        cout << "PASS: basic and shared CUDA match serial\n";
        return 0;
    } catch (const exception& error) {
        cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
