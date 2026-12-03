#include "convolution.hpp"
#include <iostream>
#include <stdexcept>

using namespace std;

static void check_cuda(int width, int height, int kernel_size) {
    const auto input = convolution::make_test_image(width, height);
    const auto kernel = convolution::make_gaussian_kernel(kernel_size);
    convolution::Image reference(width, height), actual(width, height);
    convolution::convolve_serial(input, kernel, reference);
    convolution::convolve_cuda_basic(input, kernel, actual);
    const auto error = convolution::compare_images(reference, actual);
    cout << width << 'x' << height << ", kernel=" << kernel_size
         << ", max_absolute=" << error.max_absolute
         << ", relative_l2=" << error.relative_l2 << '\n';
    if (error.max_absolute > 1.0e-4) {
        throw runtime_error("CUDA output differs from serial");
    }
}

int main() {
    try {
        check_cuda(23, 17, 7);
        check_cuda(1, 1, 7);
        check_cuda(17, 19, 31);
        check_cuda(512, 512, 7);
        cout << "PASS: basic CUDA matches serial\n";
        return 0;
    } catch (const exception& error) {
        cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
