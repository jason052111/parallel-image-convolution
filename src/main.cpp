#include "convolution.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int positive_integer(const char* argument) {
    const std::string text(argument);
    std::size_t consumed = 0;
    const int value = std::stoi(text, &consumed);
    if (consumed != text.size() || value <= 0) {
        throw std::invalid_argument("Arguments must be positive integers");
    }
    return value;
}

// Linear interpolation between adjacent order statistics.
double quantile(const std::vector<double>& sorted, double fraction) {
    const double position = (sorted.size() - 1) * fraction;
    const auto lower = static_cast<std::size_t>(std::floor(position));
    const auto upper = static_cast<std::size_t>(std::ceil(position));
    return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 1 && argc != 5 && argc != 6) {
        std::cerr << "Usage: convolution [width height kernel_size runs [output.pgm]]\n"
                  << "Default: convolution 512 512 7 30\n";
        return 1;
    }
    try {
        const int width = argc == 1 ? 512 : positive_integer(argv[1]);
        const int height = argc == 1 ? 512 : positive_integer(argv[2]);
        const int kernel_size = argc == 1 ? 7 : positive_integer(argv[3]);
        const int runs = argc == 1 ? 30 : positive_integer(argv[4]);
        auto input = convolution::make_test_image(width, height);
        const auto kernel = convolution::make_gaussian_kernel(kernel_size);
        convolution::Image output(width, height);
        std::vector<double> samples;
        samples.reserve(static_cast<std::size_t>(runs));

        for (int i = 0; i < 3; ++i) {
            convolution::convolve_serial(input, kernel, output);
        }
        for (int i = 0; i < runs; ++i) {
            const auto start = std::chrono::steady_clock::now();
            convolution::convolve_serial(input, kernel, output);
            const auto end = std::chrono::steady_clock::now();
            samples.push_back(std::chrono::duration<double, std::milli>(end - start).count());
        }
        std::sort(samples.begin(), samples.end());
        const double median = quantile(samples, 0.5);
        const double megapixels_per_second =
            static_cast<double>(width) * height / (median * 1000.0);
        std::cout << "implementation,width,height,kernel,sigma,threads,runs,"
                     "median_ms,q1_ms,q3_ms,mpixels_per_second\n";
        std::cout << std::fixed << std::setprecision(6)
                  << "serial," << width << ',' << height << ',' << kernel_size << ','
                  << kernel.sigma << ",1," << runs << ',' << median << ','
                  << quantile(samples, 0.25) << ',' << quantile(samples, 0.75) << ','
                  << megapixels_per_second << '\n';
        if (argc == 6) {
            convolution::write_pgm(output, argv[5]);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
