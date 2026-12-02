#include "convolution.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;


static int positive_integer(const char* argument) {
    const string text(argument);
    size_t consumed = 0;
    const int value = stoi(text, &consumed);
    if (consumed != text.size() || value <= 0) {
        throw invalid_argument("Arguments must be positive integers");
    }
    return value;
}

// Linear interpolation between adjacent order statistics.
static double quantile(const vector<double>& sorted, double fraction) {
    const double position = (sorted.size() - 1) * fraction;
    const auto lower = static_cast<size_t>(floor(position));
    const auto upper = static_cast<size_t>(ceil(position));
    return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
}


int main(int argc, char** argv) {
    if (argc != 1 && argc != 5 && argc != 6) {
        cerr << "Usage: convolution [width height kernel_size runs [output.pgm]]\n"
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
        vector<double> samples;
        samples.reserve(static_cast<size_t>(runs));

        for (int i = 0; i < 3; ++i) {
            convolution::convolve_serial(input, kernel, output);
        }
        for (int i = 0; i < runs; ++i) {
            const auto start = chrono::steady_clock::now();
            convolution::convolve_serial(input, kernel, output);
            const auto end = chrono::steady_clock::now();
            samples.push_back(chrono::duration<double, milli>(end - start).count());
        }
        sort(samples.begin(), samples.end());
        const double median = quantile(samples, 0.5);
        const double megapixels_per_second =
            static_cast<double>(width) * height / (median * 1000.0);
        cout << "implementation,width,height,kernel,sigma,threads,runs,"
                     "median_ms,q1_ms,q3_ms,mpixels_per_second\n";
        cout << fixed << setprecision(6)
                  << "serial," << width << ',' << height << ',' << kernel_size << ','
                  << kernel.sigma << ",1," << runs << ',' << median << ','
                  << quantile(samples, 0.25) << ',' << quantile(samples, 0.75) << ','
                  << megapixels_per_second << '\n';
        if (argc == 6) {
            convolution::write_pgm(output, argv[5]);
        }
        return 0;
    } catch (const exception& error) {
        cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
