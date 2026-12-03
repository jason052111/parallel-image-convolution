#include "cuda_benchmark.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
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

static double quantile(const vector<double>& sorted, double fraction) {
    const double position = (sorted.size() - 1) * fraction;
    const auto lower = static_cast<size_t>(floor(position));
    const auto upper = static_cast<size_t>(ceil(position));
    return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
}

static void print_result(const string& implementation, const char* scope,
                         int width, int height,
                         const convolution::GaussianKernel& kernel,
                         int block_x, int block_y, vector<double> samples,
                         const convolution::ErrorMetrics* error = nullptr) {
    sort(samples.begin(), samples.end());
    const double median = quantile(samples, 0.5);
    cout << fixed << setprecision(6)
         << implementation << ',' << scope << ',' << width << ',' << height << ','
         << kernel.size << ',' << kernel.sigma << ',' << block_x << ',' << block_y
         << ',' << samples.size() << ',' << median << ','
         << quantile(samples, 0.25) << ',' << quantile(samples, 0.75) << ',';
    if (error) {
        const double throughput = static_cast<double>(width) * height / (median * 1000.0);
        cout << throughput << ',' << scientific << error->max_absolute << ','
             << error->relative_l2 << '\n';
    } else {
        // A transfer alone has no convolution throughput or output-error metric.
        cout << ",,\n";
    }
}

static void write_samples(const string& path, const string& implementation,
                          int width, int height,
                          const convolution::GaussianKernel& kernel,
                          const convolution::CudaBenchmarkSamples& samples) {
    ofstream output(path);
    if (!output) {
        throw runtime_error("Cannot open sample CSV: " + path);
    }
    output << "implementation,timing_scope,width,height,kernel,sigma,"
              "block_x,block_y,iteration,elapsed_ms\n";
    output << fixed << setprecision(9);
    const auto write_scope = [&](const char* scope, const vector<double>& times) {
        for (size_t i = 0; i < times.size(); ++i) {
            output << implementation << ',' << scope << ',' << width << ',' << height
                   << ',' << kernel.size << ',' << kernel.sigma << ','
                   << samples.block_x << ',' << samples.block_y << ','
                   << i + 1 << ',' << times[i] << '\n';
        }
    };
    write_scope("h2d", samples.h2d_ms);
    write_scope("kernel", samples.kernel_ms);
    write_scope("d2h", samples.d2h_ms);
    write_scope("end_to_end", samples.end_to_end_ms);
    if (!output) {
        throw runtime_error("Failed to write sample CSV: " + path);
    }
}

int main(int argc, char** argv) {
    try {
        int positional_argc = argc;
        string samples_path;
        if (argc > 1 && string(argv[argc - 1]) == "--samples") {
            throw invalid_argument("--samples requires a CSV path");
        }
        if (argc >= 4 && string(argv[argc - 2]) == "--samples") {
            samples_path = argv[argc - 1];
            if (samples_path.empty()) {
                throw invalid_argument("Sample CSV path must not be empty");
            }
            positional_argc -= 2;
        }
        if (positional_argc != 2 && positional_argc != 6 && positional_argc != 7) {
            cerr << "Usage: convolution_cuda basic|shared "
                    "[width height kernel_size runs [output.pgm]] "
                    "[--samples samples.csv]\n"
                 << "       convolution_cuda startup\n";
            return 1;
        }
        const string mode = argv[1];
        if (mode == "startup") {
            if (positional_argc != 2 || !samples_path.empty()) {
                throw invalid_argument("startup takes no additional arguments");
            }
            const double elapsed_ms = convolution::measure_cuda_initialization();
            cout << "metric,device,runs,elapsed_ms\n"
                 << "cuda_init,0,1," << fixed << setprecision(6) << elapsed_ms << '\n';
            return 0;
        }
        if (mode != "basic" && mode != "shared") {
            throw invalid_argument("CUDA mode must be basic, shared, or startup");
        }
        const int width = positional_argc == 2 ? 512 : positive_integer(argv[2]);
        const int height = positional_argc == 2 ? 512 : positive_integer(argv[3]);
        const int kernel_size = positional_argc == 2 ? 7 : positive_integer(argv[4]);
        const int runs = positional_argc == 2 ? 30 : positive_integer(argv[5]);
        const auto input = convolution::make_test_image(width, height);
        const auto kernel = convolution::make_gaussian_kernel(kernel_size);
        convolution::Image output(width, height);
        const auto samples = convolution::benchmark_cuda(
            input, kernel, output, mode == "shared", runs);
        const string implementation = "cuda_" + mode;
        if (!samples_path.empty()) {
            write_samples(samples_path, implementation, width, height, kernel, samples);
        }

        cout << "implementation,timing_scope,width,height,kernel,sigma,"
                "block_x,block_y,runs,median_ms,q1_ms,q3_ms,"
                "mpixels_per_second,max_absolute,relative_l2\n";
        print_result(implementation, "h2d", width, height, kernel,
                     samples.block_x, samples.block_y, samples.h2d_ms);
        print_result(implementation, "kernel", width, height, kernel,
                     samples.block_x, samples.block_y, samples.kernel_ms,
                     &samples.kernel_error);
        print_result(implementation, "d2h", width, height, kernel,
                     samples.block_x, samples.block_y, samples.d2h_ms);
        print_result(implementation, "end_to_end", width, height, kernel,
                     samples.block_x, samples.block_y, samples.end_to_end_ms,
                     &samples.end_to_end_error);
        if (positional_argc == 7) {
            convolution::write_pgm(output, argv[6]);
        }
        return 0;
    } catch (const exception& error) {
        cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
