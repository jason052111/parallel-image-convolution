#include "convolution.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>

using namespace std;

static void require(bool condition, const string& message) {
    if (!condition) {
        throw runtime_error(message);
    }
}

static int check_team(int requested) {
    int observed = 0;
    #pragma omp parallel
    {
        #pragma omp single
        observed = omp_get_num_threads();
    }
    require(observed == requested,
            "Cannot form requested OpenMP team: requested=" + to_string(requested) +
            ", observed=" + to_string(observed) + "; check OMP_THREAD_LIMIT");
    return observed;
}

static convolution::Image check_case(
    const char* name, const convolution::Image& input,
    const convolution::GaussianKernel& kernel, int requested, int probe,
    int& comparisons) {
    convolution::Image reference(input.width, input.height);
    convolution::Image actual(input.width, input.height);
    convolution::convolve_serial(input, kernel, reference);
    convolution::convolve_openmp(input, kernel, actual);
    const auto error = convolution::compare_images(reference, actual);
    cout << name << ',' << input.width << ',' << input.height << ',' << kernel.size
         << ',' << requested << ',' << probe << ',' << scientific << setprecision(9)
         << error.max_absolute << ',' << error.relative_l2 << '\n';
    require(error.max_absolute <= 1.0e-4,
            string("OpenMP mismatch: ") + name + ", threads=" + to_string(requested));
    ++comparisons;
    return actual;
}

int main() {
    try {
        omp_set_dynamic(0);
        int comparisons = 0;
        cout << "case,width,height,kernel,requested_threads,team_probe_threads,"
                "max_absolute,relative_l2\n";
        for (int threads : {1, 2, 4, 8, 16}) {
            omp_set_num_threads(threads);
            // This probe verifies the runtime can form the requested team.
            // The convolution itself uses the same fixed thread-count setting.
            const int probe = check_team(threads);
            const auto run = [&](const char* name, const convolution::Image& input,
                                  const convolution::GaussianKernel& kernel) {
                return check_case(name, input, kernel, threads, probe, comparisons);
            };

            for (int kernel_size : {3, 7, 15, 31}) {
                const auto kernel = convolution::make_gaussian_kernel(kernel_size);
                run("square", convolution::make_test_image(32, 32), kernel);
                run("rectangle", convolution::make_test_image(23, 17), kernel);
            }

            convolution::Image single(1, 1);
            single.pixels[0] = 0.625F;
            const auto single_output = run("single_pixel", single,
                convolution::make_gaussian_kernel(31));
            require(abs(single_output.pixels[0] - 0.625F) <= 1.0e-4F,
                    "Nonzero single-pixel image changed");

            run("single_row", convolution::make_test_image(19, 1),
                convolution::make_gaussian_kernel(7));
            run("single_column", convolution::make_test_image(1, 19),
                convolution::make_gaussian_kernel(7));

            convolution::Image constant(2, 3);
            fill(constant.pixels.begin(), constant.pixels.end(), 0.375F);
            const auto constant_output = run("kernel_larger_than_image", constant,
                convolution::make_gaussian_kernel(31));
            require(convolution::compare_images(constant, constant_output).max_absolute <= 1.0e-4,
                    "Constant image changed when the kernel exceeded image size");

            const auto identity = convolution::make_test_image(11, 7);
            const auto identity_output = run("identity", identity,
                convolution::make_gaussian_kernel(1));
            require(identity.pixels == identity_output.pixels,
                    "1x1 kernel did not preserve the input");

            convolution::Image asymmetric_input(3, 1);
            asymmetric_input.pixels = {1, 2, 4};
            const convolution::GaussianKernel asymmetric{3, 1.0F,
                {0, 0, 0, 1, 0, 0, 0, 0, 0}};
            const auto asymmetric_output = run("asymmetric_mask", asymmetric_input, asymmetric);
            require(asymmetric_output.pixels == vector<float>({2, 4, 4}),
                    "Asymmetric mask was not flipped for convolution");
        }
        cout << "PASS: OpenMP correctness matrix (" << comparisons
             << " comparisons; threads=1,2,4,8,16)\n";
        return 0;
    } catch (const exception& error) {
        cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
