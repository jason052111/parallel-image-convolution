#include "convolution.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>
#ifdef __linux__
#include <sched.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#endif

using namespace std;
using Clock = chrono::steady_clock;
using convolution::GaussianKernel;
using convolution::Image;

struct Schedule {
    string name;
    omp_sched_t kind;
    int chunk;
};

// Records are written once, after the diagnostic barrier. Keep neighboring
// threads' records on separate cache lines.
struct alignas(64) ThreadSample {
    int thread = 0, team = 0, rows = 0;
    int cpu_start = -1, cpu_end = -1, place = -1;
    long os_thread = -1;
    double start_ms = 0, work_ms = 0, cpu_ms = -1;
    double finish_ms = 0, barrier_ms = 0;
};

static double milliseconds(Clock::duration elapsed) {
    return chrono::duration<double, milli>(elapsed).count();
}

static int positive_integer(const char* argument) {
    const string text(argument);
    size_t consumed = 0;
    const int value = stoi(text, &consumed);
    if (consumed != text.size() || value <= 0) {
        throw invalid_argument("Expected a positive integer: " + text);
    }
    return value;
}

static Schedule parse_schedule(const string& text) {
    if (text == "static") return {"static", omp_sched_static, 0};
    if (text == "dynamic,1") return {"dynamic", omp_sched_dynamic, 1};
    if (text == "dynamic,16") return {"dynamic", omp_sched_dynamic, 16};
    if (text == "guided") return {"guided", omp_sched_guided, 1};
    throw invalid_argument("Schedule must be static, dynamic,1, dynamic,16, or guided");
}

static string environment(const char* name) {
    const char* value = getenv(name);
    return value ? value : "unset";
}

static string csv_string(const string& text) {
    string result = "\"";
    for (char ch : text) {
        if (ch == '"') result += '"';
        result += ch;
    }
    return result + '"';
}

static int guest_cpu() {
#ifdef __linux__
    return sched_getcpu();
#else
    return -1;
#endif
}

static long os_thread_id() {
#ifdef __linux__
    return static_cast<long>(syscall(SYS_gettid));
#else
    return -1;
#endif
}

static double thread_cpu_seconds() {
#ifdef __linux__
    timespec value{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &value) == 0) {
        return value.tv_sec + value.tv_nsec * 1.0e-9;
    }
#endif
    return -1;
}

// This experiment deliberately duplicates the original direct 2D arithmetic.
// Do not optimize only one schedule: all runtime schedules use this same loop.
// Profile=false removes all per-row counters and per-thread timing probes.
template <bool Profile>
static int convolve_runtime(const Image& input, const GaussianKernel& kernel,
                            Image& output, vector<ThreadSample>& records) {
    const int radius = kernel.size / 2;
    int team = 0;
    Clock::time_point common_start{};
    #pragma omp parallel shared(team, common_start, records)
    {
        const int tid = omp_get_thread_num();
        if (tid == 0) team = omp_get_num_threads();
        ThreadSample sample;
        Clock::time_point own_start{};
        double cpu_start = -1;
        if constexpr (Profile) {
            // steady_clock has one common time base. omp_get_wtime is not
            // required by OpenMP to have a consistent origin across threads.
            #pragma omp single
            common_start = Clock::now();
            // The single construct's implicit barrier aligns the start.
            sample.thread = tid;
            sample.team = omp_get_num_threads();
            sample.os_thread = os_thread_id();
            sample.place = omp_get_place_num();
            sample.cpu_start = guest_cpu();
            cpu_start = thread_cpu_seconds();
            own_start = Clock::now();
            sample.start_ms = milliseconds(own_start - common_start);
        }
        #pragma omp for schedule(runtime) nowait
        for (int y = 0; y < input.height; ++y) {
            for (int x = 0; x < input.width; ++x) {
                float sum = 0.0F;
                for (int ky = 0; ky < kernel.size; ++ky) {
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
            if constexpr (Profile) ++sample.rows;
        }
        if constexpr (Profile) {
            // Measure BEFORE the barrier; measuring after an implicit omp-for
            // barrier would hide differences in completion times.
            const auto finish = Clock::now();
            const double cpu_end = thread_cpu_seconds();
            sample.cpu_end = guest_cpu();
            sample.work_ms = milliseconds(finish - own_start);
            sample.finish_ms = milliseconds(finish - common_start);
            if (cpu_start >= 0 && cpu_end >= cpu_start) {
                sample.cpu_ms = (cpu_end - cpu_start) * 1000.0;
            }
            const auto before_barrier = Clock::now();
            #pragma omp barrier
            sample.barrier_ms = milliseconds(Clock::now() - before_barrier);
            records[static_cast<size_t>(tid)] = sample;
        }
    }
    return team;
}

static int configure(int threads, const Schedule& schedule) {
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    omp_set_schedule(schedule.kind, schedule.chunk);
    omp_sched_t observed{};
    int chunk = 0;
    omp_get_schedule(&observed, &chunk);
    if (observed != schedule.kind || (schedule.chunk > 0 && chunk != schedule.chunk)) {
        throw runtime_error("OpenMP did not accept the requested runtime schedule");
    }
    int team = 0;
    #pragma omp parallel
    {
        #pragma omp single
        team = omp_get_num_threads();
    }
    if (team != threads) {
        throw runtime_error("Requested " + to_string(threads) + " threads but got " +
                            to_string(team) + "; check OMP_THREAD_LIMIT/affinity");
    }
    return team;
}

static void check_profile(const vector<ThreadSample>& records, int team, int height) {
    int rows = 0;
    for (int t = 0; t < team; ++t) {
        const auto& s = records[static_cast<size_t>(t)];
        if (s.thread != t || s.team != team || s.rows < 0 ||
            !isfinite(s.start_ms) || !isfinite(s.work_ms) ||
            !isfinite(s.finish_ms) || !isfinite(s.barrier_ms) ||
            s.start_ms < 0 || s.work_ms < 0 || s.finish_ms < s.start_ms ||
            s.barrier_ms < 0 || !isfinite(s.cpu_ms) || s.cpu_ms < -1) {
            throw runtime_error("Invalid per-thread diagnostic record");
        }
        rows += s.rows;
    }
    if (rows != height) throw runtime_error("Diagnostic row counts do not cover the image");
}

static convolution::ErrorMetrics check_output(const Image& reference, const Image& output) {
    const auto error = convolution::compare_images(reference, output);
    if (error.max_absolute > 1.0e-4 || error.relative_l2 > 1.0e-4) {
        throw runtime_error("OpenMP output does not match the serial reference");
    }
    return error;
}

static double quantile(const vector<double>& sorted, double fraction) {
    const double position = (sorted.size() - 1) * fraction;
    const auto lower = static_cast<size_t>(floor(position));
    const auto upper = static_cast<size_t>(ceil(position));
    return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
}

static void self_test() {
    const vector<int> thread_counts{1, 2, 4, 6, 8, 12, 16};
    const vector<string> schedules{"static", "dynamic,1", "dynamic,16", "guided"};
    int checks = 0;
    for (int test = 0; test < 6; ++test) {
        const int widths[]{23, 17, 1, 11, 3, 19};
        const int heights[]{17, 19, 1, 7, 1, 13};
        const int sizes[]{7, 31, 7, 1, 3, 31};
        auto input = convolution::make_test_image(widths[test], heights[test]);
        auto kernel = convolution::make_gaussian_kernel(sizes[test]);
        if (test == 2 || test == 5) fill(input.pixels.begin(), input.pixels.end(), 0.625F);
        if (test == 4) {
            input.pixels = {1, 2, 4};
            kernel.weights = {0, 0, 0, 1, 0, 0, 0, 0, 0};
        }
        Image reference(input.width, input.height), output(input.width, input.height);
        convolution::convolve_serial(input, kernel, reference);
        if (test == 4 && reference.pixels != vector<float>{2, 4, 4}) {
            throw runtime_error("Asymmetric-mask test setup failed");
        }
        for (int threads : thread_counts) {
            for (const auto& name : schedules) {
                const auto schedule = parse_schedule(name);
                configure(threads, schedule);
                vector<ThreadSample> records(static_cast<size_t>(threads));
                int team = convolve_runtime<false>(input, kernel, output, records);
                if (team != threads) throw runtime_error("Runtime team mismatch");
                check_output(reference, output);
                team = convolve_runtime<true>(input, kernel, output, records);
                if (team != threads) throw runtime_error("Diagnostic team mismatch");
                check_output(reference, output);
                check_profile(records, team, input.height);
                if (schedule.name == "static") {
                    int smallest = input.height, largest = 0;
                    for (const auto& s : records) {
                        smallest = min(smallest, s.rows);
                        largest = max(largest, s.rows);
                    }
                    if (largest - smallest > 1) throw runtime_error("Static rows are unbalanced");
                }
                checks += 2;
            }
        }
    }
    cout << "PASS: " << checks << " runtime/profile comparisons against serial; "
         << "7 thread counts, 4 schedules, 6 boundary/identity/asymmetric cases\n";
}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && string(argv[1]) == "self-test") {
            self_test();
            return 0;
        }
        if (argc == 2 && string(argv[1]) == "info") {
            cout << "OpenMP=" << _OPENMP << "\nprocessors=" << omp_get_num_procs()
                 << "\nmax_threads=" << omp_get_max_threads()
                 << "\ndynamic=" << omp_get_dynamic()
                 << "\nproc_bind=" << environment("OMP_PROC_BIND")
                 << "\nplaces=" << environment("OMP_PLACES")
                 << "\nwait_policy=" << environment("OMP_WAIT_POLICY")
                 << "\nthread_limit=" << omp_get_thread_limit()
                 << "\nnum_places=" << omp_get_num_places() << '\n';
#ifdef __linux__
            cpu_set_t allowed;
            CPU_ZERO(&allowed);
            if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
                cout << "guest_allowed_cpus=";
                for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
                    if (CPU_ISSET(cpu, &allowed)) cout << cpu << ' ';
                }
                cout << '\n';
            }
#endif
            return 0;
        }
        if (argc != 8 && argc != 10) {
            cerr << "Usage: openmp_study serial|original|runtime|profile "
                    "width height kernel runs threads schedule [--samples path]\n"
                    "       openmp_study info|self-test\n";
            return 1;
        }
        const string mode = argv[1];
        if (mode != "serial" && mode != "original" && mode != "runtime" && mode != "profile") {
            throw invalid_argument("Unknown measurement mode");
        }
        const int width = positive_integer(argv[2]), height = positive_integer(argv[3]);
        const int size = positive_integer(argv[4]), runs = positive_integer(argv[5]);
        const int threads = positive_integer(argv[6]);
        const auto schedule = parse_schedule(argv[7]);
        if ((mode == "original" || mode == "serial") && string(argv[7]) != "static") {
            throw invalid_argument("Original/serial modes require the static placeholder");
        }
        if (mode == "serial" && threads != 1) throw invalid_argument("Serial requires threads=1");
        string samples_path;
        if (argc == 10) {
            if (string(argv[8]) != "--samples" || string(argv[9]).empty() || mode == "profile") {
                throw invalid_argument("Invalid --samples option (profile already outputs raw CSV)");
            }
            samples_path = argv[9];
        }
        const int probe_team = configure(threads, schedule);
        const auto input = convolution::make_test_image(width, height);
        const auto kernel = convolution::make_gaussian_kernel(size);
        Image reference(width, height), output(width, height);
        convolution::convolve_serial(input, kernel, reference);
        vector<ThreadSample> records(static_cast<size_t>(threads));
        const auto invoke = [&]() {
            if (mode == "serial") convolution::convolve_serial(input, kernel, output);
            else if (mode == "original") convolution::convolve_openmp(input, kernel, output);
            else {
                const int team = mode == "profile" ?
                    convolve_runtime<true>(input, kernel, output, records) :
                    convolve_runtime<false>(input, kernel, output, records);
                if (team != threads) throw runtime_error("Actual runtime team does not match request");
            }
        };
        constexpr int warmup = 3;
        for (int i = 0; i < warmup; ++i) invoke();
        check_output(reference, output);
        cout << fixed << setprecision(9);
        if (mode == "profile") {
            cout << "width,height,kernel,schedule,chunk,requested_threads,iteration,thread_id,"
                    "team_threads,rows,os_thread_id,cpu_start,cpu_end,place_num,start_offset_ms,"
                    "work_wall_ms,work_thread_cpu_ms,finish_offset_ms,barrier_span_ms\n";
            // Save data in memory; no disk writes between diagnostic iterations.
            vector<vector<ThreadSample>> all_records(static_cast<size_t>(runs), records);
            for (int i = 0; i < runs; ++i) {
                invoke();
                check_profile(records, threads, height);
                all_records[static_cast<size_t>(i)] = records;
            }
            check_output(reference, output);
            for (int i = 0; i < runs; ++i) {
                for (const auto& s : all_records[static_cast<size_t>(i)]) {
                    cout << width << ',' << height << ',' << size << ',' << schedule.name << ','
                         << schedule.chunk << ',' << threads << ',' << i + 1 << ',' << s.thread << ','
                         << s.team << ',' << s.rows << ',' << s.os_thread << ',' << s.cpu_start << ','
                         << s.cpu_end << ',' << s.place << ',' << s.start_ms << ',' << s.work_ms << ','
                         << s.cpu_ms << ',' << s.finish_ms << ',' << s.barrier_ms << '\n';
                }
            }
            return 0;
        }
        vector<double> samples;
        samples.reserve(static_cast<size_t>(runs));
        for (int i = 0; i < runs; ++i) {
            const auto start = Clock::now();
            invoke();
            samples.push_back(milliseconds(Clock::now() - start));
        }
        const auto error = check_output(reference, output);
        const string implementation = mode == "serial" ? "serial" : "openmp_" + mode;
        const string schedule_name = mode == "serial" ? "none" : schedule.name;
        if (!samples_path.empty()) {
            ofstream raw(samples_path);
            if (!raw) throw runtime_error("Cannot open samples file: " + samples_path);
            raw << "implementation,width,height,kernel,schedule,chunk,requested_threads,iteration,elapsed_ms\n"
                << fixed << setprecision(9);
            for (size_t i = 0; i < samples.size(); ++i) {
                raw << implementation << ',' << width << ',' << height << ',' << size << ','
                    << schedule_name << ',' << schedule.chunk << ',' << threads << ',' << i + 1
                    << ',' << samples[i] << '\n';
            }
            if (!raw) throw runtime_error("Failed to write samples file");
        }
        sort(samples.begin(), samples.end());
        const double median = quantile(samples, 0.5);
        if (!isfinite(median) || median <= 0) throw runtime_error("Invalid measured duration");
        cout << "implementation,width,height,kernel,sigma,schedule,chunk,requested_threads,"
                "team_threads,team_measurement,runs,warmup,median_ms,q1_ms,q3_ms,"
                "mpixels_per_second,max_absolute,relative_l2,proc_bind,places\n";
        cout << implementation << ',' << width << ',' << height << ',' << size << ',' << kernel.sigma
             << ',' << schedule_name << ',' << schedule.chunk << ',' << threads << ',' << probe_team
             << ',' << (mode == "runtime" ? "each_call" : "probe") << ',' << runs << ',' << warmup
             << ',' << median << ',' << quantile(samples, 0.25) << ',' << quantile(samples, 0.75)
             << ',' << static_cast<double>(width) * height / (median * 1000.0)
             << ',' << scientific << error.max_absolute << ',' << error.relative_l2
             << ',' << csv_string(environment("OMP_PROC_BIND"))
             << ',' << csv_string(environment("OMP_PLACES")) << '\n';
        if (!cout) throw runtime_error("Failed to write results");
        return 0;
    } catch (const exception& error) {
        cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
