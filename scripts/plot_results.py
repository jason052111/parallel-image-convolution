#!/usr/bin/env python3
"""Validate selected experiment CSVs and generate the report figures.

Requires Matplotlib. Run from any directory after placing this script in scripts/.
Source measurements are read only. Primary runs, block comparisons, and transfer
measurements are selected explicitly; recheck batches are not pooled into them.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


SIZES = [256, 512, 1024, 2048, 4096]
KERNELS = [3, 7, 15, 31]
THREADS = [1, 2, 4, 8, 16]
SCOPES = ["h2d", "kernel", "d2h", "end_to_end"]
COLORS = {"serial": "#4a4a4a", "openmp": "#d55e00",
          "basic": "#0072b2", "shared": "#009e73"}
MARKERS = {"serial": "s", "openmp": "^", "basic": "o", "shared": "D"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def quantile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


class Measurements:
    def __init__(self, root):
        self.root = root
        self.cache = {}
        self.sources = {}
        self.selected = {}

    def read(self, relative):
        if relative not in self.cache:
            path = self.root / relative
            with path.open(encoding="utf-8-sig", newline="") as source:
                rows = list(csv.DictReader(source))
            require(bool(rows), f"Empty measurement file: {relative}")
            require(all(None not in row for row in rows), f"Malformed CSV: {relative}")
            self.cache[relative] = rows
            self.sources[relative] = {
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "records": len(rows),
            }
        return self.cache[relative]

    def pick(self, relative, scope="cpu", **expected):
        matches = [row for row in self.read(relative)
                   if row.get("timing_scope", "cpu") == scope]
        require(len(matches) == 1, f"Expected one {scope} record: {relative}")
        row = matches[0]
        for field, value in expected.items():
            observed = row.get(field)
            require(observed is not None and str(observed) == str(value),
                    f"Unexpected {field} in {relative}: {observed}, expected {value}")
        result = {"source": relative, "scope": scope,
                  "implementation": row["implementation"]}
        for field in ["width", "height", "kernel", "threads", "block_x", "block_y", "runs"]:
            result[field] = int(row[field]) if row.get(field) else None
        for field in ["sigma", "median_ms", "q1_ms", "q3_ms", "max_absolute", "relative_l2"]:
            result[field] = float(row[field]) if row.get(field) else None
        q1, median, q3 = [result[field] for field in ["q1_ms", "median_ms", "q3_ms"]]
        require(all(math.isfinite(value) for value in [q1, median, q3]), relative)
        require(0 < q1 <= median <= q3, f"Invalid timing quartiles: {relative}")
        require(result["runs"] == 30, f"Expected 30 iterations: {relative}")
        require(abs(result["sigma"] - result["kernel"] / 6.0) < 1.0e-5,
                f"Unexpected Gaussian sigma: {relative}")
        if scope in {"kernel", "end_to_end"}:
            require(result["max_absolute"] is not None and
                    math.isfinite(result["max_absolute"]) and result["max_absolute"] <= 1.0e-4,
                    f"Failed or missing correctness result: {relative}")
        self.selected[(relative, scope)] = result
        return result

    def cpu(self, size, kernel=7, threads=None):
        name = "serial" if threads is None else f"openmp_t{threads}"
        return self.pick(f"results/{name}_{size}_k{kernel}.csv", width=size,
                         height=size, kernel=kernel, threads=threads or 1,
                         implementation="serial" if threads is None else "openmp")

    def gpu(self, size, kernel, mode, scope, group="primary", block=(16, 16)):
        if group == "primary":
            relative = f"results/cuda/{mode}_{size}_k{kernel}.csv"
        elif group == "block":
            relative = (f"results/cuda/block_comparison/{mode}_{size}_k{kernel}"
                        f"_b{block[0]}x{block[1]}.csv")
        elif group == "transfer":
            relative = f"results/cuda/transfer_breakdown/{mode}_{size}_k{kernel}.csv"
        else:
            raise ValueError(group)
        return self.pick(relative, scope, width=size, height=size, kernel=kernel,
                         implementation="cuda_" + mode, block_x=block[0], block_y=block[1])

    def check_raw_samples(self, mode, summary):
        relative = f"results/cuda/transfer_breakdown/{mode}_2048_k7_samples.csv"
        rows = self.read(relative)
        require(len(rows) == 120, f"Expected 120 raw observations: {relative}")
        require({row["timing_scope"] for row in rows} == set(SCOPES), relative)
        for scope in SCOPES:
            selected = [row for row in rows if row["timing_scope"] == scope]
            require(sorted(int(row["iteration"]) for row in selected) == list(range(1, 31)), relative)
            for row in selected:
                require(row["implementation"] == "cuda_" + mode, relative)
                require([int(row[key]) for key in ["width", "height", "kernel", "block_x", "block_y"]]
                        == [2048, 2048, 7, 16, 16], relative)
            values = [float(row["elapsed_ms"]) for row in selected]
            require(all(math.isfinite(value) and value > 0 for value in values), relative)
            for field, fraction in [("q1_ms", 0.25), ("median_ms", 0.5), ("q3_ms", 0.75)]:
                require(abs(quantile(values, fraction) - summary[scope][field]) <= 1.1e-6,
                        f"Raw observations disagree with {field}: {relative}, {scope}")
        return len(rows)


def style_axis(axis, xlabel, ylabel, title, log_y=False):
    axis.set(xlabel=xlabel, ylabel=ylabel, title=title)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", which="major", color="0.87", linewidth=0.5)
    axis.set_axisbelow(True)
    if log_y:
        axis.set_yscale("log")


def series(axis, x, rows, label, color, marker="o", linestyle="-"):
    medians = [row["median_ms"] for row in rows]
    errors = [[row["median_ms"] - row["q1_ms"] for row in rows],
              [row["q3_ms"] - row["median_ms"] for row in rows]]
    axis.errorbar(x, medians, yerr=errors, label=label, color=color,
                  marker=marker, linestyle=linestyle, capsize=2, linewidth=1.1,
                  markersize=3.5, elinewidth=0.7)


def image_ticks(axis):
    axis.set_xscale("log", base=2)
    axis.set_xticks(SIZES)
    axis.set_xticklabels([str(size) for size in SIZES])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=Path("results/figures"))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output if args.output.is_absolute() else root / args.output
    data = Measurements(root)

    image_cpu = {name: [data.cpu(size, threads=threads) for size in SIZES]
                 for name, threads in [("Serial", None), ("OpenMP (4 threads)", 4)]}
    image_gpu = {mode: {scope: [data.gpu(size, 7, mode, scope) for size in SIZES]
                        for scope in ["kernel", "end_to_end"]}
                 for mode in ["basic", "shared"]}
    scaling = [data.cpu(2048, threads=threads) for threads in THREADS]
    serial_2048 = data.cpu(2048)
    speedups = [serial_2048["median_ms"] / row["median_ms"] for row in scaling]
    efficiencies = [100 * speedup / threads for speedup, threads in zip(speedups, THREADS)]
    kernel_cpu = {name: [data.cpu(2048, kernel, threads) for kernel in KERNELS]
                  for name, threads in [("Serial", None), ("OpenMP (4 threads)", 4)]}
    kernel_gpu = {mode: [data.gpu(2048, kernel, mode, "end_to_end") for kernel in KERNELS]
                  for mode in ["basic", "shared"]}
    blocks = {mode: {shape: [data.gpu(2048, kernel, mode, "kernel", "block", shape)
                            for kernel in KERNELS] for shape in [(16, 16), (32, 8)]}
              for mode in ["basic", "shared"]}
    transfers = {mode: {scope: data.gpu(2048, 7, mode, scope, "transfer") for scope in SCOPES}
                 for mode in ["basic", "shared"]}
    raw_count = sum(data.check_raw_samples(mode, transfers[mode]) for mode in transfers)
    startup = []
    for run in range(1, 11):
        relative = f"results/cuda/startup/run_{run}.csv"
        rows = data.read(relative)
        require(len(rows) == 1 and rows[0]["metric"] == "cuda_init", relative)
        require(rows[0]["device"] == "0" and rows[0]["runs"] == "1", relative)
        value = float(rows[0]["elapsed_ms"])
        require(math.isfinite(value) and value > 0, relative)
        startup.append(value)
    startup_stats = {"processes": 10, "median_ms": quantile(startup, 0.5),
                     "q1_ms": quantile(startup, 0.25), "q3_ms": quantile(startup, 0.75),
                     "min_ms": min(startup), "max_ms": max(startup)}
    print(f"Verified {len(data.sources)} source CSVs and {raw_count} raw timing observations.")
    print(f"CUDA initialization API median: {startup_stats['median_ms']:.6f} ms")
    if args.check_only:
        return

    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.titlesize": 9, "axes.labelsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 6.7, "axes.linewidth": 0.7,
                         "savefig.dpi": 600, "pdf.fonttype": 42})
    figures = []

    def save(figure, name, caption):
        figure.tight_layout(pad=0.8)
        figure.savefig(output / name, dpi=600, bbox_inches="tight", facecolor="white")
        plt.close(figure)
        figures.append({"file": name, "caption": caption})
        print("Created " + str(output / name))

    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    for name, mode in [("Serial", "serial"), ("OpenMP (4 threads)", "openmp")]:
        series(ax, SIZES, image_cpu[name], name, COLORS[mode], MARKERS[mode])
    for mode in ["basic", "shared"]:
        series(ax, SIZES, image_gpu[mode]["end_to_end"], "CUDA " + mode,
               COLORS[mode], MARKERS[mode])
    style_axis(ax, "Image side length (pixels)", "Processing time (ms)", "Image size comparison (7x7)", True)
    image_ticks(ax)
    ax.legend(loc="upper left", frameon=False)
    save(fig, "image_time_k7.png", "Primary-run medians and Q1-Q3. CPU call time versus GPU end-to-end time; logarithmic time axis.")

    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    serial_times = [row["median_ms"] for row in image_cpu["Serial"]]
    ax.plot(SIZES, [base / row["median_ms"] for base, row in zip(serial_times, image_cpu["OpenMP (4 threads)"])],
            marker=MARKERS["openmp"], color=COLORS["openmp"], label="OpenMP (4 threads)")
    for mode in ["basic", "shared"]:
        for scope, linestyle, suffix in [("kernel", "--", "kernel"), ("end_to_end", "-", "end-to-end")]:
            ax.plot(SIZES, [base / row["median_ms"] for base, row in zip(serial_times, image_gpu[mode][scope])],
                    marker=MARKERS[mode], color=COLORS[mode], linestyle=linestyle,
                    linewidth=1.1, markersize=3, label=f"{mode.title()} {suffix}")
    style_axis(ax, "Image side length (pixels)", "Speedup relative to serial", "Ratios of medians (7x7)", True)
    image_ticks(ax)
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.60), frameon=False, fontsize=6.1)
    save(fig, "image_speedup_k7.png", "Serial median divided by each implementation median. GPU kernel-only and end-to-end speedups are distinct estimates.")

    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    for mode in ["basic", "shared"]:
        for scope, linestyle, suffix in [("kernel", "--", "kernel"), ("end_to_end", "-", "end-to-end")]:
            series(ax, SIZES, image_gpu[mode][scope], f"{mode.title()} {suffix}",
                   COLORS[mode], MARKERS[mode], linestyle)
    style_axis(ax, "Image side length (pixels)", "Time (ms)", "GPU timing scopes (7x7)", True)
    image_ticks(ax)
    ax.legend(loc="upper left", frameon=False)
    save(fig, "gpu_time_scopes_k7.png", "Primary-run medians and Q1-Q3, measured separately using CUDA events for kernel and the host clock for end-to-end.")

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.9))
    axes[0].plot(THREADS, THREADS, "--", color="0.6", label="Ideal reference")
    axes[0].plot(THREADS, speedups, "o-", color=COLORS["openmp"], label="Measured")
    style_axis(axes[0], "Configured OpenMP threads", "Speedup relative to serial", "2048x2048, 7x7")
    axes[0].legend(frameon=False)
    axes[1].axhline(100, linestyle="--", color="0.6")
    axes[1].plot(THREADS, efficiencies, "o-", color=COLORS["openmp"])
    axes[1].set_ylim(0, 110)
    style_axis(axes[1], "Configured OpenMP threads", "Parallel efficiency (%)", "Efficiency = speedup / threads")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(THREADS)
        ax.set_xticklabels([str(value) for value in THREADS])
    save(fig, "openmp_scaling_2048_k7.png", "Ratios of CPU batch medians. Thread counts are configured OpenMP threads, not asserted physical-core counts. The one-thread point slightly exceeds 100% with this independent serial baseline.")

    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    for name, mode in [("Serial", "serial"), ("OpenMP (4 threads)", "openmp")]:
        series(ax, KERNELS, kernel_cpu[name], name, COLORS[mode], MARKERS[mode])
    for mode in ["basic", "shared"]:
        series(ax, KERNELS, kernel_gpu[mode], "CUDA " + mode, COLORS[mode], MARKERS[mode])
    style_axis(ax, "Kernel side length", "Processing time (ms)", "Kernel size comparison (2048x2048)", True)
    ax.set_xticks(KERNELS)
    ax.legend(loc="upper left", frameon=False)
    save(fig, "kernel_size_2048.png", "Primary-run medians and Q1-Q3. CPU call time and GPU end-to-end time at fixed image size; logarithmic time axis.")

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.9), sharey=True)
    for ax, mode in zip(axes, ["basic", "shared"]):
        for shape, color, marker in [((16, 16), "#233b50", "o"), ((32, 8), "#d55e00", "^")]:
            series(ax, KERNELS, blocks[mode][shape], f"{shape[0]}x{shape[1]}", color, marker)
        style_axis(ax, "Kernel side length", "Kernel time (ms)", "CUDA " + mode, True)
        ax.set_xticks(KERNELS)
        ax.legend(frameon=False)
    save(fig, "block_kernel_2048.png", "Block-comparison batches at 2048x2048, shown separately from primary runs. Medians and Q1-Q3; both block shapes contain 256 threads.")

    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    positions = list(range(4))
    for mode, offset in [("basic", -0.18), ("shared", 0.18)]:
        rows = [transfers[mode][scope] for scope in SCOPES]
        errors = [[row["median_ms"] - row["q1_ms"] for row in rows],
                  [row["q3_ms"] - row["median_ms"] for row in rows]]
        ax.bar([position + offset for position in positions], [row["median_ms"] for row in rows],
               width=0.34, yerr=errors, color=COLORS[mode], label=mode.title(),
               error_kw={"capsize": 2, "elinewidth": 0.7})
    ax.set_xticks(positions)
    ax.set_xticklabels(["H2D", "Kernel", "D2H", "End-to-end"], fontsize=7)
    style_axis(ax, "", "Time (ms)", "2048x2048, 7x7, 16x16 block")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "transfer_breakdown_2048_k7.png", "New transfer-measurement batch, medians and Q1-Q3. Components were sampled in separate phases; their medians are not additive. Buffers were preallocated.")

    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    ax.axhspan(startup_stats["q1_ms"], startup_stats["q3_ms"], color=COLORS["basic"], alpha=0.12, label="Q1-Q3")
    ax.axhline(startup_stats["median_ms"], color=COLORS["basic"], linestyle="--",
               label=f"Median {startup_stats['median_ms']:.3f} ms")
    ax.plot(range(1, 11), startup, "o", color="0.25", markersize=4)
    ax.set_xticks(range(1, 11))
    ax.set_ylim(0, max(startup) * 1.15)
    style_axis(ax, "Fresh process number", "Initialization API time (ms)", "CUDA initialization (10 processes)")
    ax.legend(frameon=False, loc="lower left")
    save(fig, "cuda_startup.png", "Ten fresh processes, one initialization API observation each: cudaSetDevice(0) plus cudaDeviceSynchronize. Excludes process launch, explicit buffer allocation and an actual convolution call.")

    manifest = {
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "figures": figures,
        "source_files": data.sources,
        "selected_measurements": list(data.selected.values()),
        "startup_summary": startup_stats,
        "verified_raw_observations": raw_count,
        "openmp_scaling": [{"threads": threads, "speedup": speedup, "efficiency_percent": efficiency}
                           for threads, speedup, efficiency in zip(THREADS, speedups, efficiencies)],
        "notes": [
            "Time error bars show within-batch Q1-Q3, not confidence intervals.",
            "Primary curves use explicitly named primary CSVs; recheck batches are not pooled or substituted.",
            "Block and transfer datasets are separate batches with their own source files.",
            "There is no inference that differing GPU medians alone establish a causal hardware bottleneck.",
            "Raw iteration records are available for the two new transfer configurations only.",
            "The experiments vary selected factors separately; this is not a complete factorial matrix.",
        ],
    }
    (output / "figure_sources.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Created {len(figures)} PNG figures and figure_sources.json")


if __name__ == "__main__":
    main()
