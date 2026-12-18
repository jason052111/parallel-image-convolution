"""Validate the report's selected data and generate tables and a batch plot.

Run from any directory: python3 scripts/prepare_report.py [--no-plot | --check-only]
Existing primary figures and CSVs are never rewritten.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/final_report"
STABILITY = "results/cuda/block_stability/20261205_164145"
SOURCES = {}
RAW_COUNT = 0


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(relative):
    path = ROOT / relative
    SOURCES[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def quantile(values, fraction):
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def summary(relative, implementation, size, kernel, shape=None, threads=None):
    rows = read(relative)
    expected = {"kernel", "end_to_end"} if shape else {"cpu"}
    if shape and len(rows) == 4:
        expected |= {"h2d", "d2h"}
    result = {}
    for row in rows:
        scope = row.get("timing_scope", "cpu")
        require(scope not in result, f"Duplicate scope: {relative}")
        require(row["implementation"] == implementation, relative)
        require([int(row[x]) for x in ("width", "height", "kernel", "runs")]
                == [size, size, kernel, 30], relative)
        require(abs(float(row["sigma"]) - kernel / 6) < 1e-5, relative)
        if shape:
            require(tuple(int(row[x]) for x in ("block_x", "block_y")) == shape, relative)
        else:
            require(int(row["threads"]) == threads, relative)
        for field in ("median_ms", "q1_ms", "q3_ms"):
            row[field] = float(row[field])
            require(math.isfinite(row[field]) and row[field] > 0, relative)
        require(row["q1_ms"] <= row["median_ms"] <= row["q3_ms"], relative)
        if scope in {"kernel", "end_to_end"}:
            for field in ("max_absolute", "relative_l2"):
                row[field] = float(row[field])
                require(math.isfinite(row[field]) and 0 <= row[field] <= 1e-4, relative)
        result[scope] = row
    require(set(result) == expected, f"Wrong timing scopes: {relative}")
    return result


def cpu(size, kernel=7, threads=None):
    implementation = "serial" if threads is None else "openmp"
    prefix = "serial" if threads is None else f"openmp_t{threads}"
    return summary(f"results/{prefix}_{size}_k{kernel}.csv", implementation,
                   size, kernel, threads=threads or 1)["cpu"]


def gpu(size, kernel, mode, base="results/cuda", shape=(16, 16), suffix=""):
    return summary(f"{base}/{mode}_{size}_k{kernel}{suffix}.csv",
                   "cuda_" + mode, size, kernel, shape=shape)


def check_raw(relative, expected):
    global RAW_COUNT
    rows = read(relative)
    require(len(rows) == 120, relative)
    for scope, row in expected.items():
        selected = [r for r in rows if r["timing_scope"] == scope]
        require(sorted(int(r["iteration"]) for r in selected) == list(range(1, 31)), relative)
        for sample in selected:
            for field in ("implementation", "width", "height", "kernel", "block_x", "block_y"):
                require(sample[field] == row[field], relative + ": " + field)
            require(abs(float(sample["sigma"]) - float(row["sigma"])) < 1e-5, relative)
        values = [float(r["elapsed_ms"]) for r in selected]
        require(all(math.isfinite(v) and v > 0 for v in values), relative)
        for field, fraction in (("q1_ms", .25), ("median_ms", .5), ("q3_ms", .75)):
            require(abs(quantile(values, fraction) - row[field]) < 1.1e-6,
                    f"Raw/summary mismatch: {relative}, {scope}, {field}")
    RAW_COUNT += len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--check-only", action="store_true",
                        help="Validate data and saved report tables without writing files")
    args = parser.parse_args()
    from prepare_openmp_report import build as build_openmp_report
    build_openmp_report(check_only=args.check_only, plot=not (args.check_only or args.no_plot))
    from prepare_h2d_report import build as build_h2d_report
    build_h2d_report(check_only=args.check_only)
    if not args.check_only:
        REPORT.mkdir(parents=True, exist_ok=True)
    commands = []

    def rows_command(name, rows):
        commands.append("\\newcommand{\\" + name + "}{%\n" + "\n".join(
            " & ".join(str(x) for x in row) + r" \\" for row in rows) + "\n}\n")

    image = []
    for size in (256, 512, 1024, 2048, 4096):
        serial, omp = cpu(size), cpu(size, threads=4)
        basic, shared = (gpu(size, 7, mode) for mode in ("basic", "shared"))
        values = [serial["median_ms"], omp["median_ms"],
                  basic["end_to_end"]["median_ms"], shared["end_to_end"]["median_ms"]]
        image.append({"size": size, "times_ms": values,
                      "speedups": [values[0] / v for v in values[1:]],
                      "gpu_kernel_ms": [basic["kernel"]["median_ms"], shared["kernel"]["median_ms"]]})
    rows_command("ReportImageRows", [[r["size"]] + [f"{v:.3f}" for v in r["times_ms"]] for r in image])

    scaling = []
    base = cpu(2048)["median_ms"]
    for threads in (1, 2, 4, 8, 16):
        row = cpu(2048, threads=threads)
        speedup = base / row["median_ms"]
        scaling.append({"threads": threads, "time_ms": row["median_ms"],
                        "speedup": speedup, "efficiency_percent": speedup / threads * 100})
    rows_command("ReportOmpRows", [[r["threads"], f'{r["time_ms"]:.3f}', f'{r["speedup"]:.3f}',
                                    f'{r["efficiency_percent"]:.1f}'] for r in scaling])

    kernel_results = []
    for kernel in (3, 7, 15, 31):
        s, o = cpu(2048, kernel), cpu(2048, kernel, 4)
        b, h = (gpu(2048, kernel, mode) for mode in ("basic", "shared"))
        values = [s["median_ms"], o["median_ms"], b["kernel"]["median_ms"],
                  h["kernel"]["median_ms"], b["end_to_end"]["median_ms"], h["end_to_end"]["median_ms"]]
        kernel_results.append({"kernel": kernel, "values_ms": values})
    rows_command("ReportKernelRows", [[r["kernel"]] + [f"{v:.3f}" for v in r["values_ms"]]
                                      for r in kernel_results])

    transfers = {}
    for mode in ("basic", "shared"):
        result = gpu(2048, 7, mode, "results/cuda/transfer_breakdown")
        check_raw(f"results/cuda/transfer_breakdown/{mode}_2048_k7_samples.csv", result)
        transfers[mode] = result
    rows_command("ReportTransferRows", [[mode.title()] + [f'{transfers[mode][scope]["median_ms"]:.3f}'
                   for scope in ("h2d", "kernel", "d2h", "end_to_end")] for mode in transfers])

    stability = []
    paired = []
    for kernel in (7, 31):
        for mode in ("basic", "shared"):
            shape_results = {}
            for bx, by in ((16, 16), (32, 8)):
                batches = []
                for run in (1, 2, 3):
                    suffix = f"_b{bx}x{by}"
                    result = gpu(2048, kernel, mode, f"{STABILITY}/r{run}", (bx, by), suffix)
                    check_raw(f"{STABILITY}/r{run}/{mode}_2048_k{kernel}{suffix}_samples.csv", result)
                    batches.append(result)
                shape_results[(bx, by)] = batches
                stability.append({"kernel": kernel, "mode": mode, "shape": [bx, by],
                                  "kernel_ms": [r["kernel"]["median_ms"] for r in batches],
                                  "end_to_end_ms": [r["end_to_end"]["median_ms"] for r in batches]})
            paired.append({"kernel": kernel, "mode": mode,
                           **{scope + "_ratios_16_over_32": [
                               shape_results[(16, 16)][i][scope]["median_ms"] /
                               shape_results[(32, 8)][i][scope]["median_ms"] for i in range(3)]
                              for scope in ("kernel", "end_to_end")}})
    rows_command("ReportBlockRows", [[r["kernel"], r["mode"].title()] +
                  [f"{v:.3f}" for v in r["kernel_ratios_16_over_32"]] +
                  [f'{min(r["end_to_end_ratios_16_over_32"]):.3f}--{max(r["end_to_end_ratios_16_over_32"]):.3f}']
                  for r in paired])

    startup = [float(read(f"results/cuda/startup/run_{i}.csv")[0]["elapsed_ms"]) for i in range(1, 11)]
    startup_stats = {"median_ms": median(startup), "min_ms": min(startup), "max_ms": max(startup)}
    manifest = json.loads((ROOT / "results/figures/figure_sources.json").read_text(encoding="utf-8"))
    for entry in manifest["source_files"]:
        # The existing figure manifest stores source entries as records.
        if isinstance(entry, str):
            path, expected_hash = entry, manifest["source_files"][entry]
            if isinstance(expected_hash, dict):
                expected_hash = expected_hash["sha256"]
        else:
            path, expected_hash = entry["path"], entry["sha256"]
        actual_hash = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        require(actual_hash == expected_hash, f"Stale primary figure source: {path}")
        SOURCES[path] = actual_hash

    require(RAW_COUNT == 3120, "Expected 2880 stability + 240 transfer records")
    audit = {"source_files": SOURCES, "verified_raw_observations": RAW_COUNT,
             "stability_raw_observations": 2880, "image_results": image,
             "openmp_scaling": scaling, "kernel_results": kernel_results,
             "transfer_results": transfers, "block_stability": stability,
             "block_paired_ratios": paired, "startup": startup_stats,
             "notes": ["Ratios use separately measured medians; no pooling of different batches.",
                       "Q1-Q3 describes within-batch variation, not a confidence interval."]}
    table_text = "% Generated by scripts/prepare_report.py\n" + "\n".join(commands)
    if args.check_only:
        require((REPORT / "results.tex").read_text(encoding="utf-8") == table_text,
                "Report tables are stale; run make report-data")
        require(json.loads((REPORT / "report_sources.json").read_text(encoding="utf-8")) == audit,
                "Report source manifest is stale; run make report-data")
        print(f"Verified {len(SOURCES)} CSV sources, {RAW_COUNT} raw observations, and saved report tables.")
        return
    with (REPORT / "results.tex").open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(table_text)
    with (REPORT / "report_sources.json").open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: audit[k] for k in ("image_results", "openmp_scaling", "kernel_results",
                                           "block_paired_ratios", "startup")}, indent=2))
    print(f"Verified {len(SOURCES)} CSV sources and {RAW_COUNT} raw observations.")

    if not args.no_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                             "axes.titlesize": 9, "legend.fontsize": 7})
        fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.0))
        for r in stability:
            color = "#176b91" if r["mode"] == "basic" else "#c55721"
            style = "-" if r["shape"] == [16, 16] else "--"
            label = f'{r["mode"].title()} {r["shape"][0]}x{r["shape"][1]}'
            row = 0 if r["kernel"] == 7 else 1
            for col, scope in enumerate(("kernel_ms", "end_to_end_ms")):
                axes[row, col].plot((1, 2, 3), r[scope], "o" + style, color=color,
                                    label=label, linewidth=1.1, markersize=3)
        for row, kernel in enumerate((7, 31)):
            for col, title in enumerate(("Kernel", "End-to-end")):
                ax = axes[row, col]
                ax.set(title=f"{title}, {kernel}x{kernel}", xlabel="Batch", ylabel="Median time (ms)", xticks=(1, 2, 3))
                ax.spines[["top", "right"]].set_visible(False)
                ax.grid(axis="y", alpha=.25)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=4, loc="upper center", frameon=False)
        fig.tight_layout(rect=(0, 0, 1, .92))
        destination = ROOT / "results/figures/block_stability_report.png"
        fig.savefig(destination, dpi=600, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"Created {destination}")


if __name__ == "__main__":
    main()
