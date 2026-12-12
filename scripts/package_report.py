"""Package the LaTeX report and its figures for Overleaf using the standard library.

Run python3 scripts/package_report.py, or add --check-only to verify the saved ZIP.
This script does not compile or rewrite the PDF.
"""

import argparse
from pathlib import Path
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/final_report"
OUTPUT = ROOT / "output/final_report_overleaf.zip"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    # Normalize source text to LF so Windows and WSL produce the same content.
    files = {name: (REPORT / name).read_text(encoding="utf-8").encode("utf-8")
             for name in ("final_report.tex", "results.tex", "report_sources.json", "openmp_results.tex", "openmp_sources.json", "BUILD.txt")}
    source = files["final_report.tex"].decode("utf-8")
    figures = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", source)
    for name in sorted(set(figures)):
        files["figures/" + name] = (ROOT / "results/figures" / name).read_bytes()

    if not args.check_only:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, payload in files.items():
                archive.writestr(name, payload)

    with zipfile.ZipFile(OUTPUT) as archive:
        if archive.testzip() is not None or set(archive.namelist()) != set(files):
            raise ValueError("Overleaf package is incomplete; run make report-package")
        for name, payload in files.items():
            if archive.read(name) != payload:
                raise ValueError(f"Overleaf package is stale: {name}; run make report-package")
    print(f"Verified Overleaf package: {len(files)} files, {len(set(figures))} external figures.")
    if not args.check_only:
        print(OUTPUT)


if __name__ == "__main__":
    main()
