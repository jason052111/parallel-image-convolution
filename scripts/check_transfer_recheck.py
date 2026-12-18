#!/usr/bin/env python3
"""Audit all raw transfer recheck samples; retain batch and iteration order."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

SCOPES = ('h2d', 'kernel', 'd2h', 'end_to_end')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    require(rows and all(None not in row and None not in row.values() for row in rows), f'Invalid CSV: {path}')
    return rows


def quantile(values, fraction):
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def audit(root, write=True, plot=False):
    root = root.resolve()
    config = json.loads((root / 'config.json').read_text(encoding='utf-8'))
    runs, rounds, width, kernel = (int(config[k]) for k in ('RUNS', 'ROUNDS', 'TRANSFER_SIZE', 'TRANSFER_KERNEL'))
    require(min(runs, rounds, width, kernel) > 0 and kernel % 2 == 1, 'Invalid configuration')
    require(config['block_x'] == config['block_y'] == 16 and config['segment_size'] == 10, 'Unexpected block/segment configuration')

    def local(relative):
        path = (root / relative).resolve()
        require(path.is_relative_to(root) and path.is_file(), f'Missing/outside input: {relative}')
        return path

    for line in (root / 'source_sha256.txt').read_text(encoding='utf-8').splitlines():
        digest, name = line.split(maxsplit=1)
        require(hashlib.sha256(local('source/' + name.lstrip('*')).read_bytes()).hexdigest() == digest,
                f'Source snapshot hash mismatch: {name}')
    manifest = read_csv(root / 'manifest.csv')
    require(len(manifest) == rounds * 2, 'Incomplete configuration matrix')
    seen, files = set(), set()
    summaries, segments, paired = [], [], []
    h2d = {}
    for item in manifest:
        batch, order = int(item['round']), int(item['order'])
        mode = item['mode']
        require(1 <= batch <= rounds and mode in ('basic', 'shared') and (batch, mode) not in seen,
                'Duplicate/unexpected batch or mode')
        seen.add((batch, mode))
        expected_order = ('basic', 'shared') if batch % 2 else ('shared', 'basic')
        require(order in (1, 2) and expected_order[order - 1] == mode, 'Execution order mismatch')
        require([int(item[k]) for k in ('width', 'height', 'kernel', 'runs')] == [width, width, kernel, runs],
                'Manifest metadata mismatch')
        for field in ('summary_file', 'samples_file'):
            require(item[field] not in files, 'Input file reused across configurations')
            files.add(item[field])
        summary = read_csv(local(item['summary_file']))
        raw = read_csv(local(item['samples_file']))
        require(len(summary) == 4 and {r['timing_scope'] for r in summary} == set(SCOPES), 'Missing summary scope')
        require(len(raw) == 4 * runs, 'Missing raw observations')
        for row in summary + raw:
            require(row['implementation'] == 'cuda_' + mode, 'Wrong implementation')
            require([int(row[k]) for k in ('width', 'height', 'kernel', 'block_x', 'block_y')]
                    == [width, width, kernel, 16, 16], 'CSV metadata mismatch')
            require(math.isfinite(float(row['sigma'])) and abs(float(row['sigma']) - kernel / 6) < 1e-5,
                    'Wrong sigma')
            require(row['timing_scope'] in SCOPES, 'Unknown timing scope')
        for row in summary:
            scope = row['timing_scope']
            require(int(row['runs']) == runs, 'Summary sample count mismatch')
            selected = [r for r in raw if r['timing_scope'] == scope]
            require(len(selected) == runs and [int(r['iteration']) for r in selected] == list(range(1, runs + 1)),
                    'Missing/duplicate/reordered raw iteration')
            values = [float(r['elapsed_ms']) for r in selected]
            require(all(math.isfinite(v) and v > 0 for v in values), 'Invalid raw duration')
            for field, fraction in [('q1_ms', .25), ('median_ms', .5), ('q3_ms', .75)]:
                observed = float(row[field])
                require(math.isfinite(observed) and abs(observed - quantile(values, fraction)) < 1.1e-6,
                        f'Raw/summary mismatch: batch {batch}, {mode}, {scope}, {field}')
            if scope in ('kernel', 'end_to_end'):
                for field in ('max_absolute', 'relative_l2'):
                    error = float(row[field])
                    require(math.isfinite(error) and 0 <= error <= 1e-4, 'Output correctness check failed')
            else:
                require(not row['max_absolute'] and not row['relative_l2'] and not row['mpixels_per_second'],
                        'Transfer-only row contains convolution metrics')
            summaries.append(dict(round=batch, order=order, source=item['summary_file'], **row))
            if scope == 'h2d':
                h2d[batch, mode] = values
                for offset in range(0, runs, 10):
                    part = values[offset:offset + 10]
                    segments.append(dict(round=batch, order=order, mode=mode, first_iteration=offset + 1,
                        last_iteration=offset + len(part), count=len(part), median_ms=median(part),
                        q1_ms=quantile(part, .25), q3_ms=quantile(part, .75), source=item['samples_file']))
    require(seen == {(b, m) for b in range(1, rounds + 1) for m in ('basic', 'shared')}, 'Missing run')
    for batch in range(1, rounds + 1):
        basic, shared = (median(h2d[batch, mode]) for mode in ('basic', 'shared'))
        paired.append(dict(round=batch, first_mode='basic' if batch % 2 else 'shared',
            basic_median_ms=basic, shared_median_ms=shared, shared_minus_basic_ms=shared - basic,
            shared_over_basic=shared / basic))
    if write:
        derived = root / 'derived'
        derived.mkdir(exist_ok=True)
        for name, rows in [('transfer_summary.csv', summaries), ('h2d_segments.csv', segments), ('h2d_comparison.csv', paired)]:
            with (derived / name).open('w', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        (derived / 'READ_ME.txt').write_text(
            'All original timed observations are retained, including the first 10.\n'
            'transfer_summary.csv: per-mode, per-batch medians and quartiles for four separate phases.\n'
            'h2d_segments.csv: chronological groups of 10 observations, for diagnosing time drift only.\n'
            'h2d_comparison.csv: within-batch mode comparison; runs are sequential, not simultaneous.\n'
            'Batches are not pooled. Segment summaries do not replace the complete-run median.\n'
            'Warmups and transfer code match the original benchmark; RUNS defaults to 100 here.\n'
            'GPU/load snapshots bracket each process; they cannot identify every interference event.\n'
            'New results are separate from the historical 30-run transfer dataset.\n', encoding='utf-8')
    if plot:
        require(write, 'Plot output is disabled during read-only audit')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
        fig, axes = plt.subplots(math.ceil(rounds / 2), 2, figsize=(8.0, 2.6 * math.ceil(rounds / 2)), squeeze=False)
        for batch, ax in enumerate(axes.flat, 1):
            if batch > rounds:
                ax.axis('off')
                continue
            for mode, color in [('basic', '#0072B2'), ('shared', '#008E78')]:
                ax.plot(range(1, runs + 1), h2d[batch, mode], '.-', color=color, label=mode.title(), linewidth=.8, markersize=2.5)
            first = 'Basic' if batch % 2 else 'Shared'
            ax.set(title=f'Batch {batch}, {first} first', xlabel='Timed H2D iteration', ylabel='H2D elapsed time (ms)')
            ax.grid(alpha=.2)
            ax.legend()
        fig.suptitle(f'H2D recheck: {width}x{width}, k={kernel}, block 16x16; every timed sample retained')
        fig.tight_layout(rect=(0, 0, 1, .95))
        fig.savefig(root / 'derived/h2d_by_iteration.png', dpi=250, bbox_inches='tight')
        plt.close(fig)
    print(f'PASS: {rounds * 2} configurations, {rounds * 2 * 4 * runs} raw observations; '
          'quantiles, metadata, chronology, source snapshots and output errors verified.')
    if write:
        print(f'Tables: {root / "derived"}')
    return dict(summaries=summaries, segments=segments, paired=paired)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--plot', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    require(not (args.plot and args.check_only), '--plot and --check-only are mutually exclusive')
    try:
        audit(args.directory, write=not args.check_only, plot=args.plot)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f'ERROR: {error}\n')
