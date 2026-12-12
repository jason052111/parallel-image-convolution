#!/usr/bin/env python3
"""Audit one saved study and derive tables without modifying old report inputs."""
import argparse
import collections
import csv
import hashlib
import json
import math
import pathlib
import statistics


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        require(reader.fieldnames and rows, f'Empty CSV: {path}')
        require(all(None not in row and None not in row.values() for row in rows),
                f'Malformed CSV: {path}')
        return rows


def number(row, field, minimum=0):
    value = float(row[field])
    require(math.isfinite(value) and value >= minimum, f'Invalid {field}: {row}')
    return value


def quantile(values, fraction):
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lower, upper = math.floor(position), math.ceil(position)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def check_statistics(summary, values, tolerance):
    for field, fraction in [('median_ms', .5), ('q1_ms', .25), ('q3_ms', .75)]:
        observed = number(summary, field)
        expected = quantile(values, fraction)
        require(math.isclose(observed, expected, abs_tol=tolerance, rel_tol=1e-8),
                f'{field} disagrees with raw observations: {observed} vs {expected}')
    require(float(summary['median_ms']) > 0, 'Nonpositive median')


def write_csv(path, rows):
    require(bool(rows), f'No rows for {path}')
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit(root, write_outputs=True, verbose=True):
    root = root.resolve()
    config = json.loads((root / 'config.json').read_text(encoding='utf-8'))
    rounds, runs, profile_runs = (int(config[k]) for k in ('ROUNDS', 'RUNS', 'PROFILE_RUNS'))
    image, kernel = int(config['STUDY_IMAGE']), int(config['STUDY_KERNEL'])
    require(rounds > 0 and runs > 0 and profile_runs > 0, 'Invalid run configuration')
    require(config['static_threads'] == [1, 2, 4, 6, 8, 12, 16], 'Unexpected static thread matrix')
    require(config['schedule_threads'] == [4, 6, 8, 12, 16], 'Unexpected scheduling thread matrix')
    require(config['schedules'] == ['static', 'dynamic,1', 'dynamic,16', 'guided'],
            'Unexpected schedules')
    expected = set()

    def key(batch, suite, mode, size, threads, schedule='static', chunk=0):
        return (batch, suite, mode, size, size, kernel, threads, schedule, chunk)

    for batch in range(1, rounds + 1):
        expected.add(key(batch, 'static_scaling', 'serial', image, 1))
        for threads in config['static_threads']:
            expected.add(key(batch, 'static_scaling', 'original', image, threads))
        for threads in config['schedule_threads']:
            for schedule, chunk in [('static', 0), ('dynamic', 1), ('dynamic', 16), ('guided', 1)]:
                expected.add(key(batch, 'scheduling', 'runtime', image, threads, schedule, chunk))
                expected.add(key(batch, 'thread_profiles', 'profile', image, threads, schedule, chunk))
        for size in config['sizes']:
            for mode, threads in [('serial', 1), ('original', 4), ('original', 16)]:
                expected.add(key(batch, 'image_scaling', mode, size, threads))
            if config['WITH_CUDA']:
                for mode in ['basic', 'shared']:
                    expected.add(key(batch, 'cuda', mode, size, 0, 'none'))

    def local_file(relative):
        require(bool(relative), 'Missing file path in manifest')
        path = (root / relative).resolve()
        require(path.is_relative_to(root), f'File escapes study directory: {relative}')
        require(path.is_file(), f'Missing file: {path}')
        return path

    # The archived sources, rather than today's working files, define this run.
    for line in (root / 'source_sha256.txt').read_text(encoding='utf-8').splitlines():
        digest, name = line.split(maxsplit=1)
        snapshot = local_file('source/' + name.lstrip('*'))
        require(hashlib.sha256(snapshot.read_bytes()).hexdigest() == digest,
                f'Source snapshot hash mismatch: {snapshot}')

    manifest = read_csv(root / 'manifest.csv')
    observed = set()
    used_files = set()
    cpu_rows, gpu_rows, thread_rows, balance_rows = [], [], [], []
    raw_count = 0
    for item in manifest:
        batch = int(item['round'])
        suite, mode = item['suite'], item['mode']
        width, height, size, threads, chunk = (int(item[k]) for k in
                                              ('width', 'height', 'kernel', 'threads', 'chunk'))
        schedule = item['schedule']
        identity = (batch, suite, mode, width, height, size, threads, schedule, chunk)
        require(identity in expected and identity not in observed, f'Unexpected/duplicate run: {identity}')
        observed.add(identity)
        for field in ['summary_file', 'samples_file', 'profile_file']:
            if item[field]:
                require(item[field] not in used_files, f'Reused input: {item[field]}')
                used_files.add(item[field])

        def metadata(row, gpu=False):
            for field, value in [('width', width), ('height', height), ('kernel', size)]:
                require(int(row[field]) == value, f'Metadata mismatch ({field}): {identity}')
            if not gpu:
                expected_schedule = 'none' if mode == 'serial' else schedule
                require(row['schedule'] == expected_schedule and int(row['chunk']) == chunk,
                        f'Schedule mismatch: {identity}')
                require(int(row['requested_threads']) == threads, f'Thread request mismatch: {identity}')

        if suite == 'thread_profiles':
            rows = read_csv(local_file(item['profile_file']))
            require(len(rows) == profile_runs * threads, f'Incomplete per-thread data: {identity}')
            by_iteration = collections.defaultdict(list)
            by_thread = collections.defaultdict(list)
            for row in rows:
                metadata(row)
                require(int(row['team_threads']) == threads, f'Actual team mismatch: {identity}')
                start = number(row, 'start_offset_ms')
                work = number(row, 'work_wall_ms')
                finish = number(row, 'finish_offset_ms')
                number(row, 'barrier_span_ms')
                number(row, 'work_thread_cpu_ms', -1)
                require(abs(finish - start - work) < 3e-8, 'Inconsistent thread timestamps')
                require(int(row['rows']) >= 0, 'Negative row count')
                by_iteration[int(row['iteration'])].append(row)
                by_thread[int(row['thread_id'])].append(row)
            require(set(by_iteration) == set(range(1, profile_runs + 1)), 'Missing diagnostic iteration')
            for iteration, group in sorted(by_iteration.items()):
                require(len(group) == threads and {int(r['thread_id']) for r in group} == set(range(threads)),
                        f'Missing/duplicate thread: {identity}, iteration={iteration}')
                counts = [int(r['rows']) for r in group]
                require(sum(counts) == height, f'Rows do not sum to image height: {identity}')
                if schedule == 'static':
                    require(max(counts) - min(counts) <= 1, 'Static distribution is not balanced by rows')
                finish_times = [float(r['finish_offset_ms']) for r in group]
                balance_rows.append(dict(round=batch, schedule=schedule, chunk=chunk, threads=threads,
                    iteration=iteration, min_rows=min(counts), max_rows=max(counts),
                    finish_spread_ms=max(finish_times) - min(finish_times),
                    first_finish_ms=min(finish_times), last_finish_ms=max(finish_times),
                    mean_barrier_span_ms=statistics.mean(float(r['barrier_span_ms']) for r in group),
                    source=item['profile_file']))
            for tid, group in sorted(by_thread.items()):
                cpus = sorted({int(r[field]) for r in group for field in ['cpu_start', 'cpu_end']
                               if int(r[field]) >= 0})
                cpu_times = [float(r['work_thread_cpu_ms']) for r in group if float(r['work_thread_cpu_ms']) >= 0]
                thread_rows.append(dict(round=batch, schedule=schedule, chunk=chunk, threads=threads,
                    thread_id=tid, iterations=len(group),
                    median_rows=statistics.median(int(r['rows']) for r in group),
                    median_work_wall_ms=statistics.median(float(r['work_wall_ms']) for r in group),
                    median_thread_cpu_ms=statistics.median(cpu_times) if cpu_times else '',
                    median_finish_offset_ms=statistics.median(float(r['finish_offset_ms']) for r in group),
                    median_barrier_span_ms=statistics.median(float(r['barrier_span_ms']) for r in group),
                    guest_cpu_ids_at_endpoints=';'.join(map(str, cpus)), source=item['profile_file']))
            continue

        summary = read_csv(local_file(item['summary_file']))
        raw = read_csv(local_file(item['samples_file']))
        raw_count += len(raw)
        if suite == 'cuda':
            scopes = {'h2d', 'kernel', 'd2h', 'end_to_end'}
            require(len(summary) == 4 and {r['timing_scope'] for r in summary} == scopes,
                    f'Incomplete CUDA scopes: {identity}')
            require(len(raw) == runs * 4, f'Incomplete CUDA raw data: {identity}')
            for row in raw + summary:
                metadata(row, gpu=True)
                require(row['implementation'] == 'cuda_' + mode, 'CUDA implementation mismatch')
                require(int(row['block_x']) == 16 and int(row['block_y']) == 16, 'Unexpected GPU block')
                require(row['timing_scope'] in scopes, 'Unexpected timing scope')
            for row in summary:
                scope = row['timing_scope']
                group = [r for r in raw if r['timing_scope'] == scope]
                require(len(group) == runs and {int(r['iteration']) for r in group} == set(range(1, runs + 1)),
                        f'Missing CUDA iteration: {identity}')
                require(int(row['runs']) == runs, 'Wrong CUDA sample count')
                check_statistics(row, [number(r, 'elapsed_ms') for r in group], 2e-6)
                if scope in {'kernel', 'end_to_end'}:
                    require(number(row, 'max_absolute') <= 1e-4 and number(row, 'relative_l2') <= 1e-4,
                            'CUDA correctness check failed')
                else:
                    require(not row['max_absolute'] and not row['relative_l2'], 'Transfer has error metrics')
                gpu_rows.append(dict(round=batch, source=item['summary_file'], **row))
            continue

        require(len(summary) == 1 and len(raw) == runs, f'Incomplete CPU data: {identity}')
        row = summary[0]
        implementation = 'serial' if mode == 'serial' else 'openmp_' + mode
        for record in raw + summary:
            metadata(record)
            require(record['implementation'] == implementation, 'CPU implementation mismatch')
        require({int(r['iteration']) for r in raw} == set(range(1, runs + 1)), 'Missing CPU iteration')
        require(int(row['runs']) == runs and int(row['warmup']) == config['warmup'], 'Wrong sample counts')
        require(int(row['team_threads']) == threads, f'Actual team/probe mismatch: {identity}')
        require(row['team_measurement'] == ('each_call' if mode == 'runtime' else 'probe'),
                'Wrong team measurement description')
        require(row['proc_bind'] == config['OMP_PROC_BIND'] and row['places'] == config['OMP_PLACES'],
                'Affinity environment differs from run configuration')
        require(number(row, 'max_absolute') <= 1e-4 and number(row, 'relative_l2') <= 1e-4,
                'CPU correctness check failed')
        check_statistics(row, [number(r, 'elapsed_ms') for r in raw], 3e-8)
        cpu_rows.append(dict(round=batch, suite=suite, source=item['summary_file'], **row))

    require(observed == expected, f'Missing runs: {sorted(expected - observed)}')
    derived = root / 'derived'
    if write_outputs:
        derived.mkdir(exist_ok=True)

    def write_table(path, rows):
        if write_outputs:
            write_csv(path, rows)

    write_table(derived / 'cpu_summary.csv', cpu_rows)
    write_table(derived / 'thread_summary.csv', thread_rows)
    write_table(derived / 'thread_balance.csv', balance_rows)
    static_rows, schedule_rows, image_rows, bridge_rows = [], [], [], []
    for row in cpu_rows:
        batch, suite = int(row['round']), row['suite']
        threads, width = int(row['requested_threads']), int(row['width'])
        elapsed = float(row['median_ms'])
        peers = [r for r in cpu_rows if int(r['round']) == batch and r['suite'] == suite
                 and int(r['width']) == width]
        base = dict(round=batch, width=width, height=int(row['height']), kernel=int(row['kernel']),
                    threads=threads, median_ms=elapsed, source=row['source'])
        if suite in {'static_scaling', 'image_scaling'}:
            serial = next(r for r in peers if r['implementation'] == 'serial')
            speedup = float(serial['median_ms']) / elapsed
            record = dict(**base, implementation=row['implementation'], speedup_vs_serial=speedup,
                          efficiency_percent=100 * speedup / threads,
                          serial_source=serial['source'])
            (static_rows if suite == 'static_scaling' else image_rows).append(record)
        elif suite == 'scheduling':
            baseline = next(r for r in peers if int(r['requested_threads']) == threads
                            and r['schedule'] == 'static')
            schedule_rows.append(dict(**base, schedule=row['schedule'], chunk=int(row['chunk']),
                speedup_vs_runtime_static=float(baseline['median_ms']) / elapsed,
                runtime_static_source=baseline['source']))
            if row['schedule'] == 'static':
                original = next(r for r in cpu_rows if int(r['round']) == batch
                                and r['suite'] == 'static_scaling'
                                and r['implementation'] == 'openmp_original'
                                and int(r['requested_threads']) == threads)
                bridge_rows.append(dict(**base, original_static_ms=float(original['median_ms']),
                    original_over_runtime_ratio=float(original['median_ms']) / elapsed,
                    original_source=original['source']))
    write_table(derived / 'static_scaling.csv', static_rows)
    write_table(derived / 'scheduling_comparison.csv', schedule_rows)
    write_table(derived / 'image_scaling.csv', image_rows)
    write_table(derived / 'original_vs_runtime_static.csv', bridge_rows)
    if gpu_rows:
        write_table(derived / 'gpu_summary.csv', gpu_rows)
        comparisons = []
        for gpu in gpu_rows:
            if gpu['timing_scope'] not in {'kernel', 'end_to_end'}:
                continue
            cpu = next(r for r in image_rows if r['round'] == gpu['round']
                       and r['width'] == int(gpu['width']) and r['threads'] == 16)
            comparisons.append(dict(round=gpu['round'], width=gpu['width'], kernel=gpu['kernel'],
                cpu_threads=16, cpu_ms=cpu['median_ms'], gpu=gpu['implementation'],
                timing_scope=gpu['timing_scope'], gpu_ms=gpu['median_ms'],
                speedup_vs_cpu16=cpu['median_ms'] / float(gpu['median_ms']),
                cpu_source=cpu['source'], gpu_source=gpu['source']))
        write_table(derived / 'cpu16_vs_gpu.csv', comparisons)
    notes = '''Each round remains separate. Do not average quartiles or pool 3x30 samples as one run.
static_scaling/image_scaling call the original schedule(static) kernel.
scheduling compares the SAME runtime loop across schedules; its baseline is runtime static.
original_vs_runtime_static is a control for the two code paths, not a scheduling speedup.
thread profiles are separate instrumented passes, not primary performance measurements.
finish_offset_ms is recorded BEFORE the loop-end barrier, on one steady_clock time base.
barrier_span_ms includes waiting plus synchronization overhead; it is not pure CPU idle time.
guest_cpu_ids_at_endpoints are WSL guest IDs, not verified host P/E core identities.
Equal CPU IDs at the endpoints do not exclude migration between those samples.
Thread IDs are local to each process; do not track an OpenMP thread across different files.
More threads do not imply a known P-only or E-only placement; P/E causality needs host evidence.
For CPU/GPU charts label GPU kernel and end_to_end separately; keep both scopes.
'''
    if write_outputs:
        (derived / 'analysis_notes.txt').write_text(notes, encoding='utf-8')
    profile_count = profile_runs * sum(config['schedule_threads']) * 4 * rounds
    if verbose:
        print(f'PASS: {len(cpu_rows)} CPU configurations, {len(gpu_rows) // 4} CUDA configurations, '
              f'{raw_count} raw timing observations, {profile_count} per-thread records.')
        print(f'Coverage, source snapshots, sample quantiles, team sizes and row totals verified.\nTables: {derived}')
    return dict(cpu=cpu_rows, static=static_rows, scheduling=schedule_rows,
                images=image_rows, threads=thread_rows, balance=balance_rows,
                raw_count=raw_count, profile_count=profile_count)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=pathlib.Path)
    args = parser.parse_args()
    try:
        audit(args.directory)
    except (ValueError, KeyError, OSError, StopIteration) as exc:
        parser.exit(1, f'ERROR: {exc}\n')
