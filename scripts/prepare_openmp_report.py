"""Build figures and report tables from the explicitly selected OpenMP study.

Uses only the standard library unless figures are requested. Old measurements
and old figures remain intact. CPU and GPU image data are from different batches.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

from check_openmp_study import audit, require

ROOT = Path(__file__).resolve().parents[1]
STUDY = 'results/openmp_study/20261212_105511_false'
REPORT = ROOT / 'docs/final_report'
FIGURES = ROOT / 'results/figures'
SCHEDULES = [('static', 0), ('dynamic', 1), ('dynamic', 16), ('guided', 1)]
LABELS = ['Static', 'Dynamic,1', 'Dynamic,16', 'Guided']


def collect():
    data = audit(ROOT / STUDY, write_outputs=False, verbose=False)
    config = json.loads((ROOT / STUDY / 'config.json').read_text(encoding='utf-8'))
    require(config['ROUNDS'] == 3 and config['RUNS'] == config['PROFILE_RUNS'] == 30,
            'Report requires the completed three-batch 30-run experiment')
    require(config['STUDY_IMAGE'] == 2048 and config['STUDY_KERNEL'] == 7,
            'Unexpected report experiment conditions')
    sources = {}

    def source(relative):
        sources[relative] = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()

    for name in ['config.json', 'manifest.csv', 'source_sha256.txt']:
        source(f'{STUDY}/{name}')
    with (ROOT / STUDY / 'manifest.csv').open(encoding='utf-8', newline='') as stream:
        for item in csv.DictReader(stream):
            for field in ['summary_file', 'samples_file', 'profile_file']:
                if item[field]:
                    source(f'{STUDY}/{item[field]}')
    scaling = []
    for threads in config['static_threads']:
        group = [r for r in data['static'] if r['implementation'] == 'openmp_original' and r['threads'] == threads]
        scaling.append(dict(threads=threads, time_ms=[r['median_ms'] for r in group],
            speedup=[r['speedup_vs_serial'] for r in group],
            efficiency_percent=[r['efficiency_percent'] for r in group]))
    scheduling = []
    profile = []
    for threads in config['schedule_threads']:
        for schedule, chunk in SCHEDULES:
            group = [r for r in data['scheduling'] if r['threads'] == threads
                     and r['schedule'] == schedule and r['chunk'] == chunk]
            scheduling.append(dict(threads=threads, schedule=schedule, chunk=chunk,
                time_ms=[r['median_ms'] for r in group],
                reduction_percent=[100 * (1 - 1 / r['speedup_vs_runtime_static']) for r in group]))
            batches = []
            for batch in (1, 2, 3):
                selected = [r for r in data['balance'] if r['round'] == batch and r['threads'] == threads
                            and r['schedule'] == schedule and r['chunk'] == chunk]
                batches.append(dict(round=batch, median_finish_spread_ms=median(r['finish_spread_ms'] for r in selected),
                                    min_rows=min(r['min_rows'] for r in selected), max_rows=max(r['max_rows'] for r in selected)))
            profile.append(dict(threads=threads, schedule=schedule, chunk=chunk, batches=batches))
    images = []
    for size in config['sizes']:
        cpu_times = {}
        for mode, threads, label in [('serial', 1, 'serial'), ('openmp_original', 4, 'omp4'), ('openmp_original', 16, 'omp16')]:
            cpu_times[label] = [r['median_ms'] for r in data['images'] if r['width'] == size
                               and r['implementation'] == mode and r['threads'] == threads]
        gpu = {}
        for mode in ['basic', 'shared']:
            relative = f'results/cuda/{mode}_{size}_k7.csv'
            source(relative)
            with (ROOT / relative).open(encoding='utf-8', newline='') as stream:
                rows = list(csv.DictReader(stream))
            result = next(r for r in rows if r['timing_scope'] == 'end_to_end')
            require(int(result['block_x']) == int(result['block_y']) == 16 and int(result['runs']) == 30,
                    'Unexpected historical GPU setting')
            gpu[mode] = {field: float(result[field]) for field in ['median_ms', 'q1_ms', 'q3_ms']}
        images.append(dict(size=size, cpu_ms=cpu_times, gpu_ms=gpu))
    audit_data = dict(study=STUDY, source_files=sources, verified_raw_observations=data['raw_count'],
        verified_thread_records=data['profile_count'], source_csv_count=sum(p.endswith('.csv') for p in sources),
        scaling=scaling, scheduling=scheduling, profile=profile, image_comparison=images,
        per_thread=data['threads'],
        notes=['CPU: three new batches, 30 runs each; GPU: original image experiment, one batch per setting.',
               'Image chart compares absolute times across different measurement periods; no contemporaneous causal speedup claim.',
               'Each point in scaling/scheduling is a separate batch median. No pooling of 90 timings.',
               'Thread completion diagnostics are instrumented passes, separate from primary performance timings.',
               'Guest CPU identifiers do not establish host P/E core identities.'])
    commands = []

    def command(name, rows):
        commands.append('\\newcommand{\\' + name + '}{%\n' + '\n'.join(
            ' & '.join(str(x) for x in row) + r' \\' for row in rows) + '\n}\n')

    command('ReportImageStudyRows', [[r['size']] + [f"{median(r['cpu_ms'][key]):.3f}" for key in ['serial', 'omp4', 'omp16']]
        + [f"{r['gpu_ms'][key]['median_ms']:.3f}" for key in ['basic', 'shared']] for r in images])
    command('ReportOmpStudyRows', [[r['threads'], f"{median(r['time_ms']):.3f}",
        f"{min(r['speedup']):.2f}--{max(r['speedup']):.2f}",
        f"{min(r['efficiency_percent']):.1f}--{max(r['efficiency_percent']):.1f}"] for r in scaling])
    command('ReportScheduleStudyRows', [[threads] + [f"{median(next(r for r in scheduling if r['threads']==threads
        and r['schedule']==s and r['chunk']==c)['time_ms']):.3f}" for s,c in SCHEDULES]
        for threads in config['schedule_threads']])
    p16 = [next(r for r in scheduling if r['threads']==16 and r['schedule']==s and r['chunk']==c) for s,c in SCHEDULES]
    command('ReportScheduleBatchRows', [[batch+1] + [f"{r['time_ms'][batch]:.3f}" for r in p16]
        + [f"{p16[1]['reduction_percent'][batch]:.1f}"] for batch in range(3)])
    table_text = '% Generated by scripts/prepare_openmp_report.py\n' + '\n'.join(commands)
    return audit_data, table_text


def build(check_only=False, plot=False):
    data, tex = collect()
    if check_only:
        require((REPORT / 'openmp_results.tex').read_text(encoding='utf-8') == tex, 'OpenMP report tables are stale')
        require(json.loads((REPORT / 'openmp_sources.json').read_text(encoding='utf-8')) == data,
                'OpenMP report sources are stale')
    else:
        (REPORT / 'openmp_results.tex').write_text(tex, encoding='utf-8', newline='\n')
        (REPORT / 'openmp_sources.json').write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n', encoding='utf-8', newline='\n')
    if plot:
        draw(data)
    print(f"Verified OpenMP supplement: {data['source_csv_count']} CSV sources, "
          f"{data['verified_raw_observations']} raw timings, {data['verified_thread_records']} thread records.")
    return data


def draw(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 9,
                         'legend.fontsize': 7, 'axes.spines.top': False, 'axes.spines.right': False})
    colors = ['#D37400', '#0072B2', '#008E78', '#7955A0']

    def save(fig, name):
        fig.savefig(FIGURES / name, dpi=450, bbox_inches='tight', facecolor='white')
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.7, 3.1))
    sizes = [str(r['size']) for r in data['image_comparison']]
    for label, key, color in [('Serial (CPU new)', 'serial', '#68737E'), ('OMP4 (CPU new)', 'omp4', '#A97744'), ('OMP16 (CPU new)', 'omp16', colors[0])]:
        values = [r['cpu_ms'][key] for r in data['image_comparison']]
        centers = [median(v) for v in values]
        ax.errorbar(sizes, centers, yerr=[[m-min(v) for m,v in zip(centers,values)], [max(v)-m for m,v in zip(centers,values)]],
                    label=label, color=color, marker='o', capsize=3, linewidth=1.2)
    for mode, color in [('basic', colors[1]), ('shared', colors[2])]:
        vals = [r['gpu_ms'][mode] for r in data['image_comparison']]
        ax.errorbar(sizes, [v['median_ms'] for v in vals],
                    yerr=[[v['median_ms']-v['q1_ms'] for v in vals], [v['q3_ms']-v['median_ms'] for v in vals]],
                    label=f'CUDA {mode.title()} (GPU original)', color=color, marker='s', capsize=3, linestyle='--', linewidth=1.1)
    ax.set(yscale='log', xlabel='Image side length (pixels), k=7', ylabel='Time (ms, log scale)')
    ax.grid(axis='y', alpha=.2)
    ax.legend(ncol=2, loc='upper left')
    fig.text(.5, -.02, 'Different periods: CPU median of 3 batch medians (range); GPU original median (Q1-Q3), end-to-end.', ha='center', fontsize=7)
    fig.tight_layout()
    save(fig, 'image_time_cpu16_k7.png')

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    xs = [r['threads'] for r in data['scaling']]
    for batch, color in enumerate(colors[:3]):
        axes[0].plot(xs, [r['speedup'][batch] for r in data['scaling']], 'o-', color=color, label=f'Batch {batch+1}', markersize=3)
        axes[1].plot(xs, [r['efficiency_percent'][batch] for r in data['scaling']], 'o-', color=color, markersize=3)
    axes[0].plot(xs, xs, '--', color='#68737E', label='Ideal linear', linewidth=1)
    for ax, ylabel in zip(axes, ['Speedup vs same-batch serial', 'Efficiency (%)']):
        ax.set(xlabel='Threads', ylabel=ylabel, xticks=xs)
        ax.grid(axis='y', alpha=.2)
    axes[0].legend()
    fig.tight_layout()
    save(fig, 'openmp_scaling_study_k7.png')

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for (schedule, chunk), label, color in zip(SCHEDULES, LABELS, colors):
        group = [r for r in data['scheduling'] if r['schedule']==schedule and r['chunk']==chunk]
        for batch in range(3):
            ax.plot([r['threads'] for r in group], [r['time_ms'][batch] for r in group],
                    ['o-', 's--', '^:'][batch], color=color, label=label if batch==0 else None,
                    alpha=.85, linewidth=1.0, markersize=3)
    ax.set(xlabel='Threads', ylabel='Uninstrumented median time (ms)', xticks=[4,6,8,12,16])
    ax.grid(axis='y', alpha=.2)
    ax.legend(ncol=2)
    fig.text(.5, -.05, '2048x2048, k=7; 3 batches x 30 runs.\nLine styles and markers distinguish batches.', ha='center', fontsize=7)
    fig.tight_layout()
    save(fig, 'openmp_scheduling_study_k7.png')

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for (schedule, chunk), label, color in zip(SCHEDULES[:2], LABELS[:2], colors[:2]):
        group = [r for r in data['per_thread'] if r['round']==1 and r['threads']==16
                 and r['schedule']==schedule and r['chunk']==chunk]
        axes[0].plot([r['thread_id'] for r in group], [r['median_finish_offset_ms'] for r in group],
                     'o-', label=label, color=color, markersize=3, linewidth=1)
        profile = next(r for r in data['profile'] if r['threads']==16 and r['schedule']==schedule and r['chunk']==chunk)
        axes[1].plot([1,2,3], [r['median_finish_spread_ms'] for r in profile['batches']],
                     'o-', label=label, color=color, markersize=4)
    axes[0].set(xlabel='Thread ID (local to each process)', ylabel='Median completion offset (ms)', title='Per-thread completion, batch 1', xticks=[0,4,8,12,15])
    axes[1].set(xlabel='Batch', ylabel='Median last-minus-first finish (ms)', title='Finish spread within each iteration', xticks=[1,2,3])
    for ax in axes:
        ax.grid(axis='y', alpha=.2)
        ax.legend()
    fig.text(.5, -.02, 'Separate diagnostic passes, 2048x2048, k=7, p=16. Not primary speedup timings.', ha='center', fontsize=7)
    fig.tight_layout()
    save(fig, 'openmp_thread_balance_k7.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--no-plot', action='store_true')
    args = parser.parse_args()
    build(check_only=args.check_only, plot=not (args.check_only or args.no_plot))
