All original timed observations are retained, including the first 10.
transfer_summary.csv: per-mode, per-batch medians and quartiles for four separate phases.
h2d_segments.csv: chronological groups of 10 observations, for diagnosing time drift only.
h2d_comparison.csv: within-batch mode comparison; runs are sequential, not simultaneous.
Batches are not pooled. Segment summaries do not replace the complete-run median.
Warmups and transfer code match the original benchmark; RUNS defaults to 100 here.
GPU/load snapshots bracket each process; they cannot identify every interference event.
New results are separate from the historical 30-run transfer dataset.
