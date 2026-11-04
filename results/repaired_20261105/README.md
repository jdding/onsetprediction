# Verified repaired results

These are the completed three-seed paired runs for the corrected neural
implementation in replays/qilin/local_repairs/. Receipts, selected weights,
source/input hashes and prediction exports were read back before recomputing
the fixed paired-user bootstrap. AP is averaged across the three seed fits;
the intervals condition on those fitted scores. No model family or causal
claim beyond these tasks is implied.

The core and six-hour results preserve the event-time/as-of gap and the
as-of-versus-timing ordering. The native CSV replay refitted all fifty tree
models and reproduced every score array and metric exactly. Twelve archived
neural checkpoints also reproduced their full test score arrays exactly in
the original CUDA runtime.

results/current/ remains the previous compiled-manuscript numerical snapshot.
These repaired results are a separate version until manuscript integration.
No raw user rows, weights or private paths are included here.

After rebuilding the model and fitting the runs described in the repair README,
recompute the paired summaries from the repository root:

```bash
python replays/qilin/local_repairs/summarize_results.py --variant core \
  --runs runs/repaired_core --timing data/core_timing.csv \
  --prepared-data data/nhp_mature --out runs/repaired_core_summary.json
python replays/qilin/local_repairs/summarize_results.py --variant six_hour \
  --runs runs/repaired_six_hour --timing data/six_timing.csv \
  --prepared-data data/nhp_six_hour --out runs/repaired_six_hour_summary.json
```
