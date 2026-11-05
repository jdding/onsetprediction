# Current Short entry point

See [the Short evidence guide](../docs/wsdm_short_evidence.md) for the four paired populations and current input rules.

# Prediction-time replay

[Verified repaired results](../results/repaired_20261105/) are available separately
and match the current manuscript aggregates in results/current/.

For new paired neural runs, use the [locally tested repair candidate](qilin/local_repairs/).
The original Qilin commands below reconstruct the archived implementation and its scores.

Read [current implementation notes](../docs/current_implementation_notes.md)
for repair status, pending paired runs and reconstruction scope.

[Current aggregate results](../results/current/) contain the corrected neural
comparison, the bounded-history run, the matched time and coverage strata,
the conservative tail check, and the independent KuaiSAR endpoint.
Run `bash scripts/run_smoke.sh` from the repository root to check the
fixtures and aggregate records after installing `requirements.txt`.

The full replays require the released datasets, Python 3.12 or newer,
`pip install -r replays/requirements.txt`, and CUDA for the neural fits.
The aggregate files omit user-level rows and checkpoints.

## Qilin neural pair

Use the Qilin snapshot with the five Parquet configurations named in
`qilin/reconstruct_logs.py`. Use the upstream NHP-OAM checkout at commit
`12c7962d44dc9675924f87e63031211ea6ad792d` from
https://github.com/Jeryi-Sun/NHP_OAM. The patch builder checks input and output
file hashes. Run these commands from the repository root.

```bash
python replays/qilin/reconstruct_logs.py "$QILIN_SNAPSHOT" data/qilin_logs
python replays/qilin/prepare_inputs.py \
  data/qilin_logs/qp1_feed_to_search_table.parquet \
  data/qilin_logs/qp1_reconstructed_events.parquet \
  data/nhp_mature data/nhp_six_hour --metadata data/qilin_metadata
python replays/qilin/prepare_model.py "$NHP_OAM/NHP_OAM_OAMD" replays/qilin/core
python replays/qilin/prepare_model.py "$NHP_OAM/NHP_OAM_OAMD" replays/qilin/window/six_hour
python replays/qilin/core/run_pair.py --data data/nhp_mature --check-controls
python replays/qilin/window/six_hour/run_pair.py --data data/nhp_six_hour --check-controls
python replays/qilin/prepare_timing.py data/nhp_mature data/core_timing.csv \
  --anchors data/qilin_logs/qp1_feed_to_search_table.parquet
python replays/qilin/prepare_timing.py data/nhp_six_hour data/six_timing.csv --six-hour
for seed in 20261028 20261029 20261030; do
  for arm in official strict; do
    python replays/qilin/core/run_pair.py --data data/nhp_mature --arm "$arm" --seed "$seed" \
      --out "runs/qilin_core/${arm}_seed_$seed"
    python replays/qilin/window/six_hour/run_pair.py --data data/nhp_six_hour --arm "$arm" --seed "$seed" \
      --out "runs/onsetcheck-rj1-six-hour-$seed/${arm}_seed_$seed"
  done
done
python replays/qilin/core/summarize_pair.py runs/qilin_core --timing data/core_timing.csv
python replays/qilin/closure/summarize_six_hour.py runs --timing data/six_timing.csv \
  --prepared-data data/nhp_six_hour --output runs/SIX_HOUR_PAIRED_SUMMARY.json
python replays/qilin/closure/audit_strata.py --diagnostics data/qilin_metadata/anchor_diagnostics.parquet \
  --resolution-report data/qilin_metadata/resolution_audit.json --runs runs/qilin_core \
  --timing data/core_timing.csv --core-inputs data/nhp_mature --six-hour-inputs data/nhp_six_hour \
  --output runs/QILIN_STRATIFIED_AUDIT.json
```

The event-time and as-of arms retain the same observations and auxiliary
supervision. The fitted encoder alone receives different historical label
values. Each fit restores the checkpoint selected by validation AP. The
bounded run requires six hours since the first observation and clips history
to the preceding six hours. The intervals pair predictions within user.
For an interrupted fit, repeat its command with `--resume` and the same output.

## KuaiSAR 30-minute endpoint

Point `KUAISAR_RAW` to the released directory containing `rec_inter.csv`
and `src_inter.csv`. The scripts construct the fixed one-in-32 user slice,
require a full follow-up window, and use time cutoffs before fitting the
event-time, as-of, and timing-only models.

```bash
KUAISAR_RAW="$KUAISAR_SNAPSHOT" python replays/kuaisar/prepare_kuaisar_transfer.py data/kuaisar_transfer.npz
python replays/kuaisar/run_kuaisar_transfer.py data/kuaisar_transfer.npz runs/kuaisar_transfer
```

## Native KuaiSAR item-category comparison

The [native replay](kuaisar/category_context/) reconstructs the current feature
and synchronized-count tables directly from three public KuaiSAR_final CSVs.
It requires no author-prepared feature table or historical prediction bank.
The primary category comparison excludes the current response and row-order
category profile. The current aggregate is results/current/kuaisar_features.json.

## Expanded and trained follow-ups

Current fixed-horizon KuaiSAR results now use 487,065 test anchors / 15,527
users. Both the original one-in-32 population and the full population use
the same time boundaries in the sensitivity report. The learned query study
adds a shared projection over frozen E5; lexical/frozen-E5 results remain.
See replays/kuaisar/full_horizon/ and replays/qilin/query_projection/.
Independent score/CI recalculation and exact selected-checkpoint inference
receipts are in results/current/. The historical fixed-horizon slice is
retained in results/archive_before_followup_20261105/.
