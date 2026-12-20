# Qilin neural comparisons

Start from the [Qilin reconstruction](../../README.md#qilin). Run the commands below from the repository root. Set `NHP_OAM` to an [upstream NHP-OAM checkout](https://github.com/Jeryi-Sun/NHP_OAM/tree/12c7962d44dc9675924f87e63031211ea6ad792d) at commit `12c7962d44dc9675924f87e63031211ea6ad792d`. Model preparation requires the `patch` executable and verifies upstream and patched file hashes.

```bash
anchors=data/qilin_logs/qp1_feed_to_search_table.parquet
events=data/qilin_logs/qp1_reconstructed_events.parquet
python replays/qilin/prepare_inputs.py "$anchors" "$events" data/nhp_mature data/nhp_six_hour \
  --bridge data/qilin_bridge --metadata data/qilin_metadata
for variant in core six_hour; do
  python replays/qilin/prepare_model.py "$NHP_OAM/NHP_OAM_OAMD" "replays/qilin/neural/$variant"
done
python replays/qilin/neural/run_pair.py --variant core --data data/nhp_mature --check-controls
python replays/qilin/neural/run_pair.py --variant six_hour --data data/nhp_six_hour --check-controls
```

The control check compares the two histories slot by slot, including padding, pending labels and auxiliary supervision. Expect 13,934 dense test anchors with 35,200 pending slots, and 10,335 six-hour anchors with 26,114 pending slots.

```bash
python replays/qilin/prepare_timing.py data/nhp_mature data/core_timing.csv --anchors "$anchors"
python replays/qilin/prepare_timing.py data/nhp_six_hour data/six_timing.csv --six-hour
for seed in 20261028 20261029 20261030; do
  for arm in official strict; do
    python replays/qilin/neural/run_pair.py --variant core --data data/nhp_mature \
      --arm "$arm" --seed "$seed" --out "runs/core/${arm}_seed_$seed"
    python replays/qilin/neural/run_pair.py --variant six_hour --data data/nhp_six_hour \
      --arm "$arm" --seed "$seed" --out "runs/six_hour/${arm}_seed_$seed"
  done
done
python replays/qilin/neural/summarize_results.py --variant core --prepared-data data/nhp_mature \
  --runs runs/core --timing data/core_timing.csv --out runs/core/paired.json
python replays/qilin/neural/summarize_results.py --variant six_hour --prepared-data data/nhp_six_hour \
  --runs runs/six_hour --timing data/six_timing.csv --out runs/six_hour/paired.json
```

The training commands default to CUDA. `official` selects event-time access, and `strict` selects resolved access. Both retain the same observed events and train with resolved-only auxiliary targets. Each fit restores its best validation-AP checkpoint before exporting test scores. The summary checks source, input, checkpoint and score hashes and joins scores on user, anchor time and label. Compare the `models` and `contrasts` entries with the [dense results](../../../results/current/qilin_matched_pair.json) and [six-hour results](../../../results/current/qilin_six_hour.json). The [checkpoint replay](../../../results/current/qilin_checkpoint_replay.json) records independent reads of the saved fits.

To reproduce the additional coverage, history-age and test-tail checks using those dense scores, run the following.

```bash
python replays/qilin/audit_strata.py --diagnostics data/qilin_metadata/anchor_diagnostics.parquet \
  --resolution-report data/qilin_metadata/resolution_audit.json --timing data/core_timing.csv \
  --runs runs/core --core-inputs data/nhp_mature --six-hour-inputs data/nhp_six_hour \
  --output runs/core/strata.json
```

## Table 4

Once the six core score files exist, run the [pending-label analysis](../../../docs/table4.md) from the repository root.

```bash
python3 scripts/table4.py --data data/nhp_mature --runs runs/core
```
