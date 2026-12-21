# NHP-OAM on Qilin

[Data preparation](../../README.md#qilin) · [Per-seed AP](../../../results/current/qilin_matched_pair.json) · [Six-hour results](../../../results/current/qilin_six_hour.json)

The two access rules preserve the same behavioral events. The dense and six-hour experiments each pair three seeds across the two rules. Run only the dense variant (`core`) if your goal is to compute Table 4.

## Prepare the inputs and model

Start from the [Qilin reconstruction](../../README.md#qilin). Run the commands below from the repository root. Set `NHP_OAM` to an [upstream NHP-OAM checkout](https://github.com/Jeryi-Sun/NHP_OAM/tree/12c7962d44dc9675924f87e63031211ea6ad792d) at commit `12c7962d44dc9675924f87e63031211ea6ad792d`. Model preparation requires the `patch` executable and verifies upstream and patched file hashes.

```bash
anchors=data/qilin_logs/qp1_feed_to_search_table.parquet
events=data/qilin_logs/qp1_reconstructed_events.parquet
python3 replays/qilin/prepare_inputs.py "$anchors" "$events" data/nhp_mature data/nhp_six_hour \
  --bridge data/qilin_bridge --metadata data/qilin_metadata
for variant in core six_hour; do
  python3 replays/qilin/prepare_model.py "$NHP_OAM/NHP_OAM_OAMD" "replays/qilin/neural/$variant"
done
python3 replays/qilin/neural/run_pair.py --variant core --data data/nhp_mature --check-controls
python3 replays/qilin/neural/run_pair.py --variant six_hour --data data/nhp_six_hour --check-controls
```

The control check compares histories slot by slot, including padding, pending labels and auxiliary supervision.

| Variant | Test requests | Pending slots | Input directory |
| --- | ---: | ---: | --- |
| Dense (`core`) | 13,934 | 35,200 | `data/nhp_mature` |
| Six-hour (`six_hour`) | 10,335 | 26,114 | `data/nhp_six_hour` |

## Train and summarize

The following commands run both variants. Training defaults to CUDA. For each variant, `official` uses event-time access and `strict` uses resolution gating. Both use resolved outcomes for auxiliary supervision.

```bash
python3 replays/qilin/prepare_timing.py data/nhp_mature data/core_timing.csv --anchors "$anchors"
python3 replays/qilin/prepare_timing.py data/nhp_six_hour data/six_timing.csv --six-hour
for seed in 20261028 20261029 20261030; do
  for arm in official strict; do
    python3 replays/qilin/neural/run_pair.py --variant core --data data/nhp_mature \
      --arm "$arm" --seed "$seed" --out "runs/core/${arm}_seed_$seed"
    python3 replays/qilin/neural/run_pair.py --variant six_hour --data data/nhp_six_hour \
      --arm "$arm" --seed "$seed" --out "runs/six_hour/${arm}_seed_$seed"
  done
done
python3 replays/qilin/neural/summarize_results.py --variant core --prepared-data data/nhp_mature \
  --runs runs/core --timing data/core_timing.csv --out runs/core/paired.json
python3 replays/qilin/neural/summarize_results.py --variant six_hour --prepared-data data/nhp_six_hour \
  --runs runs/six_hour --timing data/six_timing.csv --out runs/six_hour/paired.json
```

Each fit restores its best validation-AP checkpoint before exporting test scores. The files `runs/core/paired.json` and `runs/six_hour/paired.json` summarize the two experiments. The summary checks source, input, checkpoint and score hashes and joins scores on user, anchor time and label. Compare the `models` and `contrasts` entries with the [dense results](../../../results/current/qilin_matched_pair.json) and [six-hour results](../../../results/current/qilin_six_hour.json). The [checkpoint replay](../../../results/current/qilin_checkpoint_replay.json) records independent reads of the saved fits.

## History coverage and end of observation

Use the dense predictions to examine how AP varies with history length, time under observation and proximity to the end of the log.

```bash
python3 replays/qilin/audit_strata.py --diagnostics data/qilin_metadata/anchor_diagnostics.parquet \
  --resolution-report data/qilin_metadata/resolution_audit.json --timing data/core_timing.csv \
  --runs runs/core --core-inputs data/nhp_mature --six-hour-inputs data/nhp_six_hour \
  --output runs/core/strata.json
```

## Model tests

Once both variants have been prepared with `prepare_model.py`, run these synthetic checks from the repository root. The tests exercise the model on CPU with synthetic data. They require the pinned upstream source and replay dependencies. Each variant writes a separate JSON report.

```bash
mkdir -p runs
for variant in core six_hour; do
  OMP_NUM_THREADS=1 python3 -B replays/qilin/neural/test_model_repairs.py \
    --model "replays/qilin/neural/$variant/model" --report "runs/$variant-tests.json"
done
```

## Timestamp sensitivity

Use the same six core score files as Table 4, plus the timing predictions. The [replay](../../../scripts/replay_qilin_ties.py) counts same-millisecond ties separately in each split. It removes the single affected test anchor, recomputes paired intervals with 2,000 user resamples, then computes a separate upper bound on full-test AP by moving that positive to first place. All fits stay fixed.

```bash
python3 scripts/replay_qilin_ties.py --data data/nhp_mature --runs runs/core \
  --timing data/core_timing.csv > runs/core/ties.json
```

Compare the counts, per-seed APs and intervals with the [released sensitivity analysis](../../../results/current/qilin_timestamp_tie.json). The file hashes identify the original runs. Locally trained models can yield different scores.

## Table 4

Once the six core score files exist, run the [pending-label analysis](../../../docs/table4.md) from the repository root.

```bash
python3 scripts/table4.py --data data/nhp_mature --runs runs/core
```
