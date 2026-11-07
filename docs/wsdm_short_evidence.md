# Short manuscript: evidence and replay guide

This guide corresponds to **Auditing Prediction-Time Label Availability in
Search-after-Recommendation**, WSDM 2027 Short.

## Table 2. Five paired comparisons across four populations

| Population / predictor | Test anchors | Event-time AP | Resolved AP | Timing AP | Event minus resolved AP [95% CI] |
|---|---:|---:|---:|---:|---|
| Qilin dense / NHP-OAM |13,934|0.571|0.252|0.302|+0.319[0.268,0.363]|
| Qilin dense / HGBDT |13,934|0.792|0.303|0.302|+0.489[0.454,0.517]|
| Qilin session start / HGBDT |4,824|0.153|0.153|0.147|0.000[0.000,0.000]|
| Qilin six-hour / NHP-OAM |10,335|0.602|0.269|0.336|+0.334[0.294,0.367]|
| KuaiSAR 30 minutes / HGBDT |487,065|0.889|0.176|0.175|+0.714[0.683,0.737]|

Each row compares inputs within its own endpoint and population. NHP-OAM
rows average AP over three validation-selected fits. Intervals are paired
2,000-draw user bootstraps conditional on fitted scores. At session start,
the timing predictor scores 0.147 AP and both label-augmented predictors score 0.153.

## AUC readouts

On dense Qilin anchors, NHP-OAM AUC is 0.778 with event-time labels,
0.551 with resolved labels and 0.635 for timing.
The corresponding HGBDT AUCs are 0.910, 0.634 and 0.635.
These are existing point estimates; the intervals displayed in the Short
refer to AP.

## Table 3. History-only encoders on dense Qilin

| Variant | AP [95% CI] | Seed SD | AUC |
|---|---:|---:|---:|
| SASRec | 0.244 [0.202, 0.294] | 0.007 | 0.562 |
| TiSASRec | 0.221 [0.201, 0.245] | 0.003 | 0.518 |
| THP | 0.233 [0.209, 0.260] | 0.003 | 0.533 |
| SAHP | 0.232 [0.209, 0.258] | 0.009 | 0.535 |

AP and AUC average three validation-selected fits. AP intervals condition on
these fits, and SD reports AP variation across seeds. The four encoders use
observed histories and the same 13,934 test anchors as the dense comparison.
[Exact values](../results/current/qilin_sequence_models.json)

## Sources

- [Short index](../results/current/wsdm_short_summary.json): exact AP/AUC,
  populations, contrasts and SHA256 links to the following sources.
- [Qilin core](../results/current/qilin_matched_pair.json) and
  [checkpoint replay](../results/repaired_20261105/archive_checkpoint_replay.json).
- [Qilin six-hour](../results/current/qilin_six_hour.json).
- [Transparent as-of readers](../results/current/qilin_transparent_asof.json).
- [Session start](../results/current/qilin_session_start.json).
- [KuaiSAR full horizon](../results/current/kuaisar_fixed_horizon.json),
  [bootstrap audit](../results/current/F5_FULL_BOOTSTRAP_AUDIT.json) and
  [checkpoint replay](../results/current/F5_CHECKPOINT_REPLAY.json).

The two as-of reader files retain aggregate counts, model readouts and
paired intervals from the completed runs. They include the source-record
hash; user-level states and score arrays stay outside the package.

## Trace and boundary checks

- [Dense prior-label audit](../results/current/qilin_transparent_asof.json) records the 81,625 slots, 35,200 unresolved slots and the 8,522 unresolved positive slots sharing the current target search.
- [Session-start replay](../results/current/qilin_session_start.json) records 9,260 resolved test slots and equal label inputs.
- [Time and coverage strata](../results/current/qilin_history_time_strata.json) and [tail check](../results/current/qilin_full_test_tail.json) describe the Qilin boundaries.
- [Six-hour results](../results/current/qilin_six_hour.json) and [fixed-window sensitivity](../results/current/kuaisar_fixed_horizon_sensitivity.json) document the two controls.

## Input and fitting contract

Qilin rows are feed impressions; the target is later search in the same
30-minute-inactivity session. Positive targets resolve at their first
qualifying search; negatives resolve at session closure. History selects
the last ten earlier same-user rows before gating label values. Pending events
remain visible, with label and padding masks separated. Both neural input
variants use resolved-only auxiliary supervision and independently restore
the highest-validation-AP checkpoint.

Training and validation targets must mature by their global 60%/70% time
cutoffs. Historical-label inputs separately satisfy resolution time at or
before each prediction anchor. Qilin timing has 37 features; transparent
readers append 20 binary label indicators.

KuaiSAR anchors are distinct user-recommendation timestamps, with a fixed
30-minute search horizon. Co-timestamp search anchors are excluded. Complete
follow-up windows end by the minimum of the two stream maxima. Its readers
share 27 timing/availability features and ten scalar label slots; pending is
-1 and padding is missing. The main HGBDT configuration is 180 iterations,
15 leaves, learning rate 0.04 and L2=0.08; the sensitivity setting uses
150 iterations, rate 0.07 and L2=0.1. Both configurations are prespecified.

## Code entry points

- [Qilin reconstruction and replay](../replays/README.md).
- [Corrected neural model](../replays/qilin/local_repairs/README.md).
- [As-of transparent reader](../scripts/run_pb_r2s55_asof_contract_replay.py).
- [Session-start reader](../scripts/run_pb_r2s57_session_start_transfer.py).
- [Full-population KuaiSAR replay](../replays/kuaisar/full_horizon/README.md).
- [Aggregate Short consistency check](../scripts/check_short_evidence.py).

Run `python3 scripts/check_short_evidence.py` to verify the Short index
against its packaged sources. Existing full-data fits and selected-checkpoint
score replays are recorded in the evidence files. The synthetic-fixture
route is self-contained; full-data preparation requires external datasets.
