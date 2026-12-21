# Table 4 · AP by number of pending labels

[Results](../results/current/README.md) · [Qilin training](../replays/qilin/neural/README.md) · [Analysis script](../scripts/table4.py)

On the dense Qilin test set, 7,619 of 13,934 predictions have at least one pending label. Table 4 groups predictions by the number of pending slots in their histories (0, 1, 2–4, 5–9 or 10). Both positive and negative outcomes can be pending.

## Display the table from aggregate results

```bash
python3 scripts/table4.py
```

This reads [30 group APs](../results/current/qilin_pending_slots.json) (five strata, two access rules, three seeds), computes mean AP and paired differences and compares them with the reported values. It uses the Python standard library. The last event-time mean is 0.9997 before rounding to 1.000.

## Recompute from local predictions

Follow the [Qilin preparation guide](../replays/README.md#qilin) and the [neural replay](../replays/qilin/neural/README.md). Only the **core** variant is needed. Once all six dense test score files exist, run this command from the repository root.

```bash
python3 scripts/table4.py --data data/nhp_mature --runs runs/core
```

To save the per-seed group APs, add `--out runs/core/pending_slots.json` with a new filename. The script rejects invalid predictions, mismatched labels, duplicate keys or changed group counts. A refit can change the APs across software or hardware configurations. If only the printed scores differ, it prints `TABLE4_REPLAY_DIFFERENT_SCORES` and preserves the local result. Add `--strict-paper-check` to make that difference an error. The no-argument check of the released aggregates always requires an exact match at paper precision.

- `all_data.csv` contains eligible requests with user_id, request_time_ms, label and observable_time_ms. The test anchors come from `test.csv`.
- Each `{official,strict}_seed_{20261028,20261029,20261030}/test_scores.csv` must have the same user, timestamp and target keys as the test split, plus a finite score. The script joins by key and rejects duplicates.
- For each test anchor, select at most ten earlier eligible requests from that user. Count a slot as pending when its observable time is **strictly later** than the anchor. Do this before adding the current request. A pending negative counts too.
- For each seed and rule, sort predictions within each group and evaluate average precision at distinct score thresholds. Average over seeds and subtract resolved AP from event-time AP before rounding. The difference of the two printed APs can therefore differ by 0.001 from the printed gap.

## Interpretation

The 13,934 test requests include 2,832 positives. Across these requests, 35,200 historical labels are still pending. The 8,522 pending positive slots cover 1,710 positive anchors and point to 430 distinct searches. Counting distinct searches requires the original reconstructed event order. Table 4 uses the number of pending slots of either sign.

The groups differ in browsing history and positive rate. Their AP differences describe the fitted models within each group. They cannot identify the effect of adding a pending slot.
