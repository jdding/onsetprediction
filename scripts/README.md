# Command reference

[Paper](../README.md) · [Experimental results](../results/current/README.md) · [Dataset setup](../replays/README.md)

Run these commands from the repository root. The first group uses Python 3.10 or later and its standard library. The combined command also requires Bash.

## Explore the included data

| Command | Output |
| --- | --- |
| `bash scripts/run_smoke.sh` | Tables 1–4, synthetic examples and regression tests |
| `python3 scripts/check_short_evidence.py` | Tables 1–3, Figure 2 values and the shared-search count |
| `python3 scripts/table4.py` | Mean AP by number of pending labels from the [released group scores](../results/current/qilin_pending_slots.json) |
| `python3 scripts/replay_bridge_fixture.py` | History positions for synthetic requests in `derived/bridge_fixture_rows.json` |

## Audit a CSV

Use the [synthetic example](../README.md#audit-a-history) first. Replace the two input paths with your [history and prediction records](../docs/reproduction.md#audit-your-own-data). Use `--observable-col` when you know the time each label resolved. If every outcome becomes available exactly 30 minutes after its request, the following command uses that assumption instead.

```bash
sample=tests/fixtures/prior_label_observability.csv
python3 scripts/audit_prior_label_observability.py \
  --history "$sample" --anchors "$sample" \
  --window-seconds 1800 --output runs/fixed-delay.json
```

The audit selects at most ten earlier requests from the same user by default. It counts the fraction of predictions with any pending labels (`row_unresolved_rate`) and the fraction of historical slots still pending (`unresolved_slot_rate`). The fixed-delay example illustrates a different availability rule from the recorded timestamps in the sample.

## Analyze local predictions

| Analysis | Inputs and instructions |
| --- | --- |
| Dense and session-start baselines | [Qilin request and event files](../replays/README.md#tabular-comparisons). Use `--data-only` to inspect counts without fitting models. |
| Paired NHP-OAM results | [Predictions from three seeds per access rule](../replays/qilin/neural/README.md#train-and-summarize) |
| Timestamp ties | [Dense prediction files and timing scores](../replays/qilin/neural/README.md#timestamp-sensitivity) |
| Table 4 by pending-label count | [Dense predictions and prepared test histories](../docs/table4.md#recompute-from-local-predictions) |
| Fixed-window HGBDT | [KuaiSAR-small logs and fitting instructions](../replays/kuaisar/full_horizon/README.md) |

For the definitions of `official`, `strict` and `timing`, see [access rules](../docs/reproduction.md#reading-the-code).
