# Experimental results

[Paper and citation](../../README.md) · [Table definitions](../../docs/wsdm_short_evidence.md) · [Reproduction guide](../../docs/reproduction.md)

The JSON files in this directory contain aggregate metrics for the WSDM 2027 short paper. Start with [the numerical summary](wsdm_short_summary.json) for the four test populations and six comparisons. The files below provide per-seed scores, subgroup counts and additional analyses.

## Which model ranks higher?

On the dense Qilin test set, NHP-OAM ranks above the timing baseline with event-time access and below it with resolution gating. To inspect each seed, run this from the repository root with Python 3.10 or later.

```bash
python3 - <<'PY'
import json
from pathlib import Path

pair = json.loads(Path("results/current/qilin_matched_pair.json").read_text())
models = pair["models"]
print("Seed      Event-time  Gated  Timing")
for i, seed in enumerate(pair["seeds"]):
    early = models["official"]["per_seed_ap"][i]
    gated = models["strict"]["per_seed_ap"][i]
    timing = models["timing"]["mean_ap"]
    print(f"{seed}  {early:10.3f}  {gated:.3f}  {timing:.3f}")
PY
```

The timing baseline uses one fit. The paper averages AP across the three neural fits for each access rule. The 95% intervals for paired differences resample users while keeping the fitted scores fixed.

## Qilin

| Question | Result files |
| --- | --- |
| How does label access change AP? | [Dense NHP-OAM](qilin_matched_pair.json) · [Tabular models](qilin_transparent_asof.json) · [Six-hour histories](qilin_six_hour.json) |
| What happens when every historical label is available? | [Session starts](qilin_session_start.json) |
| How do history-only encoders compare? | [SASRec, TiSASRec, THP and SAHP](qilin_sequence_models.json) |
| How does AP vary with the number of pending labels? | [Group counts and per-seed AP](qilin_pending_slots.json) · [Table 4 definitions](../../docs/table4.md) |
| How sensitive are the results to the cohort and clock? | [History coverage and age](qilin_history_time_strata.json) · [Timestamp ties](qilin_timestamp_tie.json) · [Log end](qilin_full_test_tail.json) |
| Do saved models reproduce the predictions? | [Checkpoint comparison](qilin_checkpoint_replay.json) |

## KuaiSAR

The [30-minute control](kuaisar_fixed_horizon.json) uses HGBDT on KuaiSAR-small. The [sensitivity analysis](kuaisar_fixed_horizon_sensitivity.json) crosses two populations with two tree configurations. The [training guide](../../replays/kuaisar/full_horizon/README.md) explains the four names.

[Model and score checks](kuaisar_fit_checks.json) · [Paired bootstrap intervals](kuaisar_bootstrap_checks.json) · [Checkpoint comparison](kuaisar_checkpoint_replay.json)

## Figures

The [timeline](../figure_source/figure1_short.json) records the example in Figure 1. The [Figure 2 CSV](../figure_source/figure2_short.csv) contains AP values and confidence intervals.
