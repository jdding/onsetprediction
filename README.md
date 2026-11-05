# OnsetPrediction

Code and aggregate evidence for **Auditing Prediction-Time Label Availability
in Search-after-Recommendation**, WSDM 2027 Short.
It studies how a session-to-impression transfer changes the availability of
historical target labels and the resulting offline model comparison.

## Start here

1. Read [the Short evidence guide](docs/wsdm_short_evidence.md).
   It maps the four evaluated populations, AP contrasts, AUC readouts and
   replay inputs to their aggregate sources.
2. Run the CPU-only integrity and synthetic-fixture checks:

   ```bash
   bash scripts/run_smoke.sh
   ```

   The final marker is `SHORT_EVIDENCE_PASS`. These checks read aggregate
   results and synthetic fixtures; they perform no model training or score
   inference.
3. Follow [the replay guide](replays/README.md) for public-data preparation
   and full-model reproduction. Qilin's corrected event-preserving model
   is under [local_repairs](replays/qilin/local_repairs/); the full-population
   KuaiSAR replay is under [full_horizon](replays/kuaisar/full_horizon/).

## Current findings

On 13,934 eligible Qilin test anchors, NHP-OAM has mean AP
0.571 with event-time labels and 0.252 with resolution-gated labels,
against a timing baseline at 0.302. AUC has the same ordering:
0.778, 0.551 and 0.635. Three paired fits share observed histories,
mature fitting targets, hyperparameters and validation selection.

All 8,522 pending positive history slots refer to the current target's future
search. At session start, all 9,260 retained slots have resolved and the
two label states coincide. The six-hour comparison retains the neural
reversal. A separate 30-minute KuaiSAR endpoint on 487,065 test anchors
has HGBDT AP 0.889/0.176/0.175 (event-time/resolved/timing).

Exact values and paired AP intervals are in
[the machine-readable Short index](results/current/wsdm_short_summary.json).
The study evaluates the specified task transfer. Native NHP-OAM has an
app-opening unit and a 30-second target; its native score impact requires
that endpoint's outcome-resolution timestamps.

## Reproduction materials

- Input selection, maturity filtering and historical-label gates.
- Separate pending-label and padding masks, matched supervision and
  validation-selected checkpoint restoration.
- Core and six-hour neural aggregates, fixed-window replay code and
  full-population/sensitivity evidence.
- AP and AUC evidence with source hashes and an aggregate consistency check.
- Synthetic fixtures and preserved extended analyses.

Full-data reproduction uses the released Qilin/KuaiSAR data under their
access terms and the runtime described in the replay guides. Raw user logs,
queries, score arrays, embeddings, trained weights and manuscript files are
kept outside this code-and-aggregate package.

## Extended and historical material

Count/category and query-ranking studies remain available as extended
evidence. The current Short follows the label-availability question.
The [previous repository guide](docs/archive/readme_before_short.md)
documents the earlier multi-analysis organization; current Short values
and entry points are given above.

`PACKAGE_MANIFEST.json` seals file hashes, `REPRO_CHECK.json` records the
fixture/integrity run and `ANONYMIZATION_REPORT.json` records the package scan.
