# OnsetPrediction

Reviewer artifact for *What Predicts Search After Recommendation? An Audit of Prediction-Time Evidence*.

Anonymous review mirror:
https://anonymous.4open.science/r/onsetprediction-53ED/

This repository supports the paper's recommendation-to-search (R2S)
onset audit. It separates two questions: can future search be ranked
before it occurs, and which prediction-time input carries that
signal? A **state contract** specifies exactly which fields are
admissible when the prediction is made.

## Current manuscript evidence

The current neural results use the fitted scorer/content-padding repair:
core AP 0.571/0.252/0.302 and six-hour AP 0.602/0.269/0.336
(event-time/strict/timing). The matching portable model is in
replays/qilin/local_repairs/. Three-seed AP and paired-user intervals are
available in results/current/, with verified receipts in results/repaired_20261105/.
The previous manuscript snapshot is in results/archive_20261104/.
Native raw-CSV reconstruction and all fifty refits reproduced the recorded
predictions exactly. The anonymous mirror must be refreshed separately.


Start with [the replay guide](replays/README.md) and [the aggregate results](results/current/).
The corrected Qilin comparison holds the observed events fixed and varies the
availability of their labels. The six-hour run uses a bounded Qilin cohort. The fixed-horizon KuaiSAR
experiment uses a separate endpoint.

The older ledgers and fixture checks below document the earlier WSDM snapshot.
Use the current results directory for manuscript numbers. The earlier neural
scores came from a loader whose attention mask could treat unresolved events
as padding. The corrected scripts use a separate unresolved-label token.

## Reviewer Route

The CPU-only fixture route requires Bash and the Python dependencies listed
in `requirements.txt`.

**1. Run the integrity and fixture checks.**

```bash
bash scripts/run_smoke.sh
```

Expected terminal markers:

```text
BRIDGE_FIXTURE_PASS
ARTIFACT_SMOKE_PASS
```

**2. Inspect the compact evidence chain.**

- `derived/key_readouts.csv`
- `derived/model_contract_ladder_compact.csv`
- `results/table_source/onset_source_localization_card.csv`

**3. Follow any claim to its source.** The map below points from each
paper question to the relevant frozen ledger or provenance summary.

## Claim-to-Evidence Map

| Paper question | Primary files | What is verified |
|---|---|---|
| What is predicted, and on which anchors? | `results/table_source/task_contract.csv`; `docs/frozen_data_spec.json` | Endpoint, chronological split, population, horizon, and allowed inputs |
| Is R2S onset learnable? | `results/table_source/diagnostic_chain.csv` | Within-log AP contrasts and user-clustered intervals on KuaiSAR and Qilin |
| What explains the KuaiSAR headroom? | `results/table_source/kuaisar_registered_learnability.csv`; `kuaisar_delivery_policy_controls.csv` | Observable state, synchronized-group cardinality, and the matched context residual |
| Why does the Qilin score change under strict inputs? | `results/table_source/model_contract_ladder.csv`; `results/provenance/qilin_bridge_prior_label_observability.csv` | Official-state, strict, label, timing, and provenance controls |
| Does the Qilin gap depend on NHP-OAM's architecture? | `results/table_source/paper_b_r2s42_transparent_contract_probe.csv`; `paper_b_r2s43_history_activity_stability.csv` | Architecture-independent readers and prespecified activity/history strata |
| Does query utility establish current-feed attribution? | `results/table_source/query_surface_controls.csv`; `query_swap_selection_stability.csv`; `semantic_hardening_ledger.csv` | Ranking utility, same-user query swaps, and bounded semantic evidence |
| Why was NHP-OAM the direct-onset audit target? | `docs/method_universe_protocol.md`; `results/method_screening_ledger.jsonl`; `results/method_universe_audit.csv` | Search protocol, candidate-level decisions, and code/endpoint/contract eligibility |

The populated reporting card connects these results in one review
unit: endpoint, population, state contract, metric, transparent null,
source controls, and decision. Figure source data are available under
`results/figure_source/`.

## Validate the Reporting Card

The repository includes a populated card, reusable template,
machine-readable schema, and validator:

```bash
python3 scripts/validate_audit_card.py \
  results/table_source/onset_source_localization_card.csv \
  docs/onset_source_localization_card_schema.json
```

Expected output: `PASS_AUDIT_CARD_VALIDATION`.

To use the same reporting unit for another R2S system, fill
`docs/onset_source_localization_card_template.csv` using the field
definitions in `docs/onset_source_localization_card_schema.json`.

## Repository Guide

- `results/table_source/` contains the paper-facing numeric ledgers.
- `results/figure_source/` contains figure source data.
- `results/provenance/` contains observability, population,
  sensitivity, and empirical-null summaries.
- `docs/` contains frozen task contracts, field mappings, and the
  audit-card specification.
- `scripts/` contains the smoke path, bridge conversion, provenance
  replay, validators, and registered audit entry points.
- `tests/fixtures/` contains synthetic rows for the self-contained
  bridge and observability checks.
- `derived/` contains deterministic summaries regenerated by the
  smoke path.

`PACKAGE_MANIFEST.json` records every packaged file and hash.
`REPRO_CHECK.json` records the sealed smoke result, and
`ANONYMIZATION_REPORT.json` records the identity scan.

## Reproduction Boundary

**Self-contained review.** The smoke path, fixtures, paper-facing
ledgers, populated audit card, and all compact readouts run directly
from this repository.

**External-data provenance replay.** On a prepared Qilin bridge
export, run `scripts/audit_prior_label_observability.py` using the
columns documented in `scripts/README_PROVENANCE.md`. The included
fixture exercises the same selector without private data.

**Full rebuild and retraining.**
`scripts/build_qilin_oamd_bridge.py`,
`docs/qilin_oamd_field_mapping.json`, and
`scripts/run_registered_nhp_oam_audit.py` specify the registered
conversion and audit path. Full replay requires the external Qilin
data and the official NHP-OAM environment. The frozen global-Q70
contract must yield 7,534/2,998/13,934 train/validation/test anchors
before model evaluation is accepted.

## Data and Scope

The no-year-limit method screen identified one published, runnable
direct-onset target with a rebuildable state contract; adjacent
sequence and query-surface methods are included only in their stated
diagnostic roles. The complete screening protocol and candidate
ledger are in `docs/method_universe_protocol.md` and
`results/method_screening_ledger.jsonl`. KuaiSAR provides reduced
scalar source localization with an explicit synchronized-group
cardinality control, while the richer prior-label and semantic audit
is performed on Qilin.

Raw Qilin, KuaiSAR, KuaiRS, and OAMD artifacts are not redistributed.
They remain external datasets governed by their own access terms.
Checkpoints, remote logs, and manuscript files are also outside the
reviewer package. The shipped ledgers, conversion code, provenance
counter, fixtures, and manifests trace every packaged readout to its
population and audit contract.

See `ARTIFACT_QUICKSTART.md` for the shortest review route and
`ARTIFACT_MANIFEST.md` for the complete inclusion boundary.

## Expanded and trained follow-ups

Current fixed-horizon KuaiSAR results now use 487,065 test anchors / 15,527
users. Both the original one-in-32 population and the full population use
the same time boundaries in the sensitivity report. The learned query study
adds a shared projection over frozen E5; lexical/frozen-E5 results remain.
See replays/kuaisar/full_horizon/ and replays/qilin/query_projection/.
Independent score/CI recalculation and exact selected-checkpoint inference
receipts are in results/current/. The historical fixed-horizon slice is
retained in results/archive_before_followup_20261105/.
