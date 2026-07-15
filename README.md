# OnsetPrediction Reviewer Artifact

This anonymous artifact supports the paper's R-to-S onset audit.
It contains reviewer-facing numeric ledgers, provenance summaries,
and lightweight verification scripts.  It intentionally does not
include the manuscript PDF/source, private raw logs, cloud run logs,
email threads, checkpoints, or internal writing history.

## Contents

- `results/table_source/`: source tables for the task contract,
  diagnostic chain, model/state-contract ladder, semantic controls,
  query-surface controls, and adapter sanity.
- `results/figure_source/`: source data used to draw the paper's
  main figures.
- `results/provenance/`: anonymized Qilin-bridge observability,
  population-selection, session-sensitivity, transparent-reader,
  stratified, and audit-sensitivity summaries.
- `results/method_universe_audit.csv`: scoping audit for runnable
  direct-onset and adjacent query-surface methods.
- `scripts/`: smoke validation, compact summary generation,
  prior-label counting, a bridge fixture, registered full-run
  orchestration, conversion source, and shared parsing helpers.
- `docs/`: the field mapping, frozen data specification, and a
  fillable onset/source-localization card schema and template.

## Quick Start

The smoke path uses only Python's standard library:

```bash
bash scripts/run_smoke.sh
```

Expected result: `ARTIFACT_SMOKE_PASS` plus generated compact
summaries and a fixture provenance audit under `derived/`.

## Provenance Replay

`scripts/build_qilin_oamd_bridge.py` and
`docs/qilin_oamd_field_mapping.json` specify the conversion.
The registered paper run invokes
`scripts/run_registered_nhp_oam_audit.py`; its reviewer-facing
defaults use `global_q70_then_history` and the frozen global-Q70
spec, gating the resulting
7,534/2,998/13,934 rows against `docs/frozen_data_spec.json`.
`scripts/audit_prior_label_observability.py` recomputes the
last-window prior-label observability counts from prepared CSVs.
See `scripts/README_PROVENANCE.md` for the exact columns and commands
for a prepared Qilin bridge export.

## Data Boundary

The package ships small, paper-facing CSV/JSON ledgers rather than
raw user logs.  Qilin, KuaiSAR, KuaiRS, and OAMD raw artifacts are
external datasets with their own access terms.  The included ledgers
are sufficient to verify the reported numeric contracts and to map
each table/figure readout back to its population and audit contract.
The conversion and counting implementations are included; raw-log
replay and model training require the external datasets.
