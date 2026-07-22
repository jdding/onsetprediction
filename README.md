# OnsetPrediction

Anonymous reviewer artifact for *Recommendation-to-Search Onset Is
Learnable but State-Contract Sensitive*.

Anonymous review mirror:
`https://anonymous.4open.science/r/onsetprediction-53ED/`.

Recommendation-to-search (R-to-S) systems often evaluate what query
or item should be produced after recommendation exposure. This work
first audits the upstream transition: whether search onset is
predictable, and which information source supports that prediction
under a valid pre-anchor state contract. The artifact exposes the
paper-facing evidence ledgers, bridge and provenance code, an
executable onset/source-localization card, and deterministic checks.

## What You Can Verify

The package follows the paper's evidence chain:

1. **Endpoint and populations.** The task contracts fix labels,
   chronological boundaries, eligible anchors, and allowed inputs.
2. **Learnability and reduced cross-log localization.** KuaiSAR and
   Qilin results separate onset headroom from source attribution;
   raw AP is not compared across their different logging contracts.
3. **State-contract sensitivity.** Qilin ledgers contrast the
   official OAMD-style state interface with strict pre-anchor
   variants, transparent readers, strata, and session boundaries.
4. **Bounded context and query attribution.** Semantic and query-swap
   controls distinguish useful downstream ranking from evidence that
   current feed content created a specific search intent.

## 60-Second Start

Requirements: Bash and Python 3. The shipped checks use only the
Python standard library; no GPU or private dataset is required.

```bash
bash scripts/run_smoke.sh
```

A successful run prints:

```text
BRIDGE_FIXTURE_PASS
ARTIFACT_SMOKE_PASS
```

It also writes:

- `derived/fixture_prior_label_audit.json`
- `derived/key_readouts.csv`
- `derived/model_contract_ladder_compact.csv`

The smoke test normally completes in a few seconds on a CPU.

## Evidence Map

| Paper question | Start with | What it checks |
|---|---|---|
| What is the R-to-S endpoint? | `results/table_source/task_contract.csv` and `docs/frozen_data_spec.json` | Labels, populations, horizons, and allowed state |
| Is onset learnable on both logs? | `results/table_source/diagnostic_chain.csv` | Within-log AP contrasts and uncertainty |
| What does KuaiSAR localize? | `results/table_source/kuaisar_registered_learnability.csv`, `kuaisar_delivery_policy_controls.csv`, and `results/provenance/kuaisar_label_null_summary.csv` | Registered state headroom, a synchronized-group cardinality proxy, strict context residual, and empirical label nulls |
| Why is the Qilin score contract-sensitive? | `results/table_source/model_contract_ladder.csv` and `results/provenance/qilin_bridge_prior_label_observability.csv` | Official-state, strict-observable, and prior-label controls |
| Is the effect architecture-specific? | `results/table_source/paper_b_r2s42_transparent_contract_probe.csv` | Transparent official-versus-strict readers |
| Is it stable across user/history regimes? | `results/table_source/paper_b_r2s43_history_activity_stability.csv` | Preregistered stratified contrasts |
| Can the audit recover a known effect? | `results/table_source/paper_b_r2s44_audit_sensitivity_calibration.csv` | Matched semi-synthetic positive control |
| Does sparse-log learnability support fixed-budget prioritization? | `results/table_source/kuaisar_fixed_budget_metrics.csv` and `kuaisar_fixed_budget_contrasts.csv` | Registered offline precision, recall, and lift curves |
| What survives on the query surface? | `results/table_source/query_surface_controls.csv`, `query_swap_selection_stability.csv`, and `semantic_hardening_ledger.csv` | Query utility, selection stability, and bounded semantic attribution |
| Which methods were eligible for direct audit? | `docs/method_universe_protocol.md`, `results/method_screening_ledger.jsonl`, and `results/method_universe_audit.csv` | No-year-limit retrieval, candidate decisions, and endpoint/code/contract screen |
| How should a result be reported? | `results/table_source/onset_source_localization_card.csv` | Populated audit card linking scores to contracts and controls |

Figure source data are under `results/figure_source/`.

## Validate the Reporting Card

The repository includes a populated card, a reusable template, a
machine-readable schema, and a validator:

```bash
python3 scripts/validate_audit_card.py \
  results/table_source/onset_source_localization_card.csv \
  docs/onset_source_localization_card_schema.json
```

Expected output: `PASS_AUDIT_CARD_VALIDATION`.

To audit another R-to-S system, fill
`docs/onset_source_localization_card_template.csv` using the field
definitions in `docs/onset_source_localization_card_schema.json`.

## Repository Layout

- `results/table_source/`: paper-facing tables and compact result
  ledgers.
- `results/figure_source/`: numeric and structural figure sources.
- `results/provenance/`: observability, population, sensitivity, and
  empirical-null summaries.
- `docs/`: frozen contracts, field mapping, and audit-card schema.
- `scripts/`: smoke checks, bridge conversion, provenance replay,
  summary generation, and registered audit entry points.
- `tests/fixtures/`: tiny synthetic fixtures used by the smoke path.
- `derived/`: deterministic outputs regenerated by the smoke path.

`PACKAGE_MANIFEST.json` records file hashes and the terminal package
fingerprint. `REPRO_CHECK.json` records the sealed smoke result, and
`ANONYMIZATION_REPORT.json` records the anonymous-package scan.

## Reproduction Levels

**Level 1: inspect and validate the submitted evidence.** Run the
smoke test and inspect the mapped ledgers above. This level is fully
self-contained.

**Level 2: replay prior-label provenance.** On a prepared Qilin bridge
export, run `scripts/audit_prior_label_observability.py` using the
columns documented in `scripts/README_PROVENANCE.md`. The included
fixture exercises the same selector without private data.

**Level 3: rebuild and retrain.**
`scripts/build_qilin_oamd_bridge.py`,
`docs/qilin_oamd_field_mapping.json`, and
`scripts/run_registered_nhp_oam_audit.py` specify the registered
conversion and audit path. Full replay requires the external Qilin
data and the official NHP-OAM environment. The frozen global-Q70
contract must yield 7,534/2,998/13,934 train/validation/test anchors
before model evaluation is accepted.

## Scope and Data Boundary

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
Checkpoints, remote logs, and manuscript files are also outside this
compact evidence package. The shipped ledgers, conversion code,
provenance counter, fixtures, and manifests are sufficient to trace
every packaged readout to its population and audit contract.

See `ARTIFACT_QUICKSTART.md` for the shortest review route and
`ARTIFACT_MANIFEST.md` for the complete inclusion boundary.
