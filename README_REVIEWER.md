# Reviewer quickstart

Current paper: **Auditing Prediction-Time Label Availability in Search-after-Recommendation**.

Read [the Short evidence map](docs/wsdm_short_evidence.md), then run:

```bash
bash scripts/run_smoke.sh
```

The check ends with `SHORT_EVIDENCE_PASS`. The route uses packaged aggregate
evidence and synthetic fixtures. Use [the replay guide](replays/README.md)
for the external-data/model environment and full reproduction.

[The exact Short readouts](results/current/wsdm_short_summary.json) include
the four paired populations and existing AUC estimates, with source hashes.
Historical count/query material remains in the repository and is indexed
by [the earlier guide](docs/archive/readme_before_short.md).
