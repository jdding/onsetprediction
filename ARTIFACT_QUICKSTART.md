# Artifact Quickstart

1. Unzip the artifact and enter the package root.
2. Run `bash scripts/run_smoke.sh`.
3. Inspect `derived/key_readouts.csv` and
   `derived/model_contract_ladder_compact.csv`.

No GPU, private dataset, or third-party Python package is required
for the shipped smoke test.  To recompute provenance on external
data, follow `scripts/README_PROVENANCE.md`.  Full model training
uses external datasets and is documented by the included ledgers.
