# Artifact Quickstart

For the current manuscript, start with [the replay guide](replays/README.md) and [the aggregate results](results/current/). The compact ledgers listed below belong to the earlier WSDM snapshot.

Anonymous review mirror:
https://anonymous.4open.science/r/onsetprediction-53ED/

1. Unzip the artifact and enter the package root.
2. Run `bash scripts/run_smoke.sh`.
3. Inspect `derived/key_readouts.csv`,
   `derived/model_contract_ladder_compact.csv`, and the populated
   `results/table_source/onset_source_localization_card.csv`.
4. Validate the populated card or a new filled template with:

   ```bash
   python3 scripts/validate_audit_card.py                  results/table_source/onset_source_localization_card.csv                  docs/onset_source_localization_card_schema.json
   ```

5. Reuse `docs/onset_source_localization_card_template.csv` with the
   field definitions in `docs/onset_source_localization_card_schema.json`.

No GPU, private dataset, or third-party Python package is required
for the shipped smoke test.  To recompute provenance on external
data, follow `scripts/README_PROVENANCE.md`.  Full model training
uses external datasets and is documented by the included ledgers.
