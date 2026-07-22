# Reviewer Route

This anonymous package supports the R-to-S onset and source-
localization audit reported in the paper. Start with the complete
evidence map in `README.md`, or run the self-contained smoke path:

```bash
bash scripts/run_smoke.sh
```

Expected markers are `BRIDGE_FIXTURE_PASS` and
`ARTIFACT_SMOKE_PASS`. Then inspect:

1. `derived/key_readouts.csv` for the compact result index;
2. `derived/model_contract_ladder_compact.csv` for the Qilin
   official-versus-strict evidence chain;
3. `results/table_source/kuaisar_registered_learnability.csv` and
   `kuaisar_delivery_policy_controls.csv` for the reduced cross-log
   audit; and
4. `results/table_source/onset_source_localization_card.csv` for the
   filled reporting unit.

No GPU, private data, or third-party Python package is needed for
this route. External-data provenance replay is documented in
`scripts/README_PROVENANCE.md`.
