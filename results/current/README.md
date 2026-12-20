# Aggregate results

The [table guide](../../docs/wsdm_short_evidence.md) links each paper comparison to its source. The [summary index](wsdm_short_summary.json) holds the four test populations, six paired AP comparisons, AUC readouts and source checksums. The [history-only encoder file](qilin_sequence_models.json) contains the individual seed metrics for Table 3. Run `bash scripts/run_smoke.sh` from the repository root to print and check the tables.

The [timestamp analysis](qilin_timestamp_tie.json) uses the same score hashes as the [dense comparison](qilin_matched_pair.json). The [tail summary](qilin_full_test_tail.json) counts possible censoring at the last logged event. Neither of the two flagged requests enters a neural test cohort.

The KuaiSAR [fit checks](kuaisar_fit_checks.json) validate scores and eight weighted draws per arm. The [bootstrap checks](kuaisar_bootstrap_checks.json) also recompute the full 2,000-draw intervals. [Checkpoint replay](kuaisar_checkpoint_replay.json) checks predictions from saved models.
