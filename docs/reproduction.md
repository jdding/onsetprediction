# Reproduction notes

[Paper overview](../README.md) · [Tables and figures](wsdm_short_evidence.md) · [Data preparation and model fitting](../replays/README.md)

Run commands from the repository root. The three workflows below require different inputs.

| Goal | Inputs | Entry point |
| --- | --- | --- |
| Inspect the reported numbers | Included aggregate files and synthetic examples | `bash scripts/run_smoke.sh` |
| Recompute Table 4 and the timestamp sensitivity analysis | Qilin test data and six prediction files from the dense NHP-OAM runs | [Pending-label groups](table4.md) and [tied timestamps](../replays/qilin/neural/README.md#timestamp-sensitivity) |
| Fit the paired models | Original datasets and [replay dependencies](../requirements.txt) | [Qilin](../replays/README.md#qilin) and [KuaiSAR](../replays/kuaisar/full_horizon/README.md) |

## Paper figures and tables

| Analysis | Resources |
| :--- | :--- |
| Test populations and splits | [Table 1](wsdm_short_evidence.md#test-populations) · [Qilin split definition](qilin_split.json) |
| Paired comparisons | [Table 2](wsdm_short_evidence.md#paired-comparisons) · [Qilin tabular models](../replays/README.md#qilin) · [NHP-OAM](../replays/qilin/neural/README.md) · [KuaiSAR](../replays/kuaisar/full_horizon/README.md) |
| History-only encoders | [Table 3](wsdm_short_evidence.md#history-only-encoders) · [Per-seed metrics](../results/current/qilin_sequence_models.json) |
| Predictions by number of pending labels | [Table 4 from local scores](table4.md) · [Group APs](../results/current/qilin_pending_slots.json) |
| Figures | [Figure 1 timeline](../results/figure_source/figure1_short.json) · [Figure 2 values and intervals](../results/figure_source/figure2_short.csv) |

Table 3 includes per-seed summaries and archived intervals only.

## Audit your own data

Start with the [five-row example](../README.md#audit-a-history) and replace the two input paths with your CSV files. Each row represents one request. Use milliseconds for all timestamps. [Example CSV](../tests/fixtures/prior_label_observability.csv)

| Input | Required columns |
| --- | --- |
| History | `user_id`, `request_time_ms`, `observable_time_ms` (when the outcome became known) |
| Prediction requests | `user_id`, `request_time_ms`, `label` (0 or 1) |

The [script](../scripts/audit_prior_label_observability.py) selects strictly earlier requests and counts a label as available if it resolved at or before prediction time. For labels that always resolve after a fixed delay, use `--window-seconds` in place of `--observable-col`.

## Reading the code

| Paper term | Code | Information available to the model |
| --- | --- | --- |
| Event-time access | `official` | The eventual label of every retained request, including unresolved outcomes |
| Resolution-gated access | `strict` | Labels resolved by the prediction timestamp, with pending outcomes masked |
| Timing baseline | `timing` | Behavioral timing features alone |

The name `official` identifies one experimental condition in this repository. The comparison tests what happens when an app-opening model is transferred to feed impressions. It does not establish how the original system serves predictions.

The [Qilin field mapping](qilin_oamd_field_mapping.json) and [split counts](qilin_split.json) describe the inputs. Check training-target maturity at each split cutoff separately from historical-label availability at each prediction. The [timestamp analysis](../results/current/qilin_timestamp_tie.json) reports the effect of excluding the one dense test request tied with a search.

## Tests

The smoke script uses Bash and Python 3.10 or later. It exercises the synthetic inputs, checks the aggregate files, runs the standard-library tests and prints the four paper tables. Its final success marker is `TABLE4_PASS`. The [file manifest](../PACKAGE_MANIFEST.json) records release checksums.

To run the standard-library tests separately, use the first command below. The second command runs the synthetic KuaiSAR tests after [installation](../replays/README.md).

```bash
python3 -B -m unittest discover -s tests
OMP_NUM_THREADS=1 python3 -B -m unittest discover -s replays/kuaisar/full_horizon
```

For the two NHP-OAM variants, prepare the [pinned upstream source and patches](../replays/qilin/neural/README.md) and run the [model tests](../replays/qilin/neural/README.md#model-tests). The full suite has 32 tests across the standard library (9), KuaiSAR (9), dense Qilin (7) and six-hour Qilin (7). These tests use synthetic inputs and require no trained weights.
