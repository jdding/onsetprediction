# Auditing Prediction-Time Label Availability in Search-after-Recommendation

Code and results for the WSDM 2027 short paper. The audit keeps the observed
event history fixed and changes when earlier search labels enter that history.

## Check the results

Run this from the repository root with Bash and Python 3. No dataset or
third-party packages are needed.

```bash
bash scripts/run_smoke.sh
```

The script checks two synthetic histories and compares the reported paired
results with the archived aggregates. It ends with `SHORT_EVIDENCE_PASS`.

| In the paper | In this repository |
| --- | --- |
| Figure 1 | [Timing example](results/figure_source/figure1_short.json) |
| Table 1 | [Test populations](results/current/wsdm_short_summary.json) |
| Table 2 and Figure 2 | [Paired AP results](docs/wsdm_short_evidence.md#table-2-five-paired-comparisons-across-four-populations) and [plot data](results/figure_source/figure2_short.csv) |
| Table 3 | [History-only encoder aggregates](results/current/qilin_sequence_models.json) |
| Sections 4.3–4.4 | [Slot trace and boundary checks](docs/wsdm_short_evidence.md#trace-and-boundary-checks) |

## Reproduce the paired comparisons

The [replay guide](replays/README.md) gives the commands for Qilin and KuaiSAR.
Those runs require the released datasets. Table 3 is included as aggregate
results. [File hashes](PACKAGE_MANIFEST.json) and [check output](REPRO_CHECK.json)
are available separately.
