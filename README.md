# Auditing Prediction-Time Label Availability in Search-after-Recommendation

Reviewer materials for the WSDM 2027 Short. The package follows the paper's feed-level label-availability audit and the fixed-window KuaiSAR check.

| Paper item | Evidence |
|---|---|
| Figure 1 and Section 3 | [Timing example](results/figure_source/figure1_short.json) and [input contract](docs/wsdm_short_evidence.md#input-and-fitting-contract) |
| Table 1 | [Test population counts](results/current/wsdm_short_summary.json) |
| Table 2 and Figure 2 | [Paired comparisons](docs/wsdm_short_evidence.md#table-2-five-paired-comparisons-across-four-populations) and [plot inputs](results/figure_source/figure2_short.csv) |
| Table 3 | [History-only encoder results](results/current/qilin_sequence_models.json) |
| Section 4.3 and Section 4.4 | [Trace and boundary checks](docs/wsdm_short_evidence.md#trace-and-boundary-checks) |
| Full-data replay | [Qilin and KuaiSAR instructions](replays/README.md) |

Run the CPU-only check from the repository root.

```bash
bash scripts/run_smoke.sh
```

The check uses Python 3 and the bundled synthetic fixtures and aggregates. Its final marker is `SHORT_EVIDENCE_PASS`. Full-data replay requires the released datasets and the runtime listed in the replay guide. Table 3 is provided as aggregate reference evidence. File hashes and the local check receipt are in [PACKAGE_MANIFEST.json](PACKAGE_MANIFEST.json) and [REPRO_CHECK.json](REPRO_CHECK.json).
