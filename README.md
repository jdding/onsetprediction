# When Historical Labels Are Still Pending: Auditing Search-Onset Prediction at Feed Impressions

At a feed impression, earlier impressions are already visible, but their eventual search outcomes can still be pending. This audit holds the observed history and prediction target fixed and changes when the predictor can read those earlier labels. On dense Qilin impressions, the three-seed mean AP of NHP-OAM moves from 0.571 to 0.252, crossing the timing baseline at 0.302.

## Check the paper tables

From the repository root, run the following with Bash and Python 3. The check uses the packaged aggregates and two small synthetic histories. It prints Tables 1–3 and ends with `SHORT_EVIDENCE_PASS`. No dataset download or Python dependencies are needed.

```bash
bash scripts/run_smoke.sh
```

| Paper | What to inspect |
| --- | --- |
| Figure 1 | [When an earlier label becomes observable](results/figure_source/figure1_short.json) |
| Table 1 | [Test populations](docs/wsdm_short_evidence.md#test-populations) and [Qilin split definition](docs/qilin_split.json) |
| Table 2 | [Six paired AP comparisons](docs/wsdm_short_evidence.md#paired-comparisons). Rebuild the [Qilin predictors](replays/README.md#qilin) or the [KuaiSAR 30-minute HGBDT control](replays/kuaisar/full_horizon/README.md). |
| Figure 2 | [Plotted AP values and intervals](results/figure_source/figure2_short.csv) |
| Table 3 | [Per-seed metrics and aggregate intervals for four history-only encoders](results/current/qilin_sequence_models.json) |
| Sections 4.3–4.4 | [Shared-search trace and boundary controls](docs/wsdm_short_evidence.md#trace-and-boundary-checks) |

The [replay guide](replays/README.md) starts from the released datasets and lists the outputs to compare. The [file manifest](PACKAGE_MANIFEST.json) identifies the packaged code and aggregate results.
