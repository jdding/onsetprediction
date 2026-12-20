# When Historical Labels Are Still Pending: Auditing Search-Onset Prediction at Feed Impressions

**Jiandong Ding · Fudan University · WSDM 2027 Short Paper**

A user scrolls past two feed impressions and then searches. At the second impression the first request is visible, but its eventual search label is still unknown. If an offline system attaches the final label immediately, that label can reveal the very search being predicted.

We keep the ten most recent eligible requests and change when their labels can be read. On dense Qilin test impressions, the three-seed mean average precision (AP) of NHP-OAM falls from **0.571 to 0.252** when pending labels are withheld. The timing baseline scores **0.302**, so the ranking reverses in all three seeds.

## Quick start

Run this from a terminal with Git, Bash and Python 3.10 or newer.

```bash
git clone https://github.com/jdding/onsetprediction.git
cd onsetprediction
bash scripts/run_smoke.sh
```

The script uses synthetic examples and released **aggregate** results. It prints all four tables, checks the label rules and ends with `TABLE4_PASS`. It needs no dataset, GPU or external Python packages.

## Reproduce the paper

In the scripts and result files, `official` means **event-time access** and `strict` means **resolution-gated access**. The latter includes labels resolved exactly at the recorded prediction time. `timing` uses behavioral timing features alone.

Start in [docs](docs/wsdm_short_evidence.md) for the paper tables. [scripts](scripts/) contains the checks and score replays, [replays](replays/) contains data preparation and training, [results](results/current/) holds aggregate evidence, and [tests](tests/) contains synthetic fixtures and regression tests.

| Paper | Inputs and commands |
| --- | --- |
| Figure 1 | [Worked example of label availability](results/figure_source/figure1_short.json) |
| Table 1 | [Test populations](docs/wsdm_short_evidence.md#test-populations) and [Qilin splits](docs/qilin_split.json) |
| Table 2 | [Six paired comparisons](docs/wsdm_short_evidence.md#paired-comparisons), [Qilin replays](replays/README.md#qilin) and [KuaiSAR fixed window](replays/kuaisar/full_horizon/README.md) |
| Figure 2 | [APs and confidence intervals](results/figure_source/figure2_short.csv) |
| Table 3 | [Per-seed metrics and archived intervals](results/current/qilin_sequence_models.json) for four history-only encoders. Only aggregate checks are provided for these rows. |
| Table 4 | [Recompute pending counts and AP from six local score files](docs/table4.md) or [inspect per-seed group APs](results/current/qilin_pending_slots.json) |
| Sections 4.3–4.4 | [Shared searches, session starts and other controls](docs/wsdm_short_evidence.md#trace-and-boundary-checks) |

For the full replays, follow the [installation and data instructions](replays/README.md). The neural comparison uses [a pinned upstream model and two patches](replays/qilin/neural/README.md). Keep the datasets, predictions and checkpoints on your machine. The [manifest](PACKAGE_MANIFEST.json) records source and aggregate checksums.

## Reading the results

| Test population and predictor | Event-time AP | Resolved AP | Timing AP |
| --- | ---: | ---: | ---: |
| Dense Qilin · NHP-OAM | 0.571 | 0.252 | 0.302 |
| Qilin session starts · HGBDT | 0.153 | 0.153 | 0.147 |
| KuaiSAR 30-minute window · HGBDT | 0.889 | 0.176 | 0.175 |

At session starts all retained labels have resolved. The KuaiSAR control tests a fixed outcome window with a tree model. The neural ranking result is specific to the evaluated Qilin populations. Table 3 provides per-seed summaries and archived intervals for the four reference encoders. Its check recomputes means and standard deviations from those summaries. Training scripts for these encoders are outside this release.

## Tests

The quick start includes nine standard-library tests. With the [replay dependencies](replays/README.md) installed, run nine more on synthetic KuaiSAR data. The [Qilin model checks](replays/qilin/neural/README.md#model-tests) cover seven cases for each patched variant. Together these 32 tests require no private records or trained weights.

```bash
python3 -B -m unittest discover -s tests
OMP_NUM_THREADS=1 python3 -B -m unittest discover -s replays/kuaisar/full_horizon
```

## Citation

```bibtex
@inproceedings{ding2027pending,
  author    = {Jiandong Ding},
  title     = {When Historical Labels Are Still Pending: Auditing Search-Onset Prediction at Feed Impressions},
  booktitle = {Proceedings of the 20th ACM International Conference on Web Search and Data Mining},
  year      = {2027},
  note      = {Short paper, accepted}
}
```

The original code is distributed under the [MIT License](LICENSE). The datasets and upstream model remain subject to their respective terms.
