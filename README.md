# When Historical Labels Are Still Pending: Auditing Search-Onset Prediction at Feed Impressions

**[Jiandong Ding](https://jdding.github.io/)** · Fudan University (paper affiliation)

**Accepted at WSDM 2027 · Short Paper**

[arXiv preprint](https://arxiv.org/abs/2612.33828) · [Research digest](https://jdding.github.io/onsetcheck/) · [CPU quickstart](https://jdding.github.io/resources/#onsetcheck) · [Citation](#citation)

Research guide: [Which historical search labels were actually available at prediction time?](https://jdding.github.io/research/search-label-leakage/)

[Results](#results) · [Run an example](#audit-a-history) · [Reproduce the paper](#reproduce-the-paper)

**OnsetCheck** detects label leakage in search-onset prediction. We ask whether a user will search after a feed impression. An earlier impression can already appear in the user’s history while its outcome is still unknown. Using that outcome too soon can change which model an offline evaluation favors.

## How a future search enters the history

![At 10:00:20 the first feed request is observable, but the search that resolves its label occurs at 10:00:35. Event-time access supplies a positive label. Resolution-gated access keeps the label pending.](docs/label-timeline.svg)

At 10:00:20, the model must predict whether the user will search. The search 15 seconds later determines the outcome of **both** feed requests. Attaching the first request’s final label at prediction time gives away the second request’s target.

We keep up to ten of the user’s most recent eligible requests and vary **only when their labels become visible**. Event-time access exposes the final label immediately. Resolution-gated access masks the label until the outcome is known. Both rules preserve the same events in the same order.

## Results

On 13,934 dense Qilin test impressions, the neural point process NHP-OAM beats the timing baseline with early access and falls below it with resolution gating. **The ranking reverses in all three seeds.** Early access raises its mean average precision (AP) by 0.319 (95% paired user-bootstrap interval 0.268–0.363).

| Test population | Predictor | Event-time AP | Resolution-gated AP | Timing AP |
| :--- | :--- | ---: | ---: | ---: |
| Qilin · dense | NHP-OAM | **0.571** | **0.252** | **0.302** |
| Qilin · dense | HGBDT | 0.792 | 0.303 | 0.302 |
| Qilin · dense | Logistic regression | 0.628 | 0.291 | 0.292 |
| Qilin · session starts | HGBDT | 0.153 | 0.153 | 0.147 |
| Qilin · six-hour history | NHP-OAM | 0.602 | 0.269 | 0.336 |
| KuaiSAR · 30-minute window | HGBDT | 0.889 | 0.176 | 0.175 |

Compare access rules within each row. NHP-OAM scores average three fits. Its timing baseline uses histogram-based gradient-boosted trees (HGBDT). Each tabular model has its own timing-only fit. [Full results and uncertainty estimates](docs/wsdm_short_evidence.md#paired-comparisons)

- **Shared outcomes.** All 8,522 pending positive history slots in the dense Qilin test set point to the same future search as their corresponding target. They cover [1,710 positive predictions and 430 distinct searches](docs/table4.md).
- **Session starts.** Every retained historical label has resolved, so both access rules give HGBDT identical inputs and scores.
- **Fixed outcome window.** On KuaiSAR, early access also inflates HGBDT scores. We evaluate the neural ranking reversal on Qilin only.

## Audit a history

This example counts how many predictions have at least one unresolved label in their history. It runs on a small synthetic CSV with Python 3.10 or later and uses only the standard library.

```bash
git clone https://github.com/jdding/onsetprediction.git
cd onsetprediction
sample=tests/fixtures/prior_label_observability.csv
python3 scripts/audit_prior_label_observability.py \
  --history "$sample" --anchors "$sample" \
  --observable-col observable_time_ms --output runs/example.json
cat runs/example.json
```

In this example, two of four historical labels are still pending (`unresolved_slot_rate = 0.5`). They affect two of five predictions (`row_unresolved_rate = 0.4`).

[Adapt the audit to your data](docs/reproduction.md#audit-your-own-data)

## Reproduce the paper

To check Tables 1–4 from the [released aggregates](results/current/) and run the synthetic tests, use the command below. It runs on CPU without downloading either dataset.

```bash
bash scripts/run_smoke.sh
```

To train the paired models, follow the [installation and data guide](replays/README.md) for [Qilin](https://huggingface.co/datasets/THUIR/Qilin) and [KuaiSAR-small](https://kuaisar.github.io/#download-the-data).

[All tables and figures](docs/reproduction.md#paper-figures-and-tables) · [NHP-OAM training](replays/qilin/neural/README.md) · [Table 4 from predictions](docs/table4.md) · [Tests](docs/reproduction.md#tests)

The release includes aggregate results for all four tables. For the history-only encoders in Table 3, we provide [per-seed metrics and archived intervals](results/current/qilin_sequence_models.json) only. Raw user logs, individual predictions and checkpoints are excluded.

## Citation

If you use this code or the reported results, please cite the paper.

Assigned DOI `10.1145/3862322.3877446` is pending activation. Read the [preprint on arXiv](https://arxiv.org/abs/2612.33828).

```bibtex
@inproceedings{ding2027pending,
  author    = {Jiandong Ding},
  title     = {When Historical Labels Are Still Pending: Auditing Search-Onset Prediction at Feed Impressions},
  booktitle = {Proceedings of the Twentieth ACM International Conference on Web Search and Data Mining},
  year      = {2027},
  note      = {Short paper, accepted},
  url       = {https://arxiv.org/abs/2612.33828}
}
```

[Machine-readable citation](CITATION.cff) · [MITNC-1.0](LICENSE) for the original code. Each dataset and upstream model retains its own terms.
