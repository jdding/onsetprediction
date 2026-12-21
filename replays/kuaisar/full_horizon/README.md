# Search within 30 minutes on KuaiSAR

[Experiment setup](../../README.md) · [Table 2](../../../docs/wsdm_short_evidence.md#paired-comparisons) · [Results](../../../results/current/kuaisar_fixed_horizon.json)

Does the AP gap persist when every prediction has a fixed outcome window? This experiment compares event-time, resolution-gated and timing-only inputs for histogram-based gradient-boosted trees (HGBDT). It uses the same chronological cutoffs across populations.

## Prepare the data

Install the [replay dependencies](../../README.md#environment). Download the [KuaiSAR-small release](https://kuaisar.github.io/#download-the-data) named `KuaiSAR.zip` and set `KUAISAR_CSV` to the extracted `KuaiSAR_final` directory. Run the following commands from the repository root.

| File | Rows |
| --- | ---: |
| `rec_inter.csv` | 7,493,101 |
| `src_inter.csv` | 3,171,231 |

```bash
python3 replays/kuaisar/full_horizon/prepare_kuaisar.py --raw "$KUAISAR_CSV" --out data/kuaisar
```

The script writes `inputs.npz` and `INPUTS.json`. The latter records hashes of the CSVs, preprocessing code and inputs. Each example has 27 timing and availability features. The two models with historical labels add ten slots. A pending label has value −1. Padding is missing.

## Fit the models

```bash
OMP_NUM_THREADS=4 python3 replays/kuaisar/full_horizon/fit_kuaisar.py \
  --data data/kuaisar/inputs.npz --out runs/kuaisar \
  --budget-gate replays/kuaisar/full_horizon/fit_identity.json
```

The `--budget-gate` argument points to the [reference checksums](fit_identity.json). The script verifies the input array file and fitting code before training. To resume an interrupted run, repeat the command with the same inputs, software and output directory.

## Interpret the four runs

Each subdirectory of `runs/kuaisar/` combines a population with a tree configuration. **Table 2 uses `full_aligned/complete.json`.** Here `full` means all eligible users of KuaiSAR-small. The test set contains 487,065 requests from 15,527 users, with 24,136 positives.

| Configuration | Population | Iterations | Maximum leaves | Learning rate | L2 |
| --- | --- | ---: | ---: | ---: | ---: |
| `full_aligned` | All eligible users | 180 | 15 | 0.04 | 0.08 |
| `full_legacy` | All eligible users | 150 | 15 | 0.07 | 0.10 |
| `slice32_aligned` | One in 32 users | 180 | 15 | 0.04 | 0.08 |
| `slice32_legacy` | One in 32 users | 150 | 15 | 0.07 | 0.10 |

Read `test_ap` for each predictor and `contrasts.official_minus_strict` for the paired difference. The three additional runs measure [sensitivity to sampling and configuration](../../../results/current/kuaisar_fixed_horizon_sensitivity.json). The [checkpoint comparison](../../../results/current/kuaisar_checkpoint_replay.json) covers saved predictions.

## Synthetic tests

These CPU tests cover preprocessing, tied timestamps, bootstrap weights and checkpoint recovery. They use generated records and require no dataset download.

```bash
OMP_NUM_THREADS=1 python3 -B -m unittest discover -s replays/kuaisar/full_horizon
```
