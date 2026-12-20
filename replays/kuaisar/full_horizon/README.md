# KuaiSAR fixed-window HGBDT control

Run from the repository root with the [replay dependencies](../../requirements.txt). Download `KuaiSAR.zip`, the release named **KuaiSAR-small** by the dataset authors. Set `KUAISAR_CSV` to its `KuaiSAR_final` directory. The two files used here contain 7,493,101 recommendation rows and 3,171,231 search rows. “Full” in the replay means all eligible users of this release. [Official download and release sizes](https://kuaisar.github.io/#download-the-data) · [CSV checksums](fit_identity.json)

```bash
python3 replays/kuaisar/full_horizon/prepare_kuaisar.py --raw "$KUAISAR_CSV" --out data/kuaisar
```

Preparation writes `inputs.npz` plus `INPUTS.json` with hashes of the raw files, the preprocessing script and the resulting arrays. The full test population has 487,065 anchors, 24,136 positives and 15,527 users. Each input has 27 timing and availability features. The two label-augmented arms add ten label slots. A pending label is encoded as −1 and padding as missing.

```bash
OMP_NUM_THREADS=4 python3 replays/kuaisar/full_horizon/fit_kuaisar.py \
  --data data/kuaisar/inputs.npz --out runs/kuaisar \
  --budget-gate replays/kuaisar/full_horizon/fit_identity.json
```

The fitter verifies the prepared input and its own source against the [recorded hashes](fit_identity.json). It writes one `complete.json` per population and configuration and resumes partially fitted trees when invoked again with the same inputs and output location. Table 2 uses `runs/kuaisar/full_aligned/complete.json`, with 180 iterations, 15 leaves, a 0.04 learning rate and 0.08 L2 penalty. Read `test_ap` and `contrasts.official_minus_strict`. The one-in-32 user sample and the second tree configuration are sensitivity checks. [Full-population result](../../../results/current/kuaisar_fixed_horizon.json) · [Checkpoint replay](../../../results/current/kuaisar_checkpoint_replay.json)

To check preprocessing, tied timestamps, bootstrap weights and checkpoint recovery on synthetic inputs, run the following.

```bash
OMP_NUM_THREADS=1 python3 -m unittest discover -s replays/kuaisar/full_horizon
```
