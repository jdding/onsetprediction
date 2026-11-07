# KuaiSAR fixed-window comparison

Run from the repository root after installing the
[replay dependencies](../../requirements.txt). Set `KUAISAR_CSV` to the
released `KuaiSAR_final` directory containing `rec_inter.csv` and
`src_inter.csv`.

```bash
python replays/kuaisar/full_horizon/prepare_kuaisar.py \
  --raw "$KUAISAR_CSV" --out work/kuaisar
python replays/kuaisar/full_horizon/fit_kuaisar.py \
  --data work/kuaisar/inputs.npz --out work/kuaisar_fits \
  --budget-gate replays/kuaisar/full_horizon/budget_gate.json
```

Preparation writes `inputs.npz` and `INPUTS.json`. The fitter checks the
input and source hashes against the [recorded gate](budget_gate.json).
The full test set contains 487,065 anchors from 15,527 users. The full set
and the one-in-32 sensitivity sample use the same chronological cutoffs.

For an initial check on another machine, run the fitting command with
`--canary-only` in a separate output directory and omit `--budget-gate`.
This measures a short timing-only fit. The archived full-test results are in
[kuaisar_fixed_horizon.json](../../../results/current/kuaisar_fixed_horizon.json).
