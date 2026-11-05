# Full-population fixed-horizon replay

From the package root, with the public KuaiSAR CSV directory:
```
python replays/kuaisar/full_horizon/prepare_kuaisar.py --raw /path/to/KuaiSAR_final --out work/full_horizon
python replays/kuaisar/full_horizon/fit_kuaisar.py --data work/full_horizon --out work/full_horizon_fits
```
The original feature functions are in replays/kuaisar/. Two configurations and
the full/one-in-32 populations share full-population chronological cutoffs.
Raw candidates: 1,623,552; mature test: 487,065 anchors and 15,527 users.
This is distinct from the historical slice-specific split retained in archive.
The source paths are adapted for this portable tree; mathematical operations
and fit configuration are unchanged. Use the recorded input checksum for an
exact run replay. Checkpoints require scikit-learn 1.8.0 / NumPy 2.3.5.
