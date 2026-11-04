# Neural implementation repair candidate

This version fixes classification train/inference consistency and content
padding. It has passed seven CPU regression checks for each variant and the
full prepared-data label-access checks. The twelve formal fits are complete; verified results and summary commands
are in results/repaired_20261105/. Current manuscript aggregates use this repaired model; archived results
are retained in results/archive_20261104/.

Classification uses the same raw query proportion in training and inference.
The auxiliary intensity retains its separately named min/max normalization.
Content encoding uses Boolean masks derived from valid item/query IDs,
valid-position pooling and zero pooled content for an empty history. Word
padding is excluded from query means. Sinusoidal time encoding alternates
along the embedding axis, preserving valid representations when padding grows.
Outer label gating and shared resolved-label auxiliary supervision are retained.
Model parameter names/shapes, optimizer settings and seeds are unchanged.

Use the same pinned upstream NHP-OAM checkout and prepared inputs described in
the parent replay README. These commands build and check without fitting:

```bash
python replays/qilin/prepare_model.py "$NHP_OAM/NHP_OAM_OAMD" replays/qilin/local_repairs/core
python replays/qilin/prepare_model.py "$NHP_OAM/NHP_OAM_OAMD" replays/qilin/local_repairs/six_hour
python replays/qilin/local_repairs/test_model_repairs.py \
  --model replays/qilin/local_repairs/core/model --report runs/repaired_core_tests.json
python replays/qilin/local_repairs/test_model_repairs.py \
  --model replays/qilin/local_repairs/six_hour/model --report runs/repaired_window_tests.json
python replays/qilin/local_repairs/core/run_pair.py --data data/nhp_mature --check-controls
python replays/qilin/local_repairs/six_hour/run_pair.py --data data/nhp_six_hour --check-controls
```

After the training backend is available, rerun both arms with the same three
seeds into fresh output directories. Do not resume archived model weights or
mix old and new arms. The runner's source/input identity prevents such resume.
Use the recorded Python 3.13 / PyTorch 2.7.1 training runtime; local CPU
regressions used Python 3.9 / PyTorch 2.8.0. All twelve archived checkpoints reproduced full test predictions exactly
in the pinned CUDA runtime; cross-version CPU/CUDA equality is not claimed.

```bash
for seed in 20261028 20261029 20261030; do
  for arm in official strict; do
    python replays/qilin/local_repairs/core/run_pair.py --data data/nhp_mature \
      --arm "$arm" --seed "$seed" --out "runs/repaired_core/${arm}_seed_$seed"
    python replays/qilin/local_repairs/six_hour/run_pair.py --data data/nhp_six_hour \
      --arm "$arm" --seed "$seed" --out "runs/repaired_six_hour/${arm}_seed_$seed"
  done
done
```
