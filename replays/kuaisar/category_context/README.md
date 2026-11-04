# Native KuaiSAR context comparison

This CPU replay refits frequency, state, synchronized count and matched
permutations along with item-category and expanded logged-context inputs.
Use Python 3.13, NumPy 2.3.5, pandas 3.0.1, scikit-learn 1.8.0, PyArrow
23.0.1, and XGBoost 3.4.1 for the recorded runtime.

The primary category block has 38 one-hot dimensions. A separate 39-dimensional
category/profile block uses the inherited row-order profile, which can contain
same-timestamp feedback. Expanded logged context also includes the current
response. The paired user intervals condition on five fixed model predictions.

The replay requires the original prepared native-feature table, synchronized
count table and provenance, and archived primary score bank at the paths and
hashes in TRANSFER_MANIFEST.json. These user-level inputs are distributed
separately from this code repository. The prior score bank supplies a population
key check and a numerical replay diagnostic. New metrics compare freshly fitted
predictions in the same runtime.

From the repository root, with those inputs available, run

~~~bash
python replays/kuaisar/category_context/run_common_category_audit.py \
  --out runs/kuaisar_category_common
~~~

The main script preserves completed seeds for restart and verifies the input
manifest before fitting. The earlier run_category_audit.py is retained to
document the exact-replay stop condition. The completed comparison uses
run_common_category_audit.py.
