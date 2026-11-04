# Native KuaiSAR context comparison

This replay builds the current native-endpoint inputs from the public
KuaiSAR_final release, then fits ten feature/control variants with five seeds.
The recorded training runtime is Python 3.13, NumPy 2.3.5, pandas 3.0.1,
scikit-learn 1.8.0, PyArrow 23.0.1 and XGBoost 3.4.1. From the repository root:

```bash
python -m pip install -r replays/kuaisar/category_context/requirements.txt
python scripts/prepare_native_kuaisar.py --raw-dir "$KUAISAR_RAW" --out data/kuaisar_native
python replays/kuaisar/category_context/run_common_category_audit.py \
  --raw-inputs data/kuaisar_native --out runs/kuaisar_native
```

KUAISAR_RAW must contain rec_inter.csv, src_inter.csv and item_features.csv
from the recorded KuaiSAR_final snapshot. The builder checks all three hashes
and records the output hashes, split cutoffs and population counts. It needs
no author-prepared feature table or previous prediction file. The original
events' chronological order, same-timestamp row order, 70/15/15 timestamp
cutoffs, seed 20260613 and 180,000 sampled anchors per split are preserved.
It writes only the keys, labels, nine state fields, three context fields and
the synchronized counts used by the current comparison. Unused historical
future-query and sequence fields are omitted.

The primary added category block has 38 one-hot dimensions, including an
unknown category. The separate 39-dimensional category/profile sensitivity
uses a row-order profile that can include same-timestamp responses. Expanded
logged context also includes the current response. These latter two are
diagnostic sensitivities, not primary prediction-time inputs. The response
and profile are both excluded from the primary category pair.

The runner verifies rebuilt-file hashes and records code/configuration/runtime
identity. It preserves completed seeds, reports each seed's AP, computes AP
of the five-seed mean scores, and uses 1,000 paired user bootstrap draws.
The current result is results/current/kuaisar_features.json.

The legacy no-raw-inputs entry and run_category_audit.py remain as historical
diagnostics. They require separately supplied files named in TRANSFER_MANIFEST.json;
those files are not prerequisites of the raw-CSV command above. User-level
inputs, predictions and checkpoints are not included in this repository.
