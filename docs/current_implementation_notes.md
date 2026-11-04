# Current implementation and reproduction notes

Aggregate checks verify the archived predictions and reported metrics. An
integrated implementation review identified two unresolved issues in the neural
adapter: classification training normalizes query ratios while inference uses
raw ratios; the inner content encoder uses a floating 0/1 padding mask and
averages padded positions. These issues are shared by both label-access arms
and are separate from the corrected outer pending-label versus padding mask.
The reported neural scores describe the archived implementation. Absolute
neural performance and the timing-baseline ranking remain provisional pending
correction and a new paired run. No corrected-model scores are supplied here.

The native KuaiSAR state follows log row order, including recommendation rows
with the same timestamp. It should not be read as strictly earlier-timestamp
state. Query ranking assigns exact ties their midpoint rank before taking the
reciprocal; this differs from averaging reciprocal ranks over random tie orders.

The new native KuaiSAR entry reconstructs all current model inputs directly
from the public CSVs. Full feature/count equality, 99 model-matrix comparisons
and the portable input check passed. Fresh model fitting on those reconstructed
inputs has not been executed. Existing common-runtime prediction aggregates
are preserved.
