# Current implementation and reproduction notes

The locally tested neural repair candidate is in replays/qilin/local_repairs/.
It fixes query-ratio classification consistency and content masking/pooling,
including word padding and the temporal-encoding axis. Seven CPU regressions
pass per variant; prepared-data controls pass on both populations. No new
training results are claimed. Existing aggregate scores remain tied to the
archived implementation. Absolute neural performance and its timing-baseline
ranking await the new paired runs. Complete archived-checkpoint/CUDA inference
equivalence has not yet been verified.

Native KuaiSAR state follows log row order, including recommendation rows with
the same timestamp. Query ranking assigns exact ties their midpoint rank before
reciprocation. These definitions preserve the reported numerical results.

The native CSV reconstruction, all 99 model-matrix comparisons and the portable
input check passed. Fresh fitting on reconstructed native inputs is deferred.
