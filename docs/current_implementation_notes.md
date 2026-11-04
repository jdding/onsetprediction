# Implementation and evidence versions

The scorer/padding repair is fitted and verified. New paired results are in
results/repaired_20261105/, with the matching code in replays/qilin/local_repairs/.
All twelve fits completed and their selected checkpoints, source/input hashes,
predictions and metrics passed readback. Seven regression checks per variant
also pass in the original training environment. The event-time/as-of gap and
as-of-versus-timing ordering remain in both populations.

results/current/ now uses these repaired aggregates; the previous snapshot
is in results/archive_20261104/. Its archived neural implementation remains
reproducible via the original replay paths. The new repair uses shared raw-ratio classification,
separate auxiliary normalization, Boolean content masks, valid pooling,
word-padding exclusion and embedding-axis temporal encoding.

Native KuaiSAR CSV reconstruction and all fifty refits now reproduce the
previous prediction arrays and metrics exactly. Native state follows log row
order, including same-timestamp recommendation rows. Query ranking uses
reciprocal midpoint rank for exact ties. Neither wording correction changes
the archived numerical results. Cross-version CPU/CUDA bitwise equivalence is
not claimed; original-runtime checkpoint replay passed exactly.
