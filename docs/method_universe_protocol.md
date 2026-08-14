# Direct-Onset Method-Universe Protocol

## Scope

The screen has no publication-year lower bound. It covers five
endpoint families:

1. direct search onset and open-app motivation;
2. recommendation-to-search or feed-to-search transition;
3. pre-search intent recommendation;
4. item-, content-, or video-to-query recommendation;
5. session-aware query suggestion and unified search/recommendation.

Query families include `search onset`, `open-app motivation`,
`recommendation-to-search`, `feed-to-search`, `pre-search intent`,
`item-to-query`, `content-to-query`, `related query generation`,
`query feed recommendation`, and `proactive query recommendation`.
Exact-title and forward-citation searches supplement these families.

## Retrieval and Verification

We searched local full-text records and primary scholarly surfaces,
then inspected paper PDFs for code, data, and repository links.
Public repositories were checked for an executable entry point,
required data, and a reconstructable input/state contract. Repository
presence alone did not count as runnable.

## Two-Stage Eligibility

Stage 1 assigns each candidate to an endpoint layer. Stage 2 admits a
primary audit target only when all four conditions hold:

- direct binary onset endpoint;
- a timestamp-preceding state interface whose prediction-time
  observability can be audited;
- public executable artifact;
- state contract that can be reconstructed on the audit log without
  changing the endpoint.

Eligibility requires an auditable interface, not a presumption that
every imported field is strictly observable. The R2S Audit applies
the resolution gate separately and reports any official--strict
separation.

Methods failing only the direct-onset condition remain adjacent
query-surface work. Generic sequence and temporal models are
same-endpoint diagnostics, not community R-to-S methods.

## Result

`results/method_screening_ledger.jsonl` records every screened
candidate and its decision. At the screening date, NHP-OAM is the
only published method satisfying all four primary-target conditions.
