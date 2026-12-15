# Phase 2 offline pilot — 12/12/2026

## Scope and result

The `legacy_2026_11` manifest is the sole input snapshot. `football preprocess` regenerates staging CSVs from frozen objects, then writes 24 canonical Parquet tables and `data/catalog.duckdb`. The schema version is `0.2.0-offline-pilot`; table grain and evidence status are listed in `configs/canonical_schema.yaml`. The 2025-07-01 Arsenal feature snapshot is a retrospective technical example, not a known-at-the-time roster.

The build has 6,137 players, 2,424 teams, 44,249 valid reported career memberships, 16,308 player-season league stat rows, 8,913 listed fixtures, and 2,308 manager-match observations. Twenty-one impossible membership intervals are saved in `data/quarantine/legacy_2026_11/invalid_membership_intervals.parquet` and excluded from the canonical table. There are 44,244 unverified career move candidates, 328 cross-provider mappings requiring identity review, and 24 Arsenal feature rows. All 24 player profiles were captured after the decision date, so publication timing is unknown.

The 16,308 rate rows divide provider-reported totals by minutes within the same competition and season. Their `sample_band` identifies 8,099 rows with fewer than 900 minutes. These rates are unshrunk descriptive measures; there is no role peer benchmark or trained fold-dependent prior. A single team ID on a season row does not prove full transfer-spell attribution.

## Audit and gate

`football audit-canonical` passed duplicate key, orphan join, date range, minute range and feature period checks. It writes `quality_audit.json`, `time_leakage_audit.json`, `identity_review_queue.csv` and `phase2_gate.json` in this directory. The overall gate remains `blocked_for_recommendations`, consistent with the failed phase 1 source gate.

The blockers are an independently verified historical roster at cutoff, verified manager appointment intervals, verified transfer events, manual identity and transfer review, and enough match detail to reconstruct player role exposure. `manager_tenures`, `transfer_events`, match-stat, role-exposure and financial tables remain empty by design. The tactical profile and five duties are an analyst scenario, not an observed manager style.

## Work remaining in this phase

1. Verify source entitlements and real response coverage once a permitted API credential is available; retain the offline source gate until then.
2. Review at least 50 cross-provider identities and 30 candidate transfers using independent evidence; resolve the 21 quarantined career intervals.
3. Build a defensible historical roster and appointment timeline before using membership or manager information as point-in-time evidence.
4. Ingest adequately covered match/lineup data; define role exposure from observed positions and author capability requirements with evidence.
5. Fit shrinkage, trends and role peer benchmarks on a development cohort, then rerun the temporal and quality audits. Avoid treating this retrospective pilot as an unexposed holdout.

The allowed next work is offline EDA and a clearly provisional algorithm prototype. No recruitment ranking should be presented as validated while the gate is blocked.
