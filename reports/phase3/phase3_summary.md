# Phase 3 offline diagnosis prototype — 12/12/2026

## Scope

Run `uv run --offline football diagnose-offline --snapshot-id legacy_2026_11` after the phase 2 build and structural audit. The run reads the frozen Arsenal 2025-07-01 retrospective feature snapshot and the 2024–25 Premier League player-season table. Policy version `offline_depth_v1` uses the analyst 4-3-3 shape, 38 expected matches and eleven explicit positional slots. Position matching is exact; generic labels and attacking midfield are not forced into a slot.

This is a **research-only depth calculation**. Historical minutes are used as workload proxies under 0.75, 1.00 and 1.15 multipliers, capped at one slot season per player. They are not forecasts of health, availability or future minutes. A maximum-flow assignment gives each player one shared minute budget even if later policy versions allow several roles. The model does not count in-possession and out-of-possession duties as separate lineups.

## Observed outputs

The retrospective roster has 24 players: one has no prior minutes and one has a position not mapped to the 4-3-3 slots. The Premier League source table has 562 player rows for 2024–25. In that source, 291 goals cells and 105 expected-goals cells are null; their meaning is not assumed to be zero. The research candidate pool has 272 players after removing retrospective roster IDs, unsupported positions and players below the demonstration threshold of 900 prior minutes.

Required slot demand totals 37,620 minutes. Allocated minutes are 25,929.75 in the conservative scenario, 31,310 in the base scenario and 33,286.15 in the optimistic scenario. In the base scenario, the largest numeric depth deficits are LB (55.96%), RW (49.27%), CM right (42.60%), ST (27.57%) and CB right (9.09%). These figures are conditional on the unverified roster and the workload proxy. They are not claims about Arsenal's actual 2025–26 squad needs.

`role_gap_components.csv` leaves quality, capability and composite gaps blank. `shortlist_research_only.csv` shows up to five players per position group with positive *marginal depth minutes* after re-solving the assignment. It does not rank tactical fit or football quality. `research_plan.csv` repeats the assignment after each of three additions; its names are algorithm examples, not transfer recommendations. Transfer availability, registration and cost remain unknown.

## Artifacts and gate

- `roster_coverage.csv`, `metric_missingness.csv`, `candidate_exclusions.csv`: EDA source tables, including scope and cutoff.
- `role_gap_components.csv`, `squad_assignment.csv`: scenario demand, allocation and separate gap fields.
- `candidate_pool.csv`, `shortlist_research_only.csv`, `research_plan.csv`: research universe and marginal depth examples.
- `phase3_gate.json`: input version, counts and `research_only_blocked_for_recommendations` status.
- The structured diagnosis tables also have Parquet copies in `data/processed/legacy_2026_11/phase3/`.

## Remaining work

The phase 1–2 source gates still block full phase 3 acceptance. Verify the as-of roster and manager tenure, obtain sufficient lineup and event coverage to define roles and tactical duties, build development-only role benchmarks and capability intervals, and assess registration/fee/wage evidence. Then calculate quality and capability gaps, tactical fit coverage, scenario sensitivity and marginal squad utility. The three-step plan needs financial and squad-size constraints before it can be treated as feasible. Football reviewers and multiple clubs are required for the planned phase 3 review.
