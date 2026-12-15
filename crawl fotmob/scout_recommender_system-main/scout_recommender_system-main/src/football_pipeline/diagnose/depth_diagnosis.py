"""Retrospective depth allocation with explicit unknown quality and eligibility."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .allocation import age_at_cutoff, allocate_minutes
from .reporting import write_csv, write_parquet_tables
from .research_pool import (build_research_plan, build_research_pool,
                            score_candidate_depth, shortlist_by_role)
from .source_data import load_diagnosis_inputs


def run_offline_depth(project: Path, snapshot_id: str) -> dict:
    policy = yaml.safe_load((project / "configs/depth_policy.yaml").read_text(encoding="utf-8"))
    pilot = yaml.safe_load((project / "configs/pilot.yaml").read_text(encoding="utf-8"))
    brief = yaml.safe_load((project / "configs/tactical_brief_example.yaml").read_text(
        encoding="utf-8"))
    gate = json.loads((project / "reports/phase2/phase2_gate.json").read_text(
        encoding="utf-8"))
    build = json.loads((project / "reports/phase2/build_report.json").read_text(
        encoding="utf-8"))
    if build["snapshot_id"] != snapshot_id or gate["snapshot_id"] != snapshot_id:
        raise ValueError("phase 2 build and audit must refer to the requested snapshot")
    if gate["structural_status"] != "pass":
        raise ValueError("phase 2 structural audit must pass")
    if policy["scope_id"] != pilot["scope_id"] or brief["effective_as_of"] != pilot["as_of_date"]:
        raise ValueError("policy, brief and pilot cutoff disagree")
    report_dir = project / "reports" / "phase3"
    report_dir.mkdir(parents=True, exist_ok=True)
    competition_key = pilot["competition"]["key"]
    season = pilot["prior_completed_season"]
    roster_raw, candidate_raw, source_coverage = load_diagnosis_inputs(
        project / "data/catalog.duckdb", policy["scope_id"], competition_key, season
    )
    roster = [{
        "player_id": row[0],
        "name": row[1],
        "position": row[2],
        "prior_minutes": row[3],
        "prior_competition": row[4],
        "age_at_cutoff": age_at_cutoff(row[5], row[6]),
    } for row in roster_raw]
    cutoff = roster_raw[0][6]
    slots = policy["slots"]
    demand = float(policy["expected_matches"] * policy["minutes_per_match"])
    position_set = {position for slot in slots for position in slot["accepted_positions"]}
    candidate_pool, exclusions = build_research_pool(
        candidate_raw, roster, position_set,
        policy["candidate_min_prior_minutes"], cutoff
    )
    capacity_rows = []
    assignment_rows = []
    baseline_by_scenario = {}
    for scenario, factor in policy["capacity_scenarios"].items():
        total, assignments, filled = allocate_minutes(roster, slots, demand, float(factor))
        by_player = defaultdict(float)
        for row in assignments:
            by_player[row["player_id"]] += row["allocated_minutes"]
        if abs(total - sum(by_player.values())) > 1e-6 or any(
            used > min(demand, float(player["prior_minutes"] or 0) * float(factor)) + 1e-6
            for player in roster for used in [by_player[player["player_id"]]]
        ) or any(value > demand + 1e-6 for value in filled.values()):
            raise ValueError(f"allocation invariant failed for {scenario}")
        baseline_by_scenario[scenario] = total
        assignment_rows += [{"scenario": scenario, **row} for row in assignments]
        for slot in slots:
            slot_id = slot["id"]
            capacity_rows.append({"scenario": scenario, "slot": slot_id,
                                  "required_minutes": demand,
                                  "allocated_minutes": filled[slot_id],
                                  "depth_gap": round(max(0.0, 1 - filled[slot_id] / demand), 6),
                                  "quality_gap": None, "capability_gap": None,
                                  "composite_gap": None,
                                  "evidence_status": "retrospective_workload_proxy"})
    base_total = baseline_by_scenario["base"]
    candidate_scores = score_candidate_depth(
        roster, candidate_pool, slots, demand, base_total
    )
    shortlist = shortlist_by_role(candidate_scores)
    plan = build_research_plan(
        roster, candidate_pool, slots, demand, base_total,
        policy["research_plan_max_additions"],
    )
    roster_coverage = []
    for position in sorted({row["position"] or "unknown" for row in roster}):
        rows = [row for row in roster if (row["position"] or "unknown") == position]
        roster_coverage.append({"position": position, "roster_players": len(rows),
                                "with_prior_minutes": sum(row["prior_minutes"] is not None
                                                          for row in rows),
                                "mapped_to_slot": position in position_set,
                                "scope_id": policy["scope_id"],
                                "as_of_date": str(cutoff)})
    write_csv(report_dir / "roster_coverage.csv", list(roster_coverage[0]), roster_coverage)
    write_csv(report_dir / "role_gap_components.csv", list(capacity_rows[0]), capacity_rows)
    write_csv(report_dir / "squad_assignment.csv", ["scenario", "player_id", "slot",
                                                      "allocated_minutes"], assignment_rows)
    write_csv(report_dir / "candidate_pool.csv", list(candidate_pool[0]) if candidate_pool else
               ["player_id", "name", "position", "prior_minutes", "age_at_cutoff",
                "eligibility_status", "availability_status", "cost_status",
                "tactical_fit_status"], candidate_pool)
    write_csv(report_dir / "shortlist_research_only.csv",
               list(candidate_scores[0]) if candidate_scores else ["player_id"], shortlist)
    write_csv(report_dir / "research_plan.csv",
               ["step", "player_id", "name", "position", "marginal_depth_minutes",
                "cumulative_allocated_minutes", "cost_status", "registration_status",
                "recommendation_status"], plan)
    write_csv(report_dir / "candidate_exclusions.csv", ["reason", "players"],
               [{"reason": reason, "players": count} for reason, count in
                sorted(exclusions.items())])
    write_csv(report_dir / "metric_missingness.csv", ["scope_id", "as_of_date",
               "competition", "season", "player_rows", "minutes_null", "goals_null",
               "expected_goals_null"], [{"scope_id": policy["scope_id"],
               "as_of_date": str(cutoff), "competition": "premier_league",
               "season": "2024-2025", "player_rows": source_coverage[0],
               "minutes_null": source_coverage[1], "goals_null": source_coverage[2],
               "expected_goals_null": source_coverage[3]}])
    processed = project / "data/processed" / snapshot_id / "phase3"
    write_parquet_tables(report_dir, processed, (
        "role_gap_components", "squad_assignment", "candidate_pool",
        "shortlist_research_only", "research_plan",
    ))
    result = {"created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "snapshot_id": snapshot_id, "scope_id": policy["scope_id"],
              "as_of_date": str(cutoff), "policy_version": policy["version"],
              "phase2_schema_version": build["schema_version"],
              "phase2_gate_status": gate["overall"],
              "tactical_brief_id": brief["brief_id"],
              "roster_players": len(roster),
              "roster_unmapped_position": sum(row["position"] not in position_set
                                              for row in roster),
              "roster_missing_prior_minutes": sum(row["prior_minutes"] is None
                                                  for row in roster),
              "prior_league_player_rows": source_coverage[0],
              "prior_league_missing_minutes": source_coverage[1],
              "prior_league_missing_goals": source_coverage[2],
              "prior_league_missing_expected_goals": source_coverage[3],
              "candidate_research_pool": len(candidate_pool),
              "candidate_exclusions": dict(exclusions),
              "shortlist_rows": len(shortlist),
              "research_plan_steps": len(plan),
              "baseline_allocated_minutes": baseline_by_scenario,
              "required_minutes": demand * len(slots),
              "quality_gap_status": "unassessed",
              "capability_gap_status": "unassessed",
              "tactical_fit_status": "unverified",
              "cost_status": "unknown",
              "overall": "research_only_blocked_for_recommendations"}
    (report_dir / "phase3_gate.json").write_text(json.dumps(result, indent=2) + "\n",
                                                  encoding="utf-8")
    return result
