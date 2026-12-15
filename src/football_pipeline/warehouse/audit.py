"""Structural and temporal checks for the frozen canonical build."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import duckdb


def audit_canonical(project: Path, snapshot_id: str) -> dict:
    database = project / "data" / "catalog.duckdb"
    db = duckdb.connect(str(database), read_only=True)
    try:
        def n(sql: str) -> int:
            return int(db.execute(sql).fetchone()[0])

        duplicate_keys = {
            "players": n("SELECT count(*)-count(DISTINCT player_id) FROM players"),
            "teams": n("SELECT count(*)-count(DISTINCT team_id) FROM teams"),
            "memberships": n("SELECT count(*)-count(DISTINCT membership_id) FROM memberships"),
            "matches": n("SELECT count(*)-count(DISTINCT match_id) FROM matches"),
            "league_stats": n("""SELECT count(*) FROM (SELECT player_id,competition_id,season
                FROM player_season_league_stats GROUP BY 1,2,3 HAVING count(*)>1)"""),
            "club_stats": n("""SELECT count(*) FROM (SELECT player_id,team_id,competition_id,season
                FROM player_season_club_stats GROUP BY 1,2,3,4 HAVING count(*)>1)"""),
            "provider_map": n("""SELECT count(*) FROM (SELECT provider,entity_type,provider_id
                FROM provider_id_map GROUP BY 1,2,3 HAVING count(*)>1)"""),
            "feature_snapshots": n("""SELECT count(*)-count(DISTINCT player_id)
                FROM feature_snapshots"""),
        }
        orphan_joins = {
            "membership_player": n("""SELECT count(*) FROM memberships m LEFT JOIN players p
                USING(player_id) WHERE p.player_id IS NULL"""),
            "membership_team": n("""SELECT count(*) FROM memberships m LEFT JOIN teams t
                USING(team_id) WHERE t.team_id IS NULL"""),
            "club_stat_player": n("""SELECT count(*) FROM player_season_club_stats s
                LEFT JOIN players p USING(player_id) WHERE p.player_id IS NULL"""),
            "club_stat_team": n("""SELECT count(*) FROM player_season_club_stats s
                LEFT JOIN teams t USING(team_id) WHERE t.team_id IS NULL"""),
            "match_home_team": n("""SELECT count(*) FROM matches m LEFT JOIN teams t
                ON m.home_team_id=t.team_id WHERE t.team_id IS NULL"""),
            "match_away_team": n("""SELECT count(*) FROM matches m LEFT JOIN teams t
                ON m.away_team_id=t.team_id WHERE t.team_id IS NULL"""),
            "manager_match": n("""SELECT count(*) FROM manager_match_observations o
                LEFT JOIN matches m USING(match_id) WHERE m.match_id IS NULL"""),
        }
        invalid_values = {
            "membership_end_before_start": n("""SELECT count(*) FROM memberships
                WHERE start_date IS NOT NULL AND end_date IS NOT NULL AND end_date<start_date"""),
            "negative_minutes": n("""SELECT count(*) FROM player_season_league_stats
                WHERE minutes<0"""),
            "implausible_league_minutes_over_4000": n("""SELECT count(*)
                FROM player_season_league_stats WHERE minutes>4000"""),
            "birth_date_after_cutoff_in_feature": n("""SELECT count(*) FROM feature_snapshots
                WHERE birth_date>as_of_date"""),
            "future_season_in_feature": n("""SELECT count(*) FROM feature_snapshots
                WHERE prior_season IS NOT NULL AND prior_season<>'2024-2025'"""),
            "rate_without_positive_minutes": n("""SELECT count(*)
                FROM player_season_rate_metrics WHERE (minutes IS NULL OR minutes<=0)
                AND (goals_per90 IS NOT NULL OR assists_per90 IS NOT NULL
                     OR expected_goals_per90 IS NOT NULL OR expected_assists_per90 IS NOT NULL)"""),
        }
        coverage = {
            "players": n("SELECT count(*) FROM players"),
            "players_missing_dob": n("SELECT count(*) FROM players WHERE birth_date IS NULL"),
            "memberships": n("SELECT count(*) FROM memberships"),
            "memberships_missing_start": n("SELECT count(*) FROM memberships WHERE start_date IS NULL"),
            "memberships_invalid_interval_quarantined": n("""
                SELECT count(*) FROM invalid_membership_intervals"""),
            "league_stat_rows": n("SELECT count(*) FROM player_season_league_stats"),
            "club_stat_rows": n("SELECT count(*) FROM player_season_club_stats"),
            "descriptive_rate_rows": n("SELECT count(*) FROM player_season_rate_metrics"),
            "rate_rows_under_900_minutes": n("""SELECT count(*) FROM player_season_rate_metrics
                WHERE sample_band='under_900_minutes'"""),
            "unallocated_season_rows": n("SELECT count(*) FROM unallocated_season_stats"),
            "manager_match_observations": n("SELECT count(*) FROM manager_match_observations"),
            "verified_manager_tenures": n("SELECT count(*) FROM manager_tenures"),
            "verified_transfer_events": n("SELECT count(*) FROM transfer_events"),
            "unverified_transfer_candidates": n("SELECT count(*) FROM transfer_event_candidates"),
            "crosswalks_needing_review": n("SELECT count(*) FROM identity_review_queue"),
            "arsenal_snapshot_players": n("SELECT count(*) FROM feature_snapshots"),
            "arsenal_snapshot_profiles_captured_after_cutoff": n("""
                SELECT count(*) FROM feature_snapshots f JOIN players p USING(player_id)
                WHERE CAST(p.source_fetched_at AS DATE)>f.as_of_date"""),
            "arsenal_snapshot_missing_prior_minutes": n("""
                SELECT count(*) FROM feature_snapshots WHERE prior_minutes IS NULL"""),
        }
        structural_pass = not any(duplicate_keys.values()) and not any(orphan_joins.values()) \
            and not any(invalid_values.values())
        db.execute(f"COPY identity_review_queue TO '{(project / 'reports/phase2/identity_review_queue.csv').as_posix()}' (HEADER, DELIMITER ',')")
    finally:
        db.close()
    assessed = datetime.now(timezone.utc).isoformat(timespec="seconds")
    audit = {"assessed_at_utc": assessed, "snapshot_id": snapshot_id,
             "duplicate_keys": duplicate_keys, "orphan_joins": orphan_joins,
             "invalid_values": invalid_values, "coverage": coverage,
             "structural_status": "pass" if structural_pass else "fail"}
    reports = project / "reports" / "phase2"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "quality_audit.json").write_text(json.dumps(audit, indent=2) + "\n",
                                                  encoding="utf-8")
    timing = {"as_of_date": "2025-07-01",
              "feature_period": "2024-2025 completed season",
              "features_from_post_cutoff_period": 0,
              "profiles_captured_after_cutoff":
                  coverage["arsenal_snapshot_profiles_captured_after_cutoff"],
              "historical_publication_time": "unknown",
              "status": "retrospective_only"}
    (reports / "time_leakage_audit.json").write_text(
        json.dumps(timing, indent=2) + "\n", encoding="utf-8")
    gate = {"assessed_at_utc": assessed, "snapshot_id": snapshot_id,
            "structural_status": audit["structural_status"],
            "historical_membership_status": "retrospective_unverified",
            "verified_manager_tenures": coverage["verified_manager_tenures"],
            "verified_transfer_events": coverage["verified_transfer_events"],
            "role_exposure_status": "not_materialized_due_sparse_match_sample",
            "manual_identity_review_status": "pending",
            "manual_transfer_review_status": "pending",
            "source_gate_status": "failed_for_manager_conditioned_mvp",
            "overall": "blocked_for_recommendations",
            "allowed_next_work": "offline EDA and transparent prototype with explicit provisional evidence"}
    (reports / "phase2_gate.json").write_text(json.dumps(gate, indent=2) + "\n",
                                                 encoding="utf-8")
    return audit
