"""Orchestrate a reproducible DuckDB and Parquet build from a frozen snapshot."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import duckdb

from .entities_and_stats import build_core_data_tables
from .export import export_quarantine, export_tables, write_data_dictionary
from .features import build_feature_snapshot
from .identity import build_identity_tables
from .match_context import build_match_context_tables
from .profile_staging import stage_profiles
from .snapshot import frozen_file, stage_match_sources, stage_team_names
from .tactics import build_tactical_tables


LEAGUES = {
    "premier_league": (47, "Premier League"),
    "la_liga": (87, "La Liga"),
    "bundesliga": (54, "Bundesliga"),
    "serie_a": (55, "Serie A"),
    "ligue_1": (53, "Ligue 1"),
}
SCHEMA_VERSION = "0.2.0-offline-pilot"
CANONICAL_TABLES = [
    "players", "teams", "competitions", "seasons", "memberships",
    "transfer_event_candidates", "transfer_events", "player_season_league_stats",
    "player_season_club_stats", "unallocated_season_stats",
    "player_season_rate_metrics", "matches", "player_match_stats",
    "team_match_stats", "manager_match_observations", "manager_tenures",
    "provider_id_map", "identity_review_queue", "tactical_profiles",
    "tactical_observations", "role_requirements", "player_role_exposure",
    "financial_observations", "feature_snapshots",
]


def _snapshot_records(manifest: Path, snapshot_id: str) -> list[dict]:
    with manifest.open("r", encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]
    selected = [record for record in records if record["snapshot_id"] == snapshot_id]
    if not selected:
        raise ValueError(f"no raw manifest records for snapshot {snapshot_id}")
    return selected


def _write_build_report(snapshot_id: str, profile_counts: dict,
                        table_rows: dict, records: list[dict]) -> dict:
    return {
        "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "schema_version": SCHEMA_VERSION,
        "snapshot_id": snapshot_id,
        "profile_stage": profile_counts,
        "table_rows": table_rows,
        "input_sha256": {
            record["collection"]: record["sha256"]
            for record in records
            if record["collection"].endswith("_table")
        },
    }


def build_canonical(project: Path, snapshot_id: str) -> dict:
    """Build warehouse tables exclusively from inputs named by the raw manifest."""
    raw_root = project / "data" / "raw"
    records = _snapshot_records(raw_root / "raw_manifest.jsonl", snapshot_id)
    staging = project / "data" / "staging" / snapshot_id
    processed = project / "data" / "processed" / snapshot_id
    processed.mkdir(parents=True, exist_ok=True)

    profile_counts = stage_profiles(raw_root, records, staging)
    player_season_path, player_season_record = frozen_file(
        raw_root, records, "league_player_season_table"
    )
    team_season_path, _ = frozen_file(raw_root, records, "league_team_season_table")
    fixture_path, fixture_record = frozen_file(raw_root, records, "fixture_table")
    coach_path, coach_record = frozen_file(raw_root, records, "coach_observations_table")
    player_crosswalk_path, _ = frozen_file(raw_root, records, "player_crosswalk_table")
    club_crosswalk_path, _ = frozen_file(raw_root, records, "club_crosswalk_table")
    stage_team_names(staging, fixture_path, team_season_path)
    stage_match_sources(staging, records)

    database = project / "data" / "catalog.duckdb"
    db = duckdb.connect(str(database))
    try:
        build_core_data_tables(db, staging, player_season_path, player_season_record,
                               LEAGUES)
        build_match_context_tables(db, staging, fixture_path, fixture_record,
                                  coach_path, coach_record)
        build_identity_tables(db, player_crosswalk_path, club_crosswalk_path)
        build_tactical_tables(db, project)
        build_feature_snapshot(db)

        table_rows = export_tables(db, processed, CANONICAL_TABLES)
        quarantine_count = export_quarantine(
            db, project / "data" / "quarantine" / snapshot_id
        )
        table_rows["invalid_membership_intervals_quarantined"] = quarantine_count
        write_data_dictionary(
            db, CANONICAL_TABLES, project / "reports" / "phase2" / "data_dictionary.csv"
        )
    finally:
        db.close()

    return _write_build_report(snapshot_id, profile_counts, table_rows, records)
