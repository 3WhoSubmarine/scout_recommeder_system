"""Measure the declared two-club pilot from the existing local FotMob corpus."""

from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


SEASON = "2024-2025"
SOURCE_SEASON = "2024/2025"
AS_OF = "2025-07-01"
CLUBS = {"9825": "Arsenal", "9937": "Brentford"}
MISSING_STATS_CONTROL = "179410"  # Idrissa Gana Gueye; outside the two-club cohort


def _read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def _write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def build_pilot(workspace: Path, reports: Path) -> dict:
    source = workspace / "New folder" / "FotMob_Big5_2021_2027"
    meta = source / "_meta"
    player_index = {row["player_id"]: row for row in _read_csv(meta / "index.csv")
                    if row.get("player_id")}
    league_rows = [row for row in _read_csv(meta / "league_player_season_stats.csv")
                   if row["league"] == "premier_league" and row["season"] == SEASON
                   and row["player_id"].isdigit() and int(row["player_id"]) > 0]
    selected = [row for row in league_rows
                if any(club_id in row["team_ids"].split(";") for club_id in CLUBS)]
    control = next(row for row in league_rows if row["player_id"] == MISSING_STATS_CONTROL)
    selected.append(control)
    fixtures = [row for row in _read_csv(workspace / "New folder/fotmob_data/processed/fixtures.csv")
                if row["league"] == "premier_league" and row["season"] == SEASON]
    processed_matches = {row["match_id"] for row in _read_csv(
        workspace / "New folder/fotmob_data/processed/matches.csv")}
    pilot_rows = []
    coverage = []
    for row in selected:
        pid = row["player_id"]
        index = player_index.get(pid)
        doc = json.loads((source / "players" / index["file_name"]).read_text(encoding="utf-8")) \
            if index and (source / "players" / index["file_name"]).is_file() else None
        entries = [entry for entry in (doc or {}).get("season_stats", [])
                   if entry.get("seasonName") == SOURCE_SEASON and entry.get("tournamentId") == 47]
        detail_status = entries[0].get("status") if entries else "no_entry"
        senior = (((doc or {}).get("player_page_data") or {}).get("careerHistory") or {}) \
            .get("careerItems") or {}
        spells = (senior.get("senior") or {}).get("teamEntries") or []
        target_clubs = [club_id for club_id in CLUBS if club_id in row["team_ids"].split(";")]
        active_at_cutoff = [spell for spell in spells
                            if str(spell.get("teamId")) in CLUBS
                            and str(spell.get("startDate") or "")[:10] <= AS_OF
                            and (not spell.get("endDate") or
                                 str(spell.get("endDate"))[:10] >= AS_OF)]
        loan = any("loan" in str(spell.get("transferType") or "").lower()
                   for spell in spells if str(spell.get("teamId")) in CLUBS)
        midseason = any(str(spell.get("startDate") or "")[:7] in {"2025-01", "2025-02"}
                        for spell in spells if str(spell.get("teamId")) in CLUBS)
        pilot_rows.append({"player_id": pid, "player_name": row["player_name"],
                           "club_ids_in_2024_25_stats": ";".join(target_clubs),
                           "minutes_2024_25": row["minutes"],
                           "profile_found": bool(doc), "detail_status": detail_status,
                           "is_goalkeeper": "11" in row["positions"].split(";"),
                           "has_loan_spell_in_target_clubs": loan,
                           "has_jan_feb_2025_start_in_target_clubs": midseason,
                           "retro_active_target_spells_at_cutoff": len(active_at_cutoff),
                           "control_outside_two_clubs": pid == MISSING_STATS_CONTROL,
                           "capture_time_status": "after_decision; publication_time_unknown"})
    for club_id, club in CLUBS.items():
        players = [row for row in pilot_rows if club_id in row["club_ids_in_2024_25_stats"].split(";")]
        games = [row for row in fixtures if club_id in (row["home_team_id"], row["away_team_id"])]
        raw_games = sum((workspace / "New folder/fotmob_data/raw/matches" /
                         match["fotmob_match_id"][-2:].rjust(2, "0") /
                         f"{match['fotmob_match_id']}.json.gz").exists() for match in games)
        materialized = sum(match["fotmob_match_id"] in processed_matches for match in games)
        for field, numerator, denominator in (
            ("fixture_listed", len(games), 38),
            ("profile_payload", sum(row["profile_found"] for row in players), len(players)),
            ("detailed_player_entry", sum(row["detail_status"] == "ok" for row in players), len(players)),
            ("raw_match_page", raw_games, len(games)),
            ("materialized_match", materialized, len(games)),
        ):
            coverage.append({"provider": "fotmob_local_offline", "league": "premier_league",
                             "season": SEASON, "club_id": club_id, "club": club,
                             "field": field, "nonnull_count": numerator,
                             "eligible_count": denominator,
                             "coverage_pct": round(100 * numerator / denominator, 2)
                             if denominator else None,
                             "source_capture_status": "retrospective_2026_capture"})
    _write_csv(reports / "pilot_players.csv", pilot_rows, list(pilot_rows[0]))
    _write_csv(reports / "coverage_by_source_season.csv", coverage, list(coverage[0]))
    summary = {"clubs": CLUBS, "season": SEASON, "as_of_date": AS_OF,
               "two_club_players": len(selected) - 1, "control_players": 1,
               "cases": {
                   "goalkeepers": sum(row["is_goalkeeper"] for row in pilot_rows),
                   "loan_spell": sum(row["has_loan_spell_in_target_clubs"] for row in pilot_rows),
                   "jan_feb_start": sum(row["has_jan_feb_2025_start_in_target_clubs"] for row in pilot_rows),
                   "missing_detail": sum(row["detail_status"] != "ok" for row in pilot_rows),
               },
               "detail_status": dict(Counter(row["detail_status"] for row in pilot_rows))}
    (reports / "local_pilot_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    by_field = {(row["club"], row["field"]): row["coverage_pct"] / 100
                for row in coverage}
    gate = {
        "scope_id": "arsenal_premier_league_2025_07_01",
        "assessed_on": datetime.now(timezone.utc).date().isoformat(),
        "source_mode": "local_offline_snapshot",
        "fixture_list_coverage": {**{club: by_field[(club, "fixture_listed")]
                                     for club in CLUBS.values()},
                                  "threshold": 0.95,
                                  "status": "pass_for_local_fixture_index"},
        "profile_payload_coverage_within_league_stat_population": {
            **{club: by_field[(club, "profile_payload")] for club in CLUBS.values()},
            "status": "pass_within_source_population_only"},
        "historical_squad_coverage_at_cutoff": {
            "status": "unknown",
            "reason": "no independent complete as-of roster and transfer panel"},
        "match_detail_coverage": {
            **{club: by_field[(club, "raw_match_page")] for club in CLUBS.values()},
            "status": "fail_for_empirical_tactics"},
        "fresh_free_api_response": {"status": "not_probed_no_credentials"},
        "overall": "not_passed_for_manager_conditioned_mvp",
        "allowed_next_work": "offline parsing, canonical schema and quality audits on frozen snapshot",
        "prohibited_claim": "complete historical squad or manager-tactics coverage",
    }
    (reports / "phase1_gate.json").write_text(
        json.dumps(gate, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary
