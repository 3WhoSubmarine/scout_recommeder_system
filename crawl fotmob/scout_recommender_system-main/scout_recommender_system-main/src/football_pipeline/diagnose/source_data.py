"""Load the point-in-time roster and comparison cohort from the local catalog."""

from __future__ import annotations

from pathlib import Path

import duckdb


def load_diagnosis_inputs(catalog: Path, scope_id: str, competition_key: str,
                         season: str) -> tuple[list[tuple], list[tuple], tuple]:
    competition_id = f"fotmob:competition:{competition_key}"
    db = duckdb.connect(str(catalog), read_only=True)
    try:
        roster_rows = db.execute("""SELECT f.player_id, p.name, p.position_snapshot,
                f.prior_minutes, f.prior_competition_id, p.birth_date, f.as_of_date
            FROM feature_snapshots f JOIN players p USING(player_id)
            WHERE f.scope_id=? ORDER BY f.player_id""", [scope_id]).fetchall()
        if not roster_rows:
            raise ValueError(f"feature snapshot is empty for scope {scope_id}")
        candidate_rows = db.execute("""SELECT s.player_id, p.name, p.position_snapshot,
                s.minutes, p.birth_date
            FROM player_season_league_stats s JOIN players p USING(player_id)
            WHERE s.competition_id=? AND s.season=? ORDER BY s.player_id""",
                                    [competition_id, season]).fetchall()
        coverage = db.execute("""SELECT count(*),
                count(*) FILTER (WHERE minutes IS NULL),
                count(*) FILTER (WHERE goals IS NULL),
                count(*) FILTER (WHERE expected_goals IS NULL)
            FROM player_season_league_stats
            WHERE competition_id=? AND season=?""",
                              [competition_id, season]).fetchone()
        return roster_rows, candidate_rows, coverage
    finally:
        db.close()
