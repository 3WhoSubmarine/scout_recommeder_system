"""Build features tables for the canonical warehouse."""

from __future__ import annotations

import duckdb


def build_feature_snapshot(db: duckdb.DuckDBPyConnection) -> None:
    db.execute("""CREATE OR REPLACE TABLE feature_snapshots AS
        WITH prior AS (
            SELECT *, row_number() OVER (PARTITION BY player_id
                ORDER BY minutes DESC NULLS LAST, competition_id) AS rank
            FROM player_season_league_stats WHERE season='2024-2025'
        ), roster AS (
            SELECT DISTINCT player_id FROM memberships
            WHERE team_id='fotmob:team:9825'
              AND start_date<=DATE '2025-07-01'
              AND (end_date IS NULL OR end_date>=DATE '2025-07-01')
        )
        SELECT 'arsenal_premier_league_2025_07_01' AS scope_id,
               DATE '2025-07-01' AS as_of_date,
               'fotmob:team:9825' AS destination_team_id,
               r.player_id, p.birth_date,
               date_diff('year', p.birth_date, DATE '2025-07-01') -
                 CASE WHEN month(DATE '2025-07-01') < month(p.birth_date)
                           OR (month(DATE '2025-07-01')=month(p.birth_date)
                               AND day(DATE '2025-07-01')<day(p.birth_date))
                      THEN 1 ELSE 0 END AS age_at_cutoff,
               prior.competition_id AS prior_competition_id,
               prior.season AS prior_season,
               prior.minutes AS prior_minutes, prior.matches AS prior_matches,
               prior.goals AS prior_goals, prior.assists AS prior_assists,
               prior.expected_goals AS prior_expected_goals,
               prior.expected_assists AS prior_expected_assists,
               prior.source_sha256 AS prior_source_sha256,
               'retrospective_membership_publication_unknown' AS membership_evidence_status,
               'completed_season_period_publication_unknown' AS stat_knowledge_status,
               CASE WHEN prior.player_id IS NULL THEN 'not_available' ELSE NULL END
                   AS prior_minutes_missing_reason
        FROM roster r JOIN players p USING(player_id)
        LEFT JOIN prior ON r.player_id=prior.player_id AND prior.rank=1""")
