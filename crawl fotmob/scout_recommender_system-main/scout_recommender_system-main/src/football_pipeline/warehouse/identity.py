"""Build identity tables for the canonical warehouse."""

from __future__ import annotations

from pathlib import Path

import duckdb

from .sql import quote_sql_string


def build_identity_tables(db: duckdb.DuckDBPyConnection, player_crosswalk_path: Path,
                          club_crosswalk_path: Path) -> None:
    db.execute(f"""CREATE OR REPLACE TABLE provider_id_map AS
        SELECT 'player' AS entity_type, 'fotmob' AS provider,
               provider_id AS provider_id, player_id AS canonical_id,
               'provider_self' AS match_method, 1.0 AS confidence,
               'provider_internal' AS review_status FROM players
        UNION ALL
        SELECT 'team', 'fotmob', replace(team_id,'fotmob:team:',''), team_id,
               'provider_self', 1.0, 'provider_internal' FROM teams
        UNION ALL
        SELECT 'manager', 'fotmob', replace(manager_id,'fotmob:manager:',''),
               manager_id, 'match_lineup_id', 0.9, 'tenure_unverified'
        FROM (SELECT DISTINCT manager_id FROM manager_match_observations)
        UNION ALL
        SELECT 'player', 'playerelo', playerelo_player_id,
               'fotmob:player:' || fotmob_player_id, evidence, 0.8,
               'needs_manual_review'
        FROM read_csv({quote_sql_string(player_crosswalk_path)}, header=true, all_varchar=true)
        WHERE regexp_full_match(fotmob_player_id,'[1-9][0-9]*')
        UNION ALL
        SELECT 'team', 'playerelo', playerelo_club_id,
               'fotmob:team:' || fotmob_team_id, evidence, 0.8,
               'needs_manual_review'
        FROM read_csv({quote_sql_string(club_crosswalk_path)}, header=true, all_varchar=true)
        WHERE regexp_full_match(fotmob_team_id,'[1-9][0-9]*')""")
    db.execute("""CREATE OR REPLACE TABLE identity_review_queue AS
        SELECT * FROM provider_id_map WHERE review_status='needs_manual_review'""")
