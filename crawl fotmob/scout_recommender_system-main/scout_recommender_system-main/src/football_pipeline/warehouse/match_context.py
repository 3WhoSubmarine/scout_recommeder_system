"""Build matches tables for the canonical warehouse."""

from __future__ import annotations

from pathlib import Path

import duckdb

from .sql import quote_sql_string


def build_match_context_tables(db: duckdb.DuckDBPyConnection, staging: Path,
                                fixture_path: Path, fixture_record: dict,
                                coach_path: Path, coach_record: dict) -> None:
    db.execute(f"""CREATE OR REPLACE TABLE fixture_source AS
        SELECT * FROM read_csv({quote_sql_string(fixture_path)}, header=true, all_varchar=true)""")
    db.execute(f"""CREATE OR REPLACE TABLE match_source AS
        SELECT * FROM read_csv({quote_sql_string(staging / 'match_sources.csv')},
                               header=true, all_varchar=true)""")
    db.execute(f"""CREATE OR REPLACE TABLE matches AS
        SELECT 'fotmob:match:' || f.fotmob_match_id AS match_id,
               'fotmob:competition:' || f.league AS competition_id,
               f.season, TRY_CAST(f.utc_time AS TIMESTAMPTZ) AS kickoff_utc,
               'fotmob:team:' || f.home_team_id AS home_team_id,
               'fotmob:team:' || f.away_team_id AS away_team_id,
               TRY_CAST(f.finished AS BOOLEAN) AS finished,
               TRY_CAST(f.cancelled AS BOOLEAN) AS cancelled,
               m.raw_sha256 IS NOT NULL AS raw_detail_available,
               m.raw_sha256 AS raw_detail_sha256,
               TRY_CAST(m.fetched_at AS TIMESTAMPTZ) AS raw_detail_fetched_at,
               {quote_sql_string(fixture_record['source_path'])} AS source_path,
               {quote_sql_string(fixture_record['sha256'])} AS source_sha256
        FROM fixture_source f LEFT JOIN match_source m
          ON f.fotmob_match_id = m.match_id""")
    db.execute("""CREATE OR REPLACE TABLE seasons AS
        SELECT s.competition_id, s.season,
               min(CAST(m.kickoff_utc AS DATE)) AS first_listed_match_date,
               max(CAST(m.kickoff_utc AS DATE)) AS last_listed_match_date,
               CASE WHEN count(m.match_id)>0 THEN 'listed_match_interval'
                    ELSE 'match_dates_unavailable' END AS boundary_status
        FROM (SELECT DISTINCT competition_id, season FROM player_season_league_stats) s
        LEFT JOIN matches m USING (competition_id, season)
        GROUP BY s.competition_id, s.season""")
    db.execute(f"""CREATE OR REPLACE TABLE manager_match_observations AS
        SELECT 'fotmob:match:' || match_id AS match_id,
               'fotmob:team:' || fotmob_team_id AS team_id,
               'fotmob:manager:' || fotmob_coach_id AS manager_id,
               fotmob_coach_name AS manager_name,
               TRY_CAST(match_date AS DATE) AS match_date,
               season, league, evidence,
               {quote_sql_string(coach_record['source_path'])} AS source_path,
               {quote_sql_string(coach_record['sha256'])} AS source_sha256
        FROM read_csv({quote_sql_string(coach_path)}, header=true, all_varchar=true)
        WHERE regexp_full_match(fotmob_coach_id, '[1-9][0-9]*')""")
    db.execute("""CREATE OR REPLACE TABLE manager_tenures (
        tenure_id VARCHAR, manager_id VARCHAR, team_id VARCHAR,
        effective_start DATE, effective_end DATE, evidence_status VARCHAR)""")
    db.execute("""CREATE OR REPLACE TABLE transfer_events (
        transfer_event_id VARCHAR, player_id VARCHAR, origin_team_id VARCHAR,
        destination_team_id VARCHAR, effective_date DATE, transfer_type VARCHAR,
        verification_status VARCHAR)""")
    db.execute("""CREATE OR REPLACE TABLE player_match_stats (
        player_id VARCHAR, match_id VARCHAR, team_id VARCHAR, minutes INTEGER,
        source_sha256 VARCHAR)""")
    db.execute("""CREATE OR REPLACE TABLE team_match_stats (
        team_id VARCHAR, match_id VARCHAR, metric VARCHAR, value DOUBLE,
        source_sha256 VARCHAR)""")
    db.execute("""CREATE OR REPLACE TABLE financial_observations (
        player_id VARCHAR, observed_on DATE, value_type VARCHAR, amount DOUBLE,
        currency VARCHAR, source_sha256 VARCHAR)""")
    db.execute("""CREATE OR REPLACE TABLE player_role_exposure (
        player_id VARCHAR, match_id VARCHAR, tactical_role VARCHAR,
        minutes INTEGER, evidence_status VARCHAR)""")
