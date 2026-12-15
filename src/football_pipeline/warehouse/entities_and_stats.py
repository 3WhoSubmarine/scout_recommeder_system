"""Build dimensions tables for the canonical warehouse."""

from __future__ import annotations

from pathlib import Path

import duckdb

from .sql import quote_sql_string, table_from_csv


def build_core_data_tables(db: duckdb.DuckDBPyConnection, staging: Path,
                           player_season_path: Path, player_season_record: dict,
                           leagues: dict) -> None:
    table_from_csv(db, "players", staging / "players.csv", """
        player_id, provider_id, name, TRY_CAST(birth_date AS DATE) AS birth_date,
        position_snapshot, TRY_CAST(source_fetched_at AS TIMESTAMPTZ) AS source_fetched_at,
        source_path, raw_sha256, NULLIF(dob_missing_reason, '') AS dob_missing_reason""")
    table_from_csv(db, "teams", staging / "team_names.csv",
                    "team_id, team_name, source_path")
    league_values = ",".join(
        f"({quote_sql_string('fotmob:competition:'+key)}, "
        f"{quote_sql_string(str(source_id))}, {quote_sql_string(name)}, "
        f"{quote_sql_string(key)})"
                         for key, (source_id, name) in leagues.items())
    db.execute(f"""CREATE OR REPLACE TABLE competitions AS SELECT * FROM
        (VALUES {league_values}) t(competition_id, provider_id, name, league_key)""")
    table_from_csv(db, "memberships_all", staging / "memberships.csv", """
        membership_id, player_id, team_id, team_name,
        TRY_CAST(start_date AS DATE) AS start_date,
        TRY_CAST(end_date AS DATE) AS end_date, membership_type,
        NULLIF(reported_transfer_type, '') AS reported_transfer_type,
        ownership_status, TRY_CAST(observed_at AS TIMESTAMPTZ) AS observed_at,
        source_path, raw_sha256, date_quality""")
    db.execute("""CREATE OR REPLACE TABLE invalid_membership_intervals AS
        SELECT * FROM memberships_all WHERE start_date IS NOT NULL
        AND end_date IS NOT NULL AND end_date<start_date""")
    db.execute("""CREATE OR REPLACE TABLE memberships AS
        SELECT * FROM memberships_all WHERE start_date IS NULL OR end_date IS NULL
        OR end_date>=start_date""")
    table_from_csv(db, "transfer_candidates_all", staging / "transfer_candidates.csv", """
        candidate_event_id, player_id, destination_team_id,
        TRY_CAST(effective_date AS DATE) AS effective_date,
        NULLIF(reported_type, '') AS reported_type, verification_status,
        TRY_CAST(observed_at AS TIMESTAMPTZ) AS observed_at, source_path, raw_sha256""")
    db.execute("""CREATE OR REPLACE TABLE transfer_event_candidates AS
        SELECT t.* FROM transfer_candidates_all t
        JOIN memberships m ON t.candidate_event_id=m.membership_id""")
    db.execute(f"""CREATE OR REPLACE TABLE league_player_stats_source AS
        SELECT * FROM read_csv({quote_sql_string(player_season_path)}, header=true, all_varchar=true)""")
    stat_source = quote_sql_string(player_season_record["source_path"])
    stat_sha = quote_sql_string(player_season_record["sha256"])
    db.execute(f"""CREATE OR REPLACE TABLE player_season_league_stats AS
        SELECT 'fotmob:player:' || player_id AS player_id,
               'fotmob:competition:' || league AS competition_id,
               season, team_ids AS provider_team_ids,
               positions AS provider_positions,
               TRY_CAST(minutes AS INTEGER) AS minutes,
               TRY_CAST(matches AS INTEGER) AS matches,
               TRY_CAST(goals AS DOUBLE) AS goals,
               TRY_CAST(goal_assist AS DOUBLE) AS assists,
               TRY_CAST(expected_goals AS DOUBLE) AS expected_goals,
               TRY_CAST(expected_assists AS DOUBLE) AS expected_assists,
               TRY_CAST(total_scoring_att AS DOUBLE) AS shots,
               TRY_CAST(accurate_pass AS DOUBLE) AS accurate_passes,
               TRY_CAST(total_tackle AS DOUBLE) AS tackles,
               TRY_CAST(interception AS DOUBLE) AS interceptions,
               TRY_CAST(saves AS DOUBLE) AS saves,
               TRY_CAST(rating AS DOUBLE) AS rating,
               {stat_source} AS source_path, {stat_sha} AS source_sha256,
               'retrospective_period_known_publication_unknown' AS knowledge_time_status
        FROM league_player_stats_source
        WHERE regexp_full_match(player_id, '[1-9][0-9]*')""")
    db.execute("""CREATE OR REPLACE TABLE player_season_club_stats AS
        SELECT player_id, 'fotmob:team:' || provider_team_ids AS team_id,
               competition_id, season, minutes, matches, goals, assists,
               expected_goals, expected_assists, shots, accurate_passes,
               tackles, interceptions, saves, rating, provider_positions,
               source_path, source_sha256, knowledge_time_status
        FROM player_season_league_stats
        WHERE regexp_full_match(provider_team_ids, '[1-9][0-9]*')""")
    db.execute("""CREATE OR REPLACE TABLE unallocated_season_stats AS
        SELECT * FROM player_season_league_stats
        WHERE NOT regexp_full_match(provider_team_ids, '[1-9][0-9]*')""")
    db.execute("""CREATE OR REPLACE TABLE player_season_rate_metrics AS
        SELECT player_id, competition_id, season, minutes,
               CASE WHEN minutes > 0 THEN 90.0 * goals / minutes END AS goals_per90,
               CASE WHEN minutes > 0 THEN 90.0 * assists / minutes END AS assists_per90,
               CASE WHEN minutes > 0 THEN 90.0 * expected_goals / minutes END AS expected_goals_per90,
               CASE WHEN minutes > 0 THEN 90.0 * expected_assists / minutes END AS expected_assists_per90,
               CASE WHEN minutes > 0 THEN 90.0 * shots / minutes END AS shots_per90,
               CASE WHEN minutes > 0 THEN 90.0 * accurate_passes / minutes END AS accurate_passes_per90,
               CASE WHEN minutes > 0 THEN 90.0 * tackles / minutes END AS tackles_per90,
               CASE WHEN minutes > 0 THEN 90.0 * interceptions / minutes END AS interceptions_per90,
               CASE WHEN minutes > 0 THEN 90.0 * saves / minutes END AS saves_per90,
               CASE WHEN minutes IS NULL THEN 'minutes_unknown'
                    WHEN minutes = 0 THEN 'zero_minutes'
                    WHEN minutes < 900 THEN 'under_900_minutes'
                    ELSE 'at_least_900_minutes' END AS sample_band,
               'unshrunk_descriptive_rate' AS rate_status,
               source_sha256
        FROM player_season_league_stats""")
