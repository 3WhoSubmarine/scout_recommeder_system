"""
feature_engineering.py

Reads player_raw.json and player_summary.json and produces a flat feature
dictionary (and optionally a pandas DataFrame row) suitable for ML pipelines
or analysis.

Extracted feature groups:
  - Identity / bio
  - Current season (main league) stats
  - Recent-match form (configurable window)
  - Career aggregate stats
  - Per-season stats (long-format DataFrame)
  - Trophy counts
"""

import json
import math
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).parent


def _load(filename: str) -> dict:
    with open(BASE_DIR / filename, encoding="utf-8") as f:
        return json.load(f)


def _parse_utc(iso_str: str | None) -> datetime | None:
    if not iso_str:
        return None
    # Normalise to aware UTC datetime
    iso_str = iso_str.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(iso_str)
    except ValueError:
        return None
    # If naive (no tzinfo), assume UTC
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _safe_float(val) -> float | None:
    try:
        v = float(val)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def _safe_int(val) -> int | None:
    f = _safe_float(val)
    return None if f is None else int(f)


def _player_info_map(player_info: list) -> dict:
    """Turn the playerInformation list into a key→value dict."""
    result = {}
    for item in player_info:
        key = item.get("translationKey") or item.get("title", "").lower().replace(" ", "_")
        v = item.get("value", {})
        # Prefer numberValue, then dateValue, then fallback
        if "numberValue" in v and v["numberValue"] is not None:
            result[key] = v["numberValue"]
        elif "dateValue" in v and v["dateValue"] is not None:
            result[key] = v["dateValue"]
        elif "key" in v and v["key"] is not None:
            result[key] = v["key"]
        else:
            result[key] = v.get("fallback")
    return result


# ---------------------------------------------------------------------------
# Feature extraction from a single player data dict
# ---------------------------------------------------------------------------

def extract_features(data: dict, recent_n: int = 5) -> dict:
    """
    Parameters
    ----------
    data : dict
        The `data` sub-dict from player_raw.json  OR the top-level dict from
        player_summary.json (both have the same schema at this level).
    recent_n : int
        How many recent matches to use for form features.

    Returns
    -------
    dict of flat features.
    """
    feats: dict = {}
    now = datetime.now(tz=timezone.utc)

    # ------------------------------------------------------------------
    # 1. Identity / Bio
    # ------------------------------------------------------------------
    feats["player_id"] = data.get("id")
    feats["player_name"] = data.get("name")
    feats["is_coach"] = int(bool(data.get("isCoach", False)))
    feats["is_captain"] = int(bool(data.get("isCaptain", False)))
    feats["gender"] = data.get("gender")

    birth_dt = _parse_utc(
        (data.get("birthDate") or {}).get("utcTime")
    )
    feats["birth_year"] = birth_dt.year if birth_dt else None
    feats["age_years"] = (
        round((now - birth_dt).days / 365.25, 2) if birth_dt else None
    )

    contract_dt = _parse_utc(
        (data.get("contractEnd") or {}).get("utcTime")
    )
    feats["contract_end_year"] = contract_dt.year if contract_dt else None
    feats["contract_years_remaining"] = (
        round((contract_dt - now).days / 365.25, 2)
        if contract_dt
        else None
    )

    # Primary team
    primary = data.get("primaryTeam") or {}
    feats["team_id"] = primary.get("teamId")
    feats["team_name"] = primary.get("teamName")
    feats["on_loan"] = int(bool(primary.get("onLoan", False)))

    # ------------------------------------------------------------------
    # 2. Position
    # ------------------------------------------------------------------
    pos_desc = data.get("positionDescription") or {}
    primary_pos = pos_desc.get("primaryPosition") or {}
    feats["primary_position_label"] = primary_pos.get("label")
    feats["primary_position_key"] = primary_pos.get("key")

    positions = pos_desc.get("positions") or []
    feats["num_positions_played"] = len(positions)
    main_pos_entry = next((p for p in positions if p.get("isMainPosition")), None)
    feats["main_position_occurrences"] = (
        main_pos_entry.get("occurences") if main_pos_entry else None
    )

    # ------------------------------------------------------------------
    # 3. Physical / personal info  (playerInformation array)
    # ------------------------------------------------------------------
    info_map = _player_info_map(data.get("playerInformation") or [])
    feats["height_cm"] = _safe_float(info_map.get("height_sentencecase"))
    feats["shirt_number"] = _safe_int(info_map.get("shirt"))
    feats["preferred_foot"] = info_map.get("preferred_foot")
    feats["nationality"] = info_map.get("country_sentencecase")
    feats["market_value_eur"] = _safe_float(info_map.get("transfer_value"))

    # ------------------------------------------------------------------
    # 4. Current season / main league stats
    # ------------------------------------------------------------------
    main_league = data.get("mainLeague") or {}
    feats["main_league_id"] = main_league.get("leagueId")
    feats["main_league_name"] = main_league.get("leagueName")
    feats["main_league_season"] = main_league.get("season")

    stat_map = {
        s["localizedTitleId"]: s["value"]
        for s in (main_league.get("stats") or [])
        if "localizedTitleId" in s
    }
    feats["season_goals"] = _safe_int(stat_map.get("goals"))
    feats["season_assists"] = _safe_int(stat_map.get("assists"))
    feats["season_matches"] = _safe_int(stat_map.get("matches_uppercase"))
    feats["season_started"] = _safe_int(stat_map.get("started"))
    feats["season_minutes_played"] = _safe_int(stat_map.get("minutes_played"))
    feats["season_rating"] = _safe_float(stat_map.get("rating"))
    feats["season_yellow_cards"] = _safe_int(stat_map.get("yellow_cards"))
    feats["season_red_cards"] = _safe_int(stat_map.get("red_cards"))

    # Derived
    feats["season_goals_per_90"] = (
        round(feats["season_goals"] / feats["season_minutes_played"] * 90, 3)
        if feats["season_goals"] is not None
        and feats["season_minutes_played"]
        else None
    )
    feats["season_assists_per_90"] = (
        round(feats["season_assists"] / feats["season_minutes_played"] * 90, 3)
        if feats["season_assists"] is not None
        and feats["season_minutes_played"]
        else None
    )
    feats["season_goal_contributions_per_90"] = (
        round(
            (feats["season_goals"] + feats["season_assists"])
            / feats["season_minutes_played"]
            * 90,
            3,
        )
        if None not in (
            feats["season_goals"],
            feats["season_assists"],
            feats["season_minutes_played"],
        )
        and feats["season_minutes_played"]
        else None
    )
    feats["season_minutes_per_goal"] = (
        round(feats["season_minutes_played"] / feats["season_goals"], 1)
        if feats["season_goals"]
        else None
    )
    feats["season_start_rate"] = (
        round(feats["season_started"] / feats["season_matches"], 3)
        if feats["season_matches"]
        else None
    )

    # ------------------------------------------------------------------
    # 5. Recent-match form  (last recent_n played matches)
    # ------------------------------------------------------------------
    recent_matches = [
        m for m in (data.get("recentMatches") or []) if m.get("playedInMatch")
    ]
    recent_matches_sorted = sorted(
        recent_matches,
        key=lambda m: m.get("matchDate", {}).get("utcTime", ""),
        reverse=True,
    )
    form_matches = recent_matches_sorted[:recent_n]

    def _agg(matches: list, key: str, agg_fn=sum):
        vals = [m.get(key, 0) or 0 for m in matches]
        return agg_fn(vals) if vals else None

    n = len(form_matches)
    feats[f"form_{recent_n}m_count"] = n
    feats[f"form_{recent_n}m_goals"] = _agg(form_matches, "goals")
    feats[f"form_{recent_n}m_assists"] = _agg(form_matches, "assists")
    feats[f"form_{recent_n}m_yellow_cards"] = _agg(form_matches, "yellowCards")
    feats[f"form_{recent_n}m_red_cards"] = _agg(form_matches, "redCards")
    feats[f"form_{recent_n}m_minutes"] = _agg(form_matches, "minutesPlayed")
    feats[f"form_{recent_n}m_potm"] = _agg(
        form_matches, "playerOfTheMatch", agg_fn=lambda v: sum(int(bool(x)) for x in v)
    )

    ratings = [
        _safe_float(m.get("ratingProps", {}).get("rating"))
        for m in form_matches
        if _safe_float(m.get("ratingProps", {}).get("rating")) is not None
    ]
    feats[f"form_{recent_n}m_avg_rating"] = (
        round(sum(ratings) / len(ratings), 3) if ratings else None
    )
    feats[f"form_{recent_n}m_min_rating"] = min(ratings) if ratings else None
    feats[f"form_{recent_n}m_max_rating"] = max(ratings) if ratings else None

    # Win / draw / loss from player's team perspective
    wins = draws = losses = 0
    for m in form_matches:
        home = m.get("homeScore", 0) or 0
        away = m.get("awayScore", 0) or 0
        is_home = m.get("isHomeTeam", False)
        team_score = home if is_home else away
        opp_score = away if is_home else home
        if team_score > opp_score:
            wins += 1
        elif team_score == opp_score:
            draws += 1
        else:
            losses += 1
    feats[f"form_{recent_n}m_wins"] = wins
    feats[f"form_{recent_n}m_draws"] = draws
    feats[f"form_{recent_n}m_losses"] = losses
    feats[f"form_{recent_n}m_win_rate"] = (
        round(wins / n, 3) if n else None
    )

    # Goals per 90 in form window
    form_minutes = feats[f"form_{recent_n}m_minutes"] or 0
    feats[f"form_{recent_n}m_goals_per_90"] = (
        round(feats[f"form_{recent_n}m_goals"] / form_minutes * 90, 3)
        if form_minutes and feats[f"form_{recent_n}m_goals"] is not None
        else None
    )

    # ------------------------------------------------------------------
    # 6. Career aggregates  (senior team entries only)
    # ------------------------------------------------------------------
    career_history = data.get("careerHistory") or {}
    career_items = (career_history.get("careerItems") or {}).get("senior") or {}
    team_entries = career_items.get("teamEntries") or []
    season_entries = career_items.get("seasonEntries") or []

    total_apps = total_goals = total_assists = 0
    clubs_played = set()
    career_start = None

    for entry in team_entries:
        apps = _safe_int(entry.get("appearances")) or 0
        goals = _safe_int(entry.get("goals")) or 0
        assists = _safe_int(entry.get("assists")) or 0
        total_apps += apps
        total_goals += goals
        total_assists += assists
        if entry.get("team"):
            clubs_played.add(entry["team"])
        sd = _parse_utc(entry.get("startDate"))
        if sd and (career_start is None or sd < career_start):
            career_start = sd

    feats["career_total_appearances"] = total_apps
    feats["career_total_goals"] = total_goals
    feats["career_total_assists"] = total_assists
    feats["career_goal_contributions"] = total_goals + total_assists
    feats["career_goals_per_app"] = (
        round(total_goals / total_apps, 3) if total_apps else None
    )
    feats["career_assists_per_app"] = (
        round(total_assists / total_apps, 3) if total_apps else None
    )
    feats["num_clubs"] = len(clubs_played)
    feats["career_start_year"] = career_start.year if career_start else None
    feats["career_years"] = (
        round((now - career_start).days / 365.25, 1) if career_start else None
    )

    # Best single season (by goals) from seasonEntries
    if season_entries:
        best = max(
            season_entries,
            key=lambda s: (_safe_int(s.get("goals")) or 0),
        )
        feats["best_season_name"] = best.get("seasonName")
        feats["best_season_goals"] = _safe_int(best.get("goals"))
        feats["best_season_assists"] = _safe_int(best.get("assists"))
        feats["best_season_appearances"] = _safe_int(best.get("appearances"))
        feats["best_season_rating"] = _safe_float(
            (best.get("rating") or {}).get("rating")
        )
    else:
        for k in (
            "best_season_name",
            "best_season_goals",
            "best_season_assists",
            "best_season_appearances",
            "best_season_rating",
        ):
            feats[k] = None

    # ------------------------------------------------------------------
    # 7. Trophy counts
    # ------------------------------------------------------------------
    trophies = data.get("trophies") or {}
    player_trophies = trophies.get("playerTrophies") or []

    total_wins = total_runner_ups = 0
    unique_tournaments_won: set = set()

    for team_entry in player_trophies:
        for t in team_entry.get("tournaments") or []:
            w = len(t.get("seasonsWon") or [])
            r = len(t.get("seasonsRunnerUp") or [])
            total_wins += w
            total_runner_ups += r
            if w > 0:
                unique_tournaments_won.add(t.get("leagueName", ""))

    feats["trophy_wins_total"] = total_wins
    feats["trophy_runner_up_total"] = total_runner_ups
    feats["trophy_unique_tournaments_won"] = len(unique_tournaments_won)

    return feats


# ---------------------------------------------------------------------------
# Per-season long-format rows
# ---------------------------------------------------------------------------

def extract_season_rows(data: dict) -> list[dict]:
    """
    Returns one dict per (season, tournament) entry from careerHistory,
    useful for building a long-format DataFrame of season-level stats.
    """
    rows = []
    player_id = data.get("id")
    player_name = data.get("name")

    career_history = data.get("careerHistory") or {}
    career_items = (career_history.get("careerItems") or {}).get("senior") or {}
    season_entries = career_items.get("seasonEntries") or []

    for se in season_entries:
        base = {
            "player_id": player_id,
            "player_name": player_name,
            "season": se.get("seasonName"),
            "team_id": se.get("teamId"),
            "team": se.get("team"),
            "appearances": _safe_int(se.get("appearances")),
            "goals": _safe_int(se.get("goals")),
            "assists": _safe_int(se.get("assists")),
            "rating": _safe_float((se.get("rating") or {}).get("rating")),
            "league_id": None,
            "league_name": "All competitions",
            "is_friendly": False,
        }
        rows.append(base)

        for ts in se.get("tournamentStats") or []:
            row = {
                "player_id": player_id,
                "player_name": player_name,
                "season": ts.get("seasonName"),
                "team_id": se.get("teamId"),
                "team": se.get("team"),
                "appearances": _safe_int(ts.get("appearances")),
                "goals": _safe_int(ts.get("goals")),
                "assists": _safe_int(ts.get("assists")),
                "rating": _safe_float((ts.get("rating") or {}).get("rating")),
                "league_id": ts.get("leagueId"),
                "league_name": ts.get("leagueName"),
                "is_friendly": bool(ts.get("isFriendly")),
            }
            rows.append(row)

    return rows


# ---------------------------------------------------------------------------
# Recent-match long-format rows
# ---------------------------------------------------------------------------

def extract_match_rows(data: dict) -> list[dict]:
    """Returns one dict per entry in recentMatches."""
    rows = []
    player_id = data.get("id")
    player_name = data.get("name")

    for m in data.get("recentMatches") or []:
        row = {
            "player_id": player_id,
            "player_name": player_name,
            "match_id": m.get("id"),
            "match_date": (m.get("matchDate") or {}).get("utcTime"),
            "team_id": m.get("teamId"),
            "team_name": m.get("teamName"),
            "opponent_id": m.get("opponentTeamId"),
            "opponent_name": m.get("opponentTeamName"),
            "is_home": m.get("isHomeTeam"),
            "league_id": m.get("leagueId"),
            "league_name": m.get("leagueName"),
            "stage": m.get("stage"),
            "home_score": m.get("homeScore"),
            "away_score": m.get("awayScore"),
            "minutes_played": m.get("minutesPlayed"),
            "goals": m.get("goals"),
            "assists": m.get("assists"),
            "yellow_cards": m.get("yellowCards"),
            "red_cards": m.get("redCards"),
            "rating": _safe_float((m.get("ratingProps") or {}).get("rating")),
            "is_top_rating": (m.get("ratingProps") or {}).get("isTopRating"),
            "player_of_the_match": m.get("playerOfTheMatch"),
            "on_bench": m.get("onBench"),
            "played_in_match": m.get("playedInMatch"),
        }
        rows.append(row)

    return rows


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def engineer(
    raw_file: str = "player_raw.json",
    summary_file: str = "player_summary.json",
    recent_n: int = 5,
) -> dict:
    """
    Load both JSON files, merge features (raw takes precedence), and return
    a dict with keys:
        'features'      – flat feature dict
        'season_rows'   – list of per-season dicts
        'match_rows'    – list of per-match dicts
    """
    raw = _load(raw_file)
    summary = _load(summary_file)

    # player_raw has the data nested under props.pageProps.data
    raw_data = raw.get("props", {}).get("pageProps", {}).get("data", raw)
    # player_summary may be the flat dict already
    summary_data = summary if "id" in summary else summary.get("props", {}).get("pageProps", {}).get("data", summary)

    # Merge: raw_data is the primary source; supplement with summary_data fields
    # that are absent from raw_data (e.g., careerHistory lives in summary)
    merged = {**summary_data, **raw_data}

    features = extract_features(merged, recent_n=recent_n)
    season_rows = extract_season_rows(merged)
    match_rows = extract_match_rows(merged)

    return {
        "features": features,
        "season_rows": season_rows,
        "match_rows": match_rows,
    }


# ---------------------------------------------------------------------------
# Optional: convert to pandas DataFrames
# ---------------------------------------------------------------------------

def to_dataframes(result: dict):
    """
    Converts the output of engineer() to pandas DataFrames.
    Returns (features_df, season_df, match_df).
    Requires pandas to be installed.
    """
    import pandas as pd

    features_df = pd.DataFrame([result["features"]])
    season_df = pd.DataFrame(result["season_rows"])
    match_df = pd.DataFrame(result["match_rows"])

    # Type coercions
    for df in (season_df, match_df):
        for col in df.select_dtypes(include="object").columns:
            pass  # keep as-is; caller can cast as needed

    if "match_date" in match_df.columns:
        match_df["match_date"] = pd.to_datetime(match_df["match_date"], utc=True, errors="coerce")

    return features_df, season_df, match_df


# ---------------------------------------------------------------------------
# CLI usage
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import pprint

    result = engineer()

    print("=" * 60)
    print("FLAT FEATURES")
    print("=" * 60)
    pprint.pprint(result["features"], sort_dicts=False)

    print(f"\nSEASON ROWS  ({len(result['season_rows'])} rows)")
    for row in result["season_rows"][:3]:
        pprint.pprint(row)

    print(f"\nMATCH ROWS  ({len(result['match_rows'])} rows)")
    for row in result["match_rows"][:3]:
        pprint.pprint(row)

    # Pandas demo (only if available)
    try:
        features_df, season_df, match_df = to_dataframes(result)
        print("\nfeatures_df shape:", features_df.shape)
        print("season_df shape  :", season_df.shape)
        print("match_df shape   :", match_df.shape)
    except ImportError:
        print("\n(pandas not installed – skipping DataFrame output)")
