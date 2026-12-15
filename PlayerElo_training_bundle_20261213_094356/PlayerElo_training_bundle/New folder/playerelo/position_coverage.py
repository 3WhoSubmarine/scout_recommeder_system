"""Verified starting XIs, fixture denominators, and observed starter minutes."""

import json

import numpy as np
import pandas as pd


FIT_SHARE = 0.25
MIN_KNOWN_XIS = 3


def reported_minutes(value):
    if isinstance(value, (int, float)) and 0 <= value <= 130:
        return value
    return np.nan


def starter_minutes(player_stats):
    minutes = {}
    for key, row in (player_stats or {}).items():
        for section in row.get("stats") or []:
            for item in (section.get("stats") or {}).values():
                if item.get("key") == "minutes_played":
                    value = reported_minutes((item.get("stat") or {}).get("value"))
                    if pd.notna(value):
                        minutes[str(row.get("id") or key)] = value
    return minutes


def date_index(frame, key):
    return {k: rows.sort_values("date") for k, rows in frame.groupby(key)}


def between(rows, start, end):
    return rows.loc[rows.date.ge(start) & rows.date.lt(end)]


class Coverage:
    def __init__(self, fixtures, detailed, cache_dir, minutes_by_appearance):
        schedule = pd.concat([
            fixtures[["fotmob_match_id", "date", "season", "league", f"{side}_team_id"]]
            .rename(columns={"fotmob_match_id": "match", f"{side}_team_id": "team"})
            for side in ("home", "away")
        ], ignore_index=True)
        self.schedule = date_index(schedule, "team")
        self.empty_schedule = schedule.iloc[:0]
        keys = set(zip(schedule.match, schedule.team))
        seen = set(zip(detailed.match, detailed.team))
        # The detailed starting slots take precedence over membership-only exports.
        exports = []
        for path in sorted(cache_dir.rglob("*.jsonl")):
            with path.open(encoding="utf-8") as file:
                for line in file:
                    data = json.loads(line)
                    if data.get("status") != "ok":
                        continue
                    match = str(data["match_id"])
                    teams = {}
                    for row in data.get("players", []):
                        if row.get("squad_role") == "starter" and row.get("player_id") and row.get("team_id"):
                            teams.setdefault(str(row["team_id"]), set()).add(str(row["player_id"]))
                    for team, starters in teams.items():
                        key = (match, team)
                        if key not in keys or key in seen or len(starters) != 11:
                            continue
                        seen.add(key)
                        exports.extend({"match": match, "team": team, "player": player}
                                       for player in sorted(starters))
        cols = ["match", "team", "player", "minutes"]
        membership = pd.DataFrame(exports, columns=cols[:3])
        self.added_xis = membership[["match", "team"]].drop_duplicates()
        membership["minutes"] = np.nan
        starting = pd.concat([detailed[cols], membership], ignore_index=True)
        missing = starting.minutes.isna()
        starting.loc[missing, "minutes"] = [
            minutes_by_appearance.get((row.match, row.team, row.player), np.nan)
            for row in starting.loc[missing].itertuples()
        ]
        starting = starting.merge(schedule, on=["match", "team"], validate="many_to_one")
        self.minutes = starting[cols]
        self.starters = date_index(starting, "team")
        self.empty_starters = starting.iloc[:0]
        self.audit = {
            "finished_fixtures": int(schedule.match.nunique()),
            "detailed_lineup_fixtures": int(detailed.match.nunique()),
            "additional_membership_only_fixtures": int(self.added_xis.match.nunique()),
            "fixtures_with_any_verified_xi": int(starting.match.nunique()),
            "verified_starter_rows": len(starting),
            "verified_starter_rows_with_minutes": int(starting.minutes.notna().sum()),
            "minutes_from_player_page_backfill": int(starting.minutes.notna().sum() - detailed.minutes.notna().sum()),
        }

    def windows(self, team, start, end):
        schedule = between(self.schedule.get(team, self.empty_schedule), start, end)
        starters = between(self.starters.get(team, self.empty_starters), start, end)
        return schedule, starters


def team_evidence(schedule, starters, position_games):
    games = starters.match.nunique()
    return {
        "target_prior_xi_coverage": games / len(schedule) if len(schedule) else np.nan,
        "target_prior_position_coverage": len(position_games) / len(schedule) if len(schedule) else np.nan,
        "target_prior_xi_distinct_players": starters.player.nunique() if games else np.nan,
    }


def role_minutes(starters):
    if starters.empty:
        return {"target_position_minutes_depth": np.nan, "target_position_minutes_coverage": np.nan}
    totals = starters.dropna(subset=["minutes"]).groupby("player").minutes.sum()
    # Effective number of players used, weighted by their verified starter minutes.
    depth = totals.sum() ** 2 / totals.pow(2).sum() if totals.sum() > 0 else np.nan
    return {"target_position_minutes_depth": depth,
            "target_position_minutes_coverage": float(starters.minutes.notna().mean())}


def deployment_evidence(position_starts, unknown_position_starts, xis, fixtures, role_games, eligible):
    possible = position_starts + unknown_position_starts
    lower = position_starts / xis if xis else np.nan
    upper = possible / xis if xis else np.nan
    reason = ""
    label = None
    if not eligible:
        reason = "ineligible_position_family"
    elif xis < MIN_KNOWN_XIS:
        reason = "fewer_than_three_verified_xis"
    elif role_games < 2:
        reason = "fewer_than_two_verified_role_matches"
    elif lower >= FIT_SHARE:
        label = 1
    elif upper < FIT_SHARE:
        label = 0
    else:
        reason = "unknown_starting_positions_cross_threshold"
    return {"label": label, "unlabeled_reason": reason, "eligible_fixtures": fixtures,
            "verified_xis": xis, "unknown_position_starts": unknown_position_starts,
            "verified_start_share_lower": lower, "verified_start_share_upper": upper,
            "scheduled_start_share_lower": position_starts / fixtures if fixtures else np.nan,
            "scheduled_start_share_upper": (possible + fixtures - xis) / fixtures if fixtures else np.nan}
