"""Build historical position labels and point-in-time features from local data."""

import argparse
import gzip
import json
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from position_coverage import Coverage, deployment_evidence, reported_minutes, role_minutes, starter_minutes, team_evidence


ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "PlayerElo_data" / "derived"
OUTPUT = DERIVED / "positions"
COVERAGE_OUTPUT = DERIVED / "positions_coverage"
POSITIONS = ("GK", "RB", "CB", "LB", "WB", "DM", "CM", "AM", "RW", "LW", "ST")
LEAGUES = {47: "premier_league", 53: "bundesliga", 54: "laliga", 55: "serie_a", 87: "ligue_1"}
TEAM_STATS = {"possession": "BallPossesion", "xg": "expected_goals",
              "shots": "total_shots", "box_touches": "touches_opp_box",
              "passes": "accurate_passes", "fouls": "fouls"}
SEASON_STATS = ("minutes", "starts_share", "rating", "npxg_xa_p90", "tackles_p90",
                "interceptions_p90", "aerials_won_p90", "chances_created_p90",
                "line_breaking_passes_p90", "dribbles_succeeded_p90", "save_percentage")
HORIZON = pd.Timedelta(days=240)
FIRST_TRAIN_DATE = pd.Timestamp("2021-07-01")
# The cache starts in August 2021. Reserve the opening months for the first
# squad-gap benchmark and feature history, then label only later matches.
FIRST_GAP_DECISION = pd.Timestamp("2021-11-01")


def position_code(code, formation, counts):
    if code == 11:
        return "GK"
    line, lateral = divmod(code, 10)
    back_three = formation.startswith(("3-", "5-"))
    flank = "R" if lateral < 5 else "L"
    wide = lateral in (1, 2, 8, 9)
    if line in (3, 4):
        return ("WB" if back_three else flank + "B") if wide else "CB"
    if line in (5, 6):
        return "WB" if back_three and wide else "DM"
    if line == 7:
        return ("WB" if back_three else flank + "W") if wide else "CM"
    if line == 8:
        return flank + "W" if lateral in (1, 2, 3, 7, 8, 9) else "AM"
    if line == 9:
        return "AM"
    if line in (10, 11):
        return flank + "W" if counts[line] >= 3 and lateral in (1, 2, 3, 7, 8, 9) else "ST"
    return None


def load_matches(fixtures):
    sides, lineups = [], []
    by_match = fixtures.set_index("fotmob_match_id")
    for path in sorted((ROOT / "fotmob_data" / "raw" / "matches").rglob("*.json.gz")):
        if path.name.split(".")[0] not in by_match.index:
            continue
        fixture = by_match.loc[path.name.split(".")[0]]
        with gzip.open(path, "rt", encoding="utf-8") as file:
            match = json.load(file)["page_props"]
        general, content = match["general"], match["content"]
        if general.get("leagueId") not in LEAGUES or not general.get("finished"):
            continue
        lineup = content.get("lineup") or {}
        if any(len((lineup.get(side) or {}).get("starters") or []) != 11
               for side in ("homeTeam", "awayTeam")):
            continue
        minutes = starter_minutes(content.get("playerStats"))
        periods = ((content.get("stats") or {}).get("Periods") or {})
        sections = (periods.get("All") or {}).get("stats") or []
        stats = {item["key"]: item["rawStats"] for section in sections
                 for item in section.get("stats", []) if item.get("rawStats") and item.get("key")}
        for index, side in enumerate(("homeTeam", "awayTeam")):
            team = lineup[side]
            meta = {"match": str(general["matchId"]), "team": str(team["id"]),
                    "date": fixture.date, "season": fixture.season, "league": fixture.league}
            formation = team.get("formation") or ""
            starters = team["starters"]
            codes = [int(p.get("positionId") or 0) for p in starters]
            counts = Counter(code // 10 for code in codes)
            roles = [position_code(code, formation, counts) for code in codes]
            if None in roles or not formation or roles.count("GK") != 1:
                continue
            features = {}
            for name, key in TEAM_STATS.items():
                values = stats.get(key) or [None, None]
                value = values[index] if len(values) == 2 else None
                features[name] = value.get("value") if isinstance(value, dict) else None
            sides.append({**meta, "coach": str((team.get("coach") or {}).get("id") or ""),
                          "formation": formation, **features})
            for player, role in zip(starters, roles):
                rating = (player.get("performance") or {}).get("rating")
                lineups.append({**meta, "player": str(player["id"]), "position": role,
                                "rating": rating, "minutes": minutes.get(str(player["id"]), np.nan)})
    sides, lineups = pd.DataFrame(sides), pd.DataFrame(lineups)
    for frame, columns in [(sides, TEAM_STATS), (lineups, ("rating",))]:
        for col in columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    lineups["rating"] = lineups["rating"].where(lineups["rating"].between(1, 10))
    return sides, lineups


def grouped(frame, key):
    return {k: rows.sort_values("date") for k, rows in frame.groupby(key)}


def window(rows, start, end):
    return rows.loc[(rows.date >= start) & (rows.date < end)]


def average(rows, column):
    return rows[column].mean()


def get_coach_elo():
    links = pd.read_csv(DERIVED / "big5_coach_club_season_features.csv", dtype=str)
    links = links.dropna(subset=["fotmob_coach_id", "playerelo_coach_id"])
    links = links.groupby("fotmob_coach_id").playerelo_coach_id.unique()
    points = pd.read_csv(DERIVED / "big5_coach_elo_history.csv", parse_dates=["date"])
    points = points.dropna(subset=["elo"]).sort_values("date")
    history = {coach: (list(rows.date), list(rows.elo)) for coach, rows in points.groupby("coach_id")}
    return {key: history[ids[0]] for key, ids in links.items() if len(ids) == 1 and ids[0] in history}


class History:
    def __init__(self, sides, lineups, season_stats, coach_elo):
        self.sides = grouped(sides, "team")
        self.lineups = grouped(lineups, "team")
        self.players = grouped(lineups, "player")
        self.season_stats = grouped(season_stats, "player_id")
        self.coach_elo = coach_elo
        self.empty_sides = sides.iloc[:0]
        self.empty_lineups = lineups.iloc[:0]
        self.empty_stats = season_stats.iloc[:0]

    def team(self, team, start, end, exclude=None):
        games = window(self.sides.get(team, self.empty_sides), start, end)
        players = window(self.lineups.get(team, self.empty_lineups), start, end)
        if exclude:
            players = players.loc[players.player.ne(exclude)]
        return games, players

    def team_features(self, games, cutoff, prefix):
        coach = games.coach.iloc[-1] if len(games) else ""
        # Use the latest observed spell, rather than combining a coach's separate spells.
        same_spell = games.coach.eq(coach).iloc[::-1].cummin()
        coached = games.loc[same_spell] if coach else games.iloc[:0]
        dates, values = self.coach_elo.get(coach, ([], []))
        index = bisect_left(dates, cutoff) - 1
        formations = coached.formation.mode()
        return {
            f"{prefix}_matches": len(games),
            f"{prefix}_coach_matches": len(coached) if coach else np.nan,
            f"{prefix}_coach_formation": formations.iloc[0] if len(formations) else None,
            f"{prefix}_coach_elo": values[index] if index >= 0 else np.nan,
            **{f"{prefix}_{name}": average(games, name) for name in TEAM_STATS},
            **{f"{prefix}_coach_{name}": average(coached, name) for name in TEAM_STATS},
        }

    def player_features(self, player, start, cutoff):
        matches = window(self.players.get(player, self.empty_lineups), start, cutoff)
        season = window(self.season_stats.get(player, self.empty_stats),
                        cutoff - pd.Timedelta(days=550), cutoff)
        row = season.iloc[-1] if len(season) else {}
        positions = matches.position.mode()
        return ({
            "player_prior_starts": len(matches), "player_prior_rating": average(matches, "rating"),
            "player_prior_role": positions.iloc[0] if len(positions) else None,
            **{f"player_season_{key}": row.get(key, np.nan) for key in SEASON_STATS},
        }, matches, row)


def position_features(games, players, position):
    relevant = players.loc[players.position.eq(position)]
    totals = relevant.player.value_counts()
    return {
        "target_position_match_share": relevant.match.nunique() / len(games) if len(games) else np.nan,
        "target_position_distinct_starters": len(totals) if len(games) else np.nan,
        "target_position_lead_share": totals.iloc[0] / len(relevant) if len(relevant) else np.nan,
        "target_position_rating": average(relevant, "rating"),
    }


def career_date(value):
    if isinstance(value, int):
        return pd.to_datetime(value, unit="ms").normalize()
    return pd.Timestamp(value[:10]) if value else pd.NaT


def read_moves(first_date, minutes_by_appearance=None):
    for path in sorted((ROOT / "FotMob_Big5_2021_2027" / "players").glob("*.json")):
        with path.open(encoding="utf-8") as file:
            payload = json.load(file)
        player = payload.get("player_page_data") or {}
        if minutes_by_appearance is not None and payload.get("player_id"):
            appearances = (player.get("initialMatchesPage") or {}).get("matches") or player.get("recentMatches") or []
            for appearance in appearances:
                value = reported_minutes(appearance.get("minutesPlayed"))
                if pd.notna(value) and appearance.get("id") and appearance.get("teamId"):
                    key = (str(appearance["id"]), str(appearance["teamId"]), str(payload["player_id"]))
                    minutes_by_appearance[key] = value
        career = (player.get("careerHistory") or {}).get("careerItems") or {}
        entries = (career.get("senior") or {}).get("teamEntries") or []
        entries = [(career_date(row.get("startDate")), row) for row in entries if row.get("teamId")]
        entries = sorted((pair for pair in entries if pd.notna(pair[0])), key=lambda pair: pair[0])
        for (origin_start, origin), (start, dest) in zip(entries, entries[1:]):
            if (start < first_date or origin_start >= start
                    or origin.get("hasUncertainData") or dest.get("hasUncertainData")
                    or origin["teamId"] == dest["teamId"] or not origin.get("endDate")):
                continue
            previous_end = career_date(origin["endDate"])
            if abs((start - previous_end).days) > 31:
                continue
            end = career_date(dest["endDate"]) if dest.get("endDate") else start + HORIZON
            if end > start:
                yield str(payload["player_id"]), str(origin["teamId"]), str(dest["teamId"]), start, end


def transfer_rows(history, leagues, final_day, audit, coverage, moves, evidence=None):
    seen = set()
    for player, source, target, cutoff, stint_end in moves:
        season = season_at(cutoff)
        season_end = pd.Timestamp(f"{season[-4:]}-07-01")
        label_end = min(cutoff + HORIZON, season_end)
        source_league = leagues.get((source, season)) or leagues.get((source, season_at(cutoff - pd.DateOffset(years=1))))
        target_league = leagues.get((target, season))
        if not source_league or not target_league or label_end > final_day:
            continue
        key = (player, target, cutoff)
        if key in seen:
            continue
        seen.add(key)
        audit["transfer_events_in_scope"] += 1
        window_name = "second_half" if cutoff.month <= 6 else "first_half"
        cohort = coverage[(season, target_league, window_name)]
        cohort["in_scope"] += 1
        observed_end = min(label_end, stint_end)
        future_games, future_players = history.team(target, cutoff, observed_end)
        if len(future_games) < 3:
            audit["transfer_events_insufficient_sampled_matches"] += 1
            if evidence is None:
                continue
        else:
            cohort["with_three_sampled_matches"] += 1
        if evidence is not None:
            future_schedule, future_xis = evidence.windows(target, cutoff, observed_end)
            xi_count = future_xis.match.nunique()
            if xi_count < 3:
                continue
            unknown_starts = future_xis.loc[future_xis.player.eq(player)
                                          & ~future_xis.match.isin(future_games.match), "match"].nunique()
            cohort["with_three_verified_xis"] += 1
        start = cutoff - pd.Timedelta(days=365)
        source_games, _ = history.team(source, start, cutoff)
        target_games, target_players = history.team(target, start, cutoff, exclude=player)
        features, starts, season_stats = history.player_features(player, start, cutoff)
        is_keeper = ("GK" in set(starts.position) if len(starts)
                     else season_stats.get("is_gk"))
        outcome = future_players.loc[future_players.player.eq(player)]
        base = {"event_id": f"{player}/{target}/{cutoff.date()}", "player_id": player,
                "source_id": source, "target_id": target, "decision_date": cutoff,
                "label_end": label_end, "cohort": season, "transfer_half": window_name,
                "source_league": source_league,
                "target_league": target_league, "observed_future_matches": len(future_games),
                **features, **history.team_features(source_games, cutoff, "source"),
                **history.team_features(target_games, cutoff, "target")}
        if evidence is not None:
            prior_schedule, prior_xis = evidence.windows(target, start, cutoff)
            base.update(team_evidence(prior_schedule, prior_xis.loc[prior_xis.player.ne(player)], target_games))
        for position in POSITIONS:
            eligible = pd.isna(is_keeper) or bool(is_keeper) == (position == "GK")
            available = future_players.loc[future_players.position.eq(position), "match"].nunique()
            hits = int(outcome.position.eq(position).sum())
            reason = ("ineligible_position_family" if not eligible else
                      "fewer_than_two_sampled_role_matches" if available < 2 else "")
            row = {**base, "position": position, "observed_role_matches": available,
                   "observed_role_starts": hits, "unlabeled_reason": reason,
                   "label": int(hits >= 2) if not reason else None,
                   **position_features(target_games, target_players, position),
                   "player_prior_position_starts": int(starts.position.eq(position).sum())}
            if evidence is not None:
                actual_minutes = outcome.loc[outcome.position.eq(position), "minutes"]
                row.update(deployment_evidence(hits, unknown_starts, xi_count, len(future_schedule),
                                               available, eligible))
                row.update(role_minutes(target_players.loc[target_players.position.eq(position)]))
                row.update({
                    "observed_role_starter_minutes": actual_minutes.sum(min_count=1),
                    "observed_role_starts_with_minutes": int(actual_minutes.notna().sum()),
                    "player_prior_position_minutes": starts.loc[starts.position.eq(position), "minutes"].sum(min_count=1),
                    "player_prior_role_share": row["player_prior_position_starts"] / len(starts)
                    if len(starts) else np.nan,
                })
            yield row


def season_at(date):
    start = date.year - int(date.month < 7)
    return f"{start}-{start + 1}"


def gap_rows(history, lineups, leagues, final_day, evidence=None):
    match_ratings = (lineups.groupby(["team", "date", "match", "position", "league"], as_index=False)
                     .rating.agg(rating="mean", rated="count", starters="size"))
    match_ratings = match_ratings.loc[match_ratings.rated.eq(match_ratings.starters)]
    rated_by_club = grouped(match_ratings, "team")
    for season in sorted({season for _, season in leagues}):
        season_start = pd.Timestamp(f"{season[:4]}-07-01")
        label_end = season_start + pd.DateOffset(years=1)
        if season_start < FIRST_TRAIN_DATE or label_end > final_day:
            continue
        cutoff = FIRST_GAP_DECISION if season_start == FIRST_TRAIN_DATE else season_start
        reference = window(match_ratings, cutoff - pd.Timedelta(days=730), cutoff)
        league_groups = reference.groupby(["league", "position"]).rating
        quartiles = league_groups.quantile(0.25).where(league_groups.size().ge(20))
        position_groups = reference.groupby("position").rating
        pooled = position_groups.quantile(0.25).where(position_groups.size().ge(20))
        for (team, team_season), league in sorted(leagues.items()):
            if team_season != season:
                continue
            games, players = history.team(team, cutoff - pd.Timedelta(days=365), cutoff)
            all_ratings = rated_by_club.get(team, match_ratings.iloc[:0])
            future = window(all_ratings, cutoff, label_end)
            base = {"event_id": f"{team}/{season}", "target_id": team, "decision_date": cutoff,
                    "label_end": label_end, "cohort": season, "target_league": league,
                    **history.team_features(games, cutoff, "target")}
            if evidence is not None:
                prior_start = cutoff - pd.Timedelta(days=365)
                prior_schedule, prior_xis = evidence.windows(team, prior_start, cutoff)
                next_schedule, next_xis = evidence.windows(team, cutoff, label_end)
                next_games, next_starters = history.team(team, cutoff, label_end)
                previous = window(all_ratings, prior_start, cutoff)
                base.update(team_evidence(prior_schedule, prior_xis, games))
                base.update(eligible_fixtures=len(next_schedule), verified_xis=next_xis.match.nunique(),
                            position_verified_fixtures=len(next_games))
            for position in POSITIONS:
                threshold = quartiles.get((league, position), np.nan)
                if pd.isna(threshold):
                    threshold = pooled.get(position, np.nan)
                ratings = future.loc[future.position.eq(position), "rating"]
                weak = int(ratings.lt(threshold).sum())
                reason = ("fewer_than_three_rated_role_matches" if len(ratings) < 3 else
                          "no_preseason_rating_benchmark" if pd.isna(threshold) else "")
                row = {**base, "position": position, "observed_role_matches": len(ratings),
                       "observed_weak_matches": weak, "rating_benchmark": threshold,
                       "unlabeled_reason": reason,
                       "label": int(weak / len(ratings) >= 2 / 3) if not reason else None,
                       **position_features(games, players, position)}
                if evidence is not None:
                    old = previous.loc[previous.position.eq(position), "rating"]
                    active = next_starters.loc[next_starters.position.eq(position), "match"].nunique()
                    row.update(role_minutes(players.loc[players.position.eq(position)]))
                    row.update({
                        "prior_position_weak_match_rate": old.lt(threshold).mean()
                        if len(old) and pd.notna(threshold) else np.nan,
                        "prior_position_rated_matches": len(old),
                        "observed_role_use_matches": active,
                        "observed_role_use_share": active / len(next_games) if len(next_games) else np.nan,
                    })
                yield row


def build(output, coverage_aware=False):
    fixtures = pd.read_csv(ROOT / "fotmob_data" / "processed" / "fixtures.csv",
                           dtype={"fotmob_match_id": str, "home_team_id": str, "away_team_id": str})
    fixtures["date"] = pd.to_datetime(fixtures.utc_time.str[:10])
    complete_schedules = (fixtures.finished | fixtures.cancelled).groupby(fixtures.season).all()
    fixtures = fixtures.loc[fixtures.finished & ~fixtures.cancelled & fixtures.date.notna()]
    fixtures = fixtures.drop_duplicates("fotmob_match_id")
    leagues = {(team, row.season): row.league for row in fixtures.itertuples()
               for team in (row.home_team_id, row.away_team_id)}
    league_end = fixtures.groupby(["league", "season"]).date.max()
    season = pd.read_csv(ROOT.parent / "Players_database" / "processed" / "player_season.csv",
                         dtype={"player_id": str},
                         usecols=["player_id", "season", "season_complete", "league", "is_gk", *SEASON_STATS])
    completed = set(season.loc[season.season_complete, "season"]) & set(complete_schedules[complete_schedules].index)
    final_day = pd.Timestamp(f"{max(completed)[-4:]}-07-01")
    season = (season.loc[season.season_complete & season.season.isin(completed)]
              .merge(league_end.rename("date").reset_index(), on=["season", "league"]))
    season = (season.sort_values(["date", "minutes"], ascending=[True, False], na_position="last")
              .drop_duplicates(["player_id", "date"]))
    sides, lineups = load_matches(fixtures)
    minutes = {} if coverage_aware else None
    moves = read_moves(FIRST_TRAIN_DATE, minutes)
    evidence = None
    if coverage_aware:
        moves = list(moves)
        evidence = Coverage(fixtures, lineups, ROOT / "FotMob_Big5_2021_2027" / "_meta" / "lineup_ids", minutes)
        lineups = lineups.drop(columns="minutes").merge(evidence.minutes, on=["match", "team", "player"],
                                                       validate="one_to_one")
    history = History(sides, lineups, season, get_coach_elo())
    audit = Counter(sampled_matches=sides.match.nunique(), sampled_starting_slots=len(lineups))
    coverage = defaultdict(Counter)
    datasets = {"transfer_fit": pd.DataFrame(transfer_rows(history, leagues, final_day, audit, coverage, moves, evidence)),
                "squad_gap": pd.DataFrame(gap_rows(history, lineups, leagues, final_day, evidence))}
    output.mkdir(parents=True, exist_ok=True)
    for task, frame in datasets.items():
        if frame.empty or frame.duplicated(["event_id", "position"]).any():
            raise ValueError(f"{task}: missing dataset or duplicate event/position rows")
        frame.to_csv(output / f"{task}.csv", index=False)
    print(json.dumps(dict(audit), indent=2))
    details = {**audit, "lineup_coverage": evidence.audit if evidence else None,
               "transfer_coverage_by_cohort_and_destination": [
        {"cohort": cohort, "destination_league": league, "transfer_half": half,
         "in_scope": counts["in_scope"], "with_three_sampled_matches": counts["with_three_sampled_matches"],
         **({"with_three_verified_xis": counts["with_three_verified_xis"]} if evidence else {})}
        for (cohort, league, half), counts in sorted(coverage.items())
    ]}
    (output / "ingestion_audit.json").write_text(json.dumps(details, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--coverage-aware", action="store_true")
    args = parser.parse_args()
    build(args.output or (COVERAGE_OUTPUT if args.coverage_aware else OUTPUT), args.coverage_aware)
