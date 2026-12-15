"""
extract_transfers.py

Extracts transfer records and per-season performance feature vectors
from the Players_database JSON files.

Outputs (written to ./transfer_data/):
  transfers.csv          One row per transfer event (player, from_club, to_club, season context)
  player_seasons.csv     One row per (player × season × league) with all performance features
  transfer_labels.csv    Joins transfers with before/after performance — the ML training table

A "transfer" is detected when a player's club differs between consecutive
seasons OR when a player appears for two different clubs within the same season.

Performance features extracted from statsSection (all per-90 unless noted):
  goals, xg, npxg, shots, shots_on_target, xgot
  assists, xA, chances_created, big_chances_created, crosses_acc
  successful_passes, pass_accuracy, line_breaking_passes
  dribbles, dribble_pct, touches, touches_opp_box, dispossessed
  tackles, interceptions, defensive_actions, clearances, aerials_won, aerials_pct
  recoveries, fouls, fouls_won, dribbled_past, blocked_shots
  yellow_cards, red_cards
  avg_rating (from topStatCard), minutes_played, matches, start_rate
  percentile_rank (avg across all stats — a single "position-relative quality" number)
"""

import json
import csv
from pathlib import Path
from collections import defaultdict

DB_DIR  = Path("Players_database")
OUT_DIR = Path("transfer_data")
OUT_DIR.mkdir(exist_ok=True)

ALLOWED_SEASONS = {
    "2021/2022", "2022/2023", "2023/2024",
    "2024/2025", "2025/2026", "2026/2027"
}
SEASON_ORDER = [
    "2021/2022", "2022/2023", "2023/2024",
    "2024/2025", "2025/2026", "2026/2027"
]


# ── Stats we extract from statsSection ────────────────────────────────────

# Maps localizedTitleId → output column name
# We take per90 for counting stats, raw value for ratio/percentage stats
STAT_MAP = {
    # Shooting
    "goals":                       ("goals_p90",          "per90"),
    "expected_goals":              ("xg_p90",             "per90"),
    "non_penalty_xg":              ("npxg_p90",           "per90"),
    "expected_goals_on_target":    ("xgot_p90",           "per90"),
    "shots":                       ("shots_p90",          "per90"),
    "ShotsOnTarget":               ("shots_on_target_p90","per90"),
    "headed_shots":                ("headed_shots_p90",   "per90"),
    "goals_subtitle":              ("penalty_goals_p90",  "per90"),
    # Passing / Creating
    "assists":                     ("assists_p90",        "per90"),
    "expected_assists":            ("xa_p90",             "per90"),
    "chances_created":             ("chances_created_p90","per90"),
    "big_chance_created_team_title":("big_chances_p90",  "per90"),
    "successful_passes":           ("passes_p90",         "per90"),
    "successful_passes_accuracy":  ("pass_acc",           "value"),
    "long_balls_accurate":         ("long_balls_p90",     "per90"),
    "long_ball_succeeeded_accuracy":("long_ball_acc",     "value"),
    "line_breaking_passes":        ("progressive_passes_p90","per90"),
    "crosses_succeeeded":          ("crosses_p90",        "per90"),
    "crosses_succeeeded_accuracy": ("cross_acc",          "value"),
    # Possession
    "dribbles_succeeded":          ("dribbles_p90",       "per90"),
    "won_contest_subtitle":        ("dribble_pct",        "value"),
    "touches":                     ("touches_p90",        "per90"),
    "touches_opp_box":             ("touches_opp_box_p90","per90"),
    "dispossessed":                ("dispossessed_p90",   "per90"),
    "fouls_won":                   ("fouls_won_p90",      "per90"),
    # Defending
    "defensive_actions":           ("def_actions_p90",   "per90"),
    "matchstats.headers.tackles":  ("tackles_p90",       "per90"),
    "interceptions":               ("interceptions_p90", "per90"),
    "blocked_shots":               ("blocked_shots_p90", "per90"),
    "clearances":                  ("clearances_p90",    "per90"),
    "aerials_won":                 ("aerials_p90",       "per90"),
    "aerials_won_percent":         ("aerial_pct",        "value"),
    "duel_won":                    ("duels_won_p90",     "per90"),
    "duel_won_percent":            ("duel_pct",          "value"),
    "recoveries":                  ("recoveries_p90",    "per90"),
    "dribbled_past":               ("dribbled_past_p90", "per90"),
    "fouls":                       ("fouls_p90",         "per90"),
    "poss_won_att_3rd_team_title": ("poss_won_att3_p90", "per90"),
    # Discipline
    "yellow_cards":                ("yellow_cards_p90",  "per90"),
    "red_cards":                   ("red_cards_p90",     "per90"),
}

ALL_FEAT_COLS = [v[0] for v in STAT_MAP.values()]

# ── Position-specific stat subsets for percentile averaging ───────────────
# FotMob percentiles are already within-position, but we only average the
# stats that are meaningful for each role.  Stats that are irrelevant for a
# position (e.g. goals for a CB, clearances for a ST) are excluded so they
# don't dilute the signal.

POS_STATS = {
    "Goalkeeper": {
        "saves", "save_percentage", "goals_conceded", "goals_prevented",
        "clean_sheet_team_title", "error_led_to_goal",
        "successful_passes", "successful_passes_accuracy",
        "long_balls_accurate", "keeper_high_claim", "keeper_sweeper",
    },
    "Defender": {
        "clean_sheet_team_title", "goals_conceded_while_on_pitch",
        "defensive_actions", "matchstats.headers.tackles", "interceptions",
        "clearances", "blocked_shots", "aerials_won", "aerials_won_percent",
        "duel_won", "duel_won_percent", "recoveries", "dribbled_past",
        "successful_passes", "successful_passes_accuracy",
        "long_balls_accurate", "fouls", "poss_won_att_3rd_team_title",
    },
    "Midfielder": {
        "assists", "expected_assists", "chances_created",
        "successful_passes", "successful_passes_accuracy",
        "line_breaking_passes", "long_balls_accurate",
        "dribbles_succeeded", "won_contest_subtitle",
        "touches", "dispossessed", "fouls_won",
        "defensive_actions", "matchstats.headers.tackles", "interceptions",
        "recoveries", "duel_won", "duel_won_percent",
        "goals", "expected_goals",
    },
    "Attacker": {
        "goals", "expected_goals", "non_penalty_xg", "expected_goals_on_target",
        "shots", "ShotsOnTarget", "big_chance_created_team_title",
        "assists", "expected_assists", "chances_created",
        "dribbles_succeeded", "won_contest_subtitle",
        "touches_opp_box", "dispossessed", "fouls_won",
        "crosses_succeeeded",
    },
}

def detect_position(stats: dict) -> str:
    """
    Infer broad position from which stat groups appear in statsSection.
    Returns one of: Goalkeeper, Defender, Midfielder, Attacker, Unknown.
    """
    ss     = stats.get("statsSection") or {}
    groups = {g.get("title", "") for g in ss.get("items", [])}
    lids   = set()
    for g in ss.get("items", []):
        for item in g.get("items", []):
            lids.add(item.get("localizedTitleId", ""))

    if "saves" in lids or "save_percentage" in lids:
        return "Goalkeeper"

    # Heuristic: attackers have high shots/goals counts, defenders have high
    # clearances. We use the presence/absence of key stat keys.
    has_clearances  = "clearances"       in lids
    has_goals       = "goals"            in lids
    has_shots       = "shots"            in lids
    has_xg          = "expected_goals"   in lids
    has_touches_box = "touches_opp_box"  in lids

    if not has_goals:
        return "Unknown"

    # Use percentile rank of clearances vs touches_opp_box as a rough splitter.
    # Can't do that without values — use stat presence as proxy.
    # Fallback: return Outfield and let caller handle it.
    return "Outfield"  # refined below in extract_features


# ── Helpers ────────────────────────────────────────────────────────────────

def get_team_from_shotmap(shotmap):
    """Extract (team_name, team_id) from first shot in shotmap."""
    for shot in (shotmap or []):
        tid = shot.get("teamId")
        if tid is None:
            continue
        if tid == shot.get("homeTeamId"):
            return shot.get("homeTeamName", ""), tid
        elif tid == shot.get("awayTeamId"):
            return shot.get("awayTeamName", ""), tid
    return None, None


def extract_features(stats: dict) -> dict:
    """Extract flat feature dict from a tournament stats payload."""
    feats = {col: None for col in ALL_FEAT_COLS}
    if not stats:
        return feats

    # topStatCard gives minutes, matches, rating
    tsc = stats.get("topStatCard") or {}
    for item in tsc.get("items") or []:
        lid = item.get("localizedTitleId")
        if lid == "minutes_played":
            feats["minutes_played"]  = _num(item.get("statValue"))
        elif lid == "matches_uppercase":
            feats["matches"]         = _num(item.get("statValue"))
        elif lid == "player_started_matches":
            feats["matches_started"] = _num(item.get("statValue"))
        elif lid == "rating":
            feats["avg_rating"]      = _num(item.get("statValue"))

    if feats.get("minutes_played") and feats.get("matches"):
        feats["start_rate"] = (
            round(feats["matches_started"] / feats["matches"], 3)
            if feats.get("matches_started") else None
        )

    # statsSection gives everything else
    ss = stats.get("statsSection") or {}

    # Collect all (lid -> percentile_rank) and (lid -> per90/value)
    lid_pct   = {}   # localizedTitleId → percentile rank
    lid_val   = {}   # localizedTitleId → per90 or value

    for group in ss.get("items") or []:
        for item in group.get("items") or []:
            lid = item.get("localizedTitleId")
            if not lid:
                continue
            pct = _num(item.get("percentileRank"))
            if pct is not None:
                lid_pct[lid] = pct
            if lid in STAT_MAP:
                col, src = STAT_MAP[lid]
                raw = item.get("per90") if src == "per90" else item.get("statValue")
                feats[col] = _num(raw)

    # Detect position from which stats are present
    is_gk = "saves" in lid_pct or "save_percentage" in lid_pct

    # For outfield: separate GK-identified from outfield
    # Then split Defender / Midfielder / Attacker by comparing
    # touches_opp_box vs clearances percentile ranks
    if is_gk:
        pos = "Goalkeeper"
    else:
        tob_pct  = lid_pct.get("touches_opp_box")
        clr_pct  = lid_pct.get("clearances")
        # Both present: compare them
        if tob_pct is not None and clr_pct is not None:
            if tob_pct >= 60 and clr_pct < 40:
                pos = "Attacker"
            elif clr_pct >= 60 and tob_pct < 40:
                pos = "Defender"
            else:
                pos = "Midfielder"
        elif tob_pct is not None:
            pos = "Attacker" if tob_pct >= 55 else "Midfielder"
        elif clr_pct is not None:
            pos = "Defender" if clr_pct >= 55 else "Midfielder"
        else:
            pos = "Midfielder"  # safe fallback for outfield

    feats["position"] = pos

    # Compute position-specific percentile average
    relevant_lids = POS_STATS.get(pos, set())
    pos_pcts = [v for lid, v in lid_pct.items() if lid in relevant_lids]
    feats["pos_avg_percentile_rank"] = (
        round(sum(pos_pcts) / len(pos_pcts), 2) if pos_pcts else None
    )

    # Also keep the raw all-stats average for reference
    all_pcts = list(lid_pct.values())
    feats["avg_percentile_rank"] = (
        round(sum(all_pcts) / len(all_pcts), 2) if all_pcts else None
    )

    return feats


def _num(val):
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def season_idx(name):
    try:
        return SEASON_ORDER.index(name)
    except ValueError:
        return -1


# ── Main extraction ────────────────────────────────────────────────────────

player_seasons = []   # one row per (player, season, league)
transfer_events = []  # one row per detected transfer

files = sorted(DB_DIR.glob("*_all_seasons.json"))
print(f"Processing {len(files)} player files...")

for fpath in files:
    d = json.loads(fpath.read_text(encoding="utf-8"))
    player_id   = d.get("id")
    player_name = d.get("name", fpath.stem)

    # season_name → list of {league, team_name, team_id, features}
    season_data = defaultdict(list)

    for s in d.get("seasons", []):
        sname = s.get("seasonName", "")
        if sname not in ALLOWED_SEASONS:
            continue
        for t in s.get("tournaments", []):
            stats     = t.get("stats") or {}
            team_name, team_id = get_team_from_shotmap(stats.get("shotmap"))
            if team_id is None:
                # fall back to topStatCard participant if available
                tsc = stats.get("topStatCard") or {}
                p   = tsc.get("participant") or {}
                team_id   = p.get("teamId") or p.get("id")
                team_name = p.get("teamName") or p.get("name") or ""

            feats = extract_features(stats)
            feats.update({
                "player_id":   player_id,
                "player_name": player_name,
                "season":      sname,
                "league":      t.get("name"),
                "tournament_id": t.get("tournamentId"),
                "team_id":     team_id,
                "team_name":   team_name,
            })
            season_data[sname].append(feats)
            player_seasons.append(feats)

    # ── Detect transfers ──────────────────────────────────────────────────

    # Sort seasons oldest → newest
    sorted_seasons = sorted(
        [sn for sn in season_data if season_idx(sn) >= 0],
        key=season_idx
    )

    for i, sname in enumerate(sorted_seasons):
        rows = season_data[sname]
        team_ids = {r["team_id"] for r in rows if r["team_id"]}

        # Within-season: two different clubs in same season
        if len(team_ids) > 1:
            tlist = [r for r in rows if r["team_id"]]
            # Order by team appearance — first team is "from", second is "to"
            seen = {}
            for r in tlist:
                if r["team_id"] not in seen:
                    seen[r["team_id"]] = r
            clubs = list(seen.values())
            transfer_events.append({
                "player_id":       player_id,
                "player_name":     player_name,
                "transfer_type":   "within_season",
                "season":          sname,
                "from_team_id":    clubs[0]["team_id"],
                "from_team_name":  clubs[0]["team_name"],
                "from_league":     clubs[0]["league"],
                "to_team_id":      clubs[1]["team_id"],
                "to_team_name":    clubs[1]["team_name"],
                "to_league":       clubs[1]["league"],
                "prev_season":     sname,
                "next_season":     sname,
            })

        # Between-season: different club from previous season
        if i > 0:
            prev_sname = sorted_seasons[i - 1]
            prev_rows  = season_data[prev_sname]
            prev_ids   = {r["team_id"] for r in prev_rows if r["team_id"]}
            curr_ids   = team_ids

            if prev_ids and curr_ids and not prev_ids.intersection(curr_ids):
                prev_row = next((r for r in prev_rows if r["team_id"]), {})
                curr_row = next((r for r in rows     if r["team_id"]), {})
                transfer_events.append({
                    "player_id":       player_id,
                    "player_name":     player_name,
                    "transfer_type":   "between_seasons",
                    "season":          f"{prev_sname} → {sname}",
                    "from_team_id":    prev_row.get("team_id"),
                    "from_team_name":  prev_row.get("team_name"),
                    "from_league":     prev_row.get("league"),
                    "to_team_id":      curr_row.get("team_id"),
                    "to_team_name":    curr_row.get("team_name"),
                    "to_league":       curr_row.get("league"),
                    "prev_season":     prev_sname,
                    "next_season":     sname,
                })

print(f"  player-season rows : {len(player_seasons)}")
print(f"  transfer events    : {len(transfer_events)}")


# ── Build transfer labels table ────────────────────────────────────────────
# For each transfer, attach the before-features and after-features

LABEL_FEAT_COLS = [
    "goals_p90", "xg_p90", "npxg_p90", "shots_p90", "shots_on_target_p90",
    "assists_p90", "xa_p90", "chances_created_p90",
    "passes_p90", "pass_acc", "dribbles_p90",
    "tackles_p90", "interceptions_p90", "def_actions_p90",
    "duels_won_p90", "duel_pct", "aerials_p90",
    "avg_rating", "pos_avg_percentile_rank", "avg_percentile_rank",
    "minutes_played", "matches", "start_rate",
]

# Index player_seasons by (player_id, season, team_id)
ps_index = defaultdict(list)
for row in player_seasons:
    ps_index[(row["player_id"], row["season"], row["team_id"])].append(row)

label_rows = []

for ev in transfer_events:
    pid       = ev["player_id"]
    prev_tid  = ev["from_team_id"]
    next_tid  = ev["to_team_id"]
    prev_s    = ev["prev_season"]
    next_s    = ev["next_season"]

    before_rows = ps_index.get((pid, prev_s, prev_tid), [])
    after_rows  = ps_index.get((pid, next_s, next_tid), [])

    before = before_rows[0] if before_rows else {}
    after  = after_rows[0]  if after_rows  else {}

    row = {
        "player_id":      pid,
        "player_name":    ev["player_name"],
        "transfer_type":  ev["transfer_type"],
        "season":         ev["season"],
        "from_team_id":   prev_tid,
        "from_team_name": ev["from_team_name"],
        "from_league":    ev["from_league"],
        "to_team_id":     next_tid,
        "to_team_name":   ev["to_team_name"],
        "to_league":      ev["to_league"],
    }

    # Before features (prefixed "before_")
    for col in LABEL_FEAT_COLS:
        row[f"before_{col}"] = before.get(col)

    # After features (prefixed "after_")
    for col in LABEL_FEAT_COLS:
        row[f"after_{col}"] = after.get(col)

    # Deltas
    for col in LABEL_FEAT_COLS:
        b = before.get(col)
        a = after.get(col)
        row[f"delta_{col}"] = (round(a - b, 4) if a is not None and b is not None else None)

    # Label: good transfer = 1 if pos_avg_percentile_rank improved AND ≥ 900 min after
    before_pct  = before.get("pos_avg_percentile_rank")
    after_pct   = after.get("pos_avg_percentile_rank")
    after_mins  = after.get("minutes_played")
    before_mins = before.get("minutes_played")

    if (before_pct is not None and after_pct is not None
            and after_mins is not None and after_mins >= 900
            and before_mins is not None and before_mins >= 450):
        row["good_transfer"] = int(after_pct >= before_pct)
        row["has_label"]     = True
    else:
        row["good_transfer"] = None
        row["has_label"]     = False

    label_rows.append(row)

labelled = [r for r in label_rows if r["has_label"]]
print(f"  labelled transfers : {len(labelled)} "
      f"({sum(1 for r in labelled if r['good_transfer']==1)} good, "
      f"{sum(1 for r in labelled if r['good_transfer']==0)} bad)")


# ── Write CSVs ─────────────────────────────────────────────────────────────

def write_csv(path, rows, fieldnames=None):
    if not rows:
        print(f"  (no rows for {path.name})")
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"  Wrote {len(rows):>6} rows → {path}")


ps_cols = (
    ["player_id", "player_name", "season", "league", "tournament_id",
     "team_id", "team_name", "position",
     "minutes_played", "matches", "matches_started",
     "start_rate", "avg_rating",
     "pos_avg_percentile_rank", "avg_percentile_rank"]
    + ALL_FEAT_COLS
)
write_csv(OUT_DIR / "player_seasons.csv",   player_seasons,  ps_cols)
write_csv(OUT_DIR / "transfers.csv",        transfer_events)
write_csv(OUT_DIR / "transfer_labels.csv",  label_rows)
write_csv(OUT_DIR / "transfer_labels_labelled_only.csv",
          labelled)

print(f"\nAll files written to {OUT_DIR.resolve()}")
