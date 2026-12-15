"""
calculate_player_elo.py

Calculates a season-by-season Elo rating for every player in player_seasons.csv.

Design
------
Classic Elo is match-by-match: Δelo = K ×w (S − E) where S is the match outcome
and E is the expected outcome based on rating difference.

We adapt this to season-level because our data is aggregated per season, not
per match. The key insight from the PlayerElo reverse-engineering is:

    Δelo ≈ 36.67 × EAR_per_season

where EAR (Elo Above Replacement) is a player's performance above the
positional average. We reproduce this from our stats using:

    EAR_proxy = avg_percentile_rank / 50 − 1
    (= 0 at median, +1 at 100th pct, −1 at 0th pct)

Then:
    Δelo_season = K_season × EAR_proxy × minutes_weight

Where:
    K_season      = base sensitivity constant (calibrated so Δelo ≈ ±50 for a
                    top/bottom performer over a full season, matching PlayerElo's
                    observed range of ~36.67 pts/EAR unit × ~1.5 EAR/season)
    minutes_weight = sqrt(minutes_played / 1800)
                    (1.0 at a full season ~1800 min, <1 for part-time)

Initial Elo:
    All players start at 1200 (PlayerElo's observed starting point for new players).
    We warm-start from the earliest season in the data and iterate forward.

League difficulty multiplier:
    Performances in stronger leagues count for more. Calibrated to roughly match
    the UEFA coefficient ordering.

Output: transfer_data/player_elo.csv
    player_id, player_name, season, league, team_id, team_name,
    elo_start_of_season, elo_end_of_season, delta_elo,
    ear_proxy, minutes_weight, minutes_played, avg_percentile_rank
"""

import csv
import math
from collections import defaultdict
from pathlib import Path

IN_CSV  = Path("transfer_data/player_seasons.csv")
OUT_CSV = Path("transfer_data/player_elo.csv")

# ── Constants ──────────────────────────────────────────────────────────────

INITIAL_ELO = 1200.0

# Base K: how many Elo points a full-season (1800 min) player at the 100th
# percentile gains. Calibrated so that over 6 elite seasons a player reaches
# ~1700+ (600 pts above 1200 start), and an average player stays near 1200.
# 100 pts × 1.0 (EAR) × 1.0 (min) × 1.0 (league) = 100 pts per season max.
K_BASE = 100.0

# Season order (oldest first)
SEASON_ORDER = [
    "2021/2022", "2022/2023", "2023/2024",
    "2024/2025", "2025/2026", "2026/2027",
]

# League difficulty multiplier (higher = performance in that league counts more)
# Roughly tracks UEFA coefficient ranking
LEAGUE_WEIGHT = {
    "Premier League": 1.00,
    "LaLiga":         0.97,
    "Bundesliga":     0.93,
    "Serie A":        0.90,
    "Ligue 1":        0.85,
    "Ligue I":        0.85,  # older FotMob name for Ligue 1
}
DEFAULT_LEAGUE_WEIGHT = 0.80

# Full-season minute baselines per league (matches × 90)
# Used to normalise minutes_weight so a fully-fit player = 1.0 in any league
LEAGUE_FULL_MINUTES = {
    "Premier League": 38 * 90,   # 3420
    "LaLiga":         38 * 90,   # 3420
    "Bundesliga":     34 * 90,   # 3060
    "Serie A":        38 * 90,   # 3420
    "Ligue 1":        34 * 90,   # 3060
    "Ligue I":        34 * 90,   # 3060
}
DEFAULT_FULL_MINUTES = 38 * 90   # 3420

# Minimum minutes to update Elo (avoid noise from cameo appearances)
MIN_MINUTES = 180

# Only use these leagues for Elo calculation
VALID_LEAGUES = set(LEAGUE_WEIGHT.keys())
ELO_FLOOR   = 800.0
ELO_CEILING = 3200.0


# ── Helpers ────────────────────────────────────────────────────────────────

def _f(val):
    """Safe float conversion."""
    try:
        return float(val) if val not in (None, "", "None") else None
    except (TypeError, ValueError):
        return None


def ear_proxy(avg_percentile_rank: float) -> float:
    """
    Convert avg_percentile_rank (0–100) to an EAR-like score centred at 0.
      100th pct → +1.0  (elite)
        50th pct →  0.0  (average)
         0th pct → −1.0  (poor)
    """
    return (avg_percentile_rank / 50.0) - 1.0


def minutes_weight(minutes: float, league: str) -> float:
    """
    Scale effect by playing time relative to a full season in that league.
    sqrt so part-timers aren't totally ignored.
    Full season → 1.0, half season → ~0.707, quarter season → ~0.5
    """
    full = LEAGUE_FULL_MINUTES.get(league, DEFAULT_FULL_MINUTES)
    return math.sqrt(max(0.0, minutes) / full)


def elo_delta(avg_pct: float, minutes: float, league: str) -> float:
    """Compute the Elo change for one season."""
    ear  = ear_proxy(avg_pct)
    mw   = minutes_weight(minutes, league)
    lw   = LEAGUE_WEIGHT.get(league, DEFAULT_LEAGUE_WEIGHT)
    return K_BASE * ear * mw * lw


# ── Load player_seasons ────────────────────────────────────────────────────

rows = []
with open(IN_CSV, encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        rows.append(row)

print(f"Loaded {len(rows)} player-season rows from {IN_CSV}")

# Group by player_id, then sort by season
by_player = defaultdict(list)
for row in rows:
    by_player[row["player_id"]].append(row)

# Sort each player's seasons oldest → newest
def season_key(row):
    try:
        return SEASON_ORDER.index(row["season"])
    except ValueError:
        return 99

for pid in by_player:
    by_player[pid].sort(key=season_key)


# ── Calculate Elo ──────────────────────────────────────────────────────────

output_rows = []

for pid, player_rows in by_player.items():
    current_elo = INITIAL_ELO

    for row in player_rows:
        avg_pct  = _f(row.get("pos_avg_percentile_rank"))  # position-specific
        minutes  = _f(row.get("minutes_played"))
        league   = row.get("league", "")
        season   = row.get("season", "")

        elo_start = current_elo
        delta     = None
        mw        = None
        ear       = None

        if (avg_pct is not None
                and minutes is not None
                and minutes >= MIN_MINUTES
                and season in SEASON_ORDER
                and league in VALID_LEAGUES):

            ear   = round(ear_proxy(avg_pct), 4)
            mw    = round(minutes_weight(minutes, league), 4)
            delta = round(elo_delta(avg_pct, minutes, league), 2)

            current_elo = max(ELO_FLOOR,
                              min(ELO_CEILING, current_elo + delta))

        # Only keep rows for allowed seasons and leagues
        if season in SEASON_ORDER and league in VALID_LEAGUES:
            output_rows.append({
                "player_id":               pid,
                "player_name":             row.get("player_name", ""),
                "season":                  season,
                "league":                  league,
                "team_id":                 row.get("team_id", ""),
                "team_name":               row.get("team_name", ""),
                "elo_start_of_season":     round(elo_start, 2),
                "elo_end_of_season":       round(current_elo, 2),
                "delta_elo":               delta,
                "ear_proxy":               ear,
                "minutes_weight":          mw,
                "minutes_played":          minutes,
                "avg_percentile_rank":     _f(row.get("avg_percentile_rank")),
                "pos_avg_percentile_rank": avg_pct,
            })


# ── Write output ───────────────────────────────────────────────────────────

FIELDNAMES = [
    "player_id", "player_name", "season", "league", "team_id", "team_name",
    "elo_start_of_season", "elo_end_of_season", "delta_elo",
    "ear_proxy", "minutes_weight", "minutes_played",
    "pos_avg_percentile_rank", "avg_percentile_rank",
]

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=FIELDNAMES)
    w.writeheader()
    w.writerows(output_rows)

print(f"Wrote {len(output_rows)} rows → {OUT_CSV}")

# ── Summary stats ──────────────────────────────────────────────────────────

# Latest Elo per player — use the most recent row that had a valid league update
latest = {}
for row in output_rows:
    if (row["delta_elo"] is not None                     # had a real update
            and row["elo_end_of_season"] is not None):
        pid = row["player_id"]
        # Keep the row with the highest season index (most recent valid season)
        if pid not in latest or (
            SEASON_ORDER.index(row["season"]) >
            SEASON_ORDER.index(latest[pid]["season"])
        ):
            latest[pid] = row

elos = sorted([r["elo_end_of_season"] for r in latest.values()])
n = len(elos)

print(f"\nElo distribution across {n} players:")
for pct in [1, 5, 10, 25, 50, 75, 90, 95, 99]:
    idx = min(int(pct / 100 * n), n - 1)
    print(f"  p{pct:2d}: {elos[idx]:.1f}")

print(f"\nTop 20 players by current Elo:")
top = sorted(latest.values(), key=lambda r: r["elo_end_of_season"], reverse=True)[:20]
for r in top:
    print(f"  {r['elo_end_of_season']:7.1f}  {r['player_name']:30s}  "
          f"{r['team_name']:25s}  {r['season']}  {r['league']}")
