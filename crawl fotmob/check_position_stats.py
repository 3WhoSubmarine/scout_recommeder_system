"""Check which stat keys appear for each position group."""
import json
from pathlib import Path
from collections import defaultdict

VALID_LEAGUES = {"Premier League", "LaLiga", "Bundesliga", "Serie A", "Ligue 1", "Ligue I"}
VALID_SEASONS = {"2021/2022","2022/2023","2023/2024","2024/2025","2025/2026","2026/2027"}

# position_group -> { stat_key -> count }
pos_stats = defaultdict(lambda: defaultdict(int))
pos_counts = defaultdict(int)

for fpath in list(Path("Players_database").glob("*_all_seasons.json"))[:300]:
    d = json.loads(fpath.read_text(encoding="utf-8"))
    for s in d.get("seasons", []):
        if s["seasonName"] not in VALID_SEASONS:
            continue
        for t in s.get("tournaments", []):
            if t["name"] not in VALID_LEAGUES:
                continue
            stats = t.get("stats") or {}

            # Get position from shotmap teamId context — not ideal.
            # Better: topStatCard has a "participant" field on some versions.
            # Use the statsSection group titles as a proxy for position.
            ss = stats.get("statsSection") or {}
            groups = [g.get("title","") for g in ss.get("items", [])]

            # Classify position from which stat groups appear
            has_saves   = any("Goalkeeping" in g or "Saves" in g for g in groups)
            has_goals   = any("Shooting" in g for g in groups)
            has_defend  = any("Defending" in g for g in groups)

            if has_saves:
                pos = "Goalkeeper"
            elif has_goals and has_defend:
                pos = "Outfield"  # will split further
            elif has_goals:
                pos = "Outfield"
            elif has_defend:
                pos = "Outfield"
            else:
                continue

            pos_counts[pos] += 1
            for group in ss.get("items", []):
                for item in group.get("items", []):
                    lid = item.get("localizedTitleId")
                    if lid and item.get("percentileRank") is not None:
                        pos_stats[pos][lid] += 1

# Also check if position info exists anywhere in the raw data
sample_file = next(iter(Path("Players_database").glob("*_all_seasons.json")))
d = json.loads(sample_file.read_text(encoding="utf-8"))
for s in d["seasons"][:1]:
    for t in s["tournaments"][:1]:
        stats = t.get("stats") or {}
        tsc   = stats.get("topStatCard") or {}
        print("topStatCard keys:", list(tsc.keys()))
        print("topStatCard participant?", tsc.get("participant"))
        # Check statsSection item structure
        ss = stats.get("statsSection") or {}
        print("statsSection keys:", list(ss.keys()))
        for g in ss.get("items",[])[:1]:
            print("group keys:", list(g.keys()))
            for item in g.get("items",[])[:1]:
                print("stat item keys:", list(item.keys()))

print("\n\nStat frequency by position group:")
for pos, stats_d in sorted(pos_stats.items()):
    print(f"\n{pos} (n={pos_counts[pos]} season-entries):")
    for key, cnt in sorted(stats_d.items(), key=lambda x: -x[1])[:40]:
        print(f"  {key:45s} {cnt:5d}")
