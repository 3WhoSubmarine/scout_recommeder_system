"""Build a conservative, outcome-based training-label table for Big Five transfers.

Grades use the first completed post-transfer Big Five season in the cached
FotMob player-season data. Ambiguous or unsupported rows stay ungraded.
"""
from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SOURCE = Path(os.environ.get("BIG5_TRANSFERS_CSV", HERE / "input" / "big5_transfers.csv"))
CAREER = Path(os.environ.get("FOTMOB_CAREER_CANDIDATES", HERE / "input" / "career_transfer_candidates.csv"))
SEASONS = Path(os.environ.get("FOTMOB_PLAYER_SEASONS", HERE / "input" / "player_seasons.csv"))
OUT = HERE / "big5_transfers_training_labels.csv"
AUDIT = HERE / "big5_transfers_training_labels_audit.json"
BIG5 = {"premier league", "la liga", "laliga", "bundesliga", "serie a", "ligue 1", "ligue 1 uber eats"}
COMPLETED_THROUGH = "2025/2026"  # As of 2026-12-15; 2026/27 is ongoing.
MIN_PRE = 450
MIN_POST = 900


def norm(value) -> str:
    if pd.isna(value):
        return ""
    s = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def season_norm(value) -> str:
    nums = re.findall(r"\d{4}", str(value))
    return f"{nums[0]}/{nums[1]}" if len(nums) >= 2 else ""


def main() -> None:
    transfers = pd.read_csv(SOURCE)
    career = pd.read_csv(CAREER, low_memory=False)
    stats = pd.read_csv(SEASONS, low_memory=False)
    transfers["_date"] = pd.to_datetime(transfers["thoi_gian_den_doi"], errors="coerce").dt.date

    # Only use day-precision career evidence and require player/source/destination/date.
    career["_date"] = pd.to_datetime(career["effective_date"], errors="coerce").dt.date
    def event_key(player, origin, dest, day):
        return (norm(player), norm(origin), norm(dest), day)
    candidate_groups = defaultdict(list)
    for _, r in career.iterrows():
        if r["effective_date_precision"] == "day" and pd.notna(r["_date"]):
            k = event_key(r["player_name"], r["from_team_name"], r["to_team_name"], r["_date"])
            candidate_groups[k].append(r)

    stats["_season"] = stats["season"].map(season_norm)
    stats["_league"] = stats["league"].map(norm)
    stats["_team"] = pd.to_numeric(stats["team_id"], errors="coerce")
    stats["_pid"] = pd.to_numeric(stats["player_id"], errors="coerce")
    stats["_minutes"] = pd.to_numeric(stats["minutes_played"], errors="coerce")
    stats["_quality"] = pd.to_numeric(stats["pos_avg_percentile_rank"], errors="coerce")
    stats.loc[stats["_quality"].isna(), "_quality"] = pd.to_numeric(
        stats.loc[stats["_quality"].isna(), "avg_percentile_rank"], errors="coerce")
    stats = stats[stats["_league"].isin(BIG5)].copy()
    # These seasons have ended as of the labeling date; the current 2026/27 season is excluded.
    stats = stats[stats["_season"].map(lambda x: bool(x) and x <= COMPLETED_THROUGH)].copy()
    by_player = defaultdict(list)
    for _, r in stats.iterrows():
        if pd.notna(r["_pid"]):
            by_player[int(r["_pid"])].append(r)

    output = []
    counts = Counter()
    for idx, row in transfers.iterrows():
        result = row.drop(labels=["_date"]).to_dict()
        key = event_key(row["ten_cau_thu"], row["doi_chuyen_di"], row["doi_chuyen_den"], row["_date"])
        matches = candidate_groups.get(key, [])
        # Deduplicate repeated career snapshots by player/event identity.
        if not matches:
            status = "no_exact_career_event_match"
        elif len({int(m["player_id"]) for m in matches if pd.notna(m["player_id"])}) != 1:
            status = "ambiguous_career_match"
        else:
            m = matches[0]
            pid = int(m["player_id"])
            all_stats = by_player.get(pid, [])
            dest_id = pd.to_numeric(m["to_team_id"], errors="coerce")
            origin_id = pd.to_numeric(m["from_team_id"], errors="coerce")
            if pd.isna(dest_id) or pd.isna(origin_id):
                status = "career_event_missing_team_id"
            else:
                dest_rows = [s for s in all_stats if pd.notna(s["_team"]) and int(s["_team"]) == int(dest_id)]
                origin_rows = [s for s in all_stats if pd.notna(s["_team"]) and int(s["_team"]) == int(origin_id)]
                event_date = row["_date"]
                event_season = event_date.year if event_date.month >= 7 else event_date.year - 1
                # A summer move in year Y is first assessed in season Y/Y+1.
                post = [s for s in dest_rows if s["_season"] and int(s["_season"][:4]) >= event_season
                        and s["_season"] <= COMPLETED_THROUGH]
                if not post:
                    status = "no_completed_big5_post_season"
                else:
                    # Select the earliest destination season after the move; if a player has
                    # multiple league rows that season, combine minutes and use weighted rank.
                    post_season = min(s["_season"] for s in post)
                    p_rows = [s for s in post if s["_season"] == post_season]
                    p_minutes = sum(max(0.0, float(s["_minutes"])) for s in p_rows if pd.notna(s["_minutes"]))
                    p_quality_values = [(float(s["_quality"]), max(0.0, float(s["_minutes"] if pd.notna(s["_minutes"]) else 0))) for s in p_rows if pd.notna(s["_quality"])]
                    post_quality = (sum(q * w for q, w in p_quality_values) / sum(w for _, w in p_quality_values)
                                    if p_quality_values and sum(w for _, w in p_quality_values) else None)
                    prior = [s for s in origin_rows if s["_season"] < post_season]
                    pre = [s for s in prior if pd.notna(s["_minutes"]) and float(s["_minutes"]) >= MIN_PRE]
                    pre_season = max((s["_season"] for s in pre), default=None)
                    pre_rows = [s for s in pre if s["_season"] == pre_season] if pre_season else []
                    qvals = [(float(s["_quality"]), max(0.0, float(s["_minutes"] if pd.notna(s["_minutes"]) else 0))) for s in pre_rows if pd.notna(s["_quality"])]
                    pre_quality = (sum(q * w for q, w in qvals) / sum(w for _, w in qvals)
                                   if qvals and sum(w for _, w in qvals) else None)
                    if p_minutes < MIN_POST:
                        status = "insufficient_post_minutes"
                    elif post_quality is None:
                        status = "missing_post_performance_percentile"
                    elif pre_quality is None:
                        status = "missing_eligible_pre_transfer_baseline"
                    else:
                        improvement = max(0.0, min(100.0, 50.0 + post_quality - pre_quality))
                        utilization = min(100.0, 100.0 * p_minutes / 3000.0)
                        grade = 0.50 * post_quality + 0.25 * improvement + 0.25 * utilization
                        result.update({
                            "label_grade_0_100": round(grade, 2),
                            "label_status": "graded_proxy",
                            "label_method": "50% post positional percentile + 25% change from prior eligible season + 25% minutes proxy",
                            "matched_player_id": pid,
                            "career_event_id": m["candidate_event_id"],
                            "pre_season": pre_season,
                            "pre_minutes": round(sum(float(s["_minutes"]) for s in pre_rows if pd.notna(s["_minutes"])), 1),
                            "pre_quality_percentile": round(pre_quality, 2),
                            "post_season": post_season,
                            "post_minutes": round(p_minutes, 1),
                            "post_quality_percentile": round(post_quality, 2),
                            "quality_change_score": round(improvement, 2),
                            "minutes_proxy_score": round(utilization, 2),
                        })
                        status = "graded_proxy"
        result.setdefault("label_grade_0_100", "")
        result.setdefault("matched_player_id", "")
        result.setdefault("career_event_id", "")
        result.setdefault("pre_season", "")
        result.setdefault("pre_minutes", "")
        result.setdefault("pre_quality_percentile", "")
        result.setdefault("post_season", "")
        result.setdefault("post_minutes", "")
        result.setdefault("post_quality_percentile", "")
        result.setdefault("quality_change_score", "")
        result.setdefault("minutes_proxy_score", "")
        result.setdefault("label_method", "")
        result["label_status"] = status
        counts[status] += 1
        output.append(result)

    out = pd.DataFrame(output)
    out.to_csv(OUT, index=False)
    audit = {
        "input_file": str(SOURCE), "input_rows": len(transfers), "output_rows": len(out),
        "graded_rows": int(out["label_grade_0_100"].ne("").sum()),
        "status_counts": dict(counts), "completed_seasons_through": COMPLETED_THROUGH,
        "formula": "0.50*post positional percentile + 0.25*clip(50 + post percentile - pre percentile,0,100) + 0.25*min(100,100*post minutes/3000)",
        "limitations": [
            "This is a reproducible performance proxy, not causal proof that a transfer was good or bad.",
            "Minutes/3000 is a participation proxy, not exact share of team league minutes.",
            "Percentiles and minutes cover only cached Big Five league stats; cup and other-league appearances are intentionally absent.",
            "Only exact player, origin, destination, and day-precision career-event matches are graded.",
            "The label outcome is post-move data; exclude all label columns and post-outcome features from model inputs to avoid leakage.",
            "No row is assigned a zero grade merely because evidence is missing."
        ],
    }
    AUDIT.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
