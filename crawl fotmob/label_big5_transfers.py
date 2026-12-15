"""Build an auditable Big Five transfer outcome-label dataset from local files.

No network access is used. The input transfer CSV is retained as the event
cohort; a separate output adds career-history matches, completed-season
performance, an outcome grade, and a reason for rows that cannot be labeled.

The grade is a provisional outcome proxy, not a causal estimate of transfer
value. It uses only completed Big Five domestic league seasons.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

import pandas as pd


HERE = Path(__file__).resolve().parent
PROJECT = HERE / "scout_recommender_system-main" / "scout_recommender_system-main"
DEFAULT_TRANSFERS = Path(r"D:\Downloads\big5_transfers_2122_2526.csv")
DEFAULT_CAREER = HERE / "transfer_data" / "career_transfer_candidates.csv"
DEFAULT_SEASONS = HERE / "transfer_data" / "player_seasons.csv"
DEFAULT_MANIFEST = PROJECT / "data" / "raw" / "raw_manifest.jsonl"
DEFAULT_RAW_ROOT = PROJECT / "data" / "raw"
DEFAULT_OUTPUT = HERE / "transfer_data" / "big5_transfers_training_labels.csv"
DEFAULT_AUDIT = HERE / "transfer_data" / "big5_transfers_label_audit.json"

BIG5 = {
    "premier league": "premier_league",
    "laliga": "la_liga",
    "la liga": "la_liga",
    "bundesliga": "bundesliga",
    "serie a": "serie_a",
    "ligue 1": "ligue_1",
    "ligue i": "ligue_1",
}

INPUT_FIELDS = [
    "ten_cau_thu", "thoi_gian_den_doi", "thoi_gian_roi_doi",
    "doi_chuyen_den", "doi_chuyen_di",
]
LABEL_FIELDS = [
    "matched_player_id", "matched_from_team_id", "matched_to_team_id",
    "career_effective_date", "career_date_precision", "reported_transfer_type",
    "pre_season", "pre_league", "pre_minutes", "pre_quality_percentile",
    "post_season", "post_league", "post_minutes", "post_quality_percentile",
    "post_available_minutes", "deployment_score", "change_score",
    "label_grade", "label_status", "label_confidence",
]


def norm(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value or ""))
    text = text.encode("ascii", "ignore").decode("ascii").casefold()
    return re.sub(r"[^a-z0-9]", "", text)


def id_norm(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    if re.fullmatch(r"\d+\.0+", text):
        text = text.split(".", 1)[0]
    return text


def season_norm(value: Any) -> str:
    text = str(value or "").strip().replace("-", "/")
    return text


def season_bounds(season: str) -> tuple[date, date] | None:
    match = re.fullmatch(r"(\d{4})/(\d{4})", season)
    if not match:
        return None
    first, second = map(int, match.groups())
    return date(first, 7, 1), date(second, 7, 1)


def date_value(value: Any) -> date | None:
    if value is None or pd.isna(value):
        return None
    try:
        return pd.Timestamp(value).date()
    except (TypeError, ValueError):
        return None


def bool_value(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().casefold() in {"true", "1", "yes", "y"}


def load_fixture_path(manifest_path: Path, raw_root: Path) -> Path:
    with manifest_path.open("r", encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    matches = [row for row in records if row.get("collection") == "fixture_table"]
    if len(matches) != 1:
        raise ValueError(f"expected one fixture_table manifest record, found {len(matches)}")
    root = raw_root.resolve()
    path = (root / str(matches[0]["raw_object"])).resolve()
    if root not in path.parents or not path.is_file():
        raise ValueError("fixture-table object is missing or outside the raw root")
    return path


def load_career_index(path: Path) -> tuple[dict, Counter]:
    rows = pd.read_csv(path, dtype=str).fillna("")
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in rows.to_dict("records"):
        key = (norm(row.get("player_name")), norm(row.get("from_team_name")),
               norm(row.get("to_team_name")))
        groups[key].append(row)
    return groups, Counter(career_candidate_rows=len(rows), career_event_keys=len(groups))


def load_performance(path: Path) -> tuple[dict, Counter]:
    frame = pd.read_csv(path)
    frame["player_key"] = frame["player_id"].map(id_norm)
    frame["team_key"] = frame["team_id"].map(id_norm)
    frame["season_key"] = frame["season"].map(season_norm)
    frame["league_key"] = frame["league"].map(lambda value: BIG5.get(str(value).strip().casefold(), ""))
    frame = frame.loc[frame.league_key.ne("") & frame.team_key.ne("")].copy()
    frame["minutes_num"] = pd.to_numeric(frame["minutes_played"], errors="coerce")
    frame["quality_num"] = pd.to_numeric(frame["pos_avg_percentile_rank"], errors="coerce")
    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in frame.to_dict("records"):
        grouped[(row["player_key"], row["team_key"], row["season_key"])].append(row)
    return grouped, Counter(
        big5_player_season_rows=len(frame),
        big5_player_ids=int(frame.player_key.nunique()),
        excluded_non_big5_rows=int(len(pd.read_csv(path)) - len(frame)),
    )


def load_fixtures(path: Path) -> tuple[dict, set, Counter]:
    frame = pd.read_csv(path)
    frame["season_key"] = frame["season"].map(season_norm)
    frame["league_key"] = frame["league"].map(lambda value: BIG5.get(str(value).strip().casefold(), ""))
    frame = frame.loc[frame.league_key.ne("")].copy()
    frame["finished_bool"] = frame["finished"].map(bool_value)
    frame["cancelled_bool"] = frame["cancelled"].map(bool_value)
    schedule: Counter = Counter()
    complete_seasons: set[tuple[str, str]] = set()
    for (league, season), group in frame.groupby(["league_key", "season_key"]):
        complete = bool((group.finished_bool | group.cancelled_bool).all())
        if complete:
            complete_seasons.add((league, season))
        played = group.loc[group.finished_bool & ~group.cancelled_bool]
        for row in played.itertuples(index=False):
            schedule[(id_norm(row.home_team_id), row.league_key, row.season_key)] += 1
            schedule[(id_norm(row.away_team_id), row.league_key, row.season_key)] += 1
    return dict(schedule), complete_seasons, Counter(
        big5_fixture_rows=len(frame), completed_league_seasons=len(complete_seasons)
    )


def career_match(event: dict, groups: dict) -> tuple[dict | None, str]:
    key = (norm(event["ten_cau_thu"]), norm(event["doi_chuyen_di"]),
           norm(event["doi_chuyen_den"]))
    possible = groups.get(key, [])
    if not possible:
        return None, "no_career_pair_match"
    event_date = date_value(event["thoi_gian_den_doi"])
    if event_date is None:
        return None, "invalid_transfer_date"
    exact = [row for row in possible if date_value(row.get("effective_date")) == event_date]
    if len(exact) == 1:
        return exact[0], "matched_exact_date"
    if len(exact) > 1:
        return None, "ambiguous_career_date_match"
    month_matches = [row for row in possible
                     if row.get("effective_date_precision") == "month"
                     and str(row.get("effective_date", ""))[:7] == event_date.isoformat()[:7]]
    if len(month_matches) == 1:
        return month_matches[0], "matched_month_precision"
    if len(month_matches) > 1:
        return None, "ambiguous_month_precision_match"
    return None, "career_date_mismatch"


def season_rows_for(player: str, team: str, performance: dict) -> list[dict]:
    return [row for (pid, tid, _), rows in performance.items()
            if pid == player and tid == team for row in rows]


def choose_outcome_rows(event_date: date, career: dict, performance: dict,
                        complete_seasons: set[tuple[str, str]]) -> tuple[dict | None,
                                                                        dict | None,
                                                                        str]:
    player = id_norm(career.get("player_id"))
    from_team = id_norm(career.get("from_team_id"))
    to_team = id_norm(career.get("to_team_id"))
    pre = []
    post = []
    for row in season_rows_for(player, from_team, performance):
        bounds = season_bounds(row["season_key"])
        if not bounds:
            continue
        league, season = row["league_key"], row["season_key"]
        start, end = bounds
        if (league, season) in complete_seasons and end <= event_date:
            pre.append((end, row))
    for row in season_rows_for(player, to_team, performance):
        bounds = season_bounds(row["season_key"])
        if not bounds:
            continue
        league, season = row["league_key"], row["season_key"]
        start, end = bounds
        if (league, season) in complete_seasons and start >= event_date:
            post.append((start, row))
    if not pre:
        return None, None, "no_completed_big5_pre_season"
    if not post:
        return None, None, "no_completed_big5_post_season"
    pre.sort(key=lambda pair: pair[0], reverse=True)
    post.sort(key=lambda pair: pair[0])
    pre_row, post_row = pre[0][1], post[0][1]
    if len(pre) > 1 and pre[0][0] == pre[1][0]:
        return None, None, "ambiguous_pre_season"
    if len(post) > 1 and post[0][0] == post[1][0]:
        return None, None, "ambiguous_post_season"
    return pre_row, post_row, "outcome_rows_found"


def score_event(pre: dict, post: dict, schedule: dict) -> tuple[dict, str]:
    q_pre, q_post = pre["quality_num"], post["quality_num"]
    m_pre, m_post = pre["minutes_num"], post["minutes_num"]
    if pd.isna(q_pre) or pd.isna(q_post):
        return {}, "missing_quality_percentile"
    if pd.isna(m_pre) or pd.isna(m_post):
        return {}, "missing_minutes"
    if m_pre < 450:
        return {}, "insufficient_pre_minutes"
    if m_post < 900:
        return {}, "insufficient_post_minutes"
    available_matches = schedule.get((id_norm(post["team_key"]), post["league_key"],
                                      post["season_key"]), 0)
    if available_matches <= 0:
        return {}, "missing_destination_schedule"
    available_minutes = available_matches * 90
    deployment = min(100.0, max(0.0, 100.0 * float(m_post) / available_minutes))
    change_score = min(100.0, max(0.0, 50.0 + float(q_post) - float(q_pre)))
    grade = 0.50 * float(q_post) + 0.25 * change_score + 0.25 * deployment
    return {
        "pre_season": pre["season_key"], "pre_league": pre["league"],
        "pre_minutes": round(float(m_pre), 1),
        "pre_quality_percentile": round(float(q_pre), 2),
        "post_season": post["season_key"], "post_league": post["league"],
        "post_minutes": round(float(m_post), 1),
        "post_quality_percentile": round(float(q_post), 2),
        "post_available_minutes": available_minutes,
        "deployment_score": round(deployment, 2),
        "change_score": round(change_score, 2),
        "label_grade": round(grade, 2),
        "label_status": "labeled",
        "label_confidence": "eligible_sample",
    }, "labeled"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transfers", type=Path, default=DEFAULT_TRANSFERS)
    parser.add_argument("--career", type=Path, default=DEFAULT_CAREER)
    parser.add_argument("--seasons", type=Path, default=DEFAULT_SEASONS)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    args = parser.parse_args()

    events = pd.read_csv(args.transfers, dtype=str).fillna("")
    missing_fields = set(INPUT_FIELDS) - set(events.columns)
    if missing_fields:
        raise ValueError(f"transfer input missing columns: {sorted(missing_fields)}")
    career_groups, career_audit = load_career_index(args.career)
    performance, performance_audit = load_performance(args.seasons)
    fixture_path = load_fixture_path(args.manifest, args.raw_root)
    schedule, complete_seasons, fixture_audit = load_fixtures(fixture_path)

    output_rows: list[dict[str, Any]] = []
    statuses: Counter = Counter()
    for source_row in events[INPUT_FIELDS].to_dict("records"):
        row = dict(source_row)
        career, match_status = career_match(source_row, career_groups)
        if career is None:
            row.update({field: "" for field in LABEL_FIELDS})
            row["label_status"] = match_status
            row["label_confidence"] = "none"
            statuses[match_status] += 1
            output_rows.append(row)
            continue

        row.update({
            "matched_player_id": id_norm(career.get("player_id")),
            "matched_from_team_id": id_norm(career.get("from_team_id")),
            "matched_to_team_id": id_norm(career.get("to_team_id")),
            "career_effective_date": career.get("effective_date", ""),
            "career_date_precision": career.get("effective_date_precision", ""),
            "reported_transfer_type": career.get("reported_transfer_type", ""),
        })
        transfer_date = date_value(source_row["thoi_gian_den_doi"])
        pre, post, outcome_status = choose_outcome_rows(
            transfer_date, career, performance, complete_seasons
        )
        if outcome_status != "outcome_rows_found":
            row.update({field: "" for field in LABEL_FIELDS
                        if field not in {"matched_player_id", "matched_from_team_id",
                                         "matched_to_team_id", "career_effective_date",
                                         "career_date_precision", "reported_transfer_type"}})
            row["label_status"] = outcome_status
            row["label_confidence"] = "none"
            statuses[outcome_status] += 1
            output_rows.append(row)
            continue

        scored, score_status = score_event(pre, post, schedule)
        row.update({field: "" for field in LABEL_FIELDS})
        row.update({
            "matched_player_id": id_norm(career.get("player_id")),
            "matched_from_team_id": id_norm(career.get("from_team_id")),
            "matched_to_team_id": id_norm(career.get("to_team_id")),
            "career_effective_date": career.get("effective_date", ""),
            "career_date_precision": career.get("effective_date_precision", ""),
            "reported_transfer_type": career.get("reported_transfer_type", ""),
        })
        row.update(scored)
        if score_status != "labeled":
            row["label_status"] = score_status
            row["label_confidence"] = "none"
        else:
            row["label_confidence"] = "eligible_sample"
        statuses[row["label_status"]] += 1
        output_rows.append(row)

    fields = INPUT_FIELDS + LABEL_FIELDS
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)

    labeled_grades = [float(row["label_grade"]) for row in output_rows
                      if row.get("label_grade") not in (None, "")]
    audit = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input_transfers": str(args.transfers.resolve()),
        "career_candidates": str(args.career.resolve()),
        "player_seasons": str(args.seasons.resolve()),
        "fixture_table": str(fixture_path.resolve()),
        "output": str(args.output.resolve()),
        "input_rows": len(events), "output_rows": len(output_rows),
        "labeled_rows": len(labeled_grades),
        "label_grade_summary": ({
            "min": round(min(labeled_grades), 2),
            "mean": round(mean(labeled_grades), 2),
            "max": round(max(labeled_grades), 2),
        } if labeled_grades else None),
        "label_status_counts": dict(sorted(statuses.items())),
        "match_method": "normalized player and club names plus exact career effective date; month precision accepted only when unique",
        "grade_formula": "0.50*post quality percentile + 0.25*clip(50 + post-pre quality percentile, 0, 100) + 0.25*destination league minutes share",
        "eligibility": "completed Big Five pre/post league seasons, >=450 pre minutes, >=900 post minutes, and resolved destination schedule",
        "audits": {**dict(career_audit), **dict(performance_audit), **dict(fixture_audit)},
        "limitations": [
            "This is a research outcome proxy, not a causal estimate of transfer value.",
            "The grade uses FotMob position-average percentiles and Big Five league minutes.",
            "Unmatched, immature, or insufficient-evidence cases remain unlabeled.",
            "Do not include post-move outcome columns as training features.",
        ],
    }
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    args.audit.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n",
                          encoding="utf-8")
    print(json.dumps({"input_rows": len(events), "labeled_rows": len(labeled_grades),
                      "label_status_counts": dict(sorted(statuses.items())),
                      "label_grade_summary": audit["label_grade_summary"],
                      "output": str(args.output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
