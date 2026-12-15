"""Create match-coverage diagnostics, human review sample, and leakage-safe dataset."""
from __future__ import annotations

import json
import os
import re
import unicodedata
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
TRANSFER_SOURCE = Path(os.environ.get("BIG5_TRANSFERS_CSV", HERE / "input" / "big5_transfers.csv"))
CAREER = Path(os.environ.get("FOTMOB_CAREER_CANDIDATES", HERE / "input" / "career_transfer_candidates.csv"))
SEASONS = Path(os.environ.get("FOTMOB_PLAYER_SEASONS", HERE / "input" / "player_seasons.csv"))
LABELS = HERE / "big5_transfers_training_labels.csv"


def norm(value) -> str:
    if pd.isna(value):
        return ""
    s = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def main():
    t = pd.read_csv(TRANSFER_SOURCE)
    c = pd.read_csv(CAREER, low_memory=False)
    l = pd.read_csv(LABELS)
    s = pd.read_csv(SEASONS, low_memory=False)
    for frame, cols in ((t, ["ten_cau_thu", "doi_chuyen_di", "doi_chuyen_den"]),
                        (c, ["player_name", "from_team_name", "to_team_name"])):
        frame["_player"] = frame[cols[0]].map(norm)
        frame["_origin"] = frame[cols[1]].map(norm)
        frame["_dest"] = frame[cols[2]].map(norm)
        frame["_pair"] = list(zip(frame._player, frame._origin, frame._dest))
    t["_date"] = pd.to_datetime(t["thoi_gian_den_doi"], errors="coerce")
    c["_date"] = pd.to_datetime(c["effective_date"], errors="coerce")
    c["_idate"] = c["_date"].dt.strftime("%Y-%m-%d")
    c["_precision_day"] = c["effective_date_precision"].eq("day")
    by_player = {k: v for k, v in c.groupby("_player", sort=False)}
    by_pair = {k: v for k, v in c.groupby("_pair", sort=False)}

    diagnostics = []
    for i, r in t.iterrows():
        same_name = by_player.get(r._player, c.iloc[0:0])
        same_pair = by_pair.get(r._pair, c.iloc[0:0])
        exact = same_pair[same_pair._precision_day & same_pair._idate.eq(r._date.strftime("%Y-%m-%d") if pd.notna(r._date) else "")]
        row = {k: r[k] for k in ["ten_cau_thu", "thoi_gian_den_doi", "doi_chuyen_di", "doi_chuyen_den"]}
        row["label_status"] = l.iloc[i]["label_status"]
        row["same_name_candidate_count"] = len(same_name)
        row["same_player_origin_destination_candidate_count"] = len(same_pair)
        row["exact_day_match_count"] = len(exact)
        row["career_club_names_for_player"] = "; ".join(sorted(set(
            [str(x) for x in same_name.from_team_name.dropna()] +
            [str(x) for x in same_name.to_team_name.dropna()])))
        if len(exact):
            row.update({"reconciliation_reason": "exact_name_club_date_match",
                        "nearest_candidate_date": r["thoi_gian_den_doi"], "nearest_date_delta_days": 0,
                        "suggested_candidate_event_id": exact.iloc[0]["candidate_event_id"],
                        "suggested_candidate_date_precision": exact.iloc[0]["effective_date_precision"],
                        "suggested_transfer_type": exact.iloc[0]["reported_transfer_type"]})
        elif len(same_pair):
            valid = same_pair[same_pair._date.notna()].copy()
            if len(valid) and pd.notna(r._date):
                valid["_delta"] = (valid._date - r._date).abs().dt.days
                nearest = valid.sort_values(["_delta", "_date"]).iloc[0]
                row.update({"reconciliation_reason": "club_pair_found_date_differs",
                            "nearest_candidate_date": nearest._date.strftime("%Y-%m-%d"),
                            "nearest_date_delta_days": int(nearest._delta),
                            "suggested_candidate_event_id": nearest.candidate_event_id,
                            "suggested_candidate_date_precision": nearest.effective_date_precision,
                            "suggested_transfer_type": nearest.reported_transfer_type})
            else:
                row.update({"reconciliation_reason": "club_pair_found_date_missing",
                            "nearest_candidate_date": "", "nearest_date_delta_days": "",
                            "suggested_candidate_event_id": "",
                            "suggested_candidate_date_precision": "",
                            "suggested_transfer_type": ""})
        elif len(same_name):
            row.update({"reconciliation_reason": "player_found_club_names_or_direction_differ",
                        "nearest_candidate_date": "", "nearest_date_delta_days": "",
                        "suggested_candidate_event_id": "", "suggested_candidate_date_precision": "",
                        "suggested_transfer_type": ""})
        else:
            row.update({"reconciliation_reason": "no_normalized_player_name_in_career_data",
                        "nearest_candidate_date": "", "nearest_date_delta_days": "",
                        "suggested_candidate_event_id": "", "suggested_candidate_date_precision": "",
                        "suggested_transfer_type": ""})
        row["review_decision"] = ""
        row["review_notes"] = ""
        diagnostics.append(row)
    diag = pd.DataFrame(diagnostics)
    diag.to_csv(HERE / "transfer_match_reconciliation.csv", index=False)

    # Deterministic review sample: 10 each from low/middle/high score bands and up to 8
    # examples from each ungraded status. Review is explicitly left for a human.
    graded = l[l.label_status.eq("graded_proxy")].copy()
    graded["_band"] = pd.qcut(graded.label_grade_0_100, q=3, labels=["low", "middle", "high"], duplicates="drop")
    pieces = []
    for band in ["low", "middle", "high"]:
        part = graded[graded._band.eq(band)].sample(n=min(10, int(graded._band.eq(band).sum())), random_state=1601).copy()
        part["review_sample_stratum"] = f"grade_{band}"
        pieces.append(part)
    for status, group in l[~l.label_status.eq("graded_proxy")].groupby("label_status"):
        part = group.sample(n=min(8, len(group)), random_state=1601).copy()
        part["review_sample_stratum"] = f"status_{status}"
        pieces.append(part)
    review = pd.concat(pieces).drop(columns=["_band"], errors="ignore").copy()
    review["review_match_correct"] = ""
    review["review_grade_plausible"] = ""
    review["review_notes"] = ""
    review.to_csv(HERE / "transfer_label_pilot_review.csv", index=False)

    # Leak-safe baseline modeling table. Identifiers and all post-move outcome columns
    # are deliberately absent; raw category columns can be encoded in a train-only pipeline.
    career_exact = c[c._precision_day].drop_duplicates("candidate_event_id")
    c_by_id = career_exact.set_index("candidate_event_id", drop=False)
    s["_season"] = s["season"].astype(str).str.replace("-", "/", regex=False)
    s["_pid"] = pd.to_numeric(s.player_id, errors="coerce")
    s["_team"] = pd.to_numeric(s.team_id, errors="coerce")
    s["_minutes"] = pd.to_numeric(s.minutes_played, errors="coerce")
    s["_quality"] = pd.to_numeric(s.pos_avg_percentile_rank, errors="coerce")
    s.loc[s._quality.isna(), "_quality"] = pd.to_numeric(s.loc[s._quality.isna(), "avg_percentile_rank"], errors="coerce")
    numeric = ["avg_rating", "goals_p90", "xg_p90", "assists_p90", "xa_p90", "chances_created_p90",
               "passes_p90", "pass_acc", "progressive_passes_p90", "dribbles_p90", "tackles_p90",
               "interceptions_p90", "clearances_p90", "aerial_pct", "recoveries_p90"]
    for col in numeric:
        s[col] = pd.to_numeric(s[col], errors="coerce")
    rows = []
    for _, r in l[l.label_status.eq("graded_proxy")].iterrows():
        event = c_by_id.loc[r.career_event_id] if r.career_event_id in c_by_id.index else None
        if event is None:
            continue
        pre = s[(s._pid == float(event.player_id)) & (s._team == float(event.from_team_id)) &
                (s._season == r.pre_season)]
        if pre.empty:
            continue
        eligible = pre[pd.to_numeric(pre.minutes_played, errors="coerce") >= 450]
        if not eligible.empty:
            pre = eligible
        feats = {"transfer_year": pd.to_datetime(r.thoi_gian_den_doi).year,
                 "transfer_month": pd.to_datetime(r.thoi_gian_den_doi).month,
                 "origin_club": r.doi_chuyen_di, "destination_club": r.doi_chuyen_den,
                 "position": pre.position.mode().iloc[0] if pre.position.notna().any() else "Unknown",
                 "pre_minutes": r.pre_minutes, "pre_quality_percentile": r.pre_quality_percentile,
                 "pre_avg_rating": pd.to_numeric(pre.avg_rating, errors="coerce").mean()}
        for col in numeric:
            if col == "avg_rating":
                continue
            feats[f"pre_{col}"] = pd.to_numeric(pre[col], errors="coerce").mean()
        event_year = pd.to_datetime(r.thoi_gian_den_doi).year
        # Date-ordered, non-overlapping folds; all later records remain outside training.
        feats["split"] = "train" if event_year <= 2023 else ("validation" if event_year == 2024 else "test")
        feats["target_transfer_grade"] = r.label_grade_0_100
        rows.append(feats)
    model = pd.DataFrame(rows)
    model.to_csv(HERE / "transfer_training_model_ready.csv", index=False)
    data_dict = {
        "feature_columns": [x for x in model.columns if x not in ("split", "target_transfer_grade")],
        "target_column": "target_transfer_grade", "split_column": "split",
        "split_definition": "train: transfer year <= 2023; validation: 2024; test: 2025 and later",
        "excluded_fields": ["player name/id", "career event id", "grade components", "post season", "post minutes", "post percentile", "all label status/provenance fields"],
        "limitations": ["Rows are limited to the 253 exact-match graded pilot transfers.",
                        "No transfer-fee, wage, age, injury, tactical-fit, or squad-need evidence is available in this table.",
                        "Team names and position are categorical and require encoding fitted on train only.",
                        "Target is the current performance proxy, not causal transfer value."]}
    (HERE / "transfer_training_model_ready_dictionary.json").write_text(json.dumps(data_dict, indent=2), encoding="utf-8")

    report = {
        "source_transfer_rows": len(t),
        "exact_career_event_labels": int(l.label_status.ne("no_exact_career_event_match").sum()),
        "graded_proxy_rows": int(l.label_status.eq("graded_proxy").sum()),
        "reconciliation_reason_counts": diag.reconciliation_reason.value_counts().to_dict(),
        "pilot_review_rows": len(review),
        "pilot_review_graded_by_band": review[review.label_status.eq("graded_proxy")].review_sample_stratum.value_counts().to_dict(),
        "model_ready_rows": len(model), "model_ready_split_counts": model.split.value_counts().to_dict(),
        "files": ["transfer_match_reconciliation.csv", "transfer_label_pilot_review.csv",
                  "transfer_training_model_ready.csv", "transfer_training_model_ready_dictionary.json"],
        "cautions": ["The reconciliation suggestions are for review only and do not modify grades.",
                     "No human review verdict has been filled in automatically.",
                     "Chronological test set is small; report uncertainty and do not claim broad validity."]}
    (HERE / "transfer_training_preparation_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
