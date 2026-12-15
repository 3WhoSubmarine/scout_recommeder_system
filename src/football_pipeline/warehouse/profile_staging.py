"""Extract stable player identities and dated career spells from frozen objects."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


def _date(value: object) -> str:
    text = str(value or "")[:10]
    return text if len(text) == 10 and text[4] == "-" and text[7] == "-" else ""


def _write_header(file, fields):
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    return writer


def stage_profiles(raw_root: Path, manifest_rows: list[dict], staging: Path) -> dict:
    staging.mkdir(parents=True, exist_ok=True)
    player_fields = ["player_id", "provider_id", "name", "birth_date", "position_snapshot",
                     "source_fetched_at", "source_path", "raw_sha256", "dob_missing_reason"]
    membership_fields = ["membership_id", "player_id", "team_id", "team_name", "start_date",
                         "end_date", "membership_type", "reported_transfer_type",
                         "ownership_status", "observed_at", "source_path", "raw_sha256",
                         "date_quality"]
    transfer_fields = ["candidate_event_id", "player_id", "destination_team_id",
                       "effective_date", "reported_type", "verification_status",
                       "observed_at", "source_path", "raw_sha256"]
    team_fields = ["team_id", "team_name", "source_path"]
    profiles = [r for r in manifest_rows if r["collection"] == "big5_player_pages"]
    counts = {"profiles": 0, "memberships": 0, "transfer_candidates": 0,
              "missing_dob": 0, "invalid_player_id": 0}
    seen_players = set()
    seen_memberships = set()
    team_names = {}
    with (staging / "players.csv").open("w", encoding="utf-8", newline="") as pf, \
         (staging / "memberships.csv").open("w", encoding="utf-8", newline="") as mf, \
         (staging / "transfer_candidates.csv").open("w", encoding="utf-8", newline="") as tf:
        players = _write_header(pf, player_fields)
        members = _write_header(mf, membership_fields)
        transfers = _write_header(tf, transfer_fields)
        for record in sorted(profiles, key=lambda item: item["source_path"]):
            with (raw_root / record["raw_object"]).open("r", encoding="utf-8") as file:
                payload = json.load(file)
            pid = str(payload.get("player_id") or "")
            if not pid.isdigit() or int(pid) <= 0:
                counts["invalid_player_id"] += 1
                continue
            if pid in seen_players:
                raise ValueError(f"duplicate FotMob player ID: {pid}")
            seen_players.add(pid)
            data = payload.get("player_page_data") or {}
            dob = _date((data.get("birthDate") or {}).get("utcTime"))
            if not dob:
                counts["missing_dob"] += 1
            position = ((data.get("positionDescription") or {}).get("primaryPosition") or {}) \
                .get("label") or ""
            players.writerow({"player_id": f"fotmob:player:{pid}", "provider_id": pid,
                              "name": payload.get("player_name") or data.get("name") or "",
                              "birth_date": dob, "position_snapshot": position,
                              "source_fetched_at": payload.get("html_fetched_at") or "",
                              "source_path": record["source_path"],
                              "raw_sha256": record["sha256"],
                              "dob_missing_reason": "not_available" if not dob else ""})
            counts["profiles"] += 1
            career = (data.get("careerHistory") or {}).get("careerItems") or {}
            senior = (career.get("senior") or {}).get("teamEntries") or []
            for spell in senior:
                tid = str(spell.get("teamId") or "")
                if not tid.isdigit() or int(tid) <= 0:
                    continue
                team_id = f"fotmob:team:{tid}"
                team_name = spell.get("team") or ""
                team_names.setdefault(team_id, (team_name, record["source_path"]))
                start, end = _date(spell.get("startDate")), _date(spell.get("endDate"))
                kind = (spell.get("transferType") or {}).get("text") or ""
                membership_type = "loan_registration" if "on loan" in kind.lower() \
                    else "registration_unspecified"
                identity = "|".join((pid, tid, start, end, kind))
                mid = hashlib.sha256(identity.encode()).hexdigest()[:24]
                if mid in seen_memberships:
                    continue
                seen_memberships.add(mid)
                members.writerow({"membership_id": mid,
                                  "player_id": f"fotmob:player:{pid}",
                                  "team_id": team_id, "team_name": team_name,
                                  "start_date": start, "end_date": end,
                                  "membership_type": membership_type,
                                  "reported_transfer_type": kind,
                                  "ownership_status": "unknown",
                                  "observed_at": payload.get("html_fetched_at") or "",
                                  "source_path": record["source_path"],
                                  "raw_sha256": record["sha256"],
                                  "date_quality": "reported" if start else "missing_start"})
                counts["memberships"] += 1
                if start:
                    transfers.writerow({"candidate_event_id": mid,
                                        "player_id": f"fotmob:player:{pid}",
                                        "destination_team_id": team_id,
                                        "effective_date": start,
                                        "reported_type": kind,
                                        "verification_status": "career_history_unverified",
                                        "observed_at": payload.get("html_fetched_at") or "",
                                        "source_path": record["source_path"],
                                        "raw_sha256": record["sha256"]})
                    counts["transfer_candidates"] += 1
    with (staging / "team_names.csv").open("w", encoding="utf-8", newline="") as file:
        writer = _write_header(file, team_fields)
        for team_id, (team_name, source_path) in sorted(team_names.items()):
            writer.writerow({"team_id": team_id, "team_name": team_name,
                             "source_path": source_path})
    counts["teams_from_career"] = len(team_names)
    return counts
