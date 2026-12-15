"""Extract cached FotMob career spells into auditable transfer candidates.

This reads the project's existing content-addressed player-page cache. It does
not make network requests. Transfer rows remain candidates until joined to a
Big Five league season and independently reviewed.

Run from any directory:
    python "extract_career_history.py"

Optional paths can be supplied when the cache is elsewhere:
    python "extract_career_history.py" --manifest PATH --raw-root PATH
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
PROJECT = HERE / "scout_recommender_system-main" / "scout_recommender_system-main"
DEFAULT_MANIFEST = PROJECT / "data" / "raw" / "raw_manifest.jsonl"
DEFAULT_RAW_ROOT = PROJECT / "data" / "raw"
DEFAULT_OUTPUT = HERE / "transfer_data"
COLLECTION = "big5_player_pages"

SPELL_FIELDS = [
    "player_id", "player_name", "spell_number", "team_id", "team_name",
    "start_date", "start_date_precision", "start_date_raw", "end_date",
    "end_date_precision", "end_date_raw", "transfer_type_text",
    "transfer_type_key", "snapshot_id", "source_path", "source_sha256",
    "captured_at", "raw_object",
]
EVENT_FIELDS = [
    "candidate_event_id", "player_id", "player_name", "from_team_id",
    "from_team_name", "to_team_id", "to_team_name", "effective_date",
    "effective_date_precision", "effective_date_raw", "from_end_date",
    "from_end_date_precision", "reported_transfer_type", "transfer_class",
    "gap_days_if_exact", "snapshot_id", "source_path", "source_sha256",
    "captured_at", "raw_object",
]


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        return str(value.get("text") or value.get("label") or value.get("name") or "")
    return str(value)


def _type_parts(value: Any) -> tuple[str, str]:
    if isinstance(value, dict):
        text = _as_text(value)
        key = _as_text(value.get("key") or value.get("id") or value.get("type"))
        return text, key
    return _as_text(value), ""


def _date_value(value: Any) -> tuple[str, str]:
    """Return normalized date and precision without inventing day precision."""
    if value is None or value == "":
        return "", "unknown"
    if isinstance(value, (int, float)):
        stamp = float(value)
        # Career payloads may encode UTC milliseconds or seconds.
        if abs(stamp) > 100_000_000_000:
            stamp /= 1000
        try:
            return datetime.fromtimestamp(stamp, timezone.utc).date().isoformat(), "day"
        except (OverflowError, OSError, ValueError):
            return "", "invalid"

    raw = str(value).strip()
    if re.fullmatch(r"\d{4}", raw):
        return raw, "year"
    if re.fullmatch(r"\d{4}-\d{2}", raw):
        try:
            date.fromisoformat(raw + "-01")
            return raw, "month"
        except ValueError:
            return "", "invalid"
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return parsed.date().isoformat(), "day"
    except ValueError:
        pass
    try:
        parsed_date = date.fromisoformat(raw[:10])
        return parsed_date.isoformat(), "day"
    except ValueError:
        return "", "invalid"


def _profile_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Accept both the project's normalized envelope and a raw page response."""
    if isinstance(payload.get("player_page_data"), dict):
        return payload, payload["player_page_data"]
    page_props = (payload.get("props") or {}).get("pageProps") or {}
    data = page_props.get("data") or page_props
    if not isinstance(data, dict):
        return payload, {}
    return payload, data


def _career_entries(data: dict[str, Any]) -> list[dict[str, Any]]:
    history = data.get("careerHistory") or {}
    career_items = history.get("careerItems") or {}
    senior = career_items.get("senior") or {}
    entries = senior.get("teamEntries") or []
    return [entry for entry in entries if isinstance(entry, dict)]


def _classify_transfer(text: str) -> str:
    value = text.casefold()
    if "loan" in value and ("return" in value or "back" in value):
        return "loan_return"
    if "loan" in value:
        return "loan"
    if "free agent" in value or "free transfer" in value:
        return "free_agent_or_free_transfer"
    if "retired" in value:
        return "retirement_or_exit"
    return "unclassified"


def _read_manifest(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"manifest not found: {path}")
    with path.open("r", encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    return [row for row in records if row.get("collection") == COLLECTION]


def _load_records(manifest_rows: list[dict[str, Any]], raw_root: Path
                  ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Counter]:
    root = raw_root.resolve()
    spells: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    audit: Counter = Counter()
    seen_players: set[str] = set()

    for record in manifest_rows:
        audit["profile_records"] += 1
        rel = Path(str(record.get("raw_object") or ""))
        source_file = (root / rel).resolve()
        if root not in source_file.parents:
            audit["unsafe_or_missing_object_path"] += 1
            continue
        if not source_file.is_file():
            audit["missing_raw_objects"] += 1
            continue
        try:
            with source_file.open("r", encoding="utf-8") as stream:
                payload = json.load(stream)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            audit["unreadable_profiles"] += 1
            continue
        if not isinstance(payload, dict):
            audit["unexpected_profile_roots"] += 1
            continue

        envelope, data = _profile_payload(payload)
        player_id = str(envelope.get("player_id") or data.get("id") or "").strip()
        player_name = str(envelope.get("player_name") or data.get("name") or "").strip()
        if not player_id:
            audit["profiles_missing_player_id"] += 1
            continue
        if player_id in seen_players:
            audit["duplicate_player_profiles"] += 1
            continue
        seen_players.add(player_id)

        entries = _career_entries(data)
        if not entries:
            audit["profiles_without_senior_team_entries"] += 1
            continue

        capture_time = (envelope.get("html_fetched_at") or record.get("fetched_at") or "")
        raw_sha = str(record.get("sha256") or "")
        source_path = str(record.get("source_path") or "")
        raw_object = str(record.get("raw_object") or "")
        parsed: list[dict[str, Any]] = []
        for index, entry in enumerate(entries):
            team_id = str(entry.get("teamId") or "").strip()
            team_name = str(entry.get("team") or entry.get("teamName") or "").strip()
            start, start_precision = _date_value(entry.get("startDate"))
            end, end_precision = _date_value(entry.get("endDate"))
            type_text, type_key = _type_parts(entry.get("transferType"))
            if not team_id:
                audit["spells_missing_team_id"] += 1
                continue
            row = {
                "player_id": player_id, "player_name": player_name,
                "team_id": team_id, "team_name": team_name,
                "start_date": start, "start_date_precision": start_precision,
                "start_date_raw": _as_text(entry.get("startDate")),
                "end_date": end, "end_date_precision": end_precision,
                "end_date_raw": _as_text(entry.get("endDate")),
                "transfer_type_text": type_text, "transfer_type_key": type_key,
                "snapshot_id": str(record.get("snapshot_id") or ""),
                "source_path": source_path, "source_sha256": raw_sha,
                "captured_at": str(capture_time), "raw_object": raw_object,
                "_source_index": index,
            }
            parsed.append(row)

        # Chronology is preferred where start dates exist. Missing-date entries
        # retain their source order and do not generate dated transfer events.
        parsed.sort(key=lambda row: (
            row["start_date"] == "", row["start_date"] or "",
            row["_source_index"],
        ))
        for number, row in enumerate(parsed, 1):
            spell = {key: row.get(key, "") for key in SPELL_FIELDS}
            spell["spell_number"] = number
            spells.append(spell)
            audit["career_spells"] += 1
            if row["start_date_precision"] in {"unknown", "invalid"}:
                audit["spells_without_usable_start_date"] += 1

        for previous, current in zip(parsed, parsed[1:]):
            if previous["team_id"] == current["team_id"]:
                audit["same_team_adjacent_spells"] += 1
                continue
            if not current["start_date"]:
                audit["transitions_without_destination_start_date"] += 1
                continue
            raw_type = current["transfer_type_text"]
            identity = "|".join((player_id, previous["team_id"], current["team_id"],
                                 current["start_date"], current["start_date_precision"]))
            event_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
            gap_days = ""
            if (previous["end_date_precision"] == "day"
                    and current["start_date_precision"] == "day"):
                gap_days = (date.fromisoformat(current["start_date"])
                            - date.fromisoformat(previous["end_date"])).days
            candidates.append({
                "candidate_event_id": event_id, "player_id": player_id,
                "player_name": player_name,
                "from_team_id": previous["team_id"],
                "from_team_name": previous["team_name"],
                "to_team_id": current["team_id"],
                "to_team_name": current["team_name"],
                "effective_date": current["start_date"],
                "effective_date_precision": current["start_date_precision"],
                "effective_date_raw": current["start_date_raw"],
                "from_end_date": previous["end_date"],
                "from_end_date_precision": previous["end_date_precision"],
                "reported_transfer_type": raw_type,
                "transfer_class": _classify_transfer(raw_type),
                "gap_days_if_exact": gap_days,
                "snapshot_id": current["snapshot_id"],
                "source_path": current["source_path"],
                "source_sha256": current["source_sha256"],
                "captured_at": current["captured_at"],
                "raw_object": current["raw_object"],
            })
            audit["transfer_candidates"] += 1
            audit[f"transfer_class:{_classify_transfer(raw_type)}"] += 1

    return spells, candidates, audit


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    records = _read_manifest(args.manifest)
    spells, candidates, audit = _load_records(records, args.raw_root)
    _write_csv(args.output_dir / "career_spells.csv", SPELL_FIELDS, spells)
    _write_csv(args.output_dir / "career_transfer_candidates.csv", EVENT_FIELDS, candidates)
    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "collection": COLLECTION,
        "manifest": str(args.manifest.resolve()),
        "raw_root": str(args.raw_root.resolve()),
        "spell_rows": len(spells),
        "transfer_candidate_rows": len(candidates),
        "limitations": [
            "Candidates are inferred from adjacent career-history team spells.",
            "This output does not independently verify a transfer or league scope.",
            "Month/year dates retain month precision; no exact day is invented.",
            "Capture timestamps do not establish when the source first published a fact.",
        ],
        "audit": dict(sorted(audit.items())),
    }
    (args.output_dir / "career_history_audit.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"spell_rows": len(spells),
                      "transfer_candidate_rows": len(candidates),
                      "audit": dict(sorted(audit.items()))}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
