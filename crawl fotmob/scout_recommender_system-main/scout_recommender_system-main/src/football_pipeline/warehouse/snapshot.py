"""Read manifest-backed snapshot inputs and prepare local staging sidecars."""

from __future__ import annotations

import csv
from pathlib import Path


def frozen_file(raw_root: Path, records: list[dict], collection: str) -> tuple[Path, dict]:
    matches = [row for row in records if row["collection"] == collection]
    if len(matches) != 1:
        raise ValueError(f"expected one frozen input for {collection}, found {len(matches)}")
    return raw_root / matches[0]["raw_object"], matches[0]


def _read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def stage_team_names(staging: Path, fixture_path: Path, team_season_path: Path) -> None:
    path = staging / "team_names.csv"
    rows = _read_csv(path)
    seen = {row["team_id"] for row in rows}
    for row in _read_csv(fixture_path):
        for side in ("home", "away"):
            provider_id = row.get(f"{side}_team_id", "")
            team_id = f"fotmob:team:{provider_id}"
            if provider_id.isdigit() and int(provider_id) > 0 and team_id not in seen:
                rows.append({"team_id": team_id, "team_name": row[f"{side}_team"],
                             "source_path": "frozen_fixture_table"})
                seen.add(team_id)
    for row in _read_csv(team_season_path):
        provider_id = row.get("team_id", "")
        team_id = f"fotmob:team:{provider_id}"
        if provider_id.isdigit() and int(provider_id) > 0 and team_id not in seen:
            rows.append({"team_id": team_id, "team_name": row["team"],
                         "source_path": "frozen_league_team_season_table"})
            seen.add(team_id)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["team_id", "team_name", "source_path"])
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda item: item["team_id"]))


def stage_match_sources(staging: Path, records: list[dict]) -> None:
    fields = ["match_id", "raw_sha256", "fetched_at", "raw_object"]
    with (staging / "match_sources.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for record in records:
            if record["collection"] == "fotmob_matches":
                writer.writerow({"match_id": record["source_entity_id"],
                                 "raw_sha256": record["sha256"],
                                 "fetched_at": record.get("fetched_at") or "",
                                 "raw_object": record["raw_object"]})
