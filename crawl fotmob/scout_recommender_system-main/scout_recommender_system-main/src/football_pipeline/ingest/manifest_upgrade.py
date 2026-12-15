"""Version an older raw manifest while filling recoverable source keys."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path


def upgrade_manifest(raw_root: Path) -> dict:
    current = raw_root / "raw_manifest.jsonl"
    previous = raw_root / "raw_manifest.v1.jsonl"
    if previous.exists():
        raise FileExistsError("manifest v1 archive already exists; refusing a second migration")
    temporary = raw_root / "raw_manifest.v2.tmp"
    changed = 0
    with current.open("r", encoding="utf-8") as source, temporary.open(
        "w", encoding="utf-8", newline="\n"
    ) as output:
        for line in source:
            row = json.loads(line)
            path = Path(row["source_path"])
            if not row.get("source_entity_id"):
                kind = row["entity_type"]
                if kind == "match":
                    row["source_entity_id"] = path.name.split(".", 1)[0]
                elif kind in {"league", "league_stat", "lineup_index", "player_url_index"}:
                    row["source_entity_id"] = "/".join(path.parts[-3:]).split(".", 1)[0]
                elif kind == "api_response":
                    row["source_entity_id"] = path.stem
                elif kind == "player" and path.name == "run_report.json":
                    row["entity_type"] = "run_report"
                    row["source_entity_id"] = "run_report"
                if row.get("source_entity_id"):
                    changed += 1
            row["source_url_status"] = "known" if row.get("source_url") else "unknown_legacy"
            row["importer_version"] = "offline-import-v2-metadata"
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    shutil.copy2(current, previous)
    os.replace(temporary, current)
    return {"metadata_rows_enriched": changed,
            "previous_manifest": previous.name,
            "current_manifest": current.name}
