"""Audit the frozen offline import without modifying raw objects."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .offline_import import COLLECTIONS


def audit_import(workspace: Path, raw_root: Path, snapshot_id: str,
                 verify_every_object_hash: bool = False) -> dict:
    manifest = raw_root / "raw_manifest.jsonl"
    rows = [json.loads(line) for line in manifest.open("r", encoding="utf-8")
            if line.strip()]
    selected = [row for row in rows if row["snapshot_id"] == snapshot_id]
    source_counts = {name: (1 if (workspace / path).is_file() else
                            sum(p.is_file() for p in (workspace / path).rglob("*")))
                     for name, (path, _, _) in COLLECTIONS.items()}
    imported_counts = Counter(row["collection"] for row in selected)
    missing = []
    size_mismatch = []
    seen_sources = set()
    for row in selected:
        source_key = row["source_path"]
        if source_key in seen_sources:
            raise ValueError(f"duplicate source path in snapshot: {source_key}")
        seen_sources.add(source_key)
        object_path = raw_root / row["raw_object"]
        if not object_path.is_file():
            missing.append(row["raw_object"])
        elif object_path.stat().st_size != row["size_bytes"]:
            size_mismatch.append(row["raw_object"])
    objects = {row["sha256"]: raw_root / row["raw_object"] for row in selected}
    hash_mismatch = []
    if verify_every_object_hash:
        for digest, path in objects.items():
            if not path.is_file():
                continue
            check = hashlib.sha256()
            with path.open("rb") as file:
                for chunk in iter(lambda: file.read(1024 * 1024), b""):
                    check.update(chunk)
            if check.hexdigest() != digest:
                hash_mismatch.append(str(path))
    return {
        "audited_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "snapshot_id": snapshot_id,
        "manifest_records": len(selected),
        "unique_objects": len(objects),
        "source_counts": source_counts,
        "imported_counts": dict(imported_counts),
        "collection_count_match": all(imported_counts[name] == count
                                      for name, count in source_counts.items()),
        "missing_objects": len(missing),
        "size_mismatch_objects": len(size_mismatch),
        "hash_verification": "full" if verify_every_object_hash else "verified_during_copy",
        "hash_mismatch_objects": len(hash_mismatch),
        "unknown_fetched_at": sum(row["fetched_at_status"] == "unknown" for row in selected),
        "unreadable_payloads": sum(row["parse_status"] == "unreadable" for row in selected),
        "missing_source_entity_id": dict(Counter(row["entity_type"] for row in selected
                                                  if not row["source_entity_id"])),
        "status": "pass" if not (missing or size_mismatch or hash_mismatch)
                  and all(imported_counts[name] == count
                          for name, count in source_counts.items()) else "fail",
    }
