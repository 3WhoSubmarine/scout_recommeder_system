"""Import existing local raw files into a content-addressed, versioned store."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path


COLLECTIONS = {
    "legacy_player_pages": ("New folder/players_json", "fotmob", "player"),
    "big5_player_pages": ("New folder/FotMob_Big5_2021_2027/players", "fotmob", "player"),
    "big5_league_stats": ("New folder/FotMob_Big5_2021_2027/_meta/league_stats", "fotmob", "league_stat"),
    "big5_lineup_ids": ("New folder/FotMob_Big5_2021_2027/_meta/lineup_ids", "fotmob", "lineup_index"),
    "big5_player_urls": ("New folder/FotMob_Big5_2021_2027/_meta/player_urls", "fotmob", "player_url_index"),
    "fotmob_matches": ("New folder/fotmob_data/raw/matches", "fotmob", "match"),
    "fotmob_leagues": ("New folder/fotmob_data/raw/leagues", "fotmob", "league"),
    "playerelo_api": ("New folder/PlayerElo_data/raw", "playerelo", "api_response"),
    "league_player_season_table": ("New folder/FotMob_Big5_2021_2027/_meta/league_player_season_stats.csv", "fotmob", "derived_table"),
    "league_team_season_table": ("New folder/FotMob_Big5_2021_2027/_meta/league_team_season_stats.csv", "fotmob", "derived_table"),
    "fixture_table": ("New folder/fotmob_data/processed/fixtures.csv", "fotmob", "derived_table"),
    "coach_observations_table": ("New folder/PlayerElo_data/derived/coach_match_observations.csv", "mixed", "derived_table"),
    "club_crosswalk_table": ("New folder/PlayerElo_data/derived/big5_club_id_crosswalk.csv", "mixed", "derived_table"),
    "player_crosswalk_table": ("New folder/PlayerElo_data/derived/big5_player_id_crosswalk.csv", "mixed", "derived_table"),
    "legacy_player_season_table": ("Players_database/processed/player_season.csv", "fotmob", "derived_table"),
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _metadata(path: Path, entity_type: str) -> dict:
    if entity_type not in {"player", "match", "league", "api_response"}:
        return {}
    try:
        if path.suffix == ".gz":
            with gzip.open(path, "rt", encoding="utf-8") as file:
                payload = json.load(file)
        else:
            with path.open("r", encoding="utf-8") as file:
                payload = json.load(file)
        if not isinstance(payload, dict):
            return {"parse_status": "unexpected_root"}
        fetched_at = payload.get("fetched_at") or payload.get("html_fetched_at")
        return {
            "source_entity_id": str(payload.get("player_id") or payload.get("match_id")
                                    or (payload.get("validation") or {}).get("match_id")
                                    or payload.get("path") or ""),
            "source_url": payload.get("source_url") or payload.get("url") or "",
            "fetched_at": fetched_at,
            "fetched_at_status": "embedded" if fetched_at else "unknown",
            "payload_schema": payload.get("schema") or "",
            "parse_status": "ok",
        }
    except (OSError, ValueError, gzip.BadGzipFile):
        return {"parse_status": "unreadable", "fetched_at_status": "unknown"}


def import_snapshot(workspace: Path, data_dir: Path, snapshot_id: str,
                    collections: set[str] | None = None, limit: int | None = None) -> dict:
    if not snapshot_id or any(char in snapshot_id for char in "/\\:"):
        raise ValueError("snapshot_id must be a simple nonempty identifier")
    selected = collections or set(COLLECTIONS)
    unknown = selected - COLLECTIONS.keys()
    if unknown:
        raise ValueError(f"unknown collections: {', '.join(sorted(unknown))}")
    raw_root = data_dir / "raw"
    raw_root.mkdir(parents=True, exist_ok=True)
    manifest = raw_root / "raw_manifest.jsonl"
    seen = set()
    if manifest.exists():
        with manifest.open("r", encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)
                if row.get("snapshot_id") == snapshot_id:
                    seen.add((row["source_path"], row["sha256"]))
    counts = {"imported": 0, "already_imported": 0, "unreadable": 0, "files_seen": 0}
    with manifest.open("a", encoding="utf-8", newline="\n") as output:
        for name in sorted(selected):
            relative, provider, entity_type = COLLECTIONS[name]
            source_dir = workspace / relative
            if not source_dir.exists():
                continue
            sources = [source_dir] if source_dir.is_file() else sorted(
                p for p in source_dir.rglob("*") if p.is_file())
            for source in sources:
                if limit is not None and counts["files_seen"] >= limit:
                    return counts
                counts["files_seen"] += 1
                relative_path = source.relative_to(workspace).as_posix()
                content_hash = _sha256(source)
                key = (relative_path, content_hash)
                if key in seen:
                    counts["already_imported"] += 1
                    continue
                object_path = raw_root / "objects" / content_hash[:2] / content_hash
                object_path.parent.mkdir(parents=True, exist_ok=True)
                if not object_path.exists():
                    temporary = object_path.with_name(object_path.name + f".{os.getpid()}.tmp")
                    try:
                        shutil.copyfile(source, temporary)
                        if _sha256(temporary) != content_hash:
                            raise IOError(f"source changed during import: {source}")
                        os.replace(temporary, object_path)
                        object_path.chmod(0o444)
                    finally:
                        temporary.unlink(missing_ok=True)
                metadata = _metadata(source, entity_type)
                source_entity_id = metadata.get("source_entity_id") or ""
                if not source_entity_id:
                    if entity_type == "match":
                        source_entity_id = source.name.split(".", 1)[0]
                    elif entity_type in {"league", "league_stat", "lineup_index",
                                         "player_url_index", "api_response", "derived_table"}:
                        source_entity_id = source.stem
                    elif source.name == "run_report.json":
                        source_entity_id = "run_report"
                row = {
                    "snapshot_id": snapshot_id,
                    "collection": name,
                    "provider": provider,
                    "entity_type": "run_report" if source.name == "run_report.json" else entity_type,
                    "source_path": relative_path,
                    "source_entity_id": source_entity_id,
                    "source_url": metadata.get("source_url", ""),
                    "fetched_at": metadata.get("fetched_at"),
                    "fetched_at_status": metadata.get("fetched_at_status", "unknown"),
                    "effective_period": None,
                    "parser_version": "pending",
                    "permission_basis": "legacy_local_offline_import",
                    "imported_at": _utc_now(),
                    "size_bytes": source.stat().st_size,
                    "sha256": content_hash,
                    "raw_object": object_path.relative_to(raw_root).as_posix(),
                    "parse_status": metadata.get("parse_status", "not_parsed"),
                    "importer_version": "offline-import-v2-metadata",
                    "source_url_status": "known" if metadata.get("source_url") else "unknown_legacy",
                }
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                output.flush()
                seen.add(key)
                counts["imported"] += 1
                if row["parse_status"] == "unreadable":
                    counts["unreadable"] += 1
    return counts
