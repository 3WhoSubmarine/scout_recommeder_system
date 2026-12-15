"""Foundation CLI. Pipeline stages are added after their data gates are built."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import __version__
from .contracts.request import validate_request


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="football")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("validate-request", help="Validate the foundation request contract")
    check.add_argument("--file", type=Path, required=True)
    local = sub.add_parser("ingest-local", help="Import existing raw files without network access")
    local.add_argument("--workspace", type=Path, default=None)
    local.add_argument("--snapshot-id", required=True)
    local.add_argument("--collection", action="append")
    local.add_argument("--limit", type=int, default=None)
    sub.add_parser("pilot-local", help="Measure the two-club offline source pilot")
    sub.add_parser("queue-status", help="Show persisted fetch queue and daily usage")
    audit = sub.add_parser("audit-import", help="Check imported raw manifest and objects")
    audit.add_argument("--snapshot-id", required=True)
    audit.add_argument("--full-hash", action="store_true")
    preprocess = sub.add_parser("preprocess", help="Build canonical tables from a frozen snapshot")
    preprocess.add_argument("--snapshot-id", required=True)
    canonical_audit = sub.add_parser(
        "audit-canonical", help="Check canonical keys, joins and cutoff"
    )
    canonical_audit.add_argument("--snapshot-id", required=True)
    depth = sub.add_parser("diagnose-offline", help="Build research-only depth diagnosis")
    depth.add_argument("--snapshot-id", required=True)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[2]
    if args.command == "validate-request":
        try:
            request = validate_request(args.file, root)
        except (OSError, json.JSONDecodeError, ValueError) as error:
            parser.exit(2, f"invalid request: {error}\n")
        print(json.dumps({"status": "valid", "request_id": request["request_id"],
                          "as_of_date": request["as_of_date"],
                          "manager_tenure_verification": request["manager"]["tenure_verification"]},
                         ensure_ascii=False))
    elif args.command == "ingest-local":
        from .ingest.offline_import import import_snapshot

        workspace = args.workspace or root.parent
        result = import_snapshot(workspace, root / "data", args.snapshot_id,
                                 set(args.collection) if args.collection else None,
                                 args.limit)
        print(json.dumps(result, ensure_ascii=False))
    elif args.command == "pilot-local":
        from .ingest.local_pilot import build_pilot

        result = build_pilot(root.parent, root / "reports" / "phase1")
        print(json.dumps(result, ensure_ascii=False))
    elif args.command == "queue-status":
        from .ingest.queue import FetchQueue

        result = FetchQueue(root / "data" / "staging" / "fetch_queue.sqlite").status()
        print(json.dumps(result, ensure_ascii=False))
    elif args.command == "audit-import":
        from .ingest.audit_import import audit_import

        result = audit_import(root.parent, root / "data" / "raw",
                              args.snapshot_id, args.full_hash)
        destination = root / "reports" / "phase1" / "import_audit.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                               encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False))
        if result["status"] != "pass":
            return 1
    elif args.command == "preprocess":
        from .warehouse.build import build_canonical

        result = build_canonical(root, args.snapshot_id)
        destination = root / "reports" / "phase2" / "build_report.json"
        destination.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                               encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False))
    elif args.command == "audit-canonical":
        from .warehouse.audit import audit_canonical

        result = audit_canonical(root, args.snapshot_id)
        print(json.dumps(result, ensure_ascii=False))
        if result["structural_status"] != "pass":
            return 1
    elif args.command == "diagnose-offline":
        from .diagnose.depth_diagnosis import run_offline_depth

        result = run_offline_depth(root, args.snapshot_id)
        print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

