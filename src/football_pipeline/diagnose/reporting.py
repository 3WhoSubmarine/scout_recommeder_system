"""Serialize diagnosis outputs for analysts and downstream notebooks."""

from __future__ import annotations

import csv
from pathlib import Path

import duckdb


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_parquet_tables(report_dir: Path, destination_dir: Path,
                         table_names: tuple[str, ...]) -> None:
    destination_dir.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as db:
        for name in table_names:
            source = (report_dir / f"{name}.csv").as_posix().replace("'", "''")
            destination = (destination_dir / f"{name}.parquet").as_posix().replace("'", "''")
            db.execute(
                f"COPY (SELECT * FROM read_csv('{source}', header=true)) "
                f"TO '{destination}' (FORMAT parquet, COMPRESSION zstd)"
            )
