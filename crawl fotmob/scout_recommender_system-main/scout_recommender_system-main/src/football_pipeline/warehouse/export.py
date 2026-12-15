"""Write canonical tables and build metadata artifacts."""

from __future__ import annotations

import csv
from pathlib import Path

import duckdb

from .sql import quote_sql_string


def export_tables(db: duckdb.DuckDBPyConnection, processed: Path,
                  tables: list[str]) -> dict[str, int]:
    counts = {}
    for table in tables:
        path = processed / f"{table}.parquet"
        db.execute(f"COPY {table} TO {quote_sql_string(path)} "
                   "(FORMAT parquet, COMPRESSION zstd)")
        counts[table] = db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
    return counts


def export_quarantine(db: duckdb.DuckDBPyConnection, quarantine: Path) -> int:
    quarantine.mkdir(parents=True, exist_ok=True)
    destination = quarantine / "invalid_membership_intervals.parquet"
    db.execute(f"COPY invalid_membership_intervals TO {quote_sql_string(destination)} "
               "(FORMAT parquet, COMPRESSION zstd)")
    return int(db.execute("SELECT count(*) FROM invalid_membership_intervals").fetchone()[0])


def write_data_dictionary(db: duckdb.DuckDBPyConnection, tables: list[str],
                          destination: Path) -> None:
    fields = ["table", "field", "duckdb_type", "nullable", "description"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for table in tables:
            for name, dtype, nullable, *_ in db.execute(f"DESCRIBE {table}").fetchall():
                writer.writerow({"table": table, "field": name,
                                 "duckdb_type": dtype, "nullable": nullable,
                                 "description": "see schema and source contract"})
