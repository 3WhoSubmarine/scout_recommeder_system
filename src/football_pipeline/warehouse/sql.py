"""Small SQL helpers shared by warehouse builders."""

from __future__ import annotations

from pathlib import Path

import duckdb


def quote_sql_string(value: object) -> str:
    """Quote a SQL string literal; identifiers must still come from trusted code."""
    return "'" + str(value).replace("'", "''") + "'"


def table_from_csv(db: duckdb.DuckDBPyConnection, table: str, path: Path,
                   projection: str) -> None:
    db.execute(
        f"CREATE OR REPLACE TABLE {table} AS SELECT {projection} "
        f"FROM read_csv({quote_sql_string(path)}, header=true, all_varchar=true)"
    )
