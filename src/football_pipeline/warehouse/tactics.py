"""Build tactics tables for the canonical warehouse."""

from __future__ import annotations

from pathlib import Path

import duckdb
import yaml


def build_tactical_tables(db: duckdb.DuckDBPyConnection, project: Path) -> None:
    brief = yaml.safe_load((project / "configs/tactical_brief_example.yaml").read_text(
        encoding="utf-8"))
    db.execute("""CREATE OR REPLACE TABLE tactical_profiles (
        profile_id VARCHAR, team_id VARCHAR, manager_id VARCHAR,
        as_of_date DATE, scenario_id VARCHAR, brief_type VARCHAR,
        evidence_status VARCHAR, profile_version INTEGER)""")
    scenario = brief["primary_scenario"]
    db.execute("INSERT INTO tactical_profiles VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
               [brief["brief_id"], "fotmob:team:9825", "fotmob:manager:24011",
                brief["effective_as_of"], scenario["id"], brief["brief_type"],
                brief["evidence_status"], brief["version"]])
    db.execute("""CREATE OR REPLACE TABLE role_requirements (
        profile_id VARCHAR, scenario_id VARCHAR, slot VARCHAR,
        broad_role VARCHAR, duty VARCHAR, evidence_status VARCHAR)""")
    for slot in scenario.get("role_slots") or []:
        for duty in slot.get("duties") or []:
            db.execute("INSERT INTO role_requirements VALUES (?, ?, ?, ?, ?, ?)",
                       [brief["brief_id"], scenario["id"], slot["slot"],
                        slot["broad_role"], duty, slot["evidence"]])
    db.execute("""CREATE OR REPLACE TABLE tactical_observations (
        manager_id VARCHAR, team_id VARCHAR, observed_on DATE, dimension VARCHAR,
        value VARCHAR, evidence_status VARCHAR, source_sha256 VARCHAR)""")
