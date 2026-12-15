# Scout recommender system — offline pilot

The pilot uses an Arsenal decision date of 2025-07-01. It is a technical dataset and analyst tactical scenario, not an approved recruitment recommendation. Historical manager tenure, roster publication timing and transfer events are unverified.

## Run locally

From the repository root:

```powershell
uv sync --offline
uv run --offline football validate-request --file configs/request_example.json
uv run --offline football audit-import --snapshot-id legacy_2026_11
uv run --offline football pilot-local
uv run --offline football preprocess --snapshot-id legacy_2026_11
uv run --offline football audit-canonical --snapshot-id legacy_2026_11
uv run --offline football diagnose-offline --snapshot-id legacy_2026_11
```

The frozen local snapshot is already imported. To reconstruct it in another checkout, run `uv run --offline football ingest-local --snapshot-id legacy_2026_11` first, with the legacy files present at the configured paths. The import is content addressed and records source paths, hashes and capture time where available in `data/raw/raw_manifest.jsonl`. It does not infer capture time from filesystem modification time.

Large provider crawls, player-profile databases, local DuckDB/Parquet files, and generated CSV reports are excluded from Git. A clean clone needs the source data supplied locally before the offline ingest/build commands can run. Do not commit provider credentials or raw crawled records.

`preprocess` builds DuckDB and Parquet tables from the frozen manifest and local profile payloads. It writes a build report and data dictionary in `reports/phase2/`. `audit-canonical` checks keys, joins, date ranges and feature cutoff, writes an identity review queue, and records the phase 2 gate. The schema and table grain are described in `configs/canonical_schema.yaml`.

`diagnose-offline` builds a research-only depth allocation, scope EDA tables, candidate universe and marginal-depth examples. Its input roster is retrospective and unverified. Read `reports/phase3/phase3_summary.md` and `phase3_gate.json` before interpreting any rows. There is no assessed tactical fit, quality gap or transfer eligibility.

## Data layout

```text
configs/                         pilot scope, schema, policies and analyst brief
src/football_pipeline/
  contracts/                     request validation
  ingest/                        import, source pilot, queue and manifest audit
  warehouse/                     snapshot staging, domain builders, audit and export
  diagnose/                       input loading, allocation, research pool and reports
data/raw/                         immutable content addressed objects and manifest
data/staging/                     generated provider parsing output
data/processed/                   canonical Parquet tables by snapshot
data/catalog.duckdb               queryable current build
data/quarantine/                  rejected invalid career intervals
reports/phase1/                   source coverage and source gate
reports/phase2/                   build, quality, leakage and gate reports
reports/phase3/                   research-only diagnosis and source tables
```

The current offline build has structural integrity, but its phase 2 gate is `blocked_for_recommendations`. Career memberships are retrospective, 328 cross-provider mappings await review, manager tenures and verified transfers are absent, and match detail coverage is sparse. The rate table is descriptive and unshrunk; no role peer benchmark or fitted model is available. See `reports/phase2/phase2_summary.md` and `../IMPLEMENTATION_CHECKLIST.md` for the remaining work.
