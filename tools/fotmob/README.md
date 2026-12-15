# FotMob data tooling

This directory contains the project-owned crawler and transfer-history utilities. Provider response caches, player-profile JSON, manifests, and generated CSV/Parquet files are intentionally not versioned. Keep provider access credentials in the `PE_API_KEY` environment variable; never commit them.

The transfer-label scripts consume a local input CSV and local cached FotMob career and season data. Set `BIG5_TRANSFERS_CSV`, `FOTMOB_CAREER_CANDIDATES`, and `FOTMOB_PLAYER_SEASONS` to local file paths before running them, and review their documented limitations before using labels for model training. Generated data files are ignored by Git.
