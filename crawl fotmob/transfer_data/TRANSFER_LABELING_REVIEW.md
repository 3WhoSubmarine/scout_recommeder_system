# Transfer label pilot review

## What was prepared

`big5_transfers_training_labels.csv` retains every row in the supplied transfer file. Grades are populated only for strict, day-precision matches on normalized player name, origin club, destination club, and arrival date. Missing evidence is recorded as a status, never converted to a zero grade.

The current proxy is:

`0.50 × post-transfer positional percentile + 0.25 × clip(50 + post percentile − pre percentile, 0, 100) + 0.25 × min(100, 100 × post minutes / 3000)`

It grades the player's first available completed Big Five season at the destination, as of 15 December 2026. For the latest year, 2026/27 is ongoing and is not used as a completed outcome.

## Pilot check

- 2,811 transfers were retained.
- 703 have an exact career event match; 253 have enough Big Five outcome and baseline evidence for a grade.
- Of the ungraded rows, 2,108 have no exact player/club/date match, 164 have fewer than 900 post-move minutes, 137 lack an eligible prior baseline, and 149 have no completed destination season in the cache.
- A deterministic 62-row review sample is in `transfer_label_pilot_review.csv`: 10 each from low, middle, and high grade bands, plus up to 8 examples of each ungraded status. The review decision fields are intentionally blank for human verification.
- The first 30 graded examples were inspected against their stored career-event match and pre/post season metrics. The sample behaves as the formula specifies. This checks internal consistency, not independent truth: the source career history and season stats come from the same cached data provider.

## Match coverage diagnosis

`transfer_match_reconciliation.csv` classifies each transfer:

- 703 exact normalized player/club/date matches.
- 197 rows have the player and club pair in career data but a different date. The suggested nearest date is for manual checking only; some differences are hundreds of days and may be a different event.
- 1,805 have a same-name career entry but no exact normalized origin/destination pair. The file lists career club names for that player so a reviewer can identify possible aliases or a different transfer path.
- 106 have no normalized player-name match in the career cache.

Do not bulk accept the date or club suggestions. Correct a row only after comparing the underlying player career record and transfer source. Team aliases can be added to a maintained alias map; name-only or broad fuzzy joins are unsafe because common names and loan returns can create false matches.

## Model-ready table

`transfer_training_model_ready.csv` contains only the 253 graded rows and uses these chronological folds:

- Train: transfer years through 2023 (111 rows)
- Validation: 2024 (67 rows)
- Test: 2025 onward (75 rows)

All model predictors are from the transfer date or the prior origin-club season. The target is `target_transfer_grade`; the `split` field assigns the fold. Player IDs/names and post-transfer measures are omitted. Categorical fields must be encoded using a pipeline fitted on train only. See `transfer_training_model_ready_dictionary.json`.

This is a small pilot. Keep the test set untouched until model choices are fixed, report uncertainty, and do not claim the result generalizes to all transfers. For the full project, expand profile/career coverage and manually reconcile aliases before retraining.

## What this label does not measure

The grade is a performance-and-participation proxy, not a causal verdict on transfer value. Available data do not establish transfer fee, wages, injuries, tactical fit, or the destination squad's positional need. Those require separate sourced evidence and explicitly defined targets/features. They must not be inferred from missing Big Five minutes, since the player's appearances may be in cups or leagues outside the chosen scope.
