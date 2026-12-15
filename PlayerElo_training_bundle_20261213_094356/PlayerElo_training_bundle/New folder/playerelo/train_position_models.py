"""Train an independent binary classifier for each task and lineup position."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler

from build_position_training import OUTPUT, POSITIONS, ROOT, SEASON_STATS, TEAM_STATS


SEED = 42
VALIDATION_START = pd.Timestamp("2024-07-01")
TEST_START = pd.Timestamp("2025-07-01")
TASKS = ("transfer_fit", "squad_gap")
ROLE_NUMERIC = ("target_position_match_share", "target_position_distinct_starters",
                "target_position_lead_share", "target_position_rating")


def feature_columns(task, coverage_aware=False):
    prefixes = ("source", "target") if task == "transfer_fit" else ("target",)
    numeric = list(ROLE_NUMERIC)
    categorical = []
    for prefix in prefixes:
        numeric.extend(f"{prefix}_{name}" for name in ("matches", "coach_matches", "coach_elo", *TEAM_STATS))
        numeric.extend(f"{prefix}_coach_{name}" for name in TEAM_STATS)
        categorical.extend((f"{prefix}_league", f"{prefix}_coach_formation"))
    if task == "transfer_fit":
        numeric.extend(("player_prior_starts", "player_prior_rating", "player_prior_position_starts"))
        numeric.extend(f"player_season_{key}" for key in SEASON_STATS)
        categorical.extend(("player_prior_role", "transfer_half"))
    if coverage_aware:
        numeric.extend(("target_prior_xi_coverage", "target_prior_position_coverage",
                        "target_prior_xi_distinct_players", "target_position_minutes_depth",
                        "target_position_minutes_coverage"))
        if task == "transfer_fit":
            numeric.extend(("player_prior_position_minutes", "player_prior_role_share"))
        else:
            numeric.extend(("prior_position_weak_match_rate", "prior_position_rated_matches"))
    return numeric, categorical


def split_by_date(frame):
    date, maturity = frame.decision_date, frame.label_end
    train = (date < VALIDATION_START) & (maturity <= VALIDATION_START)
    validation = date.ge(VALIDATION_START) & date.lt(TEST_START) & maturity.le(TEST_START)
    test = date.ge(TEST_START)
    return np.select([train, validation, test], ["train", "validation", "test"], default="purged")


def load_dataset(task, dataset_dir=OUTPUT, coverage_aware=False):
    path = dataset_dir / f"{task}.csv"
    if not path.is_file():
        flag = " --coverage-aware" if coverage_aware else ""
        raise FileNotFoundError(f"{path} is missing. Run build_position_training.py{flag} first.")
    data = pd.read_csv(path, parse_dates=["decision_date", "label_end"],
                       dtype={"event_id": str, "target_id": str})
    expected = set(POSITIONS)
    if (set(data.position) != expected or data.duplicated(["event_id", "position"]).any()
            or not data.groupby("event_id").position.size().eq(len(expected)).all()
            or not data.groupby("event_id").decision_date.nunique().eq(1).all()
            or not data.groupby("event_id").label_end.nunique().eq(1).all()
            or not data.label_end.gt(data.decision_date).all()
            or not data.label.dropna().isin([0, 1]).all()):
        raise ValueError(f"{task}: invalid event, date, or label records")
    numeric, categorical = feature_columns(task, coverage_aware)
    for column in numeric:
        data[column] = pd.to_numeric(data[column], errors="raise").replace([np.inf, -np.inf], np.nan)
    for column in categorical:
        data[column] = data[column].astype(object).where(data[column].notna(), np.nan)
    data["split"] = split_by_date(data)
    return data


def counts(rows):
    labels = rows.label.dropna()
    return {"rows": len(rows), "labeled": len(labels), "positive": int(labels.sum()),
            "prevalence": float(labels.mean()) if len(labels) else None}


def describe_split(data):
    partitions = ("train", "validation", "test", "purged")
    return {split: {
        "events": int(part.event_id.nunique()),
        "cohorts": sorted(part.cohort.unique()),
        "events_by_destination_league": {str(k): int(v) for k, v in
                                         part.drop_duplicates("event_id").target_league.value_counts().items()},
        "positions": {role: counts(part.loc[part.position.eq(role)]) for role in POSITIONS},
    } for split in partitions for part in [data.loc[data.split.eq(split)]]}


def feature_transformers(task, coverage_aware=False):
    numeric, categorical = feature_columns(task, coverage_aware)
    counts_columns = [name for name in numeric if name.endswith(("_matches", "_starts", "_starters", "_minutes"))
                      or name == "target_prior_xi_distinct_players"]
    continuous = [name for name in numeric if name not in counts_columns]
    return [
        ("continuous", numeric_pipeline(), continuous),
        ("counts", numeric_pipeline(log_counts=True), counts_columns),
        ("categories", Pipeline([
            ("missing", SimpleImputer(strategy="constant", fill_value="__missing__", keep_empty_features=True)),
            ("encode", OneHotEncoder(min_frequency=5, handle_unknown="infrequent_if_exist")),
        ]), categorical),
    ]


def make_pipeline(task, model, coverage_aware=False):
    return Pipeline([
        ("features", ColumnTransformer(feature_transformers(task, coverage_aware))),
        ("classifier", model),
    ])


def numeric_pipeline(log_counts=False):
    steps = [("log", FunctionTransformer(np.log1p))] if log_counts else []
    steps.extend([
        ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
        ("scale", RobustScaler(quantile_range=(10, 90))),
    ])
    return Pipeline(steps)


def make_estimator(name):
    if name == "empirical_prior":
        return DummyClassifier(strategy="prior")
    if name == "shallow_xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(n_estimators=120, max_depth=2, learning_rate=0.04,
                             min_child_weight=5, reg_lambda=10, n_jobs=2,
                             eval_metric="logloss", random_state=SEED)
    return LogisticRegression(C=float(name.split("_")[-1]), max_iter=2000, random_state=SEED)


def probability(model, features):
    if 1 not in model.classes_:
        return np.zeros(len(features))
    return model.predict_proba(features)[:, list(model.classes_).index(1)]


def metrics(y, predictions):
    if not len(y):
        return None
    return {"n": len(y), "positive": int(y.sum()),
            "average_precision": float(average_precision_score(y, predictions))
            if y.nunique() == 2 else None,
            "brier": float(brier_score_loss(y, predictions)),
            "log_loss": float(log_loss(y, predictions, labels=[0, 1]))}


def train_position(task, data, role, output, allow_xgboost, coverage_aware=False):
    rows = data.loc[data.position.eq(role) & data.label.notna()]
    train = rows.loc[rows.split.eq("train")]
    validation = rows.loc[rows.split.eq("validation")]
    test = rows.loc[rows.split.eq("test")]
    dev = pd.concat([train, validation])
    if dev.empty:
        return {"status": "no_development_labels"}, None
    feature_lists = feature_columns(task, coverage_aware)
    columns = feature_lists[0] + feature_lists[1]
    selected = "logistic_0.1"
    scores = {}
    if dev.label.nunique() < 2:
        selected = "empirical_prior"
    elif (train.label.nunique() == 2 and validation.label.nunique() == 2
          and validation.label.value_counts().min() >= 5):
        candidates = ["logistic_0.1", "logistic_0.5"]
        if allow_xgboost and train.label.value_counts().min() >= 30:
            candidates.append("shallow_xgboost")
        for name in candidates:
            model = make_pipeline(task, make_estimator(name), coverage_aware)
            model.fit(train[columns], train.label.astype(int))
            scores[name] = metrics(validation.label, probability(model, validation[columns]))
        selected = min(scores, key=lambda name: scores[name]["log_loss"])
    if selected not in scores and not train.empty and not validation.empty:
        estimator = selected if train.label.nunique() == 2 else "empirical_prior"
        model = make_pipeline(task, make_estimator(estimator), coverage_aware)
        model.fit(train[columns], train.label.astype(int))
        scores[estimator] = metrics(validation.label, probability(model, validation[columns]))
    model = make_pipeline(task, make_estimator(selected), coverage_aware)
    model.fit(dev[columns], dev.label.astype(int))
    joblib.dump(model, output / f"{role}.joblib")
    predictions = (test[["event_id", "decision_date", "target_id", "target_league", "position", "label"]]
                   .assign(probability=probability(model, test[columns])) if len(test) else None)
    return {
        "status": "prior_only_single_class" if selected == "empirical_prior" else "trained",
        "selected": selected, "validation": scores, "development": counts(dev),
        "test": metrics(test.label, predictions.probability) if predictions is not None else None,
        "test_prior_baseline": metrics(test.label, np.full(len(test), dev.label.mean())),
    }, predictions


def run(execute=False, allow_xgboost=True):
    datasets = {task: load_dataset(task) for task in TASKS}
    audit = {task: describe_split(data) for task, data in datasets.items()}
    for task, splits in audit.items():
        print(f"{task}: " + ", ".join(f"{key}={val['events']} events" for key, val in splits.items()))
        for role in POSITIONS:
            support = [splits[key]["positions"][role] for key in ("train", "validation", "test")]
            print(f"  {role}: " + " / ".join(f"{row['positive']} positive of {row['labeled']}" for row in support))
    (OUTPUT / "split_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    if not execute:
        return

    parent = ROOT / "PlayerElo_data" / "models"
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / datetime.now(timezone.utc).strftime("run_positions_%Y%m%dT%H%M%S%fZ")
    with TemporaryDirectory(dir=parent) as staging:
        # Use the staging directory on this filesystem for an atomic publish.
        output = Path(staging) / "run"
        output.mkdir()
        result = {"validation_start": str(VALIDATION_START.date()), "test_start": str(TEST_START.date()),
                  "sampling": "all eligible observations at natural prevalence", "seed": SEED,
                  "split_audit": audit, "tasks": {}}
        for task, data in datasets.items():
            task_dir = output / task
            task_dir.mkdir()
            numeric, categorical = feature_columns(task)
            result["tasks"][task] = {
                "data_sha256": hashlib.sha256((OUTPUT / f"{task}.csv").read_bytes()).hexdigest(),
                "numeric_features": numeric, "categorical_features": categorical, "positions": {},
            }
            predictions = []
            for role in POSITIONS:
                record, rows = train_position(task, data, role, task_dir, allow_xgboost)
                result["tasks"][task]["positions"][role] = record
                if rows is not None:
                    predictions.append(rows)
            if predictions:
                pd.concat(predictions, ignore_index=True).to_csv(task_dir / "test_predictions.csv", index=False)
        (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        output.rename(destination)
    print(f"Training complete: {destination}")
