"""Evaluate shared logistic models and independent heads on identical position rows."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.sparse import csr_matrix, hstack
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from build_position_training import COVERAGE_OUTPUT, POSITIONS, ROOT
from train_position_models import (
    SEED, TASKS, TEST_START, VALIDATION_START, describe_split, feature_columns,
    feature_transformers, load_dataset, metrics, numeric_pipeline, probability, train_position,
)


RULE = {"transfer_fit": "player_prior_role_share", "squad_gap": "prior_position_weak_match_rate"}
DEVIATIONS = {
    "transfer_fit": (RULE["transfer_fit"], "target_position_match_share", "target_position_rating"),
    "squad_gap": (RULE["squad_gap"], "target_position_match_share", "target_position_minutes_depth"),
}
POOL_C = (0.03, 0.1, 0.5)
DEVIATION_SCALE = 0.35
PREDICTION_KEYS = ["event_id", "decision_date", "target_id", "target_league", "position", "label"]


class PositionDeviations(TransformerMixin, BaseEstimator):
    """Block of per-role slopes with a stronger L2 penalty than shared slopes."""

    def __init__(self, features, scale):
        self.features = features
        self.scale = scale

    def fit(self, frame, y=None):
        self.numeric_ = numeric_pipeline().fit(frame[list(self.features)])
        return self

    def transform(self, frame):
        x = self.numeric_.transform(frame[list(self.features)]) * self.scale
        position = frame["position"].to_numpy()
        return hstack([csr_matrix(x * (position == role)[:, None]) for role in POSITIONS], format="csr")


def pooled_pipeline(task, c, deviation_scale=DEVIATION_SCALE, intercept_scale=1.0):
    transformers = feature_transformers(task, coverage_aware=True)
    transformers.extend([
        ("position_intercepts", OneHotEncoder(categories=[list(POSITIONS)]), ["position"]),
        ("position_deviations", PositionDeviations(DEVIATIONS[task], deviation_scale),
         ["position", *DEVIATIONS[task]]),
    ])
    return Pipeline([
        ("features", ColumnTransformer(transformers, transformer_weights={"position_intercepts": intercept_scale})),
        ("classifier", LogisticRegression(C=c, max_iter=2000, random_state=SEED)),
    ])


def metrics_by_role(frame, predictions):
    if not np.isfinite(predictions).all():
        raise ValueError("Predictions are missing for one or more evaluation rows")
    per_position = {}
    for role in POSITIONS:
        rows = frame.position.eq(role).to_numpy()
        per_position[role] = metrics(frame.loc[rows, "label"], predictions[rows])
    summary = {}
    for name in ("average_precision", "brier", "log_loss"):
        values = [m[name] for m in per_position.values() if m is not None and m[name] is not None]
        summary[name] = mean(values) if values else None
        summary[f"{name}_positions"] = len(values)
    return {"macro": summary, "positions": per_position}


def role_priors(frame):
    by_role = frame.groupby("position").label.agg(["sum", "size"])
    return ((by_role["sum"] + 0.5) / (by_role["size"] + 1)).to_dict()


def probability_prior(priors, fit, frame):
    fallback = (fit.label.sum() + 0.5) / (len(fit) + 1)
    return frame.position.map(priors).fillna(fallback).to_numpy()


def rule_predictions(task, fit, evaluation):
    # Score with one pre-decision football variable and calibrate it on earlier data.
    # A shared nonnegative slope keeps the rule monotone within each position.
    feature = RULE[task]
    priors = role_priors(fit)
    centers = fit.groupby("position")[feature].mean()

    def components(frame):
        prior = probability_prior(priors, fit, frame)
        center = frame.position.map(centers)
        return logit(prior), (frame[feature] - center).fillna(0).to_numpy()

    intercept, delta = components(fit)
    slope = 0.0
    if np.any(delta):
        fitted = minimize_scalar(
            lambda weight: log_loss(fit.label, expit(intercept + weight * delta), labels=[0, 1])
            + 0.001 * weight ** 2,
            bounds=(0, 10), method="bounded",
        )
        slope = float(fitted.x)
    intercept, delta = components(evaluation)
    return expit(intercept + slope * delta), slope


def compare(task, data, task_dir, allow_xgboost):
    labeled = data.loc[data.label.notna()]
    train = labeled.loc[labeled.split.eq("train")]
    validation = labeled.loc[labeled.split.eq("validation")]
    test = labeled.loc[labeled.split.eq("test")]
    dev = pd.concat([train, validation])
    numeric, categorical = feature_columns(task, coverage_aware=True)
    features = [*numeric, *categorical, "position"]
    if any(frame.empty for frame in (train, validation, test)) or train.label.nunique() < 2:
        raise ValueError(f"{task} needs labeled train, validation and test sets")
    scores = {}
    for c in POOL_C:
        model = pooled_pipeline(task, c).fit(train[features], train.label.astype(int))
        scores[c] = metrics_by_role(validation, probability(model, validation[features]))
    selected = min(scores, key=lambda c: scores[c]["macro"]["log_loss"])
    model = pooled_pipeline(task, selected).fit(dev[features], dev.label.astype(int))
    joblib.dump(model, task_dir / "pooled_logistic.joblib")
    predictions = test[PREDICTION_KEYS].copy()
    predictions["pooled_logistic"] = probability(model, test[features])
    predictions["prevalence_baseline"] = probability_prior(role_priors(dev), dev, test)
    predictions["football_rule"], slope = rule_predictions(task, dev, test)
    rule_validation, _ = rule_predictions(task, train, validation)

    heads_dir = task_dir / "independent"
    heads_dir.mkdir()
    heads, head_predictions = {}, []
    for position in POSITIONS:
        report, frame = train_position(task, data, position, heads_dir, allow_xgboost, coverage_aware=True)
        heads[position] = report
        if frame is not None:
            head_predictions.append(frame[["event_id", "position", "probability"]])
    heads_frame = pd.concat(head_predictions, ignore_index=True).rename(columns={"probability": "independent"})
    predictions = predictions.merge(heads_frame, on=["event_id", "position"], how="left", validate="one_to_one")
    predictions.to_csv(task_dir / "test_predictions.csv", index=False)
    compared = ("pooled_logistic", "independent", "football_rule", "prevalence_baseline")
    test_metrics = {name: metrics_by_role(predictions, predictions[name].to_numpy()) for name in compared}
    return {"raw_fields": features,
            "selected_pooled_C": selected, "position_deviation_features": DEVIATIONS[task],
            "position_deviation_scale": DEVIATION_SCALE, "pooled_validation": scores,
            "football_rule_feature": RULE[task], "football_rule_final_slope": slope,
            "football_rule_validation": metrics_by_role(validation, rule_validation),
            "independent_heads": heads, "test": test_metrics}


def run(execute=False, allow_xgboost=True):
    data = {task: load_dataset(task, COVERAGE_OUTPUT, coverage_aware=True) for task in TASKS}
    audits = {task: describe_split(frame) for task, frame in data.items()}
    for task, audit in audits.items():
        for split in ("train", "validation", "test"):
            support = audit[split]
            labeled = sum(role["labeled"] for role in support["positions"].values())
            positives = sum(role["positive"] for role in support["positions"].values())
            print(f"{task} {split}: {support['events']} events, {labeled} labels, {positives} positive")
    (COVERAGE_OUTPUT / "split_audit.json").write_text(json.dumps(audits, indent=2) + "\n", encoding="utf-8")
    if not execute:
        return

    parent = ROOT / "PlayerElo_data" / "models"
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / datetime.now(timezone.utc).strftime("run_positions_pooled_%Y%m%dT%H%M%S%fZ")
    result = {"validation_start": str(VALIDATION_START.date()), "test_start": str(TEST_START.date()),
              "seed": SEED, "split_audit": audits, "tasks": {}}
    with TemporaryDirectory(dir=parent) as staging:
        output = Path(staging) / "run"
        output.mkdir()
        for task, frame in data.items():
            task_dir = output / task
            task_dir.mkdir()
            result["tasks"][task] = compare(task, frame, task_dir, allow_xgboost)
            result["tasks"][task]["data_sha256"] = hashlib.sha256(
                (COVERAGE_OUTPUT / f"{task}.csv").read_bytes()).hexdigest()
        (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        output.rename(destination)
    print(f"Training complete: {destination}")
