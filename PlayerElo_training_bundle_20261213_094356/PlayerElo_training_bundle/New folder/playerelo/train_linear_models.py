"""Fit one transfer score regression and eleven historical squad-gap classifiers."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from build_position_training import COVERAGE_OUTPUT, POSITIONS
from train_models import (DATA, FIT_CATEGORICAL, FIT_NUMERIC, FIT_PATH, prepare_features,
                          ranking_correlation, regression_metrics, sha256)
from train_pooled_positions import PREDICTION_KEYS, metrics_by_role, probability_prior, role_priors
from train_position_models import (describe_split, feature_columns, load_dataset, make_estimator,
                                   make_pipeline, numeric_pipeline, probability)


SCORE_NUMERIC = [name for name in FIT_NUMERIC if name != "target_minus_source_elo"]
GAP_MODEL = "logistic_0.1"


def score_metrics(y, predicted):
    result = regression_metrics(y, predicted)
    nonzero = y.ne(0).to_numpy()
    result["mape_percent"] = (
        float(np.mean(np.abs((y.to_numpy()[nonzero] - predicted[nonzero]) / y.to_numpy()[nonzero])) * 100)
        if nonzero.any() else None
    )
    result["mape_n"] = int(nonzero.sum())
    return result


def transfer_scores(frame, directory):
    features = prepare_features(frame, SCORE_NUMERIC, FIT_CATEGORICAL)
    train = frame.split.ne("test")
    test = frame.loc[~train]
    numeric = [name for name in SCORE_NUMERIC if name != "player_value_eur"]
    model = Pipeline([
        ("features", ColumnTransformer([
            ("numeric", numeric_pipeline(), numeric),
            ("market_value", numeric_pipeline(log_counts=True), ["player_value_eur"]),
            ("categories", OneHotEncoder(drop="first", handle_unknown="ignore"), FIT_CATEGORICAL),
        ], sparse_threshold=0)),
        ("nonconstant", VarianceThreshold()),
        ("regression", LinearRegression()),
    ]).fit(features.loc[train], frame.loc[train, "label_score"])
    predictions = model.predict(features.loc[~train])
    joblib.dump(model, directory / "linear_regression.joblib")
    test[["player_id", "source_club_id", "target_club_id", "label_endpoint", "label_score"]].assign(
        predicted_score=predictions).to_csv(directory / "test_predictions.csv", index=False)
    return {
        "estimator": "ordinary_least_squares",
        "target": "label_score (PlayerElo snapshot)",
        "features": SCORE_NUMERIC + FIT_CATEGORICAL,
        "development_rows": int(train.sum()), "development_players": int(frame.loc[train, "player_id"].nunique()),
        "test_players": int(test.player_id.nunique()),
        "transformed_nonconstant_fields": int(model.named_steps["regression"].n_features_in_),
        "design_rank": int(model.named_steps["regression"].rank_),
        "test": score_metrics(test.label_score, predictions),
        "test_development_mean": score_metrics(
            test.label_score, np.full(len(test), frame.loc[train, "label_score"].mean())),
        "test_by_endpoint": {
            name: score_metrics(test.loc[mask, "label_score"], predictions[mask])
            for name in sorted(test.label_endpoint.unique())
            for mask in [test.label_endpoint.eq(name).to_numpy()]
        },
        "test_within_player_ranking": ranking_correlation(test, predictions),
        "test_prediction_range": [float(predictions.min()), float(predictions.max())],
        "data_sha256": sha256(FIT_PATH),
    }


def squad_gaps(frame, directory, class_weight=None, data_path=COVERAGE_OUTPUT / "squad_gap.csv"):
    labeled = frame.loc[frame.label.notna()]
    dev = labeled.loc[labeled.split.isin(["train", "validation"])]
    test = labeled.loc[labeled.split.eq("test")]
    numeric, categorical = feature_columns("squad_gap", coverage_aware=True)
    features = numeric + categorical
    predictions = np.full(len(test), np.nan)
    support = {}
    for role in POSITIONS:
        fit = dev.loc[dev.position.eq(role)]
        if fit.label.nunique() != 2:
            raise ValueError(f"{role} needs positive and negative development labels.")
        mask = test.position.eq(role).to_numpy()
        estimator = make_estimator(GAP_MODEL).set_params(class_weight=class_weight)
        model = make_pipeline("squad_gap", estimator, coverage_aware=True)
        model.fit(fit[features], fit.label.astype(int))
        if mask.any():
            predictions[mask] = probability(model, test.loc[mask, features])
        joblib.dump(model, directory / f"{role}.joblib")
        support[role] = {"development_rows": len(fit), "development_positives": int(fit.label.sum())}
    baseline = probability_prior(role_priors(dev), dev, test)
    test[PREDICTION_KEYS].assign(probability=predictions, prevalence_baseline=baseline).to_csv(
        directory / "test_predictions.csv", index=False)
    return {
        "estimator": "independent_logistic_regression", "C": 0.1, "class_weight": class_weight,
        "sampling": "all eligible labeled rows, no resampling",
        "features": features, "development_support": support, "split_audit": describe_split(frame),
        "test": metrics_by_role(test, predictions), "test_prevalence_baseline": metrics_by_role(test, baseline),
        "data_sha256": sha256(data_path),
    }


def run_balanced_half_gap(execute):
    frame = load_dataset("squad_gap", COVERAGE_OUTPUT, coverage_aware=True)
    eligible = frame.label.notna()
    old_positive = int(frame.label.sum())
    # Integer comparison includes exactly half, without rounding a fractional rate.
    frame.loc[eligible, "label"] = (
        2 * frame.loc[eligible, "observed_weak_matches"] >= frame.loc[eligible, "observed_role_matches"]
    ).astype(int)
    print(frame.groupby("split").label.agg(["count", "sum"]).to_string())
    if not execute:
        return

    parent = DATA / "models"
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / datetime.now(timezone.utc).strftime("run_gap_half_balanced_%Y%m%dT%H%M%S%fZ")
    with TemporaryDirectory(dir=parent) as staging:
        output = Path(staging) / "run"
        output.mkdir()
        dataset = output / "squad_gap_half.csv"
        frame.to_csv(dataset, index=False)
        models = output / "squad_gap"
        models.mkdir()
        result = squad_gaps(frame, models, class_weight="balanced", data_path=dataset)
        result["label_rule"] = "at least half of usable matches strictly below the historical benchmark"
        result["eligibility_rule"] = "unchanged: valid benchmark and at least three usable matches"
        result["previous_positives"] = old_positive
        (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        output.rename(destination)
    print(f"Training complete: {destination}")


def run(execute):
    fit = pd.read_csv(FIT_PATH)
    if (set(fit.split) != {"train", "validation", "test"}
            or not fit.groupby("player_id").split.nunique().eq(1).all()
            or not fit.label_score.between(0, 100).all()):
        raise ValueError("Transfer scores need valid labels and player-disjoint split assignments.")
    gap = load_dataset("squad_gap", COVERAGE_OUTPUT, coverage_aware=True)
    development = gap.loc[gap.split.isin(["train", "validation"]) & gap.label.notna()]
    if not development.groupby("position").label.nunique().reindex(POSITIONS).eq(2).all():
        raise ValueError("Each squad-gap position needs both classes in development.")
    print("Inputs checked: one OLS transfer score model and eleven logistic squad-gap models.")
    if not execute:
        return

    parent = DATA / "models"
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / datetime.now(timezone.utc).strftime("run_linear_%Y%m%dT%H%M%S%fZ")
    with TemporaryDirectory(dir=parent) as staging:
        output = Path(staging) / "run"
        transfer_dir, gap_dir = output / "transfer_fit", output / "squad_gap"
        transfer_dir.mkdir(parents=True)
        gap_dir.mkdir()
        results = {"transfer_fit": transfer_scores(fit, transfer_dir), "squad_gap": squad_gaps(gap, gap_dir)}
        (output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        output.rename(destination)
    print(f"Training complete: {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute-training", action="store_true")
    parser.add_argument("--balanced-half-gap", action="store_true",
                        help="Fit only the eleven historical squad-gap models with a 50%% label threshold.")
    args = parser.parse_args()
    workflow = run_balanced_half_gap if args.balanced_half_gap else run
    workflow(args.execute_training)
