"""Train the historical position models, or replay the legacy snapshot experiment.

Without --execute-training this command audits the datasets and label coverage.
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             mean_absolute_error, mean_squared_error, r2_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent.parent / "PlayerElo_data"
FIT_PATH = DATA / "derived" / "big5_transfer_fit_train.csv"
GAP_PATH = DATA / "derived" / "big5_weak_starter_train.csv"
SEED = 42

COACH_AXES = ["coach_possession", "coach_chance_creation", "coach_attacking",
              "coach_dribbling", "coach_pressing_duels", "coach_discipline"]
STYLE_AXES = ["possession", "chance_creation", "attacking", "dribbling",
              "pressing_duels", "discipline"]
FIT_NUMERIC = [
    "player_age", "player_elo", "player_value_eur", "source_club_elo",
    "target_club_elo", "target_minus_source_elo",
    "target_role_player_count_top20", "target_role_elo_mean_top20",
    "target_role_elo_top3_mean", "target_role_elo_max", "target_coach_count",
    "target_coach_elo", *COACH_AXES,
    *(f"source_style_{axis}" for axis in STYLE_AXES),
    *(f"target_style_{axis}" for axis in STYLE_AXES),
]
FIT_CATEGORICAL = ["player_position", "source_league", "target_league", "same_league"]
PRIOR_NUMERIC = ["prior_2025_26_minutes", "prior_2025_26_rating",
                 "prior_2025_26_goals", "prior_2025_26_assists"]
PRIOR_CATEGORICAL = ["prior_2025_26_role"]
GAP_NUMERIC = [
    "team_elo", "observed_top_player_count", "observed_top_player_elo_mean",
    "observed_top_player_elo_max", "target_coach_count", "target_coach_elo",
    *COACH_AXES, *(f"club_style_{axis}" for axis in STYLE_AXES),
]
GAP_CATEGORICAL = ["league", "role", "roster_position_proxy"]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_features(frame, numeric, categorical):
    result = frame[numeric + categorical].copy()
    for name in numeric:
        result[name] = pd.to_numeric(result[name], errors="coerce")
    for name in categorical:
        result[name] = result[name].fillna("missing").astype(str)
    return result


def preprocessing(numeric, categorical, scale):
    numeric_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True,
                                              keep_empty_features=True))]
    if scale:
        numeric_steps.append(("scale", StandardScaler(with_mean=False)))
    return ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), numeric),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="missing",
                                      keep_empty_features=True)),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])


def regression_metrics(y, predicted):
    return {"n": int(len(y)),
            "mae": float(mean_absolute_error(y, predicted)),
            "rmse": float(np.sqrt(mean_squared_error(y, predicted))),
            "r2": float(r2_score(y, predicted)) if len(y) > 1 else None}


def ranking_correlation(frame, predicted):
    pairs = frame[["player_id", "label_score"]].copy()
    pairs["prediction"] = predicted
    correlations = []
    for _, group in pairs.groupby("player_id"):
        if len(group) >= 3 and group["label_score"].nunique() > 1 and group["prediction"].nunique() > 1:
            value = group["label_score"].corr(group["prediction"], method="spearman")
            if pd.notna(value):
                correlations.append(float(value))
    return {"players": len(correlations),
            "mean_spearman": float(np.mean(correlations)) if correlations else None}


def classification_metrics(y, probability):
    order = np.argsort(-probability)
    top = order[:min(10, len(order))]
    positives = int(np.sum(y))
    return {"n": int(len(y)), "positives": positives,
            "average_precision": float(average_precision_score(y, probability)),
            "brier": float(brier_score_loss(y, probability)),
            "precision_at_10": float(np.mean(y[top])) if len(top) else None,
            "recall_at_10": float(np.sum(y[top]) / positives) if positives else None}


def checked_inputs():
    fit = pd.read_csv(FIT_PATH)
    gap = pd.read_csv(GAP_PATH)
    required_fit = set(FIT_NUMERIC + FIT_CATEGORICAL + PRIOR_NUMERIC + PRIOR_CATEGORICAL
                       + ["label_score", "player_id", "split", "label_endpoint"])
    required_gap = set(GAP_NUMERIC + GAP_CATEGORICAL
                       + ["label_weak_starter", "club_id", "split"])
    assert required_fit <= set(fit.columns), sorted(required_fit - set(fit.columns))
    assert required_gap <= set(gap.columns), sorted(required_gap - set(gap.columns))
    assert set(fit["split"]) == {"train", "validation", "test"}
    assert set(gap["split"]) == {"train", "validation", "test"}
    assert fit.groupby("player_id")["split"].nunique().max() == 1
    assert gap.groupby("club_id")["split"].nunique().max() == 1
    print(json.dumps({
        "status": "inputs_checked_no_training",
        "fit_rows": len(fit), "fit_players": int(fit["player_id"].nunique()),
        "fit_with_prior_stats": int(fit["prior_2025_26_minutes"].notna().sum()),
        "gap_rows": len(gap), "gap_clubs": int(gap["club_id"].nunique()),
        "gap_positives": int(gap["label_weak_starter"].astype(str).str.lower().eq("true").sum()),
    }, indent=2))
    return fit, gap


def ridge_model(alpha):
    return Ridge(alpha=alpha)


def regressor_model(leaves, min_child):
    return LGBMRegressor(n_estimators=350, learning_rate=0.05,
                         num_leaves=leaves, min_child_samples=min_child,
                         reg_lambda=5.0, random_state=SEED, n_jobs=4,
                         verbosity=-1)


def train_fit(frame, output):
    numeric, categorical = FIT_NUMERIC, FIT_CATEGORICAL
    features = prepare_features(frame, numeric, categorical)
    target = pd.to_numeric(frame["label_score"], errors="raise")
    train = frame["split"] == "train"
    valid = frame["split"] == "validation"
    test = frame["split"] == "test"
    baseline = np.full(int(valid.sum()), float(target[train].mean()))
    validation = {"mean_baseline": regression_metrics(target[valid], baseline)}
    candidates = []
    for alpha in (1.0, 10.0, 100.0):
        candidates.append((f"ridge_alpha_{alpha:g}", True, ridge_model(alpha)))
    for leaves, min_child in ((15, 50), (31, 100)):
        candidates.append((f"lightgbm_leaves_{leaves}_min_{min_child}",
                           False, regressor_model(leaves, min_child)))
    specs = {}
    for name, scale, estimator in candidates:
        model = Pipeline([("preprocess", preprocessing(numeric, categorical, scale)),
                          ("model", clone(estimator))])
        model.fit(features.loc[train], target.loc[train])
        predicted = model.predict(features.loc[valid])
        validation[name] = regression_metrics(target.loc[valid], predicted)
        specs[name] = (scale, estimator)
    best_name = min(specs, key=lambda name: validation[name]["mae"])
    scale, estimator = specs[best_name]
    best = Pipeline([("preprocess", preprocessing(numeric, categorical, scale)),
                     ("model", clone(estimator))])
    best.fit(features.loc[train | valid], target.loc[train | valid])
    test_pred = np.clip(best.predict(features.loc[test]), 0, 100)
    test_rows = frame.loc[test].copy()
    metrics = {"validation": validation, "selected": best_name,
               "test": regression_metrics(target.loc[test], test_pred),
               "test_ranking": ranking_correlation(test_rows, test_pred),
               "test_by_endpoint": {}}
    for endpoint in sorted(test_rows["label_endpoint"].unique()):
        mask = test_rows["label_endpoint"].eq(endpoint).to_numpy()
        metrics["test_by_endpoint"][endpoint] = regression_metrics(
            target.loc[test].to_numpy()[mask], test_pred[mask])
    joblib.dump(best, output / "transfer_fit_core.joblib")

    enriched_numeric = numeric + PRIOR_NUMERIC
    enriched_categorical = categorical + PRIOR_CATEGORICAL
    enriched_features = prepare_features(frame, enriched_numeric, enriched_categorical)
    enriched = Pipeline([("preprocess", preprocessing(enriched_numeric,
                                                      enriched_categorical, False)),
                         ("model", regressor_model(15, 50))])
    enriched.fit(enriched_features.loc[train | valid], target.loc[train | valid])
    enriched_pred = np.clip(enriched.predict(enriched_features.loc[test]), 0, 100)
    linked = test_rows["prior_2025_26_minutes"].notna().to_numpy()
    if linked.any():
        linked_y = target.loc[test].to_numpy()[linked]
        metrics["linked_test_subset"] = {
            "core": regression_metrics(linked_y, test_pred[linked]),
            "enriched": regression_metrics(linked_y, enriched_pred[linked]),
        }
    joblib.dump(enriched, output / "transfer_fit_enriched_diagnostic.joblib")
    test_rows["predicted_core"] = test_pred
    test_rows["predicted_enriched"] = enriched_pred
    test_rows[["player_id", "target_club_id", "label_score", "label_endpoint",
               "predicted_core", "predicted_enriched"]].to_csv(
                   output / "transfer_fit_test_predictions.csv", index=False)
    return metrics


def logistic_model(weight):
    return LogisticRegression(C=1.0, class_weight=weight, solver="liblinear",
                              max_iter=1000, random_state=SEED)


def classifier_model():
    return LGBMClassifier(n_estimators=180, learning_rate=0.05,
                          num_leaves=7, max_depth=3, min_child_samples=15,
                          reg_lambda=5.0, random_state=SEED, n_jobs=4,
                          verbosity=-1)


def train_gap(frame, output):
    features = prepare_features(frame, GAP_NUMERIC, GAP_CATEGORICAL)
    target = frame["label_weak_starter"].astype(str).str.lower().eq("true").astype(int)
    dev = frame["split"] != "test"
    test = frame["split"] == "test"
    dev_features, dev_target = features.loc[dev].reset_index(drop=True), target.loc[dev].reset_index(drop=True)
    groups = frame.loc[dev, "club_id"].reset_index(drop=True)
    candidates = [
        ("logistic_unweighted", True, logistic_model(None)),
        ("logistic_balanced", True, logistic_model("balanced")),
        ("lightgbm_shallow", False, classifier_model()),
    ]
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    oof_metrics = {}
    specs = {}
    for name, scale, estimator in candidates:
        oof = np.full(len(dev_target), np.nan)
        for train_index, valid_index in cv.split(dev_features, dev_target, groups):
            model = Pipeline([("preprocess", preprocessing(GAP_NUMERIC, GAP_CATEGORICAL, scale)),
                              ("model", clone(estimator))])
            model.fit(dev_features.iloc[train_index], dev_target.iloc[train_index])
            oof[valid_index] = model.predict_proba(dev_features.iloc[valid_index])[:, 1]
        assert np.isfinite(oof).all()
        oof_metrics[name] = classification_metrics(dev_target.to_numpy(), oof)
        specs[name] = (scale, estimator)
    best_name = max(specs, key=lambda name: (oof_metrics[name]["average_precision"],
                                              -oof_metrics[name]["brier"]))
    scale, estimator = specs[best_name]
    best = Pipeline([("preprocess", preprocessing(GAP_NUMERIC, GAP_CATEGORICAL, scale)),
                     ("model", clone(estimator))])
    best.fit(features.loc[dev], target.loc[dev])
    test_probability = best.predict_proba(features.loc[test])[:, 1]
    test_target = target.loc[test].to_numpy()
    prevalence = float(target.loc[dev].mean())
    metrics = {"cv": oof_metrics, "selected": best_name,
               "test": classification_metrics(test_target, test_probability),
               "test_prevalence_baseline": classification_metrics(
                   test_target, np.full(len(test_target), prevalence))}
    joblib.dump(best, output / "weak_starter_classifier.joblib")
    test_rows = frame.loc[test].copy()
    test_rows["predicted_probability"] = test_probability
    test_rows[["club_id", "role", "label_weak_starter", "predicted_probability"]].to_csv(
        output / "weak_starter_test_predictions.csv", index=False)
    return metrics


def main(execute):
    fit, gap = checked_inputs()
    if not execute:
        return
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = DATA / "models" / f"run_{timestamp}"
    output.mkdir(parents=True, exist_ok=False)
    results = {"created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "seed": SEED,
               "data_sha256": {"fit": sha256(FIT_PATH), "gap": sha256(GAP_PATH)},
               "fit_feature_columns": FIT_NUMERIC + FIT_CATEGORICAL,
               "fit_prior_feature_columns": PRIOR_NUMERIC + PRIOR_CATEGORICAL,
               "gap_feature_columns": GAP_NUMERIC + GAP_CATEGORICAL}
    results["transfer_fit"] = train_fit(fit, output)
    results["weak_starter"] = train_gap(gap, output)
    (output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Training complete: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute-training", action="store_true",
                        help="Actually fit models and write artifacts (requires prior user confirmation)")
    workflow = parser.add_mutually_exclusive_group()
    workflow.add_argument("--snapshot", action="store_true",
                          help="Replay the original pooled snapshot models")
    workflow.add_argument("--coverage-aware", action="store_true",
                          help="Compare pooled position models with independent heads and football rules")
    workflow.add_argument("--tune", action="store_true",
                          help="Run exhaustive forward validation tuning on the coverage-aware dataset")
    parser.add_argument("--logistic-only", action="store_true",
                        help="Skip XGBoost candidates in the position experiment")
    args = parser.parse_args()
    if args.snapshot:
        main(args.execute_training)
    else:
        if args.tune:
            from tune_position_models import run
        elif args.coverage_aware:
            from train_pooled_positions import run
        else:
            from train_position_models import run

        run(args.execute_training, allow_xgboost=not args.logistic_only)
