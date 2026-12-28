"""Two-stage violating-path model with grouped CV and leave-one-design-out.

Stage 1 estimates whether any paths violate timing. Stage 2 predicts the
positive path count, fitted on log1p(count) among violating rows only. The
reported expected count is P(violation) * predicted positive count.
Reference experiments are excluded from both fitting and evaluation when
mapped-derived inputs are present.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor,
                              GradientBoostingClassifier, GradientBoostingRegressor,
                              HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score,
                             recall_score, roc_auc_score)

import genus_ml_experiment as base


def model_pairs(catboost_threads: int) -> dict[str, tuple[object, bool, object, bool]]:
    pairs: dict[str, tuple[object, bool, object, bool]] = {
        "ExtraTrees_300": (ExtraTreesClassifier(n_estimators=300, min_samples_leaf=1,
                            class_weight="balanced", n_jobs=-1, random_state=base.SEED), False,
                           ExtraTreesRegressor(n_estimators=300, min_samples_leaf=1,
                            n_jobs=-1, random_state=base.SEED), False),
        "RandomForest_300": (RandomForestClassifier(n_estimators=300, min_samples_leaf=1,
                            class_weight="balanced", n_jobs=-1, random_state=base.SEED), False,
                           RandomForestRegressor(n_estimators=300, min_samples_leaf=1,
                            n_jobs=-1, random_state=base.SEED), False),
        "GradientBoosting": (GradientBoostingClassifier(n_estimators=200, learning_rate=.05,
                            max_depth=3, random_state=base.SEED), False,
                           GradientBoostingRegressor(n_estimators=200, learning_rate=.05,
                            max_depth=3, random_state=base.SEED), False),
        "HistGradientBoosting": (HistGradientBoostingClassifier(max_iter=250, learning_rate=.05,
                            l2_regularization=.1, random_state=base.SEED), False,
                           HistGradientBoostingRegressor(max_iter=250, learning_rate=.05,
                            l2_regularization=.1, random_state=base.SEED), False),
    }
    try:
        from xgboost import XGBClassifier, XGBRegressor
        pairs["XGBoost"] = (
            XGBClassifier(n_estimators=300, max_depth=5, learning_rate=.05, subsample=.9,
                          colsample_bytree=.9, objective="binary:logistic", eval_metric="logloss",
                          n_jobs=-1, random_state=base.SEED), False,
            XGBRegressor(n_estimators=300, max_depth=5, learning_rate=.05, subsample=.9,
                         colsample_bytree=.9, objective="reg:squarederror", n_jobs=-1,
                         random_state=base.SEED), False)
    except Exception as exc:
        print(f"WARNING: XGBoost unavailable: {type(exc).__name__}: {exc}", file=sys.stderr)
    try:
        from catboost import CatBoostClassifier, CatBoostRegressor
        pairs["CatBoost"] = (
            CatBoostClassifier(iterations=300, depth=6, learning_rate=.05,
                               loss_function="Logloss", verbose=False, random_seed=base.SEED,
                               thread_count=catboost_threads, auto_class_weights="Balanced"), False,
            CatBoostRegressor(iterations=300, depth=6, learning_rate=.05, loss_function="RMSE",
                              verbose=False, random_seed=base.SEED,
                              thread_count=catboost_threads), False)
    except Exception as exc:
        print(f"WARNING: CatBoost unavailable: {type(exc).__name__}: {exc}", file=sys.stderr)
    return pairs


def make_two_stage_prediction(data: pd.DataFrame, features: list[str], pair: tuple,
                              train_x: pd.DataFrame, train_y: pd.Series,
                              test_x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    clf, clf_scale, reg, reg_scale = pair
    labels = (train_y > 0).astype(int)
    if labels.nunique() < 2:
        classifier = base.make_pipeline(data, features,
            DummyClassifier(strategy="constant", constant=int(labels.iloc[0])), False)
    else:
        classifier = base.make_pipeline(data, features, clf, clf_scale)
    classifier.fit(train_x, labels)
    if hasattr(classifier, "predict_proba"):
        classes = classifier[-1].classes_
        positive_col = list(classes).index(1) if 1 in classes else None
        probability = (classifier.predict_proba(test_x)[:, positive_col]
                       if positive_col is not None else np.zeros(len(test_x)))
    else:
        probability = classifier.predict(test_x).astype(float)

    positive = train_y > 0
    if positive.sum() == 0:
        conditional = np.ones(len(test_x), dtype=float)
    else:
        if positive.sum() < 2:
            regressor = base.make_pipeline(data, features,
                DummyRegressor(strategy="constant", constant=float(np.log1p(train_y[positive].iloc[0]))), False)
        else:
            regressor = base.make_pipeline(data, features, reg, reg_scale)
        positive_log_target = np.log1p(train_y.loc[positive])
        regressor.fit(train_x.loc[positive], positive_log_target)
        # Duan-style smearing correction reduces the downward bias from
        # exponentiating log1p predictions. It is estimated on training rows only.
        fitted_log = regressor.predict(train_x.loc[positive])
        smear = float(np.mean(np.exp(np.clip(positive_log_target.to_numpy() - fitted_log,
                                             -50, 50))))
        predicted_log = np.clip(regressor.predict(test_x), 0, base.MAX_INVERSE_LOG_VALUE)
        conditional = np.maximum(0, np.exp(predicted_log) * smear - 1.0)
    return probability, probability * conditional


def fold_metrics(actual: pd.Series, probability: np.ndarray,
                 expected_count: np.ndarray) -> dict[str, float]:
    truth = (actual.to_numpy() > 0).astype(int)
    predicted_label = (probability >= .5).astype(int)
    try:
        auc = roc_auc_score(truth, probability) if len(np.unique(truth)) == 2 else np.nan
    except ValueError:
        auc = np.nan
    return {
        "r2": r2_score(actual, expected_count) if len(actual) >= 2 else np.nan,
        "mae": mean_absolute_error(actual, expected_count),
        "rmse": mean_squared_error(actual, expected_count) ** .5,
        "auc": auc,
        "accuracy": accuracy_score(truth, predicted_label),
        "precision": precision_score(truth, predicted_label, zero_division=0),
        "recall": recall_score(truth, predicted_label, zero_division=0),
        "f1": f1_score(truth, predicted_label, zero_division=0),
        "positive_fraction": float(truth.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Dataset containing design, experiment_id, and violating_paths.")
    parser.add_argument("--reference-experiments", default=str(base.DEFAULT_REFERENCE_EXPERIMENTS))
    parser.add_argument("--results-dir", default="results_two_stage_violations")
    parser.add_argument("--designs", default="comparator,arbiter",
                        help="Designs whose per-design results to highlight (default: comparator,arbiter).")
    parser.add_argument("--models", default="ExtraTrees_300,RandomForest_300,GradientBoosting,HistGradientBoosting,XGBoost,CatBoost")
    parser.add_argument("--catboost-thread-count", type=int, default=2)
    parser.add_argument("--group-cv-folds", type=int, default=5)
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.is_file():
        parser.error(f"Dataset not found: {data_path}")
    data = base.load_data(data_path)
    columns = {base.normalise(c): c for c in data.columns}
    design_col, exp_col = columns.get("design"), columns.get("experiment_id")
    target = columns.get("violating_paths")
    if design_col is None or exp_col is None or target is None:
        parser.error("Dataset must contain design, experiment_id, and violating_paths columns.")
    pairs = model_pairs(args.catboost_thread_count)
    requested = [name.strip() for name in args.models.split(",") if name.strip()]
    unknown = [name for name in requested if name not in pairs]
    if unknown:
        parser.error("Requested model unavailable: " + ", ".join(unknown) + "; available: " + ", ".join(pairs))
    pairs = {name: pairs[name] for name in requested}

    features, exclusions = base.safe_features(data, target)
    if not base.uses_mapped_derived_features(features):
        parser.error("Two-stage violations evaluation expects the project's mapped-derived feature set.")
    reference_ids = base.load_reference_experiments(Path(args.reference_experiments), data, design_col, exp_col)
    reference_sets = data[design_col].astype(str).map(reference_ids)
    ref_mask = pd.Series([str(exp).strip() in ids if isinstance(ids, set) else False
                          for exp, ids in zip(data[exp_col], reference_sets)], index=data.index)
    usable = data.loc[pd.to_numeric(data[target], errors="coerce").notna()].copy()
    usable[target] = pd.to_numeric(usable[target], errors="coerce")
    usable = usable.loc[~ref_mask.loc[usable.index] & (usable[target] >= 0)].copy()
    if usable.empty or usable[target].nunique() < 2:
        parser.error("No usable non-reference variation in violating_paths.")
    X, y = usable[features], usable[target]
    groups = usable[design_col].astype(str)
    n_splits = min(args.group_cv_folds, groups.nunique())
    if n_splits < 2:
        parser.error("At least two non-reference designs are required.")
    out = Path(args.results_dir); out.mkdir(parents=True, exist_ok=True)
    print(f"Dataset: {data_path.resolve()}")
    print(f"Rows: {len(data)}; scored/training rows after reference exclusion: {len(usable)}; designs: {groups.nunique()}")
    print(f"Reference rows excluded from both training and scoring: {int(ref_mask.sum())}")
    print(f"Features: {len(features)}; positive rows: {(y > 0).sum()}; zeros: {(y == 0).sum()}")
    rows: list[dict[str, object]] = []

    for model_name, pair in pairs.items():
        print(f"\nMODEL {model_name}", flush=True)
        splitters = []
        from sklearn.model_selection import GroupKFold
        splitters.append(("grouped_cross_validation", list(GroupKFold(n_splits=n_splits).split(X, y, groups))))
        lodo_splits = []
        for design in sorted(groups.unique()):
            test_idx = np.flatnonzero(groups.to_numpy() == design)
            train_idx = np.flatnonzero(groups.to_numpy() != design)
            lodo_splits.append((train_idx, test_idx, str(design)))
        for evaluation, folds in splitters:
            for fold_no, (train_idx, test_idx) in enumerate(folds, start=1):
                try:
                    prob, pred = make_two_stage_prediction(data, features, pair,
                        X.iloc[train_idx], y.iloc[train_idx], X.iloc[test_idx])
                    rows.append({"model": model_name, "evaluation_type": evaluation,
                        "held_out_design": "", "fold": fold_no,
                        **fold_metrics(y.iloc[test_idx], prob, pred)})
                    print(f"  {evaluation} fold {fold_no}/{len(folds)} complete", flush=True)
                except Exception as exc:
                    rows.append({"model": model_name, "evaluation_type": evaluation,
                        "held_out_design": "", "fold": fold_no, "error": f"{type(exc).__name__}: {exc}"})
                    print(f"  ERROR {evaluation} fold {fold_no}: {type(exc).__name__}: {exc}", flush=True)
        for lodo_no, (train_idx, test_idx, design) in enumerate(lodo_splits, start=1):
            try:
                prob, pred = make_two_stage_prediction(data, features, pair,
                    X.iloc[train_idx], y.iloc[train_idx], X.iloc[test_idx])
                rows.append({"model": model_name, "evaluation_type": "leave_one_design_out",
                    "held_out_design": design, "fold": "", **fold_metrics(y.iloc[test_idx], prob, pred)})
            except Exception as exc:
                rows.append({"model": model_name, "evaluation_type": "leave_one_design_out",
                    "held_out_design": design, "fold": "", "error": f"{type(exc).__name__}: {exc}"})
            print(f"  LODO {lodo_no}/{len(lodo_splits)} {design}: "
                  f"R²={rows[-1].get('r2', np.nan):.4f}, MAE={rows[-1].get('mae', np.nan):.4g}"
                  + (" [focus]" if design in {item.strip() for item in args.designs.split(",")} else ""),
                  flush=True)

    results = pd.DataFrame(rows)
    results.to_csv(out / "two_stage_model_results.csv", index=False)
    lodo = results[results.evaluation_type == "leave_one_design_out"].copy()
    lodo.to_csv(out / "two_stage_design_generalization.csv", index=False)
    cv = results[results.evaluation_type == "grouped_cross_validation"]
    summaries = []
    for name in pairs:
        c, l = cv[cv.model == name], lodo[lodo.model == name]
        cv_r2 = c["r2"].mean()
        lodo_r2 = l["r2"].mean()
        summaries.append({"model": name,
            **{"cv_mean_" + key: c[key].mean() for key in ("r2", "mae", "rmse", "auc", "precision", "recall", "f1") if key in c},
            **{"lodo_mean_" + key: l[key].mean() for key in ("r2", "mae", "rmse", "auc", "precision", "recall", "f1") if key in l},
            **{"lodo_median_" + key: l[key].median() for key in ("r2", "mae", "rmse", "auc", "precision", "recall", "f1") if key in l},
            "selection_score_0_7_cv_0_3_lodo": 0.7 * cv_r2 + 0.3 * lodo_r2
                if pd.notna(cv_r2) and pd.notna(lodo_r2) else np.nan})
    summary_frame = pd.DataFrame(summaries).sort_values(
        "selection_score_0_7_cv_0_3_lodo", ascending=False, na_position="last")
    summary_frame.insert(0, "selected", [True] + [False] * (len(summary_frame) - 1))
    summary_frame.to_csv(out / "two_stage_summary.csv", index=False)
    summary_frame.head(1).to_csv(out / "best_models.csv", index=False)
    pd.DataFrame(exclusions).to_csv(out / "excluded_features.csv", index=False)
    print(f"\nFinished. Results: {out.resolve()}")


if __name__ == "__main__":
    main()
