"""Simple, leakage-safe model comparison for a Genus synthesis dataset.

Run from this folder (or pass a CSV/XLSX path explicitly).  Results are
written to ./results and plots to ./plots.  The script deliberately keeps all
data preparation inside sklearn pipelines so every split is evaluated fairly.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import traceback
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
# This known sklearn parallelism warning is emitted once per worker/model and
# hides useful progress messages; it does not affect model fitting or metrics.
warnings.filterwarnings("ignore", category=UserWarning, module=r"sklearn\.utils\.parallel")
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor


SEED = 42
# Keep pathological extrapolations in transformed-target models finite when
# mapping predictions back to original units. exp(300) is far beyond any
# plausible QoR value here, while its squared residual remains representable.
MAX_INVERSE_LOG_VALUE = 300.0
PRIORITY_TARGETS = ["wns_ns", "tns_ns", "area_um2", "total_power_w", "genus_runtime_s"]
TARGET_WORDS = (
    "wns", "tns", "slack", "violating", "violation", "area", "power",
    "runtime", "instance", "cell_count", "buffer_count", "logic_depth",
)
# Structural descriptors are trusted, frozen design-level inputs, not outcomes.
# Keep them available to models while preventing keyword-based target detection.
FEATURE_ONLY_TARGETS = {
    "mapped_total_cell_instances",
    "mapped_total_cell_area_um2",
    "mapped_sequential_cell_instances",
    "mapped_combinational_cell_instances",
    "generic_logic_depth_estimate",
}
FEATURE_ONLY_PREFIXES = ("mapped_cells_", "generic_param_", "rtl_param_", "activity_", "stage1_pred_")
SAFE_STATIC_FEATURES = {"activity_area_weighted_toggles_per_normalizer"}
SAFE_STATIC_FEATURE_PREFIXES = ("rtl_param_", "has_rtl_param_")
DEFAULT_REFERENCE_EXPERIMENTS = Path(__file__).resolve().with_name("reference_experiments.csv")
SLOW_MODELS = {"KNeighbors_k_5", "SVR_rbf", "MLP"}
POST_RESULT_WORDS = (
    "wns", "tns", "slack", "violating", "violation", "area", "power",
    "runtime", "instance", "cell_count", "buffer", "logic_depth", "depth",
    "timing", "min_period", "stress_ratio", "congestion",
)
ID_WORDS = ("_id", "id_", "uuid", "index", "timestamp", "date", "path", "file")
STATUS_WORDS = ("status", "result_status", "error", "warning")
# All models are compared with the full feature set.  The strongest of these
# tree/boosting models receives the focused, one-feature-at-a-time ablation.
ABLATION_MODEL_NAMES = {
    "RandomForest_300", "RandomForest_depth_12", "ExtraTrees_300", "ExtraTrees_depth_12",
    "GradientBoosting", "HistGradientBoosting", "XGBoost", "LightGBM", "CatBoost",
}


def normalise(name: str) -> str:
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def find_dataset(path_argument: str | None) -> Path:
    if path_argument:
        path = Path(path_argument)
        if not path.is_file():
            raise FileNotFoundError(f"Dataset not found: {path.resolve()}")
        return path
    choices = sorted(
        path for extension in ("*.csv", "*.xlsx", "*.xls")
        for path in Path.cwd().glob(extension)
        if path.parent.name not in {"results", "plots"}
    )
    if len(choices) != 1:
        found = ", ".join(str(p) for p in choices) or "none"
        raise RuntimeError("Pass --data PATH when there is not exactly one dataset. Found: " + found)
    return choices[0]


def load_data(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError("Only CSV, XLSX, and XLS files are supported.")


def print_dataset_overview(data: pd.DataFrame, design_column: str | None) -> None:
    print("\nDATASET OVERVIEW")
    print("Shape:", data.shape)
    print("Columns:", list(data.columns))
    print("Data types:\n", data.dtypes.to_string())
    print("Missing values:\n", data.isna().sum().to_string())
    if design_column:
        counts = data[design_column].value_counts(dropna=False)
        print("Unique designs:", counts.index.astype(str).tolist())
        print("Rows per design:\n", counts.to_string())
    else:
        print("Unique designs / rows per design: no 'design' column found")
    numeric = data.select_dtypes(include=np.number).columns.tolist()
    categorical = [column for column in data.columns if column not in numeric]
    print("Numeric columns:", numeric)
    print("Categorical columns:", categorical)


def optional_models() -> tuple[dict[str, object], list[dict[str, str]]]:
    """Load optional libraries, recording unavailability instead of hiding it."""
    models: dict[str, object] = {}
    skipped: list[dict[str, str]] = []
    optional = [
        ("XGBoost", "xgboost", "XGBRegressor"),
        ("LightGBM", "lightgbm", "LGBMRegressor"),
        ("CatBoost", "catboost", "CatBoostRegressor"),
    ]
    for display_name, module_name, class_name in optional:
        try:
            module = __import__(module_name, fromlist=[class_name])
            models[display_name] = getattr(module, class_name)
        except Exception as exc:  # recorded below; the standard models still run
            message = f"{type(exc).__name__}: {exc}"
            print(f"WARNING: {display_name} is unavailable and will not be run: {message}", file=sys.stderr)
            skipped.append({"model": display_name, "reason": message})
    return models, skipped


def model_factories(optional: dict[str, object], use_gpu: bool = False,
                    catboost_thread_count: int = 2) -> dict[str, tuple[object, bool]]:
    """Return estimator and whether numeric scaling is needed."""
    factories: dict[str, tuple[object, bool]] = {
        "LinearRegression": (LinearRegression(), True),
        "Ridge_alpha_1": (Ridge(alpha=1.0), True),
        "Ridge_alpha_10": (Ridge(alpha=10.0), True),
        "Lasso_alpha_0.001": (Lasso(alpha=0.001, max_iter=10000, random_state=SEED), True),
        "ElasticNet": (ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=10000, random_state=SEED), True),
        "KNeighbors_k_5": (KNeighborsRegressor(n_neighbors=5, weights="distance"), True),
        "SVR_rbf": (SVR(C=10.0, epsilon=0.05, gamma="scale"), True),
        "DecisionTree": (DecisionTreeRegressor(min_samples_leaf=2, random_state=SEED), False),
        "RandomForest_300": (RandomForestRegressor(n_estimators=300, min_samples_leaf=1, n_jobs=-1, random_state=SEED), False),
        "RandomForest_depth_12": (RandomForestRegressor(n_estimators=400, max_depth=12, min_samples_leaf=2, n_jobs=-1, random_state=SEED), False),
        "ExtraTrees_300": (ExtraTreesRegressor(n_estimators=300, min_samples_leaf=1, n_jobs=-1, random_state=SEED), False),
        "ExtraTrees_depth_12": (ExtraTreesRegressor(n_estimators=400, max_depth=12, min_samples_leaf=2, n_jobs=-1, random_state=SEED), False),
        "GradientBoosting": (GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=SEED), False),
        "HistGradientBoosting": (HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, l2_regularization=0.1, random_state=SEED), False),
        "MLP": (MLPRegressor(hidden_layer_sizes=(64, 32), alpha=0.001, early_stopping=True, max_iter=600, random_state=SEED), True),
    }
    if "XGBoost" in optional:
        xgb_options = {"n_estimators": 300, "max_depth": 5, "learning_rate": 0.05, "subsample": 0.9,
                       "colsample_bytree": 0.9, "objective": "reg:squarederror", "n_jobs": -1, "random_state": SEED}
        if use_gpu:
            xgb_options["device"] = "cuda"
        factories["XGBoost"] = (optional["XGBoost"](**xgb_options), False)
    if "LightGBM" in optional:
        factories["LightGBM"] = (optional["LightGBM"](n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=SEED, n_jobs=-1, verbosity=-1), False)
    if "CatBoost" in optional:
        catboost_options = {"iterations": 300, "depth": 6, "learning_rate": 0.05, "loss_function": "RMSE",
                            "verbose": False, "random_seed": SEED, "thread_count": catboost_thread_count}
        if use_gpu:
            catboost_options.update({"task_type": "GPU", "devices": "0"})
        factories["CatBoost"] = (optional["CatBoost"](**catboost_options), False)
    return factories


def is_numeric_and_useful(series: pd.Series) -> bool:
    values = pd.to_numeric(series, errors="coerce")
    return values.notna().sum() >= 20 and values.nunique(dropna=True) >= 2


def target_columns(data: pd.DataFrame) -> list[str]:
    names = {normalise(column): column for column in data.columns}
    feature_only = FEATURE_ONLY_TARGETS | {
        key for key in names if key.startswith(FEATURE_ONLY_PREFIXES)
    }
    chosen: list[str] = []
    for preferred in PRIORITY_TARGETS:
        if preferred in names and preferred not in feature_only and is_numeric_and_useful(data[names[preferred]]):
            chosen.append(names[preferred])
    for column in data.columns:
        key = normalise(column)
        if key not in feature_only and column not in chosen and any(word in key for word in TARGET_WORDS) and is_numeric_and_useful(data[column]):
            chosen.append(column)
    if not chosen:
        raise RuntimeError("No useful numeric QoR target was found. Check column names or extend TARGET_WORDS.")
    return chosen


def exclusion_reason(column: str, target: str, data: pd.DataFrame) -> str | None:
    key, target_key = normalise(column), normalise(target)
    if column == target:
        return "prediction target itself"
    if key in FEATURE_ONLY_TARGETS or key.startswith(FEATURE_ONLY_PREFIXES):
        return None
    if key in SAFE_STATIC_FEATURES or key.startswith(SAFE_STATIC_FEATURE_PREFIXES):
        return None
    if any(word in key for word in POST_RESULT_WORDS):
        if key in {"design_min_period_ns", "clock_stress_ratio"}:
            return "derived using WNS information (target leakage)"
        return "post-synthesis QoR/result metric not available at prediction time"
    if key == target_key or key.startswith(target_key.rsplit("_", 1)[0]):
        return "same target measurement or alternate unit (target leakage)"
    if any(word in key for word in ID_WORDS):
        return "identifier or metadata, not a synthesis input"
    if any(word in key for word in STATUS_WORDS):
        return "status/error field, not an input feature"
    if data[column].nunique(dropna=False) <= 1:
        return "constant column"
    return None


def safe_features(data: pd.DataFrame, target: str,
                  feature_allowlist: set[str] | None = None) -> tuple[list[str], list[dict[str, str]]]:
    features, exclusions = [], []
    for column in data.columns:
        reason = ("not listed as a predictor in the supplied feature manifest"
                  if feature_allowlist is not None and column not in feature_allowlist
                  else exclusion_reason(column, target, data))
        if reason:
            exclusions.append({"target": target, "excluded_feature": column, "reason": reason})
        else:
            features.append(column)
    if not features:
        raise RuntimeError(f"No leakage-safe features remain for target '{target}'.")
    return features, exclusions


def uses_mapped_derived_features(features: list[str]) -> bool:
    """Whether a feature set contains frozen mapped outputs or derivatives."""
    return any(normalise(column).startswith(("mapped_", "activity_area_weighted_")) for column in features)


def load_reference_experiments(path: Path, data: pd.DataFrame,
                               design_column: str, experiment_column: str) -> dict[str, set[str]]:
    """Load and validate per-design or per-elaboration reference experiment IDs.

    Some legacy IDs (notably crossbar) omit the design prefix in the mapping
    file. Resolve those only by a unique ``<design>_<mapped ID>`` match within
    the corresponding design. Maps may contain either one reference per design
    (``experiment_id``) or several per-design elaboration references
    (``reference_experiment_id``); all resolved rows are excluded from CV/LODO
    scoring, while remaining available in training folds.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Reference experiment mapping not found: {path.resolve()}")
    mapping = pd.read_csv(path, dtype=str)
    reference_column = ("experiment_id" if "experiment_id" in mapping.columns
                        else "reference_experiment_id" if "reference_experiment_id" in mapping.columns
                        else None)
    if "design" not in mapping.columns or reference_column is None:
        raise ValueError("Reference map must contain 'design' and either 'experiment_id' or "
                         "'reference_experiment_id' columns.")
    selected_columns = ["design", reference_column]
    if "elaboration_key" in mapping.columns:
        selected_columns.append("elaboration_key")
    mapping = mapping[selected_columns].fillna("").apply(lambda column: column.str.strip())
    if mapping.empty or (mapping == "").any().any():
        raise ValueError("Reference map contains no rows or blank design/reference ID values.")
    uniqueness_columns = ["design", "elaboration_key"] if "elaboration_key" in mapping.columns else ["design", reference_column]
    if mapping.duplicated(uniqueness_columns).any():
        duplicates = mapping.loc[mapping.duplicated(uniqueness_columns, keep=False), uniqueness_columns]
        raise ValueError("Reference map contains duplicate reference entries: " +
                         duplicates.astype(str).agg(" / ".join, axis=1).tolist().__str__())

    dataset_designs = set(data[design_column].dropna().astype(str).str.strip())
    mapped_designs = set(mapping["design"])
    if dataset_designs != mapped_designs:
        missing = sorted(dataset_designs - mapped_designs)
        extra = sorted(mapped_designs - dataset_designs)
        raise ValueError(f"Reference map design mismatch; missing={missing}, extra={extra}")

    resolved: dict[str, set[str]] = {design: set() for design in mapped_designs}
    for row in mapping.itertuples(index=False, name=None):
        design, requested_id = str(row[0]), str(row[1])
        ids_for_design = data.loc[data[design_column].astype(str).str.strip() == design, experiment_column].astype(str).str.strip()
        candidates = ids_for_design[ids_for_design == requested_id]
        if candidates.empty:
            prefixed_id = requested_id if requested_id.startswith(f"{design}_") else f"{design}_{requested_id}"
            candidates = ids_for_design[ids_for_design == prefixed_id]
        unique = candidates.drop_duplicates().tolist()
        if len(unique) != 1:
            raise ValueError(
                f"Reference experiment {requested_id!r} for design {design!r} did not resolve to exactly one "
                f"dataset experiment_id (matches: {unique})."
            )
        resolved[design].add(unique[0])
    return resolved


def make_pipeline(data: pd.DataFrame, features: list[str], estimator: object, scale_numeric: bool) -> Pipeline:
    numeric = [column for column in features if pd.api.types.is_numeric_dtype(data[column])]
    categorical = [column for column in features if column not in numeric]
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    # sparse_output=False makes the output compatible with HistGradientBoosting.
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # support older sklearn versions as well
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)
    transformer = ColumnTransformer(
        [("numeric", Pipeline(numeric_steps), numeric),
         ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", encoder)]), categorical)],
        remainder="drop",
    )
    return Pipeline([("preprocess", transformer), ("model", estimator)])


def metrics(y_true: pd.Series, prediction: np.ndarray) -> dict[str, float]:
    return {
        "r2": r2_score(y_true, prediction) if len(y_true) >= 2 else np.nan,
        "mae": mean_absolute_error(y_true, prediction),
        "rmse": mean_squared_error(y_true, prediction) ** 0.5,
    }


def prepare_target(values: pd.Series, transform: str,
                   reference_values: pd.Series | None = None) -> tuple[pd.Series, float]:
    """Return the target used for fitting and its reversible log offset."""
    numeric = pd.to_numeric(values, errors="coerce")
    if transform == "raw":
        return numeric, 0.0
    if transform == "log1p":
        if (numeric < 0).any():
            raise ValueError("log1p target transformation requires a non-negative target.")
        return np.log1p(numeric), 0.0
    if transform == "signed_log1p":
        return np.sign(numeric) * np.log1p(np.abs(numeric)), 0.0
    if transform == "log_ratio":
        if reference_values is None:
            raise ValueError("log_ratio requires a per-row reference feature.")
        reference = pd.to_numeric(reference_values, errors="coerce")
        if (numeric <= 0).any() or (reference <= 0).any() or reference.isna().any():
            raise ValueError("log_ratio requires strictly positive target and reference values on every usable row.")
        return np.log(numeric / reference), 0.0
    if (numeric < 0).any():
        raise ValueError("Log target transformation requires a non-negative target.")
    positive = numeric[numeric > 0]
    # The offset is six orders below the smallest observed positive value, so
    # it only makes a possible zero mathematically valid and does not alter
    # the scale of the measured area/power values.
    epsilon = float(positive.min() * 1e-6) if not positive.empty else 1e-12
    return np.log(numeric + epsilon), epsilon


def inverse_target(prediction: np.ndarray, transform: str, epsilon: float,
                   reference_values: pd.Series | np.ndarray | None = None) -> np.ndarray:
    values = np.asarray(prediction, dtype=float)
    if transform == "raw":
        return values
    if transform == "log1p":
        return np.expm1(np.clip(values, 0.0, MAX_INVERSE_LOG_VALUE))
    if transform == "signed_log1p":
        bounded = np.clip(np.abs(values), 0.0, MAX_INVERSE_LOG_VALUE)
        return np.sign(values) * np.expm1(bounded)
    if transform == "log_ratio":
        if reference_values is None:
            raise ValueError("log_ratio inversion requires per-row reference values.")
        reference = np.asarray(reference_values, dtype=float)
        if len(reference) != len(values) or np.any(~np.isfinite(reference)) or np.any(reference <= 0):
            raise ValueError("Invalid reference values supplied for log_ratio inversion.")
        return reference * np.exp(np.clip(values, -MAX_INVERSE_LOG_VALUE, MAX_INVERSE_LOG_VALUE))
    return np.maximum(0.0, np.exp(np.clip(values, -MAX_INVERSE_LOG_VALUE,
                                            MAX_INVERSE_LOG_VALUE)) - epsilon)


def target_normalizer(data: pd.DataFrame, reference_feature: str | None,
                      period_feature: str | None = None) -> pd.Series | None:
    """Build the per-row denominator used by log_ratio targets.

    With a period feature, the denominator is mapped area (um²) times clock
    frequency (Hz), where frequency = 1 / (period_ns * 1e-9).
    """
    if not reference_feature:
        return None
    reference = pd.to_numeric(data[reference_feature], errors="coerce")
    if reference.isna().any() or (~np.isfinite(reference)).any() or (reference <= 0).any():
        raise ValueError("log_ratio normalization requires finite, strictly positive reference values.")
    if period_feature:
        period_ns = pd.to_numeric(data[period_feature], errors="coerce")
        if period_ns.isna().any() or (~np.isfinite(period_ns)).any() or (period_ns <= 0).any():
            raise ValueError("Clock-period values for composite log_ratio must be finite and strictly positive nanoseconds.")
        normalizer = reference * (1e9 / period_ns)
    else:
        normalizer = reference
    if normalizer.isna().any() or (~np.isfinite(normalizer)).any() or (normalizer <= 0).any():
        raise ValueError("log_ratio normalization requires finite, strictly positive reference/period values.")
    return normalizer


def evaluate_experiment(data: pd.DataFrame, target: str, features: list[str], model_name: str,
                        factory: tuple[object, bool], design_column: str | None,
                        feature_set: str, removed_features: list[str], errors: list[dict[str, str]],
                        target_transform: str, group_cv_by_design: bool = False,
                        reference_experiment_ids: dict[str, set[str]] | None = None,
                        target_reference_feature: str | None = None,
                        exclude_reference_rows_from_training: bool = False,
                        target_frequency_period_feature: str | None = None) -> list[dict[str, object]]:
    """Evaluate one model/feature set with independent pipelines for every split."""
    uses_reference_features = uses_mapped_derived_features(features)
    exclude_reference_from_cv_lodo = uses_reference_features and reference_experiment_ids is not None
    extra_columns = [column for column in (design_column, "experiment_id")
                     if column and column not in features and column not in {target}]
    usable = data.loc[data[target].notna(), list(dict.fromkeys(features + [target] + extra_columns))].copy()
    # target values have already been verified numeric, but this gives clear output for malformed cells.
    usable[target] = pd.to_numeric(usable[target], errors="coerce")
    usable = usable.dropna(subset=[target])
    X, y_raw = usable[features], usable[target]
    if exclude_reference_from_cv_lodo or exclude_reference_rows_from_training:
        if design_column is None or design_column not in usable or "experiment_id" not in usable:
            raise ValueError("Reference-row scoring exclusion requires design and experiment_id columns.")
        reference_id_sets = usable[design_column].astype(str).map(reference_experiment_ids)
        reference_row_mask = pd.Series(
            [str(experiment_id).strip() in ids if isinstance(ids, set) else False
             for experiment_id, ids in zip(usable["experiment_id"], reference_id_sets)],
            index=usable.index,
        )
    else:
        reference_row_mask = pd.Series(False, index=usable.index)
    excluded_reference_rows = int(reference_row_mask.sum()) if exclude_reference_rows_from_training else 0
    if exclude_reference_rows_from_training:
        usable = usable.loc[~reference_row_mask].copy()
        reference_row_mask = reference_row_mask.loc[usable.index]
    X, y_raw = usable[features], usable[target]
    reference_raw = target_normalizer(usable, target_reference_feature, target_frequency_period_feature)
    y, epsilon = prepare_target(y_raw, target_transform, reference_raw)
    common = {
        "target": target, "model": model_name, "feature_set": feature_set,
        "removed_features": ",".join(removed_features) if removed_features else "None",
        "num_features": len(features), "target_transform": target_transform, "target_epsilon": epsilon,
        "cv_strategy": "GroupKFold_by_design" if group_cv_by_design else "rowwise_KFold",
        "reference_rows_excluded_from_cv_lodo": exclude_reference_from_cv_lodo,
        "reference_rows_excluded_from_training_and_scoring": exclude_reference_rows_from_training,
        "reference_rows_excluded_total": excluded_reference_rows,
        "target_reference_feature": target_reference_feature or "None",
        "target_frequency_period_feature": target_frequency_period_feature or "None",
        "target_normalizer_formula": ("mapped_area_um2 * 1e9 / target_clock_ns" if target_frequency_period_feature
                                       else (target_reference_feature or "None")),
    }
    rows: list[dict[str, object]] = []

    def record_failure(evaluation_type: str, exc: Exception, held_out: str = "", train_rows: object = np.nan, test_rows: object = np.nan) -> None:
        errors.append({"target": target, "model": model_name, "feature_set": feature_set,
                       "evaluation_type": evaluation_type, "held_out_design": held_out,
                       "error": f"{type(exc).__name__}: {exc}"})
        rows.append({**common, "evaluation_type": evaluation_type, "held_out_design": held_out,
                     "train_rows": train_rows, "test_rows": test_rows, "r2": np.nan, "mae": np.nan, "rmse": np.nan})

    try:
        train_x, test_x, train_y, test_y = train_test_split(X, y, test_size=0.20, random_state=SEED)
        pipe = make_pipeline(data, features, factory[0], factory[1])
        pipe.fit(train_x, train_y)
        rows.append({**common, "evaluation_type": "random_split", "held_out_design": "", "train_rows": len(train_x), "test_rows": len(test_x),
                     **metrics(y_raw.loc[test_y.index], inverse_target(pipe.predict(test_x), target_transform, epsilon,
                         reference_raw.loc[test_y.index] if reference_raw is not None else None))})
    except Exception as exc:
        record_failure("random_split", exc)

    try:
        groups = usable[design_column] if group_cv_by_design and design_column else None
        folds = min(5, groups.nunique(dropna=True) if groups is not None else len(X))
        if folds < 2:
            raise ValueError("fewer than two usable target rows")
        fold_metrics = []
        scored_test_rows = 0
        held_out_test_rows = 0
        excluded_reference_rows = 0
        splitter = (GroupKFold(n_splits=folds).split(X, y, groups)
                    if groups is not None
                    else KFold(n_splits=folds, shuffle=True, random_state=SEED).split(X))
        for train_index, test_index in splitter:
            pipe = make_pipeline(data, features, factory[0], factory[1])
            pipe.fit(X.iloc[train_index], y.iloc[train_index])
            held_out_test_rows += len(test_index)
            score_mask = ~reference_row_mask.iloc[test_index].to_numpy()
            scored_indices = test_index[score_mask]
            excluded_reference_rows += len(test_index) - len(scored_indices)
            if len(scored_indices) == 0:
                continue
            scored_test_rows += len(scored_indices)
            scored_x = X.iloc[scored_indices]
            fold_metrics.append(metrics(y_raw.iloc[scored_indices], inverse_target(pipe.predict(scored_x), target_transform, epsilon,
                reference_raw.iloc[scored_indices] if reference_raw is not None else None)))
        if not fold_metrics:
            raise ValueError("No test rows remained for cross-validation scoring after reference-row exclusion.")
        rows.append({**common, "evaluation_type": "cross_validation", "held_out_design": "", "train_rows": np.nan,
                     "test_rows": scored_test_rows, "held_out_test_rows": held_out_test_rows,
                     "reference_rows_excluded": excluded_reference_rows,
                     "r2": float(np.mean([m["r2"] for m in fold_metrics])), "r2_std": float(np.std([m["r2"] for m in fold_metrics], ddof=0)),
                     "mae": float(np.mean([m["mae"] for m in fold_metrics])), "rmse": float(np.mean([m["rmse"] for m in fold_metrics]))})
    except Exception as exc:
        record_failure("cross_validation", exc)

    if design_column and design_column in usable.columns and usable[design_column].nunique(dropna=True) >= 2:
        for design in sorted(usable[design_column].dropna().unique(), key=str):
            test_mask = usable[design_column] == design
            train_x, test_x = X.loc[~test_mask], X.loc[test_mask]
            train_y, test_y = y.loc[~test_mask], y.loc[test_mask]
            held_out_test_rows = len(test_x)
            reference_rows_excluded = int(reference_row_mask.loc[test_x.index].sum())
            score_mask = ~reference_row_mask.loc[test_x.index]
            scored_x, scored_y = test_x.loc[score_mask], test_y.loc[score_mask]
            try:
                pipe = make_pipeline(data, features, factory[0], factory[1])
                pipe.fit(train_x, train_y)
                if scored_x.empty:
                    score_metrics = {"r2": np.nan, "mae": np.nan, "rmse": np.nan}
                    scored_target_unique_values = 0
                else:
                    score_metrics = metrics(y_raw.loc[scored_y.index], inverse_target(pipe.predict(scored_x), target_transform, epsilon,
                        reference_raw.loc[scored_y.index] if reference_raw is not None else None))
                    scored_target_unique_values = int(pd.to_numeric(y_raw.loc[scored_y.index], errors="coerce").nunique(dropna=True))
                rows.append({**common, "evaluation_type": "leave_one_design_out", "held_out_design": str(design),
                             "train_rows": len(train_x), "test_rows": len(scored_x),
                             "held_out_test_rows": held_out_test_rows,
                             "reference_rows_excluded": reference_rows_excluded,
                             "test_target_unique_values": scored_target_unique_values,
                             **score_metrics})
            except Exception as exc:
                record_failure("leave_one_design_out", exc, str(design), len(train_x), len(test_x))
    else:
        errors.append({"target": target, "model": model_name, "feature_set": feature_set,
                       "evaluation_type": "leave_one_design_out", "held_out_design": "",
                       "error": "No usable design column with at least two designs."})
    return rows


def get_metric(rows: list[dict[str, object]], evaluation_type: str, metric: str) -> float:
    values = [row.get(metric, np.nan) for row in rows if row["evaluation_type"] == evaluation_type]
    return float(values[0]) if values else np.nan


def lodo_mean(rows: list[dict[str, object]]) -> float:
    values = [row["r2"] for row in rows if row["evaluation_type"] == "leave_one_design_out" and pd.notna(row["r2"])]
    return float(np.mean(values)) if values else np.nan


def lodo_mean_for_selection(rows: list[dict[str, object]]) -> float:
    """Use only variable-target designs for sequential-instance LODO selection."""
    lodo_rows = [row for row in rows if row["evaluation_type"] == "leave_one_design_out" and pd.notna(row.get("r2"))]
    target = next((str(row.get("target", "")) for row in rows if row.get("target")), "")
    if normalise(target) == "sequential_instances":
        lodo_rows = [row for row in lodo_rows
                     if pd.notna(row.get("test_target_unique_values"))
                     and float(row["test_target_unique_values"]) > 1]
    values = [row["r2"] for row in lodo_rows]
    return float(np.mean(values)) if values else np.nan


def selection_score(rows: list[dict[str, object]]) -> float:
    """Use CV plus unseen-design performance; sequential LODO excludes constant designs."""
    cv = get_metric(rows, "cross_validation", "r2")
    lodo = lodo_mean_for_selection(rows)
    if pd.isna(cv):
        return -np.inf
    return 0.7 * cv + 0.3 * lodo if pd.notna(lodo) else cv


def compact_name(removed: list[str]) -> str:
    return "full" if not removed else "remove_" + "_and_".join(removed)


def create_plots(target: str, data: pd.DataFrame, features: list[str], best: dict[str, object],
                 all_rows: pd.DataFrame, removal: pd.DataFrame, factory: tuple[object, bool], design_column: str | None,
                 plot_dir: Path, target_transform: str, target_reference_feature: str | None = None,
                 reference_experiment_ids: dict[str, set[str]] | None = None,
                 exclude_reference_rows_from_training: bool = False,
                 target_frequency_period_feature: str | None = None) -> None:
    safe_target = normalise(target)
    full_cv = all_rows[(all_rows.target == target) & (all_rows.feature_set == "full") & (all_rows.evaluation_type == "cross_validation")].sort_values("r2", ascending=False)
    if not full_cv.empty:
        plt.figure(figsize=(10, 5))
        plt.bar(full_cv.model, full_cv.r2)
        plt.xticks(rotation=65, ha="right")
        plt.ylabel("5-fold CV R²")
        plt.title(f"{target}: model comparison (full feature set)")
        plt.tight_layout(); plt.savefig(plot_dir / f"{safe_target}_model_r2.png", dpi=160); plt.close()
    target_removal = removal[removal.target == target].head(20)
    if not target_removal.empty:
        plt.figure(figsize=(10, 5))
        labels = target_removal.removed_feature + " (" + target_removal.model + ")"
        plt.barh(labels, target_removal.r2_change)
        plt.axvline(0, color="black", linewidth=0.8)
        plt.xlabel("Change in 5-fold CV R² after removal")
        plt.title(f"{target}: feature-removal impact")
        plt.tight_layout(); plt.savefig(plot_dir / f"{safe_target}_feature_removal.png", dpi=160); plt.close()
    lodo = all_rows[(all_rows.target == target) & (all_rows.model == best["model"]) & (all_rows.feature_set == best["feature_set"]) & (all_rows.evaluation_type == "leave_one_design_out")]
    if not lodo.empty:
        plt.figure(figsize=(8, 4.5))
        plt.bar(lodo.held_out_design, lodo.r2)
        plt.axhline(0, color="black", linewidth=0.8)
        plt.ylabel("R²")
        plt.title(f"{target}: leave-one-design-out R²")
        plt.tight_layout(); plt.savefig(plot_dir / f"{safe_target}_lodo_r2.png", dpi=160); plt.close()
    # Predicted-vs-actual uses only the held-out 20% random test set.
    usable = data.dropna(subset=[target]).copy()
    if exclude_reference_rows_from_training:
        exp_col = next((column for column in usable.columns if normalise(column) == "experiment_id"), None)
        if design_column is None or exp_col is None or reference_experiment_ids is None:
            raise ValueError("Reference-row exclusion for plots requires design, experiment_id, and a reference map.")
        reference_sets = usable[design_column].astype(str).map(reference_experiment_ids)
        ref_mask = [str(exp).strip() in ids if isinstance(ids, set) else False
                    for exp, ids in zip(usable[exp_col], reference_sets)]
        usable = usable.loc[~np.asarray(ref_mask)].copy()
    X, y_raw = usable[features], pd.to_numeric(usable[target], errors="coerce")
    valid = y_raw.notna(); X, y_raw = X.loc[valid], y_raw.loc[valid]
    reference_raw = target_normalizer(usable.loc[valid], target_reference_feature,
                                      target_frequency_period_feature)
    y, epsilon = prepare_target(y_raw, target_transform, reference_raw)
    train_x, test_x, train_y, test_y = train_test_split(X, y, test_size=0.20, random_state=SEED)
    pipe = make_pipeline(data, features, factory[0], factory[1])
    pipe.fit(train_x, train_y); predicted = inverse_target(pipe.predict(test_x), target_transform, epsilon,
        reference_raw.loc[test_y.index] if reference_raw is not None else None)
    test_y_raw = y_raw.loc[test_y.index]
    plt.figure(figsize=(5.5, 5.5))
    plt.scatter(test_y_raw, predicted, alpha=0.75)
    lower, upper = min(test_y_raw.min(), predicted.min()), max(test_y_raw.max(), predicted.max())
    plt.plot([lower, upper], [lower, upper], "r--")
    plt.xlabel("Actual"); plt.ylabel("Predicted")
    plt.title(f"{target}: best model, random test split")
    plt.tight_layout(); plt.savefig(plot_dir / f"{safe_target}_predicted_vs_actual.png", dpi=160); plt.close()


def display_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:d}:{seconds:02d}"


class ProgressReporter:
    """Small terminal progress display; no external progress-bar package needed."""

    def __init__(self, estimated_total: int) -> None:
        self.started = time.perf_counter()
        self.estimated_total = estimated_total
        self.completed = 0
        self.durations: list[float] = []

    def starting(self, target: str, model: str, feature_set: str) -> float:
        print(f"\n[RUNNING {self.completed + 1}/{self.estimated_total} estimated] "
              f"target={target} | model={model} | features={feature_set}", flush=True)
        return time.perf_counter()

    def complete(self, target: str, model: str, feature_set: str, rows: list[dict[str, object]], started: float) -> None:
        duration = time.perf_counter() - started
        self.completed += 1
        self.durations.append(duration)
        elapsed = time.perf_counter() - self.started
        mean_time = float(np.mean(self.durations))
        remaining = max(0, self.estimated_total - self.completed) * mean_time
        cv = get_metric(rows, "cross_validation", "r2")
        lodo = lodo_mean(rows)
        print(f"[DONE {self.completed}/{self.estimated_total} estimated] {target} | {model} | {feature_set} "
              f"| CV R²={cv:.4f} | mean LODO R²={lodo:.4f} | took {display_duration(duration)} "
              f"| elapsed {display_duration(elapsed)} | estimated remaining {display_duration(remaining)}", flush=True)


def write_partial_results(result_dir: Path, all_rows: list[dict[str, object]],
                          feature_removals: list[dict[str, object]], errors: list[dict[str, str]]) -> None:
    """Persist progress after every experiment, so stopping a run retains completed work."""
    model_frame = pd.DataFrame(all_rows)
    if "r2_std" not in model_frame.columns:
        model_frame["r2_std"] = np.nan
    model_frame.to_csv(result_dir / "model_results.csv", index=False)
    removal_columns = ["target", "model", "removed_feature", "baseline_r2", "new_r2", "r2_change", "baseline_mae", "new_mae", "evaluation_type"]
    removal_frame = pd.DataFrame(feature_removals, columns=removal_columns)
    if not removal_frame.empty:
        removal_frame = removal_frame.sort_values(["target", "r2_change"], ascending=[True, False])
    removal_frame.to_csv(result_dir / "feature_removal_results.csv", index=False)
    error_columns = ["target", "model", "feature_set", "evaluation_type", "held_out_design", "error"]
    pd.DataFrame(errors, columns=error_columns).to_csv(result_dir / "experiment_errors.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Simple Genus QoR regression experiment")
    parser.add_argument("--data", help="CSV/XLSX input file. Omit when the folder has exactly one dataset.")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--plots-dir", default="plots")
    parser.add_argument("--reference-experiments", default=str(DEFAULT_REFERENCE_EXPERIMENTS),
                        help="CSV with design plus experiment_id (one per design) or reference_experiment_id "
                             "(per elaboration) reference rows (default: beside this script).")
    parser.add_argument("--gpu", action="store_true", help="Use NVIDIA CUDA for XGBoost and CatBoost. Requires a working CUDA-capable GPU.")
    parser.add_argument("--catboost-thread-count", type=int, default=2,
                        help="Limit CatBoost CPU threads (default: 2) to reduce memory pressure.")
    parser.add_argument("--targets", help="Comma-separated QoR targets to evaluate; omit for every available target.")
    parser.add_argument("--models",
                        help="Comma-separated model names to evaluate (must match the model zoo names exactly). "
                             "Omit to use every available model.")
    parser.add_argument("--feature-manifest", help="JSON manifest whose feature_columns list is the predictor allowlist.")
    parser.add_argument("--group-cv-by-design", action="store_true",
                        help="Use 5-fold GroupKFold by design instead of row-wise KFold for cross-validation.")
    parser.add_argument("--skip-slow-models", action="store_true",
                        help="Skip KNN, RBF-SVR, and MLP; keep the linear and tree/boosting comparisons.")
    parser.add_argument("--skip-feature-ablation", action="store_true",
                        help="Skip the one-feature-at-a-time sweep; compare all models using the full safe feature set.")
    parser.add_argument("--target-transform", choices=["raw", "log", "log1p", "signed_log1p", "log_ratio"], default="raw",
                        help="Target scale: raw, log(y + epsilon), log1p(y), or signed_log1p(y); scores use original-scale predictions.")
    parser.add_argument("--target-reference-feature",
                        help="Feature used as denominator for --target-transform log_ratio.")
    parser.add_argument("--target-frequency-period-feature",
                        help="Optional period-in-ns feature; with --target-reference-feature, use reference * 1e9 / period_ns as the log_ratio denominator.")
    parser.add_argument("--exclude-reference-rows-from-training", action="store_true",
                        help="Exclude mapped-reference experiment rows from every fit and score; requires the reference map.")
    parser.add_argument("--resume", action="store_true",
                        help="Resume an interrupted full-feature run from model_results.csv in --results-dir. "
                             "Use the same data, reference map, targets, transforms, CV and model options.")
    args = parser.parse_args()
    data_path = find_dataset(args.data)
    data = load_data(data_path)
    if data.empty:
        raise RuntimeError("The dataset has no rows.")
    column_by_key = {normalise(column): column for column in data.columns}
    design_column = column_by_key.get("design")
    feature_allowlist = None
    manifest_targets = None
    if args.feature_manifest:
        manifest_path = Path(args.feature_manifest)
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Feature manifest not found: {manifest_path.resolve()}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        feature_columns = manifest.get("feature_columns")
        if not isinstance(feature_columns, list) or not feature_columns or not all(isinstance(c, str) for c in feature_columns):
            raise ValueError("Manifest must contain a non-empty string list named 'feature_columns'.")
        missing = [column for column in feature_columns if column not in data.columns]
        if missing:
            raise ValueError("Manifest predictor columns missing from dataset: " + ", ".join(missing))
        identifiers = set(manifest.get("identifier_columns", []))
        manifest_targets = set(manifest.get("target_columns", []))
        overlap = sorted(set(feature_columns) & (identifiers | manifest_targets))
        if overlap:
            raise ValueError("Manifest lists identifiers/targets as predictors: " + ", ".join(overlap))
        feature_allowlist = set(feature_columns)
        print(f"Using feature manifest: {manifest_path.resolve()} ({len(feature_allowlist)} predictor columns)")
    print(f"Using dataset: {data_path.resolve()}")
    print_dataset_overview(data, design_column)
    result_dir, plot_dir = Path(args.results_dir), Path(args.plots_dir)
    result_dir.mkdir(parents=True, exist_ok=True); plot_dir.mkdir(parents=True, exist_ok=True)
    optional, skipped_models = optional_models()
    pd.DataFrame(skipped_models, columns=["model", "reason"]).to_csv(result_dir / "unavailable_models.csv", index=False)
    if args.catboost_thread_count < 1:
        parser.error("--catboost-thread-count must be at least 1")
    factories = model_factories(optional, use_gpu=args.gpu,
                                catboost_thread_count=args.catboost_thread_count)
    if args.skip_slow_models:
        for model_name in SLOW_MODELS:
            factories.pop(model_name, None)
        print("Skipping slow high-dimensional models: KNeighbors_k_5, SVR_rbf, MLP.", flush=True)
    if args.models:
        requested_models = [item.strip() for item in args.models.split(",") if item.strip()]
        if len(requested_models) != len(set(requested_models)):
            parser.error("--models contains duplicate model names.")
        unknown_models = [name for name in requested_models if name not in factories]
        if unknown_models:
            parser.error("Unknown or unavailable model(s) in --models: " + ", ".join(unknown_models) +
                         ". Available models: " + ", ".join(factories))
        factories = {name: factories[name] for name in requested_models}
        print("Models selected:", list(factories), flush=True)
    if args.gpu:
        print("GPU mode enabled for XGBoost and CatBoost. Other sklearn models use CPU cores.", flush=True)
    targets = target_columns(data)
    if args.targets:
        requested = [item.strip() for item in args.targets.split(",") if item.strip()]
        target_by_key = {normalise(target): target for target in targets}
        unknown = [item for item in requested if normalise(item) not in target_by_key]
        if unknown:
            raise ValueError(f"Unknown or unusable target(s): {', '.join(unknown)}")
        targets = [target_by_key[normalise(item)] for item in requested]
    if manifest_targets is not None:
        outside_manifest = [target for target in targets if target not in manifest_targets]
        if outside_manifest:
            raise ValueError("Requested target(s) absent from manifest target_columns: " + ", ".join(outside_manifest))
    if args.group_cv_by_design and design_column is None:
        raise ValueError("--group-cv-by-design requires a 'design' column for fold grouping.")
    if args.group_cv_by_design:
        print("Cross-validation strategy: 5-fold GroupKFold by design.", flush=True)
    print("\nTargets selected:", targets)
    all_rows: list[dict[str, object]] = []
    exclusions: list[dict[str, str]] = []
    feature_removals: list[dict[str, object]] = []
    errors: list[dict[str, str]] = []
    best_candidates: dict[str, tuple[dict[str, object], tuple[object, bool], list[str]]] = {}

    # Determine safe features before running anything.  This lets the terminal show a
    # useful upper-bound ETA from the first experiment onward.
    target_features: dict[str, list[str]] = {}
    for target in targets:
        features, target_exclusions = safe_features(data, target, feature_allowlist)
        target_features[target] = features
        exclusions.extend(target_exclusions)
    reference_experiment_ids = None
    mapped_targets = [target for target, features in target_features.items() if uses_mapped_derived_features(features)]
    if args.target_transform == "log_ratio":
        if not args.target_reference_feature:
            parser.error("--target-transform log_ratio requires --target-reference-feature.")
        if len(targets) != 1:
            parser.error("Run log_ratio one target at a time so each target uses its own denominator.")
        if args.resume:
            parser.error("--resume is not supported for log_ratio runs; use a fresh results directory.")
        reference_key = normalise(args.target_reference_feature)
        resolved_reference = column_by_key.get(reference_key)
        if resolved_reference is None:
            parser.error(f"Reference feature not found in dataset: {args.target_reference_feature}")
        args.target_reference_feature = resolved_reference
        if resolved_reference not in target_features[targets[0]]:
            parser.error(f"Reference feature is not an eligible input feature for {targets[0]}: {resolved_reference}")
        if args.target_frequency_period_feature:
            period_key = normalise(args.target_frequency_period_feature)
            resolved_period = column_by_key.get(period_key)
            if resolved_period is None:
                parser.error(f"Frequency-period feature not found in dataset: {args.target_frequency_period_feature}")
            if resolved_period not in target_features[targets[0]]:
                parser.error(f"Frequency-period feature is not an eligible input feature for {targets[0]}: {resolved_period}")
            args.target_frequency_period_feature = resolved_period
            print("Composite log-ratio denominator: mapped reference × clock frequency = reference × 1e9 / period_ns.", flush=True)
    elif args.target_reference_feature or args.target_frequency_period_feature:
        parser.error("--target-reference-feature and --target-frequency-period-feature are only valid with --target-transform log_ratio.")
    if args.exclude_reference_rows_from_training and args.resume:
        parser.error("--resume is not supported with --exclude-reference-rows-from-training; use a fresh results directory.")
    if mapped_targets or args.exclude_reference_rows_from_training:
        if design_column is None:
            raise ValueError("Mapped-derived features require a 'design' column to exclude reference rows from CV/LODO scoring.")
        experiment_column = column_by_key.get("experiment_id")
        if experiment_column is None:
            raise ValueError("Mapped-derived features require an 'experiment_id' column to exclude reference rows from CV/LODO scoring.")
        reference_experiment_ids = load_reference_experiments(
            Path(args.reference_experiments), data, design_column, experiment_column
        )
        reference_count = sum(len(ids) for ids in reference_experiment_ids.values())
        if args.exclude_reference_rows_from_training:
            print(f"Reference rows excluded from all fitting and scoring using {Path(args.reference_experiments).resolve()} "
                  f"({reference_count} reference experiment IDs across {len(reference_experiment_ids)} designs).", flush=True)
        else:
            print(f"Reference-row scoring exclusion enabled for {len(mapped_targets)} target(s) using "
                  f"{Path(args.reference_experiments).resolve()} ({reference_count} reference experiment IDs across "
                  f"{len(reference_experiment_ids)} designs). "
                  "Reference rows remain available in training folds and remain scored in random splits; "
                  "they are excluded only from CV/LODO test metrics.", flush=True)
    else:
        print("No mapped-derived predictors selected; reference-row scoring exclusion is not needed.", flush=True)

    if args.resume:
        if not args.skip_feature_ablation:
            parser.error("--resume currently supports runs started with --skip-feature-ablation.")
        partial_results_path = result_dir / "model_results.csv"
        previous_log_path = result_dir / "run.log"
        if not partial_results_path.is_file() or not previous_log_path.is_file():
            parser.error("--resume requires existing model_results.csv and run.log in --results-dir.")
        previous_log_bytes = previous_log_path.read_bytes()
        previous_log_encoding = "utf-16" if previous_log_bytes.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8"
        previous_log = previous_log_bytes.decode(previous_log_encoding, errors="replace")
        expected_data_path = str(data_path.resolve())
        if expected_data_path.casefold() not in previous_log.casefold():
            parser.error("Resume dataset path does not match the dataset recorded in the existing run.log.")
        if mapped_targets:
            expected_reference_path = str(Path(args.reference_experiments).resolve())
            if expected_reference_path.casefold() not in previous_log.casefold():
                parser.error("Resume reference map does not match the map recorded in the existing run.log.")
        if args.group_cv_by_design and "GroupKFold by design" not in previous_log:
            parser.error("Existing run was not recorded as GroupKFold by design; refusing an incompatible resume.")
        if not args.group_cv_by_design and "rowwise_KFold" not in previous_log:
            parser.error("Existing run's CV strategy does not match this resume command.")
        if args.skip_slow_models and "Skipping slow high-dimensional models" not in previous_log:
            parser.error("Existing run's slow-model setting does not match this resume command.")
        if "All models use full features; single-feature removal is disabled." not in previous_log:
            parser.error("Existing run was not recorded with feature ablation disabled; refusing an incompatible resume.")
        selected_models_log = f"Models selected: {list(factories)}"
        if args.models and selected_models_log not in previous_log and "Models selected:" in previous_log:
            parser.error("The saved run used a different explicit model set; refusing an incompatible resume.")
        if not args.models and "Models selected:" in previous_log:
            parser.error("The saved run used an explicit model list. Repeat that same --models list to resume it.")

        previous_rows = pd.read_csv(partial_results_path)
        required_result_columns = {"target", "model", "feature_set", "num_features", "target_transform",
                                   "cv_strategy", "evaluation_type", "held_out_design"}
        if not required_result_columns.issubset(previous_rows.columns):
            parser.error("Existing model_results.csv lacks fields required for a safe resume.")
        if not set(previous_rows["target"].dropna()).issubset(set(targets)):
            parser.error("Existing partial results contain targets not selected by this resume command.")
        if args.models:
            prior_models = set(previous_rows["model"].dropna().astype(str))
            missing_prior_models = set(factories) - prior_models
            if missing_prior_models:
                parser.error("Cannot safely reuse this checkpoint; it has no saved rows for requested model(s): " +
                             ", ".join(sorted(missing_prior_models)))
            unselected_rows = ~previous_rows["model"].astype(str).isin(factories)
            if unselected_rows.any():
                backup_path = result_dir / "model_results_pre_model_filter.csv"
                if not backup_path.exists():
                    shutil.copy2(partial_results_path, backup_path)
                    print(f"Preserved the original larger-model checkpoint at {backup_path.resolve()}.", flush=True)
                else:
                    print(f"Keeping the previously preserved original checkpoint at {backup_path.resolve()}.", flush=True)
                previous_rows = previous_rows.loc[~unselected_rows].copy()
        if not previous_rows.empty:
            if set(previous_rows["target_transform"].dropna()) != {args.target_transform}:
                parser.error("Existing partial results use a different target transform.")
            expected_cv_strategy = "GroupKFold_by_design" if args.group_cv_by_design else "rowwise_KFold"
            if set(previous_rows["cv_strategy"].dropna()) != {expected_cv_strategy}:
                parser.error("Existing partial results use a different CV strategy.")
        all_rows = previous_rows.to_dict("records")

        # Older checkpoints predate the per-design target-variability field used
        # for sequential-instance model selection. Reconstruct it from the same
        # scoring rows (excluding reference experiments where applicable).
        for saved_row in all_rows:
            if saved_row.get("evaluation_type") != "leave_one_design_out":
                continue
            saved_target = str(saved_row.get("target", ""))
            held_out_design = str(saved_row.get("held_out_design", ""))
            if saved_target not in target_features or not held_out_design:
                continue
            design_rows = data.loc[data[design_column].astype(str) == held_out_design]
            if (reference_experiment_ids is not None
                    and uses_mapped_derived_features(target_features[saved_target])
                    and "experiment_id" in design_rows.columns):
                excluded_ids = reference_experiment_ids.get(held_out_design, set())
                design_rows = design_rows.loc[~design_rows["experiment_id"].astype(str).isin(excluded_ids)]
            saved_row["test_target_unique_values"] = int(
                pd.to_numeric(design_rows[saved_target], errors="coerce").nunique(dropna=True)
            )

        previous_errors_path = result_dir / "experiment_errors.csv"
        if previous_errors_path.is_file():
            previous_errors = pd.read_csv(previous_errors_path)
            if args.models and "model" in previous_errors.columns:
                previous_errors = previous_errors[previous_errors["model"].astype(str).isin(factories)]
            errors = previous_errors.fillna("").to_dict("records")
        previous_removals_path = result_dir / "feature_removal_results.csv"
        if previous_removals_path.is_file():
            previous_removals = pd.read_csv(previous_removals_path)
            feature_removals = previous_removals.fillna("").to_dict("records")
        print(f"Resume enabled: loaded {len(all_rows)} saved evaluation rows from {partial_results_path.resolve()}.", flush=True)

    pd.DataFrame(exclusions, columns=["target", "excluded_feature", "reason"]).drop_duplicates().to_csv(result_dir / "excluded_features.csv", index=False)
    selected_model_count = 0 if args.skip_feature_ablation else min(1, sum(name in ABLATION_MODEL_NAMES for name in factories))
    estimated_total = len(targets) * len(factories) + sum(
        selected_model_count * len(features) for features in target_features.values()
    )
    progress = ProgressReporter(estimated_total)

    cached_rows_by_model: dict[tuple[str, str], list[dict[str, object]]] = {}
    if args.resume and all_rows:
        previous_frame = pd.DataFrame(all_rows)
        expected_designs_by_target = {
            target: set(data.loc[data[target].notna(), design_column].dropna().astype(str))
            for target in targets
        }
        for target in targets:
            for model_name in factories:
                cached = previous_frame[
                    (previous_frame["target"] == target)
                    & (previous_frame["model"] == model_name)
                    & (previous_frame["feature_set"] == "full")
                ]
                if cached.empty:
                    continue
                if not (cached["num_features"] == len(target_features[target])).all():
                    parser.error(f"Saved feature count differs for {target}/{model_name}; cannot safely resume.")
                random_rows = cached[cached["evaluation_type"] == "random_split"]
                cv_rows = cached[cached["evaluation_type"] == "cross_validation"]
                lodo_rows = cached[cached["evaluation_type"] == "leave_one_design_out"]
                observed_designs = set(lodo_rows["held_out_design"].dropna().astype(str))
                if len(random_rows) != 1 or len(cv_rows) != 1 or observed_designs != expected_designs_by_target[target]:
                    continue
                cached_rows_by_model[(target, model_name)] = cached.to_dict("records")
        progress.completed = len(cached_rows_by_model)
        print(f"Resume checkpoint: reusing {progress.completed} complete model/target experiments; "
              f"incomplete experiments will be rerun.", flush=True)
    print(f"\nProgress plan: {len(targets)} targets, {len(factories)} models. "
          f"At most {estimated_total} model/feature experiments will run. "
          + ("All models use full features; single-feature removal is disabled. " if args.skip_feature_ablation else
             "All models use full features; only the best tree/boosting model uses single-feature removal. ")
          + "Partial CSV files are saved after every completed experiment.", flush=True)

    def run_and_save(target: str, features: list[str], model_name: str, factory: tuple[object, bool],
                     feature_set: str, removed: list[str]) -> list[dict[str, object]]:
        started = progress.starting(target, model_name, feature_set)
        target_reference_ids = reference_experiment_ids if uses_mapped_derived_features(features) else None
        rows = evaluate_experiment(data, target, features, model_name, factory, design_column, feature_set, removed,
                                   errors, args.target_transform, args.group_cv_by_design, target_reference_ids,
                                   args.target_reference_feature, args.exclude_reference_rows_from_training,
                                   args.target_frequency_period_feature)
        all_rows.extend(rows)
        write_partial_results(result_dir, all_rows, feature_removals, errors)
        progress.complete(target, model_name, feature_set, rows, started)
        return rows

    for target in targets:
        print(f"\nRunning target: {target}")
        base_features = target_features[target]
        full_experiments: list[tuple[dict[str, object], tuple[object, bool], list[str]]] = []
        for model_name, factory in factories.items():
            cached_rows = cached_rows_by_model.get((target, model_name))
            if cached_rows is not None:
                rows = cached_rows
                print(f"[RESUMED] using saved result: {target} | {model_name} | full", flush=True)
            else:
                rows = run_and_save(target, base_features, model_name, factory, "full", [])
            full_experiments.append(({"model": model_name, "feature_set": "full", "removed": [], "rows": rows}, factory, base_features))
        # Compare every model on full features, then ablate only the strongest
        # tree/boosting model.  There are deliberately no all-subset combinations.
        full_experiments.sort(key=lambda item: selection_score(item[0]["rows"]), reverse=True)
        selected_for_removal = [] if args.skip_feature_ablation else [item for item in full_experiments if item[0]["model"] in ABLATION_MODEL_NAMES][:1]
        candidate_experiments = full_experiments.copy()
        for info, factory, _ in selected_for_removal:
            baseline_r2 = get_metric(info["rows"], "cross_validation", "r2")
            baseline_mae = get_metric(info["rows"], "cross_validation", "mae")
            for feature in base_features:
                reduced = [item for item in base_features if item != feature]
                rows = run_and_save(target, reduced, info["model"], factory, compact_name([feature]), [feature])
                new_r2 = get_metric(rows, "cross_validation", "r2")
                new_mae = get_metric(rows, "cross_validation", "mae")
                feature_removals.append({"target": target, "model": info["model"], "removed_feature": feature,
                                         "baseline_r2": baseline_r2, "new_r2": new_r2, "r2_change": new_r2 - baseline_r2,
                                         "baseline_mae": baseline_mae, "new_mae": new_mae, "evaluation_type": "cross_validation"})
                write_partial_results(result_dir, all_rows, feature_removals, errors)
                candidate_experiments.append(({"model": info["model"], "feature_set": compact_name([feature]), "removed": [feature], "rows": rows}, factory, reduced))
        candidate_experiments.sort(key=lambda item: selection_score(item[0]["rows"]), reverse=True)
        best_info, best_factory, best_features = candidate_experiments[0]
        best_candidates[target] = (best_info, best_factory, best_features)

    write_partial_results(result_dir, all_rows, feature_removals, errors)
    model_results = pd.DataFrame(all_rows)
    if "r2_std" not in model_results.columns:
        model_results["r2_std"] = np.nan
    pd.DataFrame(exclusions, columns=["target", "excluded_feature", "reason"]).drop_duplicates().to_csv(result_dir / "excluded_features.csv", index=False)
    removal_columns = ["target", "model", "removed_feature", "baseline_r2", "new_r2", "r2_change",
                       "baseline_mae", "new_mae", "evaluation_type"]
    removal_frame = pd.DataFrame(feature_removals, columns=removal_columns)
    if not removal_frame.empty:
        removal_frame = removal_frame.sort_values(["target", "r2_change"], ascending=[True, False])
    removal_frame.to_csv(result_dir / "feature_removal_results.csv", index=False)
    pd.DataFrame(errors, columns=["target", "model", "feature_set", "evaluation_type", "held_out_design", "error"]).to_csv(result_dir / "experiment_errors.csv", index=False)

    summaries = []
    for target, (info, factory, features) in best_candidates.items():
        rows = info["rows"]
        random_r2 = get_metric(rows, "random_split", "r2")
        cv_r2 = get_metric(rows, "cross_validation", "r2")
        cv_std = get_metric(rows, "cross_validation", "r2_std")
        lodo_rows = [row for row in rows if row["evaluation_type"] == "leave_one_design_out"]
        valid_lodo = [row for row in lodo_rows if pd.notna(row["r2"])]
        worst = min(valid_lodo, key=lambda row: row["r2"]) if valid_lodo else {}
        summaries.append({"target": target, "best_model": info["model"], "best_feature_set": info["feature_set"],
                          "removed_features": ",".join(info["removed"]) if info["removed"] else "None", "number_of_features": len(features),
                          "random_split_r2": random_r2, "cv_mean_r2": cv_r2, "cv_std_r2": cv_std,
                          "mean_leave_one_design_out_r2": lodo_mean(rows), "worst_design": worst.get("held_out_design", ""),
                          "selection_lodo_mean_r2": lodo_mean_for_selection(rows),
                          "worst_design_r2": worst.get("r2", np.nan), "mae": get_metric(rows, "cross_validation", "mae"),
                          "rmse": get_metric(rows, "cross_validation", "rmse"), "selection_score": selection_score(rows),
                          "target_transform": args.target_transform})
        create_plots(target, data, features, info, model_results, removal_frame, factory, design_column, plot_dir,
                     args.target_transform, args.target_reference_feature, reference_experiment_ids,
                     args.exclude_reference_rows_from_training, args.target_frequency_period_feature)
    best_frame = pd.DataFrame(summaries)
    best_frame.to_csv(result_dir / "best_models.csv", index=False)
    lodo_frame = model_results[model_results.evaluation_type == "leave_one_design_out"][["target", "model", "feature_set", "held_out_design", "train_rows", "test_rows", "held_out_test_rows", "reference_rows_excluded", "reference_rows_excluded_from_cv_lodo", "test_target_unique_values", "r2", "mae", "rmse"]]
    lodo_frame.to_csv(result_dir / "design_generalization.csv", index=False)

    print("\n" + "=" * 72)
    for summary in summaries:
        multiplier = lodo_frame[(lodo_frame.target == summary["target"]) & (lodo_frame.model == summary["best_model"]) & (lodo_frame.feature_set == summary["best_feature_set"]) & (lodo_frame.held_out_design.astype(str).str.lower() == "multiplier")]
        multiplier_r2 = multiplier.iloc[0].r2 if not multiplier.empty else np.nan
        print(f"\nTARGET: {summary['target']}")
        print(f"Best model: {summary['best_model']}")
        print(f"Best features: {summary['number_of_features']}")
        print(f"Removed features: {summary['removed_features']}")
        print(f"Random split R²: {summary['random_split_r2']:.4f}")
        print(f"5-fold CV R²: {summary['cv_mean_r2']:.4f} ± {summary['cv_std_r2']:.4f}")
        print(f"Mean leave-one-design-out R²: {summary['mean_leave_one_design_out_r2']:.4f}")
        print(f"Multiplier held-out R²: {multiplier_r2:.4f}")
        print(f"MAE: {summary['mae']:.6g}")
        print(f"RMSE: {summary['rmse']:.6g}")
    print(f"\nCSV results: {result_dir.resolve()}\nPlots: {plot_dir.resolve()}")
    if errors:
        print(f"WARNING: {len(errors)} evaluation errors were recorded in {result_dir / 'experiment_errors.csv'}", file=sys.stderr)


if __name__ == "__main__":
    main()
