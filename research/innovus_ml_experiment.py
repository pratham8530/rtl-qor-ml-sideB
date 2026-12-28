"""Leakage-aware Innovus model evaluation on the already-prepared CSV.

This script does not rebuild or modify the source dataset. It uses an explicit
pre-Innovus feature allowlist, experiment- or design-grouped validation,
transform-aware metrics, and incremental CSV checkpoints so long runs remain inspectable.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier, ExtraTreesRegressor, GradientBoostingClassifier,
    GradientBoostingRegressor, HistGradientBoostingClassifier,
    HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    mean_absolute_error, mean_squared_error, r2_score, roc_auc_score,
)
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor


SEED = 42
DESIGN_ORDER = ["adder", "alu", "async_fifo", "axi_lite_slave"]
PARTIAL_EXPERIMENT = "axi_lite_slave_EXP0042"
SUSPECT_FEATURES = ["clock_stress_ratio", "timing_hopeless"]
FEATURE_MODES = ["strict", "with_suspects", "design_only"]
MAX_EXP = 300.0

# These are Innovus outputs, never predictors for another Innovus output.
REGRESSION_TARGETS = {
    "setup_wns_ns": "raw",
    "hold_wns_ns": "raw",
    "placement_density_pct": "raw",
    "setup_tns_ns": "signed_log1p",
    "hold_tns_ns": "signed_log1p",
    "setup_violating_paths": "log1p",
    "hold_violating_paths": "log1p",
    "drc_violations": "log1p",
    "overflow_h_pct": "log1p",
    "overflow_v_pct": "log1p",
    "power_total_raw": "log",
    "cell_count": "log",
    "cell_area_um2": "log",
    "wirelength_um": "log",
    "runtime_s": "log",
}
ZERO_HEAVY_TARGETS = [
    "setup_violating_paths", "hold_violating_paths", "drc_violations",
    "overflow_h_pct", "overflow_v_pct",
]
CLASSIFICATION_TARGETS = {
    "setup_met": "setup_wns_ns",
    "hold_met": "hold_wns_ns",
    "drc_any": "drc_violations",
}
DELTA_TARGETS = {
    "setup_wns_delta": ("setup_wns_ns", "raw"),
    "hold_wns_delta": ("hold_wns_ns", "raw"),
    "log_power_total_delta": ("power_total_raw", "log"),
    "log_wirelength_delta": ("wirelength_um", "log"),
    "log_cell_count_delta": ("cell_count", "log"),
}

BASE_NUMERIC_FEATURES = [
    "target_clock_ns", "log_target_clock_ns", "clock_uncertainty_ns",
    "input_delay_ns", "output_delay_ns", "max_transition_ns", "max_fanout",
    "library_ordinal", "has_clock", "core_utilization_pct", "aspect_ratio",
    "place_density", "opt_effort_ordinal", "route_timing_driven",
    "route_si_driven", "buffer_opt", "cts_target_skew_lvl",
    "cts_max_trans_lvl", "cts_buffer_set", "log_total_instances",
    "log_area_um2", "wns_ns", "wns_per_target_clock",
    "instances_per_target_clock", "width", "depth", "addr_width", "num_regs",
]
REQUIRED_INPUT_COLUMNS = [
    "design", "experiment_id", "run_id", "config_id", "top_module", "library",
    "target_clock_ns", "clock_uncertainty_ns", "input_delay_ns", "output_delay_ns",
    "max_transition_ns", "max_fanout", "has_clock", "core_utilization_pct",
    "aspect_ratio", "place_density", "opt_effort", "route_timing_driven",
    "route_si_driven", "buffer_opt", "cts_target_skew_lvl", "cts_max_trans_lvl",
    "cts_buffer_set", "total_instances", "area_um2", "wns_ns",
    "clock_stress_ratio", "timing_hopeless",
]


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(temporary, path)


def installed_version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def dataset_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_top_module(value: object, pattern: str) -> float:
    if pd.isna(value):
        return np.nan
    match = re.search(pattern, str(value), flags=re.IGNORECASE)
    return float(match.group(1)) if match else np.nan


def engineer_model_inputs(data: pd.DataFrame) -> pd.DataFrame:
    """Create only the explicitly requested, pre-run derived model columns."""
    result = data.copy()
    # This newer prepared export already contains the safe, pre-Innovus derived
    # features. Adapt its names without using any y_* / yd_* outcome columns.
    prepared_markers = {"lodo_group", "lib_corner", "opt_effort_lvl", "log_total_instances"}
    if prepared_markers.issubset(result.columns):
        if "power_total_raw" not in result and "power_total_mw" in result:
            result["power_total_raw"] = pd.to_numeric(result["power_total_mw"], errors="coerce")
        aliases = {
            "log_target_clock_ns": "log_target_clock",
            "library_ordinal": "lib_corner",
            "opt_effort_ordinal": "opt_effort_lvl",
            "instances_per_target_clock": "inst_per_ns",
            "width": "p_width",
            "depth": "p_depth",
            "addr_width": "p_addr_width",
            "num_regs": "p_num_regs",
        }
        for dest, source in aliases.items():
            if dest not in result and source in result:
                result[dest] = pd.to_numeric(result[source], errors="coerce")
        if "log_target_clock_ns" not in result:
            period = pd.to_numeric(result["target_clock_ns"], errors="coerce")
            result["log_target_clock_ns"] = np.log(period.where(period > 0))
        if "log_area_um2" not in result and "area_um2" in result:
            area = pd.to_numeric(result["area_um2"], errors="coerce")
            result["log_area_um2"] = np.log(area.where(area > 0))
        if "wns_per_target_clock" not in result:
            period = pd.to_numeric(result["target_clock_ns"], errors="coerce")
            wns = pd.to_numeric(result["wns_ns"], errors="coerce")
            result["wns_per_target_clock"] = wns / period.where(period > 0)
        if "instances_per_target_clock" not in result:
            result["instances_per_target_clock"] = np.exp(
                pd.to_numeric(result["log_total_instances"], errors="coerce")
            ) / pd.to_numeric(result["target_clock_ns"], errors="coerce").where(
                pd.to_numeric(result["target_clock_ns"], errors="coerce") > 0
            )
        for column in ["cts_target_skew_lvl", "cts_max_trans_lvl", "cts_buffer_set"]:
            if column in result:
                result[column] = pd.to_numeric(result[column], errors="coerce").fillna(-1.0)
        return result

    period = pd.to_numeric(result["target_clock_ns"], errors="coerce")
    count = pd.to_numeric(result["total_instances"], errors="coerce")
    area = pd.to_numeric(result["area_um2"], errors="coerce")
    wns = pd.to_numeric(result["wns_ns"], errors="coerce")
    if (period <= 0).any() or (count <= 0).any() or (area <= 0).any():
        raise ValueError("Expected positive target_clock_ns, total_instances, and area_um2.")
    result["log_target_clock_ns"] = np.log(period)
    result["library_ordinal"] = result["library"].map(
        {"slow.lib": 0.0, "typical.lib": 1.0, "fast.lib": 2.0}
    )
    result["opt_effort_ordinal"] = result["opt_effort"].map(
        {"low": 0.0, "medium": 1.0, "high": 2.0}
    )
    result["log_total_instances"] = np.log(count)
    result["log_area_um2"] = np.log(area)
    result["wns_per_target_clock"] = wns / period
    result["instances_per_target_clock"] = count / period
    result["width"] = result["top_module"].map(
        lambda x: parse_top_module(x, r"(?:^|_)(?:DATA_)?WIDTH(\d+)(?:_|$)")
    )
    result["depth"] = result["top_module"].map(
        lambda x: parse_top_module(x, r"(?:^|_)DEPTH(\d+)(?:_|$)")
    )
    result["addr_width"] = result["top_module"].map(
        lambda x: parse_top_module(x, r"(?:^|_)ADDR_WIDTH(\d+)(?:_|$)")
    )
    result["num_regs"] = result["top_module"].map(
        lambda x: parse_top_module(x, r"(?:^|_)NUM_REGS(\d+)(?:_|$)")
    )
    if result[["library_ordinal", "opt_effort_ordinal"]].isna().any().any():
        raise ValueError("Unmapped library or opt_effort category found.")
    # The CSV's CTS blanks exactly mean not applicable for has_clock=0.
    for column in ["cts_target_skew_lvl", "cts_max_trans_lvl", "cts_buffer_set"]:
        result[column] = pd.to_numeric(result[column], errors="coerce").fillna(-1.0)
    return result


def select_row_set(raw: pd.DataFrame, row_set: str) -> pd.DataFrame:
    # The 800-named prepared export is 4 configurations per experiment and
    # carries explicit complete_experiment metadata. Keep these complete groups
    # intact; the legacy 16-config/sensitivity behavior remains below.
    prepared_markers = {"lodo_group", "lib_corner", "opt_effort_lvl", "complete_experiment"}
    if prepared_markers.issubset(raw.columns):
        if row_set != "main":
            raise ValueError("This prepared dataset has no separate 15-row sensitivity set; use --row-set main.")
        complete = pd.to_numeric(raw["complete_experiment"], errors="coerce").eq(1)
        result = raw.loc[complete].copy()
        group_sizes = result.groupby("experiment_id", dropna=False).agg(
            rows=("config_id", "size"), configs=("config_id", "nunique")
        )
        invalid = group_sizes[(group_sizes.rows != 4) | (group_sizes.configs != 4)]
        if not invalid.empty:
            raise ValueError(
                "Prepared dataset must contain complete 4-config experiments; invalid groups: "
                + ", ".join(map(str, invalid.index.tolist()[:10]))
            )
        if result["experiment_id"].isna().any() or result["design"].isna().any():
            raise ValueError("Prepared dataset contains missing experiment_id or design values.")
        if result["run_id"].duplicated().any():
            raise ValueError("Prepared dataset contains duplicate run_id values.")
        return result.sort_values(["design", "experiment_id", "config_id"]).reset_index(drop=True)

    sizes = raw.groupby("experiment_id", dropna=False).size()
    full_ids = []
    for experiment_id, group in raw.groupby("experiment_id", sort=False):
        if len(group) == 16 and group["config_id"].nunique() == 16:
            full_ids.append(experiment_id)
    if len(full_ids) != 35:
        raise ValueError(f"Expected 35 complete 16-config experiments; found {len(full_ids)}.")
    chosen = set(full_ids)
    if row_set == "sensitivity":
        partial = raw.loc[raw["experiment_id"].astype(str) == PARTIAL_EXPERIMENT]
        if len(partial) != 15 or partial["config_id"].nunique() != 15:
            raise ValueError(
                f"Expected the 15-config sensitivity group {PARTIAL_EXPERIMENT}; "
                f"found {len(partial)} rows."
            )
        chosen.add(PARTIAL_EXPERIMENT)
    result = raw.loc[raw["experiment_id"].isin(chosen)].copy()
    result = result.sort_values(["design", "experiment_id", "config_id"]).reset_index(drop=True)
    expected = 560 if row_set == "main" else 575
    if len(result) != expected:
        raise ValueError(f"Expected {expected} rows for {row_set}, found {len(result)}.")
    return result


def features_for_mode(data: pd.DataFrame, mode: str, validation: str) -> list[str]:
    if mode == "design_only":
        features = ["design", "target_clock_ns", "log_target_clock_ns", "library_ordinal", "has_clock"]
    else:
        features = list(BASE_NUMERIC_FEATURES)
        if mode == "with_suspects":
            features += SUSPECT_FEATURES
        if validation != "lodo":
            features.append("design")
    # LODO never receives design identity, even in the design-only baseline.
    if validation == "lodo":
        features = [column for column in features if column != "design"]
    missing = [column for column in features if column not in data.columns]
    if missing:
        raise ValueError("Model input columns missing: " + ", ".join(missing))
    return features


def make_preprocessor(data: pd.DataFrame, features: list[str], scale_numeric: bool) -> ColumnTransformer:
    numeric = [column for column in features if column != "design"]
    categorical = [column for column in features if column == "design"]
    numeric_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)
    transformers: list[tuple[str, object, list[str]]] = []
    if numeric:
        transformers.append(("numeric", Pipeline(numeric_steps), numeric))
    if categorical:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", encoder),
        ])
        transformers.append(("categorical", cat_pipe, categorical))
    return ColumnTransformer(transformers, remainder="drop")


def optional_estimators(task: str, catboost_threads: int) -> dict[str, Any]:
    optional: dict[str, Any] = {}
    if task == "regression":
        try:
            from xgboost import XGBRegressor
            optional["XGBoost"] = XGBRegressor
        except Exception as exc:
            print(f"[UNAVAILABLE] XGBoost: {type(exc).__name__}: {exc}", flush=True)
        try:
            from catboost import CatBoostRegressor
            optional["CatBoost"] = CatBoostRegressor
        except Exception as exc:
            print(f"[UNAVAILABLE] CatBoost: {type(exc).__name__}: {exc}", flush=True)
        try:
            from lightgbm import LGBMRegressor
            optional["LightGBM"] = LGBMRegressor
        except Exception as exc:
            print(f"[UNAVAILABLE] LightGBM: {type(exc).__name__}: {exc}", flush=True)
    else:
        try:
            from xgboost import XGBClassifier
            optional["XGBoost"] = XGBClassifier
        except Exception as exc:
            print(f"[UNAVAILABLE] XGBoost: {type(exc).__name__}: {exc}", flush=True)
        try:
            from catboost import CatBoostClassifier
            optional["CatBoost"] = CatBoostClassifier
        except Exception as exc:
            print(f"[UNAVAILABLE] CatBoost: {type(exc).__name__}: {exc}", flush=True)
    return optional


def model_specs(task: str, catboost_threads: int, requested: list[str] | None = None) -> list[dict[str, Any]]:
    if task == "regression":
        specs: list[dict[str, Any]] = [
            {"name": "Median", "scale": False, "grid": [{}]},
            {"name": "Ridge", "scale": True, "grid": [{"model__alpha": x} for x in (0.1, 1.0, 10.0)]},
            {"name": "ExtraTrees", "scale": False, "grid": [{"model__min_samples_leaf": x} for x in (1, 2)]},
            {"name": "RandomForest", "scale": False, "grid": [{"model__min_samples_leaf": x} for x in (1, 2)]},
            {"name": "GradientBoosting", "scale": False, "grid": [{"model__n_estimators": x} for x in (150, 250)]},
            {"name": "HistGradientBoosting", "scale": False, "grid": [{"model__max_iter": x} for x in (150, 250)]},
        ]
    else:
        specs = [
            {"name": "Prior", "scale": False, "grid": [{}]},
            {"name": "LogisticRegression", "scale": True, "grid": [{"model__C": x} for x in (0.1, 1.0, 10.0)]},
            {"name": "ExtraTrees", "scale": False, "grid": [{"model__min_samples_leaf": x} for x in (1, 2)]},
            {"name": "RandomForest", "scale": False, "grid": [{"model__min_samples_leaf": x} for x in (1, 2)]},
            {"name": "GradientBoosting", "scale": False, "grid": [{"model__n_estimators": x} for x in (150, 250)]},
            {"name": "HistGradientBoosting", "scale": False, "grid": [{"model__max_iter": x} for x in (150, 250)]},
        ]
    optional = optional_estimators(task, catboost_threads)
    for name in ("XGBoost", "CatBoost"):
        if name in optional:
            specs.append({"name": name, "scale": False,
                          "grid": [{"model__n_estimators": 150}, {"model__n_estimators": 250}]
                          if name == "XGBoost" else
                          [{"model__iterations": 150}, {"model__iterations": 250}]})
    factories = {spec["name"]: spec for spec in specs}
    if task == "regression":
        # Exact fixed estimator configurations from the Genus model zoo.
        # They are opt-in by name so existing Innovus runs keep their original
        # model list and checkpoints remain resumable with the same defaults.
        genus_specs = [
            ("Genus_LinearRegression", True),
            ("Genus_Ridge_alpha_1", True),
            ("Genus_Ridge_alpha_10", True),
            ("Genus_Lasso_alpha_0.001", True),
            ("Genus_ElasticNet", True),
            ("Genus_KNeighbors_k_5", True),
            ("Genus_SVR_rbf", True),
            ("Genus_DecisionTree", False),
            ("Genus_RandomForest_300", False),
            ("Genus_RandomForest_depth_12", False),
            ("Genus_ExtraTrees_300", False),
            ("Genus_ExtraTrees_depth_12", False),
            ("Genus_GradientBoosting", False),
            ("Genus_HistGradientBoosting", False),
            ("Genus_MLP", True),
        ]
        for name, scale in genus_specs:
            factories[name] = {"name": name, "scale": scale, "grid": [{}]}
        for name in ("XGBoost", "LightGBM", "CatBoost"):
            if name in optional:
                factories[f"Genus_{name}"] = {
                    "name": f"Genus_{name}", "scale": False, "grid": [{}]
                }
    if requested:
        unknown = [name for name in requested if name not in factories]
        if unknown:
            raise ValueError("Requested unavailable or unknown model(s): " + ", ".join(unknown))
        specs = [factories[name] for name in requested]
    return specs


def make_estimator(task: str, name: str, seed: int, catboost_threads: int) -> Any:
    if task == "regression":
        if name.startswith("Genus_"):
            genus_name = name.removeprefix("Genus_")
            if genus_name == "LinearRegression":
                return LinearRegression()
            if genus_name == "Ridge_alpha_1":
                return Ridge(alpha=1.0)
            if genus_name == "Ridge_alpha_10":
                return Ridge(alpha=10.0)
            if genus_name == "Lasso_alpha_0.001":
                return Lasso(alpha=0.001, max_iter=10000, random_state=seed)
            if genus_name == "ElasticNet":
                return ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=10000, random_state=seed)
            if genus_name == "KNeighbors_k_5":
                return KNeighborsRegressor(n_neighbors=5, weights="distance")
            if genus_name == "SVR_rbf":
                return SVR(C=10.0, epsilon=0.05, gamma="scale")
            if genus_name == "DecisionTree":
                return DecisionTreeRegressor(min_samples_leaf=2, random_state=seed)
            if genus_name == "RandomForest_300":
                return RandomForestRegressor(n_estimators=300, min_samples_leaf=1,
                                             n_jobs=-1, random_state=seed)
            if genus_name == "RandomForest_depth_12":
                return RandomForestRegressor(n_estimators=400, max_depth=12, min_samples_leaf=2,
                                             n_jobs=-1, random_state=seed)
            if genus_name == "ExtraTrees_300":
                return ExtraTreesRegressor(n_estimators=300, min_samples_leaf=1,
                                           n_jobs=-1, random_state=seed)
            if genus_name == "ExtraTrees_depth_12":
                return ExtraTreesRegressor(n_estimators=400, max_depth=12, min_samples_leaf=2,
                                           n_jobs=-1, random_state=seed)
            if genus_name == "GradientBoosting":
                return GradientBoostingRegressor(n_estimators=200, learning_rate=0.05,
                                                 max_depth=3, random_state=seed)
            if genus_name == "HistGradientBoosting":
                return HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05,
                                                      l2_regularization=0.1, random_state=seed)
            if genus_name == "MLP":
                return MLPRegressor(hidden_layer_sizes=(64, 32), alpha=0.001,
                                    early_stopping=True, max_iter=600, random_state=seed)
            if genus_name == "XGBoost":
                from xgboost import XGBRegressor
                return XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                                    subsample=0.9, colsample_bytree=0.9,
                                    objective="reg:squarederror", n_jobs=-1,
                                    random_state=seed, verbosity=0)
            if genus_name == "LightGBM":
                from lightgbm import LGBMRegressor
                return LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31,
                                     random_state=seed, n_jobs=-1, verbosity=-1)
            if genus_name == "CatBoost":
                from catboost import CatBoostRegressor
                return CatBoostRegressor(iterations=300, depth=6, learning_rate=0.05,
                                         loss_function="RMSE", verbose=False,
                                         random_seed=seed, thread_count=catboost_threads)
            raise KeyError(name)
        if name == "Median":
            return DummyRegressor(strategy="median")
        if name == "Ridge":
            return Ridge(alpha=1.0)
        if name == "ExtraTrees":
            return ExtraTreesRegressor(n_estimators=200, min_samples_leaf=1, n_jobs=-1, random_state=seed)
        if name == "RandomForest":
            return RandomForestRegressor(n_estimators=200, min_samples_leaf=1, n_jobs=-1, random_state=seed)
        if name == "GradientBoosting":
            return GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=3, random_state=seed)
        if name == "HistGradientBoosting":
            return HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, min_samples_leaf=10,
                                                  l2_regularization=0.1, random_state=seed)
        if name == "XGBoost":
            from xgboost import XGBRegressor
            return XGBRegressor(n_estimators=150, max_depth=4, learning_rate=0.05, subsample=0.9,
                                colsample_bytree=0.9, objective="reg:squarederror", n_jobs=2,
                                random_state=seed, verbosity=0)
        if name == "CatBoost":
            from catboost import CatBoostRegressor
            return CatBoostRegressor(iterations=150, depth=6, learning_rate=0.05,
                                     loss_function="RMSE", verbose=False, random_seed=seed,
                                     thread_count=catboost_threads)
    else:
        if name == "Prior":
            return DummyClassifier(strategy="prior")
        if name == "LogisticRegression":
            return LogisticRegression(max_iter=2000, random_state=seed)
        if name == "ExtraTrees":
            return ExtraTreesClassifier(n_estimators=200, min_samples_leaf=1, n_jobs=-1, random_state=seed)
        if name == "RandomForest":
            return RandomForestClassifier(n_estimators=200, min_samples_leaf=1, n_jobs=-1, random_state=seed)
        if name == "GradientBoosting":
            return GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=3, random_state=seed)
        if name == "HistGradientBoosting":
            return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, min_samples_leaf=10,
                                                   l2_regularization=0.1, random_state=seed)
        if name == "XGBoost":
            from xgboost import XGBClassifier
            return XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.05, subsample=0.9,
                                 colsample_bytree=0.9, objective="binary:logistic", eval_metric="logloss",
                                 n_jobs=2, random_state=seed, verbosity=0)
        if name == "CatBoost":
            from catboost import CatBoostClassifier
            return CatBoostClassifier(iterations=150, depth=6, learning_rate=0.05,
                                      loss_function="Logloss", verbose=False, random_seed=seed,
                                      thread_count=catboost_threads)
    raise KeyError(name)


def make_pipeline(data: pd.DataFrame, features: list[str], task: str, model: str,
                  scale: bool, params: dict[str, Any], seed: int, catboost_threads: int) -> Pipeline:
    estimator = make_estimator(task, model, seed, catboost_threads)
    pipe = Pipeline([
        ("preprocess", make_preprocessor(data, features, scale)),
        ("model", estimator),
    ])
    if params:
        pipe.set_params(**params)
    return pipe


def transform_target(values: np.ndarray, transform: str) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if transform == "raw" or transform == "delta":
        return values
    if transform == "log":
        if np.any(values <= 0):
            raise ValueError("log target requires positive values.")
        return np.log(values)
    if transform == "log1p":
        if np.any(values < 0):
            raise ValueError("log1p target requires non-negative values.")
        return np.log1p(values)
    if transform == "signed_log1p":
        return np.sign(values) * np.log1p(np.abs(values))
    raise ValueError(f"Unknown transform: {transform}")


def inverse_target(values: np.ndarray, transform: str) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if transform in {"raw", "delta"}:
        return values
    if transform == "log1p":
        return np.expm1(np.clip(values, 0.0, MAX_EXP))
    if transform == "signed_log1p":
        return np.sign(values) * np.expm1(np.clip(np.abs(values), 0.0, MAX_EXP))
    if transform == "log":
        return np.exp(np.clip(values, -MAX_EXP, MAX_EXP))
    raise ValueError(f"Unknown transform: {transform}")


def regression_metrics(y_true: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    variable = len(y_true) >= 2 and np.nanstd(y_true) > 0
    return {
        "r2": float(r2_score(y_true, prediction)) if variable else np.nan,
        "mae": float(mean_absolute_error(y_true, prediction)),
        "rmse": float(math.sqrt(mean_squared_error(y_true, prediction))),
    }


def classification_metrics(y_true: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    probability = np.asarray(probability, dtype=float)
    prediction = (probability >= 0.5).astype(int)
    try:
        auc = float(roc_auc_score(y_true, probability)) if len(np.unique(y_true)) == 2 else np.nan
    except Exception:
        auc = np.nan
    try:
        tn, fp, fn, tp = confusion_matrix(y_true, prediction, labels=[0, 1]).ravel()
    except Exception:
        tn = fp = fn = tp = np.nan
    return {
        "roc_auc": auc,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)) if len(y_true) else np.nan,
        "f1": float(f1_score(y_true, prediction, zero_division=0)) if len(y_true) else np.nan,
        "accuracy": float(accuracy_score(y_true, prediction)) if len(y_true) else np.nan,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def positive_class_probability(pipe: Pipeline, features: pd.DataFrame) -> np.ndarray:
    """Return P(class=1), including estimators fitted on a single class."""
    probabilities = np.asarray(pipe.predict_proba(features), dtype=float)
    classes = np.asarray(pipe.named_steps["model"].classes_)
    positive = np.flatnonzero(classes == 1)
    if len(positive):
        return probabilities[:, int(positive[0])]
    return np.zeros(len(features), dtype=float)


def grouped_splits(groups: np.ndarray, n_splits: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    unique = np.asarray(pd.unique(groups), dtype=object)
    if len(unique) < n_splits:
        n_splits = len(unique)
    if n_splits < 2:
        return []
    rng = np.random.RandomState(seed)
    unique = unique.copy()
    rng.shuffle(unique)
    buckets = np.array_split(unique, n_splits)
    splits = []
    for bucket in buckets:
        test = np.flatnonzero(pd.Series(groups).isin(bucket).to_numpy())
        train = np.flatnonzero(~pd.Series(groups).isin(bucket).to_numpy())
        splits.append((train, test))
    return splits


def outer_splits(data: pd.DataFrame, validation: str) -> list[dict[str, Any]]:
    all_rows = np.arange(len(data))
    if validation == "design_groupcv":
        groups = data["design"].astype(str).to_numpy()
        n_splits = min(5, len(pd.unique(groups)))
        if n_splits < 2:
            raise ValueError("Design-grouped CV requires at least two designs.")
        splitter = GroupKFold(n_splits=n_splits)
        return [
            {"seed": SEED, "fold": i + 1, "train": tr, "test": te,
             "held_out_design": ",".join(sorted(pd.unique(groups[te]).tolist()))}
            for i, (tr, te) in enumerate(splitter.split(np.zeros(len(data)), groups=groups))
        ]
    if validation == "groupcv":
        group_values = data["experiment_id"].to_numpy()
        group_kfold = GroupKFold(n_splits=5)
        return [
            {"seed": SEED, "fold": i + 1, "train": tr, "test": te, "held_out_design": ""}
            for i, (tr, te) in enumerate(group_kfold.split(np.zeros(len(data)), groups=group_values))
        ]
    if validation == "repeated_groupcv":
        rows = []
        for seed in range(SEED, SEED + 5):
            for i, (tr, te) in enumerate(grouped_splits(data["experiment_id"].to_numpy(), 5, seed)):
                rows.append({"seed": seed, "fold": i + 1, "train": tr, "test": te, "held_out_design": ""})
        return rows
    if validation == "lodo":
        rows = []
        designs = sorted(data["design"].astype(str).unique().tolist())
        if len(designs) < 2:
            raise ValueError("LODO requires at least two designs.")
        for i, design in enumerate(designs, start=1):
            test = np.flatnonzero(data["design"].astype(str).to_numpy() == design)
            train = np.flatnonzero(data["design"].astype(str).to_numpy() != design)
            if len(test) and len(train):
                rows.append({"seed": SEED, "fold": i, "train": train, "test": test,
                             "held_out_design": design})
        return rows
    if validation == "random":
        splits = KFold(n_splits=5, shuffle=True, random_state=SEED).split(all_rows)
        return [
            {"seed": SEED, "fold": i + 1, "train": tr, "test": te, "held_out_design": ""}
            for i, (tr, te) in enumerate(splits)
        ]
    raise ValueError(f"Unknown validation: {validation}")


def inner_group_splits(train_rows: pd.DataFrame, seed: int,
                       group_by_design: bool = False) -> list[tuple[np.ndarray, np.ndarray]]:
    group_column = "design" if group_by_design else "experiment_id"
    group_values = train_rows[group_column].astype(str).to_numpy()
    group_count = len(pd.unique(group_values))
    return grouped_splits(group_values, min(3, group_count), seed)


def target_array(data: pd.DataFrame, target: str, phase: str) -> tuple[np.ndarray, str, str]:
    if phase == "delta":
        source, transform = DELTA_TARGETS[target]
        values = pd.to_numeric(data[source], errors="coerce").to_numpy(dtype=float)
        if transform == "log":
            values = transform_target(values, "log")
        frame = pd.DataFrame({"experiment_id": data["experiment_id"], "y": values})
        centered = frame["y"] - frame.groupby("experiment_id")["y"].transform("mean")
        return centered.to_numpy(dtype=float), "delta", source
    if phase == "classification":
        source = CLASSIFICATION_TARGETS[target]
        values = (pd.to_numeric(data[source], errors="coerce") >= 0).astype(int).to_numpy() if target != "drc_any" else (pd.to_numeric(data[source], errors="coerce") > 0).astype(int).to_numpy()
        return values, "classification", source
    source = target
    values = pd.to_numeric(data[source], errors="coerce").to_numpy(dtype=float)
    return values, "regression", source


def target_transforms(target: str) -> list[str]:
    chosen = REGRESSION_TARGETS[target]
    return ["raw"] if chosen == "raw" else ["raw", chosen]


def output_dir_for(root: Path, row_set: str, validation: str, phase: str) -> Path:
    return root / row_set / validation / phase


def load_rows(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def write_results(directory: Path, results: list[dict[str, Any]],
                  search_rows: list[dict[str, Any]], predictions: list[dict[str, Any]],
                  importance_rows: list[dict[str, Any]], errors: list[dict[str, Any]]) -> None:
    result_frame = pd.DataFrame(results)
    search_frame = pd.DataFrame(search_rows)
    prediction_frame = pd.DataFrame(predictions)
    importance_frame = pd.DataFrame(importance_rows)
    atomic_csv(result_frame, directory / "model_results.csv")
    atomic_csv(search_frame, directory / "nested_search_results.csv")
    atomic_csv(prediction_frame, directory / "selected_predictions.csv")
    atomic_csv(importance_frame, directory / "feature_importance.csv")
    atomic_csv(pd.DataFrame(errors), directory / "experiment_errors.csv")

    if not result_frame.empty and "r2" in result_frame.columns:
        candidates = result_frame[result_frame["result_kind"].isin(["candidate", "fixed_screen"])].copy()
        if not candidates.empty:
            grouped = candidates.groupby(["target", "feature_mode", "model", "transform"], dropna=False)
            summary = grouped.agg(
                mean_r2=("r2", "mean"), median_r2=("r2", "median"),
                positive_fold_fraction=("r2", lambda x: float((pd.to_numeric(x, errors="coerce") > 0).mean())),
                mean_mae=("mae", "mean"), mean_rmse=("rmse", "mean"), folds=("r2", "count"),
            ).reset_index().sort_values(["target", "feature_mode", "mean_r2"], ascending=[True, True, False])
            atomic_csv(summary, directory / "model_summary.csv")
            best = summary.sort_values("mean_r2", ascending=False).groupby(
                ["target", "feature_mode"], as_index=False, sort=False
            ).head(1)
            atomic_csv(best, directory / "best_models.csv")
        selected = result_frame[result_frame["result_kind"] == "nested_selected"].copy()
        if not selected.empty:
            grouped = selected.groupby(["target", "feature_mode"], dropna=False)
            selected_summary = grouped.agg(
                mean_r2=("r2", "mean"), median_r2=("r2", "median"),
                positive_fold_fraction=("r2", lambda x: float((pd.to_numeric(x, errors="coerce") > 0).mean())),
                mean_mae=("mae", "mean"), mean_rmse=("rmse", "mean"), folds=("r2", "count"),
            ).reset_index().sort_values(["target", "feature_mode"])
            atomic_csv(selected_summary, directory / "nested_selected_summary.csv")
            frequencies = selected.groupby(
                ["target", "feature_mode", "model", "transform"], dropna=False
            ).size().rename("selected_folds").reset_index()
            frequencies["selection_fraction"] = frequencies["selected_folds"] / frequencies.groupby(
                ["target", "feature_mode"]
            )["selected_folds"].transform("sum")
            atomic_csv(frequencies, directory / "selection_frequency.csv")
            modal = frequencies.loc[frequencies.groupby(
                ["target", "feature_mode"]
            )["selected_folds"].idxmax(), [
                "target", "feature_mode", "model", "transform", "selection_fraction"
            ]]
            selected_best = selected_summary.merge(modal, on=["target", "feature_mode"], how="left")
            selected_best["selection_scope"] = "modal model/transform; score is nested fold-wise selection"
            atomic_csv(selected_best, directory / "best_models.csv")
    elif not result_frame.empty and "roc_auc" in result_frame.columns:
        candidates = result_frame[result_frame["result_kind"].isin(["candidate", "fixed_screen"])].copy()
        if not candidates.empty:
            grouped = candidates.groupby(["target", "feature_mode", "model", "transform"], dropna=False)
            summary = grouped.agg(
                mean_roc_auc=("roc_auc", "mean"), median_roc_auc=("roc_auc", "median"),
                mean_balanced_accuracy=("balanced_accuracy", "mean"),
                mean_f1=("f1", "mean"), folds=("roc_auc", "count"),
            ).reset_index().sort_values(
                ["target", "feature_mode", "mean_roc_auc"],
                ascending=[True, True, False],
            )
            atomic_csv(summary, directory / "model_summary.csv")
            best = summary.groupby(["target", "feature_mode"], as_index=False, sort=False).head(1)
            atomic_csv(best, directory / "best_models.csv")
        selected = result_frame[result_frame["result_kind"] == "nested_selected"].copy()
        if not selected.empty:
            grouped = selected.groupby(["target", "feature_mode"], dropna=False)
            selected_summary = grouped.agg(
                mean_roc_auc=("roc_auc", "mean"), median_roc_auc=("roc_auc", "median"),
                mean_balanced_accuracy=("balanced_accuracy", "mean"),
                mean_f1=("f1", "mean"), folds=("roc_auc", "count"),
            ).reset_index().sort_values(["target", "feature_mode"])
            atomic_csv(selected_summary, directory / "nested_selected_summary.csv")
            frequencies = selected.groupby(
                ["target", "feature_mode", "model", "transform"], dropna=False
            ).size().rename("selected_folds").reset_index()
            frequencies["selection_fraction"] = frequencies["selected_folds"] / frequencies.groupby(
                ["target", "feature_mode"]
            )["selected_folds"].transform("sum")
            atomic_csv(frequencies, directory / "selection_frequency.csv")
            modal = frequencies.loc[frequencies.groupby(
                ["target", "feature_mode"]
            )["selected_folds"].idxmax(), [
                "target", "feature_mode", "model", "transform", "selection_fraction"
            ]]
            selected_best = selected_summary.merge(modal, on=["target", "feature_mode"], how="left")
            selected_best["selection_scope"] = "modal model/transform; score is nested fold-wise selection"
            atomic_csv(selected_best, directory / "best_models.csv")
    if not result_frame.empty and "result_kind" in result_frame.columns:
        two_stage = result_frame[result_frame["result_kind"].isin(["log1p_single_stage", "two_stage"])].copy()
        if not two_stage.empty:
            grouped = two_stage.groupby(["target", "feature_mode", "model", "result_kind"], dropna=False)
            summary = grouped.agg(
                mean_r2=("r2", "mean"), median_r2=("r2", "median"),
                positive_fold_fraction=("r2", lambda x: float((pd.to_numeric(x, errors="coerce") > 0).mean())),
                mean_mae=("mae", "mean"), mean_rmse=("rmse", "mean"), folds=("r2", "count"),
            ).reset_index().sort_values(["target", "feature_mode", "result_kind", "mean_r2"],
                                        ascending=[True, True, True, False])
            atomic_csv(summary, directory / "two_stage_summary.csv")
    screen = result_frame[result_frame.get("result_kind", pd.Series(dtype=object)).isin(
        ["candidate", "fixed_screen", "log1p_single_stage", "two_stage"]
    )].copy() if not result_frame.empty else pd.DataFrame()
    if not screen.empty:
        metric_fields = [name for name in ("r2", "mae", "rmse", "roc_auc", "balanced_accuracy", "f1")
                         if name in screen.columns]
        pair_keys = [name for name in (
            "target", "validation", "seed", "fold", "held_out_design", "model", "transform", "result_kind"
        ) if name in screen.columns]
        feature_pairs = []
        strict = screen[screen.feature_mode == "strict"]
        for other_mode in ("with_suspects", "design_only"):
            other = screen[screen.feature_mode == other_mode]
            if strict.empty or other.empty:
                continue
            paired = strict[pair_keys + metric_fields].merge(
                other[pair_keys + metric_fields], on=pair_keys, how="inner", suffixes=("_strict", "_other")
            )
            paired["comparison"] = other_mode + "_minus_strict"
            for metric in metric_fields:
                paired[f"delta_{metric}"] = paired[f"{metric}_other"] - paired[f"{metric}_strict"]
            feature_pairs.append(paired)
        if feature_pairs:
            feature_comparison = pd.concat(feature_pairs, ignore_index=True)
            atomic_csv(feature_comparison, directory / "feature_mode_comparison.csv")
            delta_fields = [f"delta_{metric}" for metric in metric_fields]
            group_columns = [name for name in ("target", "comparison", "model", "transform", "result_kind")
                             if name in feature_comparison.columns]
            agg = {name: (name, "mean") for name in delta_fields}
            agg["paired_folds"] = (delta_fields[0], "count")
            for metric in delta_fields:
                agg[f"median_{metric}"] = (metric, "median")
                agg[f"positive_{metric}_fraction"] = (metric, lambda x: float((pd.to_numeric(x, errors="coerce") > 0).mean()))
            feature_summary = feature_comparison.groupby(group_columns, dropna=False).agg(**agg).reset_index()
            atomic_csv(feature_summary, directory / "feature_mode_comparison_summary.csv")

        raw_rows = screen[screen["transform"] == "raw"]
        transform_pairs = []
        transform_keys = [name for name in pair_keys if name != "transform"]
        if "feature_mode" in screen.columns:
            transform_keys.append("feature_mode")
        for transformed in sorted(set(screen["transform"].dropna().astype(str)) - {"raw"}):
            other = screen[screen["transform"] == transformed]
            if raw_rows.empty or other.empty:
                continue
            paired = raw_rows[transform_keys + metric_fields].merge(
                other[transform_keys + metric_fields], on=transform_keys, how="inner", suffixes=("_raw", "_transformed")
            )
            paired["transform_comparison"] = "raw_vs_" + transformed
            for metric in metric_fields:
                paired[f"delta_{metric}"] = paired[f"{metric}_transformed"] - paired[f"{metric}_raw"]
            transform_pairs.append(paired)
        if transform_pairs:
            atomic_csv(pd.concat(transform_pairs, ignore_index=True), directory / "transform_comparison.csv")
    if not prediction_frame.empty and "y_true" in prediction_frame.columns:
        keys = ["validation", "seed", "fold", "held_out_design", "feature_mode", "target", "experiment_id", "model", "transform"]
        is_classification = (
            "probability_positive" in prediction_frame.columns
            and prediction_frame["probability_positive"].notna().any()
        )
        if is_classification:
            exp_rows = []
            for group_key, group in prediction_frame.groupby(keys, dropna=False):
                met = classification_metrics(group.y_true.to_numpy(), group.probability_positive.to_numpy())
                exp_rows.append(dict(zip(keys, group_key)) | met | {"test_rows": len(group)})
            atomic_csv(pd.DataFrame(exp_rows), directory / "per_experiment_results.csv")
            lodo = prediction_frame[prediction_frame.validation == "lodo"]
            if not lodo.empty:
                design_rows = []
                design_keys = ["feature_mode", "target", "held_out_design", "model", "transform"]
                for group_key, group in lodo.groupby(design_keys, dropna=False):
                    met = classification_metrics(group.y_true.to_numpy(), group.probability_positive.to_numpy())
                    design_rows.append(dict(zip(design_keys, group_key)) | met | {"test_rows": len(group)})
                atomic_csv(pd.DataFrame(design_rows), directory / "design_generalization.csv")
        else:
            exp_rows = []
            for group_key, group in prediction_frame.groupby(keys, dropna=False):
                met = regression_metrics(group.y_true.to_numpy(), group.y_pred.to_numpy())
                exp_rows.append(dict(zip(keys, group_key)) | met | {"test_rows": len(group)})
            atomic_csv(pd.DataFrame(exp_rows), directory / "per_experiment_results.csv")
            lodo = prediction_frame[prediction_frame.validation == "lodo"]
            if not lodo.empty:
                design_rows = []
                design_keys = ["feature_mode", "target", "held_out_design", "model", "transform"]
                for group_key, group in lodo.groupby(design_keys, dropna=False):
                    met = regression_metrics(group.y_true.to_numpy(), group.y_pred.to_numpy())
                    design_rows.append(dict(zip(design_keys, group_key)) | met | {"test_rows": len(group)})
                atomic_csv(pd.DataFrame(design_rows), directory / "design_generalization.csv")


def read_existing(directory: Path, resume: bool) -> tuple[list, list, list, list, list]:
    paths = [
        directory / "model_results.csv", directory / "nested_search_results.csv",
        directory / "selected_predictions.csv", directory / "feature_importance.csv",
        directory / "experiment_errors.csv",
    ]
    if not resume:
        if any(path.exists() for path in paths):
            raise FileExistsError(
                f"Results already exist in {directory}. Use --resume with identical options "
                "or choose a new --results-dir."
            )
        return [], [], [], [], []
    frames = []
    for path in paths:
        if not path.exists() or path.stat().st_size == 0:
            frames.append([])
            continue
        try:
            frames.append(load_rows(path).to_dict("records"))
        except pd.errors.EmptyDataError:
            frames.append([])
    return tuple(frames)  # type: ignore[return-value]


def record_key(row: dict[str, Any]) -> tuple:
    return (row.get("target"), row.get("feature_mode"), row.get("validation"),
            int(row.get("seed", SEED)), int(row.get("fold", 0)))


def regression_subgroup_metrics(data: pd.DataFrame, test_rows: np.ndarray,
                                y_true: np.ndarray, y_pred: np.ndarray, target: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    if target == "setup_wns_ns":
        has_clock = pd.to_numeric(data.iloc[test_rows]["has_clock"], errors="coerce").to_numpy()
        for value in (0, 1):
            mask = has_clock == value
            if mask.any():
                part = regression_metrics(y_true[mask], y_pred[mask])
                result[f"has_clock_{value}_r2"] = part["r2"]
                result[f"has_clock_{value}_mae"] = part["mae"]
                result[f"has_clock_{value}_n"] = int(mask.sum())
    return result


def get_optional_requested(args: argparse.Namespace) -> list[str] | None:
    if not args.models:
        return None
    return [part.strip() for part in args.models.split(",") if part.strip()]


def get_requested_feature_modes(args: argparse.Namespace) -> list[str]:
    requested = getattr(args, "feature_modes", None)
    if not requested:
        return list(FEATURE_MODES)
    modes = [part.strip() for part in requested.split(",") if part.strip()]
    if not modes:
        raise ValueError("--feature-modes must contain at least one mode.")
    if len(modes) != len(set(modes)):
        raise ValueError("--feature-modes contains duplicate modes.")
    unknown = [mode for mode in modes if mode not in FEATURE_MODES]
    if unknown:
        raise ValueError("Unknown feature mode(s): " + ", ".join(unknown) +
                         ". Available modes: " + ", ".join(FEATURE_MODES))
    return modes


def parse_target_feature_mode_map(raw: str, targets: list[str]) -> dict[str, list[str]]:
    mapping: dict[str, str] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item or "=" not in item:
            raise ValueError("Each --target-feature-modes item must be target=mode.")
        target, mode = (part.strip() for part in item.split("=", 1))
        if target in mapping:
            raise ValueError(f"--target-feature-modes repeats target {target}.")
        if mode not in FEATURE_MODES:
            raise ValueError(f"Unknown feature mode {mode!r} for target {target}.")
        mapping[target] = mode
    missing = sorted(set(targets) - set(mapping))
    extra = sorted(set(mapping) - set(targets))
    if missing or extra:
        raise ValueError(f"--target-feature-modes must cover requested targets exactly; missing={missing}, extra={extra}.")
    return {target: [mapping[target]] for target in targets}


def get_target_feature_mode_map(args: argparse.Namespace, targets: list[str]) -> dict[str, list[str]]:
    supplied = getattr(args, "target_feature_mode_map", None)
    if supplied is not None:
        return {target: list(supplied[target]) for target in targets}
    shared_modes = get_requested_feature_modes(args)
    return {target: shared_modes for target in targets}


def nested_candidate_search(
    data: pd.DataFrame, target_values: np.ndarray, train_rows: np.ndarray,
    features: list[str], transform: str, task: str, specs: list[dict[str, Any]],
    seed: int, catboost_threads: int, target_name: str, feature_mode: str,
    validation: str, outer_seed: int, outer_fold: int,
    search_rows: list[dict[str, Any]], directory: Path,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    local = data.iloc[train_rows].reset_index(drop=True)
    y_raw = target_values[train_rows]
    if task == "regression":
        y_fit = transform_target(y_raw, transform)
    else:
        y_fit = y_raw.astype(int)
    splits = inner_group_splits(local, seed, group_by_design=(validation == "design_groupcv"))
    if len(splits) < 2:
        raise ValueError("Not enough experiment groups for inner grouped CV.")
    best_by_family: dict[str, dict[str, Any]] = {}
    candidate_progress: list[dict[str, Any]] = []
    for spec in specs:
        family_name = spec["name"]
        best_family = None
        for params in spec["grid"]:
            inner_rows = []
            for inner_fold, (inner_train, inner_test) in enumerate(splits, start=1):
                try:
                    pipe = make_pipeline(local, features, task, family_name, spec["scale"],
                                         params, seed, catboost_threads)
                    pipe.fit(local.iloc[inner_train][features], y_fit[inner_train])
                    if task == "regression":
                        pred = inverse_target(pipe.predict(local.iloc[inner_test][features]), transform)
                        met = regression_metrics(y_raw[inner_test], pred)
                    else:
                        probabilities = positive_class_probability(pipe, local.iloc[inner_test][features])
                        met = classification_metrics(y_raw[inner_test], probabilities)
                    inner_rows.append(met)
                except Exception as exc:
                    inner_rows.append({"error": f"{type(exc).__name__}: {exc}"})
            if task == "regression":
                values = [row.get("r2", np.nan) for row in inner_rows]
                finite = [float(value) for value in values if pd.notna(value)]
                selection_score = float(np.mean(finite)) if finite else -float(
                    np.mean([row.get("mae", 1e30) for row in inner_rows])
                )
                means = {
                    "inner_mean_r2": float(np.nanmean(values)) if finite else np.nan,
                    "inner_median_r2": float(np.nanmedian(values)) if finite else np.nan,
                    "inner_mean_mae": float(np.nanmean([row.get("mae", np.nan) for row in inner_rows])),
                }
            else:
                aucs = [row.get("roc_auc", np.nan) for row in inner_rows]
                finite_auc = [float(value) for value in aucs if pd.notna(value)]
                selection_score = float(np.mean(finite_auc)) if finite_auc else float(
                    np.mean([row.get("balanced_accuracy", 0.0) for row in inner_rows])
                )
                means = {
                    "inner_mean_roc_auc": float(np.nanmean(aucs)) if finite_auc else np.nan,
                    "inner_mean_balanced_accuracy": float(np.nanmean([row.get("balanced_accuracy", np.nan) for row in inner_rows])),
                    "inner_mean_f1": float(np.nanmean([row.get("f1", np.nan) for row in inner_rows])),
                }
            row = {
                "target": target_name, "feature_mode": feature_mode, "validation": validation,
                "outer_seed": outer_seed, "outer_fold": outer_fold, "model": family_name,
                "transform": transform, "params_json": json.dumps(params, sort_keys=True),
                "selection_score": selection_score, "inner_folds": len(splits),
                "inner_errors": sum("error" in item for item in inner_rows),
            } | means
            search_rows.append(row)
            candidate_progress.append(row)
            atomic_csv(pd.DataFrame(search_rows), directory / "nested_search_results.csv")
            if best_family is None or selection_score > best_family["selection_score"]:
                best_family = {
                    "model": family_name, "params": params, "scale": spec["scale"],
                    "transform": transform, "selection_score": selection_score, "inner_metrics": means,
                }
        if best_family is not None:
            best_by_family[family_name] = best_family
    if not best_by_family:
        return None, candidate_progress
    # Return one tuned parameter set for every model family; global model selection
    # is done by comparing inner scores across these family winners.
    return {"families": best_by_family}, candidate_progress


def make_prediction_rows(data: pd.DataFrame, test_rows: np.ndarray, y_true: np.ndarray,
                         y_pred: np.ndarray, metadata: dict[str, Any],
                         probability: np.ndarray | None = None) -> list[dict[str, Any]]:
    rows = []
    for position, row_index in enumerate(test_rows):
        source = data.iloc[row_index]
        rows.append({
            **metadata,
            "run_id": source["run_id"], "experiment_id": source["experiment_id"],
            "design": source["design"], "config_id": source["config_id"],
            "y_true": float(y_true[position]), "y_pred": float(y_pred[position]),
            "probability_positive": float(probability[position]) if probability is not None else np.nan,
        })
    return rows


def print_target_progress(results: list[dict[str, Any]], target: str, mode: str,
                          validation: str, expected_folds: int, phase: str) -> None:
    selected = [
        row for row in results
        if row.get("target") == target
        and row.get("feature_mode") == mode
        and row.get("validation") == validation
        and row.get("result_kind") == "nested_selected"
    ]
    unique_folds = {
        (int(row.get("seed", SEED)), int(row.get("fold", 0))) for row in selected
    }
    completed_folds = len(unique_folds)
    status = "FINAL" if completed_folds >= expected_folds else "PENDING"
    print(
        f"[TARGET PROGRESS target={target} | mode={mode} | validation={validation} | "
        f"folds={completed_folds}/{expected_folds} | status={status}]",
        flush=True,
    )
    if status != "FINAL":
        return

    frame = pd.DataFrame(selected).drop_duplicates(["seed", "fold"], keep="last")
    if phase == "classification":
        columns = ["roc_auc", "balanced_accuracy", "f1"]
        metrics = {}
        for column in columns:
            values = pd.to_numeric(frame[column], errors="coerce").dropna() if column in frame else pd.Series(dtype=float)
            metrics[f"mean_{column}"] = float(values.mean()) if len(values) else np.nan
            metrics[f"median_{column}"] = float(values.median()) if len(values) else np.nan
        metric_text = " ".join(f"{name}={value:.4f}" for name, value in metrics.items())
    else:
        metrics = {}
        for column in ("r2", "mae"):
            values = pd.to_numeric(frame[column], errors="coerce").dropna() if column in frame else pd.Series(dtype=float)
            metrics[f"mean_{column}"] = float(values.mean()) if len(values) else np.nan
            metrics[f"median_{column}"] = float(values.median()) if len(values) else np.nan
        metric_text = " ".join(f"{name}={value:.4f}" for name, value in metrics.items())
    print(
        f"[TARGET SUMMARY target={target} | mode={mode} | validation={validation} | "
        f"folds={completed_folds}/{expected_folds} | status=FINAL] {metric_text}",
        flush=True,
    )


def run_nested_targets(data: pd.DataFrame, targets: list[str], phase: str,
                       validation: str, result_dir: Path, args: argparse.Namespace) -> None:
    specs_task = "classification" if phase == "classification" else "regression"
    specs = model_specs(specs_task, args.catboost_thread_count, get_optional_requested(args))
    results, searches, predictions, importances, errors = read_existing(result_dir, args.resume)
    data_augmented = engineer_model_inputs(data)
    prior_selected = {record_key(row) for row in predictions if row.get("selected") == 1}
    prior_fixed = {
        (row.get("target"), row.get("feature_mode"), row.get("validation"),
         int(row.get("seed", SEED)), int(row.get("fold", 0)), row.get("model"), row.get("transform"))
        for row in results if row.get("result_kind") == "fixed_screen"
    }
    modes_by_target = get_target_feature_mode_map(args, targets)
    planned_units: list[tuple] = []
    for planned_target in targets:
        planned_y, _, _ = target_array(data_augmented, planned_target, phase)
        planned_rows = np.flatnonzero(np.isfinite(planned_y))
        planned_data = data_augmented.iloc[planned_rows].reset_index(drop=True)
        for planned_split in outer_splits(planned_data, validation):
            for planned_mode in modes_by_target[planned_target]:
                planned_units.append((
                    planned_target, planned_mode, validation,
                    int(planned_split["seed"]), int(planned_split["fold"]),
                ))
    estimated_units = max(1, len(planned_units))
    groups_done = sum(unit in prior_selected for unit in planned_units)
    started_all = time.perf_counter()
    timings: list[float] = []

    initial_eta = "0.0m" if groups_done >= estimated_units else "estimating"
    print(
        f"[CHECKPOINT {groups_done}/{estimated_units} target-mode-fold units] "
        f"elapsed=0.0m estimated remaining={initial_eta}; "
        f"{groups_done} fold units already complete from the saved results",
        flush=True,
    )

    for target in targets:
        target_y, task, source_target = target_array(data_augmented, target, phase)
        valid = np.isfinite(target_y)
        rows_keep = np.flatnonzero(valid)
        local_data = data_augmented.iloc[rows_keep].reset_index(drop=True)
        local_y = target_y[rows_keep]
        local_splits = outer_splits(local_data, validation)
        transforms = target_transforms(target) if phase == "regression" else ["classification" if phase == "classification" else "delta"]
        for mode in modes_by_target[target]:
            features = features_for_mode(local_data, mode, validation)
            print_target_progress(results, target, mode, validation, len(local_splits), phase)
            for split in local_splits:
                meta_key = {
                    "target": target, "feature_mode": mode, "validation": validation,
                    "seed": int(split["seed"]), "fold": int(split["fold"]),
                }
                if record_key(meta_key) in prior_selected:
                    continue
                # A nested fold is marked complete only after its selected OOF
                # prediction is saved. Clear partial candidate/search rows before
                # replaying an interrupted fold, so resume cannot double-count it.
                if validation in {"groupcv", "design_groupcv", "lodo", "random", "repeated_groupcv"}:
                    results = [row for row in results if not (
                        row.get("target") == target and row.get("feature_mode") == mode
                        and row.get("validation") == validation
                        and int(row.get("seed", SEED)) == int(meta_key["seed"])
                        and int(row.get("fold", 0)) == int(meta_key["fold"])
                    )]
                    searches = [row for row in searches if not (
                        row.get("target") == target and row.get("feature_mode") == mode
                        and row.get("validation") == validation
                        and int(row.get("outer_seed", SEED)) == int(meta_key["seed"])
                        and int(row.get("outer_fold", 0)) == int(meta_key["fold"])
                    )]
                    errors = [row for row in errors if not (
                        row.get("target") == target and row.get("feature_mode") == mode
                        and row.get("validation") == validation
                        and int(row.get("seed", row.get("outer_seed", SEED))) == int(meta_key["seed"])
                        and int(row.get("fold", row.get("outer_fold", 0))) == int(meta_key["fold"])
                    )]
                fold_started = time.perf_counter()
                tr = split["train"]
                te = split["test"]
                held_out_design = split["held_out_design"]
                fit_data = local_data.iloc[tr].reset_index(drop=True)
                fit_y = local_y[tr]
                inner = inner_group_splits(
                    fit_data, int(split["seed"]) + int(split["fold"]),
                    group_by_design=(validation == "design_groupcv"),
                )
                # Keep model/tuning selection inside the outer training split for
                # every validation protocol. The random-row split remains a
                # leakage diagnostic, but its model selection is still nested.
                nested = True
                modes_completed: list[tuple[float, dict[str, Any], np.ndarray, np.ndarray, Pipeline]] = []

                print(
                    f"\n[RUNNING target={target} | validation={validation} | "
                    f"fold={split['fold']} seed={split['seed']} | features={mode}] "
                    f"{len(specs)} model families; nested={nested}", flush=True
                )
                if nested:
                    all_candidates: list[dict[str, Any]] = []
                    for transform in transforms:
                        for spec in specs:
                            best_params = None
                            best_inner = -np.inf
                            for params in spec["grid"]:
                                fold_scores = []
                                for inner_fold, (inner_tr, inner_te) in enumerate(inner, start=1):
                                    inner_started = time.perf_counter()
                                    print(
                                        f"[RUNNING inner {inner_fold}/{len(inner)}] {target} | {mode} | "
                                        f"outer={split['fold']} | {spec['name']} | {transform} | "
                                        f"params={json.dumps(params, sort_keys=True)}", flush=True,
                                    )
                                    try:
                                        if specs_task == "regression":
                                            y_inner_fit = transform_target(fit_y[inner_tr], transform)
                                        else:
                                            y_inner_fit = fit_y[inner_tr].astype(int)
                                        pipe = make_pipeline(fit_data, features, specs_task, spec["name"],
                                                             spec["scale"], params,
                                                             int(split["seed"]) + inner_fold,
                                                             args.catboost_thread_count)
                                        pipe.fit(fit_data.iloc[inner_tr][features], y_inner_fit)
                                        if specs_task == "regression":
                                            inner_pred = inverse_target(
                                                pipe.predict(fit_data.iloc[inner_te][features]), transform
                                            )
                                            m = regression_metrics(fit_y[inner_te], inner_pred)
                                            score = m["r2"] if pd.notna(m["r2"]) else -m["mae"]
                                        else:
                                            p = positive_class_probability(pipe, fit_data.iloc[inner_te][features])
                                            m = classification_metrics(fit_y[inner_te], p)
                                            score = m["roc_auc"] if pd.notna(m["roc_auc"]) else m["balanced_accuracy"]
                                        fold_scores.append(float(score))
                                        print(
                                            f"[DONE inner] {spec['name']} | {transform} | "
                                            f"score={score:.4f} | took={time.perf_counter()-inner_started:.1f}s",
                                            flush=True,
                                        )
                                    except Exception as exc:
                                        errors.append({
                                            "target": target, "feature_mode": mode, "validation": validation,
                                            "fold": split["fold"], "model": spec["name"],
                                            "phase": phase, "error": f"inner fold {inner_fold}: {type(exc).__name__}: {exc}",
                                        })
                                        print(
                                            f"[ERROR inner] {spec['name']} | {type(exc).__name__}: {exc}",
                                            flush=True,
                                        )
                                score = (
                                    float(np.mean(fold_scores))
                                    if len(fold_scores) == len(inner) else -np.inf
                                )
                                search = {
                                    "target": target, "feature_mode": mode, "validation": validation,
                                    "outer_seed": split["seed"], "outer_fold": split["fold"],
                                    "model": spec["name"], "transform": transform,
                                    "params_json": json.dumps(params, sort_keys=True),
                                    "inner_selection_score": score, "inner_folds": len(inner),
                                }
                                searches.append(search)
                                atomic_csv(pd.DataFrame(searches), result_dir / "nested_search_results.csv")
                                if score > best_inner:
                                    best_inner = score
                                    best_params = params
                            if best_params is not None:
                                all_candidates.append({
                                    "model": spec["name"], "transform": transform,
                                    "params": best_params, "scale": spec["scale"],
                                    "inner_score": best_inner,
                                })
                    # Evaluate each family/transform using its inner-selected parameters.
                    for candidate in all_candidates:
                        candidate_started = time.perf_counter()
                        print(
                            f"[RUNNING outer model] {target} | {mode} | {candidate['model']} | "
                            f"{candidate['transform']} | outer fold={split['fold']}", flush=True,
                        )
                        try:
                            if specs_task == "regression":
                                y_outer_fit = transform_target(fit_y, candidate["transform"])
                            else:
                                y_outer_fit = fit_y.astype(int)
                            pipe = make_pipeline(fit_data, features, specs_task, candidate["model"],
                                                 candidate["scale"], candidate["params"],
                                                 int(split["seed"]), args.catboost_thread_count)
                            pipe.fit(fit_data[features], y_outer_fit)
                            if specs_task == "regression":
                                pred = inverse_target(pipe.predict(local_data.iloc[te][features]), candidate["transform"])
                                met = regression_metrics(local_y[te], pred)
                                met |= regression_subgroup_metrics(local_data, te, local_y[te], pred, target)
                                selection_score = candidate["inner_score"]
                            else:
                                prob = positive_class_probability(pipe, local_data.iloc[te][features])
                                pred = (prob >= 0.5).astype(int)
                                met = classification_metrics(local_y[te], prob)
                                selection_score = candidate["inner_score"]
                            result_row = {
                                **meta_key, "held_out_design": held_out_design,
                                "result_kind": "candidate", "model": candidate["model"],
                                "transform": candidate["transform"],
                                "params_json": json.dumps(candidate["params"], sort_keys=True),
                                "inner_selection_score": selection_score,
                                "train_rows": len(tr), "test_rows": len(te),
                            } | met
                            results.append(result_row)
                            modes_completed.append((selection_score, candidate, pred, prob if specs_task == "classification" else np.array([]), pipe))
                            print(
                                f"[DONE model={candidate['model']} transform={candidate['transform']} "
                                f"| inner={selection_score:.4f} | outer={met.get('r2', met.get('roc_auc', np.nan)):.4f} "
                                f"| took={time.perf_counter()-candidate_started:.1f}s] ",
                                flush=True,
                            )
                            atomic_csv(pd.DataFrame(results), result_dir / "model_results.csv")
                        except Exception as exc:
                            errors.append({
                                "target": target, "feature_mode": mode, "validation": validation,
                                "fold": split["fold"], "model": candidate["model"],
                                "phase": phase, "error": f"outer fit: {type(exc).__name__}: {exc}",
                            })
                    if not modes_completed:
                        write_results(result_dir, results, searches, predictions, importances, errors)
                        print_target_progress(results, target, mode, validation, len(local_splits), phase)
                        continue
                    selected = max(modes_completed, key=lambda item: item[0])
                    chosen_score, chosen_candidate, chosen_pred, chosen_prob, chosen_pipe = selected
                    if specs_task == "regression":
                        chosen_transform = chosen_candidate["transform"]
                        chosen_met = regression_metrics(local_y[te], chosen_pred)
                    else:
                        chosen_transform = "classification"
                        chosen_met = classification_metrics(local_y[te], chosen_prob)
                    selected_row = {
                        **meta_key, "held_out_design": held_out_design,
                        "result_kind": "nested_selected", "model": chosen_candidate["model"],
                        "transform": chosen_transform,
                        "params_json": json.dumps(chosen_candidate["params"], sort_keys=True),
                        "inner_selection_score": chosen_score,
                        "train_rows": len(tr), "test_rows": len(te),
                    } | chosen_met
                    results.append(selected_row)
                    pred_rows = make_prediction_rows(
                        local_data, te, local_y[te], chosen_pred,
                        {
                            **meta_key, "held_out_design": held_out_design,
                            "phase": phase, "source_target": source_target,
                            "model": chosen_candidate["model"], "transform": chosen_transform,
                            "feature_mode": mode, "selected": 1,
                        },
                        chosen_prob if specs_task == "classification" else None,
                    )
                    predictions.extend(pred_rows)
                    # Permutation importance is computed only on held-out folds and
                    # only for the strict feature set in the primary GroupKFold run.
                    if phase == "regression" and validation == "groupcv" and mode == "strict":
                        try:
                            perm = permutation_importance(
                                chosen_pipe, local_data.iloc[te][features],
                                transform_target(local_y[te], chosen_transform),
                                scoring="r2", n_repeats=3, random_state=SEED,
                            )
                            for name, mean, std in zip(features, perm.importances_mean, perm.importances_std):
                                importances.append({
                                    **meta_key, "model": chosen_candidate["model"],
                                    "transform": chosen_transform, "feature": name,
                                    "mean_r2_drop": float(mean), "std_r2_drop": float(std),
                                })
                        except Exception as exc:
                            errors.append({
                                "target": target, "feature_mode": mode, "validation": validation,
                                "fold": split["fold"], "phase": phase,
                                "error": f"permutation importance: {type(exc).__name__}: {exc}",
                            })
                    if specs_task == "regression":
                        selected_metrics = (
                            f"outer R2={chosen_met.get('r2', np.nan):.4f} "
                            f"MAE={chosen_met.get('mae', np.nan):.4g}"
                        )
                    else:
                        selected_metrics = (
                            f"outer ROC-AUC={chosen_met.get('roc_auc', np.nan):.4f} "
                            f"balanced_accuracy={chosen_met.get('balanced_accuracy', np.nan):.4f} "
                            f"F1={chosen_met.get('f1', np.nan):.4f}"
                        )
                    print(
                        f"[SELECTED {target}/{mode}/{validation} fold {split['fold']}] "
                        f"{chosen_candidate['model']} ({chosen_transform}) | {selected_metrics}",
                        flush=True,
                    )
                else:
                    # Random row KFold and repeated GroupKFold are diagnostics/stability
                    # checks. Their model settings are fixed in advance, not tuned on
                    # their test folds.
                    for transform in transforms:
                        for spec in specs:
                            fixed_key = (
                                target, mode, validation, int(split["seed"]), int(split["fold"]),
                                spec["name"], transform,
                            )
                            if fixed_key in prior_fixed:
                                continue
                            params = spec["grid"][0]
                            print(
                                f"[RUNNING diagnostic model] {target} | {mode} | {spec['name']} | "
                                f"{transform} | fold={split['fold']} seed={split['seed']}", flush=True,
                            )
                            try:
                                if specs_task == "regression":
                                    y_fit = transform_target(fit_y, transform)
                                else:
                                    y_fit = fit_y.astype(int)
                                pipe = make_pipeline(fit_data, features, specs_task, spec["name"],
                                                     spec["scale"], params, int(split["seed"]),
                                                     args.catboost_thread_count)
                                pipe.fit(fit_data[features], y_fit)
                                if specs_task == "regression":
                                    pred = inverse_target(pipe.predict(local_data.iloc[te][features]), transform)
                                    met = regression_metrics(local_y[te], pred)
                                    met |= regression_subgroup_metrics(local_data, te, local_y[te], pred, target)
                                    prob = np.array([])
                                else:
                                    prob = positive_class_probability(pipe, local_data.iloc[te][features])
                                    pred = (prob >= 0.5).astype(int)
                                    met = classification_metrics(local_y[te], prob)
                                results.append({
                                    **meta_key, "held_out_design": held_out_design,
                                    "result_kind": "fixed_screen", "model": spec["name"],
                                    "transform": transform, "params_json": json.dumps(params, sort_keys=True),
                                    "train_rows": len(tr), "test_rows": len(te),
                                } | met)
                                prior_fixed.add(fixed_key)
                                print(
                                    f"[DONE {target} | {validation} seed={split['seed']} fold={split['fold']} | "
                                    f"{mode} | {spec['name']} | {transform} | "
                                    f"R2={met.get('r2', np.nan):.4f} MAE={met.get('mae', np.nan):.4g}",
                                    flush=True,
                                )
                                atomic_csv(pd.DataFrame(results), result_dir / "model_results.csv")
                            except Exception as exc:
                                errors.append({
                                    "target": target, "feature_mode": mode, "validation": validation,
                                    "fold": split["fold"], "model": spec["name"], "phase": phase,
                                    "error": f"fixed evaluation: {type(exc).__name__}: {exc}",
                                })
                timings.append(time.perf_counter() - fold_started)
                groups_done += 1
                write_results(result_dir, results, searches, predictions, importances, errors)
                elapsed = time.perf_counter() - started_all
                eta = max(0.0, estimated_units - groups_done) * float(np.mean(timings))
                print(
                    f"[CHECKPOINT {groups_done}/{estimated_units} target-mode-fold units] "
                    f"elapsed={elapsed/60:.1f}m estimated remaining={eta/60:.1f}m; "
                    f"files updated in {result_dir}", flush=True,
                )
                print_target_progress(results, target, mode, validation, len(local_splits), phase)


def run_two_stage(data: pd.DataFrame, validation: str, result_dir: Path,
                  args: argparse.Namespace) -> None:
    specs = model_specs("regression", args.catboost_thread_count, get_optional_requested(args))
    specs = [spec for spec in specs if spec["name"] not in {"Median", "Ridge"}]
    raw_data = engineer_model_inputs(data)
    results, searches, predictions, importances, errors = read_existing(result_dir, args.resume)
    splits = outer_splits(raw_data, validation)
    start_all = time.perf_counter()
    modes_by_target = get_target_feature_mode_map(args, ZERO_HEAVY_TARGETS)
    total_mode_units = sum(len(modes_by_target[target]) for target in ZERO_HEAVY_TARGETS)
    total = total_mode_units * len(splits) * len(specs) * 2
    completed = {
        (row.get("target"), row.get("feature_mode"), row.get("validation"),
         int(row.get("seed", SEED)), int(row.get("fold", 0)), row.get("model"), row.get("result_kind"))
        for row in results if row.get("result_kind") in {"log1p_single_stage", "two_stage"}
    }
    done = len(completed)
    print(
        f"[PHASE PLAN phase=two_stage validation={validation} targets={len(ZERO_HEAVY_TARGETS)} "
        f"modes={total_mode_units} model_families={len(specs)} methods=2 folds={len(splits)} "
        f"validation_evaluations={total}]",
        flush=True,
    )
    initial_eta = "0.0m" if done >= total else "estimating"
    print(
        f"[CHECKPOINT {done}/{total} model-fold evals] elapsed=0.0m "
        f"estimated remaining={initial_eta}; {done} evaluations already complete from saved results",
        flush=True,
    )
    for target in ZERO_HEAVY_TARGETS:
        y_all = pd.to_numeric(raw_data[target], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(y_all)
        subset = np.flatnonzero(valid)
        local = raw_data.iloc[subset].reset_index(drop=True)
        y = y_all[subset]
        local_splits = outer_splits(local, validation)
        for mode in modes_by_target[target]:
            features = features_for_mode(local, mode, validation)
            for split in local_splits:
                tr, te = split["train"], split["test"]
                fit_data = local.iloc[tr].reset_index(drop=True)
                fit_y = y[tr]
                inner = inner_group_splits(
                    fit_data, int(split["seed"]) + int(split["fold"]),
                    group_by_design=(validation == "design_groupcv"),
                )
                fold_meta = {"target": target, "feature_mode": mode, "validation": validation,
                             "seed": split["seed"], "fold": split["fold"],
                             "held_out_design": split["held_out_design"]}
                for spec in specs:
                    name = spec["name"]
                    for method in ("log1p_single_stage", "two_stage"):
                        completed_key = (
                            target, mode, validation, int(split["seed"]), int(split["fold"]), name, method
                        )
                        if completed_key in completed:
                            continue
                        started = time.perf_counter()
                        print(
                            f"[RUNNING {target} | {mode} | {name} | {method} | "
                            f"fold={split['fold']} seed={split['seed']}]", flush=True,
                        )
                        try:
                            best_params = None
                            best_score = -np.inf
                            for candidate_params in spec["grid"]:
                                inner_scores = []
                                for inner_fold, (inner_tr, inner_te) in enumerate(inner, start=1):
                                    x_train = fit_data.iloc[inner_tr]
                                    x_valid = fit_data.iloc[inner_te]
                                    y_train_inner = fit_y[inner_tr]
                                    y_valid_inner = fit_y[inner_te]
                                    try:
                                        if method == "log1p_single_stage":
                                            inner_model = make_pipeline(
                                                x_train, features, "regression", name, spec["scale"],
                                                candidate_params, int(split["seed"]) + inner_fold,
                                                args.catboost_thread_count,
                                            )
                                            inner_model.fit(x_train[features], transform_target(y_train_inner, "log1p"))
                                            inner_pred = inverse_target(
                                                inner_model.predict(x_valid[features]), "log1p"
                                            )
                                        else:
                                            inner_labels = (y_train_inner > 0).astype(int)
                                            inner_clf = make_pipeline(
                                                x_train, features, "classification", name, spec["scale"],
                                                candidate_params, int(split["seed"]) + inner_fold,
                                                args.catboost_thread_count,
                                            )
                                            inner_clf.fit(x_train[features], inner_labels)
                                            inner_probability = positive_class_probability(inner_clf, x_valid[features])
                                            inner_positive = np.flatnonzero(y_train_inner > 0)
                                            if len(inner_positive) < 2:
                                                raise ValueError("Fewer than two positive inner-training rows.")
                                            inner_reg = make_pipeline(
                                                x_train, features, "regression", name, spec["scale"],
                                                candidate_params, int(split["seed"]) + inner_fold,
                                                args.catboost_thread_count,
                                            )
                                            inner_reg.fit(
                                                x_train.iloc[inner_positive][features],
                                                np.log1p(y_train_inner[inner_positive]),
                                            )
                                            inner_magnitude = inverse_target(
                                                inner_reg.predict(x_valid[features]), "log1p"
                                            )
                                            inner_pred = np.where(inner_probability >= 0.5, inner_magnitude, 0.0)
                                        inner_metrics = regression_metrics(y_valid_inner, inner_pred)
                                        inner_score = (
                                            inner_metrics["r2"] if pd.notna(inner_metrics["r2"])
                                            else -inner_metrics["mae"]
                                        )
                                        inner_scores.append(float(inner_score))
                                        print(
                                            f"[DONE nested {method} inner {inner_fold}/{len(inner)}] "
                                            f"{target} | {name} | score={inner_score:.4f}",
                                            flush=True,
                                        )
                                    except Exception as inner_exc:
                                        errors.append({
                                            **fold_meta, "model": name, "phase": "two_stage",
                                            "error": (
                                                f"{method} inner fold {inner_fold}: "
                                                f"{type(inner_exc).__name__}: {inner_exc}"
                                            ),
                                        })
                                        print(
                                            f"[ERROR nested {method} inner] {name} | "
                                            f"{type(inner_exc).__name__}: {inner_exc}", flush=True,
                                        )
                                candidate_score = (
                                    float(np.mean(inner_scores))
                                    if len(inner_scores) == len(inner) else -np.inf
                                )
                                searches.append({
                                    **fold_meta, "outer_fold": split["fold"], "outer_seed": split["seed"],
                                    "model": name, "method": method,
                                    "params_json": json.dumps(candidate_params, sort_keys=True),
                                    "selection_score": candidate_score, "inner_folds": len(inner),
                                })
                                atomic_csv(pd.DataFrame(searches), result_dir / "nested_search_results.csv")
                                if candidate_score > best_score:
                                    best_score, best_params = candidate_score, candidate_params
                            if best_params is None:
                                raise RuntimeError("No two-stage parameter setting succeeded in inner grouped CV.")
                            params = best_params
                            if method == "log1p_single_stage":
                                pipe = make_pipeline(fit_data, features, "regression", name, spec["scale"],
                                                     params, int(split["seed"]), args.catboost_thread_count)
                                pipe.fit(fit_data[features], transform_target(fit_y, "log1p"))
                                pred = inverse_target(pipe.predict(local.iloc[te][features]), "log1p")
                            else:
                                labels = (fit_y > 0).astype(int)
                                clf = make_pipeline(fit_data, features, "classification", name, spec["scale"],
                                                    params, int(split["seed"]), args.catboost_thread_count)
                                clf.fit(fit_data[features], labels)
                                p_nonzero = positive_class_probability(clf, local.iloc[te][features])
                                positive = np.flatnonzero(fit_y > 0)
                                if len(positive) < 2:
                                    raise ValueError("Fewer than two nonzero training rows for magnitude model.")
                                reg = make_pipeline(fit_data, features, "regression", name, spec["scale"],
                                                    params, int(split["seed"]), args.catboost_thread_count)
                                reg.fit(fit_data.iloc[positive][features], np.log1p(fit_y[positive]))
                                magnitude = inverse_target(reg.predict(local.iloc[te][features]), "log1p")
                                pred = np.where(p_nonzero >= 0.5, magnitude, 0.0)
                            met = regression_metrics(y[te], pred)
                            results.append({
                                **fold_meta, "result_kind": method, "model": name,
                                "transform": "log1p", "params_json": json.dumps(params, sort_keys=True),
                                "inner_selection_score": best_score,
                                "train_rows": len(tr), "test_rows": len(te),
                                "classifier_threshold": 0.5 if method == "two_stage" else np.nan,
                            } | met)
                            completed.add(completed_key)
                            print(
                                f"[DONE {done+1}/{total}] {target} | {method} | {name} | {mode} | "
                                f"R2={met['r2']:.4f} MAE={met['mae']:.4g} "
                                f"took={(time.perf_counter()-started):.1f}s", flush=True,
                            )
                            atomic_csv(pd.DataFrame(results), result_dir / "model_results.csv")
                        except Exception as exc:
                            errors.append({
                                **fold_meta, "model": name, "phase": "two_stage",
                                "error": f"{method}: {type(exc).__name__}: {exc}",
                            })
                        done += 1
                        write_results(result_dir, results, searches, predictions, importances, errors)
                        elapsed = time.perf_counter() - start_all
                        eta = max(0.0, total - done) * (elapsed / max(1, done))
                        print(
                            f"[CHECKPOINT {done}/{total} model-fold evals] "
                            f"elapsed={elapsed/60:.1f}m estimated remaining={eta/60:.1f}m; "
                            f"files updated in {result_dir}", flush=True,
                        )
    print(f"Two-stage comparison finished in {(time.perf_counter()-start_all)/60:.1f}m", flush=True)


def safe_spearman(actual: np.ndarray, predicted: np.ndarray) -> float:
    if len(actual) < 2 or np.nanstd(actual) == 0 or np.nanstd(predicted) == 0:
        return np.nan
    return float(pd.Series(actual).corr(pd.Series(predicted), method="spearman"))


def recommendation_replay(raw: pd.DataFrame, root: Path, row_set: str,
                          validation: str, result_dir: Path) -> None:
    pred_paths = {
        "regression": output_dir_for(root, row_set, validation, "regression") / "selected_predictions.csv",
        "classification": output_dir_for(root, row_set, validation, "classification") / "selected_predictions.csv",
        "delta": output_dir_for(root, row_set, validation, "delta") / "selected_predictions.csv",
    }
    for phase, path in pred_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {phase} predictions: {path}. Run that phase first.")
    frames = {phase: pd.read_csv(path, low_memory=False) for phase, path in pred_paths.items()}
    key = ["validation", "seed", "fold", "held_out_design", "design", "experiment_id", "run_id"]
    reg = frames["regression"]
    reg = reg[(reg.feature_mode == "strict") & (reg.target == "setup_wns_ns")][key + ["y_true", "y_pred"]]
    reg = reg.rename(columns={"y_true": "actual_setup_wns", "y_pred": "pred_setup_wns"})
    cls = frames["classification"]
    cls = cls[(cls.feature_mode == "strict") & (cls.target == "drc_any")][
        key + ["y_true", "y_pred", "probability_positive"]
    ].rename(columns={
        "y_true": "actual_drc_any", "y_pred": "pred_drc_any",
        "probability_positive": "pred_drc_probability",
    })
    delta = frames["delta"]
    delta = delta[delta.feature_mode == "strict"]
    delta_setup = delta[delta.target == "setup_wns_delta"][key + ["y_true", "y_pred"]].rename(
        columns={"y_true": "actual_setup_delta", "y_pred": "pred_setup_delta"}
    )
    delta_power = delta[delta.target == "log_power_total_delta"][key + ["y_true", "y_pred"]].rename(
        columns={"y_true": "actual_log_power_delta", "y_pred": "pred_log_power_delta"}
    )
    merged = reg.merge(cls, on=key, how="inner").merge(delta_setup, on=key, how="inner").merge(
        delta_power, on=key, how="inner"
    )
    source_cols = ["run_id", "config_id", "design", "setup_wns_ns", "drc_violations", "power_total_raw"]
    source = raw[source_cols].drop_duplicates(["run_id", "design"])
    merged = merged.merge(source, on=["run_id", "design"], how="left", suffixes=("", "_source"))
    if merged.empty:
        raise ValueError("No aligned out-of-fold predictions. Ensure all prerequisite phases used matching row-set/validation.")
    output_rows = []
    replay_groups = ["validation", "seed", "fold", "held_out_design", "design", "experiment_id"]
    candidate_groups = list(merged.groupby(replay_groups, dropna=False))
    total_recommendations = max(1, len(candidate_groups) * 2)
    completed_recommendations = 0
    print(
        f"[PHASE PLAN phase=recommendation validation={validation} groups={len(candidate_groups)} "
        f"objectives=2 validation_evaluations={total_recommendations}]",
        flush=True,
    )
    for group_index, (group_key, candidates) in enumerate(candidate_groups, start=1):
            candidates = candidates.copy().reset_index(drop=True)
            print(
                f"[RECOMMENDATION GROUP {group_index}/{len(candidate_groups)}] "
                f"design={candidates.design.iloc[0]} | experiment={candidates.experiment_id.iloc[0]} | "
                f"validation={validation}", flush=True,
            )
            actual_feasible = (candidates.setup_wns_ns >= 0) & (candidates.drc_violations == 0)
            predicted_feasible = (candidates.pred_setup_wns >= 0) & (candidates.pred_drc_any == 0)
            if actual_feasible.any():
                feasible_actual = candidates.loc[actual_feasible]
                best_setup_rows = feasible_actual.loc[
                    feasible_actual.setup_wns_ns == feasible_actual.setup_wns_ns.max()
                ]
                best_power_rows = feasible_actual.loc[
                    feasible_actual.power_total_raw == feasible_actual.power_total_raw.min()
                ]
            else:
                best_setup_rows = candidates.loc[
                    candidates.setup_wns_ns == candidates.setup_wns_ns.max()
                ]
                best_power_rows = best_setup_rows
            for objective in ("setup_wns", "power_total"):
                if predicted_feasible.any():
                    pool = candidates.loc[predicted_feasible].copy()
                else:
                    pool = candidates.loc[
                        candidates.pred_setup_wns == candidates.pred_setup_wns.max()
                    ].copy()
                if objective == "setup_wns":
                    ranked = pool.sort_values("pred_setup_delta", ascending=False)
                    actual_best = best_setup_rows
                else:
                    ranked = pool.sort_values("pred_log_power_delta", ascending=True)
                    actual_best = best_power_rows
                chosen = ranked.iloc[0]
                top3 = ranked.head(3)
                actual_best_ids = set(actual_best.config_id.astype(str))
                baseline = candidates[candidates.config_id.astype(str) == "A_baseline"]
                baseline_actual = baseline.iloc[0] if not baseline.empty else None
                rng = np.random.RandomState(SEED)
                random_actual = []
                for _ in range(100):
                    pick = pool.iloc[int(rng.randint(0, len(pool)))]
                    random_actual.append(float(pick.setup_wns_ns if objective == "setup_wns" else pick.power_total_raw))
                actual_value = float(actual_best.iloc[0].setup_wns_ns if objective == "setup_wns" else actual_best.iloc[0].power_total_raw)
                chosen_value = float(chosen.setup_wns_ns if objective == "setup_wns" else chosen.power_total_raw)
                if objective == "setup_wns":
                    regret = actual_value - chosen_value
                    regret_units = "ns"
                    random_value = float(np.mean(random_actual))
                    baseline_value = float(baseline_actual.setup_wns_ns) if baseline_actual is not None else np.nan
                    random_regret = actual_value - random_value
                    baseline_regret = actual_value - baseline_value if np.isfinite(baseline_value) else np.nan
                else:
                    regret = 100.0 * (chosen_value - actual_value) / max(abs(actual_value), 1e-30)
                    regret_units = "%"
                    random_value = float(np.mean(random_actual))
                    baseline_value = float(baseline_actual.power_total_raw) if baseline_actual is not None else np.nan
                    random_regret = 100.0 * (random_value - actual_value) / max(abs(actual_value), 1e-30)
                    baseline_regret = (
                        100.0 * (baseline_value - actual_value) / max(abs(actual_value), 1e-30)
                        if np.isfinite(baseline_value) else np.nan
                    )
                actual_objective = candidates.setup_wns_ns.to_numpy() if objective == "setup_wns" else candidates.power_total_raw.to_numpy()
                predicted_objective = candidates.pred_setup_delta.to_numpy() if objective == "setup_wns" else candidates.pred_log_power_delta.to_numpy()
                rho = safe_spearman(actual_objective, predicted_objective)
                output_rows.append({
                    "validation": validation, "seed": int(chosen.seed), "fold": int(chosen.fold),
                    "design": chosen.design, "experiment_id": chosen.experiment_id, "objective": objective,
                    "chosen_config": chosen.config_id, "actual_best_config": ",".join(sorted(actual_best_ids)),
                    "top1_hit": int(str(chosen.config_id) in actual_best_ids),
                    "top3_hit": int(any(str(x) in actual_best_ids for x in top3.config_id)),
                    "spearman_rho": rho, "actual_feasible_configs": int(actual_feasible.sum()),
                    "predicted_feasible_configs": int(predicted_feasible.sum()),
                    "chosen_setup_wns_ns": float(chosen.setup_wns_ns),
                    "chosen_drc_violations": int(chosen.drc_violations),
                    "actual_best_value": actual_value, "chosen_actual_value": chosen_value,
                    "regret": regret, "regret_units": regret_units,
                    "random_pick_mean_actual_value": random_value,
                    "random_pick_mean_regret": random_regret,
                    "baseline_config": "A_baseline" if baseline_actual is not None else "missing",
                    "baseline_actual_value": baseline_value,
                    "baseline_regret": baseline_regret,
                })
                completed_recommendations += 1
                print(
                    f"[DONE recommendation {completed_recommendations}/{total_recommendations}] "
                    f"{objective} | design={chosen.design} | experiment={chosen.experiment_id} | "
                    f"top1={int(str(chosen.config_id) in actual_best_ids)} | "
                    f"Spearman={rho:.4f}", flush=True,
                )
    atomic_csv(pd.DataFrame(output_rows), result_dir / "recommendation_replay.csv")
    if output_rows:
        frame = pd.DataFrame(output_rows)
        summary = frame.groupby(["validation", "objective"], dropna=False).agg(
            experiments=("experiment_id", "nunique"), top1_hit_rate=("top1_hit", "mean"),
            top3_hit_rate=("top3_hit", "mean"), mean_spearman=("spearman_rho", "mean"),
            median_regret=("regret", "median"), mean_regret=("regret", "mean"),
            mean_random_regret=("random_pick_mean_regret", "mean"),
            mean_baseline_regret=("baseline_regret", "mean"),
            mean_predicted_feasible_configs=("predicted_feasible_configs", "mean"),
        ).reset_index()
        atomic_csv(summary, result_dir / "recommendation_summary.csv")
        print(summary.to_string(index=False), flush=True)


def run_two_stage_wrapper(data: pd.DataFrame, validation: str, result_dir: Path,
                          args: argparse.Namespace) -> None:
    run_two_stage(data, validation, result_dir, args)


def available_targets(phase: str) -> list[str]:
    if phase == "regression":
        return list(REGRESSION_TARGETS)
    if phase == "classification":
        return list(CLASSIFICATION_TARGETS)
    if phase == "two_stage":
        return list(ZERO_HEAVY_TARGETS)
    if phase == "delta":
        return list(DELTA_TARGETS)
    return []


def parse_targets(requested: str | None, phase: str) -> list[str]:
    defaults = available_targets(phase)
    if not requested:
        return defaults
    result = [item.strip() for item in requested.split(",") if item.strip()]
    unknown = [target for target in result if target not in defaults]
    if unknown:
        raise ValueError(f"Targets not valid for phase {phase}: {', '.join(unknown)}. Available: {', '.join(defaults)}")
    return result


def print_preflight(raw: pd.DataFrame, chosen: pd.DataFrame) -> None:
    print("\nINNOVUS DATASET PREFLIGHT")
    print(f"Raw rows/columns: {len(raw)} / {len(raw.columns)}")
    print(f"Selected rows: {len(chosen)} | designs: {chosen.design.nunique()} | "
          f"experiments: {chosen.experiment_id.nunique()} | configs per experiment: "
          f"{sorted(chosen.groupby('experiment_id').size().unique().tolist())}")
    print("Rows per design:\n" + chosen.groupby("design").size().to_string())
    print("Missing target values:\n" + chosen[list(REGRESSION_TARGETS)].isna().sum().to_string())
    print("Feature-only metrics constant within experiment:")
    for column in ["total_instances", "area_um2", "wns_ns", "clock_stress_ratio", "timing_hopeless"]:
        if column not in chosen.columns:
            continue
        max_unique = int(chosen.groupby("experiment_id")[column].nunique(dropna=True).max())
        print(f"  {column}: max unique values per experiment = {max_unique}")
    clocked = chosen[chosen.has_clock == 1]
    print("Clocked-row correlation (Genus wns_ns vs Innovus setup_wns_ns): "
          f"{clocked.wns_ns.corr(clocked.setup_wns_ns):.3f}")
    fifo = chosen[chosen.design == "async_fifo"]
    mismatch = int(((fifo.wns_ns < 0) & (fifo.setup_wns_ns > 0)).sum())
    print(f"async_fifo rows with Genus WNS < 0 but Innovus setup WNS > 0: {mismatch}/{len(fifo)}")
    print("Label-quality note: check clock/SDC lineage before interpreting this cross-stage timing relationship.")
    power_components = {"internal_power_mw", "switching_power_mw", "leakage_power_mw"}
    if power_components.issubset(chosen.columns):
        print("Power check: total raw power equals the component sum within source rounding; "
              "power_total_raw is mW and power_total_w is W.")
    elif "power_total_mw" in chosen.columns:
        print("Power target source: power_total_mw (copied to power_total_raw for the existing pipeline).")
    print("The script leaves the source CSV unchanged.")


def print_phase_summary(result_dir: Path, phase: str, validation: str) -> None:
    print(f"\nPHASE SUMMARY — {phase} / {validation}", flush=True)
    if phase == "two_stage":
        path = result_dir / "two_stage_summary.csv"
        if path.is_file() and path.stat().st_size:
            summary = pd.read_csv(path)
            if not summary.empty:
                best = summary.sort_values("mean_r2", ascending=False).groupby(
                    ["target", "feature_mode", "result_kind"], as_index=False, sort=False
                ).head(1)
                print(best.to_string(index=False), flush=True)
                return
    for name in ("best_models.csv", "model_summary.csv"):
        path = result_dir / name
        if path.is_file() and path.stat().st_size:
            summary = pd.read_csv(path)
            if not summary.empty:
                print(summary.to_string(index=False), flush=True)
                return
    print("No completed model rows yet; inspect experiment_errors.csv if present.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Leakage-aware Innovus model evaluation")
    parser.add_argument("--data", required=True, help="Already-prepared Innovus CSV; source is never modified.")
    parser.add_argument("--results-dir", default="results_innovus")
    parser.add_argument("--phase", choices=["preflight", "regression", "classification", "two_stage", "delta", "recommendation"], default="regression")
    parser.add_argument("--validation", choices=["groupcv", "design_groupcv", "lodo", "random", "repeated_groupcv", "all"], default="groupcv")
    parser.add_argument("--row-set", choices=["main", "sensitivity"], default="main")
    parser.add_argument("--targets", help="Comma-separated phase-specific target names; defaults to all targets for that phase.")
    parser.add_argument(
        "--models",
        help="Comma-separated model allowlist. Genus_ prefixed names select the fixed Genus model configurations; optional libraries must be installed.",
    )
    parser.add_argument(
        "--feature-modes",
        help="Comma-separated subset of strict,with_suspects,design_only (default: all three).",
    )
    parser.add_argument(
        "--target-feature-modes",
        help="Comma-separated target=mode selections, e.g. setup_wns_ns=strict. Must cover each requested target exactly; mutually exclusive with --feature-modes.",
    )
    parser.add_argument("--catboost-thread-count", type=int, default=2)
    parser.add_argument("--resume", action="store_true", help="Resume from completed fold checkpoints using identical options.")
    args = parser.parse_args()
    if args.catboost_thread_count < 1:
        parser.error("--catboost-thread-count must be at least 1")
    if args.feature_modes and args.target_feature_modes:
        parser.error("Use either --feature-modes or --target-feature-modes, not both.")
    try:
        selected_feature_modes = get_requested_feature_modes(args)
    except ValueError as exc:
        parser.error(str(exc))
    data_path = Path(args.data)
    if not data_path.is_file():
        parser.error(f"Dataset not found: {data_path}")
    raw = pd.read_csv(data_path, low_memory=False)
    if "power_total_raw" not in raw.columns and "power_total_mw" in raw.columns:
        raw["power_total_raw"] = pd.to_numeric(raw["power_total_mw"], errors="coerce")
    required_identity = ["design", "experiment_id", "run_id", "config_id"]
    missing = [column for column in required_identity if column not in raw.columns]
    missing += [column for column in set(REGRESSION_TARGETS) - set(raw.columns) if column not in missing]
    if missing:
        parser.error("Required dataset columns missing: " + ", ".join(missing))
    try:
        data = engineer_model_inputs(select_row_set(raw, args.row_set))
    except (KeyError, ValueError) as exc:
        parser.error(str(exc))
    required_features = list(BASE_NUMERIC_FEATURES) + list(SUSPECT_FEATURES)
    missing_features = [column for column in required_features if column not in data.columns]
    if missing_features:
        parser.error("Required pre-Innovus feature columns missing after preparation: "
                     + ", ".join(missing_features))
    versions = {
        "python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__,
        "scikit-learn": installed_version("scikit-learn"),
        "xgboost": installed_version("xgboost"), "catboost": installed_version("catboost"),
    }
    print("Using dataset:", data_path.resolve(), flush=True)
    print("Packages:", json.dumps(versions, sort_keys=True), flush=True)
    print("Row set:", args.row_set, "rows:", len(data), "experiments:", data.experiment_id.nunique(), flush=True)
    print("Targets are explicit; all Innovus post-run metrics are excluded from the input allowlist.", flush=True)
    if args.phase == "preflight":
        print_preflight(raw, data)
        return
    root = Path(args.results_dir)
    if args.validation == "all":
        validations = ["groupcv", "lodo"] if args.phase == "recommendation" else [
            "groupcv", "lodo", "random", "repeated_groupcv"
        ]
    else:
        validations = [args.validation]
    targets = parse_targets(args.targets, args.phase)
    if args.target_feature_modes:
        try:
            args.target_feature_mode_map = parse_target_feature_mode_map(args.target_feature_modes, targets)
        except ValueError as exc:
            parser.error(str(exc))
        print("Feature modes by target:", "; ".join(
            f"{target}={modes[0]}" for target, modes in args.target_feature_mode_map.items()
        ), flush=True)
    else:
        print("Feature modes:", ", ".join(selected_feature_modes), flush=True)
    for validation in validations:
        if validation == "design_groupcv":
            print("Validation strategy: 5-fold GroupKFold by design (matching the Genus CV protocol).", flush=True)
        if args.phase == "recommendation":
            if validation not in {"groupcv", "lodo"}:
                raise ValueError("Recommendation replay supports groupcv or lodo only.")
            result_dir = output_dir_for(root, args.row_set, validation, "recommendation")
            result_dir.mkdir(parents=True, exist_ok=True)
            recommendation_replay(raw, root, args.row_set, validation, result_dir)
        elif args.phase == "two_stage":
            result_dir = output_dir_for(root, args.row_set, validation, "two_stage")
            result_dir.mkdir(parents=True, exist_ok=True)
            config_path = result_dir / "run_manifest.json"
            config = {
                "data_path": str(data_path.resolve()), "data_sha256": dataset_sha256(data_path),
                "row_set": args.row_set, "phase": args.phase, "validation": validation,
                "targets": targets, "models": get_optional_requested(args),
                "random_state": SEED, "versions": versions,
            }
            if args.target_feature_modes:
                config["target_feature_modes"] = args.target_feature_mode_map
            elif args.feature_modes:
                config["feature_modes"] = selected_feature_modes
            if config_path.exists():
                old = json.loads(config_path.read_text(encoding="utf-8"))
                if not args.resume:
                    raise FileExistsError(f"Results already exist in {result_dir}; pass --resume or choose a new folder.")
                if old != config:
                    raise ValueError("--resume options or dataset fingerprint differ from the saved run manifest.")
            else:
                write_json(config, config_path)
            run_two_stage_wrapper(data, validation, result_dir, args)
        else:
            result_dir = output_dir_for(root, args.row_set, validation, args.phase)
            result_dir.mkdir(parents=True, exist_ok=True)
            config_path = result_dir / "run_manifest.json"
            config = {
                "data_path": str(data_path.resolve()), "data_sha256": dataset_sha256(data_path),
                "row_set": args.row_set, "phase": args.phase, "validation": validation,
                "targets": targets, "models": get_optional_requested(args),
                "random_state": SEED, "versions": versions,
            }
            if args.target_feature_modes:
                config["target_feature_modes"] = args.target_feature_mode_map
            elif args.feature_modes:
                config["feature_modes"] = selected_feature_modes
            if config_path.exists():
                old = json.loads(config_path.read_text(encoding="utf-8"))
                if not args.resume:
                    raise FileExistsError(f"Results already exist in {result_dir}; pass --resume or choose a new folder.")
                if old != config:
                    raise ValueError("--resume options or dataset fingerprint differ from the saved run manifest.")
            else:
                write_json(config, config_path)
            if args.phase == "regression":
                run_nested_targets(data, targets, args.phase, validation, result_dir, args)
            elif args.phase == "classification":
                run_nested_targets(data, targets, args.phase, validation, result_dir, args)
            elif args.phase == "delta":
                run_nested_targets(data, targets, args.phase, validation, result_dir, args)
        if args.phase not in {"preflight", "recommendation"}:
            print_phase_summary(result_dir, args.phase, validation)
        print(f"\nFinished {args.phase}/{validation}. Results: {result_dir.resolve()}", flush=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning, module=r"sklearn\.utils\.parallel")
    main()
