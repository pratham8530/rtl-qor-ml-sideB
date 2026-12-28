"""Run controlled Innovus comparisons on the existing 532-row benchmark."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

import innovus_ml_experiment as core


MAIN = Path(__file__).resolve().parents[1] / "private" / "innovus_train_main_800.csv"
GENUS = Path("results_pre_new_data/genus_reconciled_training.csv")
ARCHIVE = Path("results_pre_new_data/innovus_anchors_canonical.csv")
OUT = Path("results_innovus_existing_data_optimization")
KEY = ["design", "experiment_id"]
CONFIGS = {"A_baseline", "A_relaxed", "A_shape", "A_tight"}
IDS = KEY + ["run_id", "config_id"]
CONSTRAINTS = [
    "wns_ns", "target_clock_ns", "clock_uncertainty_ns", "input_delay_ns",
    "output_delay_ns", "max_transition_ns", "max_fanout", "library",
]
STRUCTURE = [
    "rtl_param_width", "rtl_param_depth", "generic_param_logic_depth_estimate",
    "generic_param_average_fanout_estimate", "generic_param_total_cell_count",
]
ACTIVITY = [
    "activity_toggles_per_bit_per_normalizer", "activity_active_dut_bit_fraction",
    "activity_param_fanout_weighted_toggles_per_normalizer",
]
UPSTREAM = list(dict.fromkeys(CONSTRAINTS + STRUCTURE + ACTIVITY + [
    "total_instances", "sequential_instances", "area_um2", "tns_ns", "violating_paths",
    "total_power_w", "leakage_power_w", "genus_runtime_s",
]))
STRUCTURAL_INPUTS = ["g_" + col for col in STRUCTURE] + ["g_sequential_fraction"]
TIMING_INPUTS = STRUCTURAL_INPUTS + ["g_slog_tns", "g_log_violating_paths"]
POWER_INPUTS = STRUCTURAL_INPUTS + ["g_" + col for col in ACTIVITY] + [
    "g_log_power_mw", "g_leakage_fraction",
]
SETUP = "setup_wns_ns"
POWER = "power_total_raw"  # mW in the prepared and canonical archives
REPLAY = [SETUP, "wirelength_um", POWER]
REFERENCE_FIELDS = REPLAY + ["drc_violations"]
TARGETS = {
    SETUP: ("CatBoost", "raw", TIMING_INPUTS, "g_wns_ns"),
    "setup_tns_ns": ("CatBoost", "signed_log1p", TIMING_INPUTS, None),
    POWER: ("CatBoost", "log", POWER_INPUTS, "g_power_mw"),
    "runtime_s": ("CatBoost", "log1p", STRUCTURAL_INPUTS + ["g_log_runtime"], None),
    "cell_count": ("Ridge", "log", STRUCTURAL_INPUTS, "g_total_instances"),
    "cell_area_um2": ("Ridge", "log", STRUCTURAL_INPUTS, "g_area_um2"),
    "wirelength_um": ("Ridge", "log", STRUCTURAL_INPUTS, None),
}


def canonical_ids(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    ids = data.experiment_id.astype("string").str.strip()
    data["experiment_id"] = ids.where(~ids.str.fullmatch(r"EXP\d+", na=False),
                                      data.design.astype("string") + "_" + ids)
    if data[KEY].isna().any().any() or data.experiment_id.eq("").any():
        raise ValueError("Missing design or experiment ID.")
    if data[KEY].drop_duplicates().experiment_id.duplicated().any():
        raise ValueError("An experiment ID refers to more than one design.")
    return data


def require_equal(left: pd.Series, right: pd.Series, label: str, allow_missing: bool = False) -> None:
    if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
        match = np.isclose(left, right, rtol=1e-7, atol=1e-8, equal_nan=allow_missing)
    else:
        match = left.eq(right).fillna(False).to_numpy()
    if not np.all(match):
        raise ValueError(f"{label} differs on {np.count_nonzero(~match)} rows.")


def add_genus(data: pd.DataFrame, genus: pd.DataFrame) -> pd.DataFrame:
    original_rows = len(data)
    data = data.merge(genus.rename(columns={col: "g_" + col for col in UPSTREAM}),
                      how="left", on=KEY, validate="many_to_one", indicator=True)
    if len(data) != original_rows or not data["_merge"].eq("both").all():
        missing = data.loc[data["_merge"].ne("both"), KEY].drop_duplicates()
        raise ValueError(f"Unmatched Genus experiments: {missing.to_dict('records')[:10]}")
    for col in CONSTRAINTS:
        require_equal(data[col], data["g_" + col], "Genus " + col)
    for col in ("total_instances", "area_um2"):
        require_equal(data["log_" + col], np.log(data["g_" + col]), "Genus " + col)
    if (data[["g_total_instances", "g_area_um2", "g_total_power_w"]] <= 0).any().any():
        raise ValueError("Genus instance count, area, and power must be positive.")
    data["g_sequential_fraction"] = data.g_sequential_instances / data.g_total_instances
    data["g_slog_tns"] = core.transform_target(data.g_tns_ns, "signed_log1p")
    data["g_log_violating_paths"] = core.transform_target(data.g_violating_paths, "log1p")
    data["g_power_mw"] = data.g_total_power_w * 1000
    data["g_log_power_mw"] = np.log(data.g_power_mw)
    data["g_leakage_fraction"] = data.g_leakage_power_w / data.g_total_power_w
    data["g_log_runtime"] = core.transform_target(data.g_genus_runtime_s, "log1p")
    used = set(POWER_INPUTS + TIMING_INPUTS + ["g_log_runtime", "g_power_mw"])
    if not np.isfinite(data[sorted(used)].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite values in the selected Genus inputs.")
    return data.drop(columns="_merge")


def load_inputs(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    data = core.engineer_model_inputs(core.select_row_set(core.load_rows(args.data), "main"))
    data = canonical_ids(data)
    if set(data.config_id) != CONFIGS or not data.groupby(KEY).config_id.nunique().eq(4).all():
        raise ValueError("Expected the same four named configurations in every benchmark experiment.")
    genus = canonical_ids(core.load_rows(args.genus)[KEY + UPSTREAM])
    data = add_genus(data, genus)
    if args.phase not in {"preflight", "partial"}:
        return data, None

    archive = canonical_ids(core.load_rows(args.archive))
    passed = archive.loc[archive.innovus_status.eq("PASS")].copy()
    if (passed.run_id.duplicated().any() or passed.duplicated(KEY + ["config_id"]).any()
            or not passed.power_unit_assumed.eq("mW").all() or not passed.config_id.isin(CONFIGS).all()):
        raise ValueError("Archive pass rows must have unique identities, known configurations, and mW units.")
    passed = add_genus(core.engineer_model_inputs(passed), genus)
    current = data[IDS + list(TARGETS)].merge(
        passed[IDS + list(TARGETS)], on=IDS, how="left", suffixes=("_main", "_archive"),
        validate="one_to_one",
    )
    for target in TARGETS:
        require_equal(current[target + "_main"], current[target + "_archive"], "Archived " + target,
                      allow_missing=target == "runtime_s")
    if current["runtime_s_main"].isna().any():
        # The archive comparison above allows matched missing runtime. Check
        # identity independently so a missing join cannot look like a match.
        if not pd.MultiIndex.from_frame(data[IDS]).isin(pd.MultiIndex.from_frame(passed[IDS])).all():
            raise ValueError("Benchmark run identities could not all be verified against the archive.")
    extras = passed.loc[~passed.run_id.isin(data.run_id)].copy().reset_index(drop=True)
    if extras.experiment_id.isin(data.experiment_id).any():
        raise ValueError("Extra archive rows overlap the benchmark experiment groups.")
    # Prepared and raw exports encode the library in opposite orders and derive
    # parameters differently. Use one encoding and the same Genus RTL inputs.
    encoding = data[["library", "library_ordinal"]].drop_duplicates().set_index("library").library_ordinal
    if encoding.index.has_duplicates:
        raise ValueError("Prepared library encoding is inconsistent.")
    extras["library_ordinal"] = extras.library.map(encoding)
    shared = [col for col in core.BASE_NUMERIC_FEATURES
              if col not in {"width", "depth", "addr_width", "num_regs"}]
    overlap = data[["run_id"] + shared].merge(
        passed[["run_id"] + shared], on="run_id", suffixes=("_main", "_archive"),
        validate="one_to_one",
    )
    for col in shared:
        if col != "library_ordinal":
            require_equal(overlap[col + "_main"], overlap[col + "_archive"], "Archive input " + col)
    return data, extras


def reference_rows(data: pd.DataFrame) -> pd.DataFrame:
    anchors = data.loc[data.config_id.eq("A_baseline"), KEY + REFERENCE_FIELDS]
    anchors = anchors.rename(columns={col: "anchor_" + col for col in REFERENCE_FIELDS})
    return data.loc[~data.config_id.eq("A_baseline")].merge(
        anchors, on=KEY, how="left", validate="many_to_one",
    ).reset_index(drop=True)


def fit(data, train, test, features, target, model, transform, reference=None, train_only=None):
    training = data.iloc[train] if train_only is None else pd.concat(
        [data.iloc[train], train_only], ignore_index=True,
    )
    testing = data.iloc[test]
    y = training[target].to_numpy(dtype=float)
    if reference:
        ref_train = training[reference].to_numpy(dtype=float)
        ref_test = testing[reference].to_numpy(dtype=float)
        if transform == "raw":
            y = y - ref_train
        else:
            if np.any(ref_train <= 0) or np.any(ref_test <= 0):
                raise ValueError("Log ratios require a positive reference.")
            y = y / ref_train
    params = {"model__allow_writing_files": False} if model == "CatBoost" else {}
    pipe = core.make_pipeline(data, features, "regression", model, model == "Ridge", params, core.SEED, 2)
    pipe.fit(training[features], core.transform_target(y, transform))
    prediction = core.inverse_target(pipe.predict(testing[features]), transform)
    if reference:
        prediction = ref_test + prediction if transform == "raw" else ref_test * prediction
    return np.minimum(prediction, 0.0) if target == "setup_tns_ns" else prediction


def predictions_for_fold(phase, data, extras, split, target, validation):
    train, test = split["train"], split["test"]
    model, transform, additional, reference = TARGETS[target]
    base = list(core.BASE_NUMERIC_FEATURES)
    if phase == "upstream":
        yield "base", model, fit(data, train, test, base, target, model, transform), 0
        yield "upstream", model, fit(data, train, test, base + additional, target, model, transform), 0
        if target == POWER:
            yield "base_raw_power", model, fit(data, train, test, base, target, model, "raw"), 0
            yield "upstream_raw_power", model, fit(
                data, train, test, base + additional, target, model, "raw",
            ), 0
        if reference:
            yield "genus_reference", "carry", data.iloc[test][reference].to_numpy(), 0
            yield "upstream_adjustment", model, fit(
                data, train, test, base + additional, target, model, transform, reference,
            ), 0
    elif phase == "partial":
        base = [col for col in base if col not in {"width", "depth", "addr_width", "num_regs"}]
        features = base + additional
        extra_eligible = np.isfinite(extras[target]) & ~extras.experiment_id.isin(data.iloc[test].experiment_id)
        if validation != "groupcv":
            extra_eligible &= ~extras.design.isin(data.iloc[test].design)
        extra_train = extras.loc[extra_eligible]
        yield "complete_only", model, fit(data, train, test, features, target, model, transform), 0
        yield "complete_plus_archive", model, fit(
            data, train, test, features, target, model, transform, train_only=extra_train,
        ), len(extra_train)
    else:
        reference = "anchor_" + target
        train_rows, test_rows = data.iloc[train], data.iloc[test]
        anchor = test_rows[reference].to_numpy()
        yield "carry_baseline", "carry", anchor, 0
        change = (train_rows[target] - train_rows[reference] if transform == "raw"
                  else np.log(train_rows[target] / train_rows[reference]))
        median = change.groupby(train_rows.config_id).median()
        adjust = test_rows.config_id.map(median).fillna(change.median()).to_numpy()
        yield "median_config_effect", "median", (anchor + adjust if transform == "raw"
                                                 else anchor * np.exp(adjust)), 0
        features = base + ["anchor_" + col for col in REFERENCE_FIELDS]
        yield "anchor_model", "ExtraTrees", fit(
            data, train, test, features, target, "ExtraTrees", transform, reference,
        ), 0
        yield "anchor_model_plus_genus", "ExtraTrees", fit(
            data, train, test, features + additional, target, "ExtraTrees", transform, reference,
        ), 0


def write_summaries(predictions: pd.DataFrame, output: Path) -> None:
    keys = ["validation", "target", "method", "model"]
    folds = []
    ranks = []
    for group_key, group in predictions.groupby(keys + ["fold", "held_out_design"], dropna=False):
        identity = dict(zip(keys + ["fold", "held_out_design"], group_key))
        actual, pred = group.actual.to_numpy(), group.predicted.to_numpy()
        metrics = core.regression_metrics(actual, pred)
        if group.actual.nunique() < 2:
            metrics["r2"] = np.nan
        result = {
            **identity, **metrics,
            "test_rows": len(group), "extra_train_rows": group.extra_train_rows.iloc[0],
            "target_range": np.ptp(actual),
        }
        if identity["target"] == SETUP:
            failing = actual < 0
            result["actual_setup_failures"] = int(failing.sum())
            result["false_passes"] = int((failing & (pred >= 0)).sum())
        if identity["target"] == "setup_tns_ns":
            severe = actual <= -1.0
            result["severe_tns_rows"] = int(severe.sum())
            result["severe_tns_mae_ns"] = np.abs(actual[severe] - pred[severe]).mean() if severe.any() else np.nan
        folds.append(result)
        for (design, experiment), rows in group.groupby(KEY, sort=False):
            maximize = identity["target"] in {SETUP, "setup_tns_ns"}
            best = rows.actual.max() if maximize else rows.actual.min()
            # Average over prediction ties to avoid rewarding config ID order.
            top = rows.predicted.max() if maximize else rows.predicted.min()
            picked = rows.loc[rows.predicted.eq(top), "actual"].mean()
            rank = (core.safe_spearman(rows.actual.to_numpy(), rows.predicted.to_numpy())
                    if rows.actual.nunique() > 1 and rows.predicted.nunique() > 1 else np.nan)
            ranks.append({
                **identity, "design": design, "experiment_id": experiment,
                "spearman": rank,
                "unconstrained_regret": abs(best - picked),
            })
    fold_frame, rank_frame = pd.DataFrame(folds), pd.DataFrame(ranks)
    scores = fold_frame.groupby(keys).agg(
        mean_r2=("r2", "mean"), median_r2=("r2", "median"),
        scorable_folds=("r2", "count"), all_folds=("mae", "count"),
        positive_fold_fraction=("r2", lambda x: x.dropna().gt(0).mean()),
        mean_mae=("mae", "mean"), median_mae=("mae", "median"),
        worst_r2=("r2", "min"), mean_rmse=("rmse", "mean"),
    ).reset_index()
    if "false_passes" in fold_frame:
        counts = fold_frame.groupby(keys)[["actual_setup_failures", "false_passes"]].sum(min_count=1)
        counts["setup_false_pass_rate"] = counts.false_passes / counts.actual_setup_failures
        scores = scores.merge(counts.reset_index(), on=keys)
    if "severe_tns_mae_ns" in fold_frame:
        severe = fold_frame.loc[fold_frame.severe_tns_rows.gt(0)].copy()
        severe["severe_error_sum"] = severe.severe_tns_mae_ns * severe.severe_tns_rows
        tail = severe.groupby(keys)[["severe_error_sum", "severe_tns_rows"]].sum().reset_index()
        tail["severe_tns_mae_ns"] = tail.severe_error_sum / tail.severe_tns_rows
        scores = scores.merge(tail.drop(columns="severe_error_sum"), on=keys, how="left")
    rank_scores = rank_frame.groupby(keys).agg(
        mean_config_spearman=("spearman", "mean"), scorable_config_groups=("spearman", "count"),
        mean_unconstrained_regret=("unconstrained_regret", "mean"),
    ).reset_index()
    for name, frame in (("folds", fold_frame), ("config_ranking", rank_frame),
                        ("summary", scores.merge(rank_scores, on=keys))):
        core.atomic_csv(frame, output / f"{name}.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["preflight", "upstream", "partial", "ranking"])
    parser.add_argument("--data", type=Path, default=MAIN)
    parser.add_argument("--genus", type=Path, default=GENUS)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--validation", nargs="+", choices=["groupcv", "design_groupcv", "lodo"],
                        default=["groupcv", "design_groupcv", "lodo"])
    args = parser.parse_args()
    data, extras = load_inputs(args)
    print(f"Verified {len(data)} benchmark rows, {data.experiment_id.nunique()} matched Genus "
          f"experiments, {data.design.nunique()} designs.", flush=True)
    missing = data[list(TARGETS)].isna().sum()
    print(f"Missing benchmark outcomes: {missing[missing.gt(0)].to_dict()}.", flush=True)
    if extras is not None:
        missing = extras[list(TARGETS)].isna().sum()
        print(f"Verified {len(extras)} additional archived pass rows in "
              f"{extras.experiment_id.nunique()} separate experiments. "
              f"Missing outcomes: {missing[missing.gt(0)].to_dict()}.", flush=True)
    if args.phase == "preflight":
        return
    targets = REPLAY if args.phase == "ranking" else list(TARGETS)
    if args.phase == "ranking":
        data = reference_rows(data)
    output = args.output / args.phase
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "phase": args.phase, "validation": list(dict.fromkeys(args.validation)),
        "inputs": {str(path.resolve()): core.dataset_sha256(path) for path in [
            args.data, args.genus, Path(__file__), Path(core.__file__),
            *([args.archive] if args.phase == "partial" else []),
        ]},
    }
    manifest_path = output / "manifest.json"
    path = output / "predictions.csv"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError(f"Existing run inputs or settings differ. Choose a fresh --output instead of {output}.")
    if path.exists() and not manifest_path.exists():
        raise ValueError("Prediction checkpoint is missing its run manifest.")
    core.write_json(manifest, manifest_path)
    saved = pd.read_csv(path, keep_default_na=False) if path.exists() else pd.DataFrame()
    completed = set(zip(saved.validation, saved.fold, saved.target)) if not saved.empty else set()
    splits = {key: core.outer_splits(data, key) for key in manifest["validation"]}
    planned = sum(map(len, splits.values())) * len(targets)
    started = monotonic()
    print(f"{args.phase}: {len(completed)}/{planned} target-fold checks already saved.", flush=True)
    for validation, validation_splits in splits.items():
        for target in targets:
            available = np.isfinite(data[target].to_numpy(dtype=float))
            for split in validation_splits:
                key = (validation, split["fold"], target)
                if key in completed:
                    continue
                # Preserve the original CV/LODO memberships for every target.
                # Remove missing target values only within the existing split.
                train, test = split["train"], split["test"]
                evaluated_split = {**split, "train": train[available[train]], "test": test[available[test]]}
                rows = data.iloc[evaluated_split["test"]]
                if rows.empty or not len(evaluated_split["train"]):
                    raise ValueError(f"No observed training or test outcomes for {key}.")
                pieces = []
                for method, model, pred, extra_count in predictions_for_fold(
                        args.phase, data, extras, evaluated_split, target, validation):
                    if not np.isfinite(pred).all():
                        raise ValueError(f"Nonfinite predictions for {target} / {method} / {key}.")
                    pieces.append(rows[IDS].assign(
                        validation=validation, fold=split["fold"], held_out_design=split["held_out_design"],
                        target=target, method=method, model=model, predicted=pred,
                        actual=rows[target].to_numpy(), extra_train_rows=extra_count,
                    ))
                saved = pd.concat([saved, *pieces], ignore_index=True)
                core.atomic_csv(saved, path)
                completed.add(key)
                print(f"[{len(completed)}/{planned}] {validation} | {target} | "
                      f"fold {split['fold']} {split['held_out_design']} | "
                      f"{monotonic() - started:.0f}s this session", flush=True)
    write_summaries(saved, output)
    print(f"Results: {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
