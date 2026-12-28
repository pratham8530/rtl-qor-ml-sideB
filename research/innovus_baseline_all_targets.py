"""Extend the measured Innovus baseline comparison to all 15 regression targets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import innovus_existing_data_optimization as previous
import innovus_ml_experiment as core


OUTPUT = Path("results_innovus_baseline_all_targets")
VALIDATIONS = ("lodo", "design_groupcv", "groupcv")
NEW_TARGETS = tuple(target for target in core.REGRESSION_TARGETS if target not in previous.REPLAY)
REUSED_RANKING = previous.OUT / "ranking" / "predictions.csv"
REUSED_UPSTREAM = previous.OUT / "upstream" / "predictions.csv"
DASHBOARD = Path("results_innovus_train_main_800_dashboard/main")
EXPANDED = Path("results_innovus_train_main_800_genus_zoo_best_modes/main")
WIRE_FILES = {
    v: (EXPANDED if v == "design_groupcv" else DASHBOARD) / v / "regression/selected_predictions.csv"
    for v in VALIDATIONS
}
IDS = previous.IDS
FOLD_KEYS = ["validation", "target", "method", "model", "fold", "held_out_design"]
SOURCE_KEYS = ["validation", "target", "fold", "run_id"]
FAILURE_DIRECTION = {
    "setup_wns_ns": -1, "hold_wns_ns": -1, "setup_tns_ns": -1, "hold_tns_ns": -1,
    "setup_violating_paths": 1, "hold_violating_paths": 1, "drc_violations": 1,
    "overflow_h_pct": 1, "overflow_v_pct": 1,
}
MODELS = {"cell_count": "Ridge", "cell_area_um2": "Ridge", "runtime_s": "CatBoost"}
IDENTITY = ["validation", "target", "method", "model"]


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = core.select_row_set(core.load_rows(previous.MAIN), "main")
    data = previous.canonical_ids(core.engineer_model_inputs(raw))
    if set(data.config_id) != previous.CONFIGS or not data.groupby(previous.KEY).config_id.nunique().eq(4).all():
        raise ValueError("Expected one complete set of the four Innovus presets per experiment.")
    anchors = data.loc[data.config_id.eq("A_baseline")].set_index(previous.KEY)
    siblings = data.loc[data.config_id.ne("A_baseline")].reset_index(drop=True)
    return siblings, anchors


def expected_predictions(rows, split, validation, target):
    return rows[IDS].assign(validation=validation, fold=split["fold"],
                            held_out_design=split["held_out_design"], target=target,
                            actual=rows[target].to_numpy())


def saved_comparisons(data, anchors, splits):
    ranking = pd.read_csv(REUSED_RANKING, keep_default_na=False)
    upstream = pd.read_csv(REUSED_UPSTREAM, keep_default_na=False)
    prior_frames = []
    for validation, folds in splits.items():
        wire_mode = "strict" if validation == "design_groupcv" else "with_suspects"
        wire = pd.read_csv(WIRE_FILES[validation], keep_default_na=False).query(
            "target == 'wirelength_um' and feature_mode == @wire_mode"
        ).rename(columns={"y_true": "actual", "y_pred": "predicted"})
        wire = wire.assign(method="no_innovus_baseline", model="Nested selection (" + wire_mode + ")")
        for target in previous.REPLAY:
            expected = pd.concat([
                expected_predictions(data.iloc[fold["test"]], fold, validation, target) for fold in folds
            ], ignore_index=True)
            expected["baseline_value"] = anchors[target].reindex(
                pd.MultiIndex.from_frame(expected[previous.KEY])
            ).to_numpy()
            if target == "wirelength_um":
                cold = wire
            else:
                method = "upstream_adjustment" if target == previous.SETUP else "upstream"
                cold = upstream.loc[upstream.method.eq(method)].assign(
                    method="no_innovus_baseline", model="CatBoost with Genus inputs",
                )
            for source in (cold, ranking):
                batch = source.loc[source.validation.eq(validation) & source.target.eq(target)]
                methods = batch.method.unique()
                if len(methods) != (1 if source is cold else 4):
                    raise ValueError(f"Saved methods are incomplete for {target} / {validation}.")
                for method in methods:
                    rows = batch.loc[batch.method.eq(method)]
                    joined = expected.merge(
                        rows[SOURCE_KEYS + ["actual", "method", "model", "predicted"]],
                        on=SOURCE_KEYS, how="left", validate="one_to_one", suffixes=("", "_saved"),
                    )
                    if (not np.isfinite(joined.predicted.to_numpy(dtype=float)).all()
                            or not np.allclose(joined.actual, joined.actual_saved.to_numpy(dtype=float))):
                        raise ValueError(f"Saved predictions do not match {target} / {validation} / {method}.")
                    prior_frames.append(joined.drop(columns="actual_saved"))
    return pd.concat(prior_frames, ignore_index=True)


def comparable_rows(data, anchors, split, target):
    baseline = anchors[target].reindex(pd.MultiIndex.from_frame(data[previous.KEY])).to_numpy(dtype=float)
    eligible = np.isfinite(data[target].to_numpy(dtype=float)) & np.isfinite(baseline)
    train, test = (ix[eligible[ix]] for ix in (split["train"], split["test"]))
    if not len(train) or not len(test):
        raise ValueError(f"No comparable rows for {target} in fold {split['fold']}.")
    return data.iloc[train], data.iloc[test], baseline[train], baseline[test]


def predict_fold(data, anchors, split, validation, target):
    train, test, anchor_train, anchor_test = comparable_rows(data, anchors, split, target)
    transform = core.REGRESSION_TARGETS[target]
    model = MODELS.get(target, "ExtraTrees")
    features = list(core.BASE_NUMERIC_FEATURES)
    train = train.assign(measured_baseline=anchor_train)
    test = test.assign(measured_baseline=anchor_test)
    y = core.transform_target(train[target], transform)
    residual = y - core.transform_target(anchor_train, transform)
    reference = core.transform_target(anchor_test, transform)
    preset = pd.Series(residual, index=train.index).groupby(train.config_id).median()
    shift = test.config_id.map(preset).fillna(np.median(residual)).to_numpy()

    def fit(columns, values):
        params = {"model__allow_writing_files": False} if model == "CatBoost" else {}
        pipe = core.make_pipeline(train, columns, "regression", model, model == "Ridge", params, core.SEED, 2)
        return pipe.fit(train[columns], values).predict(test[columns])

    options = [
        ("no_innovus_baseline", model, core.inverse_target(fit(features, y), transform)),
        ("carry_baseline", "Carry", anchor_test),
        ("median_config_effect", "Median", core.inverse_target(reference + shift, transform)),
        ("anchor_model", model, core.inverse_target(
            reference + fit(features + ["measured_baseline"], residual), transform,
        )),
    ]
    rows = expected_predictions(test, split, validation, target).assign(baseline_value=anchor_test)
    frames = []
    for method, model_name, pred in options:
        if target.endswith("_tns_ns"):
            pred = np.minimum(pred, 0)
        if target == "placement_density_pct":
            pred = np.clip(pred, 0, 100)
        if not np.isfinite(pred).all():
            raise ValueError(f"Nonfinite predictions for {target} / {validation} / {method}.")
        frames.append(rows.assign(method=method, model=model_name, predicted=pred))
    return pd.concat(frames, ignore_index=True)


def summarize(predictions, output):
    folds, ranks, events = [], [], []
    for key, group in predictions.groupby(FOLD_KEYS, dropna=False, sort=False):
        identity = dict(zip(FOLD_KEYS, key))
        actual, predicted = group.actual.to_numpy(), group.predicted.to_numpy()
        metrics = core.regression_metrics(actual, predicted)
        if group.actual.nunique() < 2:
            metrics["r2"] = np.nan
        folds.append({**identity, "test_rows": len(group), **metrics})
        for _, rows in group.groupby(previous.KEY, sort=False):
            scorable = rows.actual.nunique() > 1 and rows.predicted.nunique() > 1
            y = rows.actual - rows.actual.mean()
            yhat = rows.predicted - rows.predicted.mean()
            ranks.append({
                **identity, "experiment_id": rows.experiment_id.iloc[0],
                "spearman": core.safe_spearman(rows.actual.to_numpy(), rows.predicted.to_numpy()) if scorable else np.nan,
                "within_ss": np.square(y).sum(), "within_error_ss": np.square(y - yhat).sum(),
            })
        direction = FAILURE_DIRECTION.get(identity["target"])
        if direction is not None:
            actual_fail = direction * actual > 0
            predicted_fail = direction * predicted > 0
            baseline_pass = direction * group.baseline_value.to_numpy() <= 0
            new_fail = baseline_pass & actual_fail
            events.append({
                **identity, "actual_failures": int(actual_fail.sum()),
                "missed_failures": int((actual_fail & ~predicted_fail).sum()),
                "false_alarms": int((~actual_fail & predicted_fail).sum()),
                "failures_after_clean_baseline": int(new_fail.sum()),
                "missed_after_clean_baseline": int((new_fail & ~predicted_fail).sum()),
                "auc": roc_auc_score(actual_fail, direction * predicted) if np.unique(actual_fail).size == 2 else np.nan,
            })
    fold_frame, rank_frame, event_frame = map(pd.DataFrame, (folds, ranks, events))
    summary = fold_frame.groupby(IDENTITY).agg(
        folds=("mae", "size"), scorable_r2_folds=("r2", "count"), scored_rows=("test_rows", "sum"),
        mean_r2=("r2", "mean"), median_r2=("r2", "median"), mean_mae=("mae", "mean"),
        mean_rmse=("rmse", "mean"), worst_r2=("r2", "min"),
    ).reset_index()
    ranking = rank_frame.groupby(IDENTITY).agg(
        mean_config_spearman=("spearman", "mean"), rank_scorable_experiments=("spearman", "count"),
        within_ss=("within_ss", "sum"), within_error_ss=("within_error_ss", "sum"),
    ).reset_index()
    ranking["within_experiment_r2"] = 1 - ranking.pop("within_error_ss") / ranking.pop("within_ss").replace(0, np.nan)
    event_summary = event_frame.groupby(IDENTITY).agg(
        mean_auc=("auc", "mean"), scorable_auc_folds=("auc", "count"),
        actual_failures=("actual_failures", "sum"), missed_failures=("missed_failures", "sum"),
        false_alarms=("false_alarms", "sum"),
        failures_after_clean_baseline=("failures_after_clean_baseline", "sum"),
        missed_after_clean_baseline=("missed_after_clean_baseline", "sum"),
    ).reset_index()
    summary = summary.merge(ranking, on=IDENTITY).merge(event_summary, on=IDENTITY, how="left")
    for name, rows in [("summary", summary), ("folds", fold_frame), ("config_ranking", rank_frame),
                       ("failure_metrics", event_frame), ("predictions", predictions)]:
        core.atomic_csv(rows, output / f"{name}.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    data, anchors = load_data()
    splits = {validation: core.outer_splits(data, validation) for validation in VALIDATIONS}
    prior = saved_comparisons(data, anchors, splits)
    planned = len(NEW_TARGETS) * sum(map(len, splits.values()))
    print(f"{len(data)} alternatives, {len(anchors)} measured baselines, {data.design.nunique()} designs. "
          f"Reused {prior.target.nunique()} targets. {len(NEW_TARGETS)} targets and {planned} new target-fold checks.",
          flush=True)
    for target in NEW_TARGETS:
        for validation, folds in splits.items():
            for split in folds:
                train, test, _, _ = comparable_rows(data, anchors, split, target)
                group = "experiment_id" if validation == "groupcv" else "design"
                if set(train[group]) & set(test[group]):
                    raise ValueError(f"Train/test group overlap for {target} / {validation}.")
        print(f"  {target}: {data[target].notna().sum()} observed alternatives", flush=True)
    if args.preflight:
        return

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    paths = [previous.MAIN, Path(__file__), Path(previous.__file__), Path(core.__file__),
             REUSED_RANKING, REUSED_UPSTREAM, *WIRE_FILES.values()]
    manifest = {"inputs": {str(p.resolve()): core.dataset_sha256(p) for p in paths},
                "targets": list(NEW_TARGETS), "validation": list(VALIDATIONS)}
    manifest_path, checkpoint = output / "manifest.json", output / "new_predictions_checkpoint.csv"
    if manifest_path.exists():
        if manifest != json.loads(manifest_path.read_text(encoding="utf-8")):
            raise ValueError("Run inputs changed. Use a different --output folder.")
    elif checkpoint.exists():
        raise ValueError("The checkpoint is missing its manifest.")
    else:
        core.write_json(manifest, manifest_path)
    saved = pd.read_csv(checkpoint, keep_default_na=False) if checkpoint.exists() else pd.DataFrame()
    done = set(zip(saved.validation, saved.target, saved.fold)) if len(saved) else set()
    start = monotonic()
    print(f"Resuming with {len(done)}/{planned} target-fold checks saved.", flush=True)
    for validation, folds in splits.items():
        for target in NEW_TARGETS:
            for split in folds:
                key = (validation, target, split["fold"])
                if key in done:
                    continue
                print(f"[RUNNING {len(done)+1}/{planned}] {validation} | {target} | "
                      f"fold {split['fold']} {split['held_out_design']}", flush=True)
                saved = pd.concat([saved, predict_fold(data, anchors, split, validation, target)], ignore_index=True)
                core.atomic_csv(saved, checkpoint)
                done.add(key)
                print(f"[DONE {len(done)}/{planned}] {monotonic()-start:.0f}s elapsed this session", flush=True)
    summarize(pd.concat([prior, saved], ignore_index=True), output)
    print(f"Finished all 15 targets. Results: {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
