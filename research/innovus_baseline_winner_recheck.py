"""Re-evaluate the previously selected one-measured-baseline Innovus methods."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

import innovus_baseline_all_targets as benchmark
import innovus_existing_data_optimization as previous
import innovus_ml_experiment as core


VALIDATIONS = ("design_groupcv", "lodo")
METHOD_ORDER = ("carry_baseline", "median_config_effect", "anchor_model", "anchor_model_plus_genus")
METRICS = ("mean_r2", "median_r2", "mean_mae", "mean_config_spearman", "within_experiment_r2",
           "scorable_r2_folds", "scored_rows")
CHECKPOINT_KEY = ["validation", "target", "fold"]


def select_winners(summary):
    winners = {}
    for target in core.REGRESSION_TARGETS:
        eligible = summary.loc[
            summary.validation.eq("lodo") & summary.target.eq(target) & summary.method.isin(METHOD_ORDER)
        ]
        best = eligible.mean_r2.max()
        tied = eligible.loc[np.isclose(eligible.mean_r2, best, rtol=0, atol=1e-12)]
        if tied.empty:
            raise ValueError(f"No scored measured-baseline method for {target}.")
        row = tied.sort_values("method", key=lambda names: names.map(METHOD_ORDER.index)).iloc[0]
        winners[target] = (row["method"], row["model"])
    return winners


def predict(data, anchors, split, validation, target, method, model):
    train, test, anchor_train, anchor_test = benchmark.comparable_rows(data, anchors, split, target)
    transform = core.REGRESSION_TARGETS[target]
    if method == "carry_baseline":
        values = anchor_test
    elif target in previous.REPLAY and method.startswith("anchor_model"):
        _, transform, additional, _ = previous.TARGETS[target]
        reference = "anchor_" + target
        features = list(core.BASE_NUMERIC_FEATURES) + ["anchor_" + col for col in previous.REFERENCE_FIELDS]
        if method == "anchor_model_plus_genus":
            features += additional
        values = previous.fit(data, train.index, test.index, features, target, model, transform, reference)
    else:
        y = core.transform_target(train[target], transform)
        residual = y - core.transform_target(anchor_train, transform)
        reference = core.transform_target(anchor_test, transform)
        if method == "median_config_effect":
            preset_effect = pd.Series(residual, index=train.index).groupby(train.config_id).median()
            adjustment = test.config_id.map(preset_effect).fillna(np.median(residual))
        elif method == "anchor_model":
            train = train.assign(measured_baseline=anchor_train)
            test = test.assign(measured_baseline=anchor_test)
            features = list(core.BASE_NUMERIC_FEATURES) + ["measured_baseline"]
            params = {"model__allow_writing_files": False} if model == "CatBoost" else {}
            pipe = core.make_pipeline(train, features, "regression", model, model == "Ridge", params, core.SEED, 2)
            adjustment = pipe.fit(train[features], residual).predict(test[features])
        else:
            raise ValueError(f"Unsupported method for {target}: {method}")
        values = core.inverse_target(reference + adjustment, transform)
    if target.endswith("_tns_ns"):
        values = np.minimum(values, 0)
    if target == "placement_density_pct":
        values = np.clip(values, 0, 100)
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite predictions for {target} / {validation} / fold {split['fold']}.")
    return benchmark.expected_predictions(test, split, validation, target).assign(
        baseline_value=anchor_test, method=method, model=model, predicted=values,
    )


def compare(output, old_summary, old_predictions, predictions):
    keys = benchmark.IDENTITY
    new_summary = pd.read_csv(output / "summary.csv")
    full = old_summary[keys + list(METRICS)].merge(
        new_summary[keys + list(METRICS)], on=keys, suffixes=("_old", "_new"), validate="one_to_one",
    )
    full["delta_mean_r2"] = full["mean_r2_new"] - full["mean_r2_old"]
    full["delta_mean_mae"] = full["mean_mae_new"] - full["mean_mae_old"]
    if len(full) != len(new_summary):
        raise ValueError("A re-evaluated method is absent from the historical summary.")
    core.atomic_csv(full, output / "comparison.csv")

    keys = keys + ["held_out_design", "run_id"]
    columns = keys + ["actual", "predicted"]
    paired = old_predictions.loc[old_predictions.validation.eq("lodo"), columns].merge(
        predictions.loc[predictions.validation.eq("lodo"), columns], on=keys,
        suffixes=("_old", "_new"), validate="one_to_one",
    )
    if not np.allclose(paired.actual_old, paired.actual_new, rtol=1e-8, atol=1e-9):
        raise ValueError("The overlapping LODO predictions have different measured values.")
    rows = []
    group_keys = ["target", "method", "model", "held_out_design"]
    for key, group in paired.groupby(group_keys):
        actual = group.actual_new.to_numpy()
        metrics = {}
        for label in ("old", "new"):
            scores = core.regression_metrics(actual, group[f"predicted_{label}"].to_numpy())
            metrics[f"r2_{label}"] = scores["r2"] if group.actual_new.nunique() > 1 else np.nan
            metrics[f"mae_{label}"] = scores["mae"]
        rows.append(dict(zip(group_keys, key), scored_rows=len(group), **metrics))
    frame = pd.DataFrame(rows)
    frame["delta_r2"] = frame.r2_new - frame.r2_old
    core.atomic_csv(frame, output / "comparison_common_lodo_folds.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--genus", type=Path, default=previous.GENUS)
    parser.add_argument("--benchmark", type=Path, default=benchmark.OUTPUT)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()

    # Use the existing ranking input validation and feature preparation.
    args.phase = "ranking"
    data, _ = previous.load_inputs(args)
    anchors = data.loc[data.config_id.eq("A_baseline")].set_index(previous.KEY)
    data = previous.reference_rows(data)
    summary_path = args.benchmark / "summary.csv"
    predictions_path = args.benchmark / "predictions.csv"
    old_summary = pd.read_csv(summary_path)
    winners = select_winners(old_summary)
    print(f"{len(anchors)} measured baselines, {len(data)} scored alternatives, "
          f"{data.design.nunique()} designs.", flush=True)
    for target, (method, model) in winners.items():
        print(f"  {target} | {method} | {model}", flush=True)
    if args.preflight:
        return

    old_predictions = pd.read_csv(predictions_path, low_memory=False)
    sources = [args.data, args.genus, summary_path, predictions_path, Path(__file__),
               Path(benchmark.__file__), Path(previous.__file__), Path(core.__file__)]
    manifest = {
        "inputs": {str(path.resolve()): core.dataset_sha256(path) for path in sources},
        "winners": {target: list(selection) for target, selection in winners.items()},
        "validations": list(VALIDATIONS),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.json"
    checkpoint = args.output / "predictions_checkpoint.csv"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Run inputs changed. Choose a new output directory.")
    elif checkpoint.exists():
        raise ValueError("Prediction checkpoint is missing its run manifest.")
    else:
        core.write_json(manifest, manifest_path)

    saved = pd.read_csv(checkpoint) if checkpoint.exists() else pd.DataFrame()
    done = set(saved[CHECKPOINT_KEY].itertuples(index=False, name=None)) if len(saved) else set()
    splits = {validation: core.outer_splits(data, validation) for validation in VALIDATIONS}
    planned = len(winners) * sum(map(len, splits.values()))
    print(f"{len(done)}/{planned} target-fold checks already saved.", flush=True)
    start = monotonic()
    for validation, folds in splits.items():
        for target, (method, model) in winners.items():
            for split in folds:
                key = (validation, target, split["fold"])
                if key in done:
                    continue
                predictions = predict(data, anchors, split, validation, target, method, model)
                saved = pd.concat([saved, predictions], ignore_index=True)
                core.atomic_csv(saved, checkpoint)
                done.add(key)
                print(f"[DONE {len(done)}/{planned}] {validation} | {target} | "
                      f"fold {split['fold']} {split['held_out_design']} | {monotonic()-start:.0f}s elapsed",
                      flush=True)
    benchmark.summarize(saved, args.output)
    compare(args.output, old_summary, old_predictions, saved)
    print(f"Finished. Results: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
