"""Run paired Genus and Innovus comparisons on fixed outer splits."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.metrics import average_precision_score, roc_auc_score

import followup_audit as audit
import genus_ml_experiment as genus
import genus_two_stage_violations as violation
import innovus_ml_experiment as innovus

RATIOS = {
    "total_instances": ("raw", "mapped_total_cell_instances", "mapped_total_cell_instances", "XGBoost"),
    "combinational_instances": ("raw", "mapped_total_cell_instances", "mapped_combinational_cell_instances", "XGBoost"),
    "leakage_power_w": ("raw", "mapped_total_cell_area_um2", None, "CatBoost"),
    "genus_runtime_s": ("raw", "mapped_total_cell_instances", None, "ExtraTrees_300"),
    "area_um2": ("log", "mapped_total_cell_area_um2", "mapped_total_cell_area_um2", "XGBoost"),
}


def fitted_prediction(x: pd.DataFrame, train: np.ndarray, test: np.ndarray, y: np.ndarray,
                      estimator: object, scale: bool = False) -> np.ndarray:
    if len(y) == 0:
        raise ValueError("Cannot fit without training rows.")
    model = clone(estimator) if np.unique(y).size > 1 else DummyRegressor(strategy="mean")
    pipe = genus.make_pipeline(x.iloc[train], list(x), model, scale)
    return np.asarray(pipe.fit(x.iloc[train], y).predict(x.iloc[test]), dtype=float)


def classify(x: pd.DataFrame, train: np.ndarray, test: np.ndarray,
             y: np.ndarray, estimator: object) -> np.ndarray:
    if np.unique(y).size == 1:
        return np.full(len(test), y[0], dtype=float)
    pipe = genus.make_pipeline(x.iloc[train], list(x), clone(estimator), False)
    pipe.fit(x.iloc[train], y.astype(int))
    return innovus.positive_class_probability(pipe, x.iloc[test])


def two_stage_tns(x: pd.DataFrame, train: np.ndarray, test: np.ndarray, y: np.ndarray,
                  threshold: float, classifier: object, regressor: object) -> tuple[np.ndarray, np.ndarray]:
    positive = y[train] < -threshold
    probability = classify(x, train, test, positive, classifier)
    if not positive.any():
        return np.zeros(len(test)), probability
    magnitude = np.log1p(-y[train][positive])
    transformed = fitted_prediction(x, train[positive], test, magnitude, regressor)
    return -probability * innovus.inverse_target(transformed, "log1p"), probability


def save_scores(out: Path, name: str, rows: list[dict]) -> None:
    frame = pd.DataFrame(rows)
    frame.to_csv(out / f"{name}_folds.csv", index=False)
    keys = ["validation", "target", "model", "method", "subgroup"]
    summary = frame.groupby(keys, dropna=False).agg(
        mean_r2=("r2", "mean"), median_r2=("r2", "median"), mean_mae=("mae", "mean"),
        mean_rmse=("rmse", "mean"), fits=("mae", "count"), scorable_r2=("r2", "count"),
        scored_rows=("test_rows", "sum"), mean_auc=("auc", "mean"),
        mean_average_precision=("average_precision", "mean"),
    ).reset_index()
    summary.to_csv(out / f"{name}_summary.csv", index=False)


def score(rows: list[dict], split: dict, validation: str, target: str, model: str,
          method: str, actual: np.ndarray, predicted: np.ndarray, subgroup: str = "all",
          probability: np.ndarray | None = None, threshold: float = 0.0) -> None:
    metrics = innovus.regression_metrics(actual, predicted)
    occurrence = actual < -threshold
    auc, ap = np.nan, np.nan
    if probability is not None and np.unique(occurrence).size == 2:
        auc = roc_auc_score(occurrence, probability)
        ap = average_precision_score(occurrence, probability)
    rows.append({
        "validation": validation, "fold": split["fold"], "held_out_design": split["held_out_design"],
        "target": target, "model": model, "method": method, "subgroup": subgroup,
        "test_rows": len(actual), "test_target_unique_values": np.unique(actual).size,
        "auc": auc, "average_precision": ap, **metrics,
    })


def reference_groups(data: pd.DataFrame, path: Path) -> pd.Series:
    """Use map metadata where it identifies the fallback flag unambiguously."""
    labels = pd.Series("unknown_reference", index=data.index)
    refs = pd.read_csv(path)
    refs_by_design = {design: frame for design, frame in refs.groupby("design")}
    for index, row in data.iterrows():
        candidates = refs_by_design[row.design]
        count = candidates.generic_param_total_cell_count.eq(row.generic_param_total_cell_count)
        compatible = []
        for ref in candidates[count].itertuples():
            params = dict(item.split("=", 1) for item in ref.elaboration_key.split("|")[1:] if "=" in item)
            matches = True
            for name, value in params.items():
                flag = f"has_rtl_param_{name.lower()}"
                column = f"rtl_param_{name.lower()}"
                if flag in row and (row[flag] != 1 or not np.isclose(row[column], float(value))):
                    matches = False
                    break
            if matches:
                compatible.append(ref.reference_fallback_used)
        if len(set(compatible)) == 1:
            labels.at[index] = "fallback_reference" if compatible[0] == 1 else "matched_reference"
    return labels


def genus_models(data: pd.DataFrame, reference: Path, out: Path, task: str,
                 threshold: float, selected: str | None) -> None:
    reference_ids = genus.load_reference_experiments(reference, data, "design", "experiment_id")
    is_reference = [str(row.experiment_id).strip() in reference_ids[str(row.design).strip()]
                    for row in data.itertuples()]
    data = data.loc[~np.asarray(is_reference)].reset_index(drop=True)
    print(f"Genus usable after reference exclusion: {len(data)} rows, {data.design.nunique()} designs.", flush=True)
    rows: list[dict] = []
    saved_predictions = []
    if task == "genus-ratios":
        groups = reference_groups(data, reference).to_numpy()
        optional, _ = genus.optional_models()
        factories = genus.model_factories(optional)
        targets = [name for name in RATIOS if name != "area_um2"] if selected is None else [selected]
    else:
        targets = ["tns_ns"]
        pairs = violation.model_pairs(2)
    for target in targets:
        features, _ = genus.safe_features(data, target)
        x = data[features]
        y = data[target].to_numpy(dtype=float)
        if not np.isfinite(y).all():
            raise ValueError(f"Missing or nonfinite target values in {target}.")
        if task == "genus-ratios":
            baseline_transform, denominator, direct, winner = RATIOS[target]
            models = list(dict.fromkeys(["ExtraTrees_300", winner]))
            ref = data[denominator].to_numpy(dtype=float)
            if np.any((y <= 0) | (ref <= 0) | ~np.isfinite(ref)):
                raise ValueError(f"{target} and {denominator} must be finite and positive.")
        else:
            models = ["ExtraTrees_300", "CatBoost"]
        for validation in ("design_groupcv", "lodo"):
            for split in innovus.outer_splits(data, validation):
                tr, te = split["train"], split["test"]
                predictions: list[tuple[str, str, np.ndarray, np.ndarray | None]] = []
                if task == "genus-ratios":
                    method = "direct_reference" if direct else "train_median_per_reference"
                    estimate = (data[direct].to_numpy(dtype=float)[te] if direct
                                else np.median(y[tr] / ref[tr]) * ref[te])
                    predictions.append(("reference", method, estimate, None))
                for model in models:
                    if task == "genus-ratios":
                        regressor, scale = factories[model]
                        for transform in (baseline_transform, "log_ratio"):
                            values, epsilon = genus.prepare_target(pd.Series(y[tr]), transform, pd.Series(ref[tr]))
                            fit = fitted_prediction(x, tr, te, values.to_numpy(), regressor, scale)
                            pred = genus.inverse_target(fit, transform, epsilon, ref[te])
                            predictions.append((model, transform, pred, None))
                    else:
                        classifier, _, regressor, scale = pairs[model]
                        fit = fitted_prediction(x, tr, te, innovus.transform_target(y[tr], "signed_log1p"), regressor, scale)
                        direct_tns = np.minimum(0, innovus.inverse_target(fit, "signed_log1p"))
                        staged, prob = two_stage_tns(x, tr, te, y, threshold, classifier, regressor)
                        predictions += [(model, "signed_log1p", direct_tns, None),
                                        (model, f"two_stage_cutoff_{threshold:g}_ns", staged, prob)]
                for model, method, pred, prob in predictions:
                    score(rows, split, validation, target, model, method, y[te], pred,
                          probability=prob, threshold=threshold)
                    if task == "genus-ratios":
                        for group in sorted(set(groups[te])):
                            mask = groups[te] == group
                            score(rows, split, validation, target, model, method, y[te][mask], pred[mask], group)
                    else:
                        for idx, value, probability in zip(te, pred, prob if prob is not None else np.full(len(te), np.nan)):
                            saved_predictions.append({
                                "validation": validation, "fold": split["fold"], "model": model, "method": method,
                                "design": data.design.iloc[idx], "experiment_id": data.experiment_id.iloc[idx],
                                "actual_tns_ns": y[idx], "predicted_tns_ns": value, "probability": probability,
                            })
                print(f"{target} | {validation} fold {split['fold']} | {split['held_out_design']}", flush=True)
        save_scores(out, task, rows)
        if saved_predictions:
            pd.DataFrame(saved_predictions).to_csv(out / f"{task}_predictions.csv", index=False)


def innovus_timing(data: pd.DataFrame, out: Path, threshold: float) -> None:
    x = data[innovus.BASE_NUMERIC_FEATURES]
    wns = data.setup_wns_ns.to_numpy(dtype=float)
    genus_wns = data.wns_ns.to_numpy(dtype=float)
    tns = data.setup_tns_ns.to_numpy(dtype=float)
    rows: list[dict] = []
    predictions = []
    for validation in ("groupcv", "design_groupcv", "lodo"):
        for split in innovus.outer_splits(data, validation):
            tr, te = split["train"], split["test"]
            for model in ("ExtraTrees", "CatBoost"):
                reg = innovus.make_estimator("regression", model, 42, 2)
                clf = innovus.make_estimator("classification", model, 42, 2)
                raw_wns = fitted_prediction(x, tr, te, wns[tr], reg)
                shift_wns = genus_wns[te] + fitted_prediction(x, tr, te, (wns - genus_wns)[tr], reg)
                signed = fitted_prediction(x, tr, te, innovus.transform_target(tns[tr], "signed_log1p"), reg)
                raw_tns = np.minimum(0, innovus.inverse_target(signed, "signed_log1p"))
                staged, prob = two_stage_tns(x, tr, te, tns, threshold, clf, reg)
                comparisons = [
                    ("setup_wns_ns", "direct", wns, raw_wns, None),
                    ("setup_wns_ns", "genus_shift", wns, shift_wns, None),
                    ("setup_tns_ns", "signed_log1p", tns, raw_tns, None),
                    ("setup_tns_ns", f"two_stage_cutoff_{threshold:g}_ns", tns, staged, prob),
                ]
                for target, method, actual, pred, probability in comparisons:
                    score(rows, split, validation, target, model, method, actual[te], pred,
                          probability=probability, threshold=threshold)
                    pred_rows = data.iloc[te][["design", "experiment_id", "run_id"]].copy()
                    predictions.append(pred_rows.assign(validation=validation, fold=split["fold"], model=model,
                                       method=method, target=target, actual=actual[te], predicted=pred,
                                       probability=probability if probability is not None else np.nan))
            print(f"Innovus timing | {validation} fold {split['fold']} | {split['held_out_design']}", flush=True)
    save_scores(out, "innovus-timing", rows)
    pd.concat(predictions, ignore_index=True).to_csv(out / "innovus-timing_predictions.csv", index=False)


def innovus_baseline(data: pd.DataFrame, out: Path) -> None:
    measured = ["setup_wns_ns", "wirelength_um", "power_total_raw", "drc_violations"]
    key = ["design", "experiment_id"]
    anchors = data.loc[data.config_id.eq("A_baseline"), key + measured]
    audit.require_unique(anchors, key, "A_baseline rows")
    data = data.merge(anchors.rename(columns={name: "baseline_" + name for name in measured}),
                      on=key, how="left", validate="many_to_one")
    anchor_cols = ["baseline_" + target for target in measured]
    if data[anchor_cols].isna().any().any():
        raise ValueError("Every experiment needs one measured A_baseline row.")
    data = data.loc[~data.config_id.eq("A_baseline")].reset_index(drop=True)
    x = data[innovus.BASE_NUMERIC_FEATURES + anchor_cols]
    if (data[["wirelength_um", "power_total_raw", "baseline_wirelength_um", "baseline_power_total_raw"]] <= 0).any().any():
        raise ValueError("Positive power and wirelength are required for this log-ratio comparison.")
    rows = []
    picks = []
    predictions = []
    for validation in ("groupcv", "lodo"):
        for split in innovus.outer_splits(data, validation):
            tr, te = split["train"], split["test"]
            test = data.iloc[te][key + ["config_id"] + measured + anchor_cols].copy()
            for target in measured[:3]:
                y = data[target].to_numpy(dtype=float)
                ref = data["baseline_" + target].to_numpy(dtype=float)
                delta = y - ref if target == "setup_wns_ns" else np.log(y / ref)
                reg = innovus.make_estimator("regression", "ExtraTrees", 42, 2)
                change = fitted_prediction(x, tr, te, delta[tr], reg)
                pred = ref[te] + change if target == "setup_wns_ns" else ref[te] * np.exp(change)
                score(rows, split, validation, target, "ExtraTrees", "baseline_assisted", y[te], pred)
                score(rows, split, validation, target, "reference", "repeat_baseline", y[te], ref[te])
                test["pred_" + target] = pred
            clf = innovus.make_estimator("classification", "ExtraTrees", 42, 2)
            test["pred_drc_probability"] = classify(x, tr, te, data.drc_violations.to_numpy()[tr] > 0, clf)
            test["actual_feasible"] = (test.setup_wns_ns >= 0) & test.drc_violations.eq(0)
            test["pred_feasible"] = (test.pred_setup_wns_ns >= 0) & (test.pred_drc_probability < 0.5)
            predictions.append(test.assign(validation=validation, fold=split["fold"]))
            for (_, exp_id), candidates in test.groupby(key):
                anchor = {target: candidates["baseline_" + target].iloc[0] for target in measured}
                anchor_ok = anchor["setup_wns_ns"] >= 0 and anchor["drc_violations"] == 0
                eligible = candidates[candidates.pred_feasible]
                for target in measured[:3]:
                    maximize = target == "setup_wns_ns"
                    feasible_actual = candidates.loc[candidates.actual_feasible, target].tolist()
                    if anchor_ok:
                        feasible_actual.append(anchor[target])
                    optimum = (max(feasible_actual) if maximize else min(feasible_actual)) if feasible_actual else np.nan
                    candidate = eligible.sort_values("pred_" + target, ascending=not maximize).head(1)
                    use_anchor = candidate.empty
                    if anchor_ok and not use_anchor:
                        predicted = candidate["pred_" + target].iloc[0]
                        use_anchor = anchor[target] >= predicted if maximize else anchor[target] <= predicted
                    value = anchor[target] if use_anchor else candidate[target].iloc[0]
                    feasible = anchor_ok if use_anchor else bool(candidate.actual_feasible.iloc[0])
                    rank = (spearmanr(candidates[target], candidates["pred_" + target]).statistic
                            if candidates[target].nunique() > 1 and candidates["pred_" + target].nunique() > 1 else np.nan)
                    for name, chosen, observed, ok in [
                        ("model", "A_baseline" if use_anchor else candidate.config_id.iloc[0], value, feasible),
                        ("always_baseline", "A_baseline", anchor[target], anchor_ok),
                    ]:
                        regret = ((optimum - observed) if maximize else (observed - optimum)) if ok else np.nan
                        picks.append({
                            "validation": validation, "fold": split["fold"], "design": candidates.design.iloc[0],
                            "experiment_id": exp_id, "target": target, "method": name, "chosen_config": chosen,
                            "actual_feasible": ok, "feasible_option_exists": bool(feasible_actual),
                            "observed": observed, "best_feasible_value": optimum, "regret_in_target_units": regret,
                            "sibling_spearman": rank if name == "model" else np.nan,
                        })
            print(f"Innovus baseline | {validation} fold {split['fold']} | {split['held_out_design']}", flush=True)
    save_scores(out, "innovus-baseline", rows)
    pd.concat(predictions, ignore_index=True).to_csv(out / "innovus-baseline_predictions.csv", index=False)
    replay = pd.DataFrame(picks)
    replay.to_csv(out / "innovus-baseline_replay.csv", index=False)
    summary = replay.groupby(["validation", "target", "method"]).agg(
        experiments=("experiment_id", "size"), feasible_rate=("actual_feasible", "mean"),
        mean_feasible_regret=("regret_in_target_units", "mean"), mean_sibling_spearman=("sibling_spearman", "mean"),
    ).reset_index()
    feasible_options = replay[replay.feasible_option_exists].groupby(["validation", "target", "method"]).agg(
        experiments_with_feasible_option=("experiment_id", "size"),
        feasible_rate_when_option_exists=("actual_feasible", "mean"),
    ).reset_index()
    summary = summary.merge(feasible_options, on=["validation", "target", "method"], how="left")
    summary.to_csv(out / "innovus-baseline_replay_summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["genus-tns", "genus-ratios", "innovus-timing", "innovus-baseline"])
    parser.add_argument("--data", type=Path)
    parser.add_argument("--reference", type=Path, default=audit.FEATURES / "reference_experiments_per_elaboration.csv")
    parser.add_argument("--output", type=Path, default=audit.OUTPUT)
    parser.add_argument("--tns-threshold-ns", type=float, default=0.0)
    parser.add_argument("--target", choices=list(RATIOS))
    args = parser.parse_args()
    if not np.isfinite(args.tns_threshold_ns) or args.tns_threshold_ns < 0:
        parser.error("--tns-threshold-ns must be finite and nonnegative.")
    if args.target and args.task != "genus-ratios":
        parser.error("--target is only available for genus-ratios.")
    if args.task.startswith("genus"):
        default = args.output / "genus_tns_corrected.csv" if args.task == "genus-tns" else audit.GENUS
        data = genus.load_data(args.data or default)
    else:
        data = innovus.engineer_model_inputs(innovus.select_row_set(pd.read_csv(args.data or audit.INNOVUS), "main"))
    out = args.output / (args.target or "all_ratios") if args.task == "genus-ratios" else args.output
    out.mkdir(parents=True, exist_ok=True)
    if args.task.startswith("genus"):
        genus_models(data, args.reference, out, args.task, args.tns_threshold_ns, args.target)
    elif args.task == "innovus-timing":
        innovus_timing(data, out, args.tns_threshold_ns)
    else:
        innovus_baseline(data, out)


if __name__ == "__main__":
    main()
