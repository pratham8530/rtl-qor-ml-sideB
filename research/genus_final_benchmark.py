"""Repaired Genus cohort benchmarks and targeted follow-up comparisons."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

import followup_audit as audit
import followup_models as models
import genus_ml_experiment as genus
import innovus_ml_experiment as innovus

ROOT = Path(__file__).resolve().parent
PREP = ROOT / "results_pre_new_data"
NEW = PREP / "genus_reconciled_training.csv"
OLD = ROOT / audit.OUTPUT / "genus_tns_corrected.csv"
NEW_REFS = PREP / "genus_reference_map_training.csv"
OLD_REFS = audit.FEATURES / "reference_experiments_per_elaboration.csv"
ROW_MAP = PREP / "genus_reference_row_manifest.csv"
KEY = ["design", "experiment_id"]
VALIDATIONS = ("design_groupcv", "lodo")
POWER = ("total_power_w", "internal_power_w", "switching_power_w", "leakage_power_w")
NEAR_ZERO_NS = 0.1
TAU = 0.5


@dataclass(frozen=True)
class Recipe:
    target: str
    model: str
    transform: str
    reference: str | None = None
    extra_input: str | None = None

    @property
    def method(self) -> str:
        return "__".join(part for part in (self.model, self.transform, self.reference, self.extra_input) if part)


TOTAL = Recipe("total_instances", "XGBoost", "log_ratio", "mapped_total_cell_instances")
COMB = Recipe("combinational_instances", "XGBoost", "log_ratio", "mapped_total_cell_instances")
SEQ = Recipe("sequential_instances", "XGBoost", "raw")
LEAKAGE = Recipe("leakage_power_w", "CatBoost", "log_ratio", "mapped_total_cell_area_um2")
TNS = Recipe("tns_ns", "CatBoost", "signed_log1p")
PATHS = Recipe("violating_paths", "ExtraTrees_300", "log1p")
POWER_RECIPES = (
    Recipe("total_power_w", "HistGradientBoosting", "log", extra_input="ref_total_power_w"),
    Recipe("internal_power_w", "RandomForest_300", "log", extra_input="ref_internal_power_w"),
    Recipe("switching_power_w", "XGBoost", "log_ratio", "ref_switching_power_w", "ref_switching_power_w"),
    LEAKAGE,
)
BENCHMARKS = {
    "wns": (Recipe("wns_ns", "XGBoost", "raw"), Recipe("wns_ns", "CatBoost", "raw")),
    "area": (Recipe("area_um2", "HistGradientBoosting", "log"),
             Recipe("area_um2", "HistGradientBoosting", "log_ratio", "mapped_total_cell_area_um2")),
    "cells": (TOTAL, COMB, SEQ, Recipe("sequential_instances", "DecisionTree", "raw")),
    "leakage": (LEAKAGE,),
    "runtime": (Recipe("genus_runtime_s", "ExtraTrees_300", "log_ratio", "mapped_total_cell_instances"),),
    "timing": (TNS, PATHS),
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_csv(data: pd.DataFrame, path: Path) -> None:
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    data.to_csv(temp, index=False)
    temp.replace(path)


def setup_output(out: Path, phase: str, dependencies: list[Path]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "checkpoints").mkdir(exist_ok=True)
    manifest = {
        "phase": phase,
        "version": 1,
        "inputs": {str(p.resolve()): sha(p) for p in [NEW, OLD, NEW_REFS, OLD_REFS, ROW_MAP, *dependencies]},
        "code": {name: sha(ROOT / name) for name in (
            "genus_final_benchmark.py", "genus_ml_experiment.py",
            "innovus_ml_experiment.py", "followup_models.py", "followup_audit.py",
        )},
        "runtime": {"python": platform.python_version(), **{
            package: version(package) for package in ("pandas", "numpy", "scipy", "scikit-learn", "catboost", "xgboost")
        }},
    }
    path = out / "manifest.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"Existing output uses different inputs or code. Choose a new --output folder: {out}")
    else:
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def reference_set(path: Path, data: pd.DataFrame) -> set[tuple[str, str]]:
    ids = genus.load_reference_experiments(path, data, *KEY)
    return {(design, str(exp)) for design, group in ids.items() for exp in group}


def read_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, set, set]:
    old = pd.read_csv(OLD, dtype={"experiment_id": str})
    new = pd.read_csv(NEW, dtype={"experiment_id": str})
    links = pd.read_csv(ROW_MAP, dtype={"experiment_id": str, "reference_experiment_id": str})
    ref_map = pd.read_csv(NEW_REFS, dtype={"reference_experiment_id": str})
    for frame, name in [(old, "historical"), (new, "repaired"), (links, "reference row manifest")]:
        audit.require_unique(frame, KEY, name)
    for frame in (old, new):
        frame.sort_values(KEY, inplace=True, ignore_index=True)
    if not old[KEY].equals(new[KEY]) or len(links) != len(new):
        raise ValueError("The historical and repaired datasets must contain the same archived runs.")
    columns = ["design", "elaboration_key", "reference_experiment_id", "reference_fallback_used"]
    confirmed = links.merge(ref_map[columns], on=columns, how="left", validate="many_to_one", indicator=True)
    if not confirmed["_merge"].eq("both").all():
        raise ValueError("The row manifest and repaired reference map disagree.")
    targets = sorted({recipe.target for group in BENCHMARKS.values() for recipe in group} | set(POWER) | {"wns_ps"})
    pd.testing.assert_frame_equal(old[targets], new[targets], check_dtype=False)
    if not np.allclose(new.wns_ns * 1000, new.wns_ps, atol=1e-8, rtol=0):
        raise ValueError("WNS in ns and ps differs beyond unit conversion.")
    return old, new, links, reference_set(OLD_REFS, old), reference_set(NEW_REFS, new)


def cohort(data: pd.DataFrame, links: pd.DataFrame, exclusions: set) -> tuple[pd.DataFrame, pd.DataFrame]:
    attached = data[KEY].merge(links, on=KEY, how="left", validate="one_to_one")
    if attached.elaboration_key.isna().any():
        raise ValueError("Some selected data rows have no reference manifest entry.")
    chosen = np.array([(ds, exp) not in exclusions for ds, exp in data[KEY].itertuples(index=False, name=None)])
    return data.loc[chosen].reset_index(drop=True), attached.loc[chosen].reset_index(drop=True)


def fit_recipe(data: pd.DataFrame, recipe: Recipe, factories: dict, tr: np.ndarray,
               te: np.ndarray) -> np.ndarray:
    columns, _ = genus.safe_features(data.drop(columns=[c for c in data if c.startswith("ref_")]), recipe.target)
    x = data[columns]
    if recipe.extra_input:
        x = x.assign(measured_reference_log_w=np.log(data[recipe.extra_input]))
    ref = data[recipe.reference] if recipe.reference else None
    y, epsilon = genus.prepare_target(data[recipe.target].iloc[tr], recipe.transform,
                                      ref.iloc[tr] if ref is not None else None)
    if not np.isfinite(y).all():
        raise ValueError(f"Nonfinite transformed target: {recipe.target}")
    estimator, scale = factories[recipe.model]
    pred = models.fitted_prediction(x, tr, te, y.to_numpy(), estimator, scale)
    pred = genus.inverse_target(pred, recipe.transform, epsilon, ref.iloc[te] if ref is not None else None)
    if recipe.target == "tns_ns":
        return np.minimum(pred, 0)
    if recipe.target.startswith("wns_"):
        return pred
    return np.maximum(pred, 0)


def prediction_rows(data: pd.DataFrame, links: pd.DataFrame, split: dict, validation: str,
                    cohort_name: str, version: str, target: str, method: str,
                    predictions: np.ndarray, probability: np.ndarray | None = None) -> pd.DataFrame:
    tr, te = split["train"], split["test"]
    actual = data[target].iloc[te].to_numpy()
    severe = np.zeros(len(te), dtype=bool)
    if target == "tns_ns":
        negatives = -data[target].iloc[tr].to_numpy()
        positive = negatives[negatives > 0]
        if len(positive):
            severe = actual <= -np.quantile(positive, 0.9)
    return links.iloc[te][KEY + ["elaboration_key", "reference_fallback_used"]].assign(
        validation=validation, fold=split["fold"], held_out_design=split["held_out_design"],
        cohort=cohort_name, version=version, target=target, method=method, actual=actual,
        predicted=predictions, severe=severe, violation_probability=probability if probability is not None else np.nan,
    )


def score_predictions(pred: pd.DataFrame, out: Path) -> None:
    group = ["cohort", "version", "target", "method", "validation", "fold", "held_out_design"]
    fold_scores = []
    ranking = []
    for key, g in pred.groupby(group, dropna=False):
        common = dict(zip(group, key))
        target = common["target"]
        subsets = {"all": g}
        for status, name in [(0, "matched_reference"), (1, "fallback_reference")]:
            subsets[name] = g[g.reference_fallback_used.eq(status)]
        if target == "tns_ns":
            subsets["severe_tns"] = g[g.severe]
        if target.startswith("wns_"):
            limit = NEAR_ZERO_NS * (1000 if target == "wns_ps" else 1)
            subsets["near_zero_wns"] = g[g.actual.abs().le(limit)]
        for subgroup, rows in subsets.items():
            if rows.empty:
                continue
            y, yhat = rows.actual.to_numpy(), rows.predicted.to_numpy()
            metrics = innovus.regression_metrics(y, yhat)
            extra = {"false_pass": np.nan, "failing_rows": np.nan, "auc": np.nan, "ap": np.nan}
            if target.startswith("wns_"):
                extra.update(false_pass=int(((y < 0) & (yhat >= 0)).sum()), failing_rows=int((y < 0).sum()))
            if target in {"tns_ns", "violating_paths"}:
                labels = y < 0 if target == "tns_ns" else y > 0
                s = rows.violation_probability
                if s.notna().all() and np.unique(labels).size == 2:
                    extra.update(auc=roc_auc_score(labels, s), ap=average_precision_score(labels, s))
            fold_scores.append(dict(common, subgroup=subgroup, rows=len(rows), **metrics, **extra,
                                    abs_error_sum=np.abs(y - yhat).sum(), signed_error_sum=(yhat - y).sum()))
        if target in POWER:
            for elab, rows in g.groupby("elaboration_key"):
                if len(rows) < 3 or rows.actual.nunique() < 2:
                    continue
                rho = spearmanr(rows.actual, rows.predicted).statistic if rows.predicted.nunique() > 1 else np.nan
                regret = rows.loc[rows.predicted.eq(rows.predicted.min()), "actual"].mean() - rows.actual.min()
                ranking.append(dict(common, elaboration_key=elab, rows=len(rows), spearman=rho, regret_w=regret))
    frame = pd.DataFrame(fold_scores)
    atomic_csv(frame, out / "fold_scores.csv")
    summary = frame.groupby(group[:5] + ["subgroup"], dropna=False).agg(
        folds=("mae", "count"), scored_rows=("rows", "sum"), r2_scorable_folds=("r2", "count"),
        mean_r2=("r2", "mean"), median_r2=("r2", "median"), mean_mae=("mae", "mean"),
        mean_rmse=("rmse", "mean"), mean_auc=("auc", "mean"), mean_ap=("ap", "mean"),
        abs_error_sum=("abs_error_sum", "sum"), signed_error_sum=("signed_error_sum", "sum"),
        false_passes=("false_pass", lambda values: values.sum(min_count=1)),
        failing_rows=("failing_rows", lambda values: values.sum(min_count=1)),
    ).reset_index()
    summary["row_weighted_mae"] = summary.pop("abs_error_sum") / summary.scored_rows
    summary["mean_signed_error"] = summary.pop("signed_error_sum") / summary.scored_rows
    atomic_csv(summary, out / "summary.csv")
    paired = summary.loc[summary.cohort.eq("paired")]
    if not paired.empty:
        columns = ["target", "method", "validation", "subgroup"]
        scores = ["mean_r2", "median_r2", "mean_mae", "row_weighted_mae"]
        delta = paired.loc[paired.version.eq("historical"), columns + scores].merge(
            paired.loc[paired.version.eq("repaired"), columns + scores],
            on=columns, suffixes=("_historical", "_repaired"), validate="one_to_one",
        )
        for metric in scores:
            delta[metric + "_change"] = delta[metric + "_repaired"] - delta[metric + "_historical"]
        atomic_csv(delta, out / "paired_deltas.csv")
    if ranking:
        ranked = pd.DataFrame(ranking)
        atomic_csv(ranked, out / "rank_folds.csv")
        atomic_csv(ranked.groupby(group[:5]).agg(
            groups=("rows", "size"), rank_scorable=("spearman", "count"),
            mean_spearman=("spearman", "mean"), mean_regret_w=("regret_w", "mean"),
        ).reset_index(), out / "rank_summary.csv")


def save_result(predictions: list[pd.DataFrame], out: Path) -> None:
    frame = pd.concat(predictions, ignore_index=True)
    if frame.predicted.isna().any() or not np.isfinite(frame.predicted).all():
        raise ValueError("At least one prediction is nonfinite.")
    audit.require_unique(frame, ["cohort", "version", "target", "method", "validation", *KEY], "Benchmark predictions")
    score_predictions(frame, out)
    atomic_csv(frame, out / "predictions.csv")


def run_folds(out: Path, sets: list[tuple], compute, reuse_paired_as_full: bool = False) -> None:
    jobs = [(cohort_name, version, data, links, validation, split)
            for cohort_name, version, data, links in sets
            for validation in VALIDATIONS for split in innovus.outer_splits(data, validation)]
    completed = []
    for index, (cohort_name, version, data, links, validation, split) in enumerate(jobs, 1):
        file = out / "checkpoints" / f"{cohort_name}_{version}_{validation}_{split['fold']:02d}.csv"
        if file.exists():
            result = pd.read_csv(file, dtype={"experiment_id": str})
            status = "resumed"
        else:
            held = split["held_out_design"]
            print(f"[{index}/{len(jobs)}] {cohort_name} / {version} / {validation} fold {split['fold']} | {held}",
                  flush=True)
            result = pd.concat(compute(data, links, split, validation, cohort_name, version), ignore_index=True)
            if not np.isfinite(result.predicted).all():
                raise ValueError("A fold produced nonfinite predictions.")
            atomic_csv(result, file)
            status = "saved"
        completed.append(result)
        print(f"[{index}/{len(jobs)}] {status} | {file.name}", flush=True)
    if reuse_paired_as_full:
        same_rows = [frame.assign(cohort="full") for frame in completed
                     if frame.cohort.iloc[0] == "paired" and frame.version.iloc[0] == "repaired"]
        completed.extend(same_rows)
    save_result(completed, out)


def run_benchmark(phase: str, out: Path, old: pd.DataFrame, new: pd.DataFrame, links: pd.DataFrame,
                  old_refs: set, new_refs: set, factories: dict) -> None:
    common_old, common_links = cohort(old, links, old_refs | new_refs)
    common_new, _ = cohort(new, links, old_refs | new_refs)
    final, final_links = cohort(new, links, new_refs)
    same_rows = common_new[KEY].equals(final[KEY])
    sets = [("paired", "historical", common_old, common_links),
            ("paired", "repaired", common_new, common_links)]
    if same_rows:
        print("Paired and full repaired rows are identical. Reusing the repaired fits.", flush=True)
    else:
        sets.append(("full", "repaired", final, final_links))

    def compute(data, metadata, split, validation, name, version):
        rows = []
        tr, te = split["train"], split["test"]
        for recipe in BENCHMARKS[phase]:
            print(f"  Fit {recipe.target} | {recipe.method}", flush=True)
            pred = fit_recipe(data, recipe, factories, tr, te)
            rows.append(prediction_rows(data, metadata, split, validation, name, version,
                                        recipe.target, recipe.method, pred))
            if recipe.target == "wns_ns":
                rows.append(prediction_rows(data, metadata, split, validation, name, version,
                                            "wns_ps", recipe.method, 1000 * pred))
        if phase == "cells":
            for recipe, col in [(TOTAL, "mapped_total_cell_instances"), (SEQ, "mapped_sequential_cell_instances"),
                                (COMB, "mapped_combinational_cell_instances")]:
                rows.append(prediction_rows(data, metadata, split, validation, name, version,
                                            recipe.target, "direct_mapped_reference", data[col].iloc[te].to_numpy()))
        return rows
    run_folds(out, sets, compute, reuse_paired_as_full=same_rows)


def checked_saved_predictions(saved: pd.DataFrame, data: pd.DataFrame, recipe: Recipe,
                              split: dict, validation: str) -> np.ndarray:
    """Align a saved full-repaired prediction to the exact held-out rows."""
    rows = saved.loc[saved.cohort.eq("full") & saved.version.eq("repaired") & saved.validation.eq(validation)
                     & saved.fold.eq(split["fold"]) & saved.target.eq(recipe.target) & saved.method.eq(recipe.method)]
    ordered = data.iloc[split["test"]][KEY + [recipe.target]].merge(
        rows[KEY + ["actual", "predicted"]], on=KEY, how="left", validate="one_to_one",
    )
    if len(rows) != len(ordered) or ordered.predicted.isna().any() or not np.allclose(
        ordered.actual, ordered[recipe.target], rtol=1e-10, atol=1e-10
    ):
        raise ValueError(f"Saved {recipe.target} predictions disagree with {validation} fold {split['fold']}.")
    return ordered.predicted.to_numpy()


def cell_consistency(out: Path, data: pd.DataFrame, links: pd.DataFrame, saved: Path) -> None:
    prior = pd.read_csv(saved, dtype={"experiment_id": str})

    def compute(frame, metadata, split, validation, name, version):
        parts = [checked_saved_predictions(prior, frame, recipe, split, validation) for recipe in (TOTAL, SEQ, COMB)]
        rows = [prediction_rows(frame, metadata, split, validation, name, version,
                                TOTAL.target, "independent_total", parts[0])]
        for label, total in [("sum_of_components", parts[1] + parts[2]),
                             ("sum_of_rounded_components", np.rint(parts[1]) + np.rint(parts[2]))]:
            rows.append(prediction_rows(frame, metadata, split, validation, name, version, TOTAL.target, label, total))
        return rows
    run_folds(out, [("full", "repaired", data, links)], compute)


def shared_violation(out: Path, data: pd.DataFrame, links: pd.DataFrame, saved: Path, factories: dict) -> None:
    prior = pd.read_csv(saved, dtype={"experiment_id": str})
    labels = data.violating_paths.gt(0).to_numpy()
    if not np.array_equal(labels, data.tns_ns.lt(0).to_numpy()):
        raise ValueError("TNS and path-count violation labels disagree.")
    classifier = innovus.make_estimator("classification", "CatBoost", 42, 2)

    def compute(frame, metadata, split, validation, name, version):
        tr, te = split["train"], split["test"]
        features, _ = genus.safe_features(frame, TNS.target)
        p = models.classify(frame[features], tr, te, labels[tr], classifier)
        positive = tr[labels[tr]]
        rows = []
        for recipe, sign in [(TNS, -1), (PATHS, 1)]:
            baseline = checked_saved_predictions(prior, frame, recipe, split, validation)
            rows.append(prediction_rows(frame, metadata, split, validation, name, version,
                                        recipe.target, "direct_baseline", baseline))
            features, _ = genus.safe_features(frame, recipe.target)
            magnitude = np.zeros(len(te))
            if len(positive):
                estimator, scale = factories[recipe.model]
                y = np.log1p(np.abs(frame[recipe.target].iloc[positive].to_numpy()))
                fit = models.fitted_prediction(frame[features], positive, te, y, estimator, scale)
                magnitude = genus.inverse_target(fit, "log1p", 0.0)
            for label, pred in [("shared_expected_magnitude", p * magnitude),
                                ("shared_threshold_0.5", (p >= TAU) * magnitude)]:
                rows.append(prediction_rows(frame, metadata, split, validation, name, version,
                                            recipe.target, label, sign * pred, p))
        return rows
    run_folds(out, [("full", "repaired", data, links)], compute)


def power_consistency(out: Path, all_data: pd.DataFrame, data: pd.DataFrame, links: pd.DataFrame, factories: dict) -> None:
    matched = links.reference_fallback_used.eq(0)
    columns = ["design", "reference_experiment_id"]
    source = all_data[KEY + list(POWER)].rename(columns={
        "experiment_id": "reference_experiment_id", **{target: "ref_" + target for target in POWER},
    })
    joined = links.loc[matched, columns].merge(source, on=columns, how="left", validate="many_to_one")
    metadata = links.loc[matched].reset_index(drop=True)
    frame = pd.concat([data.loc[matched].reset_index(drop=True), joined[["ref_" + t for t in POWER]]], axis=1)
    if frame[list(POWER) + ["ref_" + t for t in POWER]].isna().any().any():
        raise ValueError("Measured power inputs or outcomes are missing.")
    if (frame[list(POWER) + ["ref_" + t for t in POWER]] <= 0).any().any():
        raise ValueError("Measured power must be positive for the tested transforms.")

    def compute(d, meta, split, validation, name, version):
        tr, te = split["train"], split["test"]
        preds = [fit_recipe(d, recipe, factories, tr, te) for recipe in POWER_RECIPES]
        rows = [prediction_rows(d, meta, split, validation, name, version, recipe.target, recipe.method, pred)
                for recipe, pred in zip(POWER_RECIPES, preds)]
        summed = preds[1] + preds[2] + preds[3]
        rows.append(prediction_rows(d, meta, split, validation, name, version, POWER[0], "sum_of_components", summed))
        rows.append(prediction_rows(d, meta, split, validation, name, version, POWER[0], "repeat_measured_reference",
                                    d.ref_total_power_w.iloc[te].to_numpy()))
        return rows
    run_folds(out, [("matched", "repaired", frame, metadata)], compute)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=[*BENCHMARKS, "cell-consistency", "shared-violation", "power-consistency"])
    parser.add_argument("--output", type=Path, default=PREP / "final_benchmarks", help="Root for all phase folders.")
    args = parser.parse_args()
    old, new, links, old_refs, new_refs = read_inputs()
    phase = args.phase
    out = args.output / phase
    dependency = {"cell-consistency": "cells", "shared-violation": "timing"}.get(phase)
    saved = args.output / dependency / "predictions.csv" if dependency else None
    if saved is not None and not saved.is_file():
        parser.error(f"Complete {dependency} first. Expected {saved}")
    setup_output(out, phase, [saved] if saved else [])
    final, final_links = cohort(new, links, new_refs)
    print(f"{phase}: {len(final)} repaired non-reference rows across {final.design.nunique()} designs.", flush=True)
    if phase == "cell-consistency":
        cell_consistency(out, final, final_links, saved)
    else:
        optional, _ = genus.optional_models()
        factories = genus.model_factories(optional)
        if phase == "shared-violation":
            shared_violation(out, final, final_links, saved, factories)
        elif phase == "power-consistency":
            power_consistency(out, new, final, final_links, factories)
        else:
            run_benchmark(phase, out, old, new, links, old_refs, new_refs, factories)
    print(f"Finished. Results: {out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
