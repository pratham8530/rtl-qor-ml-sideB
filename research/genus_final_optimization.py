"""Run the final targeted Genus comparisons on the saved evaluation splits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import followup_models as models
import genus_final_benchmark as bench
import genus_ml_experiment as genus

BASELINES = bench.PREP / "final_benchmarks"
OUTPUT = bench.PREP / "final_optimization"
SOURCES = {
    "wns-reference": ("wns",),
    "tns-decomposition": ("timing", "shared-violation"),
    "internal-power": ("power-consistency",),
    "combinational-ratio": ("cells",),
}
WNS = bench.Recipe("wns_ns", "CatBoost", "raw")
INTERNAL = "internal_power_w"


def read_baselines(phase: str) -> tuple[dict[str, pd.DataFrame], list[Path]]:
    frames, files = {}, []
    for name in SOURCES[phase]:
        directory = BASELINES / name
        manifest_path, prediction_path = directory / "manifest.json", directory / "predictions.csv"
        if not manifest_path.is_file() or not prediction_path.is_file():
            raise FileNotFoundError(f"Complete the {name} benchmark first. Expected {prediction_path}.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["phase"] != name:
            raise ValueError(f"Unexpected phase in {manifest_path}")
        for path in (bench.NEW, bench.NEW_REFS, bench.ROW_MAP):
            if manifest["inputs"].get(str(path.resolve())) != bench.sha(path):
                raise ValueError(f"Saved {name} predictions use a different {path.name}.")
        frames[name] = pd.read_csv(prediction_path, dtype={"experiment_id": str})
        files.extend([manifest_path, prediction_path])
    return frames, files


def aligned_saved(saved: pd.DataFrame, data: pd.DataFrame, split: dict, validation: str,
                  cohort: str, target: str, method: str) -> pd.DataFrame:
    rows = saved.loc[saved.cohort.eq(cohort) & saved.version.eq("repaired") & saved.validation.eq(validation)
                    & saved.fold.eq(split["fold"]) & saved.target.eq(target) & saved.method.eq(method)]
    preds = data.iloc[split["test"]][bench.KEY + [target]].merge(
        rows[bench.KEY + ["actual", "predicted", "violation_probability"]], on=bench.KEY,
        how="left", sort=False, validate="one_to_one",
    )
    if len(preds) != len(rows) or preds.predicted.isna().any() or not np.allclose(
        preds.actual, preds[target], rtol=1e-10, atol=1e-10,
    ):
        raise ValueError(f"Saved {target} / {method} predictions differ from fold {split['fold']} ({validation}).")
    return preds


def measured_references(data: pd.DataFrame, metadata: pd.DataFrame, source: pd.DataFrame,
                        targets: tuple[str, ...]) -> pd.DataFrame:
    lookup = source[bench.KEY + list(targets)].rename(columns={
        "experiment_id": "reference_experiment_id", **{t: f"ref_{t}" for t in targets},
    })
    joined = metadata[bench.KEY + ["reference_experiment_id"]].merge(
        lookup, on=["design", "reference_experiment_id"], how="left", sort=False, validate="many_to_one",
    )
    columns = [f"ref_{t}" for t in targets]
    if not joined[bench.KEY].equals(data[bench.KEY]) or not np.isfinite(joined[columns]).all().all():
        raise ValueError("Reference values are missing or reference keys are out of order.")
    if joined.experiment_id.eq(joined.reference_experiment_id).any():
        raise ValueError("A scored row would supply its own measured reference.")
    return pd.concat([data, joined[columns]], axis=1)


def compare_wns(out: Path, data: pd.DataFrame, links: pd.DataFrame, saved: pd.DataFrame, factories: dict) -> None:
    features, _ = genus.safe_features(data.drop(columns="ref_wns_ns"), WNS.target)
    x = data[features].assign(measured_reference_wns_ns=data.ref_wns_ns)
    target = data.wns_ns.to_numpy()
    reference = data.ref_wns_ns.to_numpy()
    estimator, scale = factories[WNS.model]

    def compute(frame, meta, split, validation, name, version):
        tr, te = split["train"], split["test"]
        direct = aligned_saved(saved, frame, split, validation, name, WNS.target, WNS.method).predicted.to_numpy()
        extra = models.fitted_prediction(x, tr, te, target[tr], estimator, scale)
        residual = models.fitted_prediction(x, tr, te, (target - reference)[tr], estimator, scale)
        options = [
            ("direct_saved_catboost", direct), ("repeat_reference_wns", reference[te]),
            ("direct_with_reference_input", extra), ("change_from_reference", reference[te] + residual),
        ]
        return [
            bench.prediction_rows(frame, meta, split, validation, name, version, t, method, pred * factor)
            for method, pred in options for t, factor in (("wns_ns", 1), ("wns_ps", 1000))
        ]
    bench.run_folds(out, [("full", "repaired", data, links)], compute)


def compare_tns(out: Path, data: pd.DataFrame, links: pd.DataFrame,
                direct: pd.DataFrame, shared: pd.DataFrame, factories: dict) -> None:
    paths = data.violating_paths.to_numpy(dtype=float)
    tns = data.tns_ns.to_numpy(dtype=float)
    positive = paths > 0
    if not np.array_equal(positive, tns < 0):
        raise ValueError("TNS and violating path labels disagree.")
    features, _ = genus.safe_features(data, bench.TNS.target)
    x = data[features]
    estimator, scale = factories[bench.TNS.model]

    def compute(frame, meta, split, validation, name, version):
        tr, te = split["train"], split["test"]
        failures = tr[positive[tr]]
        if not len(failures):
            raise ValueError("No failing rows available to fit slack magnitude.")
        # Actual counts are used only to define the training response. The
        # held-out TNS prediction uses the saved out-of-fold predicted count.
        y = np.log1p(-tns[failures] / paths[failures])
        fit = models.fitted_prediction(x, failures, te, y, estimator, scale)
        severity = genus.inverse_target(fit, "log1p", 0)
        rows = []
        for recipe in (bench.TNS, bench.PATHS):
            baseline = aligned_saved(direct, frame, split, validation, name, recipe.target, recipe.method)
            rows.append(bench.prediction_rows(frame, meta, split, validation, name, version, recipe.target,
                                              "direct_baseline", baseline.predicted.to_numpy()))
        for method in ("shared_expected_magnitude", "shared_threshold_0.5"):
            path = aligned_saved(shared, frame, split, validation, name, bench.PATHS.target, method)
            old_tns = aligned_saved(shared, frame, split, validation, name, bench.TNS.target, method)
            p = path.violation_probability.to_numpy()
            if not np.isfinite(p).all():
                raise ValueError("Saved shared detector probabilities are missing.")
            count = np.maximum(0, path.predicted.to_numpy())
            rows.append(bench.prediction_rows(frame, meta, split, validation, name, version,
                                              bench.PATHS.target, method, count, p))
            rows.append(bench.prediction_rows(frame, meta, split, validation, name, version,
                                              bench.TNS.target, method, old_tns.predicted.to_numpy(), p))
            rows.append(bench.prediction_rows(frame, meta, split, validation, name, version,
                                              bench.TNS.target, method + "__count_times_mean_slack",
                                              -count * severity, p))
        return rows
    bench.run_folds(out, [("full", "repaired", data, links)], compute)


def compare_internal(out: Path, data: pd.DataFrame, links: pd.DataFrame, saved: pd.DataFrame, factories: dict) -> None:
    recipes = [
        bench.Recipe(INTERNAL, "RandomForest_300", "log_ratio", "ref_internal_power_w", "ref_internal_power_w"),
        bench.Recipe(INTERNAL, "CatBoost", "log_ratio", "ref_internal_power_w", "ref_internal_power_w"),
    ]
    if not data.ref_internal_power_w.gt(0).all() or not data[INTERNAL].gt(0).all():
        raise ValueError("Internal power and its measured reference must be positive.")

    def compute(frame, meta, split, validation, name, version):
        tr, te = split["train"], split["test"]
        candidates = {r.target: aligned_saved(saved, frame, split, validation, name, r.target, r.method).predicted.to_numpy()
                      for r in bench.POWER_RECIPES}
        residual = np.maximum(0, candidates["total_power_w"] - candidates["switching_power_w"]
                              - candidates["leakage_power_w"])
        options = [
            ("saved_random_forest_reference_input", candidates[INTERNAL]),
            ("repeat_measured_internal_power", frame.ref_internal_power_w.iloc[te].to_numpy()),
            ("predicted_total_minus_predicted_switching_and_leakage", residual),
        ]
        options += [(r.method, bench.fit_recipe(frame, r, factories, tr, te)) for r in recipes]
        return [bench.prediction_rows(frame, meta, split, validation, name, version, INTERNAL, method, pred)
                for method, pred in options]
    bench.run_folds(out, [("matched", "repaired", data, links)], compute)


def compare_comb(out: Path, data: pd.DataFrame, links: pd.DataFrame, saved: pd.DataFrame, factories: dict) -> None:
    ratio = bench.Recipe(bench.COMB.target, bench.COMB.model, "log_ratio", "mapped_combinational_cell_instances")

    def compute(frame, meta, split, validation, name, version):
        tr, te = split["train"], split["test"]
        baseline = aligned_saved(saved, frame, split, validation, name, bench.COMB.target,
                                 bench.COMB.method).predicted.to_numpy()
        pred = bench.fit_recipe(frame, ratio, factories, tr, te)
        return [
            bench.prediction_rows(frame, meta, split, validation, name, version, bench.COMB.target, method, value)
            for method, value in ((bench.COMB.method, baseline), (ratio.method, pred))
        ]
    bench.run_folds(out, [("full", "repaired", data, links)], compute)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=list(SOURCES))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    phase = args.phase
    saved, parents = read_baselines(phase)
    _, new, links, _, exclusions = bench.read_inputs()
    data, metadata = bench.cohort(new, links, exclusions)
    out = args.output / phase
    bench.setup_output(out, phase, [Path(__file__).resolve(), *parents])
    optional, _ = genus.optional_models()
    factories = genus.model_factories(optional)
    if phase == "internal-power":
        eligible = metadata.reference_fallback_used.eq(0)
        data = data.loc[eligible].reset_index(drop=True)
        metadata = metadata.loc[eligible].reset_index(drop=True)
        data = measured_references(data, metadata, new, (INTERNAL,))
    elif phase == "wns-reference":
        data = measured_references(data, metadata, new, (WNS.target,))
    print(f"{phase}: {len(data)} eligible rows, {data.design.nunique()} designs.", flush=True)
    if phase == "wns-reference":
        compare_wns(out, data, metadata, saved["wns"], factories)
    elif phase == "tns-decomposition":
        compare_tns(out, data, metadata, saved["timing"], saved["shared-violation"], factories)
    elif phase == "internal-power":
        compare_internal(out, data, metadata, saved["power-consistency"], factories)
    else:
        compare_comb(out, data, metadata, saved["cells"], factories)
    print(f"Finished. Results: {out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
