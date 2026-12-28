"""Refit selected deployment recipes once and export a portable inference pack."""
import argparse
import json
import os
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "3")

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from threadpoolctl import threadpool_limits

import genus_final_benchmark as bench
import genus_final_optimization as opt
import genus_ml_experiment as genus
import innovus_existing_data_optimization as ix
import innovus_ml_experiment as innovus

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/cadence_model_pack"
G_INPUTS = ["library", "target_clock_ns", "clock_uncertainty_ns", "input_delay_ns",
            "output_delay_ns", "max_transition_ns", "max_fanout", "synth_generic_effort",
            "synth_map_effort", "synth_opt_effort", "has_clock_signal"]
MAPPED = ("mapped_total_cell_instances", "mapped_total_cell_area_um2",
          "mapped_sequential_cell_instances", "mapped_combinational_cell_instances")
DYNAMIC = ("total_power_w", "internal_power_w", "switching_power_w")
AREA_ACTIVITY = "activity_area_weighted_toggles_per_normalizer"
STATIC_ACTIVITY = "activity_static_fanout_weighted_toggles_per_normalizer"
DISTANCE = ["generic_param_total_cell_count", "generic_param_sequential_cell_count",
            "generic_param_logic_depth_estimate", "generic_param_input_port_bit_count",
            "generic_param_output_port_bit_count"]
PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "catboost", "xgboost", "threadpoolctl")


def records(frame):
    return json.loads(frame.to_json(orient="records", double_precision=15))


def training_genus():
    data = pd.read_csv(bench.NEW, dtype={"experiment_id": str}).sort_values(bench.KEY, ignore_index=True)
    links = pd.read_csv(bench.ROW_MAP, dtype={"experiment_id": str, "reference_experiment_id": str})
    eligible, metadata = bench.cohort(data, links, bench.reference_set(bench.NEW_REFS, data))
    full = opt.measured_references(eligible, metadata, data, ("wns_ns",))
    exact = metadata.reference_fallback_used.eq(0)
    matched = opt.measured_references(eligible.loc[exact].reset_index(drop=True),
                                      metadata.loc[exact].reset_index(drop=True), data, DYNAMIC)
    return data, full, matched


def g_bundle(rows, recipe, columns, factory, mode):
    x = rows[columns].copy()
    reference = rows[recipe.reference] if recipe.reference else None
    y = rows[recipe.target]
    if recipe.extra_input and mode != "shift":
        x[recipe.extra_input] = np.log(rows[recipe.extra_input])
    if mode == "shift":
        y = y - reference
        x[recipe.reference] = reference
        reference = None
    y, epsilon = genus.prepare_target(y, recipe.transform, reference)
    model, scaling = factory
    model = clone(model)
    keys = model.get_params(deep=False)
    for name, value in (("n_jobs", 3), ("thread_count", 2), ("allow_writing_files", False)):
        if name in keys or (name == "allow_writing_files" and recipe.model == "CatBoost"):
            model.set_params(**{name: value})
    pipe = genus.make_pipeline(x, list(x), model, scaling).fit(x, y)
    return dict(pipe=pipe, features=list(x), transform=recipe.transform, target=recipe.target,
                reference=recipe.reference, epsilon=epsilon, mode=mode, model=recipe.model,
                log_feature=recipe.extra_input if mode != "shift" else None, rows=len(rows))


def g_predict(bundle, rows):
    x = rows[bundle["features"]].copy()
    key = bundle["log_feature"]
    if key:
        if not x[key].gt(0).all():
            raise ValueError(f"{key} must be positive.")
        x[key] = np.log(x[key])
    ref = rows[bundle["reference"]] if bundle["reference"] else None
    prediction = genus.inverse_target(bundle["pipe"].predict(x), bundle["transform"], bundle["epsilon"],
                                      ref if bundle["mode"] != "shift" else None)
    if bundle["mode"] == "shift":
        prediction += ref.to_numpy()
    if bundle["target"] == "tns_ns":
        return np.minimum(prediction, 0)
    return prediction if bundle["target"] == "wns_ns" else np.maximum(prediction, 0)


def genus_models(out, validation, resume_wns):
    data, full, matched = training_genus()
    strict = G_INPUTS + [c for c in data if c.startswith(("rtl_param_", "has_rtl_param_", "generic_param_", "activity_"))
                         and c not in {AREA_ACTIVITY, STATIC_ACTIVITY}]
    assisted = strict + list(MAPPED) + [AREA_ACTIVITY] + [c for c in data if c.startswith("mapped_cells_")]
    assert np.isfinite(full[assisted].select_dtypes("number")).all().all()
    factories = genus.model_factories(genus.optional_models()[0])
    recipes = [
        bench.Recipe("wns_ns", "CatBoost", "raw", "ref_wns_ns"),
        bench.Recipe("area_um2", "HistGradientBoosting", "log"),
        bench.TOTAL, bench.COMB, bench.SEQ, bench.LEAKAGE, bench.TNS, bench.PATHS,
        *bench.BENCHMARKS["runtime"],
        bench.POWER_RECIPES[0],
        bench.Recipe("internal_power_w", "RandomForest_300", "log_ratio",
                     "ref_internal_power_w", "ref_internal_power_w"),
        bench.POWER_RECIPES[2],
    ]
    groups = [("genus_strict", data, strict, bench.Recipe("wns_ns", "ExtraTrees_300", "raw"), "direct")]
    groups.extend(("genus_reference", matched if r.target in DYNAMIC else full, assisted,
                   r, "shift" if r.target == "wns_ns" else "direct") for r in recipes)
    scores = []
    if resume_wns:
        checkpoint = pd.read_csv(out.parent / "genus_validation_folds.csv").query("target == 'wns_ns'")
        counts = checkpoint.groupby(["workflow", "validation"]).size().to_dict()
        expected = {(stage, protocol): count for stage in ("genus_strict", "genus_reference")
                    for protocol, count in (("design_cv", 5), ("lodo", 31))}
        if counts != expected:
            raise ValueError("The WNS checkpoint must contain the complete CV and LODO folds for both workflows.")
        scores.extend(checkpoint.to_dict("records"))
    folds = ["design_cv", "lodo"] if validation in {"targeted", "all"} else ["design_cv"] if validation == "cv" else []
    for stage, rows, cols, recipe, mode in groups:
        print(f"Genus {stage} {recipe.target} {recipe.model} on {len(rows)} rows", flush=True)
        factory = factories[recipe.model]
        train = lambda f: g_bundle(f, recipe, cols, factory, mode)
        path = out / f"{stage}__{recipe.target}.joblib"
        if resume_wns and recipe.target == "wns_ns":
            existing = joblib.load(path)
            if existing["features"] != cols + ([recipe.reference] if mode == "shift" else []) or existing["rows"] != len(rows):
                raise ValueError(f"Incompatible WNS checkpoint: {path}")
            print("  Reusing the completed WNS fit and folds.", flush=True)
            continue
        joblib.dump(train(rows), path, compress=3)
        for protocol in folds:
            if protocol == "lodo" and validation == "targeted" and recipe.target != "wns_ns":
                continue
            splitter = GroupKFold(5) if protocol == "design_cv" else LeaveOneGroupOut()
            for fold, (tr, te) in enumerate(splitter.split(rows, groups=rows.design), 1):
                holdout = rows.iloc[te]
                actual = holdout[recipe.target]
                pred = g_predict(train(rows.iloc[tr]), holdout)
                scores.append({"workflow": stage, "target": recipe.target, "validation": protocol,
                               "fold": fold, "designs": ",".join(sorted(holdout.design.unique())),
                               "r2": r2_score(actual, pred) if actual.nunique() > 1 else np.nan,
                               "mae": mean_absolute_error(actual, pred), "rows": len(te)})
        if scores:
            pd.DataFrame(scores).to_csv(out.parent / "genus_validation_folds.csv", index=False)
    score_df = pd.DataFrame(scores)
    if not score_df.empty:
        score_df.groupby(["workflow", "target", "validation"]).agg(
            mean_r2=("r2", "mean"), median_r2=("r2", "median"), scorable_folds=("r2", "count"),
            all_folds=("fold", "size"), mean_mae=("mae", "mean"),
        ).reset_index().to_csv(out.parent / "genus_validation.csv", index=False)
    return data, strict


def i_pipe(rows, features, model, y, task="regression"):
    params = {"model__allow_writing_files": False} if model == "CatBoost" else {}
    return innovus.make_pipeline(rows, features, task, model, model == "Ridge",
                                 params, innovus.SEED, 2).fit(rows[features], y)


def innovus_models(input_path, data, out):
    expected = "163ab71c9053814cbf6e79c342706fe629cc83b71c5eefb2eb8a2b8ab3b217fd"
    if innovus.dataset_sha256(input_path) != expected:
        raise ValueError("The Innovus CSV does not match the dataset tied to the archived benchmark.")
    original = ix.canonical_ids(innovus.engineer_model_inputs(
        innovus.select_row_set(innovus.load_rows(input_path), "main")))
    assert len(original) == 532 and original.design.nunique() == 20
    enriched = ix.add_genus(original, ix.canonical_ids(data[bench.KEY + ix.UPSTREAM]))
    pre = list(innovus.BASE_NUMERIC_FEATURES)
    anchors = enriched.loc[enriched.config_id.eq("A_baseline")].set_index(ix.KEY)
    alternatives = enriched.loc[enriched.config_id.ne("A_baseline")].reset_index(drop=True)
    index = pd.MultiIndex.from_frame(alternatives[ix.KEY])
    summary = pd.read_csv(ROOT.parent / "results/innovus_methods.csv")
    best = summary.query("validation == 'lodo' and method != 'no_innovus_baseline'").sort_values(
        ["mean_r2", "mean_mae"], ascending=[False, True]).drop_duplicates("target").set_index("target")
    models = {}
    for target, best_row in best.iterrows():
        print(f"Innovus {target} {best_row.method} {best_row.model}", flush=True)
        anchor = anchors[target].reindex(index).to_numpy(dtype=float)
        eligible = np.isfinite(alternatives[target].to_numpy(dtype=float)) & np.isfinite(anchor)
        train = alternatives.loc[eligible].copy()
        base = anchor[eligible]
        transform = innovus.REGRESSION_TARGETS[target]
        model, method = best_row.model, best_row.method
        columns, pipe = list(pre), None
        target_z = innovus.transform_target(train[target], transform)
        z = innovus.transform_target(base, transform)
        if target in ix.REPLAY:
            for name in ix.REFERENCE_FIELDS:
                train["anchor_" + name] = anchors[name].reindex(index).to_numpy()[eligible]
            columns += ["anchor_" + name for name in ix.REFERENCE_FIELDS]
            if method == "anchor_model_plus_genus":
                columns += ix.TARGETS[target][2]
            target_z = train[target].to_numpy() - base if transform == "raw" else np.log(train[target].to_numpy() / base)
        else:
            train["measured_baseline"] = base
            columns.append("measured_baseline")
            target_z -= z
        if method.startswith("anchor_model"):
            pipe = i_pipe(train, columns, model, target_z)
        models[target] = dict(target=target, pipe=pipe, features=columns if pipe is not None else [],
                              mode="carry" if pipe is None else "anchor", transform=transform,
                              model=model, method=method, rows=len(train))
    joblib.dump(models, out / "innovus_assisted.joblib", compress=3)
    selected_cv = summary.query("validation == 'design_groupcv'").merge(
        best[["method"]].reset_index(), on=["target", "method"], validate="many_to_one").set_index("target")
    best.assign(design_cv_r2=selected_cv.mean_r2).reset_index().to_csv(
        out.parent / "innovus_recipe_benchmark.csv", index=False)
    cold = {}
    for target in (ix.SETUP, ix.POWER):
        model, transform, extra, reference = ix.TARGETS[target]
        if target == ix.POWER:
            reference = None  # matched comparison's upstream log-power recipe
        y = enriched[target].to_numpy()
        if reference:
            y = y - enriched[reference].to_numpy()
        cold[target] = dict(pipe=i_pipe(enriched, pre + extra, model, innovus.transform_target(y, transform)),
                            features=pre + extra, model=model, transform=transform,
                            reference=reference, target=target, mode="cold", rows=len(enriched))
    joblib.dump(cold, out / "innovus_cold.joblib", compress=3)
    supported = {}
    for preset, rows in original.groupby("config_id"):
        supported[preset] = {}
        for clocked, variants in rows.groupby("has_clock"):
            preset_columns = pre[9:19]
            if not variants[preset_columns].nunique().eq(1).all():
                raise ValueError(f"Inconsistent preset definition: {preset}")
            source = variants.iloc[0]
            config = {c: source[c].item() if hasattr(source[c], "item") else source[c] for c in preset_columns}
            config["opt_effort"] = str(source.opt_effort)
            config["config_id"] = str(preset)
            supported[preset][str(int(clocked))] = config
    return original, supported


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--innovus-data", type=Path, default=ix.MAIN)
    parser.add_argument("--validation", choices=("none", "cv", "targeted", "all"), default="targeted")
    parser.add_argument("--resume-wns", action="store_true", help="Reuse both completed WNS fits and their CV/LODO checkpoints.")
    args = parser.parse_args()
    os.chdir(ROOT)
    out = OUT / "models"
    out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(3):
        genus_data, features = genus_models(out, args.validation, args.resume_wns)
        innovus_data, presets = innovus_models(args.innovus_data, genus_data, out)
    known = sorted(genus_data.design.unique())
    if "demo_mod_counter" in known or "demo_mod_counter" in set(innovus_data.design):
        raise ValueError("The prospective design must be absent from both training sets.")
    profile = genus_data.groupby(["design", "has_clock_signal"])[DISTANCE].median().reset_index()
    spec = {
        "format": 1, "runtime": {p: version(p) for p in PACKAGES},
        "sources": {"genus": bench.sha(bench.NEW), "innovus": innovus.dataset_sha256(args.innovus_data)},
        "genus_designs": known, "innovus_designs": sorted(innovus_data.design.unique()),
        "structure_columns": DISTANCE, "structure_profile": records(profile),
        "structure_scale": genus_data[DISTANCE].apply(np.log1p).std().clip(lower=.05).to_dict(),
        "config_ranges": records(genus_data[G_INPUTS].select_dtypes("number").agg(["min", "max"])),
        "technology": "GPDK045", "strict_features": features, "presets": presets,
        "files": {p.name: bench.sha(p) for p in sorted(out.glob("*.joblib"))},
    }
    (OUT / "manifest.json").write_text(json.dumps(spec, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (OUT / "requirements.txt").write_text("".join(f"{p}=={version(p)}\n" for p in PACKAGES), encoding="utf-8")
    print("Export complete.", flush=True)


if __name__ == "__main__":
    main()
