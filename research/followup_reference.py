"""Compare fixed and measured Genus references without scheduling synthesis."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import followup_audit as audit
import followup_models as models
import genus_ml_experiment as genus
import innovus_ml_experiment as innovus
from followup_final import FINAL

KEY = ["design", "elaboration_key"]
EFFORTS = ["synth_generic_effort", "synth_map_effort", "synth_opt_effort"]
SUPPORT = ["mapped_total_cell_instances", "mapped_total_cell_area_um2",
           "mapped_sequential_cell_instances", "mapped_combinational_cell_instances"]
POWER_MODELS = {"total_power_w": "HistGradientBoosting",
                "internal_power_w": "RandomForest_300", "switching_power_w": "XGBoost"}
AREA_ROW = re.compile(r"^([A-Za-z][A-Za-z0-9_$]*)\s+(\d+)\s+[\d.eE+-]+\s+[\d.eE+-]+$")


def run_folder(row, runs: Path) -> Path:
    identity = str(row.experiment_id)
    for folder in (runs / identity, runs / f"{row.design}_{identity}"):
        if folder.is_dir():
            return folder
    return runs / identity


def matches_parameters(params: dict[str, str], config: dict, row) -> bool:
    for name, value in params.items():
        if name in config and str(config[name]) != value:
            try:
                if float(config[name]) != float(value):
                    return False
            except (TypeError, ValueError):
                return False
        flag = f"has_rtl_param_{name.lower()}"
        if hasattr(row, flag):
            if getattr(row, flag) != 1 or not np.isclose(getattr(row, f"rtl_param_{name.lower()}"), float(value)):
                return False
    for name in config:
        if re.fullmatch(r"[A-Z][A-Z0-9_]*", name) and name not in params:
            return False
    return True


def link_elaborations(data: pd.DataFrame, mapping: pd.DataFrame, runs: Path, out: Path) -> pd.DataFrame:
    audit.require_unique(data, ["design", "experiment_id"], "Genus rows")
    audit.require_unique(mapping, KEY, "Genus reference map")
    by_count = {}
    for row in mapping.itertuples(index=False):
        params = dict(item.split("=", 1) for item in row.elaboration_key.split("|")[1:] if "=" in item)
        by_count.setdefault((row.design, row.generic_param_total_cell_count), []).append((row, params))
    known = set(mapping.reference_experiment_id.astype(str))
    links = []
    for row in data.itertuples(index=False):
        folder = run_folder(row, runs)
        config_file = folder / "experiment_config.json"
        config = json.loads(config_file.read_text(encoding="utf-8-sig")) if config_file.is_file() else {}
        possible = [entry for entry, params in by_count.get((row.design, row.generic_param_total_cell_count), [])
                    if matches_parameters(params, config, row)]
        if len(possible) > 1 and str(row.experiment_id) in known:
            own = [entry for entry in possible if str(entry.reference_experiment_id) == str(row.experiment_id)
                   and entry.elaboration_key == entry.reference_elaboration_key]
            if len(own) == 1:
                possible = own
        entry = possible[0] if len(possible) == 1 else None
        links.append({
            "design": row.design, "experiment_id": row.experiment_id,
            "elaboration_key": entry.elaboration_key if entry else None,
            "historical_reference_id": entry.reference_experiment_id if entry else None,
            "historical_fallback": entry.reference_fallback_used if entry else None,
            "area_log": str(folder / "area_extraction.log"),
            "link_candidates": len(possible),
        })
    linked = pd.DataFrame(links)
    linked.to_csv(out / "genus_reference_links.csv", index=False)
    print("Genus elaboration link candidates per row:", linked.link_candidates.value_counts().to_dict(), flush=True)
    return data.merge(linked, on=["design", "experiment_id"], validate="one_to_one")


def measured_area(path: Path) -> dict[str, float]:
    text = path.read_text(errors="replace")
    if not re.search(r"^\s*STATUS\s*:\s*PASS\s*$", text, re.M):
        raise ValueError("area log did not report PASS")
    values = [re.search(pattern, text) for pattern in (
        r"Netlist instances\s*:\s*(\d+)", r"LEF-mapped instances\s*:\s*(\d+)",
        r"Mapped cells total\s*:\s*(\d+)", r"TOTAL CELL AREA\s*:\s*([\d.eE+-]+)\s+um\^2",
    )]
    if not all(values):
        raise ValueError("area log summary is incomplete")
    netlist, lef, total = (int(v.group(1)) for v in values[:3])
    area = float(values[3].group(1))
    table = text.split("CELL AREA BREAKDOWN", 1)[1].split("SEQUENTIAL AREA", 1)[0]
    counts = {}
    sequential = 0
    for line in table.splitlines():
        match = AREA_ROW.fullmatch(line.strip())
        if match:
            cell, number = match[1], int(match[2])
            column = "mapped_cells_" + re.sub(r"[^a-z0-9]+", "_", cell.lower()).strip("_")
            counts[column] = counts.get(column, 0) + number
            if cell.upper().startswith(("DFF", "EDFF", "SDFF", "TLAT", "LAT", "LATCH")):
                sequential += number
    if not (netlist == lef == total == sum(counts.values()) and area > 0):
        raise ValueError("area log counts do not reconcile or area is nonpositive")
    return {**dict(zip(SUPPORT, (total, area, sequential, total - sequential))), **counts}


def is_reference(data: pd.DataFrame, mapping: pd.DataFrame) -> pd.Series:
    keys = set(zip(mapping.design, mapping.reference_experiment_id.astype(str)))
    return pd.Series([(design, str(exp)) in keys for design, exp in zip(data.design, data.experiment_id)],
                     index=data.index)


def fixed_reference(data: pd.DataFrame, mapping: pd.DataFrame, original: list[str],
                    out: Path, clock: float, library: str, coverage_only: bool = False) -> None:
    profile = data.loc[data.library.eq(library) & data[EFFORTS].eq("medium").all(axis=1)
                       & data.elaboration_key.notna()].copy()
    grid = profile.groupby("target_clock_ns").agg(runs=("experiment_id", "size"),
                                                   designs=("design", "nunique"),
                                                   elaborations=("elaboration_key", "nunique")).reset_index()
    grid.to_csv(out / "genus_fixed_reference_clock_coverage.csv", index=False)
    eligible = profile.loc[np.isclose(profile.target_clock_ns, clock, rtol=0, atol=1e-8)]
    # Choose by experiment ID before inspecting any report. A missing or bad
    # report remains a coverage gap rather than selecting a different outcome.
    chosen = eligible.sort_values("experiment_id").drop_duplicates(KEY)
    report_map = {}
    coverage = []
    for group in mapping[KEY].itertuples(index=False, name=None):
        rows = chosen.loc[chosen.design.eq(group[0]) & chosen.elaboration_key.eq(group[1])]
        info = dict(zip(KEY, group))
        if rows.empty:
            coverage.append({**info, "status": "no_existing_profile_match"})
            continue
        row = rows.iloc[0]
        record = {**info, "reference_id": row.experiment_id, "area_log": row.area_log,
                  "clock_ns": clock, "library": library,
                  **{key: row[key] for key in ("clock_uncertainty_ns", "input_delay_ns",
                                              "output_delay_ns", "max_transition_ns", "max_fanout")}}
        try:
            report_map[group] = measured_area(Path(row.area_log))
        except (OSError, ValueError, IndexError) as exc:
            coverage.append({**record, "status": "missing_or_invalid_area_log", "reason": str(exc)})
        else:
            coverage.append({**record, "status": "available"})
    coverage = pd.DataFrame(coverage)
    coverage.to_csv(out / "genus_fixed_reference_coverage.csv", index=False)
    print("Fixed reference coverage:", coverage.status.value_counts().to_dict(), flush=True)
    available = coverage.loc[coverage.status.eq("available")]
    if available.empty:
        print("No fixed-reference training on this profile. See coverage CSVs.", flush=True)
        return
    candidate = data.merge(available[KEY + ["reference_id"]], on=KEY, validate="many_to_one")
    candidate = candidate.loc[~is_reference(candidate, mapping)
                              & ~candidate.experiment_id.astype(str).isin(available.reference_id.astype(str))].reset_index(drop=True)
    candidate.groupby(KEY).size().rename("scorable_rows").reset_index().to_csv(
        out / "genus_fixed_reference_evaluation_coverage.csv", index=False)
    if coverage_only:
        print(f"Coverage only: {len(candidate)} rows across {candidate.design.nunique()} scorable designs.", flush=True)
        return
    if candidate.design.nunique() < 5:
        print(f"Fixed-reference benchmark skipped. Only {candidate.design.nunique()} scorable designs.", flush=True)
        return
    old = candidate[original].copy()
    mapped = [name for name in original if name.startswith("mapped_")]
    vectors = pd.DataFrame([report_map[(row.design, row.elaboration_key)] for row in candidate.itertuples()])
    new_types = sorted(set(vectors) - set(mapped))
    if new_types:
        old = pd.concat([old, pd.DataFrame(0.0, index=old.index, columns=new_types)], axis=1)
        mapped += new_types
    new = old.copy()
    new[mapped] = vectors.reindex(columns=mapped, fill_value=0).fillna(0)
    if not np.array_equal(new.filter(regex=r"^mapped_cells_").sum(axis=1),
                          new.mapped_total_cell_instances):
        raise ValueError("Fixed-reference cell type counts do not reconcile.")
    new["activity_area_weighted_toggles_per_normalizer"] = (
        np.log1p(new["mapped_total_cell_area_um2"]) * new["activity_toggles_per_bit_per_normalizer"]
    )
    optional, _ = genus.optional_models()
    factories = genus.model_factories(optional)
    results = []
    for target, (_, denominator, _, model) in models.RATIOS.items():
        if target == "area_um2":
            continue
        features, _ = genus.safe_features(old, target)
        y = old[target].to_numpy(dtype=float)
        estimator, scale = factories[model]
        for validation in ("design_groupcv", "lodo"):
            for split in innovus.outer_splits(old, validation):
                tr, te = split["train"], split["test"]
                for name, data_set in (("historical_reference", old), ("fixed_reference", new)):
                    ref = data_set[denominator].to_numpy(dtype=float)
                    z, _ = genus.prepare_target(pd.Series(y[tr]), "log_ratio", pd.Series(ref[tr]))
                    pred = models.fitted_prediction(data_set[features], tr, te, z.to_numpy(), estimator, scale)
                    recovered = genus.inverse_target(pred, "log_ratio", 0.0, ref[te])
                    models.score(results, split, validation, target, model, name, y[te], recovered)
                print(f"Fixed reference | {target} | {validation} fold {split['fold']} | "
                      f"{split['held_out_design']}", flush=True)
            models.save_scores(out, "genus_fixed_reference", results)
            print(f"Fixed reference | {target} | {validation} completed", flush=True)


def power_reference(data: pd.DataFrame, mapping: pd.DataFrame, original: list[str], out: Path) -> None:
    references = data[["design", "experiment_id"] + list(POWER_MODELS)].rename(
        columns={"experiment_id": "historical_reference_id",
                 **{name: f"ref_{name}" for name in POWER_MODELS}},
    )
    linked = data.loc[data.historical_fallback.eq(0) & ~is_reference(data, mapping)].merge(
        references, on=["design", "historical_reference_id"], validate="many_to_one",
    )
    optional, _ = genus.optional_models()
    factories = genus.model_factories(optional)
    rows, ranking = [], []
    for target, model in POWER_MODELS.items():
        usable = linked.loc[linked[target].gt(0) & linked[f"ref_{target}"].gt(0)].reset_index(drop=True)
        if usable.design.nunique() < 5:
            print(f"Skipping {target}: fewer than five designs with a valid measured reference.", flush=True)
            continue
        print(f"{target}: {len(usable)} non-reference rows across {usable.design.nunique()} designs.", flush=True)
        feature_columns, _ = genus.safe_features(usable[original], target)
        x = usable[feature_columns].copy()
        y = usable[target].to_numpy(dtype=float)
        ref = usable[f"ref_{target}"].to_numpy(dtype=float)
        estimator, scale = factories[model]
        assisted_x = x.assign(measured_reference_log_w=np.log(ref))
        for validation in ("design_groupcv", "lodo"):
            for split in innovus.outer_splits(usable, validation):
                tr, te = split["train"], split["test"]
                for method in ("repeat_reference", "plain_log", "log_with_reference_input", "log_ratio"):
                    if method == "repeat_reference":
                        pred = ref[te]
                    else:
                        ratio = method == "log_ratio"
                        x_fit = x if method == "plain_log" else assisted_x
                        z = np.log(y[tr] / ref[tr]) if ratio else np.log(y[tr])
                        fit = models.fitted_prediction(x_fit, tr, te, z, estimator, scale)
                        pred = np.exp(np.clip(fit, -80, 80)) * (ref[te] if ratio else 1)
                    models.score(rows, split, validation, target, model, method, y[te], pred)
                    eval_rows = usable.iloc[te][KEY].assign(actual=y[te], pred=pred)
                    for group, v in eval_rows.groupby(KEY):
                        if len(v) < 3 or v.actual.nunique() < 2:
                            continue
                        rho = spearmanr(v.actual, v.pred).statistic if v.pred.nunique() > 1 else np.nan
                        ranking.append(dict(zip(KEY, group), target=target, validation=validation,
                                            fold=split["fold"], method=method, rows=len(v), spearman=rho,
                                            regret_w=v.loc[v.pred.eq(v.pred.min()), "actual"].mean() - v.actual.min()))
                print(f"Measured power | {target} | {validation} fold {split['fold']} | "
                      f"{split['held_out_design']}", flush=True)
            models.save_scores(out, "genus_measured_power", rows)
            print(f"Measured power | {target} | {validation} completed", flush=True)
    if ranking:
        frame = pd.DataFrame(ranking)
        frame.to_csv(out / "genus_measured_power_rank_folds.csv", index=False)
        frame.groupby(["target", "validation", "method"]).agg(
            groups=("rows", "size"), scorable_rank=("spearman", "count"),
            mean_spearman=("spearman", "mean"), mean_regret_w=("regret_w", "mean"),
        ).reset_index().to_csv(out / "genus_measured_power_rank_summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["fixed-reference", "measured-power"])
    parser.add_argument("--reference-clock-ns", type=float, default=1.0)
    parser.add_argument("--reference-library", default="typical.lib")
    parser.add_argument("--data", type=Path, default=audit.OUTPUT / "genus_tns_corrected.csv")
    parser.add_argument("--reference-map", type=Path,
                        default=audit.FEATURES / "reference_experiments_per_elaboration.csv")
    parser.add_argument("--row-manifest", type=Path,
                        help="Verified archive row-to-elaboration map for the reconciled dataset.")
    parser.add_argument("--coverage-only", action="store_true")
    parser.add_argument("--output", type=Path, default=FINAL)
    args = parser.parse_args()
    if not np.isfinite(args.reference_clock_ns) or args.reference_clock_ns <= 0:
        parser.error("--reference-clock-ns must be finite and positive.")
    if args.coverage_only and args.task != "fixed-reference":
        parser.error("--coverage-only is valid only for fixed-reference.")
    out = args.output / args.task
    out.mkdir(parents=True, exist_ok=True)
    data = genus.load_data(args.data)
    cols = list(data)
    mapping = pd.read_csv(args.reference_map)
    if args.row_manifest:
        row_key = ["design", "experiment_id"]
        manifest = pd.read_csv(args.row_manifest)
        columns = KEY + ["reference_experiment_id", "reference_fallback_used"]
        actual = manifest.merge(mapping[columns], on=columns, how="left", validate="many_to_one", indicator=True)
        if not actual["_merge"].eq("both").all():
            raise ValueError("The row manifest disagrees with the reference map.")
        audit.require_unique(manifest, row_key, "Verified row manifest")
        data = data.merge(manifest.rename(columns={
            "reference_experiment_id": "historical_reference_id",
            "reference_fallback_used": "historical_fallback",
        }), on=row_key, how="left", validate="one_to_one")
        if data[["elaboration_key", "historical_reference_id"]].isna().any().any() or len(manifest) != len(data):
            raise ValueError("The row manifest must cover every input run.")
        data["area_log"] = [
            str(run_folder(row, audit.PROJECT / "runs") / "area_extraction.log") for row in data.itertuples()
        ]
        data[row_key + ["elaboration_key", "historical_reference_id", "historical_fallback", "area_log"]].to_csv(
            out / "genus_reference_links.csv", index=False,
        )
    else:
        data = link_elaborations(data, mapping, audit.PROJECT / "runs", out)
    if args.task == "fixed-reference":
        fixed_reference(data, mapping, cols, out, args.reference_clock_ns, args.reference_library, args.coverage_only)
    else:
        power_reference(data, mapping, cols, out)


if __name__ == "__main__":
    main()
