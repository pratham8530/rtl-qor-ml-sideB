"""Render the benchmark tables from the public CSVs. No model dependencies."""
import csv
from pathlib import Path
from statistics import fmean, median

ROOT = Path(__file__).resolve().parents[1]
COUNT_RATIO = "XGBoost__log_ratio__mapped_total_cell_instances"
# Target, archived method, display label, estimator, MAE scale and display unit.
GENUS = [
    ("wns_ns", "direct_with_reference_input", "WNS (ns)", "CatBoost · reference input", 1, "ns"),
    ("wns_ps", "direct_with_reference_input", "WNS (ps)", "Same forecast in ps", 1, "ps"),
    ("tns_ns", "CatBoost__signed_log1p", "Total negative slack", "CatBoost · signed log1p", 1, "ns"),
    ("violating_paths", "ExtraTrees_300__log1p", "Violating paths", "ExtraTrees · log1p", 1, "paths"),
    ("area_um2", "HistGradientBoosting__log", "Cell area", "HistGradientBoosting · log", 1, "µm²"),
    ("total_instances", COUNT_RATIO, "Total cells", "XGBoost · log ratio", 1, "cells"),
    ("sequential_instances", "XGBoost__raw", "Sequential cells", "XGBoost · raw", 1, "cells"),
    ("combinational_instances", COUNT_RATIO, "Combinational cells", "XGBoost · log ratio", 1, "cells"),
    ("leakage_power_w", "CatBoost__log_ratio__mapped_total_cell_area_um2",
     "Leakage power", "CatBoost · log per area", 1e6, "µW"),
    ("total_power_w", "HistGradientBoosting__log__ref_total_power_w",
     "Total power", "HistGradientBoosting · log", 1e3, "mW"),
    ("internal_power_w", "RandomForest_300__log_ratio__ref_internal_power_w__ref_internal_power_w",
     "Internal power", "Random Forest · log ratio", 1e3, "mW"),
    ("switching_power_w", "XGBoost__log_ratio__ref_switching_power_w__ref_switching_power_w",
     "Switching power", "XGBoost · log ratio", 1e3, "mW"),
    ("genus_runtime_s", "ExtraTrees_300__log_ratio__mapped_total_cell_instances",
     "Runtime", "ExtraTrees · log per cell", 1, "s"),
]
INNOVUS = {
    "setup_wns_ns": ("Setup WNS", "ns"), "hold_wns_ns": ("Hold WNS", "ns"),
    "setup_tns_ns": ("Setup TNS", "ns"), "hold_tns_ns": ("Hold TNS", "ns"),
    "setup_violating_paths": ("Setup violations", "paths"),
    "hold_violating_paths": ("Hold violations", "paths"),
    "placement_density_pct": ("Placement density", "pp"),
    "wirelength_um": ("Wirelength", "µm"), "power_total_raw": ("Total power", "mW"),
    "cell_area_um2": ("Cell area", "µm²"), "cell_count": ("Cell count", "cells"),
    "runtime_s": ("Runtime", "s"), "drc_violations": ("DRC violations", "violations"),
    "overflow_h_pct": ("Horizontal overflow", "pp"), "overflow_v_pct": ("Vertical overflow", "pp"),
}


def read(name):
    with (ROOT / "results" / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize(data, target, method):
    subset = [r for r in data if r["target"] == target and r["method"] == method]
    cv = [r for r in subset if r["validation"] == "design_groupcv"]
    folds = [r for r in subset if r["validation"] == "lodo"]
    scores = [float(r["r2"]) for r in folds if r["r2"]]
    if len(cv) != 5 or len(folds) != len({r["held_out_design"] for r in folds}):
        raise ValueError(f"Invalid folds for {target} / {method}")
    return (fmean(float(r["r2"]) for r in cv), fmean(scores), median(scores),
            len(scores), len(folds), fmean(float(r["mae"]) for r in folds))


def row(label, recipe, cv, mean, mid, n, total, error, unit):
    value = f"{error:,.0f}" if error >= 1000 else f"{error:.3g}"
    return (f"| {label} | {recipe} | {cv:.3f} | {mean:.3f} | {mid:.3f} | "
            f"{n}/{total} | {value} {unit} |")


def render():
    header = ("| Target | Method | CV R² | Mean R² | Median R² | Scored | MAE |\n"
              "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
    lines = [
        "# Model scorecards", "",
        "[Overview](../README.md) · [Evaluation protocol](evaluation.md) · [Table generator](../tools/scorecards.py)", "",
        "CV uses five design-grouped folds. The other columns use leave-one-design-out validation. "
        "Scored counts designs with defined R². Mean absolute error (MAE) also includes constant-target "
        "designs. Each design has equal weight. Negative scores are retained.", "",
        "## Genus", "",
        "Selected research models with a measured reference. WNS appears in two units, not as two independent fits. "
        "The three dynamic power rows use 2,739 exact matches across 30 designs. Other targets use 2,998 rows "
        "across 31 designs.", "", header,
    ]
    data = read("genus_research_folds.csv")
    for target, method, label, estimator, factor, unit in GENUS:
        cv, mean, mid, n, total, mae = summarize(data, target, method)
        lines.append(row(label, estimator, cv, mean, mid, n, total, mae * factor, unit))
    lines.extend([
        "", "The WNS row uses measured reference slack as an input. The exported model instead learns "
        "the change in slack and uses a narrower feature set. Its mean LODO R² was 0.856. "
        "Sequential counts varied on only 16 designs. For total power, the gap between mean and median "
        "shows why a typical design alone can overstate reliability.", "",
        "[Research folds](../results/genus_research_folds.csv) · [Deployment validation](../results/genus_validation.csv)", "",
        "## Innovus", "",
        "One measured baseline per netlist. The selected method is evaluated on 399 alternatives "
        "across 20 designs (394 for runtime). Copy means the baseline value was used unchanged. "
        "For learned adjustments, + Genus denotes added upstream features. Errors in pp are percentage points.",
        "", header,
    ])
    recipes = {r["target"]: r for r in read("innovus_recipe_benchmark.csv")}
    for target, (label, unit) in INNOVUS.items():
        r = recipes[target]
        model = "Copy" if r["method"] == "carry_baseline" else r["model"]
        if r["method"] == "anchor_model_plus_genus":
            model += " + Genus"
        lines.append(row(label, model, float(r["design_cv_r2"]), float(r["mean_r2"]),
                         float(r["median_r2"]), int(r["scorable_r2_folds"]), int(r["folds"]),
                         float(r["mean_mae"]), unit))
    lines.extend([
        "", "Methods were selected on development scores. A copied value can give a strong absolute "
        "score but cannot rank presets within one netlist. Hold TNS had only three scorable designs.", "",
        "[All methods](../results/innovus_methods.csv) · [Selected recipes](../results/innovus_recipe_benchmark.csv) "
        "· [Expanded cohort](../results/innovus_recheck.csv)",
    ])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(render(), end="")
