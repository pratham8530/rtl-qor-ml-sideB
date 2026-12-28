"""Run prospective Genus and Innovus demos and score only locked predictions."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from inference import Bundle, GENUS_DYNAMIC, PACK, UNITS, read_manifest, sha, transform


REF = {
    "technology": "GPDK045", "library": "slow.lib", "library_map": "configs/library_map.json",
    "design_type": "sequential", "clock_port": "clk", "target_clock": 1.20,
    "clock_uncertainty": .10, "input_delay": .10, "output_delay": .30, "max_transition": .08,
    "max_fanout": 8, "synth_generic_effort": "high", "synth_map_effort": "medium", "synth_opt_effort": "high",
    "simulation": {"clock_port": "clk", "reset_port": "rst_n", "reset_active_level": 0,
                   "enable_port": "en", "inputs": [], "outputs": ["count"],
                   "input_widths": {}, "output_widths": {"count": 32}},
}
SETTINGS = {"g_fast": 1.25, "g_balanced": 1.45, "g_relaxed": 1.65}
ID_MAP = {"known": "counter32", "unseen": "demo_mod_counter"}
INPUT_MAP = {
    "target_clock_ns": "target_clock", "clock_uncertainty_ns": "clock_uncertainty",
    "input_delay_ns": "input_delay", "output_delay_ns": "output_delay",
    "max_transition_ns": "max_transition", "max_fanout": "max_fanout", "library": "library",
    "synth_generic_effort": "synth_generic_effort", "synth_map_effort": "synth_map_effort",
    "synth_opt_effort": "synth_opt_effort",
}
HEADLINES = {"wns_ns", "area_um2", "total_instances", "sequential_instances", "combinational_instances",
             "leakage_power_w", "genus_runtime_s", "setup_wns_ns", "hold_wns_ns",
             "placement_density_pct", "power_total_raw", "wirelength_um", "cell_count", "cell_area_um2"}


def read_json(path):
    return path and json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def fixed_json(path, data):
    if path.exists() and read_json(path) != data:
        raise ValueError(f"Input identity changed. Use a fresh --work directory: {path}")
    if not path.exists():
        save_json(path, data)


def rows_csv(path, rows):
    if not rows:
        raise ValueError("No rows to write: " + str(path))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def finite(value):
    return value is not None and math.isfinite(float(value))


def file_digest(paths):
    return {str(p): sha(p) for p in paths}


def predictions_match(saved, current):
    if saved.keys() != current.keys():
        return False
    for candidate, targets in saved.items():
        current_targets = current[candidate]
        if targets.keys() != current_targets.keys():
            return False
        if any(not math.isclose(value, current_targets[target], rel_tol=1e-12) for target, value in targets.items()):
            return False
    return True


def lock(path, payload, outputs_already_exist):
    if path.exists():
        previous = read_json(path)
        previous_identity = {k: v for k, v in previous.items() if k not in {"locked_utc", "predictions"}}
        current_identity = {k: v for k, v in payload.items() if k != "predictions"}
        # Model arithmetic can vary by a few floating-point bits between invocations.
        if previous_identity != current_identity or not predictions_match(previous["predictions"], payload["predictions"]):
            raise ValueError(f"Inputs or forecasts changed after locking {path}. Use a new demo directory.")
        return previous
    if outputs_already_exist:
        raise ValueError(f"Refusing to label already measured outputs as a prospective test: {path}")
    payload = {**payload, "locked_utc": datetime.now(timezone.utc).isoformat()}
    save_json(path, payload)
    return payload


class Demo:
    def __init__(self, args):
        self.args = args
        self.project = args.project.resolve(strict=True)
        self.root = args.work.resolve() / args.case
        self.root.mkdir(parents=True, exist_ok=True)
        self.runner = self.project / "scripts/run_experiment.py"
        self.stage2 = self.project / "innovus_stage2"
        self.genus_runs = self.project / "runs"
        self.innovus_runs = self.root / "innovus_runs"
        self.models = None if args.phase == "prepare" else Bundle()
        self.design = ID_MAP[args.case]
        self.configs = {}
        self.rtl = (self.project / "rtl/counter32.v" if args.case == "known" else PACK.parent / "eda/rtl/demo_mod_counter.v").resolve()
        self.tag = sha(self.rtl)[:8] + "_" + hashlib.sha256(str(self.root).encode()).hexdigest()[:10]
        if not re.fullmatch(r"[A-Za-z0-9_]+", self.design):
            raise ValueError("Unexpected design identifier.")
        self.paths = {}

    def prepare(self):
        if not self.rtl.is_file():
            raise FileNotFoundError(self.rtl)
        manifest = self.models.spec if self.models is not None else read_manifest()
        expected_seen = self.args.case == "known"
        for stage in ("genus", "innovus"):
            if (self.design in manifest[stage + "_designs"]) != expected_seen:
                raise ValueError(f"{self.design} has unexpected membership in {stage} training.")
        for key, period in {"g_reference": REF["target_clock"], **SETTINGS}.items():
            cfg = {**REF, "target_clock": period, "design": self.design, "top_module": self.design,
                   "rtl_file": str(self.rtl), "experiment_id": f"MLDEMO_{self.tag}_{key}"}
            destination = self.root / f"{key}.json"
            fixed_json(destination, cfg)
            self.configs[key] = cfg
            self.paths[key] = destination
        fixed_json(self.root / "case.json", {"case": self.args.case, "design": self.design,
                   "training_membership": expected_seen, "source_rtl": str(self.rtl), "rtl_sha256": sha(self.rtl),
                   "bundle_sha256": sha(PACK / "manifest.json"),
                   "prediction_policy": {"genus_wns_margin_ns": self.args.genus_margin}})
        print(f"Prepared {self.args.case}: {self.design}; {self.root}", flush=True)

    def command(self, argv, cwd):
        env = dict(os.environ, PDAIFINAL_PROJECT_ROOT=str(self.project))
        print("+ " + subprocess.list2cmdline([str(arg) for arg in argv]), flush=True)
        subprocess.run([str(arg) for arg in argv], cwd=cwd, env=env, check=True)

    def genus_run(self, key, phase):
        self.command([self.args.cadence_python, self.runner, self.paths[key], "--phase", phase, "--resume"], self.project)

    def genus_dir(self, key):
        return self.genus_runs / self.configs[key]["experiment_id"]

    def genus_measurements(self, key):
        run = self.genus_dir(key)
        reports = run / "reports"
        qor, power, area = reports / "qor_final.rpt", reports / "power_final.rpt", run / "area_extraction.log"
        if not re.search(r"(?mi)^Power Unit\s*:\s*W\s*$", power.read_text(errors="replace")):
            raise ValueError(f"Unexpected Genus power unit: {power}")
        raw = self.qor_parser.parse_qor_report(qor)
        raw.update(self.qor_parser.parse_power_report(power))
        if not math.isclose(raw["clock_period_ps"], self.configs[key]["target_clock"] * 1000, abs_tol=.05):
            raise ValueError(f"Genus QoR clock does not match the requested period: {qor}")
        mapped = self.area_parser.parse_area_log(area)
        raw["area_um2"] = mapped["mapped_total_cell_area_um2"]
        required = {"wns_ns", "tns_ns", "area_um2", "total_instances", "sequential_instances",
                    "violating_paths", "leakage_power_w", *GENUS_DYNAMIC}
        missing = {name for name in required if not finite(raw.get(name))}
        if missing:
            raise ValueError(f"Incomplete Genus reports for {key}: {sorted(missing)}")
        fixed_json(self.root / f"{key}_reports.json", file_digest([qor, power, area]))
        return {k: float(v) for k, v in raw.items() if finite(v)}, mapped

    def presynthesis_rows(self):
        import numpy as np

        if any(ch.isspace() or ch in ';\"' for ch in str(self.rtl) + str(self.root)):
            raise ValueError("The existing Yosys extractor requires a whitespace-free RTL and work path.")
        yosys = self.args.yosys or shutil.which("yosys")
        if not yosys:
            raise RuntimeError("Yosys is required for the live presynthesis feature extraction. Set --yosys.")
        features = self.project / "scripts/features"
        sys.path.insert(0, str(features))
        import extract_parameterized_rtl_features as param
        import extract_richer_vcd_activity_features as activity
        import extract_mapped_cell_features as area
        self.area_parser = area
        self.qor_parser = load_module("project_genus_dataset", self.project / "scripts/dataset/build_dataset.py")
        work = self.root / "yosys"
        work.mkdir(exist_ok=True)
        rtl = [self.rtl]
        defaults = param.read_default_parameters(yosys, rtl, self.design, self.design, work)
        # Match the Cadence config, which lets the RTL resolve its own defaults.
        structurals = param.run_yosys(yosys, rtl, self.design, self.design, {}, work)
        for name in sorted(param.FEATURE_PARAMETERS):
            structurals["rtl_param_" + name.lower()] = defaults.get(name, 0)
            structurals["has_rtl_param_" + name.lower()] = int(name in defaults)
        rows, source = {}, {}
        for key, config in self.configs.items():
            if key == "g_reference":
                continue
            self.genus_run(key, "simulation")
            vcd = self.genus_dir(key) / "sim" / (self.design + ".vcd")
            row = {dest: config[src] for dest, src in INPUT_MAP.items()}
            row.update(structurals)
            row.update(activity.parse_vcd(vcd, config))
            row["design"] = self.design
            row["activity_param_fanout_weighted_toggles_per_normalizer"] = float(
                np.log1p(row["generic_param_max_fanout_estimate"]) * row["activity_toggles_per_bit_per_normalizer"])
            if any(k not in row or row[k] is None for k in self.models.spec["strict_features"]):
                raise ValueError("Live presynthesis extraction did not produce the deployed feature contract.")
            source.update(file_digest([self.paths[key], vcd]))
            rows[key] = row
        return rows, source

    def reference_rows(self, rows, actual, mapped):
        import numpy as np

        counts = mapped["counts"]
        safe = self.area_parser.safe_feature_name
        names = {safe(cell): value for cell, value in counts.items()}
        if len(names) != len(counts):
            raise ValueError("Mapped cell names collide after normalization.")
        model = self.models.load("genus_reference__area_um2.joblib")
        known_cells = {col.removeprefix("mapped_cells_") for col in model["features"] if col.startswith("mapped_cells_")}
        # The area parser includes every LEF-mapped cell in the aggregate features.
        unmodeled_cells = {cell: count for cell, count in sorted(counts.items()) if safe(cell) not in known_cells}
        totals = {key: value for key, value in mapped.items() if key != "counts"}
        values = {**totals, **{"mapped_cells_" + cell: names.get(cell, 0) for cell in known_cells},
                  **{"ref_" + target: actual[target] for target in (GENUS_DYNAMIC | {"wns_ns"})}}
        area_weight = np.log1p(totals["mapped_total_cell_area_um2"])
        assisted_rows = {key: {**row, **values, "activity_area_weighted_toggles_per_normalizer": float(
            area_weight * row["activity_toggles_per_bit_per_normalizer"])}
            for key, row in rows.items()}
        return assisted_rows, unmodeled_cells

    def genus_stage(self):
        inputs, source = self.presynthesis_rows()
        compare = self.models.structural_neighbors(inputs["g_balanced"])
        print("Nearest training designs: " + ", ".join(
            f"{r['design']} ({r['distance']:.2f})" for r in compare["nearest"]), flush=True)
        if compare["outside_design_median_range"]:
            print("Outside training design-median range: " +
                  ", ".join(compare["outside_design_median_range"]), flush=True)
        actual_present = any((self.genus_dir(key) / "reports/qor_final.rpt").is_file() for key in SETTINGS)
        strict = {key: self.models.genus("genus_strict", row) for key, row in inputs.items()}
        lock(self.root / "genus_presynthesis_forecasts.json",
             {"source": source, "predictions": strict, "structure_check": compare},
             actual_present or (self.genus_dir("g_reference") / "reports/qor_final.rpt").is_file())
        self.genus_run("g_reference", "all")
        reference, mapping = self.genus_measurements("g_reference")
        assisted_rows, unmodeled_cells = self.reference_rows(inputs, reference, mapping)
        assisted = {key: self.models.genus("genus_reference", row) for key, row in assisted_rows.items()}
        feasible = [key for key, prediction in assisted.items() if prediction["wns_ns"] >= self.args.genus_margin]
        recommended = min(feasible, key=lambda key: (assisted[key]["area_um2"], key)) if feasible else None
        forecasts = {"strict_lock_sha256": sha(self.root / "genus_presynthesis_forecasts.json"), "predictions": assisted,
                     "recommended": recommended, "margin_ns": self.args.genus_margin, "reference": reference,
                     "reference_reports": read_json(self.root / "g_reference_reports.json")}
        if unmodeled_cells:
            forecasts["reference_cells_without_model_features"] = unmodeled_cells
            print(f"Reference cells represented in aggregate features include {', '.join(unmodeled_cells)}.", flush=True)
        lock(self.root / "genus_reference_forecasts.json", forecasts, actual_present)
        outcomes = {}
        measurement_order = sorted(SETTINGS, key=lambda key: key != recommended)
        for key in measurement_order:
            self.genus_run(key, "all")
            outcomes[key], _ = self.genus_measurements(key)
        fixed_json(self.root / "genus_actuals.json", outcomes)
        upstream = recommended or "g_balanced"
        print(f"Genus recommendation: {recommended or 'none passed predicted margin'}. "
              f"Innovus upstream: {upstream}.", flush=True)
        self.write_report()
        return upstream, inputs[upstream], outcomes[upstream]

    def innovus_row(self, inputs, actual, preset, upstream, clocked):
        import numpy as np

        row = {**inputs, **actual, **self.models.spec["presets"][preset][str(clocked)]}
        row.update(design=self.design, experiment_id=self.configs[upstream]["experiment_id"],
                   run_id=self.configs[upstream]["experiment_id"] + "__" + preset,
                   config_id=preset, top_module=self.design, has_clock=clocked,
                   config_type="anchor", selection_role="prospective_demo")
        row["log_target_clock_ns"] = np.log(row["target_clock_ns"])
        row["library_ordinal"] = {"slow.lib": 0.0, "typical.lib": 1.0, "fast.lib": 2.0}[row["library"]]
        row["log_total_instances"] = np.log(actual["total_instances"])
        row["log_area_um2"] = np.log(actual["area_um2"])
        row["wns_per_target_clock"] = actual["wns_ns"] / row["target_clock_ns"]
        row["instances_per_target_clock"] = actual["total_instances"] / row["target_clock_ns"]
        # Prepared Innovus rows use the effective RTL width and zero for unused parameters.
        row.update(width=32.0, depth=0.0, addr_width=0.0, num_regs=0.0)
        for key in ("rtl_param_width", "rtl_param_depth", "generic_param_logic_depth_estimate",
                    "generic_param_average_fanout_estimate", "generic_param_total_cell_count",
                    "activity_toggles_per_bit_per_normalizer", "activity_active_dut_bit_fraction",
                    "activity_param_fanout_weighted_toggles_per_normalizer", "wns_ns"):
            row["g_" + key] = row[key]
        row["g_slog_tns"] = transform(actual["tns_ns"], "signed_log1p")
        row["g_log_violating_paths"] = transform(actual["violating_paths"], "log1p")
        row["g_sequential_fraction"] = actual["sequential_instances"] / actual["total_instances"]
        row["g_power_mw"] = actual["total_power_w"] * 1000
        row["g_log_power_mw"] = transform(row["g_power_mw"], "log")
        row["g_leakage_fraction"] = actual["leakage_power_w"] / actual["total_power_w"]
        netlist = self.genus_dir(upstream) / (self.design + "_mapped.v")
        if not netlist.is_file() or not netlist.stat().st_size:
            raise FileNotFoundError(f"Missing mapped Genus netlist: {netlist}")
        row["netlist_path"] = str(netlist)
        row["netlist_exists"] = 1
        row["sdc_path"] = ""  # use original Innovus experiment constraint writer
        return row

    def innovus_run(self, keys, rows, purpose):
        plan = self.root / f"innovus_{purpose}_plan.csv"
        raw = self.root / f"innovus_{purpose}_collected.csv"
        columns = [*INPUT_MAP, "design", "experiment_id", "run_id", "config_id", "config_type",
                   "top_module", "has_clock", "selection_role", "netlist_path", "netlist_exists", "sdc_path",
                   "core_utilization_pct", "aspect_ratio", "place_density", "opt_effort", "buffer_opt",
                   "route_timing_driven", "route_si_driven", "cts_target_skew_lvl", "cts_max_trans_lvl",
                   "cts_buffer_set", "total_instances", "area_um2", "wns_ns"]
        rows_csv(plan, [{c: rows[key][c] for c in columns} for key in keys])
        if any(not (self.innovus_runs / rows[key]["run_id"] / "status.txt").is_file() for key in keys):
            self.command([self.args.cadence_python, self.stage2 / "run_batch.py", "--plan", plan,
                          "--runs", self.innovus_runs, "--tcl", self.stage2 / "innovus_run.tcl", "--jobs", 1,
                          "--timeout", self.args.timeout], self.stage2)
        self.command([self.args.cadence_python, self.stage2 / "collect_results.py", plan, self.innovus_runs, raw], self.stage2)
        with raw.open(newline="", encoding="utf-8") as handle:
            measured = {r["config_id"]: r for r in csv.DictReader(handle)}
        outcomes = {}
        for key in keys:
            record = measured[key]
            if record["innovus_status"] != "PASS":
                raise RuntimeError(f"Innovus {key} did not complete: {record['innovus_status']}. See {raw}.")
            if record.get("params_not_applied"):
                raise RuntimeError(f"Innovus {key} has unapplied knobs: {record['params_not_applied']}. See {raw}.")
            fields = {}
            for target in self.models.load("innovus_assisted.joblib"):
                if target == "power_total_raw":
                    continue
                if record.get(target):
                    fields[target] = float(record[target])
            if record.get("power_total_raw"):
                scales = {"W": 1000, "mW": 1, "uW": .001, "nW": .000001}
                unit = record["power_unit_assumed"].replace("MW", "mW")
                if unit not in scales:
                    raise ValueError(f"Unexpected Innovus power unit: {unit}")
                fields["power_total_raw"] = float(record["power_total_raw"]) * scales[unit]
            outcomes[key] = fields
        return outcomes

    def innovus_stage(self, upstream, inputs, genus):
        rows = {key: self.innovus_row(inputs, genus, key, upstream, int(inputs["has_clock_signal"]))
                for key in self.models.spec["presets"]}
        netlist = Path(rows["A_baseline"]["netlist_path"])
        keys = [key for key in rows if key != "A_baseline"]
        outcome_exists = lambda key: (self.innovus_runs / rows[key]["run_id"] / "status.txt").exists()
        cold = {key: self.models.innovus(rows[key]) for key in keys}
        lock(self.root / "innovus_no_baseline_forecasts.json",
             {"upstream": upstream, "netlist_sha256": sha(netlist), "predictions": cold},
             any(outcome_exists(key) for key in rows))
        baseline = self.innovus_run(["A_baseline"], rows, "baseline")["A_baseline"]
        critical = {"setup_wns_ns", "wirelength_um", "power_total_raw", "drc_violations", "hold_wns_ns"}
        missing = critical - baseline.keys()
        if missing:
            raise RuntimeError(f"Innovus baseline is missing fields {sorted(missing)}. Verify the saved reports.")
        assisted = {key: self.models.innovus(rows[key], baseline) for key in keys}
        feasible = [key for key in keys if assisted[key].get("setup_wns_ns", -math.inf) >= 0
                    and assisted[key].get("hold_wns_ns", -math.inf) >= 0]
        pick = min(feasible, key=lambda key: assisted[key]["wirelength_um"]) if feasible else None
        requested = keys if self.args.all_innovus_alternatives else [pick or "A_shape"]
        lock(self.root / "innovus_baseline_forecasts.json",
             {"cold_sha256": sha(self.root / "innovus_no_baseline_forecasts.json"), "baseline": baseline,
              "predictions": assisted, "recommended": pick, "planned_measurements": requested},
             any(outcome_exists(key) for key in keys))
        outcomes = self.innovus_run(requested, rows, "alternatives")
        fixed_json(self.root / "innovus_actuals.json", outcomes)
        self.write_report()

    def write_report(self):
        build_report(self.root)


def fmt(value):
    return f"{value:.6g}" if finite(value) else "—"


def build_report(root):
    config = read_json(root / "case.json")
    groups = []
    report = ["# Cadence prospective validation", "", f"Design **{config['design']}**",
              f"Training design membership **{'seen' if config['training_membership'] else 'unseen in both datasets'}**",
              "", "Predictions were saved before tool results for the scored candidates. Reference runs supply inputs only.",
              "Absolute errors use the original measurement units. A live demo is a case study and does not establish a new cross-validation score."]
    strict = read_json(root / "genus_presynthesis_forecasts.json")
    reference = read_json(root / "genus_reference_forecasts.json")
    g_actual = read_json(root / "genus_actuals.json")
    nearest = strict["structure_check"]
    report.extend(["", "## Presynthesis comparability", "",
                   "Nearest same-clock-regime training designs by scaled generic size, depth and port counts.",
                   ", ".join(f"{r['design']} ({r['distance']:.2f})" for r in nearest["nearest"]),
                   "Features outside the span of training design medians: " +
                   (", ".join(nearest["outside_design_median_range"]) or "none"), "",
                   "## Genus", "", "Objective: minimize cell area with a predicted timing guard band.",
                   f"Presynthesis predictions locked at {strict['locked_utc']}.",
                   f"Reference-assisted predictions locked at {reference['locked_utc']}.",
                   f"Recommended setting: **{reference['recommended'] or 'none passed the guard band'}**.",
                   f"Materialized reference: 1.20 ns. Predicted guard band: {reference['margin_ns']} ns."])
    unmodeled_cells = reference.get("reference_cells_without_model_features", {})
    if unmodeled_cells:
        cells = ", ".join(f"{name} ({count})" for name, count in unmodeled_cells.items())
        report.append(f"Reference cells represented only in aggregate area and instance counts include {cells}.")
    report.extend(["", "| Candidate | Clock (ns) | Strict WNS | Assisted WNS | Actual WNS | Predicted area | Actual area |",
                   "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for key, actual in g_actual.items():
        held = reference["predictions"][key]
        report.append(f"| {key} | {SETTINGS[key]:.2f} | {fmt(strict['predictions'][key]['wns_ns'])} | "
                      f"{fmt(held['wns_ns'])} | {fmt(actual.get('wns_ns'))} | {fmt(held['area_um2'])} | "
                      f"{fmt(actual.get('area_um2'))} |")
    margin = reference["margin_ns"]
    best = min(((a["area_um2"], k) for k, a in g_actual.items() if a["wns_ns"] >= margin), default=None)
    if best:
        report.extend(["", f"Measured minimum area at the {margin:g} ns margin: **{best[1]}** ({best[0]:.4g} um²)."])
        pick = reference["recommended"]
        if pick and g_actual[pick]["wns_ns"] >= margin:
            report.append(f"Recommendation regret within the measured set: {g_actual[pick]['area_um2'] - best[0]:.4g} um².")
        elif pick:
            report.append("The recommended setting missed the measured slack margin.")
    groups.extend([("genus_presynthesis", strict["predictions"], g_actual),
                   ("genus_reference", reference["predictions"], g_actual)])
    if (root / "innovus_actuals.json").exists():
        cold = read_json(root / "innovus_no_baseline_forecasts.json")
        warm = read_json(root / "innovus_baseline_forecasts.json")
        actuals = read_json(root / "innovus_actuals.json")
        groups.extend([("innovus_no_baseline", cold["predictions"], actuals),
                       ("innovus_baseline_copy", {k: warm["baseline"] for k in actuals}, actuals),
                       ("innovus_one_baseline", warm["predictions"], actuals)])
        report.extend(["", "## Innovus", "",
                       f"Mapped input: **{cold['upstream']}**. Reference preset: **A_baseline**.",
                       f"Cold predictions locked at {cold['locked_utc']}. Assisted predictions locked at {warm['locked_utc']}.",
                       f"Shortest predicted wirelength among timing-feasible candidates: **{warm['recommended'] or 'no eligible candidate'}**.",
                       "Check actual setup, hold and DRC before accepting any result. Hold estimates can copy the baseline.",
                       "", "| Preset | Predicted wirelength | Actual wirelength | Setup WNS | Hold WNS | DRC | Measured feasible |",
                       "| --- | ---: | ---: | ---: | ---: | ---: | --- |"])
        feasible = {}
        for key, actual in actuals.items():
            flags = [actual.get(t) for t in ("setup_wns_ns", "hold_wns_ns", "drc_violations")]
            passed = all(finite(v) for v in flags) and flags[0] >= 0 and flags[1] >= 0 and flags[2] == 0
            if passed and finite(actual.get("wirelength_um")):
                feasible[key] = actual["wirelength_um"]
            report.append(f"| {key} | {fmt(warm['predictions'][key].get('wirelength_um'))} | "
                          f"{fmt(actual.get('wirelength_um'))} | " + " | ".join(map(fmt, flags)) +
                          f" | {'yes' if passed else 'no' if all(finite(v) for v in flags) else 'unverified'} |")
        if len(actuals) == len(warm["predictions"]) and feasible:
            best_key = min(feasible, key=feasible.get)
            report.extend(["", f"Measured feasible wirelength winner: **{best_key}**."])
            if warm["recommended"] in feasible:
                report.append(f"Recommendation regret within measured alternatives: {feasible[warm['recommended']] - feasible[best_key]:.4g} um.")
    entries = []
    for stage, predicted, measured in groups:
        for key, actual in measured.items():
            for target, value in predicted[key].items():
                y = actual.get(target)
                if not finite(y):
                    error, relative = None, None
                else:
                    error = abs(value - y)
                    relative = 100 * error / y if y > 0 and not target.endswith(("_ns", "_ps", "_pct")) else None
                entries.append(dict(workflow=stage, candidate=key, target=target, units=UNITS.get(target, "count"),
                                    predicted=value, actual=y, absolute_error=error, relative_error_pct=relative))
    rows_csv(root / "prediction_errors.csv", entries)
    report.extend(["", "## Absolute errors on the recommended settings", "",
                   "| Workflow | Candidate | Measure | Prediction | Measured | Absolute error | Unit |",
                   "| --- | --- | --- | ---: | ---: | ---: | --- |"])
    for e in entries:
        if e["target"] not in HEADLINES:
            continue
        if e["workflow"].startswith("genus") and e["candidate"] != (reference["recommended"] or "g_balanced"):
            continue
        if e["workflow"].startswith("innovus") and e["candidate"] != (warm["recommended"] or "A_shape"):
            continue
        report.append(f"| {e['workflow']} | {e['candidate']} | {e['target']} | {fmt(e['predicted'])} | "
                      f"{fmt(e['actual'])} | {fmt(e['absolute_error'])} | {e['units']} |")
    report.extend(["", "All measured candidate and target errors are in `prediction_errors.csv`.",
                   "Dashes indicate unavailable measurements. Check measured timing and DRC before accepting a setting."])
    (root / "validation_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def report_both(work):
    cases = [(key, work / key) for key in ID_MAP if (work / key / "prediction_errors.csv").is_file()]
    if len(cases) < 2:
        return
    entries = []
    report = ["# Cadence demo comparison", "",
              "Each case is evaluated independently on its measured candidates. "
              "These errors describe the two prospective tests.", "",
              "| Case | Workflow | Metric | Candidates measured | Mean absolute error | Units |",
              "| --- | --- | --- | ---: | ---: | --- |"]
    keep = {"wns_ns", "area_um2", "setup_wns_ns", "placement_density_pct", "power_total_raw", "wirelength_um", "cell_count"}
    for case, root in cases:
        with (root / "prediction_errors.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        entries.extend(dict(case=case, **row) for row in rows)
        groups = {}
        for row in rows:
            if row["target"] in keep and row["absolute_error"]:
                key = (row["workflow"], row["target"], row["units"])
                groups.setdefault(key, []).append(float(row["absolute_error"]))
        for (stage, target, unit), scores in sorted(groups.items()):
            report.append(f"| {case} | {stage} | {target} | {len(scores)} | {sum(scores) / len(scores):.6g} | {unit} |")
    report.extend(["", "Use `known/validation_report.md` and `unseen/validation_report.md` for timing feasibility, "
                   "candidate ranking and measurement lineage."])
    rows_csv(work / "all_prediction_errors.csv", entries)
    (work / "validation_summary.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True, help="Configured EDA project root")
    parser.add_argument("--work", type=Path, required=True, help="Separate directory for demo outputs")
    parser.add_argument("--case", choices=(*ID_MAP, "both"), default="both")
    parser.add_argument("--phase", choices=("prepare", "genus", "all", "report"), default="prepare")
    parser.add_argument("--cadence-python", default="python3")
    parser.add_argument("--yosys")
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--genus-margin", type=float, default=.10)
    parser.add_argument("--all-innovus-alternatives", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.genus_margin) or args.genus_margin < 0 or args.timeout <= 0:
        parser.error("Pass a finite nonnegative Genus margin and positive timeout.")
    for case in ID_MAP if args.case == "both" else [args.case]:
        args.case = case
        if args.phase == "report":
            build_report(args.work.resolve() / case)
            continue
        demo = Demo(args)
        demo.prepare()
        if args.phase in {"genus", "all"}:
            if not demo.runner.is_file():
                raise FileNotFoundError(demo.runner)
            upstream = demo.genus_stage()
            if args.phase == "all":
                demo.innovus_stage(*upstream)
    if args.phase != "prepare":
        report_both(args.work.resolve())


if __name__ == "__main__":
    main()
