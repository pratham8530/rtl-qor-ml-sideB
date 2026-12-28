"""Prepare verified Genus labels and audit Innovus inputs without fitting models."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1] / "private" / "eda"
DOWNLOADS = PROJECT.parent
FEATURES = PROJECT / "datasets" / "features"
GENUS = FEATURES / "genus_dataset_1733_with_parameterized_rtl_and_richer_vcd_features.csv"
REFRESH = DOWNLOADS / "dataset_28_designs.csv"
INNOVUS = DOWNLOADS / "innovus_train_main_800.csv"
ANCHORS = DOWNLOADS / "innovus_dataset_anchors_final.csv"
OUTPUT = Path("results_targeted_followup")
KEY = ["design", "experiment_id", "config_id"]
NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
QOR_TOTAL = re.compile(rf"^\s*Total\s+({NUM})\s+(\d+)\s*$", re.M)
FOCUS = {"async_fifo", "fifo", "axi_lite_slave", "mac"}
TIMING_LINE = re.compile(
    r"\b(?:WNS|TNS|Slack\s+Time|No\s+(?:timing\s+)?paths|unconstrained|Path\s+\d+:)\b",
    re.I,
)


def require_unique(frame: pd.DataFrame, key: list[str], name: str) -> None:
    if frame[key].isna().any().any() or frame.duplicated(key).any():
        raise ValueError(f"{name} has missing or duplicate keys: {key}")


def genus_tns_audit(data_path: Path, refresh_path: Path, runs: Path, out: Path) -> None:
    data = pd.read_csv(data_path)
    key = KEY[:2]
    require_unique(data, key, "Current Genus dataset")
    refresh = pd.read_csv(refresh_path, usecols=key + ["tns_ns"])
    require_unique(refresh, key, "Corrected Genus refresh")
    current = data.merge(refresh.rename(columns={"tns_ns": "refresh_tns_ns"}),
                         on=key, how="left", validate="one_to_one")
    report_tns, report_paths, report_files = [], [], []
    for row in current.itertuples():
        folder_names = [str(row.experiment_id)]
        if not folder_names[0].startswith(f"{row.design}_"):
            folder_names.insert(0, f"{row.design}_{row.experiment_id}")
        files = [runs / name / "reports" / "qor_final.rpt" for name in folder_names]
        file = next((f for f in files if f.is_file()), None)
        matches = []
        if file:
            report = file.read_text(encoding="utf-8", errors="replace")
            timing = re.split(r"^\s*Instance Count\s*$", report, maxsplit=1, flags=re.M)[0]
            matches = QOR_TOTAL.findall(timing) if "Violating" in timing and "TNS" in timing else []
        tns_ps, count = matches[0] if len(matches) == 1 else (np.nan, np.nan)
        report_tns.append(float(tns_ps) / 1000.0)
        report_paths.append(float(count))
        report_files.append(str(file) if file else "")
    current["report_tns_ns"] = report_tns
    current["report_violating_paths"] = report_paths
    current["report_file"] = report_files
    old = current.tns_ns.to_numpy(dtype=float)
    refresh_ns = current.refresh_tns_ns.to_numpy(dtype=float)
    reported = current.report_tns_ns.to_numpy(dtype=float)
    report_count_matches = current.report_violating_paths.eq(current.violating_paths).to_numpy()
    from_refresh = (old < 0) & np.isclose(old / 1000, refresh_ns, rtol=1e-7, atol=1e-9)
    from_report = (old < 0) & report_count_matches & np.isclose(old / 1000, reported, rtol=1e-7, atol=1e-9)
    conflict = from_refresh & report_count_matches & np.isfinite(reported) & (
        ~np.isclose(refresh_ns, reported, rtol=1e-7, atol=1e-9)
    )
    confirmed = (from_refresh | from_report) & ~conflict
    flagged_bound = (current.wns_ns < 0) & (current.violating_paths > 0) & (
        np.abs(old) > 10 * current.wns_ns.abs() * current.violating_paths
    )
    unresolved = conflict | (flagged_bound.to_numpy() & ~confirmed)
    current["decision"] = np.select(
        [unresolved, confirmed, report_count_matches & np.isclose(old, reported, rtol=1e-7, atol=1e-9)],
        ["review", "convert_ps_to_ns", "matches_report"], default="unchanged_unverified",
    )
    current["corrected_tns_ns"] = np.where(confirmed, old / 1000, old)
    current[key + ["tns_ns", "refresh_tns_ns", "report_tns_ns", "violating_paths",
                   "report_violating_paths", "report_file", "decision", "corrected_tns_ns"]].to_csv(
        out / "genus_tns_audit.csv", index=False,
    )
    print(current.groupby(["design", "decision"]).size().unstack(fill_value=0).to_string(), flush=True)
    if unresolved.any():
        raise ValueError(f"{unresolved.sum()} TNS rows require review. A training copy was not written.")
    data["tns_ns"] = current.corrected_tns_ns.to_numpy()
    if "tns_ps" in data:
        data.loc[confirmed, "tns_ps"] = data.loc[confirmed, "tns_ns"] * 1000
    data.to_csv(out / "genus_tns_corrected.csv", index=False)
    print(f"Corrected {confirmed.sum()} values across {data.design.nunique()} designs. "
          f"{current.decision.eq('unchanged_unverified').sum()} rows lack exact report agreement "
          "and were left as supplied.", flush=True)


def timing_audit(data: pd.DataFrame, roots: list[Path], out: Path) -> None:
    rows = []
    for row in data[data.design.isin(FOCUS)].itertuples():
        folders = [root / str(row.run_id) for root in roots]
        folder = next((path for path in folders if (path / "constraints.sdc").is_file()),
                      next((path for path in folders if path.is_dir()), folders[0]))
        sdc = folder / "constraints.sdc"
        commands = sdc.read_text(encoding="utf-8", errors="replace").splitlines() if sdc.is_file() else []
        clock_lines = [line.strip() for line in commands if line.lstrip().startswith(
            ("create_clock", "create_generated_clock", "set_clock_uncertainty", "set_input_delay",
             "set_output_delay", "set_false_path", "set_clock_groups"))]
        report_candidates = [folder / "summary.rpt", folder / "timing.rpt"]
        setup_dir = folder / "rpt_setup"
        if setup_dir.is_dir():
            report_candidates += sorted(path for path in setup_dir.iterdir() if path.is_file())
        evidence = []
        for report in report_candidates:
            if report.is_file():
                lines = report.read_text(encoding="utf-8", errors="replace").splitlines()
                matches = [(index, line) for index, line in enumerate(lines, 1) if TIMING_LINE.search(line)]
                evidence.extend(f"{report.name} L{index}: {line.strip()}" for index, line in matches[:12])
        periods = [float(period) for line in clock_lines if line.startswith("create_clock")
                   for period in re.findall(rf"(?:^|\s)-period\s+({NUM})(?=\s|$)", line)]
        rows.append({
            "design": row.design, "experiment_id": row.experiment_id, "run_id": row.run_id,
            "config_id": row.config_id, "has_clock": row.has_clock, "clock_ns": row.target_clock_ns,
            "genus_wns_ns": row.wns_ns, "setup_wns_ns": row.setup_wns_ns,
            "setup_tns_ns": row.setup_tns_ns, "setup_violating_paths": row.setup_violating_paths,
            "report_dir": str(folder), "sdc_available": sdc.is_file(),
            "setup_evidence_available": bool(evidence),
            "sdc_create_clock_periods": " | ".join(map(str, periods)),
            "one_sdc_period_disagrees_with_csv": (
                not np.isclose(periods[0], row.target_clock_ns, rtol=0, atol=1e-6)
                if len(periods) == 1 else None
            ),
            "genus_innovus_wns_sign_differs": (row.wns_ns < 0) != (row.setup_wns_ns < 0),
            "sdc_commands": " | ".join(clock_lines), "timing_evidence": " | ".join(evidence),
        })
    result = pd.DataFrame(rows)
    result.to_csv(out / "innovus_timing_audit.csv", index=False)
    if not result.empty:
        print(result.groupby("design").agg(rows=("run_id", "size"), sdc=("sdc_available", "sum"),
                                           reports=("setup_evidence_available", "sum")).to_string(), flush=True)


def reconcile(data: pd.DataFrame, anchors: pd.DataFrame, out: Path) -> None:
    require_unique(data, KEY, "Innovus training rows")
    require_unique(anchors, KEY, "Innovus anchor rows")
    join = data[KEY + ["run_id"]].merge(anchors[KEY + ["run_id", "innovus_status"]],
                                        on=KEY, how="outer", indicator="coverage",
                                        suffixes=("_train", "_anchor"), validate="one_to_one")
    run_id_counts = anchors["run_id"].value_counts()
    unique_anchors = anchors[anchors["run_id"].map(run_id_counts).eq(1)].set_index("run_id")
    unmatched_train = join.coverage.eq("left_only")
    for column in KEY:
        join.loc[unmatched_train, f"anchor_{column}_from_run_id"] = (
            join.loc[unmatched_train, "run_id_train"].map(unique_anchors[column])
        )
    join.to_csv(out / "innovus_anchor_reconciliation.csv", index=False)
    anchors = anchors.assign(passed=anchors.innovus_status.eq("PASS"),
                             timeout=anchors.innovus_status.eq("SKIPPED_TIMEOUT"))
    coverage = anchors.groupby(["design", "experiment_id"]).agg(
        planned=("config_id", "nunique"), passed=("passed", "sum"), timeout=("timeout", "sum"),
    ).reset_index()
    coverage["missing_successes"] = coverage.planned - coverage.passed
    coverage.to_csv(out / "innovus_anchor_group_coverage.csv", index=False)
    print("Join by design, experiment, config:", join.coverage.value_counts().to_dict(), flush=True)
    print("Anchor status:", anchors.innovus_status.value_counts().to_dict(), flush=True)
    print("Anchor pass counts per experiment:", coverage.passed.value_counts().sort_index().to_dict(), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=["genus-tns", "innovus-timing", "innovus-anchors"])
    parser.add_argument("--genus", type=Path, default=GENUS)
    parser.add_argument("--refresh", type=Path, default=REFRESH)
    parser.add_argument("--innovus", type=Path, default=INNOVUS)
    parser.add_argument("--anchors", type=Path, default=ANCHORS)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--innovus-runs", type=Path, action="append",
                        help="Additional or alternate Innovus run root. Repeat for more than one.")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.check == "genus-tns":
        genus_tns_audit(args.genus, args.refresh, args.project / "runs", args.output)
    else:
        data = pd.read_csv(args.innovus)
        if args.check == "innovus-timing":
            roots = args.innovus_runs or [args.project / "innovus_stage2" / "runs_all"]
            timing_audit(data, roots, args.output)
        else:
            reconcile(data, pd.read_csv(args.anchors), args.output)


if __name__ == "__main__":
    main()
