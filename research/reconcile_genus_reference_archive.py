"""Rebuild affected frozen references from existing Genus artifacts only."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import followup_audit as audit
from followup_reference import EFFORTS, measured_area, run_folder

OUT = Path("results_pre_new_data")
KEY = ["design", "experiment_id"]
FOCUS = {"booth_multiplier", "wallace_multiplier", "hamming_encoder"}
ELAB = re.compile(r"^\s*elaborate(?:\s+-parameters\s+\{(.*?)\}\s+|\s+)(\w+)\s*$", re.M)
PARAM = re.compile(r"\{([A-Z][A-Z0-9_]*)\s+([^{}\s]+)\}")


def archived_identity(row) -> dict:
    path = run_folder(row, audit.PROJECT / "runs")
    config = json.loads((path / "experiment_config.json").read_text(encoding="utf-8-sig"))
    identity = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    fingerprint = (path / "config_fingerprint.sha256").read_text().strip()
    if hashlib.sha256(identity).hexdigest() != fingerprint:
        raise ValueError(f"Configuration fingerprint mismatch: {path}")
    if config["design"] != row.design or str(config["experiment_id"]) != str(row.experiment_id):
        raise ValueError(f"Configuration identity mismatch: {path}")
    observed = ELAB.findall((path / "genus.tcl").read_text(encoding="utf-8", errors="replace"))
    expected = {k: str(v) for k, v in config.items() if re.fullmatch("[A-Z][A-Z0-9_]*", k)}
    top = str(config.get("top_module") or row.design)
    if len(observed) != 1 or observed[0][1] != top or dict(PARAM.findall(observed[0][0])) != expected:
        raise ValueError(f"Archived Tcl elaboration does not agree with the config: {path}")
    for field, source in (("target_clock_ns", "target_clock"), ("clock_uncertainty_ns", "clock_uncertainty"),
                          ("input_delay_ns", "input_delay"), ("output_delay_ns", "output_delay"),
                          ("max_transition_ns", "max_transition"), ("max_fanout", "max_fanout")):
        if not np.isclose(float(getattr(row, field)), float(config[source]), rtol=0, atol=1e-7):
            raise ValueError(f"{field} differs from the input configuration: {path}")
    for field in ("library", *EFFORTS):
        if str(getattr(row, field)) != str(config[field]):
            raise ValueError(f"{field} differs from the input configuration: {path}")
    rtl_files = config.get("rtl_files") or [config["rtl_file"]]
    tcl = (path / "genus.tcl").read_text(encoding="utf-8", errors="replace")
    if any(not re.search(r"(?m)^\s*read_hdl\b.*[/\\]" + re.escape(Path(source).name) + r"\b", tcl)
           for source in rtl_files):
        raise ValueError(f"Archived Tcl did not read the expected RTL: {path}")
    signature = row.design + "|" + "|".join(f"{name}={value}" for name, value in sorted(expected.items()))
    return {"design": row.design, "experiment_id": row.experiment_id, "elaboration_key": signature,
            "rtl_files": "|".join(rtl_files), "top": top, "area_log": str(path / "area_extraction.log"),
            "config_file": str(path / "experiment_config.json"), "config_sha256": fingerprint,
            "archive_verified": True}


def restore_all_mapped_columns(data: pd.DataFrame, links: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Make the complete feature vocabulary from the measured reference reports."""
    linked = data[KEY].merge(links[KEY + ["reference_experiment_id"]], on=KEY, validate="one_to_one")
    unique = linked[["design", "reference_experiment_id"]].drop_duplicates().rename(
        columns={"reference_experiment_id": "experiment_id"})
    refs = unique.merge(data[KEY + ["total_instances", "area_um2"]], on=KEY, validate="one_to_one")
    if len(refs) != len(unique):
        raise ValueError("Some mapped reference IDs do not have a matching run.")
    mapped_rows = []
    for row in refs.itertuples(index=False):
        area_log = run_folder(row, audit.PROJECT / "runs") / "area_extraction.log"
        values = measured_area(area_log)
        if values["mapped_total_cell_instances"] != row.total_instances or not np.isclose(
            values["mapped_total_cell_area_um2"], row.area_um2, rtol=1e-6, atol=1e-4
        ):
            raise ValueError(f"Measured area or instance count disagrees with Genus row: {area_log}")
        mapped_rows.append({"design": row.design, "reference_experiment_id": row.experiment_id, **values})
    values = pd.DataFrame(mapped_rows).fillna(0)
    original_mapped = [name for name in data if name.startswith("mapped_")]
    recovered = sorted(set(values.columns) - set(original_mapped) - {"design", "reference_experiment_id"})
    expanded = linked.merge(values, on=["design", "reference_experiment_id"], validate="many_to_one")
    for name in original_mapped:
        if name not in expanded:
            expanded[name] = 0
    mapped = original_mapped + recovered
    mapped_frame = expanded[mapped].set_axis(data.index)
    if not np.array_equal(mapped_frame.filter(regex=r"^mapped_cells_").sum(axis=1),
                          mapped_frame.mapped_total_cell_instances):
        raise ValueError("Mapped cell type counts do not reconcile after regeneration.")
    rebuilt = pd.concat([data.drop(columns=original_mapped), mapped_frame], axis=1)
    rebuilt = rebuilt.reindex(columns=list(data) + recovered)
    rebuilt["activity_area_weighted_toggles_per_normalizer"] = (
        np.log1p(rebuilt.mapped_total_cell_area_um2) * rebuilt.activity_toggles_per_bit_per_normalizer
    )
    return rebuilt, recovered


def rebuild(out: Path) -> None:
    data = pd.read_csv(audit.OUTPUT / "genus_tns_corrected.csv")
    refs = pd.read_csv(audit.FEATURES / "reference_experiments_per_elaboration.csv")
    previous = pd.read_csv("results_existing_data_final/fixed-reference/genus_reference_links.csv")
    audit.require_unique(data, KEY, "Corrected Genus dataset")
    audit.require_unique(previous, KEY, "Previous Genus reference links")
    repair = pd.DataFrame([
        archived_identity(row) for row in data.loc[data.design.isin(FOCUS)].itertuples(index=False)
    ])
    unresolved = previous.loc[previous.link_candidates.ne(1), KEY]
    coverage = unresolved.merge(repair[KEY], on=KEY, validate="one_to_one", how="left", indicator=True)
    if not coverage["_merge"].eq("both").all():
        raise ValueError("Archive repair did not cover every previously unresolved row.")
    signatures = repair.groupby(["design", "elaboration_key"]).agg(
        rtl_set=("rtl_files", "nunique"), tops=("top", "nunique"))
    if signatures.gt(1).any().any():
        raise ValueError("Multiple RTL sources or tops share an elaboration key.")
    subset = data.merge(repair[KEY + ["elaboration_key", "area_log"]],
                        on=KEY, validate="one_to_one")
    repaired_maps, skipped_reports = [], []
    source_map = {}
    for (design, key), rows in subset.groupby(["design", "elaboration_key"]):
        median = float(rows.target_clock_ns.median())
        ordered = rows.assign(distance=(rows.target_clock_ns - median).abs(),
                              all_medium=rows[EFFORTS].eq("medium").all(axis=1)).sort_values(
            ["distance", "all_medium", "experiment_id"], ascending=[True, False, True], kind="stable",
        )
        # Keep verified historical references for unaffected, already matching elaborations.
        legacy = refs.loc[refs.design.eq(design) & refs.elaboration_key.eq(key)
                          & refs.reference_fallback_used.eq(0), "reference_experiment_id"].astype(str).tolist()
        ordered = ordered.assign(preferred=ordered.experiment_id.astype(str).isin(legacy)).sort_values(
            "preferred", ascending=False, kind="stable",
        )
        for row in ordered.itertuples(index=False):
            try:
                vector = measured_area(Path(row.area_log))
            except (ValueError, OSError, IndexError) as error:
                skipped_reports.append({"design": design, "experiment_id": row.experiment_id, "error": str(error)})
                continue
            if vector["mapped_total_cell_instances"] != row.total_instances:
                skipped_reports.append({"design": design, "experiment_id": row.experiment_id,
                                        "error": "Mapped cell count disagrees with saved Genus total instances."})
                continue
            if not np.isclose(vector["mapped_total_cell_area_um2"], row.area_um2, rtol=1e-6, atol=1e-4):
                skipped_reports.append({"design": design, "experiment_id": row.experiment_id,
                                        "error": "Mapped cell area disagrees with saved Genus area."})
                continue
            break
        else:
            raise ValueError(f"No verified mapped reference from the same elaboration: {key}")
        source_map[(design, key)] = row.experiment_id
        repaired_maps.append({
            "design": design, "elaboration_key": key, "reference_elaboration_key": key,
            "reference_experiment_id": row.experiment_id, "reference_target_clock_ns": row.target_clock_ns,
            "elaboration_valid_run_count": len(rows), "reference_source_run_count": len(rows),
            "generic_param_total_cell_count": np.nan,
            "reference_fallback_used": 0, "reference_fallback_reason": "",
        })
    map_frame = pd.concat([refs.loc[~refs.design.isin(FOCUS)], pd.DataFrame(repaired_maps)], ignore_index=True)
    audit.require_unique(map_frame, ["design", "elaboration_key"], "Repaired Genus map")
    repair["reference_experiment_id"] = [
        source_map[(design, key)] for design, key in zip(repair.design, repair.elaboration_key)
    ]
    repair["reference_fallback_used"] = 0
    original = previous[KEY + ["elaboration_key", "historical_reference_id", "historical_fallback"]]
    untouched = original.loc[~original.design.isin(FOCUS)].rename(
        columns={"historical_reference_id": "reference_experiment_id",
                 "historical_fallback": "reference_fallback_used"})
    link_cols = KEY + ["elaboration_key", "reference_experiment_id", "reference_fallback_used"]
    links = pd.concat([untouched[link_cols], repair[link_cols]], ignore_index=True)
    audit.require_unique(links, KEY, "Repaired row manifest")
    if len(links) != len(data) or links[link_cols].isna().any().any():
        raise ValueError("Repaired row manifest must cover every Genus row.")
    data, new_cells = restore_all_mapped_columns(data, links)
    # Keep the measured feature copy separate from stale Yosys proxies.
    banned = [name for name in data if name.startswith(("generic_param_", "activity_param_fanout_"))]
    data = data.drop(columns=banned)
    from genus_ml_experiment import load_reference_experiments
    out.mkdir(parents=True, exist_ok=True)
    map_path = out / "genus_reference_map_reconciled.csv"
    map_frame.to_csv(map_path, index=False)
    reference_ids = load_reference_experiments(map_path, data, *KEY)
    repair.merge(original, on=KEY, validate="one_to_one", suffixes=("", "_old")).to_csv(
        out / "genus_archive_reconciliation.csv", index=False,
    )
    links.to_csv(out / "genus_reference_row_manifest.csv", index=False)
    pd.DataFrame(repaired_maps).to_csv(out / "genus_repaired_groups.csv", index=False)
    pd.DataFrame(skipped_reports, columns=KEY + ["error"]).to_csv(out / "genus_reference_report_skips.csv", index=False)
    data.to_csv(out / "genus_reconciled_without_stale_yosys.csv", index=False)
    summary = {
        "rows": len(data), "designs": int(data.design.nunique()),
        "previously_unlinked_resolved": len(unresolved), "archive_verified_rows": len(repair),
        "verified_groups": len(repaired_maps), "reference_experiments": sum(map(len, reference_ids.values())),
        "removed_parameterized_proxy_columns": banned, "added_mapped_cell_columns": new_cells,
    }
    (out / "genus_reconciliation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    rebuild(parser.parse_args().output)
