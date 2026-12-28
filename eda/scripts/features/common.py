"""Shared utilities for leakage-safe Genus feature extraction scripts."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = REPO_ROOT / "datasets" / "raw" / "genus_dataset.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "datasets" / "features"


def add_common_paths(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--runs-dir", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--rtl-dir", type=Path, default=REPO_ROOT / "rtl")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    frame = pd.read_csv(path, dtype={"experiment_id": str, "design": str})
    required = {
        "experiment_id", "design", "target_clock_ns",
        "synth_generic_effort", "synth_map_effort", "synth_opt_effort",
    }
    absent = required - set(frame.columns)
    if absent:
        raise ValueError(f"Dataset is missing required columns: {sorted(absent)}")
    if frame.experiment_id.duplicated().any():
        raise ValueError("experiment_id must be unique")
    return frame


def safe_feature_name(cell_name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", cell_name.lower()).strip("_")


def all_medium(row: pd.Series) -> bool:
    return all(str(row[column]).strip().lower() == "medium" for column in (
        "synth_generic_effort", "synth_map_effort", "synth_opt_effort"
    ))


def choose_references(
    dataset: pd.DataFrame,
    runs_dir: Path,
    require_area_log: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Apply the user-approved median-clock reference selection rule.

    Within each equal-distance group, medium/medium/medium candidates precede
    other candidates; IDs then break ties. Candidates without the required area
    log are skipped, with the substitution recorded for auditability.
    """
    selected: list[dict[str, object]] = []
    warnings: list[str] = []
    for design, rows in dataset.groupby("design", sort=True):
        candidate_rows = rows.copy()
        median_clock = float(candidate_rows.target_clock_ns.median())
        candidate_rows["_distance"] = (
            candidate_rows.target_clock_ns.astype(float) - median_clock
        ).abs()
        candidate_rows["_medium"] = candidate_rows.apply(all_medium, axis=1)
        candidate_rows = candidate_rows.sort_values(
            ["_distance", "_medium", "experiment_id"],
            ascending=[True, False, True],
            kind="stable",
        )

        first_id = str(candidate_rows.iloc[0].experiment_id)
        chosen = None
        for _, candidate in candidate_rows.iterrows():
            area_log = runs_dir / str(candidate.experiment_id) / "area_extraction.log"
            if not require_area_log or area_log.is_file():
                chosen = candidate
                break
        if chosen is None:
            warnings.append(f"{design}: no candidate has area_extraction.log")
            continue
        chosen_id = str(chosen.experiment_id)
        substitution = chosen_id != first_id
        if substitution:
            warnings.append(
                f"{design}: selected {chosen_id} instead of {first_id} because "
                "the earlier reference candidate lacked area_extraction.log"
            )
        selected.append({
            "design": design,
            "reference_experiment_id": chosen_id,
            "reference_target_clock_ns": float(chosen.target_clock_ns),
            "design_median_target_clock_ns": median_clock,
            "reference_all_efforts_medium": int(bool(chosen["_medium"])),
            "reference_area_log_substitution": int(substitution),
        })
    return pd.DataFrame(selected), warnings


def write_skips(path: Path, rows: list[dict[str, str]]) -> None:
    pd.DataFrame(rows, columns=["key", "reason"]).to_csv(path, index=False)
