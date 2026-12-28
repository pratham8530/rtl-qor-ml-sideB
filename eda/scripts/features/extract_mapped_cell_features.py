"""Extract fixed per-design mapped-cell features from reference area logs.

The selected mapped netlist is deliberately frozen per design.  These features
must never be calculated from the same experiment whose QoR is being predicted.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from common import add_common_paths, choose_references, load_dataset, safe_feature_name, write_skips


ROW = re.compile(r"^([A-Za-z][A-Za-z0-9_$]*)\s+(\d+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)$")


def parse_area_log(path: Path) -> dict[str, object]:
    text = path.read_text(errors="replace")
    if "STATUS                  : PASS" not in text:
        raise ValueError("area extraction did not report PASS")
    netlist = re.search(r"Netlist instances\s*:\s*(\d+)", text)
    lef = re.search(r"LEF-mapped instances\s*:\s*(\d+)", text)
    total = re.search(r"Mapped cells total\s*:\s*(\d+)", text)
    area = re.search(r"TOTAL CELL AREA\s*:\s*([0-9.eE+-]+)\s+um\^2", text)
    if not all((netlist, lef, total, area)):
        raise ValueError("missing required area-log summary fields")
    counts: Counter[str] = Counter()
    in_table = False
    for raw in text.splitlines():
        line = raw.strip()
        if line == "CELL AREA BREAKDOWN":
            in_table = True
            continue
        if in_table and line.startswith("SEQUENTIAL AREA"):
            break
        if not in_table:
            continue
        match = ROW.match(line)
        if match:
            counts[match.group(1)] += int(match.group(2))
    if not counts:
        raise ValueError("no cell rows parsed")
    netlist_count, lef_count, total_count = (int(x.group(1)) for x in (netlist, lef, total))
    if netlist_count != lef_count or lef_count != total_count or sum(counts.values()) != total_count:
        raise ValueError(
            f"inconsistent counts: netlist={netlist_count}, lef={lef_count}, "
            f"total={total_count}, parsed={sum(counts.values())}"
        )
    sequential = sum(count for name, count in counts.items() if name.upper().startswith(("DFF", "EDFF", "SDFF", "TLAT", "LAT", "LATCH")))
    return {
        "counts": counts,
        "mapped_total_cell_instances": total_count,
        "mapped_total_cell_area_um2": float(area.group(1)),
        "mapped_sequential_cell_instances": sequential,
        "mapped_combinational_cell_instances": total_count - sequential,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_paths(parser)
    args = parser.parse_args()
    dataset = load_dataset(args.dataset)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    references, selection_warnings = choose_references(dataset, args.runs_dir, require_area_log=True)
    skips: list[dict[str, str]] = [{"key": "reference_selection", "reason": warning} for warning in selection_warnings]
    output: list[dict[str, object]] = []
    for _, ref in references.iterrows():
        log_path = args.runs_dir / ref.reference_experiment_id / "area_extraction.log"
        try:
            parsed = parse_area_log(log_path)
        except (OSError, ValueError) as error:
            skips.append({"key": ref.design, "reason": f"{log_path}: {error}"})
            continue
        row = ref.to_dict()
        row.update({key: value for key, value in parsed.items() if key != "counts"})
        for cell, count in parsed["counts"].items():
            row[f"mapped_cells_{safe_feature_name(cell)}"] = count
        output.append(row)
    frame = pd.DataFrame(output).fillna(0)
    frame.to_csv(args.output_dir / "mapped_cell_features.csv", index=False)
    references.to_csv(args.output_dir / "reference_experiments.csv", index=False)
    write_skips(args.output_dir / "mapped_cell_features_skipped.csv", skips)
    print(f"wrote {len(frame)} design rows; skipped {len(skips)} items")


if __name__ == "__main__":
    main()
