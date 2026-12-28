"""Extract fixed per-design generic logic-depth estimates using Yosys.

This intentionally consumes only raw RTL. It never reads Genus reports or a
mapped netlist, so the output is a design-level pre-synthesis proxy.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import pandas as pd

from common import REPO_ROOT, add_common_paths, choose_references, load_dataset, write_skips


DEPTH_PATTERNS = (
    re.compile(r"Longest topological path.*?(?:length\s*(?:=|:)?\s*)(\d+)", re.I),
    re.compile(r"Longest topological path.*?(\d+)\s+cells", re.I),
)


def find_depth(output: str) -> int:
    for pattern in DEPTH_PATTERNS:
        match = pattern.search(output)
        if match:
            return int(match.group(1))
    raise ValueError("Yosys ltp output did not contain a recognizable path length")


def resolve_yosys(native_yosys: str | None) -> str | None:
    if native_yosys:
        return native_yosys
    if (REPO_ROOT / ".tools" / "yowasp-yosys" / "yowasp_yosys").is_dir():
        return "__workspace_yowasp__"
    return None


def parse_generic_fanout(json_file: Path) -> tuple[float, int]:
    """Return mean and max fanout from a generic Yosys top-module graph."""
    document = json.loads(json_file.read_text())
    module = next(iter(document["modules"].values()))
    drivers: set[int] = set()
    sinks: dict[int, int] = defaultdict(int)

    def net_bits(bits: list[object]) -> list[int]:
        return [bit for bit in bits if isinstance(bit, int)]

    for port in module["ports"].values():
        bits = net_bits(port["bits"])
        if port["direction"] in {"input", "inout"}:
            drivers.update(bits)
        if port["direction"] in {"output", "inout"}:
            for bit in bits:
                sinks[bit] += 1
    for cell in module["cells"].values():
        directions = cell.get("port_directions", {})
        for port_name, bits in cell["connections"].items():
            direction = directions.get(port_name)
            live_bits = net_bits(bits)
            if direction in {"output", "inout"}:
                drivers.update(live_bits)
            if direction in {"input", "inout"}:
                for bit in live_bits:
                    sinks[bit] += 1
    fanouts = [sinks[bit] for bit in drivers if sinks[bit] > 0]
    if not fanouts:
        raise ValueError("generic netlist did not contain driven sink nets")
    return sum(fanouts) / len(fanouts), max(fanouts)


def config_path(configs_dir: Path, design: str, experiment_id: str) -> Path:
    candidates = (configs_dir / design / f"{experiment_id}.json", configs_dir / f"{experiment_id}.json")
    return next((path for path in candidates if path.is_file()), candidates[0])


def sources_from_config(config: dict, rtl_dir: Path, design: str) -> tuple[list[Path], str]:
    values = config.get("rtl_files") or ([config["rtl_file"]] if config.get("rtl_file") else [str(rtl_dir / f"{design}.v")])
    paths = [Path(value) if Path(value).is_absolute() else REPO_ROOT / value for value in values]
    absent = [str(path) for path in paths if not path.is_file()]
    if absent:
        raise FileNotFoundError("RTL source(s) missing: " + ", ".join(absent))
    return paths, str(config.get("top_module") or design)


def run_yosys(yosys: str, rtl_files: list[Path], top_module: str, json_file: Path) -> tuple[int, str]:
    # simplemap provides a technology-neutral internal gate basis. ltp then
    # reports longest topological depth after generic mapping, excluding FFs.
    # This avoids a foundry library and also works with the bundled WASM Yosys,
    # whose sandbox cannot spawn Yosys's external ABC helper process.
    # Yosys command syntax treats single quotes literally. RTL paths in this
    # project contain no whitespace, so an unquoted normalized path is safest.
    quoted = " ".join(str(path).replace("\\", "/") for path in rtl_files)
    json_path = str(json_file).replace("\\", "/")
    script = (
        f"read_verilog -sv {quoted}; hierarchy -top {top_module}; proc; opt; "
        "techmap; opt; simplemap; opt; clean; "
        f"write_json {json_path}; ltp -noff"
    )
    if yosys == "__workspace_yowasp__":
        package_path = REPO_ROOT / ".tools" / "yowasp-yosys"
        launcher = (
            "import sys; "
            f"sys.path.insert(0, r'{package_path}'); "
            "import yowasp_yosys; "
            "sys.exit(yowasp_yosys.run_yosys(sys.argv[1:]))"
        )
        command = [sys.executable, "-c", launcher, "-p", script]
    else:
        command = [yosys, "-p", script]
    completed = subprocess.run(command, text=True, capture_output=True, check=False)
    transcript = completed.stdout + completed.stderr
    if completed.returncode:
        raise RuntimeError(f"Yosys returned {completed.returncode}: {transcript[-1200:]}")
    return find_depth(transcript), transcript


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_paths(parser)
    parser.add_argument("--configs-dir", type=Path, default=REPO_ROOT / "configs" / "generated")
    parser.add_argument("--yosys", default=None, help="Path to a native Yosys executable")
    args = parser.parse_args()
    dataset = load_dataset(args.dataset)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Reuse exactly the Task-A reference selection rule and expose its audit
    # fields even though the depth calculation itself reads only raw RTL.
    references, selection_warnings = choose_references(dataset, args.runs_dir, require_area_log=True)
    skips: list[dict[str, str]] = [{"key": "reference_selection", "reason": warning} for warning in selection_warnings]
    rows: list[dict[str, object]] = []
    yosys = resolve_yosys(args.yosys or shutil.which("yosys"))
    if not yosys:
        skips.extend({"key": design, "reason": "Yosys executable not found; pass --yosys PATH"} for design in references.design)
    else:
        for _, reference in references.iterrows():
            design = str(reference.design)
            try:
                config = json.loads(config_path(args.configs_dir, design, str(reference.reference_experiment_id)).read_text())
                rtl_files, top_module = sources_from_config(config, args.rtl_dir, design)
                with tempfile.TemporaryDirectory(dir=args.output_dir) as temporary_dir:
                    json_file = Path(temporary_dir) / f"{design}_generic.json"
                    depth, _ = run_yosys(yosys, rtl_files, top_module, json_file)
                    average_fanout, max_fanout = parse_generic_fanout(json_file)
            except (OSError, RuntimeError, ValueError) as error:
                skips.append({"key": design, "reason": str(error)})
                continue
            row = reference.to_dict()
            row["generic_logic_depth_estimate"] = depth
            row["generic_average_fanout_estimate"] = average_fanout
            row["generic_max_fanout_estimate"] = max_fanout
            rows.append(row)
    pd.DataFrame(rows).to_csv(args.output_dir / "generic_logic_depth_features.csv", index=False)
    write_skips(args.output_dir / "generic_logic_depth_features_skipped.csv", skips)
    print(f"wrote {len(rows)} design rows; skipped {len(skips)} items")


if __name__ == "__main__":
    main()
