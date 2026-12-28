"""Extract leak-proof config parameters and parameter-elaborated Yosys features."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from parameter_vocabulary import (
    DERIVED_PARAMETERS,
    FEATURE_PARAMETERS,
    PARAMETER_VOCABULARY,
    validate_parameter_names,
)

from common import REPO_ROOT, add_common_paths, load_dataset, write_skips
from extract_generic_logic_depth import find_depth, parse_generic_fanout, resolve_yosys


RTL_PARAMETER_NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")


def config_path(configs_dir: Path, design: str, experiment_id: str) -> Path:
    """Locate a generated config without encoding any design-name exception."""
    candidates = [configs_dir / design / f"{experiment_id}.json", configs_dir / f"{experiment_id}.json"]
    found = next((path for path in candidates if path.is_file()), None)
    if found is not None:
        return found
    # Tagged campaigns live below configs/generated/<design>/<campaign>/.
    # Search only this design's subtree so historic flat layouts stay cheap.
    design_dir = configs_dir / design
    if design_dir.is_dir():
        found = next(iter(design_dir.glob("*/{}.json".format(experiment_id))), None)
        if found is not None:
            return found
    return candidates[0]


def read_config(path: Path, design: str, experiment_id: str) -> dict:
    config = json.loads(path.read_text())
    if config.get("design") != design or str(config.get("experiment_id")) != experiment_id:
        raise ValueError("configuration identity does not match dataset row")
    return config


def elaboration_values(config: dict) -> dict[str, object]:
    """Return every supported elaboration input and reject unknown names.

    Top-level generated configurations represent RTL parameters directly.  A
    silent drop here makes a row look like the default elaboration, which is
    exactly the error this validator prevents.  ``POLY`` may be a Verilog
    literal string; it remains an elaboration input but not a model feature.
    """
    names = {str(name) for name in config if RTL_PARAMETER_NAME.fullmatch(str(name))}
    validate_parameter_names(names, "generated experiment configuration")
    values: dict[str, object] = {}
    for name in sorted(names):
        value = config[name]
        if name in FEATURE_PARAMETERS:
            if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"invalid {name}={value!r}")
            values[name] = int(value)
        elif name == "INDEX_WIDTH":
            if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"invalid {name}={value!r}")
            values[name] = int(value)
        elif name == "POLY":
            if not isinstance(value, (int, float, str)) or isinstance(value, bool) or value in ("", 0):
                raise ValueError(f"invalid {name}={value!r}")
            values[name] = value
    return values


# Compatibility for existing preflight scripts.  It now has the same strict
# vocabulary semantics as the extractor rather than accepting arbitrary names.
parameter_values = elaboration_values


def signature(design: str, values: dict[str, object]) -> str:
    return design + "|" + "|".join(f"{key}={values[key]}" for key in sorted(values))


def module_stats(document: dict, design: str) -> dict[str, float | int]:
    modules = document.get("modules", {})
    module = modules.get(design)
    if module is None:
        module = next(iter(modules.values()))
    cells = module.get("cells", {})
    types = [str(cell.get("type", "")).upper() for cell in cells.values()]
    seq = sum("DFF" in cell_type or "LATCH" in cell_type for cell_type in types)
    bits = {
        bit for net in module.get("netnames", {}).values()
        for bit in net.get("bits", []) if isinstance(bit, int)
    }
    ports = module.get("ports", {})
    def port_bits(direction: str) -> int:
        return sum(
            sum(isinstance(bit, int) for bit in port.get("bits", []))
            for port in ports.values() if port.get("direction") == direction
        )
    return {
        "generic_param_total_cell_count": len(cells),
        "generic_param_sequential_cell_count": seq,
        "generic_param_combinational_cell_count": len(cells) - seq,
        "generic_param_elaborated_wire_bit_count": len(bits),
        "generic_param_input_port_bit_count": port_bits("input"),
        "generic_param_output_port_bit_count": port_bits("output"),
    }


def premap_stats(document: dict, design: str) -> dict[str, int]:
    modules = document.get("modules", {})
    module = modules.get(design) or next(iter(modules.values()))
    types = [str(cell.get("type", "")).lower() for cell in module.get("cells", {}).values()]
    arithmetic = ("$add", "$sub", "$mul", "$div", "$mod", "$neg", "$pow")
    compare = ("$eq", "$ne", "$lt", "$le", "$gt", "$ge", "$eqx", "$nex")
    memory_bits = 0
    for cell in module.get("cells", {}).values():
        if str(cell.get("type", "")).lower() != "$mem_v2":
            continue
        params = cell.get("parameters", {})
        def number(key: str) -> int:
            raw = str(params.get(key, "0"))
            return int(raw, 2) if set(raw) <= {"0", "1"} else int(raw)
        memory_bits += number("SIZE") * number("WIDTH")
    return {
        "generic_param_mux_cell_count": sum("$mux" in item or "$pmux" in item for item in types),
        "generic_param_arithmetic_cell_count": sum(any(key in item for key in arithmetic) for item in types),
        "generic_param_comparison_cell_count": sum(any(key in item for key in compare) for item in types),
        "generic_param_memory_bit_count": memory_bits,
    }


def rtl_sources(config: dict, fallback_dir: Path, design: str) -> tuple[list[Path], str]:
    values = config.get("rtl_files") or ([config["rtl_file"]] if config.get("rtl_file") else [str(fallback_dir / f"{design}.v")])
    root = REPO_ROOT
    paths = [Path(item) if Path(item).is_absolute() else root / item for item in values]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("RTL source(s) missing: " + ", ".join(missing))
    return paths, str(config.get("top_module") or design)


def run_yosys_commands(yosys: str | list[str], commands: list[str]) -> str:
    if yosys == "__workspace_yowasp__":
        package_path = REPO_ROOT / ".tools" / "yowasp-yosys"
        launcher = (
            "import sys; "
            f"sys.path.insert(0, r'{package_path}'); "
            "import yowasp_yosys; "
            "sys.exit(yowasp_yosys.run_yosys(sys.argv[1:]))"
        )
        command = [sys.executable, "-c", launcher]
    else:
        command = [yosys] if isinstance(yosys, str) else yosys
    process = subprocess.run(command + ["-p", "; ".join(commands)], text=True, capture_output=True)
    if process.returncode:
        raise RuntimeError(process.stderr[-1000:].strip() or process.stdout[-1000:].strip())
    return process.stdout


def read_default_parameters(
    yosys: str | list[str], rtl: list[Path], top_module: str, design: str, work: Path,
) -> dict[str, int]:
    """Read the model's numeric feature parameters from the elaborated top."""
    with TemporaryDirectory(dir=work) as directory:
        output = Path(directory) / "defaults.json"
        run_yosys_commands(yosys, [
            "read_verilog -sv " + " ".join(path.as_posix() for path in rtl),
            f"hierarchy -check -top {top_module}", "proc",
            f"write_json -compat-int {output.as_posix()}",
        ])
        document = json.loads(output.read_text())

    module = document["modules"].get(top_module)
    if module is None:
        raise ValueError(f"Yosys did not emit top module {top_module} for {design}")
    defaults = module.get("parameter_default_values", {})
    values = {}
    for name in FEATURE_PARAMETERS:
        if name not in defaults:
            continue
        value = defaults[name]
        if isinstance(value, str) and re.fullmatch(r"[01]+", value):
            value = int(value, 2)
        if type(value) is not int or value <= 0:
            raise ValueError(f"{design}.{name} must have a positive integer default, got {value!r}")
        values[name] = value
    return values


def run_yosys(yosys: str | list[str], rtl: list[Path], top_module: str, design: str, values: dict[str, object], work: Path) -> dict[str, float | int]:
    key = hashlib.sha1((signature(design, values) + "|" + top_module + "|" + "|".join(map(str, rtl))).encode()).hexdigest()[:16]
    pre = work / f"{key}_pre.json"
    mapped = work / f"{key}_mapped.json"
    commands = ["read_verilog -sv " + " ".join(path.as_posix() for path in rtl)]
    commands += [f"chparam -set {name} {value} {top_module}" for name, value in sorted(values.items())]
    commands += [
        f"hierarchy -top {top_module}", "proc", "opt", "memory_collect",
        f"write_json {pre.as_posix()}", "memory_map", "opt", "techmap", "opt",
        "simplemap", "opt", "clean", f"write_json {mapped.as_posix()}", "ltp -noff",
    ]
    transcript = run_yosys_commands(yosys, commands)
    pre_doc = json.loads(pre.read_text())
    mapped_doc = json.loads(mapped.read_text())
    stats: dict[str, float | int] = {}
    stats.update(module_stats(mapped_doc, top_module))
    stats.update(premap_stats(pre_doc, top_module))
    depth = find_depth(transcript)
    if depth is None:
        raise ValueError("Yosys did not report logic depth")
    average, maximum = parse_generic_fanout(mapped)
    stats.update({
        "generic_param_logic_depth_estimate": depth,
        "generic_param_average_fanout_estimate": average,
        "generic_param_max_fanout_estimate": maximum,
    })
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_paths(parser)
    parser.add_argument("--configs-dir", type=Path, default=REPO_ROOT / "configs" / "generated")
    parser.add_argument("--yosys", default=None)
    args = parser.parse_args()
    dataset = load_dataset(args.dataset)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    params: dict[str, dict[str, object]] = {}
    rows: list[dict[str, object]] = []
    skips: list[dict[str, str]] = []
    unique: dict[str, tuple[str, dict[str, object], list[Path], str]] = {}
    for _, row in dataset.iterrows():
        experiment_id, design = str(row.experiment_id), str(row.design)
        try:
            config = read_config(config_path(args.configs_dir, design, experiment_id), design, experiment_id)
            values = elaboration_values(config)
            sources, top_module = rtl_sources(config, args.rtl_dir, design)
        except (OSError, ValueError, json.JSONDecodeError) as error:
            skips.append({"key": experiment_id, "reason": str(error)})
            continue
        params[experiment_id] = values
        key = signature(design, values)
        unique[key] = (design, values, sources, top_module)
        rows.append({"experiment_id": experiment_id})
    if skips:
        raise RuntimeError(f"configuration coverage failed for {len(skips)} rows; see skipped CSV")
    vocabulary = sorted(FEATURE_PARAMETERS)
    for row in rows:
        values = params[str(row["experiment_id"])]
        for name in vocabulary:
            column = name.lower()
            row[f"rtl_param_{column}"] = values.get(name, 0)
            row[f"has_rtl_param_{column}"] = int(name in values)
    yosys = resolve_yosys(args.yosys)
    work = args.output_dir / "parameterized_yosys_work"
    work.mkdir(exist_ok=True)
    metrics: dict[str, dict[str, float | int]] = {}
    for index, (key, (design, values, sources, top_module)) in enumerate(sorted(unique.items()), 1):
        print(f"[{index}/{len(unique)}] {key}", flush=True)
        try:
            metrics[key] = run_yosys(yosys, sources, top_module, design, values, work)
        except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as error:
            skips.append({"key": key, "reason": str(error)})
    if skips:
        write_skips(args.output_dir / "parameterized_rtl_features_skipped.csv", skips)
        raise RuntimeError(f"Yosys failed for {len(skips)} parameter sets")
    for row in rows:
        experiment_id = str(row["experiment_id"])
        design = str(dataset.loc[dataset.experiment_id == experiment_id, "design"].iloc[0])
        row.update(metrics[signature(design, params[experiment_id])])
    pd.DataFrame(rows).to_csv(args.output_dir / "parameterized_rtl_features.csv", index=False)
    write_skips(args.output_dir / "parameterized_rtl_features_skipped.csv", [])
    print(f"wrote {len(rows)} rows from {len(unique)} unique RTL elaborations")


if __name__ == "__main__":
    main()
