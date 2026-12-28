"""Extract richer per-experiment VCD-only activity features without Genus outputs."""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from common import REPO_ROOT, add_common_paths, load_dataset, write_skips

VAR = re.compile(r"^\$var\s+(\S+)\s+(\d+)\s+(\S+)\s+(.+?)\s+\$end$")
CLOCK = re.compile(r"(^clk$|_clk$|clock)", re.IGNORECASE)

@dataclass(frozen=True)
class Signal:
    code: str; name: str; width: int; scope: tuple[str, ...]; var_type: str

def config_path(root: Path, design: str, experiment_id: str) -> Path:
    candidates = (root / design / f"{experiment_id}.json", root / f"{experiment_id}.json")
    return next((path for path in candidates if path.is_file()), candidates[0])

def bits(value: str, width: int) -> str:
    value = value.lower()
    if not value or any(char not in "01xz" for char in value):
        return "x" * width
    pad = value[0] if value[0] in "xz" else "0"
    return value[-width:].rjust(width, pad)

def parse_vcd(path: Path, config: dict) -> dict[str, float | int]:
    lines = path.read_text(errors="replace").splitlines()
    scopes: list[str] = []; signals: list[Signal] = []; body = None
    for index, raw in enumerate(lines):
        line = raw.strip()
        if line.startswith("$scope "):
            part = line.split(); scopes.append(part[2]) if len(part) >= 3 else None
        elif line == "$upscope $end":
            if scopes: scopes.pop()
        elif line == "$enddefinitions $end": body = index + 1; break
        else:
            match = VAR.match(line)
            if match:
                kind, width, code, reference = match.groups()
                signals.append(Signal(code, reference.split()[0], int(width), tuple(scopes), kind))
    if body is None: raise ValueError("missing $enddefinitions")
    dut = [s for s in signals if s.scope and s.scope[-1] == "dut" and s.var_type != "parameter"]
    if not dut: raise ValueError("no DUT signals")
    by_code = {s.code: s for s in dut}
    sim = config.get("simulation", {})
    inputs, outputs = set(sim.get("inputs", [])), set(sim.get("outputs", []))
    configured_clock = sim.get("clock_port") or config.get("clock_port")
    clocks = [s for s in dut if CLOCK.search(s.name)]
    primary = next((s for s in clocks if s.name == configured_clock), None)
    if primary is None: primary = next((s for s in clocks if s.name.lower() == "clk"), clocks[0] if clocks else None)
    secondary = {s.code for s in clocks if primary is None or s.code != primary.code}
    top_inputs = {s.code for s in signals if len(s.scope) == 1 and s.name in inputs and s.name not in {x.name for x in clocks}}
    if not top_inputs:
        top_inputs = {s.code for s in signals if len(s.scope) == 1 and s.var_type == "reg" and not CLOCK.search(s.name)}
    input_codes = {s.code for s in dut if s.name in inputs and s.code != (primary.code if primary else "") and s.code not in secondary}
    output_codes = {s.code for s in dut if s.name in outputs}
    clock_codes = ({primary.code} if primary else set()) | secondary
    internal_codes = set(by_code) - input_codes - output_codes - clock_codes
    state: dict[str, str | None] = {c: None for c in by_code}; last = {c: 0 for c in by_code}
    high = {c: 0 for c in by_code}; unknown = {c: 0 for c in by_code}; toggles = {c: 0 for c in by_code}; active = {c: set() for c in by_code}
    rises = 0; stimulus: set[int] = set(); now = 0; end = 0
    for raw in lines[body:]:
        line = raw.strip()
        if not line or line.startswith("$"): continue
        if line.startswith("#"):
            now = int(line[1:]); end = max(end, now); continue
        if line[0] in "01xXzZ": value, code = line[0], line[1:]
        elif line[0] in "bBrR":
            parts = line[1:].split()
            if len(parts) != 2: continue
            value, code = parts
        else: continue
        if code in top_inputs and now > 0: stimulus.add(now)
        signal = by_code.get(code)
        if signal is None: continue
        old = state[code]
        if old is not None:
            elapsed = now - last[code]; high[code] += old.count("1") * elapsed; unknown[code] += sum(ch in "xz" for ch in old) * elapsed
        current = bits(value, signal.width)
        if old is not None:
            for index, (before, after) in enumerate(zip(old, current)):
                if before in "01" and after in "01" and before != after:
                    toggles[code] += 1; active[code].add(index)
        if primary and code == primary.code and old is not None and old != "1" and current == "1": rises += 1
        state[code] = current; last[code] = now
    if end <= 0: raise ValueError("no positive simulation timestamp")
    for code in by_code:
        if state[code] is not None:
            elapsed = end - last[code]; high[code] += state[code].count("1") * elapsed; unknown[code] += sum(ch in "xz" for ch in state[code]) * elapsed
    normalizer = rises if primary else len(stimulus)
    if normalizer <= 0: raise ValueError("no clock cycles or stimulus events")
    total_bits = sum(s.width for s in dut); total = sum(toggles.values()); signal_count = len(dut)
    def total_for(codes: set[str]) -> int: return sum(toggles.get(code, 0) for code in codes)
    per_signal = [toggles[s.code] / normalizer for s in dut]
    mean = sum(per_signal) / signal_count
    return {
        # Retain the prior basic activity schema.
        "has_clock_signal": int(primary is not None), "activity_normalizer_event_count": normalizer,
        "activity_clock_cycle_count": rises, "activity_stimulus_event_count": len(stimulus),
        "activity_dut_signal_count": signal_count, "activity_dut_signal_bit_count": total_bits,
        "activity_total_bit_toggles": total,
        "activity_toggles_per_normalizer_per_signal": total / (normalizer * signal_count),
        "activity_toggles_per_bit_per_normalizer": total / (normalizer * total_bits),
        "activity_signal_duty_cycle_mean": sum(high.values()) / (end * total_bits),
        "activity_nonclock_toggles_per_cycle_per_signal": ((total - total_for(clock_codes)) / (rises * (signal_count-len(clock_codes))) if primary and rises and signal_count > len(clock_codes) else 0.0),
        # Rich, VCD-only splits and distribution statistics.
        "activity_primary_clock_bit_toggles_per_normalizer": total_for({primary.code} if primary else set()) / normalizer,
        "activity_secondary_clock_bit_toggles_per_normalizer": total_for(secondary) / normalizer,
        "activity_input_bit_toggles_per_normalizer": total_for(input_codes) / normalizer,
        "activity_output_bit_toggles_per_normalizer": total_for(output_codes) / normalizer,
        "activity_internal_bit_toggles_per_normalizer": total_for(internal_codes) / normalizer,
        "activity_input_to_output_toggle_ratio": total_for(output_codes) / max(total_for(input_codes), 1),
        "activity_active_dut_bit_fraction": sum(len(active[c]) for c in active) / total_bits,
        "activity_dut_signal_toggle_mean_per_normalizer": mean,
        "activity_dut_signal_toggle_std_per_normalizer": math.sqrt(sum((x-mean)**2 for x in per_signal) / signal_count),
        "activity_dut_signal_toggle_max_per_normalizer": max(per_signal),
        "activity_dut_signal_toggle_concentration": (sum(value*value for value in toggles.values()) / (total*total) if total else 0.0),
        "activity_unknown_xz_occupancy_fraction": sum(unknown.values()) / (end * total_bits),
        "activity_primary_clock_signal_count": int(primary is not None),
        "activity_secondary_clock_signal_count": len(secondary),
    }

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); add_common_paths(parser)
    parser.add_argument("--configs-dir", type=Path, default=REPO_ROOT / "configs" / "generated")
    args = parser.parse_args(); dataset = load_dataset(args.dataset); args.output_dir.mkdir(parents=True, exist_ok=True)
    output: list[dict[str, object]] = []; skips: list[dict[str, str]] = []
    for _, row in dataset.iterrows():
        eid, design = str(row.experiment_id), str(row.design)
        vcds = list((args.runs_dir / eid / "sim").glob("*.vcd"))
        try:
            if len(vcds) != 1: raise ValueError(f"expected one VCD, found {len(vcds)}")
            config = json.loads(config_path(args.configs_dir, design, eid).read_text())
            output.append({"experiment_id": eid, **parse_vcd(vcds[0], config)})
        except (OSError, ValueError, json.JSONDecodeError) as error: skips.append({"key": eid, "reason": str(error)})
    pd.DataFrame(output).to_csv(args.output_dir / "vcd_activity_features_richer.csv", index=False)
    write_skips(args.output_dir / "vcd_activity_features_richer_skipped.csv", skips)
    print(f"wrote {len(output)} rows; skipped {len(skips)}")

if __name__ == "__main__": main()
