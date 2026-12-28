"""Rank predictions first; consult measured outcomes only after selection."""

import json
from math import isfinite
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def choose(predictions, objective, constraints):
    """Return the minimum feasible preset, abstaining if no candidate qualifies."""
    eligible = []
    for name, row in predictions.items():
        fields = [objective, *constraints]
        if not all(isinstance(row.get(k), (int, float)) and isfinite(row[k]) for k in fields):
            continue
        if row[objective] <= 0:
            continue
        if all(row[k] >= bound for k, bound in constraints.items()):
            eligible.append((row[objective], name))
    return min(eligible)[1] if eligible else None


def replay(case):
    record = json.loads((EXAMPLES / f"{case}.json").read_text(encoding="utf-8"))
    g, i = record["genus"], record["innovus"]
    guard = {"wns_ns": g["margin_ns"]}
    timing = {"setup_wns_ns": 0, "hold_wns_ns": 0}
    synth = choose(g["predictions"], "area_um2", guard)
    route = choose(i["predictions"], "wirelength_um", timing)
    if not synth or not route or (synth, route) != (g["recommended"], i["recommended"]):
        raise ValueError("Selection differs from the recorded run; measurements are not interchangeable.")

    print(f"\n{record['design']}  /  {case} design")
    print(f"Genus: minimize area with WNS >= {g['margin_ns'] * 1000:g} ps")
    print("  preset         period    predicted WNS    measured WNS    measured area")
    for name, period in g["period_ns"].items():
        pred, seen = g["predictions"][name], g["measured"][name]
        print(f"{'*' if name == synth else ' '} {name:12} {period:5.2f} ns"
              f" {1000 * pred['wns_ns']:12.1f} ps {1000 * seen['wns_ns']:12.1f} ps"
              f" {seen['area_um2']:13.2f} um^2")
    winner = choose(g["measured"], "area_um2", guard)
    print(f"  Measured minimum under the same constraint: {winner}")
    print("Innovus: minimize wirelength with nonnegative setup and hold slack")
    for name, row in i["predictions"].items():
        print(f"{'*' if name == route else ' '} {name:12} {row['wirelength_um']:8.2f} um predicted")
    actual = i["measured"][route]
    base, measured = i["baseline"]["wirelength_um"], actual["wirelength_um"]
    reduction = 100 * (base - measured) / base
    passed = choose({route: actual}, "wirelength_um", timing) and actual["drc_violations"] == 0
    print(f"  Measured: {base:.2f} -> {measured:.2f} um ({reduction:.2f}% shorter)")
    print(f"  Setup {actual['setup_wns_ns'] * 1000:+.0f} ps | hold {actual['hold_wns_ns'] * 1000:+.0f} ps"
          f" | DRC {actual['drc_violations']:g}")
    if not passed or winner != synth:
        raise ValueError("Measured result did not validate the recorded choice.")
    return synth, route, reduction
