"""Recompute design-weighted regression metrics from held-out predictions."""

import csv
from collections import defaultdict
from math import isfinite
from statistics import fmean

from .replay import EXAMPLES


def load_density():
    with (EXAMPLES / "density.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    groups = defaultdict(list)
    for row in rows:
        for field in ("baseline", "actual", "direct", "adjusted"):
            row[field] = float(row[field])
            if not isfinite(row[field]):
                raise ValueError(f"Non-finite {field}")
        groups[row["design"], row["experiment"]].append(row)
    for key, group in groups.items():
        if (sorted(x["preset"] for x in group) != ["A_relaxed", "A_shape", "A_tight"]
                or len({x["baseline"] for x in group}) != 1):
            raise ValueError(f"Invalid or incomplete preset group: {key}")
    return rows


def design_metrics(rows, column):
    by_design = defaultdict(list)
    for row in rows:
        by_design[row["design"]].append(row)
    scores, errors = [], []
    for group in by_design.values():
        mean = fmean(r["actual"] for r in group)
        residuals = [r["actual"] - r[column] for r in group]
        sst = sum((r["actual"] - mean) ** 2 for r in group)
        if sst > 0:
            scores.append(1 - sum(e * e for e in residuals) / sst)
        errors.append(fmean(map(abs, residuals)))
    return fmean(scores) if scores else None, fmean(errors)
