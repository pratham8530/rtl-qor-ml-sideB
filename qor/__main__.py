"""Offline replay: python -m qor [--case known|unseen|both]."""

import argparse

from .metrics import design_metrics, load_density
from .replay import replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("known", "unseen", "both"), default="both")
    args = parser.parse_args()
    print("Archived forecasts and tool measurements | * = selected from forecasts")
    for case in (["known", "unseen"] if args.case == "both" else [args.case]):
        replay(case)
    rows = load_density()
    print(f"\nPlacement density | {len(rows)} alternatives | equal weight per held-out design")
    for column, label in [("direct", "No measurement"), ("baseline", "Copy baseline"),
                          ("adjusted", "Learn residual")]:
        r2, mae = design_metrics(rows, column)
        print(f"  {label:18} mean R2 {r2:.3f}    mean MAE {mae:.2f} percentage points")


if __name__ == "__main__":
    main()
