"""Score exported Cadence models from approved pre-run feature rows."""
import argparse
import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

PACK = Path(__file__).resolve().parent
GENUS_DYNAMIC = {"total_power_w", "internal_power_w", "switching_power_w"}
UNITS = {
    **dict.fromkeys(("wns_ns", "tns_ns", "setup_wns_ns", "hold_wns_ns", "setup_tns_ns", "hold_tns_ns"), "ns"),
    "wns_ps": "ps", "wirelength_um": "um", "power_total_raw": "mW",
    **dict.fromkeys((*GENUS_DYNAMIC, "leakage_power_w"), "W"),
    "area_um2": "um^2", "cell_area_um2": "um^2",
    "runtime_s": "s", "genus_runtime_s": "s",
    "placement_density_pct": "percentage points", "overflow_h_pct": "%", "overflow_v_pct": "%",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_manifest():
    return json.loads((PACK / "manifest.json").read_text(encoding="utf-8"))


def transform(y, mode):
    import numpy as np

    if mode == "log":
        if y <= 0:
            raise ValueError("Log baseline must be positive.")
        return np.log(y)
    if mode == "log1p":
        if y < 0:
            raise ValueError("Log1p baseline must be nonnegative.")
        return np.log1p(y)
    if mode == "signed_log1p":
        return np.sign(y) * np.log1p(abs(y))
    return y


def invert(z, mode, epsilon=0.0):
    import numpy as np

    if mode == "log_ratio":
        return np.exp(np.clip(z, -300, 300))
    if mode == "log":
        return np.exp(np.clip(z, -300, 300)) - epsilon
    if mode == "log1p":
        return np.expm1(np.clip(z, 0, 300))
    if mode == "signed_log1p":
        return np.sign(z) * np.expm1(np.clip(abs(z), 0, 300))
    return z


class Bundle:
    def __init__(self):
        self.spec = read_manifest()
        mismatch = []
        for package, expected in self.spec["runtime"].items():
            try:
                installed = version(package)
            except PackageNotFoundError:
                installed = "missing"
            if installed != expected:
                mismatch.append(f"{package}=={expected} required, found {installed}")
        if mismatch:
            raise RuntimeError("Install the pinned runtime. " + "; ".join(mismatch))
        self.loaded = {}

    def load(self, filename):
        import joblib

        if filename not in self.loaded:
            path = PACK / "models" / filename
            if sha(path) != self.spec["files"][filename]:
                raise ValueError(f"Model integrity check failed: {filename}")
            self.loaded[filename] = joblib.load(path)
        return self.loaded[filename]

    @staticmethod
    def predict_z(model, row):
        import pandas as pd

        missing = set(model["features"]) - row.keys()
        if missing:
            raise ValueError(f"{model['target']} missing required fields: {sorted(missing)}")
        columns = model["features"]
        return float(model["pipe"].predict(pd.DataFrame([row], columns=columns))[0])

    def genus(self, stage, row):
        output = {}
        for name in self.spec["files"]:
            if not name.startswith(stage + "__"):
                continue
            model = self.load(name)
            target = model["target"]
            features = dict(row)
            if model["log_feature"]:
                key = model["log_feature"]
                features[key] = transform(row[key], "log")
            prediction = invert(self.predict_z(model, features), model["transform"], model["epsilon"])
            if model["mode"] == "shift":
                prediction += row[model["reference"]]
            if model["transform"] == "log_ratio":
                denominator = row[model["reference"]]
                if denominator <= 0:
                    raise ValueError(f"{target} requires a positive mapped reference.")
                prediction *= denominator
            if target == "tns_ns":
                prediction = min(0, prediction)
            elif target != "wns_ns":
                prediction = max(0, prediction)
            output[target] = float(prediction)
        if "wns_ns" in output:
            output["wns_ps"] = 1000 * output["wns_ns"]
        return output

    def innovus(self, row, baseline=None):
        import numpy as np

        name = "innovus_cold.joblib" if baseline is None else "innovus_assisted.joblib"
        output = {}
        for target, model in self.load(name).items():
            if baseline is None:
                prediction = invert(self.predict_z(model, row), model["transform"])
                if model["reference"]:
                    prediction += row[model["reference"]]
            elif target not in baseline:
                continue
            elif model["mode"] == "carry":
                prediction = baseline[target]
            else:
                fields = dict(row)
                fields["measured_baseline"] = baseline[target]
                fields.update({"anchor_" + key: value for key, value in baseline.items()})
                if set(model["features"]) - fields.keys():
                    continue  # dependent baseline measurements were unparseable
                change = self.predict_z(model, fields)
                prediction = invert(transform(float(baseline[target]), model["transform"]) + change,
                                    model["transform"])
            if target.endswith("_tns_ns"):
                prediction = min(0, prediction)
            elif target == "placement_density_pct":
                prediction = np.clip(prediction, 0, 100)
            output[target] = float(prediction)
        return output

    def structural_neighbors(self, row):
        import numpy as np
        import pandas as pd

        spec = self.spec
        columns = spec["structure_columns"]
        profile = pd.DataFrame(spec["structure_profile"])
        profile = profile.loc[profile.has_clock_signal.eq(row["has_clock_signal"])].copy()
        if profile.empty:
            raise ValueError("Training has no designs in this clock regime.")
        comparable = profile.loc[profile.design.ne(row["design"])].copy()
        values = pd.Series({k: row[k] for k in columns}, dtype=float)
        residual = (np.log1p(comparable[columns]) - np.log1p(values)) / pd.Series(spec["structure_scale"])
        comparable["distance"] = np.sqrt(residual.pow(2).mean(axis=1))
        out_of_range = {
            c: {"value": float(values[c]), "design_median_range": [float(profile[c].min()), float(profile[c].max())]}
            for c in columns if not profile[c].min() <= values[c] <= profile[c].max()
        }
        return {"nearest": comparable.nsmallest(3, "distance").to_dict("records"),
                "outside_design_median_range": out_of_range}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workflow", choices=("genus_strict", "genus_reference", "innovus_cold", "innovus_assisted"))
    parser.add_argument("--features", type=Path, help="Single prepared pre-run feature row as JSON")
    parser.add_argument("--baseline", type=Path, help="Measured A_baseline targets as JSON")
    parser.add_argument("--schema", action="store_true", help="List model input names without scoring")
    args = parser.parse_args()
    if not args.schema and args.features is None:
        parser.error("--features is required for prediction.")
    if not args.schema and (args.baseline is not None) != (args.workflow == "innovus_assisted"):
        parser.error("Provide --baseline only for innovus_assisted.")
    models = Bundle()
    if args.schema:
        if args.workflow.startswith("genus_"):
            items = [models.load(f) for f in models.spec["files"] if f.startswith(args.workflow + "__")]
        else:
            items = models.load(args.workflow + ".joblib").values()
        payload = {m["target"]: {"features": m["features"], "reference": m.get("reference"), "rows": m["rows"]}
                   for m in items}
    else:
        row = json.loads(args.features.read_text(encoding="utf-8"))
        if args.workflow.startswith("genus_"):
            payload = models.genus(args.workflow, row)
        else:
            baseline = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline else None
            payload = models.innovus(row, baseline)
    print(json.dumps(payload, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
