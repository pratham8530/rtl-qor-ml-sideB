"""Small, independently trainable ablation on the published density slice."""

from .metrics import design_metrics, load_density

PRESETS = ("A_relaxed", "A_shape", "A_tight")


def features(row):
    # No design ID, target or historical predictions may enter the model.
    return [row["baseline"], *(int(row["preset"] == p) for p in PRESETS)]


def main():
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.model_selection import LeaveOneGroupOut

    rows = load_density()
    designs = [r["design"] for r in rows]
    X = [features(r) for r in rows]
    delta = [r["actual"] - r["baseline"] for r in rows]
    for train, test in LeaveOneGroupOut().split(X, groups=designs):
        model = ExtraTreesRegressor(n_estimators=100, min_samples_leaf=2, random_state=42)
        model.fit([X[i] for i in train], [delta[i] for i in train])
        changes = model.predict([X[i] for i in test])
        for i, change in zip(test, changes):
            rows[i]["small_model"] = min(100, max(0, rows[i]["baseline"] + change))

    print("Placement density: baseline and preset only; separate from the full benchmark")
    for col in ["baseline", "small_model"]:
        score, error = design_metrics(rows, col)
        print(f"{col:15} mean LODO R2 {score:.3f}    mean MAE {error:.2f} pp")


if __name__ == "__main__":
    main()
