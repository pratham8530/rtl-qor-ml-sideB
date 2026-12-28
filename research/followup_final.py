"""Targeted comparisons using only existing Genus and Innovus runs."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

import followup_audit as audit
import followup_models as models
import genus_ml_experiment as genus
import innovus_ml_experiment as innovus

FINAL = Path("results_existing_data_final")
KEY = ["design", "experiment_id"]
OBJECTIVES = {
    "setup_wns_ns": (1, 0.02),
    "wirelength_um": (-1, 0.01),
    "power_total_raw": (-1, 0.01),
}


def replay_guard(out: Path) -> None:
    data = innovus.engineer_model_inputs(innovus.select_row_set(pd.read_csv(audit.INNOVUS), "main"))
    pred = pd.read_csv(audit.OUTPUT / "innovus-baseline_predictions.csv")
    pred = pred.loc[pred.validation.eq("lodo")].copy()
    key = KEY + ["config_id"]
    audit.require_unique(pred, key, "Saved Innovus LODO predictions")
    siblings = data.loc[~data.config_id.eq("A_baseline")]
    if len(pred) != len(siblings):
        raise ValueError("Saved predictions do not cover all sibling runs.")
    measured = ["setup_wns_ns", "hold_wns_ns", "drc_violations", "wirelength_um", "power_total_raw"]
    paired = pred.merge(siblings[key + measured], on=key, validate="one_to_one", suffixes=("_saved", ""))
    if len(paired) != len(siblings):
        raise ValueError("Prediction keys do not match current training data.")
    for target in set(measured) - {"hold_wns_ns"}:
        if not np.allclose(paired[target], paired[target + "_saved"], rtol=1e-8, atol=1e-8):
            raise ValueError(f"Current labels differ from those used to produce predictions: {target}.")
    base = data.loc[data.config_id.eq("A_baseline")].set_index(KEY)
    previous = pd.read_csv(audit.OUTPUT / "innovus-baseline_replay.csv")
    previous = previous.query("validation == 'lodo' and method == 'model'").set_index(KEY + ["target"])
    picks = []
    policies = [("guard_0.05ns", 0.05, 0.20), ("guard_0.10ns", 0.10, 0.10)]
    for group, candidates in paired.groupby(KEY):
        anchor = base.loc[group]
        anchor_ok = anchor.setup_wns_ns >= 0 and anchor.hold_wns_ns >= 0 and anchor.drc_violations == 0
        siblings_ok = candidates.setup_wns_ns.ge(0) & candidates.hold_wns_ns.ge(0) & candidates.drc_violations.eq(0)
        candidates = candidates.assign(passes=siblings_ok).set_index("config_id")
        for target, (direction, margin) in OBJECTIVES.items():
            feasible = candidates.loc[candidates.passes, target].tolist()
            if anchor_ok:
                feasible.append(float(anchor[target]))
            optimum = direction * max(direction * v for v in feasible) if feasible else np.nan
            old = previous.loc[(*group, target), "chosen_config"]
            choices = [("always_baseline", "A_baseline"), ("previous_model", old)]
            for policy, setup_margin, drc_cutoff in policies:
                eligible = candidates.loc[candidates.pred_setup_wns_ns.ge(setup_margin)
                                          & candidates.pred_drc_probability.lt(drc_cutoff)]
                improvement = margin if target == "setup_wns_ns" else margin * abs(anchor[target])
                if anchor_ok:
                    eligible = eligible.loc[direction * (eligible["pred_" + target] - anchor[target]) >= improvement]
                if eligible.empty:
                    selected = "A_baseline" if anchor_ok else "abstain"
                else:
                    selected = (direction * eligible["pred_" + target]).idxmax()
                choices.append((policy, selected))
            for policy, choice in choices:
                if choice == "A_baseline":
                    passed, observed = anchor_ok, anchor[target]
                elif choice == "abstain":
                    passed, observed = False, np.nan
                else:
                    passed, observed = bool(candidates.loc[choice, "passes"]), candidates.loc[choice, target]
                picks.append({
                    "design": group[0], "experiment_id": group[1], "target": target, "policy": policy,
                    "choice": choice, "passing_pick": passed, "feasible_option": bool(feasible),
                    "abstained": choice == "abstain", "switched": choice not in {"A_baseline", "abstain"},
                    "regret": direction * (optimum - observed) if passed else np.nan,
                })
    frame = pd.DataFrame(picks)
    frame.to_csv(out / "innovus_guard_replay.csv", index=False)
    summary = frame.groupby(["target", "policy"]).agg(
        experiments=("experiment_id", "size"), feasible_options=("feasible_option", "sum"),
        passing_picks=("passing_pick", "sum"), abstentions=("abstained", "sum"),
        switches=("switched", "sum"), mean_regret_passing_picks=("regret", "mean"),
    ).reset_index()
    summary["feasible_pick_rate_when_possible"] = summary.passing_picks / summary.feasible_options
    baseline_ok = frame.loc[frame.policy.eq("always_baseline") & frame.passing_pick, KEY + ["target", "regret"]]
    comparable = frame.loc[frame.passing_pick].merge(
        baseline_ok, on=KEY + ["target"], suffixes=("", "_baseline"), validate="many_to_one",
    )
    paired_regret = comparable.groupby(["target", "policy"]).agg(
        common_feasible=("regret", "size"), paired_regret=("regret", "mean"),
        paired_baseline_regret=("regret_baseline", "mean"),
    ).reset_index()
    summary = summary.merge(paired_regret, on=["target", "policy"], how="left", validate="one_to_one")
    summary.to_csv(out / "innovus_guard_summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)


def severe_tns(out: Path) -> None:
    data = genus.load_data(audit.OUTPUT / "genus_tns_corrected.csv")
    reference = audit.FEATURES / "reference_experiments_per_elaboration.csv"
    exclusions = genus.load_reference_experiments(reference, data, *KEY)
    is_reference = [str(row.experiment_id).strip() in exclusions[str(row.design).strip()]
                    for row in data.itertuples()]
    data = data.loc[~np.asarray(is_reference)].reset_index(drop=True)
    evidence = pd.read_csv(audit.OUTPUT / "genus_tns_audit.csv")
    high = data.loc[data.design.eq("axi_lite_slave"), KEY + ["tns_ns"]].nsmallest(10, "tns_ns")
    high.merge(evidence[KEY + ["report_tns_ns", "report_file", "decision"]],
               on=KEY, validate="one_to_one").to_csv(out / "genus_severe_tns_report_evidence.csv", index=False)
    features, _ = genus.safe_features(data, "tns_ns")
    x = data[features]
    y = data.tns_ns.to_numpy(dtype=float)
    optional, _ = genus.optional_models()
    estimator, scale = genus.model_factories(optional)["CatBoost"]
    prior = pd.read_csv(audit.OUTPUT / "genus-tns_predictions.csv").query(
        "model == 'CatBoost' and method == 'signed_log1p'"
    ).copy()
    saved_keys = ["validation", "fold", *KEY]
    audit.require_unique(prior, saved_keys, "Saved CatBoost Genus TNS baseline")
    prior = prior.set_index(saved_keys)
    rows = []
    saved = []
    for validation in ("design_groupcv", "lodo"):
        for split in innovus.outer_splits(data, validation):
            tr, te = split["train"], split["test"]
            positive = -y[tr][y[tr] < 0]
            if not len(positive):
                raise ValueError("No negative TNS rows available in training.")
            severe_ns = float(np.quantile(positive, 0.90))
            tail = y[te] <= -severe_ns
            transformed = innovus.transform_target(y[tr], "signed_log1p")
            keys = data.iloc[te][KEY].assign(validation=validation, fold=split["fold"])
            baseline = prior.reindex(pd.MultiIndex.from_frame(keys[saved_keys]))
            if baseline.predicted_tns_ns.isna().any() or not np.allclose(baseline.actual_tns_ns, y[te]):
                raise ValueError(f"Saved TNS baseline does not match {validation} fold {split['fold']}.")
            pipe = genus.make_pipeline(x.iloc[tr], features, clone(estimator), scale)
            weights = np.where(y[tr] <= -severe_ns, 4.0, 1.0)
            pipe.fit(x.iloc[tr], transformed, model__sample_weight=weights)
            weighted = np.minimum(0, innovus.inverse_target(pipe.predict(x.iloc[te]), "signed_log1p"))
            for name, pred in [
                ("plain_signed_log1p", baseline.predicted_tns_ns.to_numpy()),
                ("weighted_signed_log1p", weighted),
            ]:
                models.score(rows, split, validation, "tns_ns", "CatBoost", name, y[te], pred)
                if tail.any():
                    models.score(rows, split, validation, "tns_ns", "CatBoost", name, y[te][tail], pred[tail], "severe")
                saved.append(data.iloc[te][KEY].assign(
                    validation=validation, fold=split["fold"], method=name,
                    actual_ns=y[te], predicted_ns=pred, severe_threshold_ns=severe_ns, severe=tail,
                ))
            print(f"Genus TNS | {validation} | fold {split['fold']} | {split['held_out_design']}", flush=True)
            models.save_scores(out, "genus_severe_tns", rows)
    predictions = pd.concat(saved, ignore_index=True)
    predictions.to_csv(out / "genus_severe_tns_predictions.csv", index=False)
    severe = predictions.loc[predictions.severe].copy()
    severe["absolute_error_ns"] = (severe.predicted_ns - severe.actual_ns).abs()
    severe["underestimate_ns"] = severe.predicted_ns - severe.actual_ns
    severe.groupby(["validation", "method"]).agg(
        severe_rows=("actual_ns", "size"), severe_mae_ns=("absolute_error_ns", "mean"),
        signed_bias_ns=("underestimate_ns", "mean"),
    ).reset_index().to_csv(out / "genus_severe_tns_tail_summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["innovus-guard", "genus-severe-tns"])
    parser.add_argument("--output", type=Path, default=FINAL)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.task == "innovus-guard":
        replay_guard(args.output)
    else:
        severe_tns(args.output)


if __name__ == "__main__":
    main()
