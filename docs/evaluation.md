# How the models were evaluated

[Overview](../README.md) · [All 28 scores](scorecards.md) · [Reproduce the results](reproduction.md)

## What counts as an unseen design?

A different clock setting on the same counter is a new experiment, not a new architecture. A random split can put nearly identical netlists into train and test. We kept designs together when assessing generalization.

- **Design CV:** five folds, with whole designs assigned to each test fold.
- **Leave one design out (LODO):** train on the other designs, predict the held-out design, then average the per-design scores. Large designs do not get more votes.
- **Within-experiment ranking:** compare the order of presets on the same netlist using Spearman correlation. Constant ranks carry no ordering information.

A negative R² means the squared error exceeded that of predicting the test group's mean. Constant targets have undefined R². We keep absolute error and report the number of scorable folds. The grouped scores were used during model selection and are development benchmarks. The two subsequent tool runs per Innovus case are a separate, small validation.

## Genus

### What can be known before synthesis?

The strict path uses constraints, synthesis settings, RTL parameters, generic cell counts, depth, fanout and simulation activity. It predicts worst negative slack (WNS) without a measured synthesis result. Switching features are normalized by clock cycles or stimulus events so simulation length does not dominate the input.

The assisted path starts from a mapped reference. The experiment identifier links each candidate to a separate supplier. It may contribute cell counts, area or a measured metric, but the candidate's own output is never the reference. The [archive reconciliation code](../research/reconcile_genus_reference_archive.py) checks experiment identities and elaborated parameters.

```mermaid
flowchart TD
    A[Group by design and RTL parameters] --> B[Locate mapped reference]
    B --> C{Exact elaboration match?}
    C -->|Yes| D[Eligible for all target families]
    C -->|Historical fallback| E[Exclude from dynamic power comparison]
    D --> F[Exclude reference suppliers]
    E --> F
    F --> G[Split remaining rows by design]
    G --> H[Fit preprocessing and models on training designs]
    H --> I[Invert transformations and score in physical units]
```

Of 3,184 rows across 31 designs, 186 reference suppliers were removed for assisted evaluation. Of the remaining 2,998 rows, 259 used a historical fallback. The dynamic power comparison used 2,739 exact matches across 30 designs.

### Why predict a change instead of the final slack?

We compared four methods on the **same 2,998 candidate rows**. Genus measured negative slack on 1,204 of them. A false pass means the model predicted nonnegative slack for one of those failures. This check uses the zero-slack boundary, not the stricter 100 ps margin used for the two-counter demo.

| Timing method | Mean LODO R² | Mean MAE | False passes |
| --- | ---: | ---: | ---: |
| Copy measured reference slack | −0.166 | 761 ps | 565 |
| CatBoost with structural features, without measured slack | 0.830 | 275 ps | 50 |
| CatBoost with measured slack as an additional input | 0.858 | 256 ps | 49 |
| CatBoost trained on the change in slack | 0.858 | 249 ps | 35 |

The last two fits use the same inputs, including measured reference slack. Only the training target changes. To four decimal places the direct fit scores 0.8582 and the change model scores 0.8576. The change model made 14 fewer false passes. Both still need a real timing check.

[Research folds](../results/genus_research_folds.csv) · [Controlled comparison](../research/genus_final_optimization.py) · [All synthesis targets](scorecards.md#genus)

### What went into the exported models?

The exporter refits models using an explicit list of features the live runner can supply. It uses ExtraTrees before synthesis and CatBoost for reference-assisted slack. These separate validation runs give mean LODO R² of 0.809 and 0.856 respectively. Their evaluation populations differ because the strict model has no reference rows to exclude.

| Prediction task | Deployment model | Target used for fitting | Design CV R² |
| --- | --- | --- | ---: |
| Strict WNS | ExtraTrees, 300 trees | Slack | 0.755 |
| Assisted WNS | CatBoost | Slack minus reference slack | 0.868 |
| Cell area | Histogram gradient boosting | Log area | 0.858 |
| Total instances | XGBoost | Log ratio to mapped count | 0.901 |
| Sequential instances | XGBoost | Count | 0.941 |
| Leakage power | CatBoost | Log ratio to mapped area | 0.869 |
| Violating paths | ExtraTrees, 300 trees | log(1 + count) | 0.437 |

The exported pack has LODO folds for WNS and design CV for all targets. WNS in picoseconds is a unit conversion. [All validation scores](../results/genus_validation.csv) · [Model recipes](../research/export_cadence_models.py)

For an additive change, the target is `y − reference`; inference adds the reference back. A positive ratio uses `ln(y / reference)` and reconstructs `reference × exp(prediction)`. Signed log compression retains negative total slack. Scoring always follows inversion. These transformations address different problems: recovering the scale of a netlist and limiting the influence of very large labels.

## Innovus

### Estimating the effect of a preset

For each synthesized experiment, `A_baseline` supplies one measured result. The other presets are prediction targets. Genus features are legitimate upstream measurements at this stage.

| Approach | What the model knows |
| --- | --- |
| Direct | The netlist, constraints and proposed settings, without Innovus measurements |
| Copy | Reuses the measured baseline for every preset |
| Preset adjustment | Applies the median change for that preset learned from the training fold |
| Learned adjustment | Estimates the change conditional on the candidate and baseline, with upstream features for selected targets |

For placement density, a single baseline cannot distinguish three configurations. The adjusted model achieved a mean MAE of 1.88 percentage points versus 8.85 for copying. By contrast, setup slack already scored 0.992 by copying. The learned model reached 0.994 but ranked the alternatives much less consistently than it predicted their absolute levels.

For example, the wirelength model learns `ln(candidate length / baseline length)`. A prediction of −0.05 implies a multiplier of `exp(−0.05) ≈ 0.951`. On a 2,000 µm baseline that is a forecast of about 1,902 µm. In contrast, placement density uses a difference in percentage points. Both predictions are converted to physical units before scoring.

[All physical design targets](scorecards.md#innovus) · [Training code](../research/innovus_baseline_all_targets.py) · [Inference](../deployment/inference.py)

### Did the results persist with more data?

The same methods were re-evaluated on an expanded set of complete four-preset groups. This is a robustness check with overlapping designs, not an independent test set.

| Target | 133 groups / 399 alternatives | 138 groups / 414 alternatives |
| --- | ---: | ---: |
| Placement density | 0.941 | 0.952 |
| Wirelength | 0.975 | 0.975 |
| Total power | 0.972 | 0.976 |
| Setup WNS | 0.994 | 0.994 |

Values are mean LODO R². [Method comparison](../results/innovus_methods.csv) · [Selected methods](../results/innovus_recipe_benchmark.csv) · [Expanded evaluation](../results/innovus_recheck.csv)

## What still needs a tool run

- DRC count and routing overflow had negative mean LODO R². The workflow checks actual reports instead of certifying feasibility from predictions.
- On the two counters, the reference-assisted Genus WNS estimates had larger absolute errors than the strict forecasts. The selected configuration still minimized measured area under the requested margin. A correct decision does not imply that every prediction was accurate.
- The unseen counter was deliberately similar to the known counter: both have 32 sequential cells. Performance on unrelated designs, other process technologies and new tool versions remains untested.

[Individual demo prediction errors](../results/demo_errors.csv) include both successful and weak targets. The wirelength reductions in the README compare two measurements, not predicted versus actual error.
