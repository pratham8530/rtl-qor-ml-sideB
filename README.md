# Predicting timing, power and area from RTL to layout

[![Replay and tests](https://github.com/pratham8530/rtl-qor-ml-sideB/actions/workflows/checks.yml/badge.svg)](https://github.com/pratham8530/rtl-qor-ml-sideB/actions/workflows/checks.yml)

**Which tool setting is worth running next?** This Python project predicts chip design quality of results (QoR) at two stages. The Genus models shortlist synthesis settings by cell area under a timing constraint. The Innovus models take the selected netlist and rank physical implementations by routed wirelength.

We tested that workflow in Cadence on two counters. The recommended layouts used **5.23% and 2.28% less wire** than their respective baselines. Both passed setup and hold timing with zero reported design-rule violations.

[Genus](#genus-synthesis) · [Innovus](#innovus-physical-design) · [All 28 scores](docs/scorecards.md) · [Tool validation](#validation-in-cadence) · [Reproduction guide](docs/reproduction.md)

[Explore the hardware in Side A](https://github.com/samruddhisangole82/automated-rtl-to-layout-ml-ppa-optimization) for the Verilog designs, verification benches, timing constraints and routed results.

## From forecasts to routed hardware

<table>
<tr>
  <td width="33%" align="center" valign="top">
    <a href="docs/media/density.mp4"><img src="docs/media/density.gif" width="240" alt="Measured density versus the copied baseline and the ML forecast"></a><br>
    <a href="docs/media/density.mp4"><strong>Placement density</strong></a><br>
    10 s · MP4
  </td>
   <td width="33%" align="center" valign="top">
    <a href="docs/media/counter-3d-nangate45.mp4"><img src="docs/media/counter-3d-nangate45-30fps.webp" width="240" alt="3D view of the metal layers and signal routes on the baseline and ML-selected counter floorplans"></a><br>
    <a href="docs/media/counter-3d-nangate45.mp4"><strong>32-bit counter in 3D</strong></a><br>
    21 s · MP4
  </td>
  <td width="33%" align="center" valign="top">
    <a href="docs/media/wirelength.mp4"><img src="docs/media/wirelength.gif" width="240" alt="Share of wirelength forecasts within each error limit"></a><br>
    <a href="docs/media/wirelength.mp4"><strong>Wirelength forecasts</strong></a><br>
    11 s · MP4
  </td>
</tr>
</table>

On **399 held-out settings**, learning from one baseline put **238 wirelength forecasts within 5%** of the measured value. Copying the baseline achieved that on 150 settings.

The counter video shows a separate OpenROAD run on Nangate45. We transferred only the selected utilization and aspect ratio from the [GPDK045 experiment](#validation-in-cadence).

## Replay the decisions

From the repository root with Python 3.11:

```bash
python -m qor
```

The [replay](qor/replay.py) ranks saved forecasts before comparing them with measured outcomes. It also recomputes placement-density metrics from 399 held-out predictions. It needs no weights, external packages or Cadence license.

## Genus synthesis

**3,184 synthesis runs · 31 RTL designs · 13 reported outputs**

Before synthesis, ExtraTrees predicts worst negative slack (WNS) from RTL structure, switching activity and constraints. After one reference run, CatBoost predicts the change in slack. A separate model estimates cell area. The engineer sets the required slack margin.

```mermaid
flowchart LR
    X["RTL features and candidate settings"] --> P["ExtraTrees: initial slack"]
    X --> M["Reference-assisted models"]
    R["One measured Genus run"] --> M
    M --> W["CatBoost: slack change"]
    M --> A["Histogram boosting: area"]
    W --> S["Keep feasible settings and minimize area"]
    A --> S
```

### How much does learning add to a reference?

Copying the mapped count gives every candidate the same estimate for a given reference. XGBoost reduced mean absolute error for total cell count from **769 to 406 cells** on the same held-out designs.

![Compared with copying the reference, XGBoost increased mean R² for total cells from 0.148 to 0.696, combinational cells from 0.041 to 0.663 and sequential cells from 0.773 to 0.973.](docs/figures/cells.png)

We held out one complete design at a time (LODO). Sequential counts varied on 16 of 31 designs, so only those 16 contribute to R². All 31 contribute to absolute error.

| Selected research target | Model and target representation | Mean LODO R² | Median LODO R² |
| :--- | :--- | ---: | ---: |
| Sequential cells | XGBoost · count | 0.973 | 0.993 |
| WNS | CatBoost · measured slack as input | 0.858 | 0.933 |
| Cell area | HistGradientBoosting · log area | 0.722 | 0.816 |
| Leakage power | CatBoost · log power per mapped area | 0.707 | 0.838 |

**Why the deployed timing model differs:** two research models rounded to 0.858 mean R². Learning the change from the reference gave fewer false timing passes than using reference slack as an input alone (35 versus 49). With the features available to the live runner, the exported change model scored **0.856** on 2,998 non-reference rows. The pre-synthesis model scored **0.809** on all 3,184 rows.

<details>
<summary>Inspect timing errors near zero slack and area errors by design</summary>

The direct forecast below omits measured slack. Of 1,204 timing failures, it missed 50. Adding reference slack as an input missed 49, and predicting the change missed 35.

[![Absolute slack errors and false passes. Predicting the change in slack cuts false passes from 50 to 35 relative to a direct forecast without reference slack.](docs/media/timing-threshold.png)](docs/media/timing-threshold.png)

[![Measured versus predicted mapped cell area for 2,998 cases. The lowest design R² was −0.653 for cascaded_priority.](docs/media/cell-area-errors.png)](docs/media/cell-area-errors.png)

</details>

[All Genus targets](docs/scorecards.md#genus) · [Reference selection and timing comparison](docs/evaluation.md#genus) · [Training pipeline](research/genus_ml_experiment.py)

## Innovus physical design

**532 implementations · 20 designs · 133 experiments with four presets each · 15 targets**

Each experiment starts with one measured implementation. The model estimates how the other three presets change the result. We exclude that first run from scoring and compare all methods on the same alternatives.

```mermaid
flowchart LR
    N["Mapped netlist"] --> B["Measure baseline"]
    N --> X["Genus metrics and preset features"]
    B --> D["Predict change for each preset"]
    X --> D
    B --> H["Carry forward hold slack"]
    D --> F{"Timing feasible?"}
    H --> F
    F -->|Yes| R["Rank by wirelength"]
    F -->|No| S["Reject preset"]
```

### Placement density on unseen designs

Each dot is one alternative. Copying the baseline assigns the same density to three different layouts. Learning the change reduced mean error from **5.61 to 1.88 percentage points** compared with predicting before placement.

![Measured versus predicted placement density for 399 alternatives. The learned adjustment clusters closest to the diagonal.](docs/figures/density.png)

| Target | No Innovus run | Copy baseline | Learned adjustment | Adjusted model |
| :--- | ---: | ---: | ---: | :--- |
| Placement density | 0.625 | 0.223 | **0.941** | ExtraTrees |
| Wirelength | 0.383 | 0.858 | **0.975** | ExtraTrees + Genus features |
| Total power | 0.543 | 0.891 | **0.972** | ExtraTrees + Genus features |
| Cell count | 0.861 | 0.983 | **0.985** | Ridge |
| Setup slack | −0.039 | 0.992 | **0.994** | ExtraTrees |

These are mean LODO R² scores. **Predicting absolute values and ranking settings are different tasks.** Setup slack scored 0.994, but the mean Spearman correlation between predicted and measured preset rankings was only 0.414. Density ranked more consistently at 0.921.

[![Measured versus predicted setup slack, routed wirelength and power for 399 alternative settings. Mean held-out R² is 0.994, 0.975 and 0.970 respectively.](docs/media/layout-predictions.png)](docs/media/layout-predictions.png)

The power forecast in the plots uses the Innovus baseline alone (R² 0.970). Adding Genus features raised it to 0.972 in the table.

<details>
<summary>Compare all four methods, including a fixed adjustment for each preset</summary>

[![Mean held-out R² for six outcomes across four methods, from no physical measurement to learning from one baseline.](docs/media/baseline-methods.png)](docs/media/baseline-methods.png)

</details>

[All Innovus targets](docs/scorecards.md#innovus) · [Expanded 552-run check](docs/evaluation.md#innovus) · [Baseline comparison code](research/innovus_baseline_all_targets.py)

## Validation in Cadence

We tried three clock periods on each counter. At a **100 ps slack margin**, the 1.65 ns setting gave the smallest eligible measured area on both. With a zero-slack requirement, 1.25 ns would have won instead.

![Measured Genus area and slack. Stars identify recommendations and shading shows the feasible region.](docs/figures/genus.png)

For each selected netlist, the model ranked three Innovus alternatives and chose `A_shape`. We routed that preset and the baseline. The last column shows measured slack.

| RTL | Baseline wirelength | Forecast | Measured | Reduction | Setup / hold |
| :--- | ---: | ---: | ---: | ---: | ---: |
| [counter32](eda/rtl/counter32.v) · known | 2,836.480 µm | 2,759.69 µm | 2,688.125 µm | **5.23%** | +17 / +41 ps |
| [demo_mod_counter](eda/rtl/demo_mod_counter.v) · unseen | 2,625.825 µm | 2,563.65 µm | 2,565.955 µm | **2.28%** | +19 / +26 ps |

[![Measured counter core outlines. Shape increases the number of cell rows from 22 to 35 on the binary counter and from 21 to 34 on the mixed-radix counter.](docs/media/core-outlines.png)](docs/media/core-outlines.png)

The unseen counter is structurally similar to the training example. Only the selected alternative was routed, so these measurements show improvement over the baseline, not an exhaustive optimum.

[Preset settings](docs/reproduction.md) · [Measured errors](results/demo_errors.csv) · [Live runner](deployment/live_demo.py)

## Train a small model

```bash
python -m pip install scikit-learn==1.7.2
python -m qor.train
python -m unittest discover -s tests -v
```

The [small experiment](qor/train.py) trains on baseline density and preset indicators from the [included dataset](examples/density.csv). The full models use additional inputs. See the [research source guide](research/README.md) for feature extraction, validation and model export, and the [inference API](deployment/inference.py) for prediction. The full training archive, fitted weights, process libraries and licensed tools are external to this repository.
