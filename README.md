# Predicting chip design outcomes from RTL to layout

Given a synthesized netlist and one completed placement and routing run, **which setting should an engineer try next?** This project uses regression models to estimate timing, power and area, rejects candidates that miss a timing constraint, then ranks the remaining options by cell area or wirelength.

The Python pipeline covers feature extraction, design-level validation, model export and a live Cadence integration. The two test designs ran through **Genus** for synthesis and **Innovus** for physical implementation.

## What one measurement buys you

On 399 alternative configurations across 20 held-out designs, an ExtraTrees model reduced mean placement-density error from **5.61 to 1.88 percentage points** after seeing one baseline per netlist. Simply copying the baseline did worse than predicting without it.

![Measured versus predicted placement density on the same 399 configurations. The learned adjustment clusters closest to the diagonal.](docs/figures/density.png)

Each point represents one configuration. The dashed line marks an exact prediction. All three panels use the same cases; scores give each design equal weight.

## Run the comparison locally

From the repository root, with Python 3.11:

```bash
python -m qor
python -m unittest discover -s tests -v
```

No Cadence installation, Python packages or weights are needed for this replay. It ranks saved forecasts **before** checking the measured outcomes and recomputes the three scores above from [held-out predictions](examples/density.csv).

To train a smaller model on the included data, install scikit-learn in a virtual environment:

```bash
python -m pip install scikit-learn==1.7.2
python -m qor.train
```

This example uses only the baseline density and candidate preset. The full model also uses design and implementation features. [Reproduction guide](docs/reproduction.md)

## From an RTL design to a recommendation

```mermaid
flowchart TD
    A[RTL, switching activity and constraints] --> B[Predict synthesis slack]
    B --> C[Measure one Genus reference]
    C --> D[Predict area and slack, then rank feasible candidates]
    D --> E[Run Genus and take the selected netlist into Innovus]
    E --> F[Measure the baseline]
    E --> G[Three candidate presets]
    F --> H[Predict slack and wirelength for each preset]
    G --> H
    H --> I[Route the shortest timing-feasible choice]
    I --> J[Check measured timing, wirelength and design rules]
```

**Genus.** The synthesis study covered 3,184 runs on 31 designs. Mean leave-one-design-out R² for worst slack was **0.809** before synthesis and **0.856** with a measured reference. The assisted score excludes the reference runs, leaving 2,998 rows. These are separate evaluation populations.

**Innovus.** Each of 133 synthesized experiments has four implementations: one baseline and three alternatives. The models predict how each alternative changes the baseline. The table compares the same alternatives across methods.

| Target | No Innovus run | Copy baseline | Learned adjustment | Mean error of adjusted model |
| :--- | ---: | ---: | ---: | ---: |
| Placement density | 0.625 | 0.223 | **0.941** | 1.88 pp |
| Wirelength | 0.383 | 0.858 | **0.975** | 1,220 µm |
| Total power | 0.543 | 0.891 | **0.972** | 0.160 mW |
| Setup slack | −0.039 | 0.992 | **0.994** | 0.0466 ns |

The first three columns are mean leave-one-design-out R². The last is mean absolute error. Setup slack illustrates why the copy baseline matters: the first run already explains most of the score. For ranking settings on the same netlist, mean Spearman correlation was **0.921 for density** but only **0.414 for setup slack**.

[Full results and limitations](docs/evaluation.md) · [Genus folds](results/genus_validation_folds.csv) · [Innovus method comparisons](results/innovus_methods.csv)

## Did the recommendations work in the tools?

We tested new clock settings on a familiar 32-bit counter and on a related mixed-radix counter absent from training. The synthesis goal was the smallest area with **at least 100 ps of slack**. We measured all three clock settings per design. The recommended 1.65 ns setting met that goal in both cases.

![Six measured Genus candidates. The star is the model choice; the shaded region is eligible under the 100 ps slack constraint.](docs/figures/genus.png)

For each selected netlist, the system ranked three Innovus presets and chose `A_shape`. We routed that alternative and compared it with the measured baseline.

| RTL | Baseline wirelength | Predicted | Measured | Reduction | Setup / hold slack |
| :--- | ---: | ---: | ---: | ---: | ---: |
| [counter32](eda/rtl/counter32.v) | 2,836.480 µm | 2,759.69 µm | 2,688.125 µm | **5.23%** | +17 / +41 ps |
| [demo_mod_counter](eda/rtl/demo_mod_counter.v) | 2,625.825 µm | 2,563.65 µm | 2,565.955 µm | **2.28%** | +19 / +26 ps |

Both routed alternatives had zero reported design-rule violations. Only the selected alternative was routed against each baseline, so the experiment establishes an improvement over the starting point, not a global optimum.

## Source guide

| Directory | What to look at |
| --- | --- |
| [qor](qor/) | Runnable ranking, metrics and a small residual-learning experiment |
| [research](research/) | Regression and classification pipelines, grouped validation, reference reconciliation and model export |
| [deployment](deployment/) | Prediction API and the tool runner that records forecasts before measurements |
| [eda](eda/) | Two RTL cases and feature extraction from RTL, simulation and mapped reports |
| [examples](examples/) · [results](results/) | Replay inputs, per-design scores, benchmark summaries and demo errors |

The full training archive, fitted model binaries, process libraries and licensed tool installation are external to this repository. [Data and execution requirements](docs/reproduction.md)
