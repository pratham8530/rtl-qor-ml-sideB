# Running the project

[Overview](../README.md) · [Evaluation protocol](evaluation.md)

Use Python 3.11 from the repository root. There are three independent entry points.

## 1. Replay the two recorded decisions

```bash
python -m qor --case known
python -m qor --case unseen
python -m unittest discover -s tests -v
```

The replay uses the standard library. It does not deserialize a model, launch Cadence or refit anything.

[known.json](../examples/known.json) and [unseen.json](../examples/unseen.json) contain selected fields from the forecasts saved before measurement and the corresponding tool outputs. Periods and slack are in ns, area in µm² and wirelength in µm. The ranker receives only the candidate predictions. It rejects missing objectives, invalid values and constraint violations. Measured results enter after selection.

For synthesis we ran a separate 1.20 ns reference and measured the 1.25, 1.45 and 1.65 ns candidates. The replay applies the same 0.10 ns slack threshold to predictions and measurements. A different constraint can change the answer: with only a zero-slack requirement, the smallest measured area belongs to the 1.25 ns setting on both counters.

For routing, three forecasts were available, but only the baseline and the selected alternative were implemented on each netlist. These are the key differences in their recorded run plans:

| Setting | A_baseline | A_shape |
| --- | ---: | ---: |
| Core utilization | 60% | 50% |
| Floorplan aspect ratio | 1.0 | 2.0 |
| Placement density setting | 0.70 | 0.70 |
| SI-driven routing | Off | On |
| CTS target skew level | 0 | 1 |
| CTS buffer set ID | 0 | 1 |

The placement density setting is an input; measured placement density is an output. The presets change several parameters together, so the wirelength reduction cannot be attributed to one knob.

## 2. Train a compact regression example

Create and activate a virtual environment. For the small experiment, only scikit-learn and its dependencies are needed:

```bash
python -m pip install scikit-learn==1.7.2
python -m qor.train
```

[The CSV](../examples/density.csv) contains 399 rows, one per alternative. The small model has four inputs: the baseline value and three preset indicators. It learns the difference between measured and baseline density, then restores the baseline. The train/test splitter groups by `design`. The `actual` column supplies labels. The `direct` and `adjusted` columns are historical predictions used only for the replay.

This small experiment tests whether the baseline and preset alone are enough. It is **not** the model behind the README figures. To regenerate the figures from archived values:

```bash
python -m pip install matplotlib==3.11.1
python -m tools.figures
```

To recompute the [two model scorecards](scorecards.md) without fitting any models, run `python -X utf8 -m tools.scorecards`. This prints the tables as Markdown. The test suite compares this output with the published document. It also checks that the Genus training protocols cover the same number of candidates and that each design appears once per test partitioning.

## 3. Research and lab integration

The full workflow requires the original inputs. The repository includes the software, two RTL examples and numerical extracts, but not the workstation filesystem, raw training archive, fitted weights, PDK, commercial binaries or license configuration.

```bash
python -m pip install -r requirements.txt
python research/export_cadence_models.py --help
python deployment/live_demo.py --help
```

The requirements pin the deployment and plotting stack. Some optional research sweeps also probe for LightGBM. The screen scripts expose separate CLIs; see [research](../research/README.md) for dependencies.

### Export from the private archive

The exporter expects these paths relative to the repository root:

```text
private/innovus_train_main_800.csv
research/results_pre_new_data/
    genus_reconciled_training.csv
    genus_reference_map_training.csv
    genus_reference_row_manifest.csv
results/innovus_methods.csv       # included method comparison
```

The Innovus archive is checked against its original digest. The export code uses the original 532-row complete cohort, not the later 552-row recheck. With all private data available, `python research/export_cadence_models.py --validation targeted` fits the recipes and writes weights and a manifest under `research/outputs/cadence_model_pack/`. It can be expensive. The targeted setting computes Genus grouped CV and WNS LODO; Innovus scores come from the saved method comparison.

### Use the lab runner

Place the matching `models/` directory and `manifest.json` alongside [inference.py](../deployment/inference.py) in `deployment/`. Use only trusted model files: joblib deserialization can execute code. File hashes verify consistency with the manifest, not who created it.

```bash
python deployment/inference.py genus_reference --schema
python deployment/inference.py innovus_assisted --schema
```

The live runner expects a configured Linux project with `rtl/counter32.v`, `configs/library_map.json`, `scripts/run_experiment.py`, `scripts/dataset/build_dataset.py`, matching feature extractors and `innovus_stage2/{run_batch.py,innovus_run.tcl,collect_results.py}`. The latter site-specific files and tool environment are external. Use the lab's library mapping, Yosys, Xcelium, Genus and Innovus setup. The repository's `eda/` directory alone is not a configured project.

```bash
python deployment/live_demo.py --project /path/to/lab-project --work /path/to/new-workdir --case both --phase prepare
```

`prepare` checks membership against the manifest and writes candidate JSON. Only on a configured workstation, use the same arguments with `--phase all` to execute tools. Use a new work directory for a new experiment. The runner records predictions, input fingerprints and measurements separately. The optional `--all-innovus-alternatives` flag incurs additional runs and was **not** used for the recorded demo.
