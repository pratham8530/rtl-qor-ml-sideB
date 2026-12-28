# Experiment source

Start with [the export script](export_cadence_models.py) to see the actual feature lists and models chosen for deployment. The scripts in this directory are the research pipeline, not prerequisites for [the offline replay](../README.md).

| Step | Implementation | Inputs beyond this repository |
| --- | --- | --- |
| Derive features | [RTL parameters and netlist statistics](../eda/scripts/features/extract_parameterized_rtl_features.py), [VCD activity](../eda/scripts/features/extract_richer_vcd_activity_features.py), [mapped cells](../eda/scripts/features/extract_mapped_cell_features.py) | Experiment definitions, Yosys, simulation traces and area logs |
| Repair historical joins | [Reference reconciliation](reconcile_genus_reference_archive.py), [label checks](followup_audit.py) | Lab archive, earlier linkage tables and source reports |
| Compare synthesis models | [Genus screen](genus_ml_experiment.py), [two-stage path counts](genus_two_stage_violations.py) | Feature matrix and reference experiment IDs |
| Evaluate selected recipes | [Benchmark](genus_final_benchmark.py), [optimization](genus_final_optimization.py) | Reconciled data and reference map |
| Evaluate physical design | [Innovus screen](innovus_ml_experiment.py), [feature and ranking tests](innovus_existing_data_optimization.py) | Complete four-preset experiments and matching Genus inputs |
| Check all 15 targets | [Baseline comparison](innovus_baseline_all_targets.py), [expanded recheck](innovus_baseline_winner_recheck.py) | Original out-of-fold checkpoints and expanded cohort |
| Package for inference | [Export](export_cadence_models.py) | See [artifact layout](../docs/reproduction.md) |

The `followup_*.py` modules share historical data checks, feature preparation and evaluation functions. Run research scripts from this directory so their relative checkpoint paths resolve. Use a separate working copy when generating new results. The original sweeps use more models than the export. A full sweep is not required to inspect the selected recipes.

The public copy uses relative paths for private inputs. The exporter reads the archived method summary from [results](../results/innovus_methods.csv) and checks the original Innovus data digest rather than requiring a machine-specific manifest. The selected recipe scores are validation statistics; fitting the final weights on all eligible rows is a separate operation.
