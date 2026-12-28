# Model scorecards

[Overview](../README.md) · [Evaluation protocol](evaluation.md) · [Table generator](../tools/scorecards.py)

CV uses five design-grouped folds. The other columns use leave-one-design-out validation. Scored counts designs with defined R². Mean absolute error (MAE) also includes constant-target designs. Each design has equal weight. Negative scores are retained.

## Genus

Selected research models with a measured reference. WNS appears in two units, not as two independent fits. The three dynamic power rows use 2,739 exact matches across 30 designs. Other targets use 2,998 rows across 31 designs.

| Target | Method | CV R² | Mean R² | Median R² | Scored | MAE |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| WNS (ns) | CatBoost · reference input | 0.806 | 0.858 | 0.933 | 31/31 | 0.256 ns |
| WNS (ps) | Same forecast in ps | 0.806 | 0.858 | 0.933 | 31/31 | 256 ps |
| Total negative slack | CatBoost · signed log1p | 0.529 | -0.444 | 0.598 | 31/31 | 10.9 ns |
| Violating paths | ExtraTrees · log1p | 0.405 | -0.351 | 0.523 | 31/31 | 43.5 paths |
| Cell area | HistGradientBoosting · log | 0.866 | 0.722 | 0.816 | 31/31 | 1,669 µm² |
| Total cells | XGBoost · log ratio | 0.920 | 0.696 | 0.743 | 31/31 | 406 cells |
| Sequential cells | XGBoost · raw | 0.971 | 0.973 | 0.993 | 16/31 | 13.9 cells |
| Combinational cells | XGBoost · log ratio | 0.939 | 0.663 | 0.779 | 31/31 | 391 cells |
| Leakage power | CatBoost · log per area | 0.875 | 0.707 | 0.838 | 31/31 | 0.19 µW |
| Total power | HistGradientBoosting · log | 0.639 | 0.132 | 0.756 | 30/30 | 1.55 mW |
| Internal power | Random Forest · log ratio | 0.559 | -0.151 | 0.623 | 30/30 | 1.54 mW |
| Switching power | XGBoost · log ratio | 0.590 | 0.044 | 0.663 | 30/30 | 0.289 mW |
| Runtime | ExtraTrees · log per cell | 0.763 | 0.474 | 0.590 | 31/31 | 10.1 s |

The WNS row uses measured reference slack as an input. The exported model instead learns the change in slack and uses a narrower feature set. Its mean LODO R² was 0.856. Sequential counts varied on only 16 designs. For total power, the gap between mean and median shows why a typical design alone can overstate reliability.

[Research folds](../results/genus_research_folds.csv) · [Deployment validation](../results/genus_validation.csv)

## Innovus

One measured baseline per netlist. The selected method is evaluated on 399 alternatives across 20 designs (394 for runtime). Copy means the baseline value was used unchanged. For learned adjustments, + Genus denotes added upstream features. Errors in pp are percentage points.

| Target | Method | CV R² | Mean R² | Median R² | Scored | MAE |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Setup WNS | ExtraTrees | 0.997 | 0.994 | 0.996 | 20/20 | 0.0466 ns |
| Hold WNS | Copy | 0.946 | 0.807 | 0.969 | 20/20 | 0.00889 ns |
| Setup TNS | Copy | 0.955 | 0.787 | 0.976 | 12/20 | 0.33 ns |
| Hold TNS | Copy | 0.171 | 0.119 | -0.050 | 3/20 | 0.034 ns |
| Setup violations | Copy | 0.967 | 0.759 | 0.959 | 13/20 | 0.814 paths |
| Hold violations | Copy | 0.141 | 0.080 | -0.056 | 4/20 | 0.409 paths |
| Placement density | ExtraTrees | 0.948 | 0.941 | 0.958 | 20/20 | 1.88 pp |
| Wirelength | ExtraTrees + Genus | 0.988 | 0.975 | 0.983 | 20/20 | 1,220 µm |
| Total power | ExtraTrees + Genus | 0.991 | 0.972 | 0.993 | 20/20 | 0.16 mW |
| Cell area | Ridge | 0.966 | 0.869 | 0.885 | 20/20 | 464 µm² |
| Cell count | Ridge | 0.990 | 0.985 | 0.989 | 20/20 | 58.8 cells |
| Runtime | CatBoost | 0.652 | 0.583 | 0.712 | 20/20 | 15.1 s |
| DRC violations | ExtraTrees | -0.002 | -0.133 | -0.052 | 10/20 | 0.775 violations |
| Horizontal overflow | Copy | -1.218 | -0.976 | -0.120 | 7/20 | 0.00252 pp |
| Vertical overflow | Copy | -0.227 | -0.286 | -0.139 | 18/20 | 0.00796 pp |

Methods were selected on development scores. A copied value can give a strong absolute score but cannot rank presets within one netlist. Hold TNS had only three scorable designs.

[All methods](../results/innovus_methods.csv) · [Selected recipes](../results/innovus_recipe_benchmark.csv) · [Expanded cohort](../results/innovus_recheck.csv)
