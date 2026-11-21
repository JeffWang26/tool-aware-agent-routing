Calibration training scope: live (live: original Live training tasks only; mixed: all original training tasks).

# Offline Router Extension: Exploratory Study

The original test set was already inspected. This extension is exploratory, not a new confirmatory evaluation. No Modal or other model API was called.
New thresholds use five-fold tool-group OOF predictions for the 982 Live training tasks. Base models use all 1,982 training tasks. External validation/test data do not select parameters.
Calibration uses four-fold group OOF predictions within each outer training fold. Final calibrators use training OOF scores from the stated calibration scope. HGB uses fixed shallow-tree settings with no random early stopping.
Each feature family compares LR/HGB, raw/calibrated probabilities, and A/B rules, plus direct signed-gain Ridge/HGB and four-state joint HGB: 33 routers.
Always Small/Large are explicit threshold candidates, ensuring a feasible endpoint. This changes the original protocol; differences from old results cannot be attributed entirely to the model family.

## Test results

|Method|Accuracy|Active estimated USD / 1,000 tasks|Saving|Large-model fraction|
|---|---:|---:|---:|---:|
|always_small|59.90%|0.5414|75.45%|0.0%|
|always_large|74.62%|2.2053|0.00%|100.0%|
|query_lr_raw_a|74.62%|2.2053|0.00%|100.0%|
|query_lr_raw_b|73.60%|2.0161|8.58%|94.9%|
|query_lr_cal_a|74.62%|2.2053|0.00%|100.0%|
|query_lr_cal_b|74.62%|2.2053|0.00%|100.0%|
|query_hgb_raw_a|74.62%|2.2053|0.00%|100.0%|
|query_hgb_raw_b|73.10%|2.1588|2.11%|93.9%|
|query_hgb_cal_a|73.10%|2.0677|6.24%|92.9%|
|query_hgb_cal_b|74.62%|2.2053|0.00%|100.0%|
|query_gain_ridge_b|73.60%|2.0161|8.58%|94.9%|
|query_gain_hgb_b|72.59%|2.0779|5.78%|90.4%|
|query_joint_hgb_b|74.11%|2.1526|2.39%|97.5%|
|tool_lr_raw_a|73.10%|2.1412|2.91%|92.9%|
|tool_lr_raw_b|73.60%|2.1272|3.54%|95.4%|
|tool_lr_cal_a|73.60%|2.1381|3.05%|95.9%|
|tool_lr_cal_b|74.62%|2.1937|0.53%|99.5%|
|tool_hgb_raw_a|74.11%|2.1505|2.48%|94.4%|
|tool_hgb_raw_b|74.62%|2.2053|0.00%|100.0%|
|tool_hgb_cal_a|74.62%|2.2053|0.00%|100.0%|
|tool_hgb_cal_b|74.62%|2.2053|0.00%|100.0%|
|tool_gain_ridge_b|74.62%|2.2053|0.00%|100.0%|
|tool_gain_hgb_b|73.10%|2.1498|2.52%|96.4%|
|tool_joint_hgb_b|74.11%|2.1372|3.09%|97.5%|
|extended_lr_raw_a|72.59%|2.0352|7.71%|85.8%|
|extended_lr_raw_b|74.62%|2.2053|0.00%|100.0%|
|extended_lr_cal_a|74.11%|2.1317|3.34%|95.4%|
|extended_lr_cal_b|74.62%|2.2053|0.00%|100.0%|
|extended_hgb_raw_a|73.60%|2.0643|6.39%|88.3%|
|extended_hgb_raw_b|74.62%|2.2053|0.00%|100.0%|
|extended_hgb_cal_a|67.51%|1.4494|34.28%|50.3%|
|extended_hgb_cal_b|74.62%|2.2053|0.00%|100.0%|
|extended_gain_ridge_b|74.11%|2.1879|0.79%|98.5%|
|extended_gain_hgb_b|74.62%|2.2053|0.00%|100.0%|
|extended_joint_hgb_b|74.62%|2.2053|0.00%|100.0%|
|original_query_a|74.62%|2.2315|-1.19%|99.5%|
|original_query_b|73.10%|1.9329|12.35%|91.4%|
|original_tool_a|73.60%|2.1487|2.57%|93.9%|
|original_tool_b|71.07%|1.7314|21.49%|73.1%|
|original_extended_a|74.62%|2.1824|1.04%|98.0%|
|original_extended_b|73.10%|2.0385|7.57%|89.8%|

## Paired statistics

Paired bootstrap over test tool groups uses 10,000 draws, or the number specified in the command, holding fitted models fixed. Accuracy differences are percentage points; cost differences are USD per 1,000 tasks.
Noninferiority uses a one-percentage-point margin and a one-sided 95% lower bound. Lower cost uses a one-sided 95% upper bound. Conservative Bonferroni simultaneous bounds use alpha=0.05/(2*number of comparisons) per tail. These are exploratory checks, not preregistered confirmatory conclusions.
|Candidate vs baseline|Accuracy difference and two-sided 95% CI|Cost difference and two-sided 95% CI|One-sided noninferiority|One-sided lower cost|Simultaneous bounds pass|
|---|---|---|---|---|---|
|tool_lr_raw_a vs query_lr_raw_a|-1.52 [-4.07, +0.00]|-0.064 [-0.116, -0.019]|False|True|False|
|tool_lr_raw_b vs query_lr_raw_b|+0.00 [-2.90, +2.96]|+0.111 [-0.101, +0.342]|False|False|False|
|extended_lr_raw_a vs query_lr_raw_a|-2.03 [-4.51, +0.00]|-0.170 [-0.288, -0.069]|False|True|False|
|extended_lr_raw_b vs query_lr_raw_b|+1.02 [+0.00, +3.41]|+0.189 [+0.056, +0.386]|True|False|False|
|query_lr_raw_b vs query_lr_raw_a|-1.02 [-3.41, +0.00]|-0.189 [-0.386, -0.056]|False|True|False|
|tool_lr_raw_b vs tool_lr_raw_a|+0.51 [-2.55, +3.67]|-0.014 [-0.188, +0.099]|False|False|False|
|extended_lr_raw_b vs extended_lr_raw_a|+2.03 [+0.00, +4.51]|+0.170 [+0.069, +0.288]|True|False|False|
|tool_lr_cal_a vs query_lr_cal_a|-1.02 [-3.39, +0.00]|-0.067 [-0.224, +0.000]|False|False|False|
|tool_lr_cal_b vs query_lr_cal_b|+0.00 [+0.00, +0.00]|-0.012 [-0.044, +0.000]|True|False|False|
|extended_lr_cal_a vs query_lr_cal_a|-0.51 [-3.09, +1.31]|-0.074 [-0.229, +0.000]|False|False|False|
|extended_lr_cal_b vs query_lr_cal_b|+0.00 [+0.00, +0.00]|+0.000 [+0.000, +0.000]|True|False|False|
|query_lr_cal_b vs query_lr_cal_a|+0.00 [+0.00, +0.00]|+0.000 [+0.000, +0.000]|True|False|False|
|tool_lr_cal_b vs tool_lr_cal_a|+1.02 [+0.00, +3.39]|+0.056 [-0.036, +0.213]|True|False|False|
|extended_lr_cal_b vs extended_lr_cal_a|+0.51 [-1.31, +3.09]|+0.074 [+0.000, +0.229]|False|False|False|
|tool_hgb_raw_a vs query_hgb_raw_a|-0.51 [-1.80, +0.00]|-0.055 [-0.100, -0.020]|False|True|False|
|tool_hgb_raw_b vs query_hgb_raw_b|+1.52 [+0.00, +4.24]|+0.047 [-0.033, +0.111]|True|False|False|
|extended_hgb_raw_a vs query_hgb_raw_a|-1.02 [-3.11, +0.93]|-0.141 [-0.221, -0.074]|False|True|False|
|extended_hgb_raw_b vs query_hgb_raw_b|+1.52 [+0.00, +4.24]|+0.047 [-0.033, +0.111]|True|False|False|
|query_hgb_raw_b vs query_hgb_raw_a|-1.52 [-4.24, +0.00]|-0.047 [-0.111, +0.033]|False|False|False|
|tool_hgb_raw_b vs tool_hgb_raw_a|+0.51 [+0.00, +1.80]|+0.055 [+0.020, +0.100]|True|False|False|
|extended_hgb_raw_b vs extended_hgb_raw_a|+1.02 [-0.93, +3.11]|+0.141 [+0.074, +0.221]|True|False|False|
|tool_hgb_cal_a vs query_hgb_cal_a|+1.52 [-0.53, +4.08]|+0.138 [+0.064, +0.231]|True|False|False|
|tool_hgb_cal_b vs query_hgb_cal_b|+0.00 [+0.00, +0.00]|+0.000 [+0.000, +0.000]|True|False|False|
|extended_hgb_cal_a vs query_hgb_cal_a|-5.58 [-10.44, +0.00]|-0.618 [-0.859, -0.426]|False|True|False|
|extended_hgb_cal_b vs query_hgb_cal_b|+0.00 [+0.00, +0.00]|+0.000 [+0.000, +0.000]|True|False|False|
|query_hgb_cal_b vs query_hgb_cal_a|+1.52 [-0.53, +4.08]|+0.138 [+0.064, +0.231]|True|False|False|
|tool_hgb_cal_b vs tool_hgb_cal_a|+0.00 [+0.00, +0.00]|+0.000 [+0.000, +0.000]|True|False|False|
|extended_hgb_cal_b vs extended_hgb_cal_a|+7.11 [+1.60, +12.57]|+0.756 [+0.554, +1.010]|True|False|False|
|query_gain_ridge_b vs query_lr_raw_b|+0.00 [+0.00, +0.00]|+0.000 [+0.000, +0.000]|True|False|False|
|query_gain_hgb_b vs query_lr_raw_b|-1.02 [-3.95, +1.11]|+0.062 [-0.072, +0.256]|False|False|False|
|query_joint_hgb_b vs query_lr_raw_b|+0.51 [-1.40, +3.09]|+0.137 [+0.017, +0.319]|False|False|False|
|tool_gain_ridge_b vs tool_lr_raw_b|+1.02 [+0.00, +3.39]|+0.078 [+0.000, +0.239]|True|False|False|
|tool_gain_hgb_b vs tool_lr_raw_b|-0.51 [-3.21, +2.34]|+0.023 [-0.082, +0.160]|False|False|False|
|tool_joint_hgb_b vs tool_lr_raw_b|+0.51 [-1.42, +3.06]|+0.010 [-0.153, +0.193]|False|False|False|
|extended_gain_ridge_b vs extended_lr_raw_b|-0.51 [-1.70, +0.00]|-0.017 [-0.040, +0.000]|False|True|False|
|extended_gain_hgb_b vs extended_lr_raw_b|+0.00 [+0.00, +0.00]|+0.000 [+0.000, +0.000]|True|False|False|
|extended_joint_hgb_b vs extended_lr_raw_b|+0.00 [+0.00, +0.00]|+0.000 [+0.000, +0.000]|True|False|False|
|tool_lr_cal_b vs tool_lr_raw_b|+1.02 [+0.00, +3.39]|+0.067 [-0.028, +0.226]|True|False|False|
|tool_hgb_raw_b vs tool_lr_raw_b|+1.02 [+0.00, +3.39]|+0.078 [+0.000, +0.239]|True|False|False|
|original_tool_b vs original_query_b|-2.03 [-5.70, +1.64]|-0.202 [-0.500, +0.041]|False|False|False|
|original_tool_b vs original_tool_a|-2.54 [-5.26, -0.50]|-0.417 [-0.736, -0.203]|False|True|False|

## Interpretation and limitations

OOF results in summary.csv were used to select thresholds. Selected-policy OOF performance is optimistically selected and is not independent validation.
External validation contains 130 tasks/28 groups; test contains 197 tasks/53 groups. Multiple comparisons increase chance findings. Do not present the test leaderboard winner as a preregistered winner.
selection_sensitivity.csv also selects thresholds using all 1,982 OOF training tasks. Primary selection using Live OOF addresses a known domain difference and was designed after inspecting the original experiment.
calibration.csv includes Brier scores, AUC, predicted means, and observed means. Lower Brier is better; AUC measures ranking. Better calibration need not improve ranking or routing.
random_matched.json gives the expectation for random selection with the same number of upgrades, not the same dollar budget. Cost excludes startup, idle time, failures, storage, and router compute, and does not capture timing variation across repeated inference runs.
routers.joblib and predictions.npz contain fitted models and scores. Load joblib files only from trusted sources. Confirmatory validation requires new, previously uninspected tool groups.
