# Exploratory Routing Study: Combined Analysis

No stable, substantial routing advantage simultaneously meeting accuracy noninferiority and lower cost survived conservative multiple-comparison checks. Model family, calibration, and direct gain prediction were evaluated without any model API calls.
The original study, mixed-data calibration study, and Live-only calibration study are retained. Both extensions are exploratory. The table uses fixed representative configurations, not a test-selected confirmatory winner.

## Experiments completed

- Three feature sets: query, tool, and extended.
- Logistic regression and fixed shallow HGB, each with raw/calibrated probabilities and A/B rules.
- Direct signed-gain Ridge/HGB and four-state joint HGB.
- Round 1: 33 configurations; calibrators use nested group OOF predictions from mixed old/Live training tasks.
- Round 2: 33 configurations; base models still use all training tasks, but calibrators use Live training OOF predictions only. Raw and direct-gain configurations are repeated controls, so these are not 66 independent model families.
- Thresholds use group OOF predictions for the 982 Live training tasks. External validation (130 tasks) and test (197 tasks) are evaluation only. Selection using all 1,982 OOF training tasks is a saved sensitivity check.
- Always Small/Large are explicit candidates. Threshold selection and fallback changed from the original protocol, so new/old differences cannot be attributed solely to model family.
- Each round has 41 paired comparisons with 10,000 tool-group bootstrap draws, holding fitted models fixed. Retraining uncertainty is excluded. Costs estimate active compute, not total invoices.

## Representative test results

|Configuration|Mixed calibration: accuracy / saving|Live calibration: accuracy / saving|
|---|---|---|
|always_large|74.62% / 0.00%|74.62% / 0.00%|
|original_tool_b|71.07% / 21.49%|71.07% / 21.49%|
|tool_lr_raw_b|73.60% / 3.54%|73.60% / 3.54%|
|tool_lr_cal_b|73.10% / 2.52%|74.62% / 0.53%|
|tool_hgb_raw_a|74.11% / 2.48%|74.11% / 2.48%|
|tool_hgb_cal_a|74.62% / 1.54%|74.62% / 0.00%|
|tool_hgb_cal_b|74.11% / 5.74%|74.62% / 0.00%|
|tool_gain_ridge_b|74.62% / 0.00%|74.62% / 0.00%|
|tool_gain_hgb_b|73.10% / 2.52%|73.10% / 2.52%|
|tool_joint_hgb_b|74.11% / 3.09%|74.11% / 3.09%|
|extended_lr_cal_a|74.62% / 2.96%|74.11% / 3.34%|
|extended_hgb_cal_a|73.60% / 4.11%|67.51% / 34.28%|

## Interpretation

1. Nonlinearity did not consistently win. Tool-HGB raw B selected the Always Large fallback. Tool-HGB raw A achieved 74.11% accuracy and 2.48% savings, a small tradeoff.
2. Mixed-calibrated tool-HGB A achieved 74.62% accuracy and 1.54% savings. Its comparison with query-HGB A (Always Large) showed an unadjusted positive signal, but simultaneous bounds did not pass, and Live-only calibration did not reproduce the saving. This configuration cannot establish the hypothesis by itself.
3. Mixed-calibrated tool-HGB B achieved 74.11% accuracy and 5.74% savings. Its one fewer correct answer did not establish one-percentage-point noninferiority. A feasible point estimate does not establish statistical noninferiority.
4. Direct gain-HGB achieved 73.10% accuracy and 2.52% savings; joint-HGB achieved 74.11% and 3.09%. Neither consistently improved on the controlled LR baseline.
5. On 1,000 old training tasks, small/large accuracy was 87.5%/93.7%. On 982 Live training tasks, it was 63.24%/75.97%. Mixed calibration worsened tool-LR test Brier from 0.2358 to 0.2486.
6. Live-only calibration improved the HGB small-model mean probability from 70.37% to 62.98% (observed: 59.90%) and Brier from 0.2483 to 0.2381. AUC remained 0.591, so better average calibration did not create better ranking.
7. Live-only LR calibration learned negative slopes: -0.419 for small and -0.635 for large. Small-model test AUC reversed from 0.625 to 0.375 and Brier worsened to 0.2604. This diagnoses unstable OOF scores and cross-group generalization; it must not be hidden by selecting a favorable calibration method after testing.

## Tool-group concentration is a major limitation

One training connected component contains 826 tasks, including 824 Live tasks: 83.91% of Live training data. Group isolation prevents distributing it across folds. The five held-out folds contain 826, 433, 241, 241, and 241 tasks. The second fold has no Live tasks; the others are also domain-imbalanced.
Most Live OOF predictions therefore come from a model trained on only the other 158 Live training tasks, whereas the final model sees all 982. The calibrator can encounter a score distribution different from that of the final model. Increasing router complexity or changing random seeds cannot by itself fix this structural limitation.

## Hypothesis assessment

- Small/large accuracy-cost tradeoff: supported.
- Tool features improve deployment tradeoffs: limited local signals, without robust confirmatory support.
- B generally outperforms A: not supported. Larger savings often accompany accuracy loss, and strict constraints frequently select Always Large.
- Equal accuracy on this test set does not establish population equivalence. A degenerate bootstrap interval from zero observed differences cannot exclude risks in unobserved tool types.
- No comparison passed each round's conservative simultaneous bounds. This was not a confirmatory preregistered noninferiority trial.

## Recommended next steps

Keep the original experiment as the primary study and use these extensions as robustness and failure-mechanism analysis. More near-duplicate tasks would not resolve the group-concentration problem.
Further research needs a justified tool-family definition, a fixed deduplication protocol, more independent Live tool groups, and a new uninspected test set. Do not split the large connected component simply to improve cross-validation scores.
A new protocol could prespecify monotonic calibration, group-robust learning, or semantic representations, while giving query-only a fair text representation. No embedding model was downloaded or semantic feature evaluated in this extension.

## Files and reproduction

- artifacts/exploration/report.md: mixed calibration. The readable code_snapshot.py is an English presentation copy; code_snapshot.original.py.gz preserves the exact source bytes referenced by plan.json.
- artifacts/exploration_live/report.md: Live-only calibration, the default exploration scheme.
- calibration.csv, selections.json, folds.json, random_matched.json, paired_comparisons.json, and routers.joblib support review.
- comparisons_vs_large.json contains paired intervals and conservative simultaneous bounds for 66 configurations against Always Large; fold_domain_diagnostics.json records fold composition.
- localization_audit.json records the English localization and verifies unchanged data, numerical results, fitted models, and historical source provenance.
