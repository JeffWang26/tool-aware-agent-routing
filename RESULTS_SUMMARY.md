# Results Summary

## Completion and scope

- Models: Qwen2.5-3B-Instruct and Qwen2.5-32B-Instruct, both on Modal A100 80GB.
- Dataset: 2,309 BFCL single-turn Python tool-calling tasks.
- Frozen split: 1,982 training, 130 validation, and 197 test tasks, with tool/request connected components isolated across splits.
- Collection: 4,618 model responses (two per task), plus six capability-preflight responses. All responses are present; five parsing errors and two truncated answers were counted as failures where applicable.
- Original study: four prespecified accuracy tolerances; the primary tolerance is one percentage point.
- Active compute estimate including preflight: $7.04. Observed container-lifetime estimate: $19.94. Actual expenditure still requires invoice reconciliation.

## Primary test results

Costs below estimate active inference compute per 1,000 tasks, not production invoices.

| Policy | Correct / 197 | Accuracy | Estimated USD / 1,000 tasks | Saving vs Always Large |
|---|---:|---:|---:|---:|
| Always Small | 118 | 59.90% | 0.541 | 75.45% |
| Always Large | 147 | 74.62% | 2.205 | 0.00% |
| Query-only B | 144 | 73.10% | 1.933 | 12.35% |
| Tool-aware A | 145 | 73.60% | 2.149 | 2.57% |
| Tool-aware B | 140 | 71.07% | 1.731 | 21.49% |
| Extended A | 147 | 74.62% | 2.182 | 1.04% |
| Extended B | 144 | 73.10% | 2.038 | 7.57% |

Query-only uses request length. Tool-aware uses five request/tool structural features. Extended uses 14 structural and lexical features. A upgrades when predicted small-model success is low. B compares predicted accuracy gain with predicted incremental cost.

## Hypothesis assessment

**Small/large accuracy-cost tradeoff: supported.** Large is 14.72 percentage points more accurate on this test set; small is substantially cheaper. Large fixes 40 small-model failures, while small alone succeeds on 11 tasks. Routing opportunities therefore exist.

**Tool features improve routing: not robustly established.** Tool-aware B versus Query-only B has an accuracy difference of -2.03 percentage points (paired cluster-bootstrap 95% CI: -5.75 to +1.78) and cost difference of -$0.202 per 1,000 tasks (CI: -$0.495 to +$0.042). Neither interval establishes the desired combination of noninferior accuracy and lower cost.

**B outperforms A: not established.** Tool-aware B versus A has lower cost (-$0.417 per 1,000 tasks; CI: -$0.728 to -$0.196), but also lower accuracy (-2.54 percentage points; CI: -5.47 to -0.45). This is a tradeoff, not an accuracy-preserving improvement. These original intervals are unadjusted for multiple comparisons and hold fitted routers fixed.

Nonsignificant accuracy differences do not establish equivalence or noninferiority. The original one-point validation-selection tolerance is not itself a completed confirmatory noninferiority trial.

## Same-cost random control

Tool-aware B yields 410.5 correct responses per dollar of estimated active inference versus 338.4 for Always Large. At Tool-aware B's expected cost, the accuracy advantage over random routing is 0.64 percentage points (95% CI: -2.06 to +4.31). The test data leave the advantage of task-based selection uncertain.

## Main limitations and next steps

Old training tasks have small/large accuracy of 87.5%/93.7%, versus 63.24%/75.97% on Live training tasks. One connected component contains 824 of the 982 Live training tasks (83.91%). Strict group isolation makes OOF folds highly imbalanced, and calibration scores can differ from those of the final fitted model. More complex routers alone did not resolve this limitation.

The test set has only 197 tasks in 53 groups and was inspected before designing the extensions. Use the original experiment as the primary result and the extensions as robustness/failure analysis. Further confirmatory work needs more independent Live tool groups and a new uninspected test set, with a prespecified group definition, calibration method, noninferiority margin, and comparison plan. Do not split the large component or select a favorable model using current test outcomes.

## Artifacts

- [Primary report](artifacts/results/tol_0.01/report.md)
- [Additional baselines](artifacts/routerbench_full/tol_0.01/report.md)
- [Archived calibration studies](artifacts/exploration_comparison/analysis.md)
- [Cost estimates](artifacts/cost_summary.json)

Project-maintained documentation and report generators are English. Original benchmark text, labels, and recorded model outputs remain verbatim to preserve reproducibility. Exact historical source snapshots are archived in gzip files; English snapshots are presentation copies. See localization_audit.json for hashes and provenance.
