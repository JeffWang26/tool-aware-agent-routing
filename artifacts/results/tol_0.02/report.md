Costs are estimates of active inference compute, excluding cold starts, idle time, failed requests, storage, and router CPU. Actual expenditure must be reconciled with the Modal invoice.

# Routing Experiment Report

BFCL V3 single-turn Python subset, graded with the pinned official AST checker. These are not full BFCL leaderboard scores.

Tasks: 2309; grouped splits: train=1982 (379 groups), validation=130 (28 groups), test=197 (53 groups)

Connected components sharing tool names or identical user requests never cross splits. Scalers, classifiers, and cost regressors are fitted on training data only.

Validation selection: allow an accuracy decrease of 0.02 relative to Always Large; choose the cheapest feasible candidate. If none is feasible, choose the most accurate candidate and flag it in metadata. Test results never select parameters.

| Method | Test accuracy | 95% CI | Accuracy difference vs Large: 95% CI | USD / 1,000 tasks | Cost saving | Large-model fraction |
|---|---:|---|---|---:|---:|---:|
| always_small | 59.9% | [50.9%, 68.9%] | [-25.3%, -4.9%] | 0.5414 | 75.5% | 0.0% |
| always_large | 74.6% | [67.4%, 83.2%] | [+0.0%, +0.0%] | 2.2053 | 0.0% | 100.0% |
| rule | 69.5% | [62.7%, 77.1%] | [-13.4%, +1.2%] | 1.4864 | 32.6% | 52.3% |
| random_0.1 | 59.9% | [50.9%, 68.9%] | [-25.3%, -4.9%] | 0.7143 | 67.6% | 10.2% |
| random_0.25 | 64.0% | [55.8%, 71.9%] | [-19.6%, -2.4%] | 0.9649 | 56.2% | 24.9% |
| random_0.5 | 67.5% | [60.5%, 75.6%] | [-14.6%, -0.6%] | 1.4154 | 35.8% | 49.7% |
| query_a | 74.6% | [67.4%, 83.2%] | [+0.0%, +0.0%] | 2.2315 | -1.2% | 99.5% |
| query_b | 73.1% | [64.6%, 82.5%] | [-5.7%, +1.1%] | 1.9329 | 12.4% | 91.4% |
| tool_a | 73.6% | [66.2%, 82.6%] | [-3.5%, +0.0%] | 2.1487 | 2.6% | 93.9% |
| tool_b | 70.6% | [63.2%, 78.6%] | [-10.6%, +1.1%] | 1.4795 | 32.9% | 58.4% |
| extended_a | 68.5% | [62.0%, 76.1%] | [-11.6%, -1.5%] | 1.6675 | 24.4% | 62.4% |
| extended_b | 73.1% | [65.4%, 82.2%] | [-3.4%, +0.0%] | 2.0385 | 7.6% | 89.8% |
| without_num_tools_b | 70.1% | [62.1%, 79.1%] | [-10.8%, +0.6%] | 1.4530 | 34.1% | 57.4% |
| without_num_parameters_b | 70.1% | [62.8%, 78.0%] | [-10.1%, -0.5%] | 1.6445 | 25.4% | 70.1% |
| without_num_required_b | 70.6% | [61.8%, 80.3%] | [-9.9%, +0.0%] | 1.6854 | 23.6% | 76.1% |
| without_schema_length_b | 71.1% | [63.6%, 79.8%] | [-8.7%, +0.0%] | 1.6891 | 23.4% | 69.5% |
| oracle_upper_bound | 80.2% | [74.2%, 87.3%] | [+1.6%, +9.1%] | 0.8249 | 62.6% | 20.8% |

Intervals use 2,000 paired cluster-bootstrap draws over test tool groups, holding trained models fixed. They do not include retraining uncertainty.

## Research questions

RQ1: compare query_a with tool_a and query_b with tool_b; without_* removes individual schema features.

RQ2: compare tool_a with tool_b. B trades predicted accuracy gain against predicted incremental cost; lambda is measured per dollar.

A Ridge regressor fits log observed active-compute cost on training tasks. Online routing reads request and tool features only.

## Interpretation and limitations

There are 2309 tasks, including 197 test tasks. Small samples and uneven tool groups support exploratory conclusions only. An interval spanning zero does not establish improvement or equivalence. Any additional split-sensitivity analysis must be specified in advance; do not select seeds using test scores.

oracle_upper_bound knows the labels and is only an offline ideal bound. test_curve.csv visualizes a predefined grid; do not select thresholds from it.

Inference cost excludes paired data collection, router training, Python inference, networking, failed requests, and deployment overhead. Recorded collection costs are in observations.jsonl.

Overall correctness combinations: `{"small_0_large_0": 306, "small_0_large_1": 315, "small_1_large_0": 82, "small_1_large_1": 1606}`. B has little routing signal when large-only successes are rare.

Per-category and macro accuracy are in metrics.json; paired RQ1/RQ2 differences and intervals are in paired_comparisons.json.

Splits, configuration, versions, and selected thresholds are in metadata.json and splits.json. Changing the training seed does not alter frozen splits. Register any further split-sensitivity study separately. Load routers.joblib only from trusted sources.
