# Exploratory RouterBench-style comparison

The held-out BFCL test set was inspected before this experiment. Each selected operating point uses validation only. The original router decisions and curves come from the archived primary experiment. The test curves are descriptive.

Validation target: 69.00%. Test tasks: 197 in 53 groups.

| Method | Correct | Accuracy | USD / 1,000 | Saving vs 32B | 32B rate | Validation met | AIQ |
|---|---:|---:|---:|---:|---:|---|---:|
| always_small | 118 | 59.90% | 0.541 | 75.45% | 0.00% | – | – |
| always_large | 147 | 74.62% | 2.205 | 0.00% | 100.00% | – | – |
| query_b | 144 | 73.10% | 1.933 | 12.35% | 91.37% | Yes | 68.26% |
| tool_a | 145 | 73.60% | 2.149 | 2.57% | 93.91% | Yes | 68.67% |
| tool_b | 140 | 71.07% | 1.731 | 21.49% | 73.10% | Yes | 68.93% |
| extended_a | 147 | 74.62% | 2.182 | 1.04% | 97.97% | Yes | 68.04% |
| extended_b | 144 | 73.10% | 2.038 | 7.57% | 89.85% | No | 68.61% |
| knn_query_b | 146 | 74.11% | 2.110 | 4.34% | 95.43% | No | 69.53% |
| oracle_upper_bound | 158 | 80.20% | 0.825 | 62.60% | 20.81% | – | – |
| mlp_query_b | 132 | 67.01% | 1.612 | 26.91% | 64.47% | No | 68.54% |
| schema_cascade | 131 | 66.50% | 1.002 | 54.55% | 16.75% | No | 68.52% |
| zero_router | 144.782 | 73.49% | 2.078 | 5.77% | 92.35% | Yes | 67.26% |

KNN and MLP share character TF-IDF training data and the Query-only B cost models. MLP compresses the text features with up to 64 SVD components and regresses both correctness labels. The schema cascade always pays for 3B, plus 32B when it escalates. Its gates only use the small output and provided tool definitions. Zero Router reports expected outcomes from one validation-selected request-independent probability.

AIQ is average accuracy along the upper cost–quality envelope on the shared interval from the Always Small mean cost to the Always Large mean cost. All frontiers include both single-model endpoints as available policies. Interpolation describes mixtures of entire policies; Oracle is plotted as an offline reference point. The reported selected operating points come from validation, independently of the test-set AIQ envelope.

Paired 95% intervals resample the same test tool groups for both methods, with fitted models and the Zero Router probability held fixed. Cost estimates include recorded active inference only.

MLP training reached the fixed 200-iteration limit.
