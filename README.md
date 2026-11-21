# Project v2: Accuracy-Cost Routing for Tool Calls on Modal

Private repository: [JeffWang26/tool-aware-agent-routing](https://github.com/JeffWang26/tool-aware-agent-routing). Course staff need explicit repository access; private visibility does not grant it automatically.

A standalone research project comparing `Qwen/Qwen2.5-3B-Instruct` (small) and `Qwen/Qwen2.5-32B-Instruct` (large). Model revisions are pinned in `config.json`. Each model uses one A100 80GB, BF16, vLLM 0.10.2, the Hermes tool parser, a 16,384-token context, up to 2,048 output tokens, temperature zero, and single-request concurrency. Inference uses private Modal RPC; no Fireworks key or manually configured model URL is needed.

**Current status:** data collection, the primary experiment, and two offline exploratory extensions are complete. No further cloud calls are required to inspect the results. Original benchmark records and recorded model responses are retained verbatim, including their multilingual text.

## Results at a glance

The dataset contains 2,309 tasks and 4,618 paired responses: 1,982 training, 130 validation, and 197 test tasks. On the primary test set, Always Small achieved 59.90% accuracy at estimated active cost $0.541 per 1,000 tasks; Always Large achieved 74.62% at $2.205. Original Tool-aware B saved 21.49% but lost 3.55 percentage points of accuracy. Extended A matched observed large-model accuracy but saved only 1.04%.

Two exploratory rounds evaluated 33 configurations each, including repeated controls: LR/HGB, nested group-OOF calibration, direct gain prediction, and four-state joint prediction. Small local improvements did not survive conservative simultaneous checks for noninferior accuracy and lower cost. One connected component contains 824 of the 982 Live training tasks, making cross-validation and calibration unstable.

The small/large accuracy-cost tradeoff is supported. Robust superiority of tool-aware routing or strategy B over A has not been established. Extensions used the previously inspected test set and are exploratory.

Read [the combined analysis](artifacts/exploration_comparison/analysis.md) and [the comparison figure](artifacts/exploration_comparison/tradeoff_comparison.png).

## 1. Create an environment

Run commands from the repository root with Python 3.12 installed:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps -e .
python -m unittest discover -s tests -v
```

Installation and local tests do not call a GPU. In a new terminal, change to this directory and activate `.venv` again.

## 2. Authenticate, validate, and deploy

This section is needed only for new cloud collection or paid inference, not for reviewing completed experiments.

```bash
modal setup
modal token info
python -m tool_router doctor
python -m tool_router prepare
modal deploy modal_app.py
```

- `modal setup` opens browser authentication; skip it if already authenticated.
- `modal token info` checks the active account. Never put tokens in source code or chat.
- `doctor` validates local SDK and model configuration without a cloud inference call.
- `prepare` verifies bundled tasks, the official checker, and group isolation, and freezes the study registration. Repeating it does not change splits.
- `modal deploy` builds the vLLM image and deploys private RPC services. It does not prewarm GPU containers. The first call downloads and loads model weights and can take several minutes.

Confirm account credits and A100 80GB quota in Modal. Services scale down after 60 idle seconds, with zero minimum containers and at most one container per model/revision combination.

## 3. Capability preflight

```bash
python -m tool_router preflight --budget-usd 2
```

Tests single, repeated same-tool, and multiple-tool calls for both models: six responses. Saved checks resume without repeat calls. Continue only when `passed` is true. Inspect `artifacts/preflight/results.json` and cloud logs after failures; parser or deployment failures are not evidence of model weakness.

## 4. Fixed training-only pilot

```bash
python -m tool_router collect --pilot --budget-usd 10
python -m tool_router pilot
```

Collects 400 responses for 200 frozen training tasks, then grades them offline into `artifacts/pilot.json`. Review accuracy, large-only successes, small-only successes, cost, truncation, and parsing errors. Pilot differences do not prove that a router can identify valuable upgrades. Do not select models after viewing test scores.

## 5. Full collection and resumption

```bash
python -m tool_router plan
python -m tool_router collect --budget-usd 30
```

`plan` makes no model call. Its reservation assumes up to 180 active seconds per remaining request and is not a bill forecast. Full collection requires 4,618 responses; pilot responses are reused.

**`--budget-usd` checks cumulative estimated active cost for successful requests in this output directory. It is neither an additional allowance nor a hard Modal account spending cap.** Startup, idle time, failures, storage, and other charges are excluded. To raise a cumulative allowance from $30 to $40, use `--budget-usd 40`.

Budget-only stops can resume. After a timeout or provider error, inspect saved responses, `artifacts/run/errors.jsonl`, `artifacts/rpc_attempts.jsonl`, cloud logs, and billing before retrying. A request without a received answer can still incur a charge.

## 6. Primary offline experiment

```bash
python -m tool_router experiment
open artifacts/results/tol_0.01/report.md
open artifacts/results/tol_0.01/tradeoff.png
```

Training fits success and cost predictors; validation selects thresholds; test reports performance. Missing paired responses prevent evaluation. The primary tolerance is one percentage point below Always Large; sensitivity tolerances are zero, 0.5, and two percentage points. Do not choose the primary tolerance from test results.

Directories: `tol_0`, `tol_0.005`, `tol_0.01`, and `tol_0.02`.

- `report.md`, `summary.csv`, `metrics.json`: accuracy, active cost estimates, upgrade rates, and cluster-bootstrap intervals.
- `paired_comparisons.json`: query-only/tool-aware and A/B comparisons.
- `random_matched.json`: random-selection expectations at the same number of upgrades, not the same dollar cost.
- `routers.joblib`: fitted policies. Load only trusted files.
- `validation_curve.csv`, `test_curve.csv`: predefined threshold curves. Test curves are descriptive and cannot select thresholds.

Query-only uses request length. Tool-aware adds tool count, total top-level parameter count, required-parameter count, and schema length. Extended adds nine structural and lexical features; lexical similarity is not semantic embedding similarity.

A upgrades when predicted small-model success is below a threshold. B upgrades when predicted accuracy gain exceeds a weighted predicted cost increase. Baselines include Always Small/Large, rules, random upgrades, and schema-feature ablations.

Run the exploratory RouterBench-style kNN comparison on the saved responses:

```bash
python -m tool_router compare-knn --out artifacts/knn_comparison
```

`knn_query_b` averages paired correctness over similar training requests using character TF-IDF and cosine similarity. It shares Query-only B's cost predictors and B rule. Validation selects the neighbor count and cost weight at the one-point tolerance. See `report.md`, `metadata.json`, and `paired_comparisons.json` in the comparison directory for the held-out results and paired intervals.

### RouterBench-style comparison

```bash
python -m tool_router compare-routerbench --out artifacts/routerbench_comparison
```

Run the full sensitivity study at 0, 0.5, 1, and 2 percentage points of allowed validation accuracy loss:

```bash
python -m tool_router compare-routerbench --all-tolerances --out artifacts/routerbench_full
```

The full run writes a combined `summary.csv` and an index in `report.md`, with a separate report and paired intervals under each `tol_*` directory. Each comparison reads the matching archived original-study results in `artifacts/results/`.

1. Reuse the frozen BFCL splits and cached 3B/32B outputs. Fit the text kNN and MLP on training requests only. They use the same character TF-IDF representation, length-based cost predictors, and B decision rule. The MLP takes up to 64 SVD components as input.
2. Compare against the original routers, Always Small/Large, and the offline Oracle. Add Zero Router, which assigns the same probability of using 32B to every request, and a two-stage cascade that escalates from 3B when its output fails a parser or schema check. Cascade escalation pays for both models. Its checks use the provided schemas and generated calls.
3. Use the original one-point validation tolerance for the primary comparison and the registered tolerances for sensitivity analysis. The cascade considers parsing, structure, and type checks. Use the same 197 test tasks and resample the same tool groups when estimating paired differences.
4. Report test accuracy, estimated cost per 1,000 tasks, savings, and 32B usage. For AIQ, use the same budget interval for each method, bounded by the mean costs of Always Small and Always Large on the test set, and allow both single-model endpoints in each frontier. Curves summarize the tested policy families and do not select the operating points.

Outputs include `report.md`, `summary.csv`, `paired_comparisons.json`, `metadata.json`, and `tradeoff.png`. This is exploratory because the original test set has already been inspected. The comparison runs entirely on the cached data.

## 7. Route a new task

```bash
python -m tool_router route --task examples/task.json --method extended_b
python -m tool_router route --task examples/task.json --method extended_b --execute --budget-usd 1
```

The first command only selects a model. The second makes one paid inference call to the selected model. Returned tools are never executed. These commands use the original primary-study router; they do not automatically deploy an exploratory winner. Redeploy the Modal app first if it has been stopped.

## 8. Export costs and stop the app

After collection, allow idle containers to exit and check the dashboard. Create the destination directory **before** downloading multiple ledger files:

```bash
mkdir -p artifacts/ledger
modal volume get tool-router-v2-ledger / artifacts/ledger --force
python -m tool_router costs --ledger-dir artifacts/ledger
modal app stop tool-router-v2
```

If `artifacts/ledger` is already a file, preserve it under a different name before creating the directory. Otherwise the CLI can write multiple exports into one file.

`artifacts/cost_summary.json` separates successful active inference from observed container lifetime. Current estimates, including preflight, are about $7.04 active and $19.94 observed lifetime. Neither is the final invoice. Resource allocation, image loading, forced termination, CPU/memory accounting, storage, and networking can differ from estimates.

To record the actual application-specific expenditure from the Modal dashboard:

```bash
python -m tool_router costs --ledger-dir artifacts/ledger --invoice-usd 12.34
```

Replace the example value with your actual amount. Stopping the app preserves weight and ledger volumes. Do not stop it during collection. Offline cost savings need not equal production invoice savings when two GPUs stay warm at low traffic.

## 9. Completed offline extensions

- `artifacts/exploration`: mixed old/Live calibration, 33 configurations.
- `artifacts/exploration_live`: Live-only calibration, 33 configurations, including repeated raw/direct-gain controls.
- `artifacts/exploration_comparison`: combined analysis, paired comparisons against Always Large, and fold-domain diagnostics.

Extensions compare LR/shallow HGB, nested group-OOF sigmoid calibration, direct signed-gain Ridge/HGB, and four-state joint HGB. Thresholds use training Live OOF predictions only; external validation/test never select them. Always Small/Large are explicit candidates, unlike the original B grid's fallback behavior. These protocol changes must be disclosed.

```bash
open artifacts/exploration_comparison/analysis.md
open artifacts/exploration_comparison/tradeoff_comparison.png
python -m tool_router.exploration_analysis
```

English localization changed report-writing source bytes. Historical plans retain their original source hashes. Exact original snapshots are preserved in `code_snapshot.original.py.gz`; readable `code_snapshot.py` files are English presentation copies. `localization_audit.json` records hashes. Numerical results and fitted models are unchanged.

To rerun using current English source, use new output directories:

```bash
python -m tool_router explore --out artifacts/exploration_live_en --calibration-scope live --bootstrap 10000
python -m tool_router explore --out artifacts/exploration_mixed_en --calibration-scope mixed --bootstrap 10000
```

These commands do not call model APIs or require a running Modal deployment. Changes to code, data, or protocol require a fresh output directory. The analysis command reviews the two original saved extension directories.

## Scope and provenance

Data and the unmodified official AST checker are pinned to a BFCL commit; the checker license is included. Original benchmark text, ground truth, and recorded model outputs remain verbatim to preserve scoring and hashes. Multilingual benchmark content is experimental data, not project documentation.

The test set has 197 tasks in 53 groups. Results are exploratory and not full BFCL leaderboard scores. Prior model selection and inspection of the original test set must be disclosed. Original results are the primary study; extensions are robustness and failure-mechanism analysis. New confirmatory evidence requires new, uninspected tool groups.

References: [Modal vLLM example](https://modal.com/docs/examples/vllm_inference), [Modal parametrized classes](https://modal.com/docs/guide/parametrized-functions), [Modal pricing](https://modal.com/pricing), [vLLM tool calling](https://docs.vllm.ai/en/v0.10.2/features/tool_calling.html), [Qwen 3B](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct), [Qwen 32B](https://huggingface.co/Qwen/Qwen2.5-32B-Instruct).
