"""Offline cost-quality comparison using the repository's paired observations."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import query, read_jsonl, write_json, write_jsonl
from .experiment import (
    cost_weight_grid, decisions, metrics, predict_costs, run_experiment, select_candidate, split_indices, write_csv,
)
from .exploration import bootstrap_weights
from .provider import json_schema


PREDICTIVE = ("query_b", "tool_a", "tool_b", "extended_a", "extended_b", "knn_query_b")
GATES = ("parse", "structure", "types")
JSON_TYPES = {"object": dict, "array": list, "string": str, "boolean": bool,
              "integer": int, "number": (int, float), "null": type(None)}


def violates_schema(value, schema, check_types):
    kind = schema.get("type")
    expected = JSON_TYPES.get(kind)
    if expected is not None and (check_types or kind == "object"):
        if not isinstance(value, expected) or (kind in ("integer", "number") and isinstance(value, bool)):
            return True
    if check_types and "enum" in schema and value not in schema["enum"]:
        return True
    if kind == "object" and isinstance(value, dict):
        properties = schema.get("properties")
        if not set(schema.get("required", ())) <= value.keys():
            return True
        if properties is not None:
            return not value.keys() <= properties.keys() or any(
                violates_schema(item, properties[key], check_types) for key, item in value.items()
            )
    if kind == "array" and isinstance(value, list) and "items" in schema:
        return any(violates_schema(item, schema["items"], check_types) for item in value)
    return False


def cascade_gate(task, small, gate):
    if small.get("parse_error") or small.get("finish_reason") == "length":
        return True
    if gate == "parse":
        return False
    schemas = {tool["name"]: json_schema(tool["parameters"]) for tool in task["tools"]}
    calls = small.get("calls", [])
    return not calls or any(
        len(call) != 1 or any(
            name not in schemas or violates_schema(args, schemas[name], gate == "types")
            for name, args in call.items()
        ) for call in calls
    )


def expected_outcomes(probability, correct, costs):
    return ((1 - probability) * correct[:, 0] + probability * correct[:, 1],
            (1 - probability) * costs[:, 0] + probability * costs[:, 1])


def zero_probability(correct, costs, target):
    small_accuracy, large_accuracy = correct.mean(axis=0)
    probabilities = [0., 1.]
    if large_accuracy != small_accuracy:
        probabilities.append(float(np.clip((target - small_accuracy) / (large_accuracy - small_accuracy), 0, 1)))
    candidates = []
    for probability in probabilities:
        accuracy, cost = expected_outcomes(probability, correct, costs)
        candidates.append({"parameter": probability, "accuracy": float(accuracy.mean()),
                           "avg_cost_usd": float(cost.mean()), "large_fraction": probability})
    return select_candidate(candidates, target)


def frontier(points, low, high):
    """Non-decreasing upper convex hull, clipped to a shared budget interval."""
    if low >= high:
        raise ValueError("AIQ requires a positive shared budget interval")
    hull = []
    for cost, quality in sorted(set(points), key=lambda point: (point[0], -point[1])):
        if hull and quality <= hull[-1][1]:
            continue
        while len(hull) > 1:
            x0, y0 = hull[-2]
            x1, y1 = hull[-1]
            if (y1 - y0) * (cost - x1) > (quality - y1) * (x1 - x0):
                break
            hull.pop()
        hull.append((cost, quality))
    x, y = np.asarray(hull).T
    budget = np.r_[low, x[(low < x) & (x < high)], high]
    quality = np.interp(budget, x, y)
    aiq = np.sum(np.diff(budget) * (quality[:-1] + quality[1:]) / 2) / (high - low)
    return budget, quality, float(aiq)


def mlp_scores(knn, train_success, validation_queries, test_queries, seed):
    if knn.train_vectors is None:
        validation = np.tile(knn.prior, (len(validation_queries), 1))
        test = np.tile(knn.prior, (len(test_queries), 1))
        return validation, test, {"iterations": 0, "max_iterations": 200}

    train = knn.train_vectors
    validation = knn.vectorizer.transform(validation_queries)
    test = knn.vectorizer.transform(test_queries)
    steps = []
    if train.shape[1] > 1:
        steps.append(TruncatedSVD(n_components=min(64, *train.shape), random_state=seed))
    else:
        train, validation, test = (matrix.toarray() for matrix in (train, validation, test))
    regressor = MLPRegressor(hidden_layer_sizes=(64,), max_iter=200, random_state=seed)
    estimator = make_pipeline(*steps, StandardScaler(), regressor).fit(train, train_success)
    return (np.clip(estimator.predict(validation), 0, 1), np.clip(estimator.predict(test), 0, 1),
            {"iterations": regressor.n_iter_, "max_iterations": regressor.max_iter})


def run_comparison(rows, config, out):
    out = Path(out)
    tolerance = config["accuracy_tolerance"]
    reference = Path("artifacts/results") / f"tol_{tolerance:g}"
    original = json.loads((reference / "metadata.json").read_text())
    with TemporaryDirectory(prefix="routerbench-predictive-") as scratch:
        scratch = Path(scratch)
        primary = run_experiment(rows, config, scratch, include_knn=True)
        new_points = read_curves(scratch / "test_curve.csv", {"knn_query_b"})
        new_choices = read_jsonl(scratch / "test_decisions.jsonl")
        with (scratch / "validation_curve.csv").open(newline="") as f:
            knn_candidates = [point for point in csv.DictReader(f) if point["method"] == "knn_query_b"]
        models = joblib.load(scratch / "routers.joblib")
    if original["config"] != config or original["tasks_sha256"] != primary["tasks_sha256"]:
        raise ValueError("Archived primary results do not match the comparison data and configuration")
    out.mkdir(parents=True, exist_ok=True)
    tasks = [row["task"] for row in rows]
    tr, va, te, groups = split_indices(tasks, config["seed"])
    y = np.array([[row[role]["success"] for role in ("small", "large")] for row in rows])
    costs = np.array([[row[role]["cost_usd"] for role in ("small", "large")] for row in rows])
    target = primary["validation_accuracy_target"]
    ids = [tasks[i]["id"] for i in te]
    curves = read_curves(reference / "test_curve.csv", set(PREDICTIVE) - {"knn_query_b"})
    curves.update(new_points)
    curves.update({"mlp_query_b": [], "schema_cascade": [], "zero_router": []})
    archived = {(row["method"], row["id"]): row for row in read_jsonl(reference / "test_decisions.jsonl")}
    archived.update({(row["method"], row["id"]): row for row in new_choices if row["method"] == "knn_query_b"})
    policies = {}
    for name in ("always_small", "always_large", *PREDICTIVE, "oracle_upper_bound"):
        if name in PREDICTIVE and name not in curves:
            continue
        decisions_for_method = [archived[name, task_id] for task_id in ids]
        probability = np.array([row["selected_role"] == "large" for row in decisions_for_method], dtype=float)
        policies[name] = (probability, *expected_outcomes(probability, y[te], costs[te]))

    knn = models["knn_query_b"]["knn"]
    text = [query(task) for task in tasks]
    val_score, test_score, mlp_fit = mlp_scores(knn, y[tr], [text[i] for i in va],
                                                [text[i] for i in te], config["seed"])
    length = np.array([[len(request)] for request in text])
    cost_models = models["query_b"]["bundle"]["cost"]
    val_cost, test_cost = (predict_costs(cost_models, length[indices]) for indices in (va, te))
    grid = cost_weight_grid(costs[tr])
    mlp_candidates = [{"parameter": float(weight),
                       **metrics(decisions(val_score, val_cost, "b", weight), y[va], costs[va])} for weight in grid]
    mlp, mlp_feasible = select_candidate(mlp_candidates, target)
    for weight in grid:
        picks = decisions(test_score, test_cost, "b", weight)
        accuracy, cost = expected_outcomes(picks, y[te], costs[te])
        curves["mlp_query_b"].append((float(cost.mean()), float(accuracy.mean())))
    mlp_picks = decisions(test_score, test_cost, "b", mlp["parameter"])
    policies["mlp_query_b"] = (mlp_picks, *expected_outcomes(mlp_picks, y[te], costs[te]))

    cascade_cost = np.column_stack((costs[:, 0], costs.sum(axis=1)))
    gate_picks = {gate: np.array([cascade_gate(row["task"], row["small"], gate) for row in rows]) for gate in GATES}
    gate_candidates = [{"parameter": i, "gate": gate, **metrics(gate_picks[gate][va], y[va], cascade_cost[va])}
                       for i, gate in enumerate(GATES)]
    gate, gate_feasible = select_candidate(gate_candidates, target)
    for picks in gate_picks.values():
        accuracy, cost = expected_outcomes(picks[te], y[te], cascade_cost[te])
        curves["schema_cascade"].append((float(cost.mean()), float(accuracy.mean())))
    cascade_picks = gate_picks[gate["gate"]][te]
    policies["schema_cascade"] = (cascade_picks, *expected_outcomes(cascade_picks, y[te], cascade_cost[te]))

    zero, zero_feasible = zero_probability(y[va], costs[va], target)
    probability = np.full(len(te), zero["parameter"])
    policies["zero_router"] = (probability, *expected_outcomes(probability, y[te], costs[te]))
    selections = {name: original["selected"][name] for name in PREDICTIVE if name in original["selected"]}
    selections["knn_query_b"] = primary["selected"]["knn_query_b"]
    selections.update({name: {"validation_metrics": selection, "validation_target_met": feasible}
                       for name, selection, feasible in (("mlp_query_b", mlp, mlp_feasible),
                           ("schema_cascade", gate, gate_feasible), ("zero_router", zero, zero_feasible))})
    selections["mlp_query_b"]["fit"] = mlp_fit
    write_csv(out / "validation_candidates.csv", [
        {"method": name, "k": candidate.get("k", ""), "gate": candidate.get("gate", ""),
         "parameter": candidate["parameter"], "accuracy": candidate["accuracy"],
         "avg_cost_usd": candidate["avg_cost_usd"], "large_fraction": candidate["large_fraction"]}
        for name, candidates in (("knn_query_b", knn_candidates), ("mlp_query_b", mlp_candidates),
                                 ("schema_cascade", gate_candidates), ("zero_router", [zero]))
        for candidate in candidates
    ])
    return report_comparison(out, policies, curves, selections, ids, groups[te], config["seed"], primary)


def run_study(rows, config, out, tolerances):
    out = Path(out)
    runs = {}
    summary = []
    for tolerance in tolerances:
        name = f"tol_{tolerance:g}"
        run = run_comparison(rows, dict(config, accuracy_tolerance=tolerance), out / name)
        runs[name] = {"accuracy_tolerance": tolerance, "validation_target": run["validation_target"],
                      "report": f"{name}/report.md", "metadata": f"{name}/metadata.json"}
        summary.extend({"tolerance_pp": 100 * tolerance, **row} for row in run["summary"])

    write_csv(out / "summary.csv", summary)
    study = {"exploratory": True, "primary": f"tol_{config['accuracy_tolerance']:g}", "runs": runs,
             "summary": "summary.csv"}
    write_json(out / "study.json", study)
    lines = ["# RouterBench-style sensitivity study", "",
             "The held-out test set was inspected before this exploratory comparison. Each tolerance uses the matching archived primary-study baselines, and new operating points are selected on validation only.", "",
             "| Accuracy tolerance (pp) | Validation target | Results |",
             "|---:|---:|---|"]
    for run in runs.values():
        tolerance = 100 * run["accuracy_tolerance"]
        lines.append(f"| {tolerance:g} | {run['validation_target']:.2%} | [Report]({run['report']}) |")
    lines += ["", "[Combined metrics for every method and tolerance](summary.csv)", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return study


def read_curves(path, methods):
    curves = {name: [] for name in sorted(methods)}
    with path.open(newline="") as f:
        for point in csv.DictReader(f):
            method = point["method"]
            if method in curves:
                curves[method].append((float(point["avg_cost_usd"]), float(point["accuracy"])))
    return curves


def report_comparison(out, policies, curves, selections, ids, groups, seed, primary):
    small = policies["always_small"]
    large = policies["always_large"]
    endpoints = [(float(cost.mean()), float(accuracy.mean())) for _, accuracy, cost in (small, large)]
    low, high = sorted(cost for cost, _ in endpoints)
    frontiers = {method: frontier(endpoints + points, low, high) for method, points in curves.items()}

    summary = []
    decisions_out = []
    for method, (probability, correct, cost) in policies.items():
        summary.append({"method": method, "test_correct": float(correct.sum()), "accuracy": float(correct.mean()),
                        "usd_per_1000": 1000 * float(cost.mean()), "saving_vs_large": 1 - float(cost.mean()) / endpoints[1][0],
                        "large_fraction": float(probability.mean()), "aiq": frontiers[method][2] if method in frontiers else None,
                        "validation_target_met": selections.get(method, {}).get("validation_target_met")})
        decisions_out.extend({"id": task_id, "method": method, "large_probability": float(p),
                              "expected_correct": float(y), "expected_cost_usd": float(c)}
                             for task_id, p, y, c in zip(ids, probability, correct, cost))

    weights = bootstrap_weights(groups, repetitions=2000, seed=seed)
    weights /= weights.sum(axis=1, keepdims=True)
    comparisons = []
    for method in ("knn_query_b", "mlp_query_b", "schema_cascade", "tool_b", "extended_a"):
        if method not in policies:
            continue
        for baseline in ("always_large", "zero_router", "query_b", "tool_b", "extended_a"):
            if baseline == method or baseline not in policies:
                continue
            _, correct, cost = policies[method]
            _, ref_correct, ref_cost = policies[baseline]
            delta = np.column_stack((correct - ref_correct, 1000 * (cost - ref_cost)))
            draws = weights @ delta
            ci = np.quantile(draws, [.025, .975], axis=0)
            comparisons.append({"method": method, "baseline": baseline,
                                "accuracy_difference": float(delta[:, 0].mean()), "accuracy_ci95": ci[:, 0].tolist(),
                                "usd_per_1000_difference": float(delta[:, 1].mean()), "cost_ci95_usd_per_1000": ci[:, 1].tolist()})

    write_csv(out / "summary.csv", summary)
    write_csv(out / "test_operating_points.csv", [
        {"method": method, "usd_per_1000": 1000 * cost, "accuracy": accuracy}
        for method, points in curves.items() for cost, accuracy in points
    ])
    write_csv(out / "frontiers.csv", [{"method": method, "usd_per_1000": 1000 * float(cost), "accuracy": float(quality)}
                                     for method, (budget, accuracy, _) in frontiers.items()
                                     for cost, quality in zip(budget, accuracy)])
    write_jsonl(out / "test_decisions.jsonl", decisions_out)
    write_json(out / "paired_comparisons.json", comparisons)
    metadata = {"exploratory": True, "selections": selections, "validation_target": primary["validation_accuracy_target"],
                "test_tasks": len(ids), "test_groups": len(set(groups)), "tasks_sha256": primary["tasks_sha256"],
                "versions": primary["versions"], "bootstrap_repetitions": 2000,
                "aiq_budget_usd_per_1000": [1000 * low, 1000 * high], "summary": summary}
    write_json(out / "metadata.json", metadata)
    plot_comparison(out, frontiers, summary)
    lines = ["# Exploratory RouterBench-style comparison", "",
             "The held-out BFCL test set was inspected before this experiment. Each selected operating point uses validation only. The original router decisions and curves come from the archived primary experiment. The test curves are descriptive.", "",
             f"Validation target: {metadata['validation_target']:.2%}. Test tasks: {len(ids)} in {metadata['test_groups']} groups.", "",
             "| Method | Correct | Accuracy | USD / 1,000 | Saving vs 32B | 32B rate | Validation met | AIQ |",
             "|---|---:|---:|---:|---:|---:|---|---:|"]
    for row in summary:
        aiq = "–" if row["aiq"] is None else f"{row['aiq']:.2%}"
        met = {True: "Yes", False: "No", None: "–"}[row["validation_target_met"]]
        lines.append(f"| {row['method']} | {row['test_correct']:g} | {row['accuracy']:.2%} | "
                     f"{row['usd_per_1000']:.3f} | {row['saving_vs_large']:.2%} | {row['large_fraction']:.2%} | {met} | {aiq} |")
    lines += ["", "KNN and MLP share character TF-IDF training data and the Query-only B cost models. MLP compresses the text features with up to 64 SVD components and regresses both correctness labels. The schema cascade always pays for 3B, plus 32B when it escalates. Its gates only use the small output and provided tool definitions. Zero Router reports expected outcomes from one validation-selected request-independent probability.", "",
              "AIQ is average accuracy along the upper cost–quality envelope on the shared interval from the Always Small mean cost to the Always Large mean cost. All frontiers include both single-model endpoints as available policies. Interpolation describes mixtures of entire policies; Oracle is plotted as an offline reference point. The reported selected operating points come from validation, independently of the test-set AIQ envelope.", "",
              "Paired 95% intervals resample the same test tool groups for both methods, with fitted models and the Zero Router probability held fixed. Cost estimates include recorded active inference only.", ""]
    fit = selections["mlp_query_b"]["fit"]
    if fit["iterations"] >= fit["max_iterations"]:
        lines += [f"MLP training reached the fixed {fit['max_iterations']}-iteration limit.", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return metadata


def plot_comparison(out, frontiers, summary):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    methods = ("zero_router", "tool_b", "extended_a", "knn_query_b", "mlp_query_b", "schema_cascade")
    for method in methods:
        if method in frontiers:
            cost, accuracy, _ = frontiers[method]
            ax.plot(1000 * cost, 100 * accuracy, label=method, linestyle="--" if method == "zero_router" else "-")
    oracle = next(row for row in summary if row["method"] == "oracle_upper_bound")
    ax.scatter(oracle["usd_per_1000"], 100 * oracle["accuracy"], marker="*", color="black", s=85, label="Oracle")
    ax.set(xlabel="Estimated active USD per 1,000 tasks", ylabel="Tool-call accuracy (%)",
           title="RouterBench-style comparison on the BFCL test set")
    ax.grid(alpha=.2)
    ax.legend()
    fig.savefig(out / "tradeoff.png", dpi=150)
    plt.close(fig)
