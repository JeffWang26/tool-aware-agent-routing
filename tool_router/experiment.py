import csv
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .common import FEATURES, digest, features, query, write_json, write_jsonl


def groups_for(tasks):
    """Connected components: shared tool names OR identical user requests stay together."""
    parents = list(range(len(tasks)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    seen = {}
    for i, task in enumerate(tasks):
        keys = ["tool:" + t["name"].strip().casefold() for t in task["tools"]]
        keys.append("query:" + " ".join(query(task).casefold().split()))
        for key in keys:
            if key in seen:
                parents[root(i)] = root(seen[key])
            seen[key] = i
    return np.array([root(i) for i in range(len(tasks))])


def split_indices(tasks, seed):
    groups = groups_for(tasks)
    if any("split" in t for t in tasks):
        if not all(t.get("split") in ("train", "validation", "test") for t in tasks):
            raise ValueError("Invalid or incomplete frozen split")
        parts = [np.array([i for i, t in enumerate(tasks) if t["split"] == name])
                 for name in ("train", "validation", "test")]
        if min(map(len, parts)) < 5:
            raise ValueError("Frozen splits need at least 5 tasks each")
        sets = [set(groups[p]) for p in parts]
        if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
            raise ValueError("Shared tools/requests cross frozen split boundaries")
        return parts[0], parts[1], parts[2], groups
    if len(set(groups)) < 10:
        raise ValueError("Need at least 10 independent tool/query groups for train/validation/test")
    indices = np.arange(len(tasks))
    # Choose split using sizes/categories ONLY, never correctness or cost labels.
    # Connected components vary in size; one random split can be badly unbalanced.
    categories = sorted({t["category"] for t in tasks})
    def balance_score(parts):
        loss = 0.
        for part, ratio in zip(parts, (.6, .2, .2)):
            loss += ((len(part) / len(tasks) - ratio) / ratio) ** 2
            for cat in categories:
                total = sum(t["category"] == cat for t in tasks)
                actual = sum(tasks[i]["category"] == cat for i in part)
                loss += ((actual / total - ratio) / ratio) ** 2
        return loss
    candidates = []
    # Group counts can differ radically from task counts (one real component has
    # 433 tasks). Vary group fractions, then select on sample/category balance.
    group_fractions = (.25, .3, .35, .4, .45, .5, .55, .6, .65, .7)
    for attempt in range(300):
        state = seed + 2 * attempt
        tr, rest = next(GroupShuffleSplit(n_splits=1, train_size=group_fractions[attempt % len(group_fractions)], random_state=state).split(indices, groups=groups))
        va_local, te_local = next(GroupShuffleSplit(n_splits=1, train_size=.5, random_state=state + 1)
                                 .split(rest, groups=groups[rest]))
        candidates.append((tr, rest[va_local], rest[te_local]))
    tr, va, te = min(candidates, key=balance_score)
    if min(len(tr), len(va), len(te)) < 5:
        raise ValueError("Grouped split too small. Increase sample size or revise task grouping explicitly")
    return tr, va, te, groups


def success_model(x, y):
    if len(np.unique(y)) == 1:
        return DummyClassifier(strategy="constant", constant=int(y[0])).fit(x, y)
    return make_pipeline(FunctionTransformer(np.log1p), StandardScaler(),
                         LogisticRegression(C=1., max_iter=2000, random_state=0)).fit(x, y)


def probability(model, x):
    classes = list(model.classes_)
    return model.predict_proba(x)[:, classes.index(1)] if 1 in classes else np.zeros(len(x))


def fit_bundle(x, successes, costs, cols, tr):
    xx = x[tr][:, cols]
    return {"cols": cols,
            "success": [success_model(xx, successes[tr, i]) for i in range(2)],
            "cost": [make_pipeline(FunctionTransformer(np.log1p), StandardScaler(), Ridge(alpha=10.))
                     .fit(xx, np.log(np.maximum(costs[tr, i], 1e-12))) for i in range(2)]}


def predictions(bundle, x):
    xx = x[:, bundle["cols"]]
    p = np.column_stack([probability(m, xx) for m in bundle["success"]])
    return p, predict_costs(bundle["cost"], xx)


def predict_costs(models, x):
    return np.column_stack([np.exp(np.clip(m.predict(x), -30, 10)) for m in models])


def cost_weight_grid(training_costs):
    scale = max(float(np.mean(np.abs(training_costs[:, 1] - training_costs[:, 0]))), 1e-9)
    return np.r_[0., np.geomspace(.001, 1000, 61) / scale]


def decisions(p, c, strategy, parameter):
    if strategy == "a":
        return p[:, 0] < parameter
    return p[:, 1] - p[:, 0] > parameter * (c[:, 1] - c[:, 0])


def metrics(choice, successes, costs):
    idx = np.arange(len(choice))
    return {"accuracy": float(successes[idx, choice.astype(int)].mean()),
            "avg_cost_usd": float(costs[idx, choice.astype(int)].mean()),
            "large_fraction": float(choice.mean())}


def select_candidate(candidates, target):
    feasible = [r for r in candidates if r["accuracy"] >= target - 1e-12]
    if feasible:
        return min(feasible, key=lambda r: (r["avg_cost_usd"], -r["accuracy"], r["parameter"])), True
    return min(candidates, key=lambda r: (-r["accuracy"], r["avg_cost_usd"], r["parameter"])), False


def bootstrap_weights(groups, repetitions=10000, seed=42):
    unique, inverse = np.unique(groups, return_inverse=True)
    counts = np.random.default_rng(seed).multinomial(len(unique), np.full(len(unique), 1/len(unique)), size=repetitions)
    return counts[:, inverse].astype(float)


def cluster_bootstrap(y, baseline, groups, seed, repetitions=2000):
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in unique]
    values, differences = [], []
    for _ in range(repetitions):
        sample = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        values.append(y[sample].mean())
        differences.append((y[sample] - baseline[sample]).mean())
    return {"accuracy_ci95": np.quantile(values, [.025, .975]).tolist(),
            "accuracy_difference_vs_large_ci95": np.quantile(differences, [.025, .975]).tolist()}


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_experiment(rows, config, out, *, include_knn=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = [r["task"] for r in rows]
    feature_fn, feature_names = features, FEATURES
    if config.get("feature_version") == "extended_v2":
        from .features_v2 import extended_features, EXTENDED_FEATURES
        feature_fn, feature_names = extended_features, EXTENDED_FEATURES
    x = np.array([feature_fn(t) for t in tasks], dtype=float)
    y = np.array([[r[s]["success"] for s in ("small", "large")] for r in rows])
    costs = np.array([[r[s]["cost_usd"] for s in ("small", "large")] for r in rows])
    tr, va, te, groups = split_indices(tasks, config["seed"])
    split = {"train": tr, "validation": va, "test": te}
    write_json(out / "splits.json", {name: [tasks[i]["id"] for i in idx] for name, idx in split.items()})
    write_jsonl(out / "labels.jsonl", [{"id": t["id"], "group": int(groups[i]), "features": feature_fn(t),
                "small_success": int(y[i, 0]), "large_success": int(y[i, 1]),
                "small_cost": float(costs[i, 0]), "large_cost": float(costs[i, 1])} for i, t in enumerate(tasks)])
    target = float(y[va, 1].mean() - config["accuracy_tolerance"])
    # USD^-1. Grid scale uses training costs only, with a predeclared shape.
    grids = {"a": np.r_[-.01, np.linspace(0, 1, 51), 1.01],
             "b": cost_weight_grid(costs[tr])}
    feature_sets = {"query": [0], "tool": list(range(5))}
    if config.get("feature_version") == "extended_v2":
        feature_sets["extended"] = list(range(len(feature_names)))
    feature_sets.update({"without_" + FEATURES[i]: [j for j in range(5) if j != i] for i in range(1, 5)})
    models, val_curve, test_curve, chosen = {}, [], [], {}
    test_choices = {"always_small": np.zeros(len(te), dtype=bool),
                    "always_large": np.ones(len(te), dtype=bool),
                    "rule": (x[te, 1] >= 3) | (x[te, 2] >= 10) | (x[te, 0] >= 250)}
    if config.get("feature_version") == "extended_v2":
        for fraction in (.1, .25, .5):
            choice = np.zeros(len(te), dtype=bool)
            order = np.random.default_rng(config["seed"]).permutation(len(te))
            choice[order[:round(fraction*len(te))]] = True
            test_choices[f"random_{fraction:g}"] = choice
    for family, cols in feature_sets.items():
        bundle = fit_bundle(x, y, costs, cols, tr)
        p, c = predictions(bundle, x)
        for strategy in (["a", "b"] if family in ("query", "tool", "extended") else ["b"]):
            name = family + "_" + strategy
            candidates = []
            for parameter in grids[strategy]:
                parameter = float(parameter)
                choice = decisions(p, c, strategy, parameter)
                vm = {"method": name, "parameter": parameter, **metrics(choice[va], y[va], costs[va])}
                candidates.append(vm)
                val_curve.append(vm)
                test_curve.append({"method": name, "parameter": parameter,
                                   **metrics(choice[te], y[te], costs[te])})
            selected, feasible = select_candidate(candidates, target)
            parameter = selected["parameter"]
            test_choices[name] = decisions(p[te], c[te], strategy, parameter)
            chosen[name] = {"parameter": parameter, "validation_target_met": feasible,
                            "validation_metrics": selected}
            models[name] = {"bundle": bundle, "strategy": strategy, "parameter": parameter,
                            "config": config, "feature_names": feature_names, "synthetic": bool(tasks[0].get("synthetic"))}
    if include_knn:
        from .knn import NEIGHBOR_COUNTS, NGRAM_RANGE, QueryKNN

        name = "knn_query_b"
        knn = QueryKNN([query(tasks[i]) for i in tr], y[tr])
        cost_models = models["query_b"]["bundle"]["cost"]
        val_cost = predict_costs(cost_models, x[va, :1])
        val_success = knn.predict([query(tasks[i]) for i in va], NEIGHBOR_COUNTS)
        candidates = []
        for k, probabilities in val_success.items():
            for parameter in grids["b"]:
                choice = decisions(probabilities, val_cost, "b", parameter)
                candidates.append({"method": name, "parameter": float(parameter),
                                   **metrics(choice, y[va], costs[va]), "k": k})
        selected, feasible = select_candidate(candidates, target)
        k, parameter = selected["k"], selected["parameter"]
        test_success = knn.predict([query(tasks[i]) for i in te], [k])[k]
        test_cost = predict_costs(cost_models, x[te, :1])
        test_choices[name] = decisions(test_success, test_cost, "b", parameter)
        chosen[name] = {"k": k, "parameter": parameter, "validation_target_met": feasible,
                        "validation_metrics": selected}
        models[name] = {"knn": knn, "k": k, "bundle": {"cols": [0], "cost": cost_models},
                        "strategy": "b", "parameter": parameter, "config": config,
                        "feature_names": feature_names, "synthetic": bool(tasks[0].get("synthetic"))}
        for row in val_curve + test_curve:
            row["k"] = ""
        val_curve.extend(candidates)
        for weight in grids["b"]:
            choice = decisions(test_success, test_cost, "b", weight)
            test_curve.append({"method": name, "parameter": float(weight),
                               **metrics(choice, y[te], costs[te]), "k": k})
    # Offline upper bound: knows both correctness labels; never a deployable router.
    test_choices["oracle_upper_bound"] = ((y[te, 1] > y[te, 0]) |
                      ((y[te, 1] == y[te, 0]) & (costs[te, 1] < costs[te, 0])))
    results, per_task = [], []
    for name, choice in test_choices.items():
        result = {"method": name, **metrics(choice, y[te], costs[te])}
        baseline_cost = float(costs[te, 1].mean())
        result["cost_reduction_vs_large"] = 1 - result["avg_cost_usd"] / baseline_cost if baseline_cost else None
        selected_y = y[te, choice.astype(int)]
        result.update(cluster_bootstrap(selected_y, y[te, 1], groups[te], config["seed"]))
        result["by_category"] = {cat: metrics(choice[mask], y[te][mask], costs[te][mask])
                for cat in sorted({tasks[i]["category"] for i in te})
                if (mask := np.array([tasks[i]["category"] == cat for i in te])).any()}
        result["macro_accuracy"] = float(np.mean([v["accuracy"] for v in result["by_category"].values()]))
        results.append(result)
        per_task.extend({"id": tasks[i]["id"], "method": name, "selected_role": "large" if pick else "small",
                         "success": int(y[i, int(pick)]), "cost_usd": float(costs[i, int(pick)])}
                        for i, pick in zip(te, choice))
    metadata = {"synthetic": bool(tasks[0].get("synthetic")), "config": config,
                "tasks_sha256": digest(tasks), "n": len(rows), "features": feature_names,
                "splits": {k: {"n": len(v), "groups": len(set(groups[v])),
                           "categories": {c: sum(tasks[i]["category"] == c for i in v)
                                          for c in sorted({t["category"] for t in tasks})}} for k, v in split.items()},
                "validation_accuracy_target": target, "selected": chosen,
                "paired_outcomes": {f"small_{a}_large_{b}": int(((y[:, 0] == a) & (y[:, 1] == b)).sum())
                                    for a in (0, 1) for b in (0, 1)},
                "versions": {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__}}
    if include_knn:
        metadata["knn"] = {"method": "knn_query_b", "exploratory": True,
                           "neighbor_counts": NEIGHBOR_COUNTS, "character_ngram_range": NGRAM_RANGE,
                           "similarity": "cosine", "cost_model": "query_b"}
    write_json(out / "metadata.json", metadata)
    write_json(out / "metrics.json", results)
    comparisons = []
    comparisons_to_run = [("tool_a", "query_a"), ("tool_b", "query_b"), ("tool_b", "tool_a")]
    if "extended_a" in test_choices:
        comparisons_to_run += [("extended_a", "tool_a"), ("extended_b", "tool_b"), ("extended_b", "extended_a")]
    if include_knn:
        baselines = ("always_large", "query_b", "tool_b", "extended_a")
        comparisons_to_run.extend(("knn_query_b", baseline) for baseline in baselines if baseline in test_choices)
    for candidate, baseline in comparisons_to_run:
        a, b = test_choices[candidate].astype(int), test_choices[baseline].astype(int)
        delta = np.column_stack((y[te, a] - y[te, b], costs[te, a] - costs[te, b]))
        rng = np.random.default_rng(config["seed"])
        members = [np.flatnonzero(groups[te] == g) for g in np.unique(groups[te])]
        boot = []
        for _ in range(2000):
            sample = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
            boot.append(delta[sample].mean(axis=0))
        ci = np.quantile(boot, [.025, .975], axis=0)
        comparisons.append({"candidate": candidate, "baseline": baseline,
                            "accuracy_difference": float(delta[:, 0].mean()),
                            "accuracy_difference_ci95": ci[:, 0].tolist(),
                            "avg_cost_difference_usd": float(delta[:, 1].mean()),
                            "avg_cost_difference_ci95_usd": ci[:, 1].tolist()})
    write_json(out / "paired_comparisons.json", comparisons)
    if config.get("feature_version") == "extended_v2":
        matched = []
        for name in chosen:
            count = int(test_choices[name].sum())
            fraction = count / len(te)
            # Exact expectation of uniformly random subsets of the same size.
            acc = float(((1-fraction)*y[te, 0] + fraction*y[te, 1]).mean())
            cost = float(((1-fraction)*costs[te, 0] + fraction*costs[te, 1]).mean())
            actual = metrics(test_choices[name], y[te], costs[te])
            matched.append({"method": name, "large_calls": count, "random_expected_accuracy": acc,
                            "random_expected_avg_cost_usd": cost, "router_accuracy": actual["accuracy"],
                            "router_avg_cost_usd": actual["avg_cost_usd"],
                            "note": "Matched call count, not equal dollars; random baseline uses no outcome information to select tasks"})
        write_json(out / "random_matched.json", matched)
    write_jsonl(out / "test_decisions.jsonl", per_task)
    write_csv(out / "summary.csv", [{k: v for k, v in r.items() if k not in (
        "by_category", "accuracy_ci95", "accuracy_difference_vs_large_ci95")} for r in results])
    write_csv(out / "validation_curve.csv", val_curve)
    write_csv(out / "test_curve.csv", test_curve)
    joblib.dump(models, out / "routers.joblib")
    plot_results(results, test_curve, out, metadata["synthetic"])
    write_report(results, metadata, out)
    report_path = out / "report.md"
    report_path.write_text("Costs are estimates of active inference compute, excluding cold starts, idle time, failed requests, storage, and router CPU. Actual expenditure must be reconciled with the Modal invoice.\n\n" + report_path.read_text(), encoding="utf-8")
    return metadata


def plot_results(results, curves, out, synthetic):
    import os
    os.environ.setdefault("MPLCONFIGDIR", str((Path(out) / ".matplotlib").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    for name in ("query_a", "query_b", "tool_a", "tool_b", "extended_a", "extended_b", "knn_query_b"):
        rr = [r for r in curves if r["method"] == name]
        if not rr:
            continue
        ax.scatter([r["avg_cost_usd"] * 1000 for r in rr], [r["accuracy"] for r in rr], s=14, alpha=.35, label=name + " grid")
    for r in results:
        if r["method"].startswith("without_") or r["method"].startswith("random_"):
            continue
        ax.scatter(r["avg_cost_usd"] * 1000, r["accuracy"], marker="X", s=65)
        ax.annotate(r["method"], (r["avg_cost_usd"] * 1000, r["accuracy"]), fontsize=8, xytext=(4, 5), textcoords="offset points")
    ax.set(xlabel="USD per 1,000 tasks (model inference only)", ylabel="Tool-call accuracy",
           title=("SYNTHETIC DEMO — NOT RESEARCH RESULTS\n" if synthetic else "BFCL V3 Python subset\n") +
                 "Test trade-off grid; X marks validation-selected operating points")
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    fig.savefig(out / "tradeoff.png", dpi=180)
    plt.close(fig)


def write_report(results, meta, out):
    lines = ["# Routing Experiment Report", "", "**SYNTHETIC DATA: software validation only; not BFCL evidence.**" if meta["synthetic"] else
             "BFCL V3 single-turn Python subset, graded with the pinned official AST checker. These are not full BFCL leaderboard scores.", "",
             f"Tasks: {meta['n']}; grouped splits: " + ", ".join(f"{k}={v['n']} ({v['groups']} groups)" for k, v in meta["splits"].items()), "",
             "Connected components sharing tool names or identical user requests never cross splits. Scalers, classifiers, and cost regressors are fitted on training data only.", "",
             "Validation selection: allow an accuracy decrease of " + str(meta["config"]["accuracy_tolerance"]) +
             " relative to Always Large; choose the cheapest feasible candidate. If none is feasible, choose the most accurate candidate and flag it in metadata. Test results never select parameters.", "",
             "| Method | Test accuracy | 95% CI | Accuracy difference vs Large: 95% CI | USD / 1,000 tasks | Cost saving | Large-model fraction |",
             "|---|---:|---|---|---:|---:|---:|"]
    for r in results:
        ci, diff = r["accuracy_ci95"], r["accuracy_difference_vs_large_ci95"]
        saving = r["cost_reduction_vs_large"]
        lines.append(f"| {r['method']} | {r['accuracy']:.1%} | [{ci[0]:.1%}, {ci[1]:.1%}] | "
                     f"[{diff[0]:+.1%}, {diff[1]:+.1%}] | {1000*r['avg_cost_usd']:.4f} | "
                     f"{saving:.1%} | {r['large_fraction']:.1%} |" if saving is not None else f"| {r['method']} | Zero baseline cost |")
    lines += ["", "Intervals use 2,000 paired cluster-bootstrap draws over test tool groups, holding trained models fixed. They do not include retraining uncertainty.", "",
              "## Research questions", "", "RQ1: compare query_a with tool_a and query_b with tool_b; without_* removes individual schema features.", "",
              "RQ2: compare tool_a with tool_b. B trades predicted accuracy gain against predicted incremental cost; lambda is measured per dollar.", "",
              "A Ridge regressor fits log observed active-compute cost on training tasks. Online routing reads request and tool features only.", "",
              "## Interpretation and limitations", "", f"There are {meta['n']} tasks, including {meta['splits']['test']['n']} test tasks. Small samples and uneven tool groups support exploratory conclusions only. An interval spanning zero does not establish improvement or equivalence. Any additional split-sensitivity analysis must be specified in advance; do not select seeds using test scores.", "",
              "oracle_upper_bound knows the labels and is only an offline ideal bound. test_curve.csv visualizes a predefined grid; do not select thresholds from it.", "",
              "Inference cost excludes paired data collection, router training, Python inference, networking, failed requests, and deployment overhead. Recorded collection costs are in observations.jsonl.", "",
              "Overall correctness combinations: `" + json.dumps(meta["paired_outcomes"]) + "`. B has little routing signal when large-only successes are rare.", "",
              "Per-category and macro accuracy are in metrics.json; paired RQ1/RQ2 differences and intervals are in paired_comparisons.json.", "",
              "Splits, configuration, versions, and selected thresholds are in metadata.json and splits.json. Changing the training seed does not alter frozen splits. Register any further split-sensitivity study separately. Load routers.joblib only from trusted sources.", ""]
    if "knn" in meta:
        selected = meta["selected"]["knn_query_b"]
        lines += ["## Exploratory kNN comparison", "",
                  "The test set was previously inspected. The kNN router uses character 2–4 gram TF-IDF and cosine similarity, fitted on training requests. It averages each model's correctness over up to k positive-similarity neighbors and uses training means if none match. It shares the query_b cost predictors and the B decision rule.", "",
                  f"Validation selected k={selected['k']} and lambda={selected['parameter']:.6g} per USD. "
                  f"Validation accuracy: {selected['validation_metrics']['accuracy']:.2%}. "
                  f"Validation target met: {'yes' if selected['validation_target_met'] else 'no'}.", "",
                  "The test curve varies lambda at the validation-selected k. Paired differences against Always Large, Query-only B, Tool-aware B, and Extended A are saved in paired_comparisons.json.", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def route(model_path, task, method="tool_b", allow_synthetic=False):
    model = joblib.load(model_path)[method]
    if model["synthetic"] and not allow_synthetic:
        raise ValueError("Demo-trained router: pass --allow-synthetic only for software demonstrations")
    feature_fn = features
    if model["config"].get("feature_version") == "extended_v2":
        from .features_v2 import extended_features
        feature_fn = extended_features
    x = np.array([feature_fn(task)], dtype=float)
    if "knn" in model:
        k = model["k"]
        p = model["knn"].predict([query(task)], [k])[k]
        c = predict_costs(model["bundle"]["cost"], x[:, model["bundle"]["cols"]])
    else:
        p, c = predictions(model["bundle"], x)
    large = bool(decisions(p, c, model["strategy"], model["parameter"])[0])
    role = "large" if large else "small"
    return {"role": role, "model": model["config"][role]["model"], "method": method,
            "predicted_success": {"small": float(p[0, 0]), "large": float(p[0, 1])},
            "predicted_cost_usd": {"small": float(c[0, 0]), "large": float(c[0, 1])},
            "synthetic_router": model["synthetic"]}
