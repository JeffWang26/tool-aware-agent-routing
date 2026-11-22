"""Reproduce the paper's tradeoff figure and matched-cost random control."""

import hashlib
import json
from pathlib import Path
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tool_router.common import read_jsonl, write_json
from tool_router.experiment import bootstrap_weights, split_indices

REPORT = ROOT / "report"
PRIMARY = ROOT / "artifacts/results/tol_0.01"
ROLES = ("small", "large")
METHODS = ("query_b", "tool_a", "tool_b", "extended_a", "extended_b")
DRAWS = 10_000
SEED = 42


def matched_random_results():
    tasks = read_jsonl(ROOT / "data/tasks.jsonl")
    _, _, test, groups = split_indices(tasks, SEED)
    ids = [tasks[i]["id"] for i in test]
    labels = {row["id"]: row for row in read_jsonl(PRIMARY / "labels.jsonl")}
    accuracy = np.array([[labels[task_id][f"{role}_success"] for role in ROLES] for task_id in ids], dtype=float)
    costs = np.array([[labels[task_id][f"{role}_cost"] for role in ROLES] for task_id in ids])
    choices = {
        (row["id"], row["method"]): row["selected_role"] == "large"
        for row in read_jsonl(PRIMARY / "test_decisions.jsonl")
    }

    weights = bootstrap_weights(groups[test], DRAWS, SEED)
    weights /= weights.sum(axis=1, keepdims=True)
    random_sample_costs = weights @ costs
    random_sample_accuracy = weights @ accuracy
    mean_costs = costs.mean(axis=0)
    mean_accuracy = accuracy.mean(axis=0)
    large_only = (accuracy[:, 0] == 0) & (accuracy[:, 1] == 1)
    small_only = (accuracy[:, 0] == 1) & (accuracy[:, 1] == 0)

    results = []
    for method in METHODS:
        large = np.array([choices[task_id, method] for task_id in ids])
        chosen = large.astype(int)
        router_cost = costs[np.arange(len(ids)), chosen]
        router_correct = accuracy[np.arange(len(ids)), chosen]
        fraction = float(large_probability(router_cost.mean(), mean_costs))
        reference = float(mixed_accuracy(fraction, mean_accuracy))
        sample_fraction = large_probability(weights @ router_cost, random_sample_costs)
        difference = weights @ router_correct - mixed_accuracy(sample_fraction, random_sample_accuracy)
        results.append({
            "method": method,
            "router_accuracy": float(router_correct.mean()),
            "router_avg_cost_usd": float(router_cost.mean()),
            "equal_expected_cost_random_large_probability": fraction,
            "random_expected_accuracy": reference,
            "accuracy_advantage": float(router_correct.mean() - reference),
            "advantage_ci95": np.quantile(difference, [.025, .975]).tolist(),
            "large_only_recovered": int(np.count_nonzero(large_only & large)),
            "large_only_missed": int(np.count_nonzero(large_only & ~large)),
            "small_only_lost": int(np.count_nonzero(small_only & large)),
            "small_only_preserved": int(np.count_nonzero(small_only & ~large)),
            "observed_large_fraction": float(large.mean()),
        })
    return results


def large_probability(cost, model_costs):
    small, large = model_costs.T
    return np.clip((cost - small) / (large - small), 0, 1)


def mixed_accuracy(large_probability, model_accuracy):
    small, large = model_accuracy.T
    return (1 - large_probability) * small + large_probability * large


def plot_tradeoff():
    styles = {
        "always_small": ("0.35", "s"),
        "always_large": ("0.35", "s"),
        "query_b": ("tab:blue", "o"),
        "tool_a": ("tab:orange", "^"),
        "tool_b": ("tab:orange", "o"),
        "extended_a": ("tab:green", "^"),
        "extended_b": ("tab:green", "o"),
        "oracle_upper_bound": ("black", "*"),
    }
    figure, axis = plt.subplots(figsize=(6.3, 3.1))
    for row in json.loads((PRIMARY / "metrics.json").read_text()):
        method = row["method"]
        if method in styles:
            color, marker = styles[method]
            axis.scatter(1000 * row["avg_cost_usd"], 100 * row["accuracy"], color=color,
                         marker=marker, s=45, label=method.replace("_", " "))
    axis.set(xlabel="Estimated active USD per 1,000 tasks", ylabel="Test accuracy (%)",
             xlim=(.35, 2.4), ylim=(56, 84))
    axis.grid(alpha=.2)
    axis.legend(loc="lower right", fontsize=8.5, ncol=2)
    figure.tight_layout()
    figure.savefig(REPORT / "figures/primary_tradeoff.pdf")
    plt.close(figure)


def main():
    results = matched_random_results()
    observations = ROOT / "artifacts/run/observations.jsonl"
    write_json(REPORT / "supplementary_results.json", {
        "status": "Matched-cost analysis of the previously inspected test set",
        "draws": DRAWS,
        "seed": SEED,
        "observations_sha256": hashlib.sha256(observations.read_bytes()).hexdigest(),
        "equal_expected_cost_random": results,
    })
    plot_tradeoff()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
