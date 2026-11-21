import copy
import importlib
import json
import os
import sys
from pathlib import Path

from .common import canonical, digest, read_jsonl, write_json
from .data import CHECKER_FILES, COMMIT
from .provider import SYSTEM, call_model, reserve_cost, make_client, model_settings, provider_error


def official_checker(manifest):
    import hashlib
    path = Path(manifest["checker_path"])
    for f in CHECKER_FILES:
        expected = manifest["files"]["berkeley-function-call-leaderboard/" + f]
        if hashlib.sha256((path / f).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checker integrity mismatch: {f}")
    sys.path.insert(0, str(path))
    return importlib.import_module("bfcl.eval_checker.ast_eval.ast_checker").ast_checker


def score(task, result, checker):
    if result["parse_error"] or result["finish_reason"] == "length":
        return {"valid": False, "error_type": "invalid_or_truncated_response"}
    # deepcopy: official checker may mutate nested structures.
    return checker(copy.deepcopy(task["tools"]), copy.deepcopy(result["calls"]),
                   copy.deepcopy(task["ground_truth"]), "Python", task["category"], "original-names")


def collection_metadata(tasks, manifest, config):
    return {"tasks_sha256": digest(tasks), "config": config, "system_prompt": SYSTEM,
            "protocol": "modal-qwen-hermes-v1", "bfcl_commit": COMMIT,
            "dataset_manifest": manifest}


def collect(task_path, config, out="artifacts/fireworks", budget=25.0, limit=None, task_ids=None):
    if budget <= 0:
        raise ValueError("Budget must be positive")
    if limit is not None and limit <= 0:
        raise ValueError("Request limit must be positive")
    tasks = read_jsonl(task_path)
    manifest = json.loads((Path(task_path).parent / "manifest.json").read_text())
    if manifest["commit"] != COMMIT or any(t.get("synthetic") for t in tasks):
        raise ValueError("Real collection requires the pinned BFCL task file")
    checker = official_checker(manifest)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    run = collection_metadata(tasks, manifest, config)
    meta = out / "collection.json"
    if meta.exists() and json.loads(meta.read_text()) != run:
        raise ValueError("Collection settings or data changed; use a new output directory")
    write_json(meta, run)
    records = out / "observations.jsonl"
    existing = read_jsonl(records) if records.exists() else []
    keys = [(r["id"], r["role"]) for r in existing]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate cached observations")
    done = set(keys)
    spent = sum(r["cost_usd"] for r in existing if not r.get("reused_from"))
    client = make_client(config)
    successes, failures = 0, 0
    stop = False
    for role in ("small", "large"):
        for task in tasks:
            if task_ids is not None and task["id"] not in task_ids:
                continue
            if (task["id"], role) in done:
                continue
            if limit is not None and successes >= limit:
                stop = True
                break
            price = model_settings(config, role)
            if spent + reserve_cost(task, price, config["max_completion_tokens"]) > budget:
                stop = True
                print("Stopped before the next request: local budget reservation exceeded.")
                break
            try:
                result = call_model(client, task, price, config["max_completion_tokens"])
            except Exception as exc:
                # No retries: network timeouts can have uncertain provider-side charges.
                failure = {"id": task["id"], "role": role, **provider_error(exc, config)}
                with (out / "errors.jsonl").open("a") as f:
                    f.write(canonical(failure) + "\n")
                failures += 1
                print("Collection stopped on provider error:", failure)
                stop = True
                break
            # Persist billable response before scoring, so scoring failures never cause a paid repeat.
            result.update({"id": task["id"], "role": role, "model": price["model"], "synthetic": False})
            with records.open("a") as f:
                f.write(canonical(result) + "\n")
                f.flush()
                os.fsync(f.fileno())
            spent += result["cost_usd"]
            successes += 1
            print(f"{task['id']} {role}: saved; cumulative recorded cost ${spent:.6f}", flush=True)
        if stop:
            break
    return {"new_responses": successes, "errors": failures, "recorded_cost_usd": spent,
            "reused_responses": sum(bool(r.get("reused_from")) for r in existing),
            "note": "Timeouts may incur additional charges. Check provider billing before retrying."}


def paired_rows(task_path, observation_path, allow_partial=False, train_only=False):
    tasks = read_jsonl(task_path)
    if len({t["id"] for t in tasks}) != len(tasks):
        raise ValueError("Duplicate task IDs")
    obs = read_jsonl(observation_path)
    lookup = {(r["id"], r["role"]): r for r in obs}
    if len(lookup) != len(obs):
        raise ValueError("Duplicate observations")
    synthetic = {bool(t.get("synthetic")) for t in tasks}
    if len(synthetic) != 1 or synthetic != {bool(r.get("synthetic")) for r in obs}:
        raise ValueError("Cannot mix synthetic and real observations")
    if synthetic == {False}:
        meta = json.loads((Path(observation_path).parent / "collection.json").read_text())
        if meta["tasks_sha256"] != digest(tasks):
            raise ValueError("Observations belong to a different dataset")
        checker = official_checker(meta["dataset_manifest"])
    rows = []
    for task in tasks:
        if train_only and task.get("split") != "train":
            continue
        if allow_partial and any((task["id"], role) not in lookup for role in ("small", "large")):
            continue
        row = {"task": task}
        for role in ("small", "large"):
            if (task["id"], role) not in lookup:
                raise ValueError(f"Missing paired response: {task['id']} {role}; resume collect first")
            result = copy.deepcopy(lookup[task["id"], role])
            if synthetic == {False}:
                grade = score(task, result, checker)
                result["success"] = int(grade["valid"])
                result["grade"] = grade
            if result["success"] not in (0, 1) or result["cost_usd"] < 0:
                raise ValueError("Invalid success or cost")
            row[role] = result
        rows.append(row)
    return rows
