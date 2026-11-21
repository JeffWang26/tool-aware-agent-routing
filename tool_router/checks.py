"""Paid API compatibility checks and training-only pilot diagnostics."""
from pathlib import Path
import json

from .common import canonical, digest, write_json
from .provider import call_model, make_client, model_settings, reserve_cost
from .collect import paired_rows


def response_diagnostic(response, expected, max_tokens):
    calls = response.get("calls", [])
    at_limit = response.get("usage", {}).get("output_tokens", 0) >= max_tokens
    if response.get("parse_error"):
        reason = "invalid_arguments_json"
    elif response.get("finish_reason") == "length" or at_limit:
        reason = "output_limit_reached"
    elif not calls:
        reason = "no_structured_tool_call"
    elif len(calls) != len(expected):
        reason = "wrong_tool_call_count"
    elif sorted(map(canonical, calls)) != sorted(map(canonical, expected)):
        reason = "function_or_arguments_mismatch"
    else:
        reason = "passed"
    return {"reason": reason, "actual_call_count": len(calls), "expected_call_count": len(expected),
            "output_limit_reached": at_limit, "finish_reason": response.get("finish_reason")}


def preflight(config, out="artifacts/fireworks/preflight_thinking", budget=1.):
    tool = {"name": "number.echo", "description": "Echo one integer unchanged.",
            "parameters": {"type": "dict", "properties": {"value": {"type": "integer"}}, "required": ["value"]}}
    other = {"name": "number.double", "description": "Double one integer. The input is the original integer, not the doubled result.",
             "parameters": tool["parameters"]}
    cases = [
        ({"id": "single", "messages": [{"role": "user", "content": "Call number.echo once with value 7."}], "tools": [tool]},
         [{"number.echo": {"value": 7}}]),
        ({"id": "parallel_same", "messages": [{"role": "user", "content": "Call number.echo twice in this response: once with value 7 and once with value 9."}], "tools": [tool]},
         [{"number.echo": {"value": 7}}, {"number.echo": {"value": 9}}]),
        ({"id": "parallel_multiple", "messages": [{"role": "user", "content": "In this response call number.echo with value 7 and number.double with value 9."}], "tools": [tool, other]},
         [{"number.echo": {"value": 7}}, {"number.double": {"value": 9}}]),
    ]
    out = Path(out)
    fingerprint = digest({"config": config, "cases": cases})
    saved_path = out / "results.json"
    saved = json.loads(saved_path.read_text()) if saved_path.exists() else {"fingerprint": fingerprint, "results": []}
    if saved["fingerprint"] != fingerprint:
        raise ValueError("Preflight settings changed; use a fresh --out directory")
    spent = sum(r["response"]["cost_usd"] for r in saved["results"])
    client = make_client(config)
    keys = {(r["case"], r["role"]) for r in saved["results"]}
    for role in ("small", "large"):
        for task, expected in cases:
            if (task["id"], role) in keys:
                continue
            price = model_settings(config, role)
            if spent + reserve_cost(task, price, config["max_completion_tokens"]) > budget:
                raise ValueError("Preflight budget reservation exceeded; increase --budget-usd")
            response = call_model(client, task, price, config["max_completion_tokens"])
            passed = response_diagnostic(response, expected, config["max_completion_tokens"])["reason"] == "passed"
            saved["results"].append({"case": task["id"], "role": role, "passed": passed, "response": response})
            spent += response["cost_usd"]
            write_json(saved_path, saved)
    expected_by_case = {task["id"]: expected for task, expected in cases}
    checks = []
    for record in saved["results"]:
        diagnostic = response_diagnostic(record["response"], expected_by_case[record["case"]], config["max_completion_tokens"])
        checks.append({"case": record["case"], "role": record["role"], "passed": diagnostic["reason"] == "passed", **diagnostic})
    report = {"passed": all(r["passed"] for r in checks), "recorded_cost_usd": spent,
              "checks": checks,
              "note": "Capability smoke test only, not a benchmark score. Cached paid responses are not repeated."}
    write_json(out / "summary.json", report)
    return report


def audit(task_path, observation_path, out, pilot=False):
    rows = paired_rows(task_path, observation_path, allow_partial=pilot, train_only=pilot)
    if not rows:
        raise ValueError("No complete training pairs yet; run collect --limit 80 first")
    result = {"scope": "training pilot only" if pilot else "complete dataset diagnostic",
              "paired_tasks": len(rows), "outcomes": {}, "models": {}, "warnings": []}
    for a in (0, 1):
        for b in (0, 1):
            result["outcomes"][f"small_{a}_large_{b}"] = sum(r["small"]["success"] == a and r["large"]["success"] == b for r in rows)
    for role in ("small", "large"):
        result["models"][role] = {
            "accuracy": sum(r[role]["success"] for r in rows) / len(rows),
            "recorded_cost_usd": sum(r[role]["cost_usd"] for r in rows),
            "truncated": sum(r[role]["finish_reason"] == "length" for r in rows),
            "parse_errors": sum(bool(r[role]["parse_error"]) for r in rows)}
    if len(rows) < 40:
        result["warnings"].append("Fewer than 40 paired tasks; collect a larger training-only pilot")
    if result["outcomes"]["small_0_large_1"] < 5:
        result["warnings"].append("Fewer than 5 large-only successes: weak routing signal in this pilot; this is a heuristic diagnostic, not a statistical test")
    if any(result["models"][r]["truncated"] for r in ("small", "large")):
        result["warnings"].append("Truncated output detected. Review output budget before freezing the experiment; changing it requires a fresh collection")
    write_json(out, result)
    return result
