import copy
import json
import re
import time
import os
from datetime import datetime, timezone

from .common import canonical

SYSTEM = ("Solve the user's single-turn function-calling task using the provided tools. "
          "Return all necessary tool calls. Do not execute tools or invent tool results. "
          "If no tool is applicable, return a brief explanation without a tool call.")


def json_schema(value):
    """Convert BFCL's Python schema vocabulary, preserving property names."""
    result = copy.deepcopy(value)
    aliases = {"dict": "object", "float": "number", "tuple": "array"}
    if result.get("type") == "any":
        result.pop("type")  # Unconstrained JSON Schema.
    elif "type" in result:
        result["type"] = aliases.get(result["type"], result["type"])
    if "properties" in result:
        result["properties"] = {k: json_schema(v) for k, v in result["properties"].items()}
    if isinstance(result.get("items"), dict):
        result["items"] = json_schema(result["items"])
    if result.get("type") == "array" and "items" not in result:
        result["items"] = {}
    return result


def model_settings(config, role):
    price = copy.deepcopy(config[role])
    price["request_options"] = copy.deepcopy(config.get("request_options", {}))
    price["request_options"].update(copy.deepcopy(config[role].get("request_options", {})))
    price["billing"] = copy.deepcopy(config["billing"])
    return price


def make_client(config):
    from .modal_client import ModalClient
    return ModalClient(config)


def provider_error(exc, config):
    env = config.get("provider", {}).get("api_key_env", "OPENAI_API_KEY")
    message = str(getattr(exc, "message", "") or exc)
    key = os.environ.get(env)
    if key:
        message = message.replace(key, "[REDACTED]")
    return {"error_type": type(exc).__name__, "status_code": getattr(exc, "status_code", None),
            "message": message[:1000]}


def request_payload(task, model, max_tokens, options=None):
    options = copy.deepcopy(options or {})
    name_style = options.pop("tool_name_style", "indexed")
    if name_style not in ("indexed", "native"):
        raise ValueError("tool_name_style must be indexed or native")
    bases = [re.sub(r"[^a-zA-Z0-9_-]", "_", t["name"])[:64] or "tool" for t in task["tools"]]
    tools, names = [], {}
    for i, tool in enumerate(task["tools"]):
        if name_style == "native":
            name = bases[i]
            if bases.count(name) > 1:
                name = name[:54] + f"_t{i}"
        else:
            name = f"t{i}_" + re.sub(r"[^a-zA-Z0-9_-]", "_", tool["name"])[:48]
        names[name] = tool["name"]
        tools.append({"type": "function", "function": {"name": name,
                      "description": tool.get("description", ""),
                      "parameters": json_schema(tool["parameters"]), "strict": False}})
    payload = {"model": model, "messages": [{"role": "system", "content": SYSTEM}] + task["messages"],
            "tools": tools, "tool_choice": "auto", "parallel_tool_calls": True,
            "temperature": 0, "max_completion_tokens": max_tokens}
    token_parameter = options.pop("token_parameter", "max_completion_tokens")
    payload.pop("max_completion_tokens")
    payload[token_parameter] = max_tokens
    payload.update(options)
    return payload, names


def compute_rate(billing):
    return (billing["gpu_per_second"] + billing["cpu_cores"] * billing["cpu_per_core_second"]
            + billing["memory_gib"] * billing["memory_per_gib_second"])


def reserve_cost(task, price, max_tokens):
    # Active compute reservation only; excludes cold start, idle and failed calls.
    return compute_rate(price["billing"]) * price["billing"]["request_timeout_seconds"]


def call_model(client, task, price, max_tokens):
    payload, names = request_payload(task, price["model"], max_tokens, price.get("request_options"))
    start = time.monotonic()
    response = client.chat.completions.create(**payload)
    latency = time.monotonic() - start
    raw = response.model_dump(mode="json")
    if response.usage is None:
        raise ValueError("Provider did not return usage; inspect provider billing before resuming")
    usage = {"input_tokens": response.usage.prompt_tokens,
             "output_tokens": response.usage.completion_tokens,
             "reasoning_tokens": getattr(getattr(response.usage, "completion_tokens_details", None), "reasoning_tokens", 0) or 0,
             "cached_input_tokens": getattr(response.usage.prompt_tokens_details, "cached_tokens", 0) or 0}
    calls, parse_error = [], None
    try:
        for call in response.choices[0].message.tool_calls or []:
            args = json.loads(call.function.arguments)
            if not isinstance(args, dict):
                raise ValueError("Arguments are not an object")
            calls.append({names[call.function.name]: args})
    except (KeyError, TypeError, ValueError) as exc:
        parse_error = type(exc).__name__
    measurement = raw["modal_measurement"]
    return {"billing_basis": "active_compute_estimate", "compute_measurement": measurement, "calls": calls, "parse_error": parse_error, "usage": usage,
            "cost_usd": measurement["active_seconds"] * compute_rate(price["billing"]), "latency_seconds": latency, "raw": raw,
            "received_at_utc": datetime.now(timezone.utc).isoformat(),
            "response_model": response.model if hasattr(response, "model") else price["model"],
            "finish_reason": response.choices[0].finish_reason}
