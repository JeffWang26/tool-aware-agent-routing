import hashlib
import json
from pathlib import Path

FEATURES = ["query_length", "num_tools", "num_parameters", "num_required", "schema_length"]


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(canonical(row) + "\n" for row in rows), encoding="utf-8")


def query(task):
    return "\n".join(str(m["content"]) for m in task["messages"] if m["role"] == "user")


def features(task):
    # Proposal features count top-level parameters, not nested object fields.
    tools = task["tools"]
    return [len(query(task)), len(tools),
            sum(len(t["parameters"].get("properties", {})) for t in tools),
            sum(len(t["parameters"].get("required", [])) for t in tools),
            len(canonical(tools))]


def load_config(path):
    config = json.loads(Path(path).read_text())
    billing = config["billing"]
    if billing["basis"] != "active_compute_estimate":
        raise ValueError("Unsupported billing basis")
    import math
    for key in ("gpu_per_second", "cpu_cores", "cpu_per_core_second", "memory_gib", "memory_per_gib_second", "request_timeout_seconds"):
        if not math.isfinite(billing[key]) or billing[key] <= 0:
            raise ValueError(f"Invalid billing field: {key}")
    for role in ("small", "large"):
        if not isinstance(config[role].get("revision"), str):
            raise ValueError("Run python -m tool_router pin-models")
    if config["max_completion_tokens"] <= 0 or not 0 <= config["accuracy_tolerance"] <= 1:
        raise ValueError("Invalid token limit or accuracy tolerance")
    for options in [config.get("request_options", {})] + [config[r].get("request_options", {}) for r in ("small", "large")]:
        allowed = {"token_parameter", "tool_name_style", "temperature", "parallel_tool_calls", "reasoning_effort", "service_tier", "extra_body"}
        if set(options) - allowed:
            raise ValueError("Unsupported request_options; cannot override messages, model, tools or output budget")
        if options.get("token_parameter", "max_completion_tokens") not in ("max_tokens", "max_completion_tokens"):
            raise ValueError("Invalid token_parameter")
        if options.get("tool_name_style", "indexed") not in ("indexed", "native"):
            raise ValueError("Invalid tool_name_style")
        if set(options.get("extra_body", {})) - {"thinking", "context_length_exceeded_behavior"}:
            raise ValueError("Unsupported extra_body field")
    if config["small"]["model"] == config["large"]["model"]:
        raise ValueError("Choose two different model IDs")
    for role in ("small", "large"):
        model_name = config[role]["model"].rsplit("/", 1)[-1]
        if model_name in ("glm-5p3", "glm-5p3-flash", "minimax-m3p1-flash"):
            options = {**config.get("request_options", {}), **config[role].get("request_options", {})}
            thinking = options.get("extra_body", {}).get("thinking", {})
            if options.get("reasoning_effort") in ("none", False) or thinking.get("type") == "disabled":
                raise ValueError(f"{role}: {model_name} requires thinking; set reasoning_effort='low', not 'none'")
    return config
