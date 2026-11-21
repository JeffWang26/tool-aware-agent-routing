"""Input-only structural and lexical ambiguity features; no labels/LLM calls."""
import re
from collections import Counter
from itertools import combinations

from .common import FEATURES, features, query

EXTENDED_FEATURES = FEATURES + [
    "max_schema_depth", "num_object_fields", "num_array_fields", "num_enum_fields",
    "num_optional_fields", "max_tool_description_similarity", "shared_parameter_ratio",
    "query_tool_best_similarity", "query_tool_similarity_margin",
]


def words(text):
    # Deterministic English/code words plus Chinese characters; lexical, not embeddings.
    return set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text.casefold()))


def similarity(a, b):
    return len(a & b) / len(a | b) if a or b else 0.


def extended_features(task):
    counts = Counter()
    max_depth = 0
    def visit(schema, depth=0, field=False):
        nonlocal max_depth
        max_depth = max(max_depth, depth)
        if field:
            counts["objects"] += schema.get("type") in ("dict", "object")
            counts["arrays"] += schema.get("type") in ("array", "tuple")
            counts["enums"] += "enum" in schema
        props = schema.get("properties", {})
        counts["optional"] += len(set(props) - set(schema.get("required", [])))
        for value in props.values():
            visit(value, depth + 1, True)
        items = schema.get("items")
        if isinstance(items, dict):
            visit(items, depth + 1, True)
    descriptions, tool_texts, parameters = [], [], []
    for tool in task["tools"]:
        visit(tool["parameters"])
        descriptions.append(words(tool.get("description", "")))
        names = set(tool["parameters"].get("properties", {}))
        parameters.append(names)
        tool_texts.append(words(tool["name"] + " " + tool.get("description", "") + " " + " ".join(names)))
    similarities = sorted((similarity(words(query(task)), text) for text in tool_texts), reverse=True)
    occurrences = Counter(p for names in parameters for p in names)
    return features(task) + [max_depth, counts["objects"], counts["arrays"], counts["enums"], counts["optional"],
        max((similarity(a, b) for a, b in combinations(descriptions, 2)), default=0.),
        sum(n for n in occurrences.values() if n > 1) / max(sum(occurrences.values()), 1),
        similarities[0] if similarities else 0.,
        similarities[0] - (similarities[1] if len(similarities) > 1 else 0.) if similarities else 0.]
