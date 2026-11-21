"""Pinned BFCL V3 Python AST subset and unmodified official checker sources."""
import hashlib
import json
import random
import urllib.request
from pathlib import Path

from .common import canonical, write_json, write_jsonl

COMMIT = "70b6a4a2144597b1f99d1f4d3185d35d7ee532a4"
BASE = f"https://raw.githubusercontent.com/ShishirPatil/gorilla/{COMMIT}/"
ROOT = "berkeley-function-call-leaderboard/"
CATEGORIES = ["simple", "multiple", "parallel", "parallel_multiple"]
CHECKER_FILES = [
    "bfcl/model_handler/constant.py",
    "bfcl/eval_checker/ast_eval/ast_checker.py",
    "bfcl/eval_checker/ast_eval/type_convertor/java_type_converter.py",
    "bfcl/eval_checker/ast_eval/type_convertor/js_type_converter.py",
]


def fetch(relative, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        req = urllib.request.Request(BASE + relative, headers={"User-Agent": "tool-aware-router-research"})
        with urllib.request.urlopen(req, timeout=60) as response:
            content = response.read()
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_bytes(content)
        temporary.replace(target)
    return hashlib.sha256(target.read_bytes()).hexdigest()


def prepare(out="data/bfcl_v3_full", cache=".cache/bfcl", n=0, seed=42):
    if n != 0 and n < 20:
        raise ValueError("Use --n 0 for all eligible tasks, or request at least 20 examples")
    out, cache = Path(out), Path(cache) / COMMIT
    manifest = {"commit": COMMIT, "seed": seed, "files": {}, "counts": {},
                "scope": "BFCL V3 non-live single-turn Python AST; full four-category pool when n=0"}
    for f in CHECKER_FILES:
        manifest["files"][ROOT + f] = fetch(ROOT + f, cache / f)
    manifest["files"]["LICENSE"] = fetch("LICENSE", cache / "LICENSE")
    rng = random.Random(seed)
    tasks = []
    for i, category in enumerate(CATEGORIES):
        sources = []
        for part in ("", "possible_answer/"):
            relative = f"data/{part}BFCL_v3_{category}.json"
            file = cache / relative
            manifest["files"][ROOT + relative] = fetch(ROOT + relative, file)
            sources.append([json.loads(line) for line in file.read_text().splitlines() if line.strip()])
        answers = {r["id"]: r["ground_truth"] for r in sources[1]}
        eligible = [r for r in sources[0] if r.get("language", "Python").lower() == "python"
                    and r["id"] in answers and len(r["question"]) == 1]
        count = len(eligible) if n == 0 else n // 4 + (i < n % 4)
        if len(eligible) < count:
            raise ValueError(f"Only {len(eligible)} eligible {category} tasks; requested {count}")
        for row in rng.sample(eligible, count):
            tasks.append({"id": row["id"], "category": category, "messages": row["question"][0],
                          "tools": row["function"], "ground_truth": answers[row["id"]], "synthetic": False})
        manifest["counts"][category] = count
    rng.shuffle(tasks)
    from .experiment import split_indices
    tr, va, te, _ = split_indices(tasks, seed)
    manifest["splits"] = {}
    ordered = []
    for name, indices in (("train", tr), ("validation", va), ("test", te)):
        manifest["splits"][name] = [tasks[i]["id"] for i in indices]
        for index in indices:
            tasks[index]["split"] = name
            ordered.append(tasks[index])
    tasks = ordered  # The pilot consumes training tasks only, before validation/test.
    manifest["checker_path"] = str(cache.resolve())
    target = out / "tasks.jsonl"
    if target.exists() and target.read_text() != "".join(canonical(t) + "\n" for t in tasks):
        raise ValueError("Existing dataset differs. Use a new --out to preserve frozen splits")
    write_jsonl(out / "tasks.jsonl", tasks)
    write_json(out / "manifest.json", manifest)
    return manifest
