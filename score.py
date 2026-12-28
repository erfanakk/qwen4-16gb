"""Run each generated solution against the original tests and the extra EvalPlus inputs.

This executes code written by a language model. Every solution gets its own process, an empty
temporary folder and a time limit. That is not a security sandbox.
"""
import argparse
import json
import pickle
import secrets
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from data_sets import extract_code, problems

TIMEOUT_S = 180
RULES = Path(__file__).with_name("evalplus_rules.py").read_text(encoding="utf-8")
RUNNER = r'''
import copy, math, pickle, sys
job = pickle.load(open("job.pkl", "rb"))  # written by score.py a moment ago
sys.set_int_max_str_digits(0)

def load(code):
    space = {"__name__": "candidate"}
    exec(code, space)
    return space

def same(a, b, tol):
    if isinstance(a, float) or isinstance(b, float):
        try:
            return a == b or (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=1e-7, abs_tol=tol or 1e-6)
        except TypeError:
            return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) == type(b) and len(a) == len(b) and all(same(x, y, tol) for x, y in zip(a, b))
    return a == b

name, tol = job["entry_point"], job["atol"]
candidate = load(job["code"])[name]
reference = load(job["prompt"] + job["canonical_solution"] + job["test"])
rules = load(job["rules"])

def right(args):
    want = reference[name](*copy.deepcopy(args))
    if name == "find_zero":
        # Any root is right. Skip the few huge polynomials that the reference cannot solve either.
        poly = reference["poly"]
        return abs(poly(args[0], want)) > 1e-4 or abs(poly(args[0], candidate(*copy.deepcopy(args)))) <= 1e-4
    got = candidate(*copy.deepcopy(args))
    if job["mbpp"]:
        if name == "are_equivalent":
            return True
        if name in rules["MBPP_OUTPUT_SET_EQ_TASKS"]:
            return set(got) == set(want)
        if name in rules["MBPP_OUTPUT_NOT_NONE_TASKS"]:
            return (got if isinstance(got, bool) else got is not None) == (want is not None)
        if (name == "sum_div" and got == 0
                or name == "surface_Area" and abs(got - rules["_surface_Area"](*args)) <= tol
                or name == "digit_distance_nums" and got == rules["_digit_distance_nums"](*args)):
            return True
    return same(got, want, tol)

if job["test"]:
    reference["check"](candidate)
assert all(right(args) for args in job["base_input"])
print(job["mark"] + "BASE", flush=True)
assert all(right(args) for args in job["plus_input"])
print(job["mark"] + "PLUS", flush=True)
'''


def run_one(problem, code, timeout=TIMEOUT_S):
    job = {k: problem[k] for k in ("entry_point", "prompt", "canonical_solution", "atol", "base_input", "plus_input")}
    job |= {"code": code, "test": problem.get("test", ""), "mbpp": problem["task_id"].startswith("Mbpp"), "rules": RULES,
            "mark": secrets.token_hex(8)}  # so that printed text cannot count as a pass
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        Path(folder, "job.pkl").write_bytes(pickle.dumps(job))
        Path(folder, "run.py").write_text(RUNNER, encoding="utf-8")
        try:
            done = subprocess.run([sys.executable, "-I", "run.py"], cwd=folder, timeout=timeout,
                                  stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace")
            out, error = done.stdout, done.stderr.strip().splitlines()[-1:]
        except subprocess.TimeoutExpired as e:
            out, error = e.stdout or "", ["timeout"]  # bytes on Linux, text on Windows
            out = out.decode(errors="replace") if isinstance(out, bytes) else out
    marks = out.split()
    return {"base": job["mark"] + "BASE" in marks, "plus": job["mark"] + "PLUS" in marks, "error": (error or [""])[0][:200]}


def score(rows, workers=8):
    by_id = {p["task_id"]: p for p in problems()}
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(lambda r: run_one(by_id[r["task_id"]], extract_code(r["text"])), rows))
    # Workers compete for the CPU, so every timeout gets a second try alone.
    return [{"task_id": r["task_id"], **(run_one(by_id[r["task_id"]], extract_code(r["text"])) if s["error"] == "timeout" else s)}
            for r, s in zip(rows, results)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="folders in results/")
    for run in parser.parse_args().runs:
        rows = [json.loads(x) for x in (run / "coding.jsonl").read_text(encoding="utf-8").splitlines()]
        scores = score(rows)
        (run / "scores.json").write_text(json.dumps(scores, indent=1), encoding="utf-8")
        print(f"{run.name}: base {sum(s['base'] for s in scores)}/{len(scores)}, "
              f"plus {sum(s['plus'] for s in scores)}/{len(scores)}")
