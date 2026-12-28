from bench import MAX_DISTURBED, MAX_PROGRAMS_CPU, Monitor, programs_percent
from data_sets import LONG, coding_prompt, extract_code, long_prompts, problems
from score import run_one


def test_reference_solutions_pass_and_broken_ones_fail():
    from concurrent.futures import ThreadPoolExecutor
    items = problems()
    with ThreadPoolExecutor(12) as pool:
        good = list(pool.map(lambda p: run_one(p, p["prompt"] + p["canonical_solution"]), items))
        bad = list(pool.map(lambda p: run_one(p, f"def {p['entry_point']}(*a):\n    return None"), items))
    assert [p["task_id"] for p, r in zip(items, good) if not (r["base"] and r["plus"])] == []
    assert [p["task_id"] for p, r in zip(items, bad) if r["plus"]] == []


def test_plus_inputs_are_stricter_than_base():
    p = next(p for p in problems() if p["task_id"] == "HumanEval/0")
    base_only = f"def {p['entry_point']}(n, t):\n    table = {[(i, None) for i in p['base_input']]!r}\n"
    base_only += "    import itertools\n    if any([n, t] == i for i, _ in table):\n"
    base_only += "        return any(abs(a - b) < t for a, b in itertools.combinations(n, 2))\n    return 'wrong'"
    assert run_one(p, base_only) | {"error": ""} == {"base": True, "plus": False, "error": ""}


def test_extract_code():
    assert extract_code("Hi\n```python\nx = 1\n```\nbye") == "x = 1\n"
    assert extract_code("```python\nx = 1") == "x = 1"  # cut off by the token limit
    assert extract_code("x = 1") == "x = 1"
    assert extract_code("```python3\nx = 1\n```") == "x = 1\n"


def test_prompts_do_not_leak_solutions_and_long_prompts_differ():
    assert len(problems()) == 542
    for p in problems():
        assert p["canonical_solution"].strip() not in coding_prompt(p)
    for label, (size, modules) in LONG.items():
        prompts = long_prompts(label)
        assert len(set(prompts)) == len(modules) and all(len(p) > size for p in prompts)


def test_printed_text_cannot_count_as_a_pass():
    p = problems()[0]
    r = run_one(p, f"print('BASE PLUS')\ndef {p['entry_point']}(*a):\n    return None")
    assert not r["base"] and not r["plus"]


def test_steady_background_load_is_visible():
    monitor = Monitor.__new__(Monitor)
    row = lambda phase, other: [0, phase, *[0] * (len(Monitor.FIELDS) - 3), other]
    assert Monitor.FIELDS[-1] == "programs_cpu"
    monitor.rows = [row("load", 90)] + [row("coding", 12)] * 50
    mean, disturbed = monitor.programs_cpu()
    assert disturbed <= MAX_DISTURBED and mean > MAX_PROGRAMS_CPU
    monitor.rows = [row("load", 0)]
    assert monitor.programs_cpu() == (100.0, 1.0)


def test_programs_percent_counts_old_and_new_programs(monkeypatch):
    monkeypatch.setattr("psutil.cpu_count", lambda: 10)
    assert programs_percent({"a": 5, "gone": 9}, {"a": 7, "new": 3}, 10) == 5  # (2 + 3) s of 100 s


def test_endless_loop_is_a_failure_and_not_a_crash():
    p = problems()[0]
    r = run_one(p, f"def {p['entry_point']}(*a):\n    while True: pass", timeout=3)
    assert r == {"base": False, "plus": False, "error": "timeout"}
