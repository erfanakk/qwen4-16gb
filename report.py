"""Turn results/<config>-<tag>/ into results/summary.json and results/summary.md. charts.py draws the charts."""
import csv
import json
import math
import random
import statistics as st
from pathlib import Path

HERE = Path(__file__).parent
RESULTS = HERE / "results"


def load(folder):
    read = lambda name: json.loads((folder / name).read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in (folder / "coding.jsonl").read_text(encoding="utf-8").splitlines()]
    return {"meta": read("meta.json"), "rows": rows, "probes": read("probes.json"), "scores": read("scores.json"),
            "monitor": list(csv.DictReader(open(folder / "monitor.csv")))}


def percentile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, math.ceil(q * len(values)) - 1)]


def summarise(run):
    rows, coding = run["rows"], [m for m in run["monitor"] if m["phase"] == "coding"]
    mean = lambda key: st.fmean(float(m[key]) for m in coding)
    peak = lambda key: max(float(m[key]) for m in run["monitor"] if m["phase"] != "load")
    rate = lambda items, kind: 1000 * sum(r[f"{kind}_n"] for r in items) / sum(r[f"{kind}_ms"] for r in items)
    drafted = sum(r.get("draft_n", 0) for r in rows)
    tokens = sum(r["predicted_n"] for r in rows)
    quarter = max(1, len(rows) // 4)
    return {
        "problems": len(rows), "tokens": tokens, "truncated": sum(r["finish"] == "length" for r in rows),
        "decode_tps": rate(rows, "predicted"),
        "ttft_p50_ms": 1000 * st.median(r["ttft_s"] for r in rows), "ttft_p95_ms": 1000 * percentile([r["ttft_s"] for r in rows], .95),
        "latency_p50_s": st.median(r["latency_s"] for r in rows), "latency_p95_s": percentile([r["latency_s"] for r in rows], .95),
        "coding_total_s": sum(r["latency_s"] for r in rows),
        "end_to_end_tps": tokens / sum(r["latency_s"] for r in rows),
        "decode_tps_first_quarter": rate(rows[:quarter], "predicted"), "decode_tps_last_quarter": rate(rows[-quarter:], "predicted"),
        "ttft_ms_first_quarter": 1000 * st.median(r["ttft_s"] for r in rows[:quarter]),
        "ttft_ms_last_quarter": 1000 * st.median(r["ttft_s"] for r in rows[-quarter:]),
        "prompt_tps_short": rate(rows, "prompt"),
        "prompt_tps_2k": rate(run["probes"]["long_2k"], "prompt"), "prompt_tps_8k": rate(run["probes"]["long_8k"], "prompt"),
        "prompt_tokens_p50": st.median(r["prompt_n"] for r in rows),
        "prompt_tokens_2k": st.median(r["prompt_n"] for r in run["probes"]["long_2k"]),
        "prompt_tokens_8k": st.median(r["prompt_n"] for r in run["probes"]["long_8k"]),
        "ttft_2k_s": st.median(r["ttft_s"] for r in run["probes"]["long_2k"]),
        "ttft_8k_s": st.median(r["ttft_s"] for r in run["probes"]["long_8k"]),
        "gpu_util": mean("gpu_util"), "cpu_util": mean("cpu_util"), "server_cpu": mean("server_cpu"), "gpu_w": mean("gpu_w"),
        "joules_per_token": mean("gpu_w") * sum(r["latency_s"] for r in rows) / tokens,
        "vram_peak_mib": peak("vram_mib"), "server_ram_peak_mib": peak("server_ram_mib"),
        "server_private_peak_mib": peak("server_private_mib"), "ram_used_peak_mib": peak("ram_used_mib"),
        "draft_acceptance": sum(r.get("draft_n_accepted", 0) for r in rows) / drafted if drafted else None,
        "pass_base": sum(s["base"] for s in run["scores"]), "pass_plus": sum(s["plus"] for s in run["scores"]),
        "load_s": run["meta"]["load_s"], "wall_s": run["meta"]["wall_s"]}


def exact_mcnemar(a, b):
    """Two-sided exact test on the problems where only one of the two runs passes."""
    only_a, only_b = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n) if n else 1.0
    return only_a, only_b, p


DECODE = (lambda r: r["predicted_n"], lambda r: r["predicted_ms"])  # tokens per ms of generation
END_TO_END = (lambda r: r["predicted_n"], lambda r: r["latency_s"])  # tokens per second of waiting
TIME_PER_PROBLEM = (lambda r: 1, lambda r: r["latency_s"])  # depends on answer length too
SPREAD_OF = ["decode_tps", "end_to_end_tps", "ttft_p50_ms", "latency_p50_s", "coding_total_s", "prompt_tps_2k", "prompt_tps_8k",
             "ttft_8k_s"]


def bootstrap(pairs, value, rounds):
    """95% interval of value(pairs) when the problems are drawn again with replacement."""
    rng = random.Random(0)
    draws = sorted(value(rng.choices(pairs, k=len(pairs))) for _ in range(rounds))
    return [draws[int(.025 * rounds)], draws[int(.975 * rounds)]]


def speedup(base_runs, runs, measure=DECODE, rounds=2000):
    """Speed ratio of pooled runs, with a 95% bootstrap interval over problems.

    The interval covers the choice of problems. It does not cover drift between runs: compare the
    ratio with `noise_floor` for that.
    """
    amount, time = measure
    per_problem = lambda group: [(sum(map(amount, rows)), sum(map(time, rows))) for rows in zip(*(g["rows"] for g in group))]
    pairs = [(*a, *b) for a, b in zip(per_problem(base_runs), per_problem(runs))]
    ratio = lambda s: (sum(x[2] for x in s) / sum(x[3] for x in s)) / (sum(x[0] for x in s) / sum(x[1] for x in s))
    return {"ratio": ratio(pairs), "ci95_over_problems": bootstrap(pairs, ratio, rounds)}


def spread(each):
    """Relative gap between the repeats of one configuration, per metric. A range of two runs, not an interval."""
    if len(each) < 2:
        return None
    return {k: max(e[k] for e in each) / min(e[k] for e in each) - 1 for k in SPREAD_OF}


def quality(base_runs, runs, rounds=2000):
    """Difference in HumanEval+/MBPP+ pass rate over all repeats, and the paired test for each pair of repeats."""
    passed = lambda r: [s["plus"] for s in r["scores"]]
    rates = lambda group: [st.fmean(x) for x in zip(*map(passed, group))]
    pairs = list(zip(rates(base_runs), rates(runs)))
    difference = lambda s: 100 * st.fmean(b - a for a, b in s)
    out = {"difference_points": difference(pairs), "ci95_points": bootstrap(pairs, difference, rounds), "repeats": []}
    for a, b in zip(base_runs, runs):
        lost, gained, p = exact_mcnemar(passed(a), passed(b))
        out["repeats"].append({"lost": lost, "gained": gained, "mcnemar_p": p,
                               "identical_outputs": sum(x["text"] == y["text"] for x, y in zip(a["rows"], b["rows"]))})
    return out


def shown(ratio, noise):
    """PROTOCOL.md: a speed difference counts if the interval excludes 1 and the difference is larger than the noise."""
    low, high = ratio["ci95_over_problems"]
    return (low > 1 or high < 1) and max(ratio["ratio"], 1 / ratio["ratio"]) - 1 > noise


def markdown(out):
    noise, base = out["noise_floor"], out["configs"]["baseline"]["mean"]
    times = lambda r, key: f"{r['ratio']:.2f}x ({r['ci95_over_problems'][0]:.2f} to {r['ci95_over_problems'][1]:.2f})" + (
        "" if shown(r, noise[key]) or r["ratio"] == 1 else " *")
    text = ["Generated by `report.py`. Means of all valid runs. Brackets: 95% bootstrap interval over the problems.",
            "`*` = no difference shown by the rule in PROTOCOL.md.", "", "## Speed on 542 coding problems", "",
            "| Configuration | Runs | End-to-end tok/s | vs baseline | Decode tok/s | vs baseline | Speedup in time per problem | TTFT p50 / p95 ms | Latency p50 / p95 s |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for n, c in out["configs"].items():
        m = c["mean"]
        text.append(f"| {n} | {c['runs']} | {m['end_to_end_tps']:.1f} | {times(c['speedup_end_to_end'], 'end_to_end_tps')} | {m['decode_tps']:.1f} | "
                    f"{times(c['speedup'], 'decode_tps')} | {c['speedup_time_per_problem']['ratio']:.2f}x | {m['ttft_p50_ms']:.0f} / {m['ttft_p95_ms']:.0f} | "
                    f"{m['latency_p50_s']:.2f} / {m['latency_p95_s']:.2f} |")
    text += ["", "## Long prompts", "", "5 prompts of about 2k tokens and 3 of about 8k tokens per run. No interval was computed.", "",
             "| Configuration | 2k prompt tok/s | TTFT 2k s | 8k prompt tok/s | TTFT 8k s | 8k prompt speed vs baseline |", "|---|---:|---:|---:|---:|---:|"]
    for n, c in out["configs"].items():
        m = c["mean"]
        text.append(f"| {n} | {m['prompt_tps_2k']:.0f} | {m['ttft_2k_s']:.1f} | {m['prompt_tps_8k']:.0f} | {m['ttft_8k_s']:.1f} | {m['prompt_tps_8k'] / base['prompt_tps_8k']:.2f}x |")
    text += ["", "## Output quality", "", "Problems solved with the stricter EvalPlus tests. Same text = answers identical to the baseline.", "",
             "| Configuration | Solved | Pass rate | Difference, points (95%) | Lost / gained | Same text |", "|---|---:|---:|---:|---:|---:|"]
    for n, c in out["configs"].items():
        m, q = c["mean"], c["quality_vs_baseline"]
        r = q["repeats"][0]
        text.append(f"| {n} | {m['pass_plus']:.0f} / {m['problems']:.0f} | {100 * m['pass_plus'] / m['problems']:.1f}% | {q['difference_points']:+.1f} ({q['ci95_points'][0]:+.1f} to "
                    f"{q['ci95_points'][1]:+.1f}) | {r['lost']} / {r['gained']} | {r['identical_outputs']} |")
    text += ["", "## Resources while coding", "", "VRAM and RAM are for the whole computer, desktop included. RAM of memory-mapped configurations also counts file pages that",
             "Windows can drop. Joules cover the GPU only.", "",
             "| Configuration | GPU % | CPU % | GPU W | GPU J/token | Peak VRAM MiB | Peak RAM used GiB | Draft acceptance | Load s | Run min |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for n, c in out["configs"].items():
        m = c["mean"]
        text.append(f"| {n} | {m['gpu_util']:.0f} | {m['cpu_util']:.0f} | {m['gpu_w']:.0f} | {m['joules_per_token']:.2f} | {m['vram_peak_mib']:.0f} | {m['ram_used_peak_mib'] / 1024:.1f} | "
                    f"{'-' if m['draft_acceptance'] is None else format(m['draft_acceptance'], '.0%')} | {m['load_s']:.0f} | {m['wall_s'] / 60:.0f} |")
    text += ["", "## Largest gap between two repeats", "", "| Metric | Gap |", "|---|---:|", *(f"| {k} | {v:.1%} |" for k, v in noise.items()), "",
             f"Invalid or failed runs: {out['invalid_runs'] or 'none'}", ""]
    return "\n".join(text)


def self_check():
    assert exact_mcnemar([1, 1, 0], [1, 1, 0]) == (0, 0, 1.0)
    assert exact_mcnemar([1] * 6, [0] * 6) == (6, 0, 0.03125)
    run = lambda ms: {"rows": [{"predicted_n": 10, "predicted_ms": ms}] * 5}
    assert speedup([run(20)], [run(10)], rounds=100) == {"ratio": 2.0, "ci95_over_problems": [2.0, 2.0]}
    assert abs(speedup([run(20), run(20)], [run(10), run(30)], rounds=100)["ratio"] - 1) < 1e-9
    assert spread([dict.fromkeys(SPREAD_OF, 2), dict.fromkeys(SPREAD_OF, 1)]) == dict.fromkeys(SPREAD_OF, 1)
    assert spread([dict.fromkeys(SPREAD_OF, 2)]) is None
    graded = lambda marks: {"rows": [{"text": ""}] * 4, "scores": [{"plus": m} for m in marks]}
    q = quality([graded([1, 1, 0, 0])] * 2, [graded([1, 1, 1, 0]), graded([1, 1, 0, 0])], 100)
    assert q["difference_points"] == 12.5 and q["repeats"][0]["gained"] == 1 and q["repeats"][1]["gained"] == 0
    assert percentile(range(1, 101), .95) == 95
    assert shown({"ratio": .9, "ci95_over_problems": [.89, .91]}, .05) and not shown({"ratio": 1.02, "ci95_over_problems": [1.01, 1.03]}, .05)


def main():
    self_check()
    runs, invalid = {}, {f.name: ["stopped by an error, or not scored"] for f in RESULTS.glob("*-r[0-9]")
                         if f.is_dir() and not ((f / "scores.json").exists() and (f / "meta.json").exists())}
    for folder in sorted(f for f in RESULTS.glob("*-r[0-9]") if (f / "scores.json").exists() and (f / "meta.json").exists()):
        run = load(folder)
        if not run["meta"]["valid"]:
            print(f"skipped {folder.name}: {run['meta']['invalid_because']}")
            invalid[folder.name] = run["meta"]["invalid_because"]
            continue
        runs.setdefault(run["meta"]["config"], []).append(run)
    ids = {tuple(r["task_id"] for r in run["rows"]) for group in runs.values() for run in group}
    assert len(ids) == 1, "the runs do not contain the same problems"
    order = [c for c in json.loads((HERE / "configs.json").read_text(encoding="utf-8"))["configs"] if c in runs]
    base = runs["baseline"]
    out = {"invalid_runs": invalid, "configs": {}}
    for name in order:
        group = runs[name]
        each = [summarise(r) for r in group]
        mean = {k: None if each[0][k] is None else st.fmean(e[k] for e in each) for k in each[0]}
        out["configs"][name] = {"runs": len(group), "mean": mean, "each": each, "spread": spread(each),
                                "speedup": speedup(base, group), "speedup_end_to_end": speedup(base, group, END_TO_END),
                                "speedup_time_per_problem": speedup(base, group, TIME_PER_PROBLEM),
                                "quality_vs_baseline": quality(base, group)}
    out["noise_floor"] = {k: max(c["spread"][k] for c in out["configs"].values() if c["spread"]) for k in SPREAD_OF}
    if len(base) > 1:
        out["baseline_repeat_quality"] = quality(base[:1], base[1:2])
    if {"combined", "combined-hostlookup"} <= runs.keys():
        out["hostlookup_vs_combined"] = quality(runs["combined-hostlookup"], runs["combined"])
    (RESULTS / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (RESULTS / "summary.md").write_text(markdown(out), encoding="utf-8", newline="\n")
    print("largest gap between repeats:", ", ".join(f"{k} {v:.1%}" for k, v in out["noise_floor"].items()))
    for name, c in out["configs"].items():
        m, s, e, q = c["mean"], c["speedup"], c["speedup_end_to_end"], c["quality_vs_baseline"]
        print(f"{name:20} runs {c['runs']} {m['decode_tps']:6.1f} tok/s x{s['ratio']:.2f}, end to end x{e['ratio']:.2f}, TTFT {m['ttft_p50_ms']:.0f} ms, "
              f"8k prompt {m['prompt_tps_8k']:.0f} tok/s {m['ttft_8k_s']:.1f} s, plus {m['pass_plus']:.1f}/{m['problems']:.0f} "
              f"({q['difference_points']:+.1f} points, 95% {q['ci95_points'][0]:+.1f} to {q['ci95_points'][1]:+.1f})")


if __name__ == "__main__":
    main()
