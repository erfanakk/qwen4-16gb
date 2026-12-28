"""Draw the charts in media/ from results/."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bench import HERE

OUT = json.loads((HERE / "results" / "summary.json").read_text(encoding="utf-8"))["configs"]
NAMES = {"baseline": "Baseline", "table-in-ram": "Table in RAM", "expert-cache": "Expert cache", "pinned-load": "Pinned memory",
         "mtp": "MTP drafting", "micro-batch": "Micro-batch 8192", "combined-short-prompts": "Table + pinned + MTP", "combined": "All five"}
INK, MUTED, GRID, SINGLE, SHORT, ALL = "#1f1f1e", "#6b6a66", "#e6e5e0", "#b9b8b2", "#257de0", "#f47230"
COLOR = {"combined-short-prompts": SHORT, "combined": ALL}
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID, "figure.facecolor": "white"})


def bars(ax, key, title, digits=0):
    values = [OUT[n]["mean"][key] for n in NAMES]
    ax.barh(range(len(NAMES)), values, height=.62, color=[COLOR.get(n, SINGLE) for n in NAMES])
    ax.axvline(values[0], color=MUTED, lw=1, ls=(0, (3, 3)))
    for i, (n, v) in enumerate(zip(NAMES, values)):
        ax.text(v + max(values) * .015, i, f"{v:,.{digits}f}", va="center", fontweight="bold" if n in COLOR else "normal",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.set_yticks(range(len(NAMES)), NAMES.values())
    ax.set_ylim(len(NAMES) - .5, -.5)
    ax.set_xlim(0, max(values) * 1.16)
    ax.set_title(title, loc="left", fontsize=12, color=INK)
    ax.tick_params(length=0)
    ax.set_xticks([])
    ax.spines[:].set_visible(False)


def finish(fig, title, note, name):
    fig.suptitle(title, x=.012, y=.985, ha="left", fontsize=15, fontweight="bold")
    fig.text(.012, .015, note, fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, .055, 1, .98))
    fig.savefig(HERE / "media" / name, dpi=170)
    plt.close(fig)


NOTE = "Qwen4-35B-A3B Q4_K_M (32.9 GB), RTX 5060 Ti 16 GB, llama.cpp. Dashed line: baseline. "
(HERE / "media").mkdir(exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
bars(axes[0], "end_to_end_tps", "End to end: tokens per second of waiting", 1)
bars(axes[1], "decode_tps", "Generation only: tokens per second", 1)
finish(fig, "Short coding prompts: three techniques beat all five", NOTE + "542 problems, mean of 2 runs.", "speed.png")

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
bars(axes[0], "prompt_tps_8k", "Prompt processing, tokens per second")
bars(axes[1], "ttft_8k_s", "Wait for the first token, seconds (lower is better)", 1)
finish(fig, "Prompts of about 8,000 tokens: all five were fastest", NOTE + "3 prompts, mean of 2 runs.", "long_prompts.png")

fig, ax = plt.subplots(figsize=(9, 5))
for n, color in (("baseline", MUTED), ("combined-short-prompts", SHORT), ("combined", ALL)):
    m = OUT[n]["mean"]
    x, y = [m["prompt_tokens_p50"], m["prompt_tokens_2k"], m["prompt_tokens_8k"]], [m["ttft_p50_ms"] / 1000, m["ttft_2k_s"], m["ttft_8k_s"]]
    ax.plot(x, y, color=color, lw=2, marker="o", ms=8, markeredgecolor="white", markeredgewidth=2)
    ax.text(x[-1] * 1.09, y[-1], f"{NAMES[n]}\n{y[-1]:.1f} s", va="center", color=INK)
    ax.text(x[0] * .92, y[0], f"{y[0]:.2f} s", va="center", ha="right", color=INK)
ax.set_xscale("log"), ax.set_yscale("log")
ax.set_xlim(48, 26000), ax.set_ylim(.28, 30)
ax.set_xticks([m["prompt_tokens_p50"], m["prompt_tokens_2k"], m["prompt_tokens_8k"]],
              [f"{m[k]:,.0f}" for k in ("prompt_tokens_p50", "prompt_tokens_2k", "prompt_tokens_8k")])
ax.set_yticks([.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
ax.minorticks_off()
ax.grid(axis="y", color=GRID), ax.set_axisbelow(True), ax.tick_params(length=0), ax.spines[:].set_visible(False)
ax.set_xlabel("Prompt length, tokens (log scale)"), ax.set_ylabel("Seconds to first token (log scale)")
finish(fig, "The best setup depends on prompt length", "Median of 542, 5 and 3 prompts per run, mean of 2 runs. Lower is better.", "first_token.png")

fig, ax = plt.subplots(figsize=(9, 4.6))
names = [n for n in NAMES if n != "baseline"]
for i, n in enumerate(names):
    q = OUT[n]["quality_vs_baseline"]
    ax.plot(q["ci95_points"], [i, i], color=COLOR.get(n, MUTED), lw=2, solid_capstyle="round")
    ax.plot(q["difference_points"], i, "o", ms=9, color=COLOR.get(n, MUTED), markeredgecolor="white", markeredgewidth=2)
    ax.text(3.1, i, f"{OUT[n]['mean']['pass_plus']:.0f} solved", va="center", color=INK)
ax.axvline(0, color=MUTED, lw=1), ax.axvline(-3, color="#ec4647", lw=1, ls=(0, (3, 3)))
ax.text(-2.93, -.72, "limit set before the runs", color=MUTED, fontsize=9)
ax.set_yticks(range(len(names)), [NAMES[n] for n in names])
ax.set_ylim(len(names) - .5, -1), ax.set_xlim(-3.4, 4.2), ax.set_xticks(range(-3, 4))
ax.set_xlabel("Difference in pass rate, percentage points (95% interval)")
ax.grid(axis="x", color=GRID), ax.set_axisbelow(True), ax.tick_params(length=0), ax.spines[:].set_visible(False)
solved = [OUT[n]["mean"]["pass_plus"] for n in NAMES]
finish(fig, f"Every setup solved {min(solved):.0f} to {max(solved):.0f} of 542 problems", f"HumanEval+ and MBPP+. The baseline solves {OUT['baseline']['mean']['pass_plus']:.0f}.", "quality.png")

# Other models: copied from https://evalplus.github.io/results.json (data of December 2024). Not measured here.
def own(config):
    rows = json.loads((HERE / "results" / f"{config}-r1" / "scores.json").read_text(encoding="utf-8"))
    sets = [[r["plus"] for r in rows if r["task_id"].startswith(p)] for p in ("HumanEval", "Mbpp")]
    return [round(100 * sum(s) / len(s), 1) for s in sets]


GROUPS = {"On my PC at home, 16 GB card": {"Qwen4 35B, defaults": own("baseline"), "Qwen4 35B, three settings": own("combined-short-prompts")},
          "Only through the company's service (2024)": {"OpenAI o1 Preview": [89.0, 80.2], "OpenAI GPT-4o": [87.2, 72.2], "Claude 3.5 Sonnet": [81.7, 74.3]},
          "Open weights, but needs a server (2024)": {"DeepSeek-V3": [86.6, 73.0]},
          "Open weights, home size (2024)": {"Qwen2.5-Coder-32B": [87.2, 77.0]}}
fig, axes = plt.subplots(1, 2, figsize=(10, 6.4), sharey=True)
for k, (ax, title) in enumerate(zip(axes, ("HumanEval+, % solved", "MBPP+, % solved"))):
    y, ticks = 0, {}
    for g, (group, models) in enumerate(GROUPS.items()):
        if k == 0:
            ax.text(-.605, y, group, transform=ax.get_yaxis_transform(), va="center", fontsize=11.5, fontweight="bold", color=SHORT if g == 0 else INK)
        for name, scores in models.items():
            y += 1
            ticks[y] = name
            ax.barh(y, scores[k], height=.66, color=SHORT if g == 0 else SINGLE)
            ax.text(scores[k] + 1.5, y, f"{scores[k]:.1f}", va="center", fontsize=12, fontweight="bold" if g == 0 else "normal")
        y += 1.25
    ax.set_yticks(list(ticks), ticks.values(), fontsize=12)
    ax.set_ylim(y - .6, -.6), ax.set_xlim(0, 104), ax.set_xticks([])
    ax.set_title(title, loc="left", fontsize=12.5, color=INK), ax.tick_params(length=0), ax.spines[:].set_visible(False)
finish(fig, "On two coding tests, a home PC now scores like the big company models of 2024",
       "Two tests of short Python functions. Background, not a ranking: other scores come from the EvalPlus leaderboard (Dec 2024),\n"
       "with different prompts and scorer. Today's GPT and Claude are not on it. Qwen4 is newer and may have seen these problems.", "home_vs_company.png")
