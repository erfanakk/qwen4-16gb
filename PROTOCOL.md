# Benchmark protocol

Written on 2026-12-27, before the first full run. `run_all.py` follows it.

## Order

1. Pass r1: all configurations, in the order of `configs.json`.
2. Pass r2: the main configurations in reverse order, so that a slow linear drift cancels out.
3. `baseline-16-threads` and `combined-hostlookup` are references. They get one valid run and no ranking.

## When a run counts

A run is valid if all of these hold. Speed is not a condition, except for the 45-minute limit.

- Other programs use at most 5% of the CPU on average, and more than 15% in at most 5% of the samples.
- Peak VRAM use is at most 16,000 MiB.
- At least 90% of the sampled reads of the model file come from the disk before the start.
- The run, loading included, takes at most 45 minutes.
- The monitor recorded until the end.

Invalid and failed runs are repeated after pass r2, in the order of `configs.json`, at most twice per
configuration (r3, r4). They stay in `results/` and are listed in `summary.json`. A configuration that still
has too few valid runs is reported with the runs it has, and this is stated.
The limits apply equally to all configurations. `monitor.csv` holds the samples, so other limits can be tried.

## What is reported

- Main metric: end-to-end tokens per second on the 542 coding problems (tokens / client-side latency).
- Also: decode speed, time to first token, latency, prompt speed at about 2k and 8k tokens, memory, utilization, pass rate.
- All valid runs of a configuration are pooled.
- A speed difference is claimed only if its 95% bootstrap interval excludes 1 and the difference is larger than the
  largest gap between two repeats of any configuration for that metric. Otherwise: "no difference shown".
- The interval exists for end-to-end speed, decode speed and time per problem. Time to first token, median latency and
  prompt speed have none: there the difference must exceed the largest gap between repeats, and the text says that no
  interval was computed. The long-prompt numbers come from 5 prompts (2k) and 3 prompts (8k) per run.
- Quality: difference in pass rate with a 95% interval. "No loss larger than 3 points" is claimed only if the whole
  interval is above -3 points. Outputs are not expected to be identical.
