# qwen4-16gb

Run a 32.9 GB mixture-of-experts model on a 16 GB GPU, and measure which llama.cpp settings make it faster. Five techniques, tested one by one and together, on 542 coding problems.

**Qwen4-35B-A3B Q4_K_M on one RTX 5060 Ti 16 GB:**

- **Short prompts: 46 to 71 tokens per second end to end (1.53x)** with three of the five techniques. The time per problem falls by a factor of 1.46, because a few MTP answers ran much longer (5% more tokens in total).
- **Prompts of about 8,000 tokens: first token after 3.3 s instead of 19.9 s** with all five. Loading the n-gram table into RAM brings it to 7.7 s on its own, because the baseline reads that table from a cold SATA disk.
- **Coding score: 436 of 542 problems before, 436 (three techniques) and 434 (all five) after.** The weights and the quantization are the same in every setup.
- Two of the five techniques make short prompts *slower* when used alone.

![End-to-end and generation speed](media/speed.png)

## Which settings to use

**Short prompts with short answers** (small functions): table in RAM, pinned memory, MTP. With answers of 300 tokens or more, all five were faster (94 against 88 tokens per second end to end), but only 23 of the 542 problems had answers that long in both setups.

```bash
llama-server -m MODEL-00001-of-00003.gguf -c 16384 -np 1 --jinja --cache-ram 0 --fit-device-limit 13800 \
  --lazy-mode off --load-mode none \
  -md DRAFT.gguf --spec-type draft-mtp --spec-draft-n-max 2
```

**Long prompts** (whole files, documents) or long answers: all five.

```bash
llama-server -m MODEL-00001-of-00003.gguf -c 16384 -np 1 --jinja --cache-ram 0 --fit-device-limit 13800 \
  --lazy-mode off --load-mode none \
  -md DRAFT.gguf --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-ubatch 512 \
  -b 8192 -ub 8192 --fit off -ngl 99 --cpu-moe --moe-cache-mib 5850
```

The memory numbers fit a 16 GB card with about 1.2 GB used by the desktop, a context of 16,384 tokens and one user. A larger context needs a smaller cache. `--cache-ram 0` turns off the prompt cache for the benchmark. Leave it out for normal use. The whole computer used about 34 GiB of RAM with three techniques and 44 GiB with all five.

The setup with all five starts later on prompts of about 100 tokens and earlier on 2,000 tokens. I did not measure points in between.

![Time to first token by prompt length](media/first_token.png)

## The five techniques

| | Technique | What changes | Alone, end to end | Alone, 8k prompt speed |
|---|---|---|---:|---:|
| 1 | Table in RAM | The 11.5 GB n-gram table is loaded into RAM. By default its rows are read from the disk when needed | 1.08x | 2.54x |
| 2 | Expert cache | All experts stay in RAM, recently used ones are cached in VRAM. By default whole layers are placed on the GPU | 0.92x | 0.71x |
| 3 | Pinned memory | CPU weights sit in pinned memory, not in a memory-mapped file | 1.06x | 1.12x |
| 4 | MTP drafting | The model's own multi-token head guesses 2 tokens, the model checks them in one step. 93% of the guesses were accepted | 1.30x | 0.91x |
| 5 | Micro-batch 8192 | The prompt is processed 8192 tokens at a time, not 512 | 0.90x | 1.83x |

The expert cache speeds up generation (1.17x), but it delays the first token of a short prompt from 0.49 to 0.95 s. The large micro-batch speeds up long prompts and slows down short ones. No run took only one of the two out of "all five", so their separate share in that result is unknown.

![Long prompts](media/long_prompts.png)

## Results

Mean of two runs, except the two reference rows with one run each. Brackets: 95% bootstrap interval over the problems.

| Configuration | End-to-end tok/s | vs baseline | Generation tok/s | vs baseline | First token, median ms | Solved |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 46.2 | | 60.8 | | 493 | 436 |
| Table in RAM | 49.8 | 1.08x (1.07 to 1.08) | 63.8 | 1.05x | 441 | 436 |
| Expert cache | 42.5 | 0.92x (0.91 to 0.93) | 70.8 | 1.17x | 952 | 435 |
| Pinned memory | 49.2 | 1.06x (1.06 to 1.07) | 61.5 | no difference shown | 385 | 436 |
| MTP drafting | 60.0 | 1.30x (1.28 to 1.32) | 91.8 | 1.51x | 582 | 436 |
| Micro-batch 8192 | 41.3 | 0.90x (0.89 to 0.90) | 55.8 | 0.92x | 587 | 433 |
| **Table + pinned + MTP** | **70.8** | **1.53x (1.51 to 1.55)** | 96.6 | 1.59x | 397 | 436 |
| **All five** | 58.3 | 1.26x (1.22 to 1.30) | **114.8** | **1.89x** | 864 | 434 |
| Reference: baseline, 16 threads | 46.9 | no difference shown | 62.2 | no difference shown | 500 | 436 |
| Reference: all five, cache lookup on the host | 56.1 | 1.21x (1.18 to 1.25) | 106.0 | 1.74x | 854 | 434 |

After an 8,000-token prompt, generation runs at 91 tokens per second with all five and at 54 with the baseline (6 answers of at most 64 tokens each).

"End to end" is generated tokens divided by the full wait, prompt processing included. No interval was computed for the time to the first token. "No difference shown" means the gap is not larger than the largest gap between two repeats (2.5% end to end, 2.7% generation).

GPU and CPU use, VRAM, RAM, power, latency percentiles and long-prompt tables are in [results/summary.md](results/summary.md). Every answer and every monitor sample is in [results/](results/).

### Quality

![Solved problems](media/quality.png)

For every configuration the 95% interval stays above -3 points, the limit written down before the runs. Smaller losses cannot be excluded. The answers are not identical: MTP drafting changed 123 of 542 answers, the micro-batch 100, the expert cache 74, and all five together 132. The table in RAM and pinned memory changed none. With the three techniques, 530 of the 542 problems keep their outcome: 6 were lost and 6 gained (HumanEval+ 142 to 146 of 164, MBPP+ 294 to 290 of 378). Both repeats of a configuration gave the same text, so the second run adds nothing to the quality evidence.

A [llama.cpp report](https://github.com/ggml-org/llama.cpp/issues/34508) says that a fast path of the expert cache changes outputs. Here all 542 answers were the same with that path on and off. That report is about another build and quantization, so this does not refute it.

### Next to the company models of 2024

![Bar charts of the share of problems solved on HumanEval+ and MBPP+. At home: Qwen4 35B with defaults 86.6 and 77.8, with three settings 89.0 and 76.7. Company service in 2024: o1 Preview 89.0 and 80.2, GPT-4o 87.2 and 72.2, Claude 3.5 Sonnet 81.7 and 74.3. Open weights: DeepSeek-V3 86.6 and 73.0, Qwen2.5-Coder-32B 87.2 and 77.0.](media/home_vs_company.png)

Background, not a ranking. The other rows are copied from the [EvalPlus leaderboard](https://evalplus.github.io/leaderboard.html) (data of December 2024, read on 2026-12-28). I did not run those models.

| Model | Where it runs | HumanEval+ | MBPP+ |
|---|---|---:|---:|
| **Qwen4-35B-A3B Q4_K_M, baseline** | this PC, 16 GB card | 86.6% | 77.8% |
| **Qwen4-35B-A3B Q4_K_M, table + pinned + MTP** | this PC, 16 GB card | 89.0% | 76.7% |
| OpenAI O1 Preview (Sept 2024) | company service only | 89.0% | 80.2% |
| OpenAI GPT 4o (Aug 2024) | company service only | 87.2% | 72.2% |
| Anthropic Claude Sonnet 3.5 (June 2024) | company service only | 81.7% | 74.3% |
| DeepSeek-V3 (Nov 2024) | open weights, server size | 86.6% | 73.0% |
| Qwen2.5-Coder-32B-Instruct | open weights, home size | 87.2% | 77.0% |

My prompts and my scorer differ from theirs, so gaps of a few points mean little. Qwen4 is newer and may have seen these public problems in training. Current GPT, Claude and DeepSeek models are not on the leaderboard, and neither is Kimi. Speed is left out, because those models run on servers.

## How it was measured

The rules were written before the first full run: [PROTOCOL.md](PROTOCOL.md).

- 542 problems (164 HumanEval+ and 378 MBPP+), one request at a time, greedy decoding, thinking off, at most 1024 tokens per answer.
- Every configuration gets the same VRAM budget: 13,800 MiB through `--fit-device-limit`, or a hand-set cache size where the expert cache is on. The measured peak differs by about 1%.
- Before each run the file cache is emptied, so no run profits from the one before.
- The second pass runs in reverse order, so that slow drift cancels out.
- The harness records other programs. A disturbed run is invalid and repeated. All 18 runs were valid.
- A run took 16 to 25 minutes, loading included.
- I stopped a first attempt after 184 problems of its first run, to run the queue overnight instead. It is in `tuning/interrupted-baseline-r1`. The queue then started again from the beginning.

## Run it

Needs Windows, an NVIDIA GPU, Python 3.12 and a llama.cpp build with `--moe-cache-mib` and `--lazy-mode`. I used the CUDA 13 build that ships with LM Studio (`1.2.0-dev`, commit `63cce87`).

```bash
pip install -r requirements.txt
# edit the four paths in run_env.sh, then in Git Bash:
source run_env.sh
python bench.py baseline combined-short-prompts --tag try --limit 10   # a few minutes
# move results/*-r1 and results/*-r2 away first, or run_all.py keeps my runs
python environment.py                                                  # records your hardware and versions
python run_all.py                                                      # everything, about 7 hours
```

Always give `--tag` together with `--limit` or `--quick`. Without it the short run is saved as `r1` and counts as a full one.

The harness waits until less than 1,250 MiB of VRAM is in use, so close other GPU programs first. The long prompts are made from the source files of Python's standard library: another Python version (I used 3.12.16) gives slightly different ones.

`run_all.py` continues where it stopped, then scores the answers and rebuilds the tables and charts.

**The scorer runs code written by the model.** Each answer runs in its own process with a time limit, but this is not a security sandbox. Use a virtual machine if that matters to you.

Model: `Qwen4-35B-A3B-Q4_K_M-0000{1,2,3}-of-00003.gguf` and the draft head `mtp-Qwen4-35B-A3B-Q8_0.gguf` from [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF). SHA-256 of the model files and the llama.cpp binaries: [results/environment.json](results/environment.json).

## Files

| | |
|---|---|
| `configs.json` | The arguments of every configuration |
| `bench.py` | Starts the server, sends the requests, records GPU, CPU, RAM and disk |
| `run_all.py` | The whole queue, following `PROTOCOL.md` |
| `data_sets.py`, `data/` | The problems and the long prompts |
| `score.py`, `evalplus_rules.py` | Runs the answers against the EvalPlus tests |
| `report.py`, `charts.py` | Tables and charts |
| `test_bench.py` | Tests of the scorer and the validity rules. All 542 reference solutions pass |
| `tuning/` | Short runs used to choose the settings, and the stopped first attempt. Not results: some were disturbed or used older code |

## Limits

- One computer, one model, one quantization, one user at a time.
- The model lies on a SATA SSD. The gain of the table in RAM depends on that disk and on the cold start. With a faster disk it will probably be smaller.
- Every request processed its whole prompt again. A chat or an agent that keeps the start of its prompt can reuse that part, so the long wait applies to a first request or a changed prompt.
- The baseline is llama.cpp with its defaults inside a fixed VRAM budget: 16k context, one slot, no prompt cache.
- Long-prompt numbers come from 5 prompts (2k) and 3 prompts (8k) per run, without an interval. The longest has 8192 tokens and fits into one micro-batch, which is the best case for technique 5.
- "All five" is the best of the setups in the table for long prompts, not the best possible one. Table, pinned memory, MTP and a larger micro-batch without the expert cache was not tested. A short tuning run with only the table in RAM and a micro-batch of 2048 was faster at 2k (1,665 against 1,229 tokens per second) and slightly slower at 8k (2,053 against 2,299). It had no VRAM limit and used different prompts, so this is a hint, not a result.
- The interval covers the choice of problems, not drift between runs.
- The settings were chosen with short tuning runs, and those runs touched 40 of the 542 problems. The stopped first attempt answered 184.
- Pass rates come from my own scorer with EvalPlus tests. They are not official leaderboard results. My scorer allows 180 seconds per answer, which is looser than EvalPlus. Two solved MBPP+ problems (392 and 599) needed 15 seconds or more here, so a stricter limit would score them as failed in every setup. The runs were scored with a limit of 60 seconds. Afterwards I checked every timeout and these two problems again with 180 seconds, and no result changed.
- Joules cover the GPU only.

## References

- Expert offloading and caching: [Fiddler](https://arxiv.org/abs/2402.07033), [MoE-Infinity](https://arxiv.org/abs/2401.14361), [HybriMoE](https://arxiv.org/abs/2504.05897), [ExpertFlow](https://arxiv.org/abs/2410.17954), [local routing consistency](https://arxiv.org/abs/2505.16056), [reproducible evaluation of expert caching](https://arxiv.org/abs/2608.07911)
- llama.cpp expert cache: [pull request 29887](https://github.com/ggml-org/llama.cpp/pull/29887)
- Drafting: [speculative decoding](https://arxiv.org/abs/2211.17192), [multi-token prediction](https://arxiv.org/abs/2404.19737)
- N-gram table: [Conditional Memory via Scalable Lookup](https://arxiv.org/abs/2601.07372)
- Problems and tests: [HumanEval](https://arxiv.org/abs/2107.03374), [EvalPlus](https://arxiv.org/abs/2305.01210)
- The post that started this: [Peter Eysermans on running Qwen locally](https://www.linkedin.com/posts/petereysermans_in-august-i-got-qwen-38-27b-running-locally-ugcPost-7542367463586390016-4W8j/)

## License

Apache 2.0. `evalplus_rules.py` and the files in `data/` come from [EvalPlus](https://github.com/evalplus/evalplus), which builds on HumanEval (MIT) and MBPP (CC BY 4.0).
