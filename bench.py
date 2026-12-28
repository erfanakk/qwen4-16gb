"""Start llama-server with one configuration, run the fixed workload, save every raw number."""
import argparse
import csv
import hashlib
import json
import os
import platform
import random
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import pynvml
import requests

from data_sets import LONG, WARMUP, coding_prompt, long_prompts, problems

HERE = Path(__file__).parent
PORT = 8099
URL = f"http://127.0.0.1:{PORT}"
MAX_TOKENS = 1024
WINDOW_S = 10  # the CPU time of the other programs is read once per window
MAX_PROGRAMS_CPU = 5  # percent of the whole CPU, mean over a run. Also the limit before the start
MAX_WINDOW_CPU = 15  # a window above this is disturbed
MAX_DISTURBED = 0.05  # largest allowed share of disturbed samples
MAX_VRAM_IN_USE_MIB = 1250  # before the start. The 13.8 GB budget of configs.json needs the rest
MIN_COLD_SHARE = 0.9  # share of the model file that must be out of the RAM cache before the start
MAX_RUN_S = 44 * 60  # loading included. Stops a run and marks it invalid, one minute early so that the last answer ends within 45
MAX_VRAM_PEAK_MIB = 16000  # above this Windows moves GPU memory to RAM, which cost 30% prompt speed in a test
http = requests.Session()
http.trust_env = False  # a system proxy must not sit between the client and the local server


def env_path(name):
    value = os.environ.get(name)
    if not value or not Path(value).exists():
        raise SystemExit(f"Set {name} to an existing file (see README).")
    return value


def command(config):
    """Full llama-server command: shared arguments, then the arguments of this configuration."""
    spec = json.loads((HERE / "configs.json").read_text(encoding="utf-8"))
    chosen = spec["configs"][config]
    args = spec["shared"] + chosen["args"]
    args = [env_path("DRAFT_GGUF") if a == "{draft}" else a for a in args]
    return [env_path("LLAMA_SERVER"), "-m", env_path("MODEL_GGUF"), "--port", str(PORT), *args], chosen.get("env", {})


class Monitor(threading.Thread):
    """Samples GPU, CPU and memory every 0.5 s. `phase` labels each sample."""

    FIELDS = ["t", "phase", "gpu_util", "vram_mib", "gpu_w", "cpu_util", "server_cpu", "other_cpu", "server_ram_mib",
              "server_private_mib", "ram_used_mib", "disk_read_mib", "gpu_temp_c", "gpu_mhz", "programs_cpu"]

    def __init__(self, pid):
        super().__init__(daemon=True)
        self.proc, self.phase, self.rows, self.stop = psutil.Process(pid), "load", [], threading.Event()
        pynvml.nvmlInit()
        self.gpu = pynvml.nvmlDeviceGetHandleByIndex(0)

    def run(self):
        psutil.cpu_percent()
        cores = psutil.cpu_count()
        before, read_at, programs = cpu_seconds(self.proc.pid), time.perf_counter(), 0.0
        while not self.stop.wait(0.5):
            try:
                mem = self.proc.memory_info()
                server_cpu = self.proc.cpu_percent() / cores
            except psutil.NoSuchProcess:
                return
            cpu = psutil.cpu_percent()
            if (passed := time.perf_counter() - read_at) >= WINDOW_S:
                after = cpu_seconds(self.proc.pid)
                programs, before, read_at = round(programs_percent(before, after, passed), 1), after, time.perf_counter()
            self.rows.append([
                round(time.time(), 2), self.phase, pynvml.nvmlDeviceGetUtilizationRates(self.gpu).gpu,
                pynvml.nvmlDeviceGetMemoryInfo(self.gpu).used >> 20,
                round(pynvml.nvmlDeviceGetPowerUsage(self.gpu) / 1000, 1), cpu, round(server_cpu, 1),
                round(max(0, cpu - server_cpu), 1),
                mem.rss >> 20, mem.private >> 20 if hasattr(mem, "private") else "",
                psutil.virtual_memory().used >> 20,
                psutil.disk_io_counters().read_bytes >> 20,
                pynvml.nvmlDeviceGetTemperature(self.gpu, pynvml.NVML_TEMPERATURE_GPU),
                pynvml.nvmlDeviceGetClockInfo(self.gpu, pynvml.NVML_CLOCK_GRAPHICS), programs])

    def programs_cpu(self):
        """CPU use of the other programs while measuring: (mean in percent, share of samples above 15%)."""
        used = [r[self.FIELDS.index("programs_cpu")] for r in self.rows if r[1] not in ("load", "warmup")]
        if not used:
            return 100.0, 1.0  # nothing was recorded, so the run cannot be trusted
        return sum(used) / len(used), sum(x > MAX_WINDOW_CPU for x in used) / len(used)


def cpu_seconds(server_pid=None):
    """CPU seconds used so far by every other program: not the server, this script, the idle process or the kernel.

    Total CPU minus server CPU would also count driver work for the GPU, which differs between configurations.
    """
    used = {}
    for p in psutil.process_iter():
        if p.pid in (0, 4, os.getpid(), server_pid):
            continue
        try:
            t = p.cpu_times()
            used[p.pid, p.create_time()] = t.user + t.system
        except psutil.Error:
            pass
    return used


def programs_percent(before, after, seconds):
    """Percent of the whole CPU used between two cpu_seconds() readings. A new program counts from its start."""
    return 100 * sum(max(0, s - before.get(k, 0)) for k, s in after.items()) / seconds / psutil.cpu_count()


def ask(prompt, max_tokens):
    """One streamed greedy request. TTFT and latency are measured by the client."""
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": 0,
            "seed": 42, "stream": True, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
    start, first, text, timings, finish = time.perf_counter(), None, [], None, None
    with http.post(f"{URL}/v1/chat/completions", json=body, stream=True, timeout=900) as reply:
        reply.raise_for_status()
        for line in reply.iter_lines():
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            timings = chunk.get("timings") or timings
            for choice in chunk.get("choices", []):
                finish = choice.get("finish_reason") or finish
                if piece := choice["delta"].get("content"):
                    first = first or time.perf_counter()
                    text.append(piece)
    end = time.perf_counter()
    if first is None or timings is None:
        raise RuntimeError("the server sent no text or no timings")
    return {"ttft_s": first - start, "latency_s": end - start, "finish": finish, "text": "".join(text), **timings}


def drop_file_cache():
    """Push cached files out of RAM by filling the free memory for a moment. Needs no admin rights.

    Without this the baseline gets faster after every earlier run that read the n-gram table.
    3 GiB stay free, so that running programs are not swapped out.
    """
    size = psutil.virtual_memory().available - 3 * 2**30
    if size > 0:
        np.empty(size, dtype=np.uint8)[::4096] = 1


def cold_share(samples=300):
    """Share of random 4 KiB reads in the largest model file that come from the disk, not from RAM."""
    first = Path(env_path("MODEL_GGUF"))
    big = max(first.parent.glob(first.name.replace("00001-of", "*-of")), key=lambda f: f.stat().st_size)
    rng, slow = random.Random(time.time_ns()), 0
    with open(big, "rb", buffering=0) as f:
        for _ in range(samples):
            f.seek(rng.randrange(big.stat().st_size // 4096) * 4096)
            began = time.perf_counter()
            f.read(4096)
            slow += time.perf_counter() - began > 40e-6
    return slow / samples


def start_server(config, log_path):
    cmd, env = command(config)
    if http_ok():
        raise RuntimeError(f"Port {PORT} is already in use.")
    log = open(log_path, "wb")
    began = time.perf_counter()
    # The CUDA and OpenMP DLLs of a packaged build may live in another folder.
    path = os.pathsep.join(filter(None, [os.environ.get("LLAMA_DLLS"), os.environ["PATH"]]))
    server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=os.environ | env | {"PATH": path})
    monitor = Monitor(server.pid)
    monitor.start()
    while not http_ok():
        if server.poll() is not None:
            raise RuntimeError(f"llama-server stopped, see {log_path}")
        if time.perf_counter() - began > 600:
            server.kill()
            raise RuntimeError("llama-server was not ready after 10 minutes")
        time.sleep(0.25)
    return server, monitor, time.perf_counter() - began, cmd, env


def http_ok():
    try:
        return http.get(f"{URL}/health", timeout=2).ok
    except requests.RequestException:
        return False


def hardware():
    pynvml.nvmlInit()
    gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
    return {"cpu": platform.processor(), "threads": psutil.cpu_count(), "ram_gib": round(psutil.virtual_memory().total / 2**30, 1),
            "os": platform.platform(), "gpu": pynvml.nvmlDeviceGetName(gpu), "driver": pynvml.nvmlSystemGetDriverVersion(),
            "pcie": f"gen{pynvml.nvmlDeviceGetMaxPcieLinkGeneration(gpu)} x{pynvml.nvmlDeviceGetCurrPcieLinkWidth(gpu)}"}


def wait_until_quiet(minutes=180):
    """Wait until other programs leave enough VRAM and CPU, so that a queue of runs does not stop."""
    pynvml.nvmlInit()
    gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
    for _ in range(minutes * 2):
        before = cpu_seconds()
        time.sleep(30)
        cpu, vram = programs_percent(before, cpu_seconds(), 30), pynvml.nvmlDeviceGetMemoryInfo(gpu).used >> 20
        if cpu <= MAX_PROGRAMS_CPU and vram <= MAX_VRAM_IN_USE_MIB:
            return vram
        print(f"waiting: other programs use {cpu:.1f}% CPU and {vram} MiB VRAM", flush=True)
    raise RuntimeError("the computer did not become quiet")


def run(config, name, limit=None, quick=False):
    vram_before = wait_until_quiet()
    out = HERE / "results" / name
    if out.exists():
        raise RuntimeError(f"{out} exists, use another --tag")  # never overwrite an earlier run
    for _ in range(5):
        drop_file_cache()
        cold = cold_share()
        if cold >= MIN_COLD_SHARE:
            break
    else:
        raise RuntimeError(f"only {cold:.0%} of the model file is out of the RAM cache")
    out.mkdir(parents=True)
    began, too_long = time.perf_counter(), False
    server, monitor, load_s, cmd, env = start_server(config, out / "server.log")
    try:
        monitor.phase = "warmup"
        warm = [ask(p, 256) for p in WARMUP]
        phases = {"warmup": warm}
        for label in LONG:
            monitor.phase = label
            phases[label] = [ask(p, 64) for p in long_prompts(label)]
        if not quick:
            monitor.phase = "coding"
            with open(out / "coding.jsonl", "w", encoding="utf-8") as f:
                for p in problems()[:limit]:
                    if time.perf_counter() - began > MAX_RUN_S:
                        too_long = True
                        break
                    row = {"task_id": p["task_id"], **ask(coding_prompt(p), MAX_TOKENS)}
                    f.write(json.dumps(row) + "\n")
                    f.flush()
    finally:
        ended = time.time()
        monitor.stop.set()
        monitor.join()
        server.terminate()
        server.wait(60)
        with open(out / "monitor.csv", "w", newline="") as f:
            csv.writer(f).writerows([Monitor.FIELDS, *monitor.rows])
    (out / "probes.json").write_text(json.dumps(phases, indent=1), encoding="utf-8")
    vram_peak = max(r[Monitor.FIELDS.index("vram_mib")] for r in monitor.rows)
    programs, disturbed = monitor.programs_cpu()
    checks = {"other programs used the CPU": disturbed > MAX_DISTURBED or programs > MAX_PROGRAMS_CPU,
              "monitor stopped early": ended - monitor.rows[-1][0] > 10,
              "too much VRAM in use": vram_peak > MAX_VRAM_PEAK_MIB,
              "longer than 45 minutes": too_long}
    meta = {"config": config, "cold_share_at_start": round(cold, 3), "vram_before_mib": vram_before,
            "vram_peak_mib": vram_peak, "programs_cpu_mean": round(programs, 1), "disturbed_share": round(disturbed, 3),
            "valid": not any(checks.values()), "invalid_because": [k for k, bad in checks.items() if bad],
            "load_s": round(load_s, 1), "wall_s": round(time.perf_counter() - began, 1),
            "args": cmd[3:], "env": env,
            "code_sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in ("bench.py", "configs.json", "data_sets.py")},
            "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "hardware": hardware()}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    def rate(rows, kind):
        return sum(r[f"{kind}_n"] for r in rows) / sum(r[f"{kind}_ms"] for r in rows) * 1000
    print(f"{name}: load {load_s:.0f}s wall {meta['wall_s']:.0f}s warmup {rate(warm[1:], 'predicted'):.1f} tok/s | "
          + " | ".join(f"{k} {rate(phases[k], 'prompt'):.0f} pp tok/s, TTFT {sorted(r['ttft_s'] for r in phases[k])[len(phases[k]) // 2]:.2f}s"
                       for k in LONG)
          + f" | peak VRAM {vram_peak} MiB | other programs {programs:.1f}% CPU, disturbed {disturbed:.1%}"
          + ("" if meta["valid"] else f" INVALID: {meta['invalid_because']}"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configs", nargs="+", help="names from configs.json, run one after another")
    parser.add_argument("--tag", default="r1", help="suffix of the results folder")
    parser.add_argument("--limit", type=int, help="only the first N coding problems")
    parser.add_argument("--quick", action="store_true", help="skip the coding problems (for tuning)")
    a = parser.parse_args()
    failed = []
    for c in a.configs:
        try:
            run(c, f"{c}-{a.tag}", a.limit, a.quick)
        except Exception as e:  # keep the queue going, the folder of the failed run has no meta.json
            failed.append(c)
            print(f"{c}-{a.tag} FAILED: {e}", flush=True)
    raise SystemExit(f"failed: {failed}" if failed else 0)
