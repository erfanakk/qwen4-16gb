"""Run the whole benchmark by the rules in PROTOCOL.md, then score it. Start it again to continue after an interruption."""
import json
import subprocess
import sys

from bench import HERE, run

CONFIGS = list(json.loads((HERE / "configs.json").read_text(encoding="utf-8"))["configs"])
REFERENCES = ["baseline-16-threads", "combined-hostlookup"]  # one valid run is enough
MAIN = [c for c in CONFIGS if c not in REFERENCES]


def valid_runs(config):
    metas = (HERE / "results").glob(f"{config}-r[0-9]/meta.json")
    return sum(json.loads(m.read_text(encoding="utf-8"))["valid"] for m in metas)


def attempt(config, tag):
    if (HERE / "results" / f"{config}-{tag}").exists():
        return
    try:
        run(config, f"{config}-{tag}")
    except Exception as e:  # the queue goes on, report.py lists the folder as failed
        print(f"{config}-{tag} FAILED: {e}", flush=True)


if __name__ == "__main__":
    for config in CONFIGS:
        attempt(config, "r1")
    for config in reversed(MAIN):
        attempt(config, "r2")
    for tag in ("r3", "r4"):
        for config in CONFIGS:
            if valid_runs(config) < (1 if config in REFERENCES else 2):
                attempt(config, tag)
    folders = sorted(str(f.parent) for f in (HERE / "results").glob("*-r[0-9]/meta.json"))
    subprocess.run([sys.executable, "score.py", *folders], cwd=HERE, check=True)
    subprocess.run([sys.executable, "report.py"], cwd=HERE, check=True)
    subprocess.run([sys.executable, "charts.py"], cwd=HERE, check=True)
