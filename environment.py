"""Write results/environment.json: hardware, versions and SHA-256 of the model files and the llama.cpp binaries."""
import hashlib
import json
import os
import platform
import subprocess
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

from bench import HERE, env_path, hardware


def sha256(path):
    with open(path, "rb") as f:
        return path.name, hashlib.file_digest(f, "sha256").hexdigest()


if __name__ == "__main__":
    first = Path(env_path("MODEL_GGUF"))
    files = sorted(first.parent.glob(first.name.replace("00001-of", "*-of"))) + [Path(env_path("DRAFT_GGUF"))]
    binary = Path(env_path("LLAMA_SERVER"))
    files += [binary, *sorted(binary.parent.glob("*.dll"))]
    path = os.pathsep.join(filter(None, [os.environ.get("LLAMA_DLLS"), os.environ["PATH"]]))
    server = subprocess.run([env_path("LLAMA_SERVER"), "--version"], capture_output=True, text=True, env=os.environ | {"PATH": path})
    with ThreadPoolExecutor() as pool:
        hashes = dict(pool.map(sha256, files))
    info = {"hardware": hardware(), "llama_server": (server.stdout + server.stderr).strip().splitlines(),
            "python": platform.python_version(), "packages": {p: version(p) for p in ("psutil", "nvidia-ml-py", "requests", "numpy", "matplotlib")}, "sha256": hashes}
    (HERE / "results" / "environment.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))
