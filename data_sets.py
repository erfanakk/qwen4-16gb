"""Prompts: HumanEval+ and MBPP+ for coding, and long code-reading prompts from the standard library."""
import argparse
import ast
import configparser
import gzip
import heapq
import json
import random
import re
import shutil
import tarfile
import textwrap
import zipfile
from pathlib import Path

from evalplus_rules import mbpp_deserialize_inputs

DATA = Path(__file__).parent / "data"
INSTRUCTION = (
    "Complete the following Python function. Reply with one Python code block that contains "
    "the whole function, including the imports it needs, and nothing else.\n\n```python\n{}\n```"
)
MBPP_INSTRUCTION = (
    "Solve this Python task. Reply with one Python code block that contains the whole function, "
    "including the imports it needs, and nothing else.\n\n{}"
)
# Used to warm the caches and to tune flags. None of these is a benchmark problem.
WARMUP = [
    "Write a Python class for an LRU cache with get and put in O(1), with type hints.",
    "Write a Python function that parses an ISO 8601 duration string into a timedelta.",
    "Write a Python function that merges two sorted linked lists, and explain it briefly.",
    "Write a Python script that counts word frequencies in a text file and prints the top 20.",
]

# Characters per prompt and the modules used. About 2,000 and 7,000 to 8,000 tokens.
LONG = {"long_2k": (8000, (heapq, textwrap, ast, shutil, configparser)), "long_8k": (30000, (argparse, tarfile, zipfile))}


def read(name):
    with gzip.open(DATA / name, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def problems():
    """164 HumanEval+ and 378 MBPP+ problems, in a fixed mixed order."""
    mbpp = read("MbppPlus.jsonl.gz")
    for p in mbpp:
        for key in ("base_input", "plus_input"):
            p[key] = mbpp_deserialize_inputs(p["task_id"], p[key])
    items = read("HumanEvalPlus.jsonl.gz") + mbpp
    random.Random(0).shuffle(items)
    return items


def coding_prompt(problem):
    if problem["task_id"].startswith("Mbpp"):
        return MBPP_INSTRUCTION.format(problem["prompt"].strip().strip('"').strip())
    return INSTRUCTION.format(problem["prompt"].strip())


def long_prompts(label):
    """Source files of the Python standard library: real code that is not in the coding problems."""
    size, modules = LONG[label]
    return [f"Read this Python module:\n\n```python\n{Path(m.__file__).read_text(encoding='utf-8')[:size]}\n```\n\n"
            "Name the three most important functions and say what each one does." for m in modules]


def extract_code(text):
    blocks = re.findall(r"```(?:python3?|py)?[ \t]*\n(.*?)(?:```|\Z)", text, re.S | re.I)
    return max(blocks, key=len) if blocks else text
