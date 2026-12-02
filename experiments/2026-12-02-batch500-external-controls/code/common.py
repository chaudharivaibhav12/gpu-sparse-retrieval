"""Pinned paths and file helpers for the whole-batch controls."""

import hashlib
import json
import subprocess
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PROTOCOL = json.loads((EXP / "configs/protocol.json").read_text())
PREVIOUS_GS = ROOT / "experiments/2026-11-23-gpusparse-k1000-batch/code"
PREVIOUS_BMP = ROOT / "experiments/2026-11-20-bmp-guarded-u32"
BOUNDARY = ("Whole resident batch of 500 prepared queries through the final synchronized ordered "
            "numeric top-k in host memory. Excludes index setup, query parsing, validation, and output serialization.")


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def new_json(path, obj):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2)
        stream.write("\n")
