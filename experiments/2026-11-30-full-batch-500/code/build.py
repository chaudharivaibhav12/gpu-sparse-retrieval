"""Build both arms and run the existing GPU fixtures on an admitted idle cuda5."""

import argparse
from pathlib import Path
import socket
import subprocess

from prepare import PROTOCOL, ROOT, git, sha256, write_new
from run import sample

NAMES = {"A": "cuda_range_v3_batch", "B": "cuda_range_prune_tmb"}


def logged(command, path):
    with path.open("x", encoding="utf-8") as out:
        print(repr(list(map(str, command))), file=out, flush=True)
        subprocess.run(command, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=lambda value: Path(value).resolve())
    parser.add_argument("--nvcc", default="/usr/local/stow/cuda-12.6/bin/nvcc")
    arg = parser.parse_args()
    if socket.gethostname().split(".")[0] != PROTOCOL["host"]:
        raise ValueError("Build and CUDA fixtures are expected on cuda5")
    if git("status", "--porcelain", "-uno"):
        raise ValueError("Commit experiment source before building")
    commit = git("rev-parse", "HEAD")
    parent = git("rev-parse", "HEAD^")
    arg.output.mkdir(parents=True, exist_ok=False)
    logged([arg.nvcc, "--version"], arg.output / "nvcc-version.log")
    logged(["g++", "--version"], arg.output / "gcc-version.log")
    flags = ["-O3", "-lineinfo", "-arch=sm_89", "-std=c++17"]
    provenance = {}
    for arm, name in (*NAMES.items(), ("fixture", "cuda_range_prune_tm")):
        binary = arg.output / name
        command = [arg.nvcc, *flags, "src/" + name + ".cu", "-o", binary]
        log = arg.output / (name + ".build.log")
        logged(command, log)
        provenance[arm] = dict(source_commit=commit, parent=parent, compiler=list(map(str, command)),
                               binary_sha256=sha256(binary), log_sha256=sha256(log))
    tool = arg.output / "range_bitpack_tool"
    logged(["g++", "-O3", "-std=c++17", "src/range_bitpack_tool.cpp", "-o", tool],
           arg.output / "range_bitpack_tool.build.log")
    write_new(arg.output / "provenance.json", provenance)

    uuid = PROTOCOL["runtime"]["A"]["config"]["gpu_uuid"]
    uuid = "GPU-" + "-".join(uuid[low:high] for low, high in
                             ((0, 8), (8, 12), (12, 16), (16, 20), (20, 32)))
    ordinal = subprocess.check_output(["nvidia-smi", "-i", uuid, "--query-gpu=index",
                                       "--format=csv,noheader,nounits"], text=True).strip()
    commands = [
        ["python3", "tests/check_range_v3_batch.py", tool, arg.output / NAMES["A"],
         "--output", arg.output / "fixture-a"],
        ["python3", "tests/check_range_prune_batch.py", tool, arg.output / NAMES["B"],
         "--output", arg.output / "fixture-b"],
        ["python3", "tests/check_two_half_filter.py", "--tool", tool,
         "--scorer", arg.output / "cuda_range_prune_tm", "--batch-scorer", arg.output / NAMES["B"],
         "--output", arg.output / "fixture-halves"],
    ]
    if ordinal != "0":
        raise ValueError(f"Expected cuda5 GPU 0, found {ordinal}")
    for number, command in enumerate(commands, 1):
        pre = sample(uuid)
        write_new(arg.output / f"fixture-{number}.gpu-before.json", pre)
        if pre["foreign"] or pre["free_mib"] < 10500:
            raise RuntimeError("GPU does not meet admission for fixtures")
        logged(["env", "CUDA_DEVICE_ORDER=PCI_BUS_ID", "CUDA_VISIBLE_DEVICES=" + uuid, *command],
               arg.output / f"fixture-{number}.log")
    write_new(arg.output / "fixtures-passed.json", dict(source_commit=commit, suites=len(commands)))


if __name__ == "__main__":
    main()
