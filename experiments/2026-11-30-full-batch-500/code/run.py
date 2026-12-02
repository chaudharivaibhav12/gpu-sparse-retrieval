"""Register, monitor and validate the approved CIMS batch study."""

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from prepare import PROTOCOL, ROOT, git, sha256, write_new

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from analyze import oracle_rows, summarize, validate_timings, validate_top


def smi(uuid, field):
    kind = "compute-apps" if field == "pid,used_memory" else "gpu"
    return subprocess.check_output(
        ["nvidia-smi", "-i", uuid, f"--query-{kind}={field}", "--format=csv,noheader,nounits"],
        text=True, timeout=15).strip()


def contexts(uuid):
    rows = smi(uuid, "pid,used_memory").splitlines()
    return {int(pid): int(memory) for pid, memory in csv.reader(rows)}


def sample(uuid, group=None):
    pids = contexts(uuid)
    own = {}
    for pid, memory in pids.items():
        try:
            if group is not None and os.getpgid(pid) == group:
                own[pid] = memory
        except ProcessLookupError:
            pass
    return dict(at=datetime.now(timezone.utc).isoformat(), own=own,
                foreign=sorted(pids.keys() - own.keys()), free_mib=int(smi(uuid, "memory.free")))


def cpu_ticks(core):
    with open("/proc/stat", encoding="ascii") as file:
        row = next(line.split() for line in file if line.startswith(f"cpu{core} "))
    return sum(map(int, row[1:4]))


def process_ticks(pids):
    total = 0
    for pid in pids:
        try:
            stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            total += int(stat[11]) + int(stat[12])
        except FileNotFoundError:
            pass
    return total


def run_stage(stage, config, raw, uuid):
    tag = stage["id"]
    with (raw / (tag + ".plan.log")).open("x") as out:
        subprocess.run(stage["plan"], cwd=ROOT, check=True, stdout=out, stderr=subprocess.STDOUT)
    pre = sample(uuid)
    if pre["foreign"] or pre["free_mib"] < 10500:
        raise RuntimeError(f"cuda5 is occupied or has insufficient free VRAM: {pre}")
    core = config["cpu"]
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid)
    monitor = raw / (tag + ".monitor.jsonl")
    peak, contaminated, previous, cpu_busy = 0, False, None, []
    runner_log = raw / (tag + ".runner.log")
    with monitor.open("x") as log, runner_log.open("x") as out:
        print(json.dumps(dict(admission=pre, cpu=core)), file=log, flush=True)
        before = cpu_ticks(core)
        time.sleep(5)
        fraction = (cpu_ticks(core) - before) / (5 * os.sysconf("SC_CLK_TCK"))
        print(json.dumps(dict(prelaunch_core_busy=fraction)), file=log, flush=True)
        if fraction > 0.05:
            raise RuntimeError(f"Pinned CPU {core} is busy before launch")
        final_admission = sample(uuid)
        print(json.dumps(dict(final_admission=final_admission)), file=log, flush=True)
        if final_admission["foreign"] or final_admission["free_mib"] < 10500:
            raise RuntimeError("GPU no longer meets admission requirements")
        proc = subprocess.Popen(["taskset", "-c", str(core), *stage["run"]], env=environment,
                                cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        while proc.poll() is None:
            try:
                current = sample(uuid, proc.pid)
                peak = max(peak, sum(current["own"].values()))
                contaminated |= bool(current["foreign"])
                scorer_pids = tuple(sorted(current["own"]))
                counters = (time.monotonic(), cpu_ticks(core), process_ticks(scorer_pids), scorer_pids)
                if previous and scorer_pids and scorer_pids == previous[3]:
                    dt = counters[0] - previous[0]
                    other = max(0, (counters[1] - previous[1]) - (counters[2] - previous[2]))
                    current["other_core_fraction"] = other / (dt * os.sysconf("SC_CLK_TCK"))
                    cpu_busy.append(current["other_core_fraction"])
                previous = counters
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                contaminated = True
                current = {"sample_error": str(error)}
            print(json.dumps(current), file=log, flush=True)
            time.sleep(0.5)
        if proc.returncode:
            raise RuntimeError(f"Research runner failed for {tag}. See {out.name}.")
    if contaminated or not peak or not cpu_busy or sum(cpu_busy) / len(cpu_busy) > 0.05:
        raise RuntimeError(f"Resource monitoring rejected {tag}. See {monitor}.")
    receipt = json.loads(runner_log.read_text(encoding="utf-8"))
    if receipt["payload"]["status"] != "EXECUTED" or receipt["payload"]["experiment"] != tag:
        raise RuntimeError(f"Unexpected ledger receipt for {tag}")
    return peak, receipt["id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", type=Path)
    args = parser.parse_args()
    config = json.loads(args.stages.read_text(encoding="utf-8"))
    core = config["cpu"]
    if socket.gethostname().split(".")[0] != PROTOCOL["host"]:
        raise ValueError("This comparison is registered for cuda5 only")
    if git("rev-parse", "HEAD") != config["source_commit"] or git("status", "--porcelain", "-uno"):
        raise ValueError("Source revision or checkout changed after preparation")
    if core not in os.sched_getaffinity(0) or len(os.sched_getaffinity(0)) < 2:
        raise ValueError("The scorer core must be available and the monitor needs a separate CPU")
    os.sched_setaffinity(0, os.sched_getaffinity(0) - {core})
    uuid = "GPU-" + "-".join(config["uuid"][low:high] for low, high in
                             ((0, 8), (8, 12), (12, 16), (16, 20), (20, 32)))
    query_path, oracle_path = Path(config["queries"]), Path(config["oracle"])
    for path, key in ((query_path, "queries"), (oracle_path, "oracle")):
        if sha256(path) != PROTOCOL["input_sha256"][key]:
            raise ValueError(f"{key} changed after preparation")
    query_ids = [line.rstrip("\n").split("\t", 1)[0]
                 for line in query_path.read_text(encoding="utf-8").splitlines()]
    if len(query_ids) != PROTOCOL["batch"] or len(set(query_ids)) != len(query_ids):
        raise ValueError("Expected 500 distinct query IDs in file order")
    oracle = oracle_rows(oracle_path, query_ids, PROTOCOL["k"])
    pairs = [{} for _ in PROTOCOL["process_pairs"]]
    raw = args.stages.parent
    for stage in config["stages"]:
        print(stage["id"], flush=True)
        peak, run_id = run_stage(stage, config, raw, uuid)
        expected = stage["expected"]
        validate_top(Path(stage["top"]), oracle, expected["warmup_rounds"], expected["repeats"])
        stats = validate_timings(Path(stage["csv"]), query_ids, expected)
        stats["sampled_peak_mib"] = peak
        write_new(raw / (Path(stage["csv"]).stem + ".validation.json"),
                  dict(ordered_rows_validated=len(query_ids) * expected["k"] *
                       (expected["warmup_rounds"] + expected["repeats"]), sampled_peak_mib=peak,
                       ledger_run_id=run_id))
        if stage["timing"]:
            number = int(Path(stage["csv"]).stem.split("-")[0].removeprefix("pair"))
            pairs[number - 1][stage["arm"]] = stats
    write_new(raw / "summary.json", summarize(pairs, PROTOCOL["batch"]))


if __name__ == "__main__":
    main()
