"""Run the reviewed external controls through the private experiment ledger on cuda5."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import socket
from statistics import mean, median, quantiles
import subprocess
import sys
import time

from common import BOUNDARY, EXP, PROTOCOL as P, ROOT, digest, git, new_json


def check(condition, message):
    if not condition:
        raise ValueError(message)


def one_batch_spec(arm, stage, timing, args, builds, commit):
    p = P["runtime"][arm]
    rounds, warmups = (P["rounds"], P["warmups"]) if timing else (1, 0)
    cfg = dict(p["config"], repeats=rounds)
    files = {key: args.output / (stage + suffix) for key, suffix in
             (("batch", ".csv"), ("top", ".top.tsv"), ("validation", ".domain.json"))}
    roles = ["queries", "oracle", "split", "gsp"]
    if arm == "G":
        cfg.update(warmup_rounds=warmups, cpu_affinity=str(args.cpu),
                   index_path=str(args.gsp), queries_path=str(args.queries),
                   reference_path=str(args.oracle), adapter_sha256=builds[arm]["adapter_sha256"])
        driver = [args.gs_python, EXP / "code/gpusparse_batch.py", "--native-repo", args.upstream,
                  "--index", args.gsp, "--queries", args.queries, "--reference", args.oracle,
                  "--csv", files["batch"], "--top", files["top"], "--validation", files["validation"]]
    else:
        roles += ["pisa", "bmp_index"]
        cfg.update(warmups=warmups, cpu=args.cpu, index=str(args.bmp_index), queries_path=str(args.pisa))
        files.update(samples=args.output / f"{stage}.samples.tsv",
                     monitoring=args.output / f"{stage}.internal-monitor.tsv",
                     memory=args.output / f"{stage}.memory.json")
        driver = [builds[arm]["binary"], "--index", args.bmp_index, "--queries", args.pisa,
                  "--expected-docs", P["docs"], "--expected-vocab", 28679, "--expected-nnz", 1049282186,
                  "--expected-queries", P["queries"], "--cpu", args.cpu, "--k", P["k"], "--block-size", 32,
                  "--batch-csv", files["batch"], "--results", files["top"],
                  "--validation", files["validation"], "--samples", files["samples"],
                  "--monitoring", files["monitoring"], "--memory-report", files["memory"]]
    driver += ["--warmups", warmups, "--repeats", rounds]
    spec = dict(title=f"Batch-500 external control {stage}", owner="unassigned", split="calibration",
                question="How long does the same prepared top-10 workload take on each external control?",
                hypothesis="Exact chunked GPUSparse will finish before the serial one-core BMP control.",
                motivation="Extend the completed A/B comparison to strong measured canonical external controls.",
                expected=cfg, behavior=p["behavior"], timing_boundary=BOUNDARY if timing else "Correctness only",
                build=builds[arm], source_commit=commit, parent_source_commit=P["base"],
                inputs=[dict(role=role, path=str(getattr(args, role)), sha256=P["input_sha256"][role])
                        for role in roles],
                correctness_rule="All 500 ordered top-10 ID and integer score lists equal the CPU oracle per round.",
                analysis_plan="Measure one wall time per full workload. Compare A/B only descriptively across sessions.",
                success_rule="Every executed stage passes the runtime gate, exactness and resource eligibility.",
                failure_rule="Stop and preserve any failure or contention before requesting a reviewed retry.",
                next_if_null="Retain and report the result with its resource and semantics scope.")
    return spec, files, list(map(str, driver))


def rows(path, sep=","):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream, delimiter=sep)


def oracle(path, qids):
    wanted = {}
    for row in rows(path, "\t"):
        key = (row["query_id"], int(row["rank"]))
        check(key not in wanted, "Repeated oracle row")
        wanted[key] = (int(row["original_id"]), int(row["score"]))
    check(len(wanted) == 5000, "Oracle length mismatch")
    return [(qid, rank, *wanted[qid, rank]) for qid in qids for rank in range(1, 11)]


def validate(files, expected, arm, rounds, warmups):
    timings = iter(rows(files["batch"]))
    top = iter(rows(files["top"], "\t"))
    measured = []
    docfield = "original_id" if arm == "G" else "document_id"
    count = 0
    for phase, total in (("warmup", warmups), ("measured", rounds)):
        for rnd in range(total):
            row = next(timings)
            check((row["phase"], int(row["round"]), int(row["batch_index"]), int(row["batch_size"]))
                  == (phase, rnd, 0, 500), "Incorrect timing batch")
            ms = float(row["batch_wall_ms"])
            check(math.isfinite(ms) and ms > 0, "Invalid batch wall time")
            if phase == "measured":
                measured.append(ms)
            for answer in expected:
                row = next(top)
                actual = (row["query_id"], int(row["rank"]), int(row[docfield]), int(row["score"]))
                check((row["phase"], int(row["round"]), actual) == (phase, rnd, answer),
                      f"Oracle mismatch in {phase}/{rnd}: {actual} vs {answer}")
                count += 1
    check(next(timings, None) is None and next(top, None) is None, "Unexpected trailing rows")
    return measured, count


def smi(fields, kind="gpu"):
    return subprocess.check_output(["nvidia-smi", "-i", P["gpu_uuid"], f"--query-{kind}={fields}",
                                    "--format=csv,noheader,nounits"], text=True, timeout=15).strip()


def status_value(file, name):
    with open(file, encoding="ascii") as stream:
        return int(next(line.split()[1] for line in stream if line.startswith(name + ":")))


def cpu_ticks(cpu):
    with open("/proc/stat", encoding="ascii") as stream:
        return sum(map(int, next(line.split()[1:4] for line in stream if line.startswith(f"cpu{cpu} "))))


def child_stat(pid):
    base = Path(f"/proc/{pid}")
    try:
        children = (base / f"task/{pid}/children").read_text().split()
        if len(children) != 1:
            return None
        child = int(children[0])
        line = Path(f"/proc/{child}/stat").read_text().rsplit(")", 1)[1].split()
        return child, int(line[11]) + int(line[12])
    except FileNotFoundError:
        return None


def sample(arm, pid, cpu):
    value = dict(now=time.time(), monotonic=time.monotonic(), core=cpu_ticks(cpu))
    child = child_stat(pid)
    if child:
        value.update(child=child[0], child_ticks=child[1])
        if arm == "C":
            try:
                value["swap_kib"] = status_value(f"/proc/{child[0]}/status", "VmSwap")
            except (FileNotFoundError, StopIteration):
                pass
    if arm == "G":
        contexts = {}
        for row in csv.reader(smi("pid,used_memory", "compute-apps").splitlines()):
            process, mib = map(int, row)
            try:
                own = os.getpgid(process) == pid
            except ProcessLookupError:
                own = False
            contexts[process] = (own, mib)
        value["foreign"] = [key for key, (own, _) in contexts.items() if not own]
        value["gpu_own_mib"] = sum(mib for own, mib in contexts.values() if own)
    return value


def admit(arm, cpu, monitor):
    until = time.monotonic() + 4 * 3600
    while time.monotonic() < until:
        tick, start = cpu_ticks(cpu), time.monotonic()
        time.sleep(5)
        busy = (cpu_ticks(cpu) - tick) / ((time.monotonic() - start) * os.sysconf("SC_CLK_TCK"))
        sampled = dict(admission=True, now=time.time(), core_other=busy)
        if arm == "G":
            sampled.update(gpu_free_mib=int(smi("memory.free")), gpu_contexts=smi("pid", "compute-apps").splitlines())
            adequate = sampled["gpu_free_mib"] >= 10500 and not sampled["gpu_contexts"]
        else:
            sampled["host_available_kib"] = status_value("/proc/meminfo", "MemAvailable")
            adequate = sampled["host_available_kib"] >= 30 * 1024 * 1024
        print(json.dumps(sampled), file=monitor, flush=True)
        if adequate and busy <= 0.05:
            return
        time.sleep(30)
    raise RuntimeError(f"Timed out waiting for {arm} resources")


def execute(arm, stage, argv, args):
    env = dict(os.environ, OMP_NUM_THREADS="1", RAYON_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES=P["gpu_uuid"] if arm == "G" else "",
               TRITON_CACHE_DIR=str(args.output / "triton-cache"), PYTHONOPTIMIZE="")
    log = args.output / (stage + ".runner.log")
    samples, other, errors = [], [], []
    with log.open("x", encoding="utf-8") as output, (args.output / f"{stage}.monitor.jsonl").open("x") as mon:
        admit(arm, args.cpu, mon)
        proc = subprocess.Popen(["taskset", "-c", str(args.cpu), *argv], cwd=ROOT,
                                stdout=output, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        while proc.poll() is None:
            try:
                current = sample(arm, proc.pid, args.cpu)
                if samples and "child" in current and current["child"] == samples[-1].get("child"):
                    prev = samples[-1]
                    denominator = (current["monotonic"] - prev["monotonic"]) * os.sysconf("SC_CLK_TCK")
                    current["other_core_fraction"] = max(0, (current["core"] - prev["core"])
                                                          - (current["child_ticks"] - prev["child_ticks"])) / denominator
                    other.append(current["other_core_fraction"])
                samples.append(current)
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                current = {"sample_error": str(error)}
                errors.append(current)
            print(json.dumps(current), file=mon, flush=True)
            time.sleep(0.5)
        if proc.returncode:
            raise RuntimeError(f"Research runner failed; see {log}")
    check(not errors and other and mean(other) <= 0.05, f"Ineligible pinned CPU measurements: {stage}")
    if arm == "G":
        check(all(not row["foreign"] for row in samples) and any(row["gpu_own_mib"] > 0 for row in samples),
              f"Ineligible GPU occupancy: {stage}")
    else:
        swaps = [row["swap_kib"] for row in samples if "swap_kib" in row]
        check(swaps and max(swaps) <= 1024 * 1024, f"Missing samples or BMP used more than 1 GiB of swap: {stage}")
    receipt = json.loads(log.read_text(encoding="utf-8"))
    check(receipt["payload"]["status"] == "EXECUTED", f"Missing successful research receipt: {stage}")
    return receipt["id"], max((row.get("gpu_own_mib", 0) for row in samples), default=0)


def gpusparse_build(a, commit):
    from common import PREVIOUS_GS
    adapter = EXP / "code/gpusparse_batch.py"
    interpreter_probe = (
        "import json,sys,torch,triton,numpy,scipy;"
        "print(json.dumps(dict(prefix=sys.prefix,base_prefix=sys.base_prefix,"
        "torch_version=torch.__version__,triton_version=triton.__version__,"
        "numpy_version=numpy.__version__,scipy_version=scipy.__version__,"
        "torch_cuda_version=torch.version.cuda)))"
    )
    interpreter_env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    interpreter_state = json.loads(subprocess.check_output(
        [str(a.gs_python), "-c", interpreter_probe], env=interpreter_env, text=True, timeout=60))
    check(interpreter_state["prefix"] != interpreter_state["base_prefix"],
          "GPUSparse Python must enter its virtual environment")
    gp_config = P["runtime"]["G"]["config"]
    for key in ("torch_version", "triton_version", "numpy_version", "scipy_version", "torch_cuda_version"):
        check(interpreter_state[key] == gp_config[key], f"GPUSparse dependency drift: {key}")
    gp = dict(source_commit=commit, interpreter=str(a.gs_python), binary_sha256=digest(a.gs_python),
              adapter_sha256=digest(adapter), parent_sha256=digest(PREVIOUS_GS / "gs_batch.py"),
              interpreter_state=interpreter_state,
              dependency_pins={key: value for key, value in P["runtime"]["G"]["config"].items()
                               if key.endswith("_version") or key.startswith("native_")})
    return gp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gsp", "queries", "oracle", "split", "runner", "output"):
        parser.add_argument("--" + name, type=lambda value: Path(value).resolve(), required=True)
    # Executing the resolved target of a venv symlink bypasses pyvenv.cfg.
    parser.add_argument("--gs-python", type=lambda value: Path(os.path.abspath(value)))
    for name in ("bmp-index", "pisa", "bmp-build", "upstream"):
        parser.add_argument("--" + name, type=lambda value: Path(value).resolve())
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--gpu-only", action="store_true", help="Defer the CPU control")
    selection.add_argument("--cpu-only", action="store_true", help="Time only the guarded CPU BMP control")
    parser.add_argument("--cpu", required=True, type=int, choices=(6,))
    a = parser.parse_args()
    check(a.gpu_only or all((a.bmp_index, a.pisa, a.bmp_build)), "Missing required BMP inputs")
    check(a.cpu_only or all((a.gs_python, a.upstream)), "GPUSparse interpreter and upstream required")
    check(socket.gethostname().split(".")[0] == P["host"], "Expected cuda5")
    check(git("branch", "--show-current") == "exp/vaibhav/2026-12-02-batch500-external-controls",
          "Expected the committed experiment branch")
    check(not git("status", "--porcelain", "-uno"), "Commit the experiment before measuring")
    check(a.runner.is_file() and (ROOT / "research/policy.json").is_file(), "Missing private runner or policy")
    check(re.fullmatch(r"[A-Za-z0-9_-]+", a.output.name), "Use a ledger-safe run directory name")
    check(a.output.parent == ROOT / "results" / EXP.name, "Expected the canonical experiment results path")
    for role, wanted in P["input_sha256"].items():
        if a.gpu_only and role in {"bmp_index", "pisa"}:
            continue
        check(digest(getattr(a, role)) == wanted, f"Input hash mismatch: {role}")
    qids = [line.split("\t", 1)[0] for line in a.queries.read_text().splitlines()]
    check(len(qids) == len(set(qids)) == 500, "Bad query membership")
    with a.split.open(newline="", encoding="utf-8") as stream:
        selected = [row["query_id"] for row in csv.DictReader(stream, delimiter="\t") if row["split"] == "calibration"]
    check(selected == qids, "Query order differs from the pinned split")
    expected = oracle(a.oracle, qids)
    commit = git("rev-parse", "HEAD")
    builds = {}
    if not a.cpu_only:
        builds["G"] = gpusparse_build(a, commit)
    if not a.gpu_only:
        check(qids == [line.split(":", 1)[0].strip() for line in a.pisa.read_text().splitlines()],
              "Query order differs between the pinned representations")
        bmp = json.loads(a.bmp_build.read_text(encoding="utf-8"))
        check(bmp["source_commit"] == commit and digest(bmp["binary"]) == bmp["binary_sha256"], "Wrong BMP build")
        builds["C"] = bmp
    check(a.cpu in os.sched_getaffinity(0) and len(os.sched_getaffinity(0)) >= 2, "Unavailable scorer CPU")
    os.sched_setaffinity(0, os.sched_getaffinity(0) - {a.cpu})
    a.output.mkdir(parents=True, exist_ok=False)
    ledger = [sys.executable, str(a.runner), "--root", str(ROOT)]
    arms = "C" if a.cpu_only else "G" if a.gpu_only else "GC"
    order = [(f"correct-{arm}", arm, False) for arm in arms]
    order += [(f"pair{i}-{arm}", arm, True) for i, pair in enumerate(P["process_order"], 1)
              for arm in pair if arm in arms]
    archived = {}
    for stage, arm, timing in order:
        print(stage, flush=True)
        identity = "EXP-" + a.output.name + "-" + stage
        spec, files, driver = one_batch_spec(arm, stage, timing, a, builds, commit)
        path = a.output / (stage + ".spec.json")
        new_json(path, spec)
        with (a.output / (stage + ".plan.log")).open("x", encoding="utf-8") as log:
            subprocess.run([*ledger, "plan", str(path), "--id", identity], cwd=ROOT,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        cmd = [*ledger, "run", identity, "--gate-seconds", "1200"]
        for output in files.values():
            cmd += ["--output", str(output)]
        event, peak = execute(arm, stage, [*cmd, "--command", *driver], a)
        durations, count = validate(files, expected, arm, P["rounds"] if timing else 1,
                                    P["warmups"] if timing else 0)
        item = dict(run_id=event, rows_checked=count, batch_wall_ms=durations, sampled_peak_gpu_mib=peak)
        new_json(a.output / (stage + ".review-input.json"), item)
        if timing:
            archived[stage] = item
    summary = {}
    for arm in arms:
        durations = [time_ms for key, value in archived.items() if key.endswith("-" + arm)
                     for time_ms in value["batch_wall_ms"]]
        check(len(durations) == len(P["process_order"]) * P["rounds"], f"Incomplete timings: {arm}")
        summary[arm] = dict(batches=len(durations), median_batch_ms=median(durations),
                            p95_batch_ms=quantiles(durations, n=100, method="inclusive")[94],
                            aggregate_qps=500000 * len(durations) / math.fsum(durations))
    if "G" in arms:
        cache = a.output / "triton-cache"
        jit = {path.relative_to(cache).as_posix(): digest(path) for path in sorted(cache.rglob("*"))
               if path.is_file()}
        check(jit, "No Triton JIT artifacts were retained")
        new_json(a.output / "jit-sha256.json", jit)
    new_json(a.output / "summary.json", dict(gpu_only=a.gpu_only, cpu_only=a.cpu_only,
                                            controls=summary, raw_per_process=archived))


if __name__ == "__main__":
    main()
