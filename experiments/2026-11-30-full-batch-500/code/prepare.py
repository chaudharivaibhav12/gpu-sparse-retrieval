"""Generate the exact research.py specs and argv after building on the benchmark host."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PROTOCOL = json.loads((EXP / "configs/protocol.json").read_text(encoding="utf-8"))
BOUNDARY = ("One complete resident batch of 500 prepared queries, from host query packing and launch "
            "through the last synchronized canonical top-k in pinned host memory. Excludes index setup, "
            "pruning-statistics reads, validation and serialization.")
BENCHMARK = "Matched comparison of the submitted scorer algorithms with one CUDA stream per query."


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def write_new(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
        file.write("\n")


def make_stage(arm, label, timing, paths, binary, build, cpu, output, runner):
    p = PROTOCOL
    parent = p["runtime"][arm]
    index = paths["index_" + arm.lower()]
    verify = 0 if timing else (2 if arm == "A" else 1)
    rounds, warmups = (p["rounds"], p["warmups"]) if timing else (1, 0)
    expected = dict(parent["config"], index_path=str(index), queries_path=str(paths["queries"]),
                    cpu_affinity=str(cpu), verify_scores=verify, repeats=rounds, warmup_rounds=warmups)
    inputs = {key: paths[key] for key in ("queries", "oracle", "split")}
    inputs["range_index"] = index
    if arm == "B" and verify:
        inputs["forward_index"] = paths["gsp"]
    index_key = "index_" + arm.lower()
    pins = dict(p["input_sha256"], range_index=p["input_sha256"][index_key],
                forward_index=expected["source_gsp_sha256"])
    spec = dict(title=f"Full batch 500 {label}", question=BENCHMARK,
                hypothesis="W256 pruning may retain its top-10 advantage under concurrent execution.",
                motivation="Existing results measured A and B at different depths or smaller batch sizes.",
                owner="unassigned", expected=expected, behavior=parent["behavior"],
                success_rule="Canonical answers pass and all accepted process pairs are eligible.",
                failure_rule="Stop on any correctness, gate, or build failure. Keep contaminated attempts.",
                next_if_null="Report the observed throughput, completion latency and memory tradeoff.",
                split="calibration", timing_boundary=BOUNDARY if timing else "Correctness only",
                inputs=[dict(role=role, path=str(path), sha256=pins[role])
                        for role, path in inputs.items()],
                build=build, parent_source_commit=p["source_base"],
                parent_receipts=p["parent_receipts"],
                correctness_rule="Every ordered ID and score matches the pinned exhaustive CPU oracle. "
                                 "Check poisoned device slots before timing; B also checks host schedule.",
                analysis_plan="Paired process medians, whole-batch QPS, completion percentiles and "
                              "sampled process GPU memory. No inference over new queries.")
    times, top = output / (label + ".csv"), output / (label + ".tsv")
    common = [binary, index, paths["queries"], times, top, p["batch"], p["k"], 0, verify,
              rounds, warmups, 256]
    driver = common + (["streams", p["batch"], "-", 1] if arm == "A" else
                       [256, paths["gsp"] if verify else "-", 64, "streams", p["batch"], "two-halves"])
    spec_path = output / (label + ".spec.json")
    stage_id = f"EXP-BATCH500-{output.name}-{label}"
    ledger = ["python3", runner, "--root", ROOT]
    return spec, dict(id=stage_id, arm=arm, timing=timing, expected=expected, csv=str(times), top=str(top),
                      plan=list(map(str, ledger + ["plan", spec_path, "--id", stage_id])),
                      run=list(map(str, ledger + ["run", stage_id, "--gate-seconds", 900, "--output", times,
                                                  "--output", top, "--command", *driver])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index-a", "index-b", "queries", "oracle", "split", "gsp", "runner", "build-dir", "output"):
        parser.add_argument("--" + name, type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--cpu", type=int, required=True)
    arg = parser.parse_args()
    commit = git("rev-parse", "HEAD")
    branch = git("branch", "--show-current")
    if branch != "exp/vaibhav/2026-11-30-full-batch-500" or git("status", "--porcelain", "-uno"):
        raise ValueError("Check out the committed experiment branch on a clean tracked tree")
    if subprocess.run(["git", "merge-base", "--is-ancestor", PROTOCOL["source_base"], commit],
                      cwd=ROOT, check=False).returncode:
        raise ValueError("Expected the experiment commit to descend from submitted main")
    if not arg.runner.is_file() or not (ROOT / "research/policy.json").is_file():
        raise ValueError("Install the private research runner and policy before preparing specs")
    paths = vars(arg)
    for key, pin in PROTOCOL["input_sha256"].items():
        if sha256(paths[key]) != pin:
            raise ValueError(f"Input hash mismatch: {key}")
    if sha256(arg.gsp) != PROTOCOL["runtime"]["A"]["config"]["source_gsp_sha256"]:
        raise ValueError("Forward index hash mismatch")
    builds = json.loads((arg.build_dir / "provenance.json").read_text(encoding="utf-8"))
    fixtures = json.loads((arg.build_dir / "fixtures-passed.json").read_text(encoding="utf-8"))
    if fixtures != dict(source_commit=commit, suites=3):
        raise ValueError("The current source must pass all three GPU fixture suites")
    for arm, name in (("A", "cuda_range_v3_batch"), ("B", "cuda_range_prune_tmb")):
        binary = arg.build_dir / name
        entry = builds[arm]
        if entry["source_commit"] != commit or entry["binary_sha256"] != sha256(binary):
            raise ValueError(f"Build provenance mismatch for {arm}")
    arg.output.mkdir(parents=True, exist_ok=False)
    stages = []
    order = [(arm, f"correct-{arm}", False) for arm in "AB"]
    order += [(arm, f"pair{pair}-{arm}", True)
              for pair, sequence in enumerate(PROTOCOL["process_pairs"], 1) for arm in sequence]
    for arm, label, timing in order:
        name = "cuda_range_v3_batch" if arm == "A" else "cuda_range_prune_tmb"
        spec, stage = make_stage(arm, label, timing, paths, arg.build_dir / name,
                                 builds[arm], arg.cpu, arg.output, arg.runner)
        write_new(arg.output / (label + ".spec.json"), spec)
        stages.append(stage)
    write_new(arg.output / "stages.json",
              dict(source_commit=commit, cpu=arg.cpu, queries=str(arg.queries), oracle=str(arg.oracle),
                   uuid=PROTOCOL["runtime"]["A"]["config"]["gpu_uuid"], stages=stages))


if __name__ == "__main__":
    main()
