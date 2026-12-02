"""Materialize the byte-pinned guarded U32 BMP with a single added batch stopwatch."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from common import PREVIOUS_BMP, PROTOCOL, digest, git, new_json


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError("BMP parent source no longer has the reviewed instrumentation anchor")
    return text.replace(old, new)


def instrument(source):
    source = replace(source, "    #[structopt(long)] monitoring: PathBuf,",
                     "    #[structopt(long)] monitoring: PathBuf,\n    #[structopt(long)] batch_csv: PathBuf,")
    source = replace(source, '"mode":"bmp-resident-score-width"',
                     '"mode":"bmp-guarded-u32-batch","batch_size":500')
    source = replace(source, '"boundary":"parsed-query-through-host-numeric-topk"',
                     '"boundary":"prepared-batch-through-host-numeric-topk"')
    source = replace(source, '"output_arithmetic":"uint64-widened-inside-query-timer"',
                     '"output_arithmetic":"uint64-widened-inside-query-timer",'
                     '"batch_execution":"one-batch;serial-file-order;single-scorer-thread"')
    source = replace(source, 'a.k > 0 && a.repeats > 0, "Positive k and repeats required"',
                     'a.k == 10 && a.expected_queries == 500 && a.repeats > 0, "Expected k=10 and 500 queries"')
    source = replace(source, '    gate(&a, &checked, &prepared)?;',
                     '    let mut batch = OpenOptions::new().write(true).create_new(true).open(&a.batch_csv)?;\n'
                     '    writeln!(batch, "phase,round,batch_index,batch_size,batch_wall_ms")?;\n'
                     '    gate(&a, &checked, &prepared)?;')
    source = replace(source, "            let mut saved = Vec::new();",
                     "            let mut saved = Vec::with_capacity(queries.len());\n"
                     "            let batch_start = Instant::now();")
    source = replace(source, '            writeln!(monitoring, "{}\\t{}\\tafter\\t{}", phase, round, monitor(a.cpu))?;',
                     '            let batch_ms = batch_start.elapsed().as_secs_f64() * 1000.0;\n'
                     '            writeln!(batch, "{},{},0,{},{:.9}", phase, round, saved.len(), batch_ms)?;\n'
                     '            batch.flush()?;\n'
                     '            writeln!(monitoring, "{}\\t{}\\tafter\\t{}", phase, round, monitor(a.cpu))?;')
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True, help="verified earlier BMP build inputs")
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    if sys.version_info < (3, 10):
        raise ValueError("The existing BMP materializer needs Python 3.10 or later")
    if git("status", "--porcelain", "-uno"):
        raise ValueError("Commit tracked source before building")
    parent = PREVIOUS_BMP / "code/project_benchmark_u32.rs"
    if digest(parent) != PROTOCOL["source_pins"]["bmp_driver"]:
        raise ValueError("Parent BMP driver changed")
    sys.path.insert(0, str(PREVIOUS_BMP / "code"))
    from materialize import materialize
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    dest = out / "BMP"
    materialize(a.parent, dest, PREVIOUS_BMP)
    rust = dest / "src/bin/project_benchmark_u32.rs"
    rust.write_bytes(instrument(rust.read_text(encoding="utf-8")).encode("utf-8"))
    env = dict(os.environ, RUSTFLAGS="", CARGO_BUILD_JOBS="2", RAYON_NUM_THREADS="1", OMP_NUM_THREADS="1")
    env.pop("CARGO_ENCODED_RUSTFLAGS", None)
    commands = [
        ["rustc", "-vV"], ["cargo", "--version"],
        ["cargo", "test", "--locked", "--offline", "--lib", "--bin", "project_benchmark_u32"],
        ["cargo", "build", "--release", "--locked", "--offline", "--bin", "project_benchmark_u32"],
    ]
    for i, command in enumerate(commands):
        with (out / f"build-{i}.log").open("x", encoding="utf-8") as log:
            print(repr(command), file=log, flush=True)
            subprocess.run(command, cwd=dest, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    binary = dest / "target/release/project_benchmark_u32"
    generated = {p.relative_to(dest).as_posix(): digest(p)
                 for p in (dest / "target").glob("*/build/bmp-*/out/common_index_format_v1.rs")}
    if not generated:
        raise ValueError("Missing generated BMP protobuf source")
    new_json(out / "build.json", dict(source_commit=git("rev-parse", "HEAD"), binary=str(binary),
                                     binary_sha256=digest(binary), adapter_sha256=digest(rust),
                                     materialization_sha256=digest(dest / "materialization.json"),
                                     commands=commands, generated_sources=generated,
                                     log_sha256={p.name: digest(p) for p in out.glob("build-*.log")}))


if __name__ == "__main__":
    main()
