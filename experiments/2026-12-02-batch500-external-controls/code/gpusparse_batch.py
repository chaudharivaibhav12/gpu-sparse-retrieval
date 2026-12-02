"""Run the pinned canonical GPUSparse parent with full ledger metadata."""

import argparse
import os
import runpy
import sys
from pathlib import Path

from common import PREVIOUS_GS, PROTOCOL, digest

PARENT = PREVIOUS_GS / "gs_batch.py"


def main():
    parser = argparse.ArgumentParser()
    for role in ("index", "queries", "reference", "native-repo", "csv", "top", "validation"):
        parser.add_argument("--" + role, required=True)
    parser.add_argument("--warmups", required=True, type=int)
    parser.add_argument("--repeats", required=True, type=int)
    a = parser.parse_args()
    if not os.getenv("RESEARCH_RUNTIME_DIR"):
        raise ValueError("Use the registered research runner")
    if sys.flags.optimize:
        raise ValueError("The pinned GPUSparse driver requires Python assertions")
    if digest(PARENT) != PROTOCOL["source_pins"]["gpusparse_driver"]:
        raise ValueError("Parent GPUSparse driver changed")
    uuid = PROTOCOL["gpu_uuid"]
    if os.environ.get("CUDA_VISIBLE_DEVICES") != uuid:
        raise ValueError("Expected exactly the pinned GPU to be visible")

    sys.path[:0] = [str(PREVIOUS_GS), str(PREVIOUS_GS / "gsk")]
    from gsp_input import read_queries
    from guarded_domain import ARITHMETIC, CONTRACT, query_bound
    import runtime_gate
    queries = read_queries(a.queries, 28679, 501)
    if len(queries) != 500:
        raise ValueError("Expected exactly 500 prepared queries")
    max_bound = query_bound(queries)
    report = runtime_gate.runtime_report

    def report_batch(config, behavior):
        if behavior.get("contract") != CONTRACT or config["batch_size"] != len(queries):
            raise ValueError("Parent driver resolved the wrong contract or batch")
        config.update(adapter_sha256=digest(__file__), gpu_uuid=uuid, index_path=a.index,
                      queries_path=a.queries, reference_path=a.reference,
                      max_conservative_score_bound=max_bound, omp_threads=os.environ.get("OMP_NUM_THREADS"),
                      torch_interop_threads=__import__("torch").get_num_interop_threads())
        behavior.update(arithmetic=ARITHMETIC, document_impacts="uint8-exact",
                        query_policy="BMP-f32-ceil-cap32", tie_order="score_desc_original_numeric_id_asc",
                        eligibility="all_documents", batch_execution="one-batch;chunked-document-axis;merge-all-chunks")
        report(config, behavior)

    runtime_gate.runtime_report = report_batch
    sys.argv = [str(PARENT), *sys.argv[1:], "--mode", "canonical", "--k", "10", "--batch", "500"]
    runpy.run_path(str(PARENT), run_name="__main__")


if __name__ == "__main__":
    main()
