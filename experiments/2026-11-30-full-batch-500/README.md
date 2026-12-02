# Strategy A versus Strategy B at batch 500

Does the pruning advantage at top-10 carry over when all 500 calibration queries are ready together? The primary result is whole-batch throughput on the full 8,841,823-passage collection, using the same RTX 4070, k=10, query order, canonical scoring and timing boundary.

- **A** uses the submitted exhaustive W4096 v3/u4m algorithm with radix selection enabled at k=10.
- **B** uses the submitted W256 pruned algorithm with 64 seeds and two 128-position bounds.
- Each arm uses 500 isolated CUDA streams and mutable slots. The host queues the entire batch before polling for completion. The GPU schedules the queued work. Both arms retain one shared read-only index.

The source base is the submitted main `daeed9a614cad1bde54cddef21c12ecca1970ea8`. The public parent experiments are [v3 streams](../2026-11-23-v3-streams-gpusparse/README.md), [pruned streams](../2026-11-19-prune-batch/README.md) and the [two-half filter](../2026-11-21-w256-two-half-filter/README.md). The matched controls are the two submitted strategies against each other. This experiment estimates their relative performance under the 500-stream execution policy.

## Protocol

`configs/protocol.json` pins the inputs, GPU identity, CUDA settings and per-arm runtime expectations derived from independent earlier receipts. Expected device buffer totals at k=10 are 3,654,810,894 bytes for A and 9,531,978,116 bytes for B, before CUDA overhead. Both drivers require another 1 GiB free after checking slot requirements. B's candidate arrays alone require over 38 GiB at k=100, so deeper k on the RTX 4070 needs a different execution policy. This study only covers k=10.

First compile and preserve logs and binary hashes. Run the existing Strategy A and Strategy B batch fixtures plus the W256 two-half fixture with two full 500-query batches. Then run each strategy once on the full inputs with slot poisoning. B also reproduces the pruning schedule independently using the source forward index. Compare every ordered ID and score against the pinned independent exhaustive CPU oracle. Start timing after both full correctness cells pass.

Run four paired process blocks in order AB, BA, AB, BA. Each process runs three full warmup batches and 20 full measured batches. Pin all scorer processes to the same quiet CPU on cuda5 and keep the resource sampler off that CPU. Refuse a non-idle GPU and retain attempts with any sampled foreign compute context or excessive pinned-core use. Track sampled GPU context memory and preserve every raw answer and timing row. No timing trial is eligible unless every recorded answer passes.

The timed interval begins with all 500 prepared queries resident on the host, and includes host query packing, CUDA launches and completion through the final ordered top-k in pinned host memory. Index load, result serialization, statistics copies and validation are outside. Report batch median and p95 wall time, aggregate QPS, query completion p50/p95/p99 from batch start, and sampled process memory. A paired geometric ratio compares each pair's median batch time. Four paired processes support a descriptive process-resampling interval for the same fixed calibration set.

## Execution on CIMS after approval

Deploy the committed experiment branch and private research runner and policy. The experiment code expects a clean tracked tree. Use a fresh build directory and a fresh run directory under `results/2026-11-30-full-batch-500/`.

1. Run `python3 experiments/2026-11-30-full-batch-500/code/build.py BUILD_DIR` on idle cuda5.
2. Run `python3 experiments/2026-11-30-full-batch-500/code/prepare.py --help` to see the required pinned inputs, paths, and CPU argument. Save the generated stage specs and build receipts.
3. Run `python3 experiments/2026-11-30-full-batch-500/code/run.py RUN_DIR/stages.json` using the existing CIMS watcher when available.
4. Review all attempt records, run paired ledger comparisons, replay the saved answer and timing evidence, and preserve the complete result directory. Add conclusions after timing eligibility and correctness are independently checked.

Experiment status is prepared locally. CUDA compilation, GPU checks and CIMS timings are pending.
