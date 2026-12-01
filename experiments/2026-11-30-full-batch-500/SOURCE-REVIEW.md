# Pre-CIMS review

## Source and behavior

- Reviewed the C++ changes against submitted main and the parent batch receipts. The Strategy A kernel body is reused. The Strategy B path calls the existing two-half kernel between seed scoring and final scoring on the same stream. Checked its W256, no postings cap and unique term/document guards, its strict bound comparison, and its exact order and score contract.
- Checked isolation of mutable query state, stream ordering, seed epochs, partial batches, slots reused across rounds, shared read-only index state, and scope of the timed region. Moved the half-bound table builder out of the single-query entry point so both drivers use the same construction. Kept the prior CLI form and filter-off runtime schema.
- Recomputed both slot footprints from the C++ fields. For greater than 256 slots, the driver checks free memory after index upload and before allocating per-query slots. The RTX 4070 estimate omits context and allocator overhead. No fallback silently chunks a batch.
- Reconciled the A expectation from the saved v3 batch receipt and the k=10 radix settings. Reconciled the B batch receipt with the two-half experiment's shared bound size and score grid. Both are pinned to the same RTX 4070 UUID, prepared queries and integer contract.
- Reviewed runner order, exact hash checks, exclusive output paths, final ledger receipt binding, resource sampling by process group, complete per-round oracle replay and the descriptive paired statistic. Report analysis is pending independent replay and ledger comparisons. GPU samples cannot prove exclusivity between samples.

## Local checks

- `git diff --check`, Python 3.9 syntax and all launcher CLI help commands.
- Existing two-half model passed 40 query cases. Replayed the 500 repeated-pattern fixture queries in the independent host model.
- Verified the hashes and membership/order of all 500 locally archived calibration queries, the matching split, and all 5,000 oracle rows.
- Exercised stage/spec argument generation, both memory expectations, batch and top-k validation, rejection of a wrong slot and an extra top-k row, and paired throughput aggregation using synthetic timings.

CUDA 12.6 compilation, the GPU fixture suites, the runtime gate against the actual CIMS device, per-process resource sampling and full-collection correctness remain pending. No timings have been observed. Older CIMS relay status reports it closed and does not establish current GPU occupancy.
