# External controls for the k=10 batch-500 workload

Compare canonical chunked GPUSparse, corrected guarded U32 BMP, and the verified A/B run on the full 8,841,823-passage collection. The question is how long each system takes to return all 500 top-10 answers when all prepared queries are available together.

## Control selection

- **GPUSparse.** Public upstream HEAD was `92bb87b36f10e78ab39c81e9db2412dbb7a3b650` at selection. Reuse the qualified canonical batch-500 adapter from experiment `2026-11-23-gpusparse-k1000-batch`. It retains the upstream scatter and compaction kernels with 131,072 documents per chunk, BLOCK_PL 128 and 8,192 candidates, uses uint8 document impacts and guarded FP32 exact integer accumulation, and selects with canonical packed score and original-ID rank keys. Its fallback selects from the full chunk when candidate capacity is exceeded. The native tie path does not implement the canonical contract. The monolithic score accumulator alone needs about 16.47 GiB at batch 500 before index storage, above the 12 GB GPU. In the qualifying k=1000 run the canonical adapter reserved 6,312 MiB. Actual k=10 memory and overflow behavior still need measurement. Freeze the previously qualified PyTorch 2.6.0+cu126 and Triton 3.2.0 stack on cuda5. This is an adapted baseline and does not establish optimality across unmeasured kernel settings.
- **BMP.** Rebuild the verified corrected guarded U32 adapter from experiment `2026-11-20-bmp-guarded-u32` with a batch stopwatch around the existing one-query loop. This is the fastest qualified BMP variant in the matching k=10 width study. It uses one pinned core and one Rayon worker, raw B32 bounds, alpha=beta=1.0, original numeric-ID ties, and U64 host result fields. The 500 prepared queries are served in sequence by its existing implementation. This is not a parallel CPU-throughput ceiling. The earlier host high-water mark was about 28.14 GiB. Measure CPU time, host memory and swap for this run. The original BMP index and PISA prepared query byte sequences are pinned to the previously verified translation.

Both adapters use the same prepared cap32 weights and all-document eligibility. With unique uint8 impacts and nonnegative query weights, the maximum conservative bound for these queries is 180,540, below 2^24. The FP32 and U32 physical labels stay distinct. Every round is independently compared against the same ordered CPU oracle. Cross-arithmetic mechanical comparisons remain blocked by ledger contract policy. Record a scoped exact-output, finite-domain system comparison separately.

## Timing and comparisons

Use cuda5 and match CPU affinity to the prior A/B run (logical CPU 6). Query parsing, JIT warmup or compilation, index loading, and final output logging are outside measured batches. Include query packing or device transfer where the system requires them, all scoring, chunking, selection and merging, and the ordered host outputs. The CPU stopwatch spans the loop directly, including loop and result collection costs. Do not derive batch time by summing query medians.

For G and C first validate one full batch each, then run four process blocks GC, CG, GC, CG. Each process has three warmup and 20 measured batches. GPU work requires the pinned GPU idle and at least 10,500 MiB free. Both arms sample pinned-core contention, and BMP additionally requires 30 GiB available host memory at admission and at most 1 GiB sampled per-process swap. Preserve and stop on technical or eligibility failures. Compute whole-batch medians, dispersion, and aggregate QPS from summed raw batch wall time. Independently inspect the receipts, inputs, build, schedule and resource logs before making claims.

Reuse the existing A/B measurements only if the new receipts retain the same workload hashes or verified representation, timing endpoints, GPU identity for GPU runs, CPU affinity, batch/round counts and agreed exactness. Present A/B versus G/C as descriptive separate-session comparisons. A/B remains a previously matched pair, and G/C shares newly rotated process blocks. A fresh four-way paired comparison would be a further run.

## Preparation and approved execution

This branch starts from submitted main `daeed9a614cad1bde54cddef21c12ecca1970ea8`. Both baseline parents are already merged. The A/B run at `8acf2b1c6456ad0eace0801c09b016c9cd09e6c0` is external evidence and no source from its unpublished branch is required.

- Build BMP with `code/build_bmp.py` and Python 3.12 using the prior byte-pinned materializer inputs. Preserve build logs and actual binary, adapter, generated Rust and source receipts.
- On idle cuda5, run the original GPUSparse correctness fixtures from `experiments/2026-11-23-gpusparse-k1000-batch/code/check_gs.py` with the pinned upstream `src`. Archive the fixture log, actual interpreter/dependencies, upstream checkout and compiled Triton cache hashes. Then launch `code/run_controls.py` through the isolated CIMS watcher, using the exact inputs in `configs/protocol.json`, `--cpu 6`, and the private runner and research policy.
- Retain all raw rows, outputs, source and environment receipts. Review every run and calculate cross-session ratios only after comparability checks. Update the results index after an accepted result.

Status is local preparation. No CIMS job is authorized by this document. k=100 and k=1000 are deferred.
