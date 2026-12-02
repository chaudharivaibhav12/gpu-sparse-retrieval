# Full-workload guarded U32 BMP result

One pinned CPU scorer thread on cuda5, 8,841,823 passages, 500 calibration queries timed together, k=10. Four processes used three warmup and 20 measured batches each. Measured source 34503b535e522a0ff949449ff0fa47d36b4bf458. Retrospective result summary packaged December 2, 2026.

Median workload latency 5,564.198 ms, p95 5,828.468 ms, throughput 90.45 queries/s. Independent replay matched all 465,000 ordered rows to the shared exhaustive oracle. Full logs and replay receipts are retained in the private project archive.
