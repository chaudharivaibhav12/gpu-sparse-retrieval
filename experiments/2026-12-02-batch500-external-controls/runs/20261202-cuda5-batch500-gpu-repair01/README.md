# Full-batch canonical GPUSparse result

RTX 4070, 8,841,823 passages, 500 calibration queries per batch, k=10. Four processes used three warmup and 20 measured batches each. Measured source 0263bec31cf5ef7b02700a64f64fbb08fce5284b. Retrospective result summary packaged December 2, 2026.

Median batch latency 977.709 ms, p95 984.623 ms, throughput 510.9 queries/s, and peak sampled GPU process memory 6,490 MiB. All 465,000 ordered rows matched the shared exhaustive oracle in independent replay. Full logs and replay receipts are retained in the private project archive.
