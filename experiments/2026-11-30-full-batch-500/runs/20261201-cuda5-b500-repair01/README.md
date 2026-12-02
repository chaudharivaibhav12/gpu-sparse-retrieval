# Full-batch Strategy A and B result

RTX 4070, 8,841,823 passages, 500 calibration queries per batch, k=10. Four matched process pairs used three warmup and 20 measured batches per process. The measured revision was 8acf2b1. Retrospective result summary packaged December 2, 2026.

Strategy A had median batch latency 172.009 ms and throughput 2,906.6 queries/s. Strategy B had median batch latency 86.301 ms and throughput 5,791.9 queries/s. B was 1.992 times faster by paired geometric median ratio. Sampled GPU peaks were 3,730 and 9,386 MiB. Independent replay reproduced the timings and matched all 930,000 ordered rows to the exhaustive oracle. Full logs and replay receipts are retained in the private project archive.
