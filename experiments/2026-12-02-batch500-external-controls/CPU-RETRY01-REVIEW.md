# CPU timing retry review

The first CPU-only attempt stopped at the research gate before scoring. Its expected alpha and beta were JSON integers while the Rust adapter reported JSON floating-point values. Register both as 1.0 to match the observed runtime. The numeric values, scoring implementation, inputs, affinity, round counts and timing boundary are identical to the first attempt.

The separate review confirmed that the full correctness-stage config and behavior match the preserved CIMS receipt after those two changes. It also checked the protocol diff and the three-warmup, twenty-round schedule. Full ordered output and performance remain to be validated in the approved retry. The first attempt remains recorded under run 20261202-cuda5-batch500-bmp01.
