# CPU-only timing review

The user authorized the deferred guarded U32 BMP timing. The CPU-only invocation repeats the full-collection correctness cell before four timing processes, with three warmup and 20 measured full batches each. It uses logical CPU 6 and one scoring thread. The scorer, timer, source pins, scoring guard, oracle, and CPU eligibility checks are unchanged.

The new mode omits GPUSparse dependencies, GPU fixture and scoring processes, and Triton cache handling. The CPU child receives no visible CUDA devices. The private runner may record a read-only GPU inventory. CPU eligibility still checks the pinned-core samples, host memory, and process swap. Reviewed mutually exclusive CLI modes, the retained combined schedule, output completeness and correctness validation. A fresh build binds the instrumented BMP binary to the measured controller commit.
