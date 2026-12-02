# GPU-first scope amendment

On December 2 the user asked to run GPUSparse first and defer CPU BMP timing. The approved original watcher finished the BMP build and was paused at the GPU fixture boundary. Use a fresh run label for the GPU-only measurement. Preserve the original build, fixture logs, watcher state and handoff evidence.

The GPU-only controller schedules one canonical GPU correctness cell and four GPU timing processes. It requires the same pinned inputs, source and GPU, same CPU affinity and runtime gate, same memory and idle-device admission, and the same three warmups and 20 measured batches. Its GPUSparse driver and kernels are unchanged. It omits BMP inputs, builds and cells. There is no newly paired GPU/CPU estimate. Any later BMP timing remains separately authorized and will be compared with proper session qualifications.

Reviewed both CLI branches, input roles, scheduling and output aggregation. Local checks cover Python 3.9 syntax, immutable GPUSparse code, the five-stage GPU-only order and retained combined order, generated specs and full top-k acceptance/rejection. The GPU correctness suite must finish before measurement and the GPU still must be idle at admission.
