# GPU-only repair 01 review

The GPU-only run passed the inherited 72 GPU fixtures. Its first full-collection correctness stage failed before emitting a runtime report. The driver imported NumPy via the system interpreter because the controller used Path.resolve on the virtual environment interpreter symlink. The watcher and private runner stopped with no full-collection timings.

The controller now makes the Python path absolute while preserving its final symlink. It uses that path for invocation and separately hashes the interpreted file. A CPU-only probe validates the active virtual environment and the previously frozen five dependency version fields before opening the run directory. It saves the effective interpreter state in build provenance. The CUDA code, numerical guards, scorer, timing boundaries, resource checks and case schedule remain unchanged.

Local review checked Python 3.9 syntax, the exact interpreter path propagated into the run command, source pins, both scheduling modes, and the oracle validation paths. Remote read-only evidence verifies the original interpreter path imports the pinned packages and that dereferencing it changes the environment. The repaired run requires a fresh output directory and repeats full-collection correctness before timing.
