# Repair 01 fixture review

The original cuda5 attempt built both drivers and stopped in Strategy A's final argument checks. Its negative fixture still expected batch 257 to fail. The driver correctly accepted the value after its limit increased to 500. Strategy B's fixture had the same stale expectation.

Both suites now use 501 for the upper-limit rejection and still check that zero is rejected and that no output files are written for rejected values. Reviewed the argument positions against both driver CLIs. This change affects only fixture inputs. The submitted algorithms, CUDA source, protocol, memory guards, scoring and timing remain the same.

Local checks cover Python 3.9 parsing, the boundary and CLI slot binding in both fixture sources, and Git whitespace validation. The existing GPU suites and full benchmark still need a new approved CIMS attempt with its own output directory.
