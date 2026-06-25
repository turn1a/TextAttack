"""Root conftest.

Its presence puts the repository root on ``sys.path`` (pytest prepend import mode), so tests
can ``import bench`` (the perf/parity harness package) alongside the editable ``textattack``.
"""
