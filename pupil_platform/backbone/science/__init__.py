"""Scientific core of Pupil Dynamics.

Pure numpy / pandas / scipy. Nothing in this package may import web, database, camera,
queue or scheduler code (tests/test_architecture.py enforces this), so every calculation
can be run, tested and cited on its own.
"""
