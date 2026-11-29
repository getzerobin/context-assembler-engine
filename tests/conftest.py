"""Shared pytest configuration: Hypothesis profiles.

Select with ``HYPOTHESIS_PROFILE`` (default ``ci``):

* ``ci``: 500 examples per property, derandomized (the same examples on every run, so CI
  is reproducible), no deadline. ``make test``.
* ``dev``: 50 examples, randomized, for fast local iteration. ``make test-fast``.

Tests that pin their own ``max_examples`` (cheap unit-level properties, or the slow
model-backed determinism check) keep it; the M7 property suite inherits the profile.
"""

import os

from hypothesis import HealthCheck, settings

# Input generation can take >1 s on a cold Windows process (imports, tokenizer load): a
# property of the machine, not of the code under test.
_COMMON = {"deadline": None, "suppress_health_check": [HealthCheck.too_slow]}
settings.register_profile("ci", max_examples=500, derandomize=True, **_COMMON)
settings.register_profile("dev", max_examples=50, **_COMMON)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))
