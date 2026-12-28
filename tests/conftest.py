"""Settings shared by every test."""

from hypothesis import settings

# The first example compiles the physics, which takes seconds. In CI, Hypothesis already works without this limit.
settings.register_profile("default", settings.get_profile("default"), deadline=None)
