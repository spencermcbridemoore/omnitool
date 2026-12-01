"""Optional adapters between ``omnitool`` and downstream physics packages.

Each adapter is its own module behind its own extra
(``omnitool[rydiqule]`` → :mod:`omnitool.adapters.rydiqule`) and is the only
place that imports its upstream package. This package imports none of them,
and nothing in the core imports this package.
"""
