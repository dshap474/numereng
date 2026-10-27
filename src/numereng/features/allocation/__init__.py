"""Read-only allocation research. USAGE: from numereng.features.allocation import replay."""

from numereng.features.allocation.contracts import AllocationContext, Observation, ReplayConfig
from numereng.features.allocation.equal import allocate as equal_weight
from numereng.features.allocation.registry import list_allocators, load_allocator
from numereng.features.allocation.replay import replay

# --------------------------------------------------------------------------- #
# Public Python API
# --------------------------------------------------------------------------- #

__all__ = [
    "AllocationContext",
    "Observation",
    "ReplayConfig",
    "equal_weight",
    "list_allocators",
    "load_allocator",
    "replay",
]
