"""Copy this public template to a private file. USAGE: copy to my_allocator.py."""

from numereng.features.allocation.contracts import AllocationContext
from numereng.features.allocation.equal import allocate as equal_weight

# --------------------------------------------------------------------------- #
# Extension entry point
# --------------------------------------------------------------------------- #


def allocate(context: AllocationContext) -> dict[str, float]:
    """Return nonnegative weights for eligible names; total must be at most one."""
    return equal_weight(context)
