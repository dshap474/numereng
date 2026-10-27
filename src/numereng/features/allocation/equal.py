"""Public equal-weight baseline. USAGE: weights = allocate(context)."""

from numereng.features.allocation.contracts import AllocationContext

# --------------------------------------------------------------------------- #
# Equal allocation across the engine's eligible models
# --------------------------------------------------------------------------- #


def allocate(context: AllocationContext) -> dict[str, float]:
    """Allocate equally; the engine has already enforced warmup and availability."""
    if context.parameters:
        raise ValueError("Equal weight does not accept strategy parameters")
    names = sorted(context.history)
    return {name: 1.0 / len(names) for name in names}
