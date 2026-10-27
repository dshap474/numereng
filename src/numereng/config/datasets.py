"""Dataset-version semantics shared by training, scoring and submission.

USAGE: is_unity("v6.0")
"""

from __future__ import annotations

import re

# --------------------------------------------------------------------------- #
# Classic dataset identity
# --------------------------------------------------------------------------- #

UNITY_CONTRIBUTION = "neutral_benchmark_contribution"
UNITY_PRIMARY_METRIC = f"{UNITY_CONTRIBUTION}_last_200_dates.mean"


def is_unity(data_version: str) -> bool:
    """Recognize the Classic v6 family without guessing future major versions."""
    return re.match(r"^v6(?:[._]|$)", data_version) is not None


def scoring_contract(data_version: str) -> str:
    """Keep historical and neutral-scoring results explicitly incomparable."""
    return "classic-unity-v1" if is_unity(data_version) else "classic-v5-v1"


def target_horizon_days(target_col: str) -> int | None:
    """Read the final numeric target suffix without guessing from its name."""
    suffix = target_col.rsplit("_", 1)[-1]
    return int(suffix) if suffix.isdigit() else None
