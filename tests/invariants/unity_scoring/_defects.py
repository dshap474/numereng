"""Exact-signature strict pins for known Unity scoring source defects.

A pinned test reproduces its scenario, calls `observed(...)` only when the outcome matches
the exact recorded defect signature, and otherwise asserts the complete desired contract.
`pin(...)` marks it xfail(strict=True, raises=KnownDefectObserved), so:

- the exact defect raises the sentinel -> XFAIL;
- any unrelated outcome (other exception, partial repair, different message) -> FAILED;
- a repair meeting the full desired contract -> XPASS(strict) -> FAILED, forcing an
  explicit re-lock of the pin instead of a silent semantic change.

USAGE:
    @pin("D3", "metric-key suffix collision")
    def test_x():
        if signature_matches:
            observed("D3", detail)
        assert desired_contract
"""

from __future__ import annotations

import traceback
from typing import NoReturn

import pytest

# --------------------------------------------------------------------------- #
# Sentinel
# --------------------------------------------------------------------------- #


class KnownDefectObserved(Exception):  # noqa: N818 - a sentinel, not an error condition
    """Raised only after a test matched the exact signature of a pinned source defect."""


def observed(defect: str, detail: object) -> NoReturn:
    raise KnownDefectObserved(f"{defect}: {detail}")


def pin(defect: str, reason: str) -> pytest.MarkDecorator:
    return pytest.mark.xfail(strict=True, raises=KnownDefectObserved, reason=f"{defect}: {reason}")


# --------------------------------------------------------------------------- #
# Shared signatures
# --------------------------------------------------------------------------- #

D1_FRAME = ("numerai_tools/scoring.py", "validate_indices", "assert not predictions.isna().any()")
D5_MISSING_DATASETS = "training_score_data_load_failed:unity_local_targets_and_neutralizers_required"


def is_d1_assertion(exc: BaseException) -> bool:
    """D1: the bare `assert not predictions.isna().any()` inside numerai_tools validate_indices."""
    if type(exc) is not AssertionError or exc.args:
        return False
    frames = traceback.extract_tb(exc.__traceback__)
    if not frames:
        return False
    last = frames[-1]
    return (last.filename.replace("\\", "/").endswith(D1_FRAME[0]), last.name, (last.line or "").strip()) == (
        True,
        D1_FRAME[1],
        D1_FRAME[2],
    )
