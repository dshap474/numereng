"""Shared package error types.

A PackageError carries a stable message (the error code callers match on) and, when the failure has structured
causes, `reasons`: for example a Unity date left unresolved by a proven split eigenspace ("tie") or by the process
running out of resources ("resource"). `chained_reasons` finds such reasons on an exception chain, so adapters keep
the dated error code unchanged and still expose why.

USAGE:
    raise PackageError(f"training_score_data_load_failed:{exc}", reasons=chained_reasons(exc)) from exc
    error.reasons  # ("tie",), ("resource",), ... or () when the failure has none
"""

from __future__ import annotations

# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class PackageError(Exception):
    """Consumer-facing error type for numereng APIs and CLI; `reasons` holds structured causes (may be empty)."""

    reasons: tuple[str, ...] = ()  # also for subclasses that bypass this __init__

    def __init__(self, *args: object, reasons: tuple[str, ...] = ()) -> None:
        super().__init__(*args)
        self.reasons = tuple(reasons)


class NumeraiClientError(PackageError):
    """Raised when Numerai API client operations fail."""


class OpenRouterClientError(PackageError):
    """Raised when OpenRouter API client operations fail."""


class ForumScraperError(PackageError):
    """Raised when forum scraping operations fail."""


# --------------------------------------------------------------------------- #
# Structured reasons
# --------------------------------------------------------------------------- #


def chained_reasons(exc: BaseException | None) -> tuple[str, ...]:
    """The first non-empty tuple of string `reasons` on `exc` or its explicit translation chain (`raise ... from`),
    else (). The implicit `__context__` is never followed: it is whatever exception happened to be in flight when
    `exc` was raised (say, an earlier, unrelated request handled by the caller), not a cause of this failure."""
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        reasons = getattr(exc, "reasons", None)
        if isinstance(reasons, tuple) and reasons and all(isinstance(reason, str) for reason in reasons):
            return reasons
        exc = exc.__cause__
    return ()
