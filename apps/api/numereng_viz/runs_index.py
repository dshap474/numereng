"""Serve the workspace run index without making requests wait for rebuilds.

USAGE: index = SwrValue(build, max_age=300.0); payload = index.get(fingerprint)
       per_key = SwrMap(build_for_key, max_age=120.0, max_entries=256); per_key.get(key, fingerprint)

The all-runs payload formats every indexed run from SQLite plus several files per
run, which takes seconds on a busy training machine. `SwrValue` builds it once,
then keeps answering from the last payload while one background thread refreshes
it. `RunItemMemo` lets a refresh re-format only runs whose inputs changed,
`EncodedPayloads` serializes each payload generation once per filter, and
`GzipBodies` keeps recent compressed bodies (per-date score batches are megabytes
of JSON whose encoding costs far more than reading them).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Stale-while-revalidate value
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class _Entry[T]:
    fingerprint: Hashable
    built_at: float
    value: T


class SwrValue[T]:
    """Hold one built value; serve it while a single background refresh runs.

    Only the first read blocks, and concurrent first reads share one build. A
    changed fingerprint or an entry older than `max_age` seconds starts at most
    one background refresh; readers keep the previous value until it finishes.
    A failed refresh keeps the previous value and retries on the next read.
    """

    def __init__(self, build: Callable[[], T], *, max_age: float, name: str = "runs") -> None:
        self._build = build
        self._max_age = max_age
        self._name = name
        self._lock = threading.Lock()
        self._build_lock = threading.Lock()
        self._entry: _Entry[T] | None = None
        self._refreshing = False

    def get(self, fingerprint: Hashable) -> T:
        with self._lock:
            entry = self._entry
            if entry is not None:
                stale = entry.fingerprint != fingerprint or time.monotonic() - entry.built_at >= self._max_age
                if stale and not self._refreshing:
                    self._refreshing = True
                    threading.Thread(
                        target=self._refresh, args=(fingerprint,), name=f"viz-{self._name}-refresh", daemon=True
                    ).start()
                return entry.value
        with self._build_lock:
            with self._lock:
                if self._entry is not None:
                    return self._entry.value
            value = self._build()
            with self._lock:
                self._entry = _Entry(fingerprint, time.monotonic(), value)
            return value

    def _refresh(self, fingerprint: Hashable) -> None:
        try:
            with self._build_lock:
                value = self._build()
            with self._lock:
                self._entry = _Entry(fingerprint, time.monotonic(), value)
        except Exception:
            logger.warning("Background %s refresh failed; serving the previous value", self._name, exc_info=True)
        finally:
            with self._lock:
                self._refreshing = False


class SwrMap[K: Hashable, T]:
    """A bounded map of `SwrValue`s, one per key, evicting the least recently read."""

    def __init__(self, build: Callable[[K], T], *, max_age: float, max_entries: int, name: str) -> None:
        self._build = build
        self._max_age = max_age
        self._max_entries = max_entries
        self._name = name
        self._lock = threading.Lock()
        self._values: OrderedDict[K, SwrValue[T]] = OrderedDict()

    def get(self, key: K, fingerprint: Hashable) -> T:
        with self._lock:
            value = self._values.get(key)
            if value is None:
                value = SwrValue(lambda: self._build(key), max_age=self._max_age, name=self._name)
                self._values[key] = value
                while len(self._values) > self._max_entries:
                    self._values.popitem(last=False)
            else:
                self._values.move_to_end(key)
        return value.get(fingerprint)


# --------------------------------------------------------------------------- #
# Per-run memo for incremental rebuilds
# --------------------------------------------------------------------------- #

# Files read while formatting one run, relative to its run directory. A directory
# entry catches newly written scoring summaries.
_RUN_INPUT_FILES = (
    "run.json",
    "metrics.json",
    "resolved.json",
    "score_provenance.json",
    "artifacts/scoring",
)


def _mtime_ns(path: str) -> int:
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return -1


def run_input_signature(run_dir: Path | None, *parts: Any) -> int:
    """Hash database fields plus run-file modification times into one memo key."""
    files: tuple[int, ...] = ()
    if run_dir is not None:
        base = str(run_dir)
        files = tuple(_mtime_ns(os.path.join(base, name)) for name in _RUN_INPUT_FILES)
    return hash((parts, files))


class RunItemMemo:
    """Reuse a formatted run while its signature holds, for at most `max_age` seconds.

    The age bound re-reads every run periodically, so artifact rewrites that keep
    the same modification time still appear.
    """

    def __init__(self, *, max_age: float) -> None:
        self._max_age = max_age
        self._items: dict[str, tuple[int, float, dict[str, Any]]] = {}

    def get(self, run_id: str, signature: int) -> dict[str, Any] | None:
        cached = self._items.get(run_id)
        if cached is None or cached[0] != signature or time.monotonic() - cached[1] >= self._max_age:
            return None
        return cached[2]

    def put(self, run_id: str, signature: int, item: dict[str, Any]) -> None:
        self._items[run_id] = (signature, time.monotonic(), item)

    def retain(self, run_ids: set[str]) -> None:
        # Request threads may add entries meanwhile; iterate over a snapshot of the keys.
        for run_id in [key for key in list(self._items) if key not in run_ids]:
            self._items.pop(run_id, None)


# --------------------------------------------------------------------------- #
# Encoded responses
# --------------------------------------------------------------------------- #


class EncodedPayloads:
    """Serialize each payload generation once per filter and tag it for revalidation."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._source: object | None = None
        self._encoded: dict[str | None, tuple[str, bytes]] = {}

    def get(self, payload: list[dict[str, Any]], key: str | None, select: Callable[[], Any]) -> tuple[str, bytes]:
        with self._lock:
            if self._source is not payload:
                self._source = payload
                self._encoded = {}
            cached = self._encoded.get(key)
        if cached is not None:
            return cached
        body = json.dumps(select(), ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        encoded = (f'"{hashlib.blake2b(body, digest_size=12).hexdigest()}"', body)
        with self._lock:
            if self._source is payload:
                self._encoded[key] = encoded
        return encoded


class GzipBodies:
    """Bounded LRU of gzip-compressed JSON bodies keyed by every input that shapes them."""

    def __init__(self, *, max_entries: int) -> None:
        self._lock = threading.Lock()
        self._max_entries = max_entries
        self._bodies: OrderedDict[Hashable, bytes] = OrderedDict()

    def get(self, key: Hashable, build: Callable[[], Any]) -> bytes:
        with self._lock:
            body = self._bodies.get(key)
            if body is not None:
                self._bodies.move_to_end(key)
                return body
        text = json.dumps(build(), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        body = gzip.compress(text.encode("utf-8"), compresslevel=5)
        with self._lock:
            self._bodies[key] = body
            self._bodies.move_to_end(key)
            while len(self._bodies) > self._max_entries:
                self._bodies.popitem(last=False)
        return body
