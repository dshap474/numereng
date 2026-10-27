"""Load explicitly selected local allocators. USAGE: load_allocator('equal_weight')."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from types import ModuleType
from typing import cast

from numereng.features.allocation.contracts import Allocator
from numereng.features.allocation.equal import allocate

# --------------------------------------------------------------------------- #
# Local extension discovery (listing never imports private code)
# --------------------------------------------------------------------------- #

CUSTOM_ROOT = Path(__file__).with_name("custom_allocators")


def _custom_paths() -> dict[str, Path]:
    return {
        path.stem: path
        for path in sorted(CUSTOM_ROOT.glob("*.py"))
        if re.fullmatch(r"[a-z][a-z0-9_]*", path.stem)
        and path.stem not in {"template_allocator", "equal_weight"}
        and not path.stem.startswith("test_")
        and path.resolve().parent == CUSTOM_ROOT.resolve()
    }


def list_allocators() -> list[dict[str, str]]:
    return [{"name": "equal_weight", "label": "Equal weight", "kind": "public"}] + [
        {"name": name, "label": name.replace("_", " ").title(), "kind": "private"} for name in _custom_paths()
    ]


def load_allocator(name: str) -> tuple[Allocator, str]:
    """Return callable and source hash. HTTP callers can select names, never paths."""
    if name == "equal_weight":
        return allocate, hashlib.sha256(Path(__file__).with_name("equal.py").read_bytes()).hexdigest()
    path = _custom_paths().get(name)
    if path is None:
        raise ValueError(f"Unknown allocator: {name}")
    source = path.read_bytes()
    module = ModuleType(f"numereng_custom_allocator_{name}")
    module.__file__ = str(path)
    try:
        exec(compile(source, str(path), "exec"), module.__dict__)
    except Exception as exc:
        raise ValueError(f"Custom allocator {name} could not be loaded") from exc
    function = getattr(module, "allocate", None)
    if not callable(function):
        raise ValueError(f"Custom allocator {name} must define allocate(context)")
    return cast(Allocator, function), hashlib.sha256(source).hexdigest()
