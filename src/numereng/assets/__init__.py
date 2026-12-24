"""Paths to packaged numereng assets shipped with the Python package."""

from __future__ import annotations

from pathlib import Path

_ASSETS_ROOT = Path(__file__).resolve().parent


def assets_root() -> Path:
    return _ASSETS_ROOT


def viz_static_root() -> Path:
    return _ASSETS_ROOT / "viz_static"


def docs_root(domain: str) -> Path:
    if domain not in {"numerai", "numereng"}:
        raise ValueError(f"unsupported docs domain: {domain}")
    return _ASSETS_ROOT / "docs" / domain


def docs_assets_root() -> Path:
    return _ASSETS_ROOT / "docs" / "assets"


__all__ = [
    "assets_root",
    "docs_assets_root",
    "docs_root",
    "viz_static_root",
]
