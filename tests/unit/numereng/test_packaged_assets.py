"""Check packaged asset boundaries and skill inventory.

USAGE: uv run pytest tests/unit/numereng/test_packaged_assets.py
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from numereng.assets import assets_root, shipped_skill_ids, shipped_skills_root

# --------------------------------------------------------------------------- #
# Packaging manifest
# --------------------------------------------------------------------------- #


def _packaging_manifest() -> tuple[str, ...]:
    manifest_path = shipped_skills_root() / "SHIPPED.txt"
    skill_ids: list[str] = []
    for raw_line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line in skill_ids:
            continue
        skill_ids.append(line)
    return tuple(skill_ids)


# --------------------------------------------------------------------------- #
# Asset checks
# --------------------------------------------------------------------------- #


def test_packaged_assets_are_curated_and_local_path_free() -> None:
    packaged_assets_root = assets_root()
    packaged_numerai_docs_root = packaged_assets_root / "docs" / "numerai"

    assert not packaged_numerai_docs_root.exists()
    assert not any((packaged_assets_root / "docs").rglob(".forum_scraper_state.json"))

    forbidden_patterns = (
        re.compile(r"/Users/[A-Za-z0-9._-]+/"),
        re.compile(r"[A-Z]:\\Users\\[A-Za-z0-9._-]+\\"),
        re.compile(r"\b[A-Z][a-z]+'s PC\b"),
    )
    text_extensions = {".md", ".txt", ".json", ".yaml", ".yml", ".py", ".sh", ".ps1"}
    for path in packaged_assets_root.rglob("*"):
        if not path.is_file() or path.suffix not in text_extensions:
            continue
        payload = path.read_text(encoding="utf-8")
        assert all(pattern.search(payload) is None for pattern in forbidden_patterns), path


def test_packaged_shipped_skills_match_packaging_manifest() -> None:
    expected = _packaging_manifest()
    packaged = tuple(sorted(path.name for path in shipped_skills_root().iterdir() if path.is_dir()))

    assert expected == shipped_skill_ids()
    assert packaged == tuple(sorted(expected))
    for skill_id in expected:
        src_dir = Path(".agents/skills") / skill_id
        dst_dir = shipped_skills_root() / skill_id
        assert (src_dir / "SKILL.md").is_file()
        src_files = sorted(
            p.relative_to(src_dir)
            for p in src_dir.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
        )
        dst_files = sorted(
            p.relative_to(dst_dir)
            for p in dst_dir.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
        )
        assert src_files == dst_files, (
            f"packaged skill file list drift for {skill_id}; run scripts/sync_packaged_assets.sh"
        )
        for rel in src_files:
            assert (src_dir / rel).read_bytes() == (dst_dir / rel).read_bytes(), (
                f"packaged skill content drift for {skill_id}/{rel}; run scripts/sync_packaged_assets.sh"
            )


def test_machine_specific_remote_profiles_are_not_tracked() -> None:
    result = subprocess.run(
        [
            "git",
            "ls-files",
            "src/numereng/platform/remotes/profiles/*.yaml",
            "src/numereng/platform/remotes/profiles/*.yml",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    tracked_profiles = sorted(Path(line).name for line in result.stdout.splitlines() if line)

    assert tracked_profiles == []
