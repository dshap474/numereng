"""Run portable runtime tests away from live state, then repository-aware checks in place.

USAGE:
    uv run python scripts/run-tests.py -q --cov=numereng --cov=numereng_viz
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

# --------------------------------------------------------------------------- #
# Portable workspace runner
# --------------------------------------------------------------------------- #


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    environment = {**os.environ, "COVERAGE_FILE": str(root / ".coverage")}
    repository_checks = (
        root / "tests/unit/numereng/test_packaged_assets.py",
        root / "tests/unit/numereng/config/test_hpo.py",
    )
    arguments = sys.argv[1:]
    coverage_config = (
        [f"--cov-config={root / 'pyproject.toml'}"]
        if any(argument.startswith("--cov=") for argument in arguments)
        else []
    )
    with tempfile.TemporaryDirectory(prefix="numereng-tests-") as workspace:
        runtime = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                str(root / "tests"),
                *(f"--ignore={path}" for path in repository_checks),
                *arguments,
                *coverage_config,
            ],
            cwd=workspace,
            env=environment,
            check=False,
        )
    coverage = ["--cov-append"] if any(argument.startswith("--cov=") for argument in arguments) else []
    assets = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            *(str(path) for path in repository_checks),
            *arguments,
            *coverage_config,
            *coverage,
        ],
        cwd=root,
        env=environment,
        check=False,
    )
    return runtime.returncode or assets.returncode


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


if __name__ == "__main__":
    raise SystemExit(main())
