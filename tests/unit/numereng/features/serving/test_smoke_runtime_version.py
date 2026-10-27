"""Check that hosted runtime labels select the actual smoke-test interpreter.

USAGE: uv run pytest tests/unit/numereng/features/serving/test_smoke_runtime_version.py
"""

import pytest

from numereng.features.serving.service import _docker_python_version

# --------------------------------------------------------------------------- #
# Supported runtime labels and unrelated image names
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("label", "expected"),
    [("Python 3.12", "3.12"), ("Python 3.11", "3.11"), ("custom-image", None)],
)
def test_hosted_label_selects_python_version(label, expected):
    assert _docker_python_version(label) == expected
