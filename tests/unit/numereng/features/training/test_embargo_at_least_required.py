"""data.embargo_eras must raise the walk-forward gap, not lose to dispatch setdefault.

USAGE:
    pytest tests/unit/numereng/features/training/test_embargo_at_least_required.py -q
"""

from __future__ import annotations

from numereng.features.training._pipeline import _coerce_int
from numereng.features.training.cv import era_cv_splits
from numereng.features.training.strategies.core.dispatch import resolve_training_engine


def test_required_embargo_widens_20d_dispatch_gap_in_real_splits() -> None:
    plan = resolve_training_engine(training_config={}, data_config={"target_col": "target_cyrusd_20"})
    assert plan.cv_config["embargo"] == 8
    cv_config = dict(plan.cv_config)
    required = 16
    cv_config["embargo"] = max(_coerce_int(cv_config.get("embargo"), default=0), required)
    assert cv_config["embargo"] == 16

    eras = [f"{index:04d}" for index in range(1, 400)]
    native = era_cv_splits(eras, embargo=8, chunk_size=156)
    conservative = era_cv_splits(eras, embargo=16, chunk_size=156)
    assert native and conservative
    native_train, native_val = native[0]
    cons_train, cons_val = conservative[0]
    assert native_val == cons_val
    assert len(cons_train) == len(native_train) - 8
    gap = int(cons_val[0]) - int(cons_train[-1])
    assert gap == 17
