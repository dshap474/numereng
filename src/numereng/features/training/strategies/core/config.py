"""Config helpers for unified training engine resolution."""

from __future__ import annotations

from typing import Literal

from numereng.config.datasets import is_unity, target_horizon_days
from numereng.features.training.errors import TrainingConfigError
from numereng.features.training.strategies.core.protocol import TrainingProfile

OFFICIAL_WINDOW_SIZE_ERAS = 156
OFFICIAL_INITIAL_TRAIN_ERAS = 156
ANNUAL_WINDOW_SIZE_ERAS = 52
BIENNIAL_WINDOW_SIZE_ERAS = 104
PURGED_WALK_FORWARD_PROFILES: frozenset[str] = frozenset(
    {"purged_walk_forward", "purged_walk_forward_52w", "purged_walk_forward_104w"}
)


def as_config_mapping(value: object, *, field: str) -> dict[str, object]:
    """Validate one config section as a mapping."""
    if value is None:
        return {}
    if isinstance(value, dict):
        return dict(value)
    raise TrainingConfigError(f"training_engine_field_not_mapping:{field}")


def infer_target_horizon(data_config: dict[str, object]) -> Literal["20d", "60d"]:
    """Resolve target horizon from explicit config or target name."""
    target_col = str(data_config.get("target_col", "target"))
    days = target_horizon_days(target_col)
    explicit_horizon = data_config.get("target_horizon")
    if explicit_horizon is not None:
        horizon = _coerce_target_horizon(explicit_horizon)
        if days in {20, 60} and horizon != f"{days}d":
            raise TrainingConfigError("training_target_horizon_mismatch")
        return horizon
    if target_col == "target":
        return "60d" if is_unity(str(data_config.get("data_version", "v5.3"))) else "20d"
    if days == 60:
        return "60d"
    if days == 20:
        return "20d"
    if days is not None:
        raise TrainingConfigError(
            f"training_engine_target_horizon_unsupported:{days}d:target_horizon_required:choose_20d_or_60d"
        )
    raise TrainingConfigError("training_engine_target_horizon_ambiguous")


def default_embargo_for_horizon(horizon: Literal["20d", "60d"]) -> int:
    """Return default official-style embargo per target horizon."""
    if horizon == "60d":
        return 16
    return 8


def parse_training_profile(value: object) -> TrainingProfile:
    """Coerce one training profile value."""
    profile = str(value)
    if profile == "submission":
        raise TrainingConfigError("training_profile_renamed:submission->full_history_refit")
    if profile not in {
        "simple",
        "purged_walk_forward",
        "purged_walk_forward_52w",
        "purged_walk_forward_104w",
        "full_history_refit",
    }:
        raise TrainingConfigError(f"training_profile_unknown:{profile}")
    return profile  # type: ignore[return-value]


def parse_legacy_training_engine_mode(value: object) -> TrainingProfile:
    """Map legacy training engine mode values into canonical training profiles."""
    mode = str(value)
    if mode == "official":
        return "purged_walk_forward"
    if mode == "full_history":
        return "full_history_refit"
    if mode == "custom":
        raise TrainingConfigError("training_profile_legacy_custom_not_supported")
    raise TrainingConfigError(f"training_engine_unknown:{mode}")


def _coerce_target_horizon(value: object) -> Literal["20d", "60d"]:
    horizon = str(value).lower()
    if horizon not in {"20d", "60d"}:
        raise TrainingConfigError("training_engine_target_horizon_invalid")
    return horizon  # type: ignore[return-value]
