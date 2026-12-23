"""Repository helpers for training configuration, bounded data IO, and artifacts.

USAGE:
    load_fold_data_lazy(paths, eras=["0001"], columns=cols, era_col="era", id_col="id")
    load_full_data(client, "v5.3", "non_downsampled", features, "era", "target", "id")
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from numereng.config.datasets import is_unity
from numereng.config.training import (
    TrainingConfigLoaderError,
    load_training_config_json,
    validate_training_config_payload,
)
from numereng.config.workspace import resolve_runtime_path, runtime_name, runtime_spelling
from numereng.features.scoring.artifacts import PersistedScoringArtifacts, persist_scoring_artifacts
from numereng.features.scoring.models import CanonicalScoringStage, ScoringArtifactBundle
from numereng.features.store.layout import ensure_store_root_not_nested
from numereng.features.training._bounded_parquet import read_training_parquet
from numereng.features.training.client import TrainingDataClient
from numereng.features.training.errors import TrainingConfigError, TrainingDataError
from numereng.platform.parquet import write_parquet

DEFAULT_DATASETS_DIR = Path(".numereng") / "datasets"
DEFAULT_STORE_DIR = Path(".numereng")
DEFAULT_BASELINES_DIR = DEFAULT_DATASETS_DIR / "baselines"
DEFAULT_ACTIVE_BENCHMARK_DIR = DEFAULT_BASELINES_DIR / "active_benchmark"
DEFAULT_ACTIVE_BENCHMARK_PREDICTIONS = DEFAULT_ACTIVE_BENCHMARK_DIR / "predictions.parquet"
DEFAULT_ACTIVE_BENCHMARK_METADATA = DEFAULT_ACTIVE_BENCHMARK_DIR / "benchmark.json"
DEFAULT_BENCHMARK_MODEL = "v52_lgbm_ender20"
_DEFAULT_BENCHMARK_MODEL_BASENAME = "lgbm_ender20"
DEFAULT_DATASET_VARIANT = "non_downsampled"
_SUPPORTED_DATASET_VARIANTS = {"non_downsampled", "downsampled"}
_DOWNSAMPLED_VARIANT_FILENAME_MAP: dict[str, str] = {
    "full.parquet": "downsampled_full.parquet",
    "full_benchmark_models.parquet": "downsampled_full_benchmark_models.parquet",
}


def default_benchmark_model(data_version: str) -> str:
    """Version-tagged default benchmark model (`v5.3` -> `v53_lgbm_ender20`).

    Numerai prefixes each benchmark parquet's model columns with that dataset's version tag, so
    the default column name must follow the data version instead of staying pinned to one release.
    """
    if is_unity(data_version):
        return "lgbm_jupiter_60"
    version = re.match(r"^v(\d+)\.(\d+)", data_version)
    if version is None:
        return DEFAULT_BENCHMARK_MODEL
    return f"v{version[1]}{version[2]}_{_DEFAULT_BENCHMARK_MODEL_BASENAME}"


def load_config(config_path: Path) -> dict[str, object]:
    """Load canonical training config from one `.json` file."""
    try:
        return load_training_config_json(config_path)
    except TrainingConfigLoaderError as exc:
        raise TrainingConfigError(str(exc)) from exc


def config_from_image(image: dict[str, object]) -> dict[str, object]:
    """The canonical training config of a caller's already-read image of a config file (validated as load_config
    validates the file; a fresh dump), the file never reopened."""
    try:
        return validate_training_config_payload(image)
    except TrainingConfigLoaderError as exc:
        raise TrainingConfigError(str(exc)) from exc


def resolve_results_path(config: dict[str, object], config_path: Path, results_dir: Path) -> Path:
    """Resolve canonical run results path."""
    _ = (config, config_path)
    return results_dir / "results.json"


def resolve_predictions_path(config: dict[str, object], config_path: Path, predictions_dir: Path) -> Path:
    """Resolve output path for run prediction parquet."""
    output_config = _as_dict(config.get("output"), field="output")
    predictions_name = output_config.get("predictions_name")
    if not predictions_name:
        predictions_name = output_config.get("results_name") or config_path.stem
    return predictions_dir / f"{predictions_name}.parquet"


def resolve_output_locations(
    config: dict[str, object],
    output_dir_override: Path | None,
    run_id: str,
) -> tuple[Path, Path, Path, Path, Path]:
    """Resolve run-scoped output locations from store-root defaults/overrides."""
    output_config = _as_dict(config.get("output"), field="output")

    store_root = _resolve_repo_dir(
        output_dir_override or output_config.get("output_dir"),
        DEFAULT_STORE_DIR,
    )
    try:
        ensure_store_root_not_nested(
            candidate_store_root=store_root,
            canonical_store_root=DEFAULT_STORE_DIR,
            error_code="training_output_store_root_noncanonical",
        )
    except ValueError as exc:
        raise TrainingConfigError(str(exc)) from exc
    baselines_dir = resolve_baselines_dir(config)

    run_dir = store_root / "runs" / run_id
    results_dir = run_dir
    predictions_dir = run_dir / "artifacts" / "predictions"
    scoring_dir = run_dir / "artifacts" / "scoring"
    return run_dir, baselines_dir, results_dir, predictions_dir, scoring_dir


def resolve_baselines_dir(config: dict[str, object], *, data_root: Path | None = None) -> Path:
    """The baseline-feature directory that training, the frozen baseline identity and evaluation attachment share.

    An explicitly configured `output.baselines_dir` or `data.baselines_dir` keeps its own resolution. Otherwise it is
    `<data_root>/baselines` of the store that owns the run (the data root spelled as the fit's consumers resolve it,
    e.g. store_datasets_root); with no data root, the process CWD default of resolve_output_locations."""
    output_config = _as_dict(config.get("output"), field="output")
    data_config = _as_dict(config.get("data"), field="data")
    explicit = output_config.get("baselines_dir") or data_config.get("baselines_dir")
    if explicit or data_root is None:
        return _resolve_repo_dir(explicit, DEFAULT_BASELINES_DIR)
    return Path(data_root) / "baselines"


def baselines_dir_spelling(config: dict[str, object], *, data_root: Path | None = None) -> Path:
    """resolve_baselines_dir's directory as it is configured, before any symlink is followed: an explicitly configured
    directory's workspace-profile-rebased absolute spelling (runtime_spelling, an alias kept:
    `resolve_baselines_dir(c, d) == baselines_dir_spelling(c, d).resolve()`), otherwise the very directory
    resolve_baselines_dir returns. A holder can then pin a teacher's configured name under the configured directory
    beside the file selected under its resolution."""
    output_config = _as_dict(config.get("output"), field="output")
    data_config = _as_dict(config.get("data"), field="data")
    explicit = output_config.get("baselines_dir") or data_config.get("baselines_dir")
    if not explicit:
        return resolve_baselines_dir(config, data_root=data_root)
    if not isinstance(explicit, (str, Path)):
        raise TrainingConfigError("training_output_path_invalid_type")
    return runtime_spelling(Path(explicit).expanduser())


def baselines_dir_name(config: dict[str, object], *, data_root: Path | None = None) -> str:
    """baselines_dir_spelling's directory as the kernel must look it up: an explicitly configured directory's own
    spelling kept whole (runtime_name: profile-rebased at a legacy store component only, no `.` component, repeated
    `/` or terminal marker normalized away), otherwise the very directory resolve_baselines_dir returns. A relative
    teacher name is looked up under it (baseline_predictions_name), so a directory alias whose target the kernel
    cannot reach (`missing/../dir`) reaches no teacher, as the frozen identity already judged it."""
    output_config = _as_dict(config.get("output"), field="output")
    data_config = _as_dict(config.get("data"), field="data")
    explicit = output_config.get("baselines_dir") or data_config.get("baselines_dir")
    if not explicit:
        return os.fspath(resolve_baselines_dir(config, data_root=data_root))
    if not isinstance(explicit, (str, Path)):
        raise TrainingConfigError("training_output_path_invalid_type")
    return runtime_name(explicit)


def resolve_metrics_path(run_dir: Path) -> Path:
    """Resolve canonical run metrics path."""
    return run_dir / "metrics.json"


def resolve_score_provenance_path(run_dir: Path) -> Path:
    """Resolve canonical run score-provenance path."""
    return run_dir / "score_provenance.json"


def resolve_runtime_snapshot_path(run_dir: Path) -> Path:
    """Resolve canonical live runtime snapshot path."""
    return run_dir / "runtime.json"


def _selected_root(data_root: Path, root_selected: bool) -> Path:
    """The physical dataset root: `data_root` itself when a public entry already selected it (selecting a physical
    `.numereng/datasets` again beside a profile-configured `db/datasets` would name the other store: selection is
    not idempotent there), else the caller's spelling selected through the workspace profile once."""
    return Path(data_root) if root_selected else resolve_runtime_path(data_root)


def resolve_active_benchmark_dir(*, data_root: Path = DEFAULT_DATASETS_DIR, root_selected: bool = False) -> Path:
    """The canonical active-benchmark directory of one dataset root: the root is resolved through the workspace
    profile exactly once (or is already selected: `root_selected`), then joined with `baselines/active_benchmark`.
    (Matching the default `.numereng/datasets` spelling against a configured root such as `db/datasets` nested the
    store's datasets inside itself.)"""

    relative = DEFAULT_ACTIVE_BENCHMARK_DIR.relative_to(DEFAULT_DATASETS_DIR)
    return (_selected_root(data_root, root_selected) / relative).resolve()


def active_benchmark_spellings(
    *, data_root: Path = DEFAULT_DATASETS_DIR, root_selected: bool = False
) -> tuple[Path, Path]:
    """The active-benchmark predictions and metadata NAMES: absolute under the data root resolved exactly as
    resolve_active_benchmark_dir resolves it, with nothing below the root followed (resolve_active_benchmark_paths is
    exactly these, resolved), so a reader can hold the configured location to the files it selected."""

    active_dir = _selected_root(data_root, root_selected) / DEFAULT_ACTIVE_BENCHMARK_DIR.relative_to(
        DEFAULT_DATASETS_DIR
    )
    return active_dir / DEFAULT_ACTIVE_BENCHMARK_PREDICTIONS.name, active_dir / DEFAULT_ACTIVE_BENCHMARK_METADATA.name


def resolve_active_benchmark_paths(
    *, data_root: Path = DEFAULT_DATASETS_DIR, root_selected: bool = False
) -> tuple[Path, Path]:
    """The active-benchmark predictions parquet and metadata json, both from one resolved directory."""

    active_dir = resolve_active_benchmark_dir(data_root=data_root, root_selected=root_selected)
    return (
        (active_dir / DEFAULT_ACTIVE_BENCHMARK_PREDICTIONS.name).resolve(),
        (active_dir / DEFAULT_ACTIVE_BENCHMARK_METADATA.name).resolve(),
    )


def resolve_active_benchmark_predictions_path(*, data_root: Path = DEFAULT_DATASETS_DIR) -> Path:
    """Resolve the canonical active-benchmark predictions parquet path."""

    return resolve_active_benchmark_paths(data_root=data_root)[0]


def resolve_active_benchmark_metadata_path(*, data_root: Path = DEFAULT_DATASETS_DIR) -> Path:
    """Resolve the canonical active-benchmark metadata json path."""

    return resolve_active_benchmark_paths(data_root=data_root)[1]


def resolve_run_manifest_path(run_dir: Path) -> Path:
    """Resolve canonical run manifest path."""
    return run_dir / "run.json"


def resolve_model_artifacts_dir(run_dir: Path) -> Path:
    """Resolve canonical fitted-model artifact directory for one run."""
    return run_dir / "artifacts" / "model"


def resolve_model_artifact_path(run_dir: Path) -> Path:
    """Resolve canonical fitted-model pickle path for one run."""
    return resolve_model_artifacts_dir(run_dir) / "model.pkl"


def resolve_model_manifest_path(run_dir: Path) -> Path:
    """Resolve canonical fitted-model manifest path for one run."""
    return resolve_model_artifacts_dir(run_dir) / "manifest.json"


def resolve_resolved_config_path(run_dir: Path) -> Path:
    """Resolve canonical resolved-config path for one run."""
    return run_dir / "resolved.json"


def resolve_data_path(path: str | Path | None, *, data_root: Path = DEFAULT_DATASETS_DIR) -> Path:
    """Resolve one data path relative to default dataset root."""
    return data_path_spelling(path, data_root=data_root).resolve()


def data_path_spelling(path: str | Path | None, *, data_root: Path = DEFAULT_DATASETS_DIR) -> Path:
    """The absolute spelling resolve_data_path reads, with the symlinks it names kept (`resolve_data_path(p) ==
    data_path_spelling(p).resolve()`): a reader holding the resolved file can pin the name it was given beside it."""
    if path is None:
        raise TrainingDataError("training_data_path_missing")

    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return runtime_spelling(candidate)

    data_root_resolved = resolve_runtime_path(data_root)
    data_root_suffix = data_root.parts[-2:] if len(data_root.parts) >= 2 else data_root.parts
    if data_root_suffix and candidate.parts[: len(data_root_suffix)] == data_root_suffix:
        if len(candidate.parts) > len(data_root_suffix):
            remainder = Path(*candidate.parts[len(data_root_suffix) :])
        else:
            remainder = Path()
        return data_root_resolved / remainder

    if candidate.resolve().is_relative_to(data_root_resolved):
        return candidate.absolute()

    return data_root_resolved / candidate


def resolve_data_version_root(
    *,
    data_root: Path = DEFAULT_DATASETS_DIR,
    data_version: str,
    dataset_variant: str = DEFAULT_DATASET_VARIANT,
    root_selected: bool = False,
) -> Path:
    """Resolve dataset-version directory for one data variant (`root_selected`: `data_root` is the physical directory
    a public entry already selected, used as is)."""
    resolved_root = _selected_root(data_root, root_selected)
    if dataset_variant in _SUPPORTED_DATASET_VARIANTS:
        return (resolved_root / data_version).resolve()
    raise TrainingConfigError("training_data_dataset_variant_invalid")


def resolve_variant_dataset_filename(*, dataset_variant: str, filename: str) -> str:
    """Resolve canonical dataset filename for one variant."""
    if dataset_variant == "non_downsampled":
        return filename
    if dataset_variant == "downsampled":
        return _DOWNSAMPLED_VARIANT_FILENAME_MAP.get(filename, filename)
    raise TrainingConfigError("training_data_dataset_variant_invalid")


def resolve_derived_dataset_path(
    *,
    data_root: Path = DEFAULT_DATASETS_DIR,
    data_version: str,
    dataset_variant: str = DEFAULT_DATASET_VARIANT,
    filename: str,
) -> Path:
    """Resolve path for locally-derived dataset artifacts outside canonical dataset cache."""
    data_root_resolved = resolve_runtime_path(data_root)
    if data_root_resolved.name == "datasets":
        derived_root = data_root_resolved.parent / "cache" / "derived_datasets"
    else:
        derived_root = data_root_resolved / "_derived"
    if dataset_variant not in _SUPPORTED_DATASET_VARIANTS:
        raise TrainingConfigError("training_data_dataset_variant_invalid")
    version_root = Path(data_version)
    resolved_filename = resolve_variant_dataset_filename(dataset_variant=dataset_variant, filename=filename)
    return (derived_root / version_root / resolved_filename).resolve()


def load_features(
    client: TrainingDataClient,
    data_version: str,
    feature_set: str,
    *,
    dataset_variant: str = DEFAULT_DATASET_VARIANT,
    data_root: Path = DEFAULT_DATASETS_DIR,
) -> list[str]:
    """Load feature list for one data version and feature set."""
    version_root = resolve_data_version_root(
        data_root=data_root,
        data_version=data_version,
        dataset_variant=dataset_variant,
    )
    features_filename = resolve_variant_dataset_filename(
        dataset_variant=dataset_variant,
        filename="features.json",
    )
    features_path = (version_root / features_filename).resolve()
    features_path.parent.mkdir(parents=True, exist_ok=True)

    if not features_path.exists():
        _safe_download(
            client,
            filename=f"{data_version}/features.json",
            dest_path=str(features_path),
        )

    try:
        with features_path.open("r", encoding="utf-8") as f:
            metadata = json.load(f)
    except json.JSONDecodeError as exc:
        raise TrainingDataError("training_features_json_invalid") from exc
    return feature_set_columns(metadata, feature_set)


def feature_set_columns(metadata: object, feature_set: str) -> list[str]:
    """The columns of one named feature set in a decoded features.json payload."""
    feature_sets = metadata.get("feature_sets") if isinstance(metadata, dict) else None
    if not isinstance(feature_sets, dict):
        raise TrainingDataError("training_features_json_missing_feature_sets")

    selected = feature_sets.get(feature_set)
    if not isinstance(selected, list):
        raise TrainingDataError(f"training_feature_set_not_found:{feature_set}")

    # Unity's country feature is text. The numeric model contract excludes it;
    # the remaining continuous features retain their original values.
    return [str(item) for item in selected if str(item) != "feature_country"]


def ensure_full_dataset(
    client: TrainingDataClient,
    data_version: str,
    *,
    dataset_variant: str = DEFAULT_DATASET_VARIANT,
    data_root: Path = DEFAULT_DATASETS_DIR,
) -> Path:
    """Ensure the supported downsampled full dataset exists locally."""
    if dataset_variant != "downsampled":
        raise TrainingConfigError("training_data_full_dataset_requires_downsampled")
    if is_unity(data_version):
        raise TrainingConfigError("unity_downsampled_dataset_unavailable")
    version_root = resolve_data_version_root(
        data_root=data_root,
        data_version=data_version,
        dataset_variant=dataset_variant,
    )
    full_filename = resolve_variant_dataset_filename(dataset_variant=dataset_variant, filename="full.parquet")
    full_path = (version_root / full_filename).resolve()
    if not full_path.exists():
        full_path.parent.mkdir(parents=True, exist_ok=True)
        _safe_download(client, filename=f"{data_version}/{full_filename}", dest_path=str(full_path))
    return full_path


def ensure_train_dataset(
    client: TrainingDataClient,
    data_version: str,
    *,
    dataset_variant: str = DEFAULT_DATASET_VARIANT,
    data_root: Path = DEFAULT_DATASETS_DIR,
) -> Path:
    """Ensure canonical train dataset exists locally and return the parquet path."""
    if dataset_variant == "downsampled":
        return ensure_full_dataset(
            client,
            data_version,
            dataset_variant=dataset_variant,
            data_root=data_root,
        )

    version_root = resolve_data_version_root(
        data_root=data_root,
        data_version=data_version,
        dataset_variant=dataset_variant,
    )
    train_filename = resolve_variant_dataset_filename(dataset_variant=dataset_variant, filename="train.parquet")
    train_path = (version_root / train_filename).resolve()
    if train_path.exists():
        return train_path

    train_path.parent.mkdir(parents=True, exist_ok=True)
    _safe_download(
        client,
        filename=f"{data_version}/train.parquet",
        dest_path=str(train_path),
    )
    return train_path


def ensure_split_dataset_paths(
    client: TrainingDataClient,
    data_version: str,
    *,
    dataset_variant: str = DEFAULT_DATASET_VARIANT,
    data_root: Path = DEFAULT_DATASETS_DIR,
) -> tuple[Path, Path]:
    """Ensure canonical train/validation parquet sources are available locally."""
    if dataset_variant == "downsampled":
        raise TrainingConfigError("training_data_dataset_variant_downsampled_disallows_split_sources")

    version_root = resolve_data_version_root(
        data_root=data_root,
        data_version=data_version,
        dataset_variant=dataset_variant,
    )
    train_filename = resolve_variant_dataset_filename(dataset_variant=dataset_variant, filename="train.parquet")
    validation_filename = resolve_variant_dataset_filename(
        dataset_variant=dataset_variant,
        filename="validation.parquet",
    )
    train_path = (version_root / train_filename).resolve()
    validation_path = (version_root / validation_filename).resolve()

    if not train_path.exists():
        train_path.parent.mkdir(parents=True, exist_ok=True)
        _safe_download(
            client,
            filename=f"{data_version}/train.parquet",
            dest_path=str(train_path),
        )

    if not validation_path.exists():
        validation_path.parent.mkdir(parents=True, exist_ok=True)
        _safe_download(
            client,
            filename=f"{data_version}/validation.parquet",
            dest_path=str(validation_path),
        )

    return train_path, validation_path


def resolve_fold_lazy_source_paths(
    client: TrainingDataClient,
    data_version: str,
    *,
    dataset_variant: str = DEFAULT_DATASET_VARIANT,
    dataset_scope: str = "train_only",
    data_root: Path = DEFAULT_DATASETS_DIR,
) -> tuple[Path, ...]:
    """Resolve parquet sources used by fold-lazy loading mode."""
    if dataset_variant == "downsampled":
        full_path = ensure_full_dataset(
            client,
            data_version,
            dataset_variant=dataset_variant,
            data_root=data_root,
        )
        return (full_path,)

    train_path, validation_path = ensure_split_dataset_paths(
        client,
        data_version,
        dataset_variant=dataset_variant,
        data_root=data_root,
    )
    if dataset_scope == "train_only":
        return (train_path,)
    if dataset_scope == "train_plus_validation":
        return (train_path, validation_path)
    raise TrainingConfigError("training_data_dataset_scope_invalid")


def _era_bound_key(value: object) -> int | str:
    """Normalize date/Timestamp/ISO-datetime string/integer era labels consistently for bound comparisons."""
    isoformat = getattr(value, "isoformat", None)
    if callable(isoformat):
        return _era_sort_key(str(isoformat())[:10])
    if isinstance(value, str):
        stripped = value.strip()
        if len(stripped) > 10 and stripped[4:5] == "-" and stripped[7:8] == "-" and stripped[10:11] in {"T", " "}:
            return _era_sort_key(stripped[:10])
    return _era_sort_key(value)


def _filter_eras_by_bounds(
    eras: Sequence[object],
    *,
    min_era: str | None = None,
    max_era: str | None = None,
) -> list[object]:
    """Filter chronological era labels inclusively to `[min_era, max_era]` using normalized sort keys."""
    if min_era is None and max_era is None:
        return list(eras)
    min_key = _era_bound_key(min_era) if min_era is not None else None
    max_key = _era_bound_key(max_era) if max_era is not None else None
    if min_key is not None and max_key is not None:
        if type(min_key) is not type(max_key):
            raise TrainingConfigError("training_data_era_bounds_unorderable")
        if min_key > max_key:  # type: ignore[operator]
            raise TrainingConfigError("training_data_era_bounds_invalid")
    filtered: list[object] = []
    for era in eras:
        key = _era_bound_key(era)
        if min_key is not None:
            if type(key) is not type(min_key):
                raise TrainingConfigError("training_data_era_bounds_unorderable")
            if key < min_key:  # type: ignore[operator]
                continue
        if max_key is not None:
            if type(key) is not type(max_key):
                raise TrainingConfigError("training_data_era_bounds_unorderable")
            if key > max_key:  # type: ignore[operator]
                continue
        filtered.append(era)
    return filtered


def list_lazy_source_eras(
    source_paths: tuple[Path, ...],
    *,
    era_col: str,
    target_col: str | None = None,
    include_validation_only: bool = True,
    min_era: str | None = None,
    max_era: str | None = None,
) -> list[object]:
    """Return sorted unique eras from lazy parquet sources, optionally bounded to `[min_era, max_era]`."""
    frame = read_training_parquet(
        [
            (path, _resolve_source_validation_filter(path, include_validation_only=include_validation_only))
            for path in source_paths
        ],
        columns=[era_col],
        era_col=era_col,
        target_col=target_col,
    )
    if era_col not in frame.columns:
        return []
    ordered = sorted(set(frame[era_col].tolist()), key=_era_sort_key)
    return _filter_eras_by_bounds(ordered, min_era=min_era, max_era=max_era)


# --------------------------------------------------------------------------- #
# Modeling data reads
# --------------------------------------------------------------------------- #


def load_fold_data_lazy(
    source_paths: tuple[Path, ...],
    *,
    eras: list[object],
    columns: list[str],
    era_col: str,
    id_col: str | None,
    include_validation_only: bool = True,
    row_ids: pd.Index | None = None,
    keep_validation_nulls: bool = False,
    target_col: str | None = None,
    feature_storage_dir: Path | None = None,
    labeled_only: bool = False,
    exact_columns: Sequence[str] = (),
) -> pd.DataFrame:
    """Load one fold with bounded decoding and one final feature allocation. `exact_columns` keep their stored values
    (read_training_parquet: decoded from their Parquet type alone), for a caller that compares stored values; every
    other read is unchanged."""
    if not eras:
        return pd.DataFrame(columns=columns)

    merged = read_training_parquet(
        [
            (path, _resolve_source_validation_filter(path, include_validation_only=include_validation_only))
            for path in source_paths
        ],
        columns=columns,
        eras=eras,
        era_col=era_col,
        keep_validation_nulls=keep_validation_nulls,
        target_col=target_col,
        row_ids=row_ids,
        id_col=id_col,
        feature_storage_dir=feature_storage_dir,
        labeled_only=labeled_only,
        exact_columns=exact_columns,
    )

    return _restore_id_column(merged, id_col)


def load_full_data(
    client: TrainingDataClient,
    data_version: str,
    dataset_variant: str,
    features: list[str],
    era_col: str,
    target_col: str,
    id_col: str | None,
    dataset_scope: str = "train_only",
    extra_cols: list[str] | None = None,
    *,
    data_root: Path = DEFAULT_DATASETS_DIR,
    metadata_only: bool = False,
    min_era: str | None = None,
    max_era: str | None = None,
) -> pd.DataFrame:
    """Load selected columns directly into their final combined feature storage."""
    extra_cols = extra_cols or []
    projected_features = [] if metadata_only else features
    projected_columns = _dedupe_columns([era_col, target_col, *projected_features, *extra_cols])
    if id_col:
        projected_columns = _dedupe_columns([*projected_columns, id_col])

    if dataset_variant == "downsampled":
        full_path = ensure_full_dataset(
            client,
            data_version,
            dataset_variant=dataset_variant,
            data_root=data_root,
        )
        source_specs = [(full_path, False)]
    elif dataset_scope == "train_only":
        train_path = ensure_train_dataset(
            client,
            data_version,
            dataset_variant=dataset_variant,
            data_root=data_root,
        )
        source_specs = [(train_path, False)]
    elif dataset_scope == "train_plus_validation":
        train_path, validation_path = ensure_split_dataset_paths(
            client,
            data_version,
            dataset_variant=dataset_variant,
            data_root=data_root,
        )
        source_specs = [(train_path, False), (validation_path, True)]
    else:
        raise TrainingConfigError("training_data_dataset_scope_invalid")

    bounded_eras: list[object] | None = None
    if min_era is not None or max_era is not None:
        era_frame = read_training_parquet(
            source_specs,
            columns=[era_col],
            era_col=era_col,
            target_col=target_col,
        )
        ordered_eras = (
            sorted(set(era_frame[era_col].tolist()), key=_era_sort_key) if era_col in era_frame.columns else []
        )
        bounded_eras = _filter_eras_by_bounds(ordered_eras, min_era=min_era, max_era=max_era)
        if not bounded_eras:
            raise TrainingDataError("training_data_era_bounds_empty")

    frame = read_training_parquet(
        source_specs,
        columns=projected_columns,
        era_col=era_col,
        eras=bounded_eras,
        required_columns=[era_col, target_col, *features],
        target_col=target_col,
        id_col=id_col,
    )

    # Upstream Numerai parquets persist `id` as the pandas index; the reader copies it to the id column per source
    # (a mixed train/validation layout keeps every id). A source without the id leaves it to the index fallback.
    return _restore_id_column(frame, id_col)


def _restore_id_column(frame: pd.DataFrame, id_col: str | None) -> pd.DataFrame:
    """Restore index IDs without consolidating the deliberately shared features."""
    if not id_col or id_col in frame.columns:
        return frame
    columns = {name: frame[name] for name in frame.columns}
    # IDs get their own small array so assigning an ID cannot mutate the index.
    columns[id_col] = pd.Series(frame.index.to_numpy(copy=True), index=frame.index, name=id_col, copy=False)
    return pd.DataFrame(columns, index=frame.index, copy=False)


def apply_missing_all_twos_as_nan(
    df: pd.DataFrame,
    feature_cols: list[str],
    era_col: str,
    missing_value: float,
) -> pd.DataFrame:
    """Replace per-era feature values with NaN when entire era has all 2s."""
    if not feature_cols:
        return df.copy(deep=False)

    updated = df.copy(deep=False)
    features = updated[feature_cols].astype("float32", copy=False)
    is_all_twos = features.eq(missing_value).groupby(updated[era_col]).transform("all")
    updated[feature_cols] = features.mask(is_all_twos, np.nan)
    return updated


def select_prediction_columns(
    predictions: pd.DataFrame,
    id_col: str | None,
    era_col: str,
    target_col: str,
) -> pd.DataFrame:
    """Filter output prediction columns into canonical ordering."""
    prediction_cols = [col for col in [id_col, era_col, target_col, "prediction", "cv_fold"] if col]
    prediction_cols = [col for col in prediction_cols if col in predictions.columns]
    return predictions[prediction_cols].copy()


def save_predictions(
    predictions: pd.DataFrame,
    config: dict[str, object],
    config_path: Path,
    predictions_dir: Path,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Persist OOF predictions parquet and return absolute+relative paths."""
    predictions_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = resolve_predictions_path(config, config_path, predictions_dir)
    _write_parquet(predictions, predictions_path, index=False)
    predictions_relative = predictions_path.relative_to(output_dir)
    return predictions_path, predictions_relative


def save_results(results: dict[str, object], results_path: Path) -> None:
    """Persist training results payload as JSON."""
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, sort_keys=True)


def save_metrics(metrics: dict[str, object], metrics_path: Path) -> None:
    """Persist run metrics payload as JSON."""
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, sort_keys=True)


def save_score_provenance(score_provenance: dict[str, object], score_provenance_path: Path) -> None:
    """Persist scoring provenance payload as JSON."""
    score_provenance_path.parent.mkdir(parents=True, exist_ok=True)
    with score_provenance_path.open("w", encoding="utf-8") as f:
        json.dump(score_provenance, f, indent=2, sort_keys=True)


def save_scoring_artifacts(
    artifacts: ScoringArtifactBundle,
    *,
    scoring_dir: Path,
    output_dir: Path,
    selected_stage: CanonicalScoringStage = "all",
) -> PersistedScoringArtifacts:
    """Persist canonical scoring artifacts and return their locations."""

    return persist_scoring_artifacts(
        artifacts,
        scoring_dir=scoring_dir,
        output_dir=output_dir,
        selected_stage=selected_stage,
    )


def seed_active_benchmark(
    *,
    source_dir: Path,
    predictions_filename: str,
    metadata_filename: str = "baseline.json",
    data_root: Path = DEFAULT_DATASETS_DIR,
) -> tuple[Path, Path]:
    """Copy one baseline directory into the canonical active-benchmark paths."""

    source_predictions = (source_dir / predictions_filename).resolve()
    source_metadata = (source_dir / metadata_filename).resolve()
    if not source_predictions.is_file():
        raise TrainingDataError(f"training_active_benchmark_predictions_not_found:{source_predictions}")
    if not source_metadata.is_file():
        raise TrainingDataError(f"training_active_benchmark_metadata_not_found:{source_metadata}")

    active_dir = resolve_active_benchmark_dir(data_root=data_root)
    active_dir.mkdir(parents=True, exist_ok=True)
    predictions_dest, metadata_dest = resolve_active_benchmark_paths(data_root=data_root)
    predictions_dest.write_bytes(source_predictions.read_bytes())
    metadata_payload = json.loads(source_metadata.read_text(encoding="utf-8"))
    if not isinstance(metadata_payload, dict):
        raise TrainingDataError(f"training_active_benchmark_metadata_invalid:{source_metadata}")
    benchmark_payload = dict(metadata_payload)
    benchmark_payload["source_path"] = str(source_dir.resolve())
    benchmark_payload["predictions_file"] = predictions_dest.name
    benchmark_payload["pred_col"] = "prediction"
    benchmark_payload.setdefault("created_at", None)
    metadata_dest.write_text(json.dumps(benchmark_payload, indent=2, sort_keys=True), encoding="utf-8")
    return predictions_dest, metadata_dest


def save_resolved_config(config: dict[str, object], resolved_config_path: Path) -> None:
    """Persist resolved config snapshot for one run."""
    resolved_config_path.parent.mkdir(parents=True, exist_ok=True)
    with resolved_config_path.open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, sort_keys=True, default=str)


def save_run_manifest(manifest: dict[str, object], manifest_path: Path) -> None:
    """Persist run manifest atomically."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    tmp_path.replace(manifest_path)


def _resolve_repo_dir(path: object, default: Path) -> Path:
    if not path:
        return resolve_runtime_path(default)

    if isinstance(path, Path):
        candidate = path.expanduser()
    elif isinstance(path, str):
        candidate = Path(path).expanduser()
    else:
        raise TrainingConfigError("training_output_path_invalid_type")

    if candidate.is_absolute():
        return resolve_runtime_path(candidate)

    return resolve_runtime_path(candidate)


def _safe_download(client: TrainingDataClient, *, filename: str, dest_path: str) -> None:
    try:
        client.download_dataset(filename=filename, dest_path=dest_path)
    except Exception as exc:
        raise TrainingDataError(f"training_dataset_download_failed:{filename}") from exc


def _resolve_source_validation_filter(path: Path, *, include_validation_only: bool) -> bool:
    """Apply validation-only filtering only for validation parquet sources."""
    if not include_validation_only:
        return False

    source_name = path.name.lower()
    return "validation" in source_name and "train" not in source_name


def _dedupe_columns(columns: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for col in columns:
        if col in seen:
            continue
        seen.add(col)
        ordered.append(col)
    return ordered


def _era_sort_key(era: object) -> int | str:
    if isinstance(era, (int, np.integer)):
        return int(era)
    if isinstance(era, str):
        if era.isdigit():
            return int(era)
        return era
    return str(era)


def _write_parquet(df: pd.DataFrame, path: Path, *, index: bool) -> None:
    try:
        write_parquet(df, path, index=index)
    except ImportError as exc:
        raise TrainingDataError("training_data_parquet_engine_missing") from exc
    except Exception as exc:
        raise TrainingDataError(f"training_data_parquet_write_failed:{path}") from exc


def _as_dict(value: object, *, field: str) -> dict[str, object]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return cast(dict[str, object], value)
    raise TrainingConfigError(f"training_config_field_not_mapping:{field}")
