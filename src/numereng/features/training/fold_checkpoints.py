"""Atomic CV prediction checkpoints bound to the training inputs and implementation.

USAGE:
    checkpoints = FoldCheckpoints(directory, identity, source_files)
    result = checkpoints.load(fold, signature)
    checkpoints.save(fold, signature, predictions, metadata)

A manifest entry commits one complete parquet. Uncommitted files are ignored;
committed but corrupt or incompatible checkpoints fail closed.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import json
import os
import tempfile
from pathlib import Path
from typing import cast

import pandas as pd

from numereng.features.training.errors import TrainingError
from numereng.features.training.model_factory import _resolve_model_class
from numereng.features.training.models import LazyParquetFoldDataProvider, ModelDataLoader
from numereng.features.training.run_store import compute_config_hash
from numereng.platform.parquet import write_parquet

# --------------------------------------------------------------------------- #
# Input identity and eligibility for retrying an interrupted run
# --------------------------------------------------------------------------- #

CHECKPOINT_DIRECTORY = Path("artifacts/checkpoints")
_CHECKPOINT_VERSION = 1


def resumable_run_manifest(run_dir: Path, context: dict[str, object]) -> dict[str, object] | None:
    """Allow only unfinished runs with matching committed checkpoint identities."""
    path = run_dir / CHECKPOINT_DIRECTORY / "manifest.json"
    if not path.is_file():
        return None
    checkpoint = _read_mapping(path)
    manifest = _read_mapping(run_dir / "run.json")
    if manifest.get("status") == "FINISHED":
        return None
    identity = cast(dict[str, object], checkpoint.get("identity"))
    if (
        checkpoint.get("schema_version") != _CHECKPOINT_VERSION
        or not isinstance(identity, dict)
        or identity.get("context") != context
        or not isinstance(checkpoint.get("folds"), dict)
        or manifest.get("status") not in {"RUNNING", "FAILED", "CANCELED", "STALE"}
        or manifest.get("run_hash") != context.get("run_hash")
        or manifest.get("experiment_id") != context.get("experiment_id")
    ):
        raise TrainingError(f"training_checkpoint_identity_mismatch:{run_dir.name}")
    return manifest


def checkpoint_identity(
    *,
    data_loader: object,
    model_type: str,
    model_config: dict[str, object],
    settings: dict[str, object],
    context: dict[str, object],
) -> tuple[dict[str, object], dict[str, dict[str, int]]]:
    """Fingerprint native providers, model code and resolved settings once per attempt."""
    files: dict[str, dict[str, int]] = {}
    if isinstance(data_loader, LazyParquetFoldDataProvider):
        for path in data_loader.source_paths:
            files[str(path.resolve())] = _file_identity(path)
        data: dict[str, object] = {
            "provider": "lazy_parquet",
            "files": dict(files),
            "source_order": [str(path.resolve()) for path in data_loader.source_paths],
            "joins": [
                {"column": join.column, "frame": _frame_identity(join.frame)} for join in data_loader.join_columns
            ],
            "include_validation_only": data_loader.include_validation_only,
            "keep_validation_nulls": data_loader.keep_validation_nulls,
        }
    elif isinstance(data_loader, ModelDataLoader):
        columns = list(
            dict.fromkeys(
                [
                    *data_loader.x_cols,
                    data_loader.era_col,
                    data_loader.target_col,
                    *([data_loader.id_col] if data_loader.id_col else []),
                ]
            )
        )
        # Hash columns independently: do not allocate another wide feature matrix.
        data = {
            "provider": "materialized",
            "columns": {name: _frame_identity(data_loader.full[name].to_frame()) for name in columns},
        }
    else:
        raise TrainingError("training_checkpoint_provider_unsupported")
    model_class = _resolve_model_class(model_type, model_config)
    source = inspect.getsourcefile(model_class)
    if source is None:
        raise TrainingError("training_checkpoint_model_source_unavailable")
    package_root = Path(__file__).resolve().parents[2]
    roots = [package_root]
    model_root = Path(source).resolve().parent
    if not model_root.is_relative_to(package_root):
        roots.append(model_root)
    code: dict[str, str] = {}
    for root in roots:
        for path in sorted(root.rglob("*.py")):
            code[str(path.resolve())] = _file_sha256(path)
            files[str(path.resolve())] = _file_identity(path)
    versions: dict[str, str | None] = {}
    for package in ("numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "joblib", "lightgbm", "xgboost", "torch"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    native_libraries: dict[str, str] = {}
    if model_type == "LGBMRegressor":
        import lightgbm.basic as lgb_basic

        library = Path(lgb_basic._LIB._name).resolve()
        native_libraries[str(library)] = _file_sha256(library)
        files[str(library)] = _file_identity(library)
    identity = {
        "context": context,
        "settings": settings,
        "data": data,
        "selection": {
            "x_cols": list(data_loader.x_cols),
            "era_col": data_loader.era_col,
            "target_col": data_loader.target_col,
            "id_col": data_loader.id_col,
        },
        "code": code,
        "versions": versions,
        "native_libraries": native_libraries,
    }
    # Normalize tuple/NumPy/date values in the same way as the saved JSON.
    return json.loads(json.dumps(identity, default=str)), files


# --------------------------------------------------------------------------- #
# Committed prediction files and integrity checks
# --------------------------------------------------------------------------- #


class FoldCheckpoints:
    """One caller-owned checkpoint manifest; parallel workers return results to it."""

    def __init__(self, directory: Path, identity: dict[str, object], source_files: dict[str, dict[str, int]]) -> None:
        self.directory = directory
        self.path = directory / "manifest.json"
        self.source_files = source_files
        directory.mkdir(parents=True, exist_ok=True)
        self.manifest: dict[str, object]
        if self.path.exists():
            self.manifest = _read_mapping(self.path)
            if (
                self.manifest.get("schema_version") != _CHECKPOINT_VERSION
                or self.manifest.get("identity") != identity
                or not isinstance(self.manifest.get("folds"), dict)
            ):
                raise TrainingError(f"training_checkpoint_identity_mismatch:{directory}")
        else:
            self.manifest = {"schema_version": _CHECKPOINT_VERSION, "identity": identity, "folds": {}}
            _write_json_atomic(self.path, self.manifest)
        self.folds = cast(dict[str, object], self.manifest["folds"])

    def check_sources(self) -> None:
        """Reject source files changed during this attempt, before any reuse/commit."""
        for name, expected in self.source_files.items():
            try:
                actual = _file_identity(Path(name))
            except OSError as exc:
                raise TrainingError(f"training_checkpoint_source_changed:{name}") from exc
            if actual != expected:
                raise TrainingError(f"training_checkpoint_source_changed:{name}")

    def load(self, fold: int, signature: str) -> tuple[pd.DataFrame, dict[str, object]] | None:
        """Read a complete fold; never silently accept damaged committed output."""
        self.check_sources()
        raw_record = self.folds.get(str(fold))
        if raw_record is None:
            return None
        path = self.directory / f"fold_{fold:04d}.parquet"
        if not isinstance(raw_record, dict):
            raise TrainingError(f"training_checkpoint_fold_mismatch:{fold}")
        record = cast(dict[str, object], raw_record)
        if record.get("signature") != signature:
            raise TrainingError(f"training_checkpoint_fold_mismatch:{fold}")
        try:
            if _file_sha256(path) != record.get("sha256"):
                raise ValueError("checksum mismatch")
            predictions = pd.read_parquet(path)
            metadata = cast(dict[str, object], record.get("metadata"))
            if (
                not isinstance(metadata, dict)
                or metadata.get("fold") != fold
                or metadata.get("val_rows") != len(predictions)
                or "prediction" not in predictions
                or "cv_fold" not in predictions
                or not predictions["cv_fold"].eq(fold).all()
            ):
                raise ValueError("invalid fold metadata")
        except Exception as exc:
            raise TrainingError(f"training_checkpoint_corrupt:{fold}:{path}") from exc
        return predictions, metadata

    def save(self, fold: int, signature: str, predictions: pd.DataFrame, metadata: dict[str, object]) -> None:
        """Write the parquet first, then atomically commit its checksum and metadata."""
        self.check_sources()
        path = self.directory / f"fold_{fold:04d}.parquet"
        temporary = _temporary_path(path)
        try:
            write_parquet(predictions, temporary, index=False)
            _commit_file(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        self.folds[str(fold)] = {
            "signature": signature,
            "sha256": _file_sha256(path),
            "metadata": metadata,
        }
        _write_json_atomic(self.path, self.manifest)


def fold_signature(train_eras: list[object], val_eras: list[object], descriptor: dict[str, object]) -> str:
    """Bind a fold to its full ordered training/validation dates and purge layout."""
    return compute_config_hash({"train_eras": train_eras, "val_eras": val_eras, "descriptor": descriptor})


# --------------------------------------------------------------------------- #
# Bounded hashing and atomic persistence
# --------------------------------------------------------------------------- #


def _frame_identity(frame: pd.DataFrame) -> dict[str, object]:
    digest = hashlib.sha256()
    for start in range(0, len(frame), 65536):
        digest.update(pd.util.hash_pandas_object(frame.iloc[start : start + 65536], index=True).to_numpy().tobytes())
    return {
        "columns": list(frame.columns),
        "dtypes": [str(dtype) for dtype in frame.dtypes],
        "rows": len(frame),
        "sha256": digest.hexdigest(),
    }


def _file_identity(path: Path) -> dict[str, int]:
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns}


def _file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _read_mapping(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("expected object")
        return value
    except (OSError, ValueError) as exc:
        raise TrainingError(f"training_checkpoint_invalid_manifest:{path}") from exc


def _temporary_path(path: Path) -> Path:
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    return Path(name)


def _commit_file(temporary: Path, path: Path) -> None:
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    temporary.replace(path)
    if os.name != "nt":
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _write_json_atomic(path: Path, value: dict[str, object]) -> None:
    temporary = _temporary_path(path)
    try:
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
        _commit_file(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
