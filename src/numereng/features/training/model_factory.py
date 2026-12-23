"""Resolve built-in/custom models and their input ownership capabilities.

USAGE:
    model = build_model("LGBMRegressor", {}, {})
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

from numereng.config.settings import load_settings
from numereng.config.workspace import resolve_runtime_path
from numereng.features.models.lgbm import LGBMRegressor
from numereng.features.models.xgboost import XGBoostRegressor
from numereng.features.training.errors import TrainingModelError
from numereng.features.training.target_transforms import TargetTransformWrapper

CUSTOM_MODULE_PREFIX = "numereng_custom_"

_BUILTIN_MODELS = {
    "LGBMRegressor": LGBMRegressor,
    "XGBoostRegressor": XGBoostRegressor,
}
_RESEARCH_SEED_PARAM_NAMES = ("random_state", "seed")
_RESEARCH_SUPPORTED_BUILTINS = frozenset(_BUILTIN_MODELS)


# --------------------------------------------------------------------------- #
# Model discovery and capabilities
# --------------------------------------------------------------------------- #


def _resolve_custom_models_root() -> Path:
    """Return the tracked repository custom model directory."""

    return (Path(__file__).resolve().parents[1] / "models" / "custom_models").resolve()


def custom_module_name(module_path: Path) -> str:
    """Name the synthetic `sys.modules` entry one plugin file is imported under.

    The name is derived from the absolute path, so it is machine-specific and only
    exists inside a process that actually imported the plugin. Anything that reloads
    a pickled custom model in a fresh process must rebind that name itself.
    """

    return CUSTOM_MODULE_PREFIX + hashlib.md5(str(module_path.resolve()).encode("utf-8")).hexdigest()[:12]


def import_custom_model_module(module_path: Path) -> ModuleType:
    """Import one plugin file under its synthetic module name and register it."""

    module_name = custom_module_name(module_path)
    cached = sys.modules.get(module_name)
    if cached is not None:
        return cached

    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise TrainingModelError(f"training_model_custom_module_invalid:{module_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:  # noqa: BLE001
        sys.modules.pop(module_name, None)
        message = str(exc)
        if message.startswith("training_model_"):
            raise TrainingModelError(message) from exc
        raise TrainingModelError(f"training_model_custom_module_load_failed:{module_path}") from exc
    return module


def iter_custom_model_modules() -> list[ModuleType]:
    """Import every discoverable plugin module, skipping ones that fail to import.

    Discovery is best-effort on purpose: a plugin whose optional backend is missing
    must not block callers that only need a different plugin's class.
    """

    modules: list[ModuleType] = []
    for module_file in _iter_module_paths(None):
        try:
            modules.append(import_custom_model_module(module_file))
        except TrainingModelError:
            continue
    return modules


def _load_model_registry(module_path: Path) -> dict[str, Any]:
    """Load a module and return its MODEL_REGISTRY mapping."""
    module = import_custom_model_module(module_path)
    registry = getattr(module, "MODEL_REGISTRY", None)
    if not isinstance(registry, dict):
        raise TrainingModelError(f"training_model_registry_missing_or_invalid:{module_path}")
    return registry


def _is_discovery_test_module(path: Path, workspace_root: Path) -> bool:
    """Return True for pytest modules that discovery must not import as plugins."""
    if path.name.startswith("test_") or path.name.endswith("_test.py"):
        return True

    try:
        relative = path.relative_to(workspace_root)
    except ValueError:
        return False
    return "tests" in relative.parts[:-1]


def _iter_module_paths(module_path: str | None) -> list[Path]:
    """Return candidate plugin module paths."""
    workspace_root = _resolve_custom_models_root()
    if module_path is None:
        module_paths: list[Path] = []
        seen: set[Path] = set()
        if not workspace_root.exists():
            return module_paths
        for path in workspace_root.rglob("*.py"):
            if path.name == "__init__.py":
                continue
            if _is_discovery_test_module(path, workspace_root):
                continue
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            module_paths.append(resolved)
        return module_paths

    explicit = Path(module_path)
    candidates: list[Path] = []

    if explicit.is_absolute():
        candidates.append(explicit)
    else:
        for base in (workspace_root, Path.cwd()):
            resolved = (base / explicit).resolve()
            candidates.append(resolved)
            if resolved.suffix != ".py":
                candidates.append((resolved.with_suffix(".py")).resolve())

    normalized: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        if candidate.exists():
            key = candidate.resolve()
            if key not in seen:
                normalized.append(key)
                seen.add(key)

    if normalized:
        return normalized

    raise TrainingModelError(f"training_model_custom_module_not_found:{module_path}")


def _resolve_model_class(
    model_type: str,
    model_config: dict[str, Any] | None,
) -> Any:
    """Resolve a model class from built-ins or plugin registries."""
    if model_type in _BUILTIN_MODELS:
        return _BUILTIN_MODELS[model_type]

    plugin_model_config = model_config or {}
    module_path = plugin_model_config.get("module_path")
    if module_path is not None and not isinstance(module_path, str):
        raise TrainingModelError("training_model_invalid_module_path")

    for module_file in _iter_module_paths(module_path):
        registry = _load_model_registry(module_file)
        model_cls = registry.get(model_type)
        if model_cls is None:
            continue
        return model_cls

    if module_path is not None:
        raise TrainingModelError(f"training_model_type_not_supported:{model_type}")

    raise TrainingModelError(
        f"training_model_type_not_supported:{model_type}. No matching model found in custom models."
    )


def _validate_model_cls(model_type: str, model_cls: Any) -> None:
    if not callable(model_cls):
        raise TrainingModelError(f"training_model_invalid_registry_entry:{model_type}")
    if not hasattr(model_cls, "fit") or not hasattr(model_cls, "predict"):
        raise TrainingModelError(f"training_model_invalid_model_class:{model_type}")


def prefers_lazy_fold_loading(model_type: str, model_config: dict[str, Any] | None = None) -> bool:
    """Use lazy feature reads for CUDA and read-only custom models."""
    model_cls = _resolve_model_class(model_type, model_config)
    config = model_config or {}
    params = config.get("params", {})
    cuda = (
        str(config.get("device", "")).strip().lower() == "cuda"
        or str(params.get("device_type", "")).strip().lower() == "cuda"
    )
    return (model_type == "LGBMRegressor" and cuda) or (
        model_cls not in _BUILTIN_MODELS.values() and bool(getattr(model_cls, "read_only_inputs", False))
    )


def resolve_research_seed_param(
    model_type: str,
    model_params: dict[str, Any],
    model_config: dict[str, Any] | None = None,
) -> str:
    """Return the unique seed field present on a resolved research-supported model.

    Built-ins are always in scope. A custom wrapper is accepted only when the class
    resolves and exactly one of ``random_state`` / ``seed`` is present in params.
    """
    model_cls = _resolve_model_class(model_type, model_config)
    present = [name for name in _RESEARCH_SEED_PARAM_NAMES if name in model_params]
    if len(present) == 1:
        return present[0]
    if not present:
        if model_type in _RESEARCH_SUPPORTED_BUILTINS:
            return "random_state"
        module = sys.modules.get(model_cls.__module__)
        defaults = getattr(module, "_DEFAULT_PARAMS", None) if module is not None else None
        default_names = [name for name in _RESEARCH_SEED_PARAM_NAMES if isinstance(defaults, dict) and name in defaults]
        if len(default_names) == 1:
            return default_names[0]
        raise TrainingModelError(f"training_model_research_seed_unsupported:{model_type}")
    raise TrainingModelError(f"training_model_research_seed_ambiguous:{model_type}")


def validate_research_model_params(
    model_type: str,
    model_params: dict[str, Any],
    model_config: dict[str, Any] | None = None,
) -> None:
    """Reject params the resolved wrapper cannot accept without constructing custom models."""
    model_cls = _resolve_model_class(model_type, model_config)
    if model_type not in _RESEARCH_SUPPORTED_BUILTINS:
        module = sys.modules.get(model_cls.__module__)
        validator = getattr(module, "_validated_params", None) if module is not None else None
        defaults = getattr(module, "_DEFAULT_PARAMS", None) if module is not None else None
        if not callable(validator) or not isinstance(defaults, dict):
            raise TrainingModelError(f"training_model_research_params_unsupported:{model_type}")
        unknown = sorted(set(model_params) - set(defaults))
        if unknown:
            raise TrainingModelError(f"training_model_params_invalid:{model_type}:unknown={','.join(unknown)}")
        try:
            validator(dict(model_params))
        except (TypeError, ValueError, TrainingModelError) as exc:
            raise TrainingModelError(f"training_model_params_invalid:{model_type}:{exc}") from exc
        return

    # Built-in wrappers deliberately accept **params because their backends own the schema.
    # Validate through the backend's parameter registry, not by allocating the numereng wrapper.
    try:
        if model_type == "LGBMRegressor":
            import lightgbm as lgb

            known = set(lgb.LGBMRegressor().get_params(deep=False))
            aliases = lgb.basic._ConfigAliases._get_all_param_aliases()
            known.update(name for names in aliases.values() for name in names)
        else:
            import xgboost

            known = set(xgboost.XGBRegressor().get_params(deep=False))
    except Exception as exc:  # noqa: BLE001
        raise TrainingModelError(f"training_model_research_params_unavailable:{model_type}") from exc
    unknown = sorted(set(model_params) - known)
    if unknown:
        raise TrainingModelError(f"training_model_params_invalid:{model_type}:unknown={','.join(unknown)}")


def _normalize_model_params(
    model_type: str,
    model_params: dict[str, Any],
    *,
    store_root: Path | None = None,
) -> dict[str, Any]:
    if model_type != "TabPFNRegressor":
        return dict(model_params)

    cache_dir = _bind_tabpfn_cache_dir(store_root=store_root)
    normalized = dict(model_params)
    normalized["model_path"] = _normalize_tabpfn_model_path(normalized.get("model_path"), cache_dir=cache_dir)
    return normalized


def _normalize_tabpfn_model_path(model_path: Any, *, cache_dir: Path) -> Any:
    if model_path is None or model_path == "auto":
        return model_path

    if isinstance(model_path, list):
        return [_normalize_tabpfn_model_path(value, cache_dir=cache_dir) for value in model_path]

    if isinstance(model_path, Path):
        return _normalize_tabpfn_single_model_path(model_path, cache_dir=cache_dir)

    if isinstance(model_path, str):
        stripped = model_path.strip()
        if not stripped:
            return model_path
        return _normalize_tabpfn_single_model_path(Path(stripped), cache_dir=cache_dir)

    return model_path


def _normalize_tabpfn_single_model_path(model_path: Path, *, cache_dir: Path) -> str:
    expanded = model_path.expanduser()
    if expanded.is_absolute():
        return str(expanded.resolve())
    if expanded.parent == Path("."):
        return str((cache_dir / expanded.name).resolve())
    return str(expanded.resolve())


def _resolve_store_root() -> Path:
    return Path(load_settings().store_root).expanduser().resolve()


def _resolve_tabpfn_cache_dir(*, store_root: Path | None = None) -> Path:
    resolved_store_root = resolve_runtime_path(store_root) if store_root is not None else _resolve_store_root()
    return (resolved_store_root / "cache" / "tabpfn").resolve()


def _bind_tabpfn_cache_dir(*, store_root: Path | None = None) -> Path:
    configured = os.environ.get("TABPFN_MODEL_CACHE_DIR", "").strip()
    if configured:
        cache_dir = Path(configured).expanduser().resolve()
    else:
        cache_dir = _resolve_tabpfn_cache_dir(store_root=store_root)
        os.environ["TABPFN_MODEL_CACHE_DIR"] = str(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def build_model(
    model_type: str,
    model_params: dict[str, Any],
    model_config: dict[str, Any] | None = None,
    *,
    feature_cols: list[str] | None = None,
    store_root: Path | None = None,
) -> Any:
    """Create configured model instance from typed model config."""
    resolved_model_config = model_config or {}
    normalized_model_params = _normalize_model_params(model_type, model_params, store_root=store_root)
    model_cls = _resolve_model_class(model_type, resolved_model_config)
    _validate_model_cls(model_type, model_cls)

    model: Any = model_cls(feature_cols=feature_cols, **normalized_model_params)

    target_transform = resolved_model_config.get("target_transform")
    if target_transform:
        model = TargetTransformWrapper(model, target_transform)

    return model
