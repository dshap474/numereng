# Custom Models

Numereng supports plugin model adapters through `MODEL_REGISTRY` modules loaded by the training model factory.

## Golden Path

Start from the tracked repo template:

1. copy `src/numereng/features/models/custom_models/template_model.py`
2. rename the class and `MODEL_REGISTRY` key
3. implement `fit` and `predict`
4. reference the model from config with `model.type`
5. add `model.module_path` only when you need explicit resolution
6. smoke test with `numereng run train --config <config.json>`

## Plugin Location

Custom model modules live under:

- `src/numereng/features/models/custom_models/`

Discovery works in two modes:

- explicit `model.module_path`
- automatic scan of `src/numereng/features/models/custom_models/**/*.py` when `module_path` is omitted

Tracked source-tree models are the canonical runtime discovery source.

## Required Module Shape

Every plugin module must expose `MODEL_REGISTRY`:

```python
MODEL_REGISTRY = {"MyModelType": MyModelClass}
```

Each registered class must:

- accept `feature_cols=None` and `**params` in `__init__`
- implement `fit`
- implement `predict`
- filter `X` by `feature_cols` when it is provided

## Config Example

```json
{
  "data": {
    "data_version": "v5.2",
    "dataset_variant": "non_downsampled",
    "feature_set": "small",
    "target_col": "target"
  },
  "model": {
    "type": "YourModelType",
    "module_path": "src/numereng/features/models/custom_models/your_model.py",
    "params": {}
  },
  "training": {
    "engine": {
      "profile": "purged_walk_forward"
    }
  }
}
```

If the file is discoverable under `src/numereng/features/models/custom_models/` and the type is unique,
`module_path` can be omitted.

## Built-In Behavior

- `LGBMRegressor` and `XGBoostRegressor` are built in.
- The shared `FTTransformer` plugin has a separate [adapter guide](../ft-transformer.md).
- Other plugin availability depends on the workspace's supplied wrappers. When a
  `TabPFNRegressor` plugin is present, bare checkpoint names resolve under
  `.numereng/cache/tabpfn` unless `TABPFN_MODEL_CACHE_DIR` is already set.

## Agentic Research Support

`numereng research run` needs two more things from a custom module: a `_DEFAULT_PARAMS`
dictionary and a `_validated_params(params)` function that rejects unsupported values
without building or training the model. The config or those defaults must contain exactly
one seed field, `seed` or `random_state`. Ordinary `run train` does not need these.

- `training_model_research_params_unsupported:<type>`: defaults or validator missing
- `training_model_research_seed_unsupported:<type>`: no seed field
- `training_model_research_seed_ambiguous:<type>`: more than one seed field

## Validation Path

Recommended checks:

```bash
numereng run train --config <config.json>
```

## Common Errors

- `training_model_custom_module_not_found:<path>`
- `training_model_registry_missing_or_invalid:<path>`
- `training_model_type_not_supported:<type>`
- `training_model_invalid_model_class:<type>`
- `training_model_backend_missing_xgboost`
- `training_model_backend_missing_catboost`
