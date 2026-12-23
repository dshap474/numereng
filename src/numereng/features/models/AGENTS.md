# Model rules

- Put custom models in `custom_models/`, starting from `template_model.py`. Add a file there only when it is meant to
  be shared repo behavior.
- Every wrapper must filter `X` by `feature_cols` when it is given.
- Set `accepts_era`, `accepts_id` or `read_only_inputs` only when the code honors it. A `read_only_inputs` model shares
  its input arrays, so it must never write to them.
- For `research run`, a module needs `_DEFAULT_PARAMS` and `_validated_params(params)`, with exactly one of `seed` or
  `random_state`. The validator must reject bad values without building or training the model.
