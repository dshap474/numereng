# numereng package rules

- Wire every new platform or submission capability through `api/`, then expose it in `cli/`.
- Keep `api/` and `cli/` as folders split by domain. Split a file there before it passes 500 lines.
- After changing `config/{training,hpo}/contracts.py`, re-export the JSON schema beside it with that package's
  `export_*_config_schema(canonical_schema_path())`. No test catches a stale schema.
