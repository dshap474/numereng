# Dataset Tools

Use `numereng dataset-tools` when you want numereng to materialize derived dataset artifacts under the local store.

## Current Public Surface

The public dataset-tools command family currently exposes one workflow:

```bash
uv run numereng dataset-tools build-downsampled-full --data-version v5.2
```

Optional overrides:

- `--data-dir <path>`
- `--downsample-eras-step <n>`
- `--downsample-eras-offset <n>`
- `--rebuild`

## What It Builds

For one `data_version`, numereng writes the derived downsampled artifacts under:

- `.numereng/datasets/<data_version>/downsampled_full.parquet`
- `.numereng/datasets/<data_version>/downsampled_full_benchmark_models.parquet`

These are derived from `train.parquet`, `validation.parquet`,
`train_benchmark_models.parquet`, and `validation_benchmark_models.parquet` under
the same data-version root. Existing source files are reused; missing sources
are downloaded through Numerai before building the derived artifacts.

## When To Use It

- you want a smaller derived dataset for faster iteration
- you want deterministic repo-local downsampled artifacts instead of ad hoc notebooks
- your training config uses `dataset_variant = "downsampled"`

## High-Risk Gotchas

- missing Classic source files trigger downloads; run on the dataset-owning host
  with the required access and disk space
- Unity v6 downsampling is unsupported and fails before directory creation or downloads
- the default selection retains every fourth era with offset zero; use the explicit
  step/offset options to change it
- the public quantization commands are removed; `build-downsampled-full` is the supported path
- if you want a clean rebuild of the derived artifact, use `--rebuild`

## Read Next

- [Numerai Operations](numerai-ops.md)
- [Training Models](training.md)
- [Project Layout](../getting-started/project-layout.md)
