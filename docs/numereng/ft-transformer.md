# Official FT-Transformer adapter

Numereng's `FTTransformer` plugin wraps the authors' numerical-only
`rtdl_revisiting_models.FTTransformer` from pinned distribution
`rtdl-revisiting-models==0.0.2`. This is a Numereng adapter, not an
upstream-endorsed training pipeline. It preserves the official feature tokenizer,
CLS token, attention blocks, readout and AdamW parameter groups.

Install the optional environment from the repository root:

```bash
uv sync --extra training
```

Use this model block inside an ordinary Numereng training JSON config:

```json
{
  "model": {
    "type": "FTTransformer",
    "params": {
      "device": "cuda",
      "seed": 17,
      "epochs": 1,
      "microbatch_size": 32,
      "accumulation_eras": 4,
      "learning_rate": 0.0005,
      "weight_decay": 0.0001,
      "n_blocks": 2,
      "d_block": 64,
      "attention_n_heads": 4,
      "attention_dropout": 0.1,
      "ffn_d_hidden_multiplier": 1.3333333333333333,
      "ffn_dropout": 0.1,
      "residual_dropout": 0.0
    }
  }
}
```

The same values are defaults except `device`, whose default is `cpu`. GPU selection
belongs in `model.params.device`. Explicit `cuda` fails if CUDA is unavailable;
it never silently falls back. Microbatches must be between 1 and 32 rows. Other
positive integer settings and dropout/proportion settings are validated; unknown
parameter keys are rejected. Width must divide evenly by the head count.

The wrapper selects the ordered `feature_cols` supplied by Numereng. Every selected
column must begin with `feature_`; without a whitelist it infers only those columns.
Prediction ignores extra columns and restores the fitted feature order. It rejects
missing selected features, duplicate column names, nonnumeric values, NaN and
infinity. Numerical inputs use the fixed float32 transform `(x - 2) / 2`, designed
for Numerai's ordinal feature values; the adapter does not learn normalization from
future rows or invent a missing-data token.

Fit requires row-aligned labels and `era` auxiliary data. Numereng already forwards
era data for this plugin. Labels arrive after any configured Numereng target
transform; the adapter neither adds benchmarks nor residualizes labels itself.
For each update it averages the MSE of each accumulated era equally, regardless
of era size. Microbatches contribute their share of each era's loss. A partial
final accumulation group divides by its actual era count. Each configured epoch
uses all supplied rows; no validation selection or early stopping is performed.
Only row microbatches move to the selected device. `training_history_` records each
epoch's equal-era training MSE, cumulative optimizer step count and device.

Prediction runs in evaluation mode without gradients, returns one finite float32
value per input row, and accepts empty frames with the fitted columns. Serialization
stores constructor settings, feature order, history and a CPU `state_dict`; it
reconstructs the official module on CPU when loaded. No optimizer or live CUDA
model is serialized. CPU round-trip predictions are exact in the focused tests;
GPU/CPU numerical tolerance must be measured by the hardware pilot.

Run the focused checks:

```bash
uv run pytest tests/unit/numereng/features/models/test_ft_transformer.py -q
```

The initial 780-feature readiness pilot establishes pipeline operation and a
measured resource envelope. It does not establish model quality, safe full-feature
batch sizing, or hosted-upload compatibility.

Official references:

- [Authors' package](https://github.com/yandex-research/rtdl-revisiting-models/tree/e3ed46cac38568785289d8fa16b8cfa585bde27e/package)
- [Pinned distribution](https://pypi.org/project/rtdl-revisiting-models/0.0.2/)
