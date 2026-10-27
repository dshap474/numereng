"""
Set ACTIVE_MODEL_SOURCE to one of:
ACTIVE_MODEL_SOURCE=codex-exec|droid-exec|claude-code

ACTIVE_MODEL_ROTATION (optional) cycles research rounds through (model, effort)
pairs by round number; ACTIVE_MODEL/ACTIVE_MODEL_REASONING_EFFORT remain the
static fallback for non-round callers (e.g. closeout stages).

USAGE: consumed by load_openrouter_config() for `numereng research run`.
"""

# --------------------------------------------------------------------------- #
# Active research model
# --------------------------------------------------------------------------- #

ACTIVE_MODEL_SOURCE = "claude-code"
ACTIVE_MODEL = "claude-opus-5-5"
ACTIVE_MODEL_REASONING_EFFORT = "medium"
ACTIVE_MODEL_ROTATION = []
