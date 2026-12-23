"""LLM prompt, proposal-only CLI transports, schema, and parser.

USAGE: call_research_llm(prompt=prompt, artifact_dir=path, round_label="r001")
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

from numereng.agentic_research.engine import memory
from numereng.agentic_research.engine import types as ar_types
from numereng.platform.clients.openrouter import OpenRouterConfig, load_openrouter_config

# --------------------------------------------------------------------------- #
# Round decision schema
# --------------------------------------------------------------------------- #
_SCALAR_TYPES = [{"type": kind} for kind in ("string", "number", "integer", "boolean", "null")]
_PROGRAM_CHANGE_PROPS: dict[str, object] = {
    "path": {"type": "string"},
    "value": {"anyOf": [*_SCALAR_TYPES, {"type": "array", "items": {"anyOf": _SCALAR_TYPES}}]},
}
PROGRAM_RESPONSE_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["train", "finish"]},
        "reason": {"type": "string"},
        "memo": {"type": "string"},
        "parent_config": {"type": ["string", "null"]},
        "changes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": _PROGRAM_CHANGE_PROPS,
                "required": ["path", "value"],
                "additionalProperties": False,
            },
        },
        "seeds": {
            "type": ["array", "null"],
            "items": {"type": "integer"},
            "minItems": 1,
            "maxItems": ar_types.MAX_SEEDS_PER_ROUND,
        },
        "candidate_config": {"type": ["string", "null"]},
    },
    "required": ["action", "reason", "memo"],
    "additionalProperties": False,
}
_CODEX_PROPOSAL_ONLY_UNSUPPORTED = "agentic_research_codex_proposal_only_unsupported"
_CODEX_NO_TOOL_FLAG = "--no-tools"
_DROID_PROPOSAL_ONLY_UNSUPPORTED = "agentic_research_droid_proposal_only_unsupported"
_CLAUDE_PROPOSAL_ARGS = [
    "--print",
    "--tools",
    "",
    "--safe-mode",
    "--strict-mcp-config",
    "--mcp-config",
    '{"mcpServers":{}}',
    "--no-session-persistence",
    "--output-format",
    "json",
    "--system-prompt",
    "You are a proposal-only research assistant. Use only the supplied prompt and evidence.",
]


def render_program_prompt(context: dict[str, object], *, program_text: str, agent_text: str | None = None) -> str:
    """Compose operating instructions, the literal user program, and bounded evidence."""
    operating = agent_text if agent_text is not None else ar_types.AGENT_PROMPT_PATH.read_text(encoding="utf-8")
    evidence = json.dumps(context, indent=2, sort_keys=True, default=str)
    operating = operating.replace(ar_types.CONTEXT_PLACEHOLDER, evidence)
    return f"{operating.rstrip()}\n\n# User program\n\n{program_text.strip()}\n"


def render_context_prompt(context: dict[str, object], *, prompt_path: Path) -> str:
    """A single-file prompt (closeout) with only the context substituted in."""
    return _substitute_context(prompt_path.read_text(encoding="utf-8"), context)


def _substitute_context(text: str, context: dict[str, object]) -> str:
    return text.replace(ar_types.CONTEXT_PLACEHOLDER, json.dumps(context, indent=2, sort_keys=True, default=str))


def call_research_llm(
    *,
    prompt: str,
    artifact_dir: Path,
    round_label: str,
    schema: dict[str, object] | None = PROGRAM_RESPONSE_SCHEMA,
    timeout_seconds: float = ar_types.CODEX_TIMEOUT_SECONDS,
) -> tuple[str, str]:
    """Call the active research LLM; return ``(response_text, source)``.

    ``schema`` defaults to the round decision schema; pass ``schema=None`` for a plain-text
    call (the closeout memo), which drops codex's ``--output-schema`` and droid's appended
    JSON-Schema instruction (also used by Claude Code) so the model answers in markdown.

    The backend is the config's choice alone: droid-exec, claude-code, or codex-exec.
    Codex is invoked only when a real no-tool flag exists; a read-only sandbox is not
    enough and no backend is silently substituted.

    When ``ACTIVE_MODEL_ROTATION`` is configured, research rounds (``round_label`` matching
    ``rNNN``) cycle through it by round number; non-round callers (e.g. closeout stages) keep
    the static active model. The returned source carries the resolved model for attribution.
    """
    assert_proposal_only_transport()
    config = load_openrouter_config().for_round(_research_round_number(round_label))
    if config.active_model_source == "claude-code":
        return _call_claude_code(
            prompt=prompt,
            artifact_dir=artifact_dir,
            round_label=round_label,
            config=config,
            schema=schema,
            timeout_seconds=timeout_seconds,
        ), _source_label("claude-code", config)
    if config.active_model_source == "droid-exec":
        return _call_droid_exec(
            prompt=prompt,
            artifact_dir=artifact_dir,
            round_label=round_label,
            config=config,
            schema=schema,
            timeout_seconds=timeout_seconds,
        ), _source_label("droid-exec", config)
    return _call_codex_exec(
        prompt=prompt,
        artifact_dir=artifact_dir,
        round_label=round_label,
        config=config,
        schema=schema,
        timeout_seconds=timeout_seconds,
    ), _source_label("codex-exec", config)


def assert_proposal_only_transport() -> None:
    """Fail before research side effects unless the configured backend can expose zero tools."""
    config = load_openrouter_config()
    models = {config.active_model, *(model for model, _effort in config.active_model_rotation)}
    for model in models:
        _assert_proposal_only_transport(config.active_model_source, model)


@lru_cache(maxsize=8)
def _assert_proposal_only_transport(active_model_source: str, active_model: str | None) -> None:
    if active_model_source == "claude-code":
        help_text = _command_output([_resolve_executable("claude"), "--help"])
        required = [arg for arg in _CLAUDE_PROPOSAL_ARGS if arg.startswith("--")]
        if any(flag not in help_text for flag in [*required, "--effort"]):
            raise ar_types.AgenticResearchError("agentic_research_claude_proposal_only_unsupported")
        return
    if active_model_source == "droid-exec":
        executable = _resolve_executable("droid")
        help_text = _command_output([executable, "exec", "--help"])
        if "--remove-tools" not in help_text or "--list-tools" not in help_text:
            raise ar_types.AgenticResearchError(_DROID_PROPOSAL_ONLY_UNSUPPORTED)
        command = [executable, "exec", "--list-tools"]
        if active_model is not None:
            command.extend(["--model", active_model])
        listed = _command_output(command)
        allowed = {
            match.group(1).strip()
            for match in re.finditer(r"^\s*[•*-]\s+([A-Za-z0-9_]+).*status:\s*allowed\s*$", listed, re.MULTILINE)
        }
        if not allowed or not allowed.issubset(DROID_DISABLED_TOOLS):
            raise ar_types.AgenticResearchError(_DROID_PROPOSAL_ONLY_UNSUPPORTED)
        return
    _codex_proposal_only_args()


def _command_output(command: list[str]) -> str:
    try:
        completed = subprocess.run(
            command,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            check=False,
            timeout=15,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        raise ar_types.AgenticResearchError("agentic_research_transport_preflight_failed") from exc
    if completed.returncode != 0:
        raise ar_types.AgenticResearchError("agentic_research_transport_preflight_failed")
    return f"{completed.stdout}\n{completed.stderr}"


def _research_round_number(round_label: str) -> int | None:
    """Round number for ``rNNN`` labels; None for closeout/one-off labels (no rotation)."""
    match = re.fullmatch(r"r(\d+)", round_label)
    return int(match.group(1)) if match else None


def _source_label(backend: str, config: OpenRouterConfig) -> str:
    if config.active_model is None:
        return backend
    if config.active_model_reasoning_effort is None:
        return f"{backend}:{config.active_model}"
    return f"{backend}:{config.active_model}:{config.active_model_reasoning_effort}"


def _call_codex_exec(
    *,
    prompt: str,
    artifact_dir: Path,
    round_label: str,
    config: OpenRouterConfig,
    schema: dict[str, object] | None = PROGRAM_RESPONSE_SCHEMA,
    timeout_seconds: float = ar_types.CODEX_TIMEOUT_SECONDS,
) -> str:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    no_tool_args = _codex_proposal_only_args()
    with tempfile.NamedTemporaryFile(dir=artifact_dir, prefix=".codex_output_", suffix=".txt", delete=False) as handle:
        output_path = Path(handle.name)
    schema_path: Path | None = None
    if schema is not None:
        with tempfile.NamedTemporaryFile(
            dir=artifact_dir, prefix=".codex_schema_", suffix=".json", delete=False
        ) as handle:
            schema_path = Path(handle.name)
        ar_types.write_json(schema_path, schema)
    cmd = [_resolve_executable("codex"), "exec"]
    if config.active_model is not None:
        cmd.extend(["--model", config.active_model])
    if config.active_model_reasoning_effort is not None:
        cmd.extend(["-c", f'model_reasoning_effort="{config.active_model_reasoning_effort}"'])
    cmd.extend(["--disable", "image_generation", "--skip-git-repo-check", "--ephemeral", "--ignore-user-config"])
    cmd.extend(no_tool_args)
    if schema_path is not None:
        cmd.extend(["--output-schema", str(schema_path)])
    cmd.extend(
        [
            "--json",
            "--color",
            "never",
            "-",
            "-o",
            str(output_path),
        ]
    )
    try:
        try:
            completed = subprocess.run(
                cmd,
                input=prompt,
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                check=False,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            error = f"agentic_research_codex_timeout:{int(timeout_seconds)}"
            memory.write_failure_debug(artifact_dir=artifact_dir, round_label=round_label, prompt=prompt, error=error)
            raise ar_types.AgenticResearchError(error) from exc
        except FileNotFoundError as exc:
            error = f"agentic_research_codex_executable_missing:{cmd[0]}"
            memory.write_failure_debug(artifact_dir=artifact_dir, round_label=round_label, prompt=prompt, error=error)
            raise ar_types.AgenticResearchError(error) from exc
        if completed.returncode != 0:
            error = f"agentic_research_codex_failed:{completed.returncode}:{completed.stderr.strip()}"
            memory.write_failure_debug(artifact_dir=artifact_dir, round_label=round_label, prompt=prompt, error=error)
            raise ar_types.AgenticResearchError(error)
        return output_path.read_text(encoding="utf-8")
    finally:
        for tmp in (output_path, schema_path):
            if tmp is None:
                continue
            try:
                tmp.unlink()
            except OSError:
                pass


# Every tool `droid exec` exposes in its default read-only autonomy (per `droid exec --list-tools`).
# Disabled so each research round is prompt-in / JSON-out with no unlogged side inputs.
DROID_DISABLED_TOOLS: tuple[str, ...] = (
    "WebSearch",
    "FetchUrl",
    "ConnectorSearch",
    "Read",
    "Glob",
    "Grep",
    "LS",
    "Execute",
    "Skill",
    "ToolSearch",
    "TodoWrite",
)


def _call_droid_exec(
    *,
    prompt: str,
    artifact_dir: Path,
    round_label: str,
    config: OpenRouterConfig,
    schema: dict[str, object] | None = PROGRAM_RESPONSE_SCHEMA,
    timeout_seconds: float = ar_types.CODEX_TIMEOUT_SECONDS,
) -> str:
    """Call Factory's headless `droid exec` (read-only autonomy, all tools disabled, JSON envelope on stdout).

    droid exec has no --output-schema equivalent, so the schema (when one is given) is appended to
    the prompt and the response is validated downstream by the normal parser; ``schema=None`` sends
    the prompt alone for a plain-text answer. Every tool droid would otherwise hand the
    model in read-only mode is disabled (`DROID_DISABLED_TOOLS`) so a round is a pure reasoning
    call: the model's only inputs are the program text and the bounded context the harness built.
    External knowledge reaches the run through the auditable scout digest, never via ad-hoc web
    search or filesystem reads that the journal cannot reproduce.
    """
    artifact_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        _resolve_executable("droid"),
        "exec",
        "--output-format",
        "json",
        "--disable-builtin-skills",
        "--remove-tools",
        ",".join(DROID_DISABLED_TOOLS),
    ]
    if config.active_model is not None:
        cmd.extend(["--model", config.active_model])
    if config.active_model_reasoning_effort is not None:
        cmd.extend(["--reasoning-effort", config.active_model_reasoning_effort])
    if schema is None:
        full_prompt = prompt
    else:
        full_prompt = (
            f"{prompt}\n\n"
            "Respond with ONLY one JSON object (no prose, no code fences) that validates against this "
            f"JSON Schema:\n{json.dumps(schema, indent=2)}"
        )
    try:
        completed = subprocess.run(
            cmd,
            input=full_prompt,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            check=False,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        error = f"agentic_research_droid_timeout:{int(timeout_seconds)}"
        memory.write_failure_debug(artifact_dir=artifact_dir, round_label=round_label, prompt=prompt, error=error)
        raise ar_types.AgenticResearchError(error) from exc
    except FileNotFoundError as exc:
        error = f"agentic_research_droid_executable_missing:{cmd[0]}"
        memory.write_failure_debug(artifact_dir=artifact_dir, round_label=round_label, prompt=prompt, error=error)
        raise ar_types.AgenticResearchError(error) from exc
    if completed.returncode != 0:
        # droid exec reports failures inside the stdout JSON envelope, not on stderr.
        detail = completed.stderr.strip() or _droid_failure_detail(completed.stdout)
        error = f"agentic_research_droid_failed:{completed.returncode}:{detail}"
        memory.write_failure_debug(artifact_dir=artifact_dir, round_label=round_label, prompt=prompt, error=error)
        raise ar_types.AgenticResearchError(error)
    try:
        return _parse_droid_envelope(completed.stdout)
    except ar_types.AgenticResearchError as exc:
        memory.write_failure_debug(artifact_dir=artifact_dir, round_label=round_label, prompt=prompt, error=str(exc))
        raise


def _droid_failure_detail(stdout: str) -> str:
    try:
        return str(json.loads(stdout.strip()).get("result", ""))[:500]
    except (json.JSONDecodeError, AttributeError):
        return stdout.strip()[:500]


def _parse_droid_envelope(stdout: str) -> str:
    """Extract the agent's final message from the `droid exec --output-format json` envelope."""
    stripped = stdout.strip()
    start, end = stripped.find("{"), stripped.rfind("}")
    if start < 0 or end < start:
        raise ar_types.AgenticResearchError("agentic_research_droid_envelope_missing")
    try:
        envelope = json.loads(stripped[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ar_types.AgenticResearchError("agentic_research_droid_envelope_invalid") from exc
    if not isinstance(envelope, dict):
        raise ar_types.AgenticResearchError("agentic_research_droid_envelope_invalid")
    if envelope.get("is_error"):
        raise ar_types.AgenticResearchError(f"agentic_research_droid_error:{envelope.get('result')}")
    result = envelope.get("result")
    if not isinstance(result, str) or not result.strip():
        raise ar_types.AgenticResearchError("agentic_research_droid_result_missing")
    return result


# --------------------------------------------------------------------------- #
# Claude Code transport
# --------------------------------------------------------------------------- #


def _call_claude_code(
    *,
    prompt: str,
    artifact_dir: Path,
    round_label: str,
    config: OpenRouterConfig,
    schema: dict[str, object] | None,
    timeout_seconds: float,
) -> str:
    """Call `claude -p` without tools, MCP, hooks, skills, or persisted sessions."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    cmd = [_resolve_executable("claude"), *_CLAUDE_PROPOSAL_ARGS]
    if config.active_model is not None:
        cmd.extend(["--model", config.active_model])
    if config.active_model_reasoning_effort is not None:
        cmd.extend(["--effort", config.active_model_reasoning_effort])
    full_prompt = prompt
    if schema is not None:
        # Native --json-schema adds a structured-output tool; keep the call tool-free.
        full_prompt += (
            "\n\nRespond with ONLY one JSON object (no prose, no code fences) that validates "
            f"against this JSON Schema:\n{json.dumps(schema, indent=2)}"
        )
    try:
        completed = subprocess.run(
            cmd,
            input=full_prompt,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            check=False,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        error = f"agentic_research_claude_timeout:{int(timeout_seconds)}"
        memory.write_failure_debug(artifact_dir=artifact_dir, round_label=round_label, prompt=prompt, error=error)
        raise ar_types.AgenticResearchError(error) from exc
    except FileNotFoundError as exc:
        error = f"agentic_research_claude_executable_missing:{cmd[0]}"
        memory.write_failure_debug(artifact_dir=artifact_dir, round_label=round_label, prompt=prompt, error=error)
        raise ar_types.AgenticResearchError(error) from exc
    try:
        if completed.returncode != 0:
            detail = (completed.stderr.strip() or completed.stdout.strip())[:500]
            raise ar_types.AgenticResearchError(f"agentic_research_claude_failed:{completed.returncode}:{detail}")
        try:
            envelope = json.loads(completed.stdout)
        except json.JSONDecodeError as exc:
            raise ar_types.AgenticResearchError("agentic_research_claude_envelope_invalid") from exc
        if not isinstance(envelope, dict):
            raise ar_types.AgenticResearchError("agentic_research_claude_envelope_invalid")
        if envelope.get("is_error"):
            raise ar_types.AgenticResearchError(f"agentic_research_claude_error:{envelope.get('result')}")
        result = envelope.get("result")
        if not isinstance(result, str) or not result.strip():
            raise ar_types.AgenticResearchError("agentic_research_claude_result_missing")
        return result
    except ar_types.AgenticResearchError as exc:
        memory.write_failure_debug(artifact_dir=artifact_dir, round_label=round_label, prompt=prompt, error=str(exc))
        raise


# --------------------------------------------------------------------------- #
# Executable discovery and Codex capability checks
# --------------------------------------------------------------------------- #


def _resolve_executable(name: str) -> str:
    if os.name == "nt":
        return shutil.which(f"{name}.cmd") or shutil.which(f"{name}.exe") or shutil.which(name) or f"{name}.cmd"
    return shutil.which(name) or name


def _codex_help_text() -> str:
    executable = _resolve_executable("codex")
    try:
        completed = subprocess.run(
            [executable, "exec", "--help"],
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            check=False,
            timeout=15,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return ""
    return f"{completed.stdout}\n{completed.stderr}"


def _codex_proposal_only_args() -> list[str]:
    """Require a real no-tool Codex flag. A read-only sandbox is not enough."""
    help_text = _codex_help_text()
    if re.search(rf"(?:^|\s){re.escape(_CODEX_NO_TOOL_FLAG)}(?:\s|$)", help_text):
        return [_CODEX_NO_TOOL_FLAG]
    raise ar_types.AgenticResearchError(_CODEX_PROPOSAL_ONLY_UNSUPPORTED)


def parse_llm_response(raw_response: str) -> ar_types.ResearchLLMResponse:
    payload = extract_json_object(raw_response)
    if payload.get("action") in {"train", "finish"}:
        decision = _parse_program_decision(payload)
        return ar_types.ResearchLLMResponse(decision=decision, round_markdown=decision.memo)
    raise ar_types.AgenticResearchValidationError("agentic_research_action_invalid")


def _parse_program_decision(payload: dict[str, object]) -> ar_types.ResearchDecision:
    action = payload.get("action")
    if action not in {"train", "finish"}:
        raise ar_types.AgenticResearchValidationError("agentic_research_action_invalid")
    reason = ar_types.required_str(payload, "reason")
    memo = ar_types.required_str(payload, "memo")
    if action == "finish":
        if "candidate_config" not in payload:
            raise ar_types.AgenticResearchValidationError("agentic_research_field_missing:candidate_config")
        candidate = payload.get("candidate_config")
        if candidate is not None and (not isinstance(candidate, str) or not candidate.strip()):
            raise ar_types.AgenticResearchValidationError("agentic_research_candidate_config_invalid")
        return ar_types.ResearchDecision(
            action="finish",
            parent_config=None,
            changes=(),
            reason=reason,
            memo=memo,
            candidate_config=ar_types.config_name(candidate),
        )
    parent_config = ar_types.config_name(payload.get("parent_config"))  # blank refused; the name kept whole
    if parent_config is None:
        raise ar_types.AgenticResearchValidationError("agentic_research_parent_config_missing")
    changes = tuple(_parse_change(item, require_reason=False) for item in ar_types.as_list(payload.get("changes")))
    seeds = _parse_seeds(payload.get("seeds"))
    if not (1 <= len(changes) <= 5 or not changes and seeds):
        raise ar_types.AgenticResearchValidationError("agentic_research_change_count_invalid")
    return ar_types.ResearchDecision(
        action="train",
        parent_config=parent_config,
        changes=changes,
        seeds=seeds,
        reason=reason,
        memo=memo,
    )


def _parse_seeds(value: object) -> tuple[int, ...]:
    """Optional multi-seed request: absent/null -> single run; otherwise 1-3 integer seeds."""
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ar_types.AgenticResearchValidationError("agentic_research_seeds_invalid")
    seeds: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ar_types.AgenticResearchValidationError("agentic_research_seeds_invalid")
        seeds.append(item)
    if not 1 <= len(seeds) <= 3:
        raise ar_types.AgenticResearchValidationError("agentic_research_seeds_count_invalid")
    return tuple(seeds)


def _parse_change(payload: object, *, require_reason: bool = False) -> ar_types.ResearchChange:
    if not isinstance(payload, dict):
        raise ar_types.AgenticResearchValidationError("agentic_research_change_invalid")
    reason = (
        ar_types.required_str(payload, "reason")
        if require_reason
        else ar_types.optional_str(payload.get("reason")) or ""
    )
    return ar_types.ResearchChange(
        path=ar_types.required_str(payload, "path"),
        value=deepcopy(payload.get("value")),
        reason=reason,
    )


def extract_json_object(text: str) -> dict[str, object]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    start, end = stripped.find("{"), stripped.rfind("}")
    if start < 0 or end < start:
        raise ar_types.AgenticResearchValidationError("agentic_research_json_missing")
    try:
        payload = json.loads(stripped[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ar_types.AgenticResearchValidationError("agentic_research_json_invalid") from exc
    if not isinstance(payload, dict):
        raise ar_types.AgenticResearchValidationError("agentic_research_json_object_required")
    return payload
