"""Read the research loop's existing artifacts without changing experiment state.

USAGE: read_research(experiment_dir); read_research_document(experiment_dir, document)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from numereng.features import holdout as holdout_contract

# --------------------------------------------------------------------------- #
# Read-only artifact contract
# --------------------------------------------------------------------------- #

MAX_ARTIFACT_BYTES = 8 * 1024 * 1024
ROUND_MEMO = re.compile(r"r\d{3,}\.md")


class ArtifactModel(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)


class Candidate(ArtifactModel):
    config: str | None = None
    run_id: str | None = None
    metric: float | None = None
    unavailable: bool = False


class PendingRound(ArtifactModel):
    round_number: int
    round_label: str
    action: str
    reserved_at: str | None = None


class ResearchState(ArtifactModel):
    status: str
    consumed_rounds: int | None = None
    total_rounds_completed: int | None = None
    stop_reason: str | None = None
    last_checkpoint: str | None = None
    last_heartbeat: str | None = None
    updated_at: str | None = None
    last_error: str | None = None
    finish_resolved: bool = False
    champion: Candidate | None = None
    recommendation: Candidate | None = None
    pending_round: PendingRound | None = None


class JournalEntry(ArtifactModel):
    round: int = Field(gt=0)
    action: str
    status: str
    config: str | None = None
    parent_config: str | None = None
    run_id: str | None = None
    seed: int | None = None
    metric: float | None = None
    llm: str | None = None
    learning: str | None = None
    error: str | None = None
    changes: list[dict[str, JsonValue]] = Field(default_factory=list)
    created_at: str | None = None
    completed_at: str | None = None
    wall_seconds: float | None = None


class HoldoutResult(ArtifactModel):
    enabled: bool = False
    sealed: bool = False
    primary_metric: str | None = None
    holdout_primary_mean: float | None = None
    holdout_n_eras: int | None = None
    holdout_eras: list[str] = Field(default_factory=list)
    run_ids: list[str] = Field(default_factory=list)
    recipe_key: str | None = None


# --------------------------------------------------------------------------- #
# Confined reads and saved evidence selection
# --------------------------------------------------------------------------- #


def _read(root: Path, relative: str) -> str | None:
    path = root / relative
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Research artifact escapes its source: {relative}")
    if not path.is_file():
        return None
    with path.open("rb") as handle:
        content = handle.read(MAX_ARTIFACT_BYTES + 1)
    if len(content) > MAX_ARTIFACT_BYTES:
        raise ValueError(f"Research artifact exceeds the 8 MiB display limit: {relative}")
    return content.decode("utf-8")


def _object(root: Path, relative: str) -> dict[str, Any]:
    text = _read(root, relative)
    if text is None:
        return {}
    result = json.loads(text)
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object: {relative}")
    return result


def _sources(experiment_dir: Path) -> list[dict[str, str]]:
    sources = [{"id": "current", "label": "Current research", "kind": "current"}]
    # Existing pulled evidence uses analysis/<archive>/experiment/. Never recursively
    # hunt for state, combine snapshots, or promote an archive into the live store.
    for path in sorted((experiment_dir / "analysis").glob("*/experiment")):
        if not path.resolve().is_relative_to(experiment_dir.resolve()):
            continue
        try:
            manifest = _object(path, "experiment.json")
            state = _object(path, "agentic_research/state.json")
        except (ValueError, OSError):
            continue
        if manifest.get("experiment_id") == experiment_dir.name and state.get("experiment_id") == experiment_dir.name:
            sources.append(
                {
                    "id": path.relative_to(experiment_dir).as_posix(),
                    "label": path.parent.name,
                    "kind": "snapshot",
                }
            )
    return sources


def _source_root(experiment_dir: Path, source: str) -> tuple[Path, list[dict[str, str]]]:
    if not experiment_dir.is_dir():
        raise FileNotFoundError(f"Experiment not found: {experiment_dir.name}")
    sources = _sources(experiment_dir)
    if source not in {item["id"] for item in sources}:
        raise ValueError("Unknown research artifact source")
    return (experiment_dir if source == "current" else experiment_dir / source), sources


def _documents(root: Path) -> list[str]:
    paths = [
        "agentic_research/PROGRAM.md",
        "EXPERIMENT.md",
        "analysis/Scores by date.md",
        "agentic_research/SCOUT.md",
        "agentic_research/state.json",
        "agentic_research/journal.jsonl",
        "agentic_research/closeout/evidence_summary.json",
        "agentic_research/closeout/EXPERIMENT.closeout.md",
        "agentic_research/closeout/holdout_result.json",
    ]
    for path in sorted((root / "agentic_research/rounds").glob("*.md")):
        if ROUND_MEMO.fullmatch(path.name):
            paths.append(path.relative_to(root).as_posix())
    paths.extend(path.relative_to(root).as_posix() for path in sorted((root / "configs").glob("*.json")))
    # Display compact experiment-local receipts, without walking package fixtures
    # or pulling another archived experiment's evidence into the current source.
    for pattern in (
        "*.json",
        "*/*.json",
        "*/artifacts/scoring/manifest.json",
        "attempts/*/historical/results.json",
        "attempts/*/replay/results.json",
    ):
        paths.extend(path.relative_to(root).as_posix() for path in sorted((root / "analysis").glob(pattern)))
    return [
        path for path in paths if (root / path).is_file() and (root / path).resolve().is_relative_to(root.resolve())
    ]


# --------------------------------------------------------------------------- #
# Dashboard projection (journal order and all attempts are preserved)
# --------------------------------------------------------------------------- #


def read_research(experiment_dir: Path, *, source: str = "current") -> dict[str, Any]:
    root, sources = _source_root(experiment_dir, source)
    warnings: list[str] = []

    def read_object(relative: str, model: type[ArtifactModel] | None = None) -> dict[str, Any] | None:
        try:
            text = _read(root, relative)
            if text is None:
                return None
            value = json.loads(text)
            if not isinstance(value, dict):
                raise ValueError("Expected an object")
            if relative == "agentic_research/state.json" and value.get("experiment_id") != experiment_dir.name:
                raise ValueError("Research state belongs to a different experiment")
            return model.model_validate(value).model_dump(mode="json") if model else value
        except (ValueError, OSError):
            warnings.append(f"Could not read {relative}; it is invalid, inaccessible, or too large.")
            return None

    manifest = _strict_manifest(root, warnings)
    metadata = (manifest or {}).get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    evaluation = metadata.get("agentic_research_evaluation")
    evaluation = evaluation if isinstance(evaluation, dict) else {}
    budget = metadata.get("agentic_research_budget_rounds")
    holdout_plan = None
    try:
        spec = holdout_contract.spec_from_metadata(metadata.get(holdout_contract.METADATA_KEY))
        if spec is not None:
            holdout_plan = {
                "holdout_n_eras": spec.holdout_n_eras,
                "era_gap": spec.era_gap,
                "frozen": spec.is_frozen,
                "sealed": spec.sealed,
            }
    except holdout_contract.HoldoutError:
        warnings.append("The saved holdout plan is invalid.")
    state = read_object("agentic_research/state.json", ResearchState)
    holdout = read_object("agentic_research/closeout/holdout_result.json", HoldoutResult)
    if holdout and holdout["sealed"]:
        released = _released(metadata, root / "agentic_research/closeout") if manifest is not None else None
        if released is None:
            holdout["sealed"] = False
            warnings.append("The published holdout result no longer matches the experiment's seal; it is not shown.")
        else:  # exactly the release closeout reconciled, never this function's earlier read
            holdout = HoldoutResult.model_validate(released).model_dump(mode="json")
    if holdout and not holdout["sealed"]:
        holdout["holdout_primary_mean"] = None

    entries: list[dict[str, Any]] = []
    try:
        journal = _read(root, "agentic_research/journal.jsonl") or ""
        for line_number, line in enumerate(journal.splitlines(), 1):
            if not line.strip():
                continue
            try:
                entry = JournalEntry.model_validate_json(line).model_dump(mode="json")
            except ValidationError:
                warnings.append(f"Journal line {line_number} is incomplete or invalid; it is not shown as a result.")
                continue
            entries.append({"sequence": line_number, "round_label": f"r{entry['round']:03d}", **entry})
    except (ValueError, OSError):
        warnings.append("Could not read journal.jsonl; history is unavailable.")
    documents = _documents(root)
    return {
        "experiment_id": experiment_dir.name,
        "source": source,
        "sources": sources,
        "artifact_root": "agentic_research" if source == "current" else f"{source}/agentic_research",
        "available": any(path.startswith("agentic_research/") for path in documents),
        "state": state,
        "budget_rounds": budget if isinstance(budget, int) and not isinstance(budget, bool) else None,
        "primary_metric": evaluation.get("primary_metric")
        if isinstance(evaluation.get("primary_metric"), str)
        else None,
        "payout_target": evaluation.get("payout_target") if isinstance(evaluation.get("payout_target"), str) else None,
        "entries": entries,
        "holdout": holdout,
        "holdout_plan": holdout_plan,
        "documents": documents,
        "warnings": warnings,
    }


def _strict_manifest(root: Path, warnings: list[str]) -> dict[str, Any] | None:
    """The experiment manifest decoded by the one strict manifest rule (holdout.decode_manifest: no repeated key), so
    the dashboard reads the record closeout admits; anything else is None with a warning (nothing shown sealed)."""
    try:
        text = _read(root, "experiment.json")
        if text is None:
            return None
        value = holdout_contract.decode_manifest(text.encode("utf-8"))
        if not isinstance(value, dict):
            raise ValueError("Expected an object")
        return value
    except (ValueError, OSError):
        warnings.append("Could not read experiment.json; it is invalid, inaccessible, or too large.")
        return None


def _released(metadata: dict[str, Any], closeout_dir: Path) -> dict[str, Any] | None:
    """The experiment's sealed release exactly as closeout's own reconciliation returns it (evidence.released_holdout:
    the current seal record, opening receipt, internal opening and admission, both historical formats included, under
    the objective the manifest names), or None when it does not reconcile. Read-only and score-free. Before repair-32
    the file's own `sealed` field was trusted; before repair-33 only a Boolean was returned and the dashboard
    displayed its own earlier read (98765 beside a reconciled +1.189), and a duplicate-key manifest or an objective
    changed from BMC to CORR still displayed the old value as sealed."""
    from numereng.agentic_research.engine.closeout import evidence
    from numereng.agentic_research.engine.closeout.types import CloseoutError

    try:
        return evidence.released_holdout(metadata, closeout_dir)
    except CloseoutError:
        return None


def read_research_document(experiment_dir: Path, document: str, *, source: str = "current") -> dict[str, Any]:
    root, _ = _source_root(experiment_dir, source)
    if document not in _documents(root):
        raise ValueError("Unknown research document")
    content = _read(root, document)
    return {"content": content or "", "exists": content is not None}
