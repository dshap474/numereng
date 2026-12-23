# --------------------------------------------------------------------------- #
# Module docstring
# --------------------------------------------------------------------------- #
"""Frozen chronological-suffix holdout helpers for the agentic research loop.

A trailing block of eras (the "frozen holdout") is carved off the chronological
tail of an experiment's era order, separated from the search region by a purge
gap. Every metric the LLM research loop sees excludes those eras; at closeout the
selected candidate is scored on the holdout exactly once, sealed, and re-opening
is refused.

These are pure helpers plus a manifest reader: partition math, a sha256 tamper
fingerprint, spec (de)serialization, and an `EraFilter` applied at the scoring
choke point. This module imports only `store` (for the experiments path layout) and
the workspace path primitives, so `scoring` and `experiments` can both depend on it
without a cycle.

USAGE:
    from numereng.features import holdout
    spec = holdout.build_spec(era_order=eras, holdout_n_eras=52, era_gap=4)
    frame = holdout.exclusion_filter(spec).apply(frame, era_col="era")
    active = holdout.resolve_active_spec(store_root=".numereng", experiment_id=eid)
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pandas as pd

from numereng.config.workspace import path_present
from numereng.features.store import resolve_workspace_layout_from_store_root

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

MODE = "chronological_suffix"
METADATA_KEY = "agentic_research_holdout"
EVALUATION_KEY = "agentic_research_evaluation"
# Closeout's seal record (repair-29): the digest of the opening record its sealed holdout released, written in the
# same conditional manifest update that seals the spec (features.experiments.seal_experiment_holdout `seal_record`).
SEAL_RECORD_KEY = "agentic_research_holdout_seal"
# Closeout's receipt of its holdout opening (repair-30): the opening's digest, its admission and the identity of every
# scorer input it read (no values), committed in one conditional manifest update before the opening file is written
# (features.experiments.record_holdout_opening). An interrupted opening is recovered only through it, and the seal
# record binds it (`receipt_sha256`).
OPENING_RECEIPT_KEY = "agentic_research_holdout_opening"
# The program workflow's own receipts of its original baseline config (agentic_research.engine.types owns the
# names; repeated here because `scoring` cannot import agentic_research): the workflow version marker, the config
# file name under the experiment's `configs/` directory and its content sha256.
PROGRAM_RECEIPT_KEYS = (
    "agentic_research_workflow_version",
    "agentic_research_baseline_config",
    "agentic_research_baseline_sha256",
)
# Every metadata key that program initialization writes beside those receipts (in the same merge): any one of them
# surviving identifies a program experiment, whose baseline receipts are then required, not optional.
PROGRAM_CONTEXT_KEYS = (
    *PROGRAM_RECEIPT_KEYS,
    "agentic_research_program_sha256",
    "agentic_research_baseline_source",
)
# The experiment-local program document (agentic_research.engine.memory.program_path), relative to experiment.json.
PROGRAM_DOCUMENT = Path("agentic_research") / "PROGRAM.md"
_ARCHIVE_DIRNAME = "_archive"

FilterMode = Literal["exclude", "restrict"]


class HoldoutError(Exception):
    """Raised on invalid holdout partitions, tamper, or reuse of a sealed holdout."""


class HoldoutOverlapError(HoldoutError):
    """A frozen search region that includes a sealed holdout or gap era (callers keep their stable overlap code)."""


class HoldoutChangedError(HoldoutError):
    """The stored holdout is no longer the spec its caller verified (closeout's conditional seal)."""


def prediction_row_keys(frame: pd.DataFrame, *, era_col: str, id_col: str) -> list[str]:
    """Encode the same evaluation row identity for startup, filtering, and scoring."""
    return [f"{era}\0{row_id}" for era, row_id in zip(frame[era_col], frame[id_col], strict=True)]


def population_fingerprint(keys: Iterable[str]) -> str:
    """Hash a row population independently of parquet row ordering."""
    return hashlib.sha256("\n".join(sorted(keys)).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# Era filter
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class EraFilter:
    """A row filter over a prediction frame's era column.

    `exclude` drops the named eras (loop-visible scoring hides the holdout);
    `restrict` keeps only the named eras (one-time closeout holdout scoring).
    """

    mode: FilterMode
    eras: frozenset[str]
    row_keys: frozenset[str] | None = None
    id_col: str = "id"
    population_fingerprint: str | None = None

    def apply(self, frame: pd.DataFrame, *, era_col: str) -> pd.DataFrame:
        if era_col not in frame.columns:
            raise HoldoutError(f"holdout_era_col_missing:{era_col}")
        if not self.eras:
            if self.mode == "restrict":
                raise HoldoutError("holdout_restrict_empty")
            return frame
        era_values = frame[era_col].astype(str)
        mask = era_values.isin(self.eras)
        if self.mode == "exclude":
            mask = ~mask
        if self.row_keys is not None:
            if self.id_col not in frame.columns:
                raise HoldoutError(f"holdout_id_col_missing:{self.id_col}")
            keys = pd.Series(
                prediction_row_keys(frame, era_col=era_col, id_col=self.id_col),
                index=frame.index,
            )
            # Reuse the frozen lookup instead of rebuilding it for every scored era.
            mask &= keys.map(self.row_keys.__contains__)
        return frame.loc[mask]


# --------------------------------------------------------------------------- #
# Holdout spec
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class HoldoutSpec:
    """One experiment's holdout carve-out, requested at init and frozen on first train.

    A *requested* spec carries only the knobs (`holdout_n_eras`, `era_gap`). A
    *frozen* spec additionally pins `holdout_eras`, `gap_eras`, `fingerprint`, and
    `frozen_at`; `sealed` flips true after the one-time closeout scoring.
    """

    holdout_n_eras: int
    era_gap: int
    mode: str = MODE
    holdout_eras: tuple[str, ...] | None = None
    gap_eras: tuple[str, ...] | None = None
    fingerprint: str | None = None
    frozen_at: str | None = None
    sealed: bool = False

    @property
    def is_frozen(self) -> bool:
        return self.holdout_eras is not None and self.fingerprint is not None

    def to_metadata(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "mode": self.mode,
            "holdout_n_eras": self.holdout_n_eras,
            "era_gap": self.era_gap,
            "sealed": self.sealed,
        }
        if self.holdout_eras is not None:
            payload["holdout_eras"] = list(self.holdout_eras)
        if self.gap_eras is not None:
            payload["gap_eras"] = list(self.gap_eras)
        if self.fingerprint is not None:
            payload["fingerprint"] = self.fingerprint
        if self.frozen_at is not None:
            payload["frozen_at"] = self.frozen_at
        return payload


def spec_from_metadata(payload: object, *, era_order: tuple[str, ...] | None = None) -> HoldoutSpec | None:
    """Rebuild a `HoldoutSpec` from a manifest metadata value (None when absent), failing closed on any malformed one.

    A requested spec carries a positive `holdout_n_eras`, a nonnegative `era_gap` and nothing frozen. A frozen spec must
    carry all of `holdout_eras`, `gap_eras` and `fingerprint`: exactly `holdout_n_eras` and `era_gap` unique, nonempty
    era labels, disjoint, each block chronological with every gap era before every holdout era. A partially frozen spec
    (say, empty lists kept beside positive counts and a fingerprint) would hide nothing, so it is invalid. When the
    frozen `era_order` is known, the partition and fingerprint must be the ones `build_spec` derives from it. Only an
    absent or null value is no holdout; any other non-mapping (false, a number, a list) is `holdout_spec_invalid`
    (before repair-29 a false holdout read as absent at launch and closeout)."""
    if payload is None:
        return None
    if not isinstance(payload, dict):
        raise HoldoutError("holdout_spec_invalid")
    mode = payload.get("mode", MODE)
    if mode != MODE:
        raise HoldoutError(f"holdout_mode_invalid:{mode}")
    holdout_n_eras = _count(payload.get("holdout_n_eras"), minimum=1)
    era_gap = _count(payload.get("era_gap"), minimum=0)
    sealed = payload.get("sealed", False)
    frozen_at = payload.get("frozen_at")
    if not isinstance(sealed, bool) or not isinstance(frozen_at, (str, type(None))):
        raise HoldoutError("holdout_spec_invalid")
    frozen_fields = [payload.get(key) for key in ("holdout_eras", "gap_eras", "fingerprint")]
    if all(value is None for value in frozen_fields):
        if sealed or frozen_at is not None:
            raise HoldoutError("holdout_spec_partially_frozen")
        return HoldoutSpec(holdout_n_eras=holdout_n_eras, era_gap=era_gap)
    holdout_eras, gap_eras = _era_labels(frozen_fields[0], holdout_n_eras), _era_labels(frozen_fields[1], era_gap)
    fingerprint = frozen_fields[2]
    if not isinstance(fingerprint, str) or len(fingerprint) != 64 or set(fingerprint) - set("0123456789abcdef"):
        raise HoldoutError("holdout_spec_partially_frozen")
    if set(holdout_eras) & set(gap_eras) or not _chronological(gap_eras + holdout_eras):
        raise HoldoutError("holdout_spec_partition_invalid")
    if era_order is not None:
        _, gap, block = partition_eras(era_order, holdout_n_eras=holdout_n_eras, era_gap=era_gap)
        if (gap, block) != (gap_eras, holdout_eras):
            raise HoldoutError("holdout_spec_partition_invalid")
        if holdout_fingerprint(era_order=era_order, holdout_eras=holdout_eras) != fingerprint:
            raise HoldoutError("holdout_frozen_input_tampered")
    return HoldoutSpec(
        holdout_n_eras=holdout_n_eras,
        era_gap=era_gap,
        mode=MODE,
        holdout_eras=holdout_eras,
        gap_eras=gap_eras,
        fingerprint=fingerprint,
        frozen_at=frozen_at,
        sealed=sealed,
    )


def _count(value: object, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise HoldoutError("holdout_spec_invalid")
    return value


def _era_labels(value: object, size: int) -> tuple[str, ...]:
    """Exactly `size` unique, nonempty string era labels."""
    if not isinstance(value, list) or len(value) != size:
        raise HoldoutError("holdout_spec_partially_frozen")
    if any(not isinstance(era, str) or not era for era in value) or len(set(value)) != len(value):
        raise HoldoutError("holdout_spec_partition_invalid")
    return tuple(str(era) for era in value)


def chronological_order(eras: Iterable[str]) -> bool:
    """Whether era labels are unique and strictly chronological under the order build_spec partitions."""
    return _chronological(tuple(str(era) for era in eras))


def _chronological(eras: tuple[str, ...]) -> bool:
    """Strictly increasing under the era order build_spec partitions (gap block, then holdout block). Digit and
    non-digit labels mixed have no chronological order to trust."""
    numeric = [era.isdigit() for era in eras]
    if any(numeric) and not all(numeric):
        return False
    try:
        keys = [int(era) for era in eras] if all(numeric) else list(eras)
    except ValueError:  # a digit int() refuses (a superscript) has no chronological position
        return False
    return all(a < b for a, b in zip(keys, keys[1:], strict=False))


# --------------------------------------------------------------------------- #
# Partition + fingerprint
# --------------------------------------------------------------------------- #


def partition_eras(
    era_order: tuple[str, ...], *, holdout_n_eras: int, era_gap: int
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Split a chronological era order into (search, gap, holdout) suffix blocks."""
    eras = [str(era) for era in era_order]
    if holdout_n_eras <= 0 or era_gap < 0 or holdout_n_eras + era_gap >= len(eras):
        raise HoldoutError(f"holdout_split_invalid:eras={len(eras)}:holdout={holdout_n_eras}:gap={era_gap}")
    cut_holdout = len(eras) - holdout_n_eras
    cut_gap = cut_holdout - era_gap
    search = tuple(eras[:cut_gap])
    gap = tuple(eras[cut_gap:cut_holdout])
    holdout = tuple(eras[cut_holdout:])
    return search, gap, holdout


def holdout_fingerprint(*, era_order: tuple[str, ...], holdout_eras: tuple[str, ...]) -> str:
    """sha256 over the full era order plus the holdout block; changes on any tamper."""
    payload = {"eras": [str(era) for era in era_order], "holdout": [str(era) for era in holdout_eras]}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_spec(
    *, era_order: tuple[str, ...], holdout_n_eras: int, era_gap: int, frozen_at: str | None = None
) -> HoldoutSpec:
    """Partition an era order and return a frozen `HoldoutSpec` with a tamper fingerprint."""
    _, gap, holdout = partition_eras(era_order, holdout_n_eras=holdout_n_eras, era_gap=era_gap)
    fingerprint = holdout_fingerprint(era_order=era_order, holdout_eras=holdout)
    return HoldoutSpec(
        holdout_n_eras=holdout_n_eras,
        era_gap=era_gap,
        holdout_eras=holdout,
        gap_eras=gap,
        fingerprint=fingerprint,
        frozen_at=frozen_at or _utc_now_iso(),
        sealed=False,
    )


def verify_fingerprint(spec: HoldoutSpec, *, era_order: tuple[str, ...]) -> None:
    """Raise `HoldoutError` when the current era order no longer matches the frozen fingerprint."""
    if not spec.is_frozen or spec.holdout_eras is None:
        raise HoldoutError("holdout_not_frozen")
    recomputed = holdout_fingerprint(era_order=era_order, holdout_eras=spec.holdout_eras)
    if recomputed != spec.fingerprint:
        raise HoldoutError("holdout_frozen_input_tampered")


def seal(spec: HoldoutSpec) -> HoldoutSpec:
    """Return a sealed copy of a frozen spec; refuse if already sealed."""
    if not spec.is_frozen:
        raise HoldoutError("holdout_not_frozen")
    if spec.sealed:
        raise HoldoutError("holdout_reuse_blocked")
    return replace(spec, sealed=True)


# --------------------------------------------------------------------------- #
# Era filters
# --------------------------------------------------------------------------- #


def exclusion_filter(spec: HoldoutSpec) -> EraFilter | None:
    """Filter that drops holdout + gap eras from loop-visible scoring; None until frozen."""
    if not spec.is_frozen or spec.holdout_eras is None:
        return None
    eras = set(spec.holdout_eras)
    eras.update(spec.gap_eras or ())
    return EraFilter(mode="exclude", eras=frozenset(eras))


def restriction_filter(spec: HoldoutSpec) -> EraFilter:
    """Filter that keeps only the holdout eras for one-time closeout scoring."""
    if not spec.is_frozen or spec.holdout_eras is None:
        raise HoldoutError("holdout_not_frozen")
    return EraFilter(mode="restrict", eras=frozenset(spec.holdout_eras))


# --------------------------------------------------------------------------- #
# Manifest reader
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ExperimentPolicy:
    """One experiment's frozen holdout spec, evaluation identity and program context (the PROGRAM_CONTEXT_KEYS present
    in its metadata, raw: the baseline receipts and every other key program initialization writes with them), taken
    from ONE read of its manifest."""

    spec: HoldoutSpec | None = None
    evaluation: dict[str, object] | None = None
    manifest_path: Path | None = None
    program_receipts: dict[str, object] = field(default_factory=dict)


def policy_identity(policy: ExperimentPolicy) -> str:
    """Type-sensitive identity of a policy's scientific content (spec, evaluation, program receipts): two reads of one
    admitted record agree exactly, while 16 and 16.0 or a removed holdout differ."""
    content = [
        policy.spec.to_metadata() if policy.spec is not None else None,
        policy.evaluation,
        policy.program_receipts,
    ]
    return json.dumps(content, sort_keys=True, separators=(",", ":"), default=str)


def read_experiment_policy(*, store_root: str | Path, experiment_id: str) -> ExperimentPolicy:
    """Read an experiment's holdout and evaluation policy once, from the store's own experiments root.

    Only a manifest that genuinely does not exist (ENOENT below a resolvable directory, live and archived) is an absent
    optional policy. Any other lookup failure (EACCES, ENOTDIR, a dangling or unresolvable ancestor link, ...), an
    unreadable manifest, one that is not a JSON object, repeats any key, carries a non-object `metadata`/policy value or
    a malformed holdout spec fails closed, as does a live and an archived manifest for the same id: scoring must never
    silently drop a frozen identity or holdout exclusion. A recorded population era order must be a nonempty list of
    unique, nonempty labels in strict chronological order before any partition or fingerprint is derived from it; the
    holdout partition and fingerprint must match it, and a recorded search region must be exactly that order minus the
    frozen gap and holdout eras (the whole order when no frozen spec exists).
    Reads `experiment.json` directly so `scoring` resolves policy without importing `experiments` (import cycle).
    """
    manifest_path = _manifest_path(store_root=store_root, experiment_id=experiment_id)
    if manifest_path is None:
        return ExperimentPolicy()
    try:
        manifest = decode_manifest(manifest_path.read_bytes())
    except _DuplicateKeyError as exc:
        raise HoldoutError(f"experiment_manifest_invalid:{manifest_path}") from exc
    except (OSError, ValueError) as exc:
        raise HoldoutError(f"experiment_manifest_unreadable:{manifest_path}") from exc
    if not isinstance(manifest, dict):
        raise HoldoutError(f"experiment_manifest_invalid:{manifest_path}")
    metadata = manifest.get("metadata", {})
    return policy_from_metadata({} if metadata is None else metadata, manifest_path=manifest_path)


def policy_from_metadata(metadata: object, *, manifest_path: Path) -> ExperimentPolicy:
    """The holdout and evaluation policy of one manifest's `metadata` already read (read_experiment_policy's rules:
    the population order, the holdout partition and fingerprint, the recorded holdout fingerprint and the search
    region minus the frozen gap and holdout eras). Closeout validates the very record it verified with it, rather
    than a second read. `manifest_path` names the record in errors."""
    if not isinstance(metadata, dict):
        raise HoldoutError(f"experiment_manifest_invalid:{manifest_path}")
    holdout_payload = metadata.get(METADATA_KEY)
    evaluation = metadata.get(EVALUATION_KEY)
    if not isinstance(holdout_payload, (dict, type(None))) or not isinstance(evaluation, (dict, type(None))):
        raise HoldoutError(f"experiment_manifest_invalid:{manifest_path}")
    if _present_null(metadata, METADATA_KEY) or _present_null(metadata, EVALUATION_KEY):
        raise HoldoutError(f"experiment_manifest_invalid:{manifest_path}")
    era_order = None
    if evaluation is not None and "population_eras" in evaluation:
        era_order = _population_order(evaluation["population_eras"], manifest_path=manifest_path)
    spec = spec_from_metadata(holdout_payload, era_order=era_order)
    if evaluation is not None and evaluation.get("holdout_fingerprint") is not None:
        if spec is None or evaluation["holdout_fingerprint"] != spec.fingerprint:
            raise HoldoutError(f"experiment_manifest_invalid:{manifest_path}")
    if evaluation is not None and era_order is not None and "search_eras" in evaluation:
        frozen = spec is not None and spec.is_frozen
        excluded = set(spec.holdout_eras or ()) | set(spec.gap_eras or ()) if frozen and spec is not None else set()
        search = evaluation["search_eras"]
        if isinstance(search, list) and excluded & {era for era in search if isinstance(era, str)}:
            raise HoldoutOverlapError(f"evaluation_holdout_overlap:{manifest_path}")
        if search != [era for era in era_order if era not in excluded]:
            raise HoldoutError(f"experiment_manifest_invalid:{manifest_path}")
    return ExperimentPolicy(
        spec=spec,
        evaluation=dict(evaluation) if evaluation is not None else None,
        manifest_path=manifest_path,
        program_receipts={key: metadata[key] for key in PROGRAM_CONTEXT_KEYS if key in metadata},
    )


def _population_order(value: object, *, manifest_path: Path) -> tuple[str, ...]:
    """The whole recorded population order: nonempty, unique, nonempty string labels, strictly chronological. A
    rotated or duplicated order can carry a self-consistent fingerprint, so its own consistency proves nothing."""
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(era, str) or not era for era in value)
        or len(set(value)) != len(value)
        or not _chronological(tuple(value))
    ):
        raise HoldoutError(f"experiment_manifest_invalid:{manifest_path}")
    return tuple(value)


def metadata_spec(metadata: dict[str, object]) -> HoldoutSpec | None:
    """The holdout spec of one manifest's `metadata` (spec_from_metadata), deciding absence by key presence: only an
    absent key is no holdout. A present null is `holdout_spec_invalid`, as policy_from_metadata refuses it, so a
    manifest boundary never reads an explicit null as the genuine absence spec_from_metadata's None sentinel stands
    for (before repair-30 a null holdout closed out holdout-free)."""
    if _present_null(metadata, METADATA_KEY):
        raise HoldoutError("holdout_spec_invalid")
    return spec_from_metadata(metadata.get(METADATA_KEY))


def _present_null(metadata: dict[str, object], key: str) -> bool:
    return key in metadata and metadata[key] is None


def decode_manifest(raw: bytes) -> object:
    """Decode an experiment manifest image by the one strict rule every manifest consumer shares: UTF-8 JSON in which
    no object repeats a key (never last-wins). Raises ValueError (a repeated key is _DuplicateKeyError). Policy reads,
    experiment reads and conditional manifest updates all decode with it, so the record one admits is the record the
    others admit (before repair-30 a holdout repeated false-then-null was refused here and absent elsewhere)."""
    return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_keys)


class _DuplicateKeyError(ValueError):
    """A JSON object repeats a key (any repeat: equal-comparing values such as true and 1 differ in type)."""


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    decoded: dict[str, object] = {}
    for key, value in pairs:
        if key in decoded:
            raise _DuplicateKeyError(key)
        decoded[key] = value
    return decoded


def resolve_active_spec(*, store_root: str | Path, experiment_id: str) -> HoldoutSpec | None:
    """Read one experiment's holdout spec, or None when unset (fails closed like read_experiment_policy)."""
    return read_experiment_policy(store_root=store_root, experiment_id=experiment_id).spec


def resolve_evaluation_identity(*, store_root: str | Path, experiment_id: str) -> dict[str, object] | None:
    """Read the frozen program-workflow evaluation identity (fails closed like read_experiment_policy)."""
    return read_experiment_policy(store_root=store_root, experiment_id=experiment_id).evaluation


def read_prediction_era_order(predictions_path: str | Path, *, era_col: str = "era") -> tuple[str, ...]:
    """Return the numeric-chronological distinct era order from a predictions parquet, by the deterministic
    chronology validator CV uses (training.cv._sorted_unique_eras): labels of one chronological position ("0156" and
    "156"), numeric and text labels mixed, or a digit int() refuses are typed TrainingConfigError refusals
    (`training_cv_era_order_ambiguous`, `_order_unorderable`, `_label_invalid`) before any partition or persist.
    Before repair-30 such a pair sorted by hash seed (a different frozen era per process) and the others escaped as
    raw TypeError/ValueError. Imported lazily: training imports scoring, which imports this module."""
    from numereng.features.training.cv import _sorted_unique_eras

    frame = pd.read_parquet(Path(predictions_path), columns=[era_col])
    return tuple(str(era) for era in _sorted_unique_eras(str(era) for era in frame[era_col].tolist()))


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _manifest_path(*, store_root: str | Path, experiment_id: str) -> Path | None:
    """The live or archived manifest under the resolved store's own experiments root; None when neither exists.

    Existence uses lstat: only ENOENT below a resolvable directory means absent. A directory, a dangling link or an
    unreadable entry at the manifest path is read (and fails closed), and a lookup that cannot see whether the manifest
    exists (no traversal permission, an ancestor that is not a directory, a dangling ancestor link that also reports
    ENOENT) fails closed rather than passing as an absent experiment."""
    layout = resolve_workspace_layout_from_store_root(store_root)
    live = layout.experiments_root / experiment_id / "experiment.json"
    archived = layout.experiments_root / _ARCHIVE_DIRNAME / experiment_id / "experiment.json"
    present = [path for path in (live, archived) if _present(path)]
    if len(present) > 1:
        raise HoldoutError(f"experiment_manifest_conflict:{experiment_id}")
    return present[0] if present else None


def _present(path: Path) -> bool:
    try:
        return path_present(path)
    except OSError as exc:
        raise HoldoutError(f"experiment_manifest_unreadable:{path}") from exc


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


__all__ = [
    "MODE",
    "METADATA_KEY",
    "EVALUATION_KEY",
    "OPENING_RECEIPT_KEY",
    "SEAL_RECORD_KEY",
    "PROGRAM_CONTEXT_KEYS",
    "PROGRAM_DOCUMENT",
    "PROGRAM_RECEIPT_KEYS",
    "EraFilter",
    "ExperimentPolicy",
    "HoldoutError",
    "HoldoutOverlapError",
    "HoldoutSpec",
    "build_spec",
    "decode_manifest",
    "exclusion_filter",
    "holdout_fingerprint",
    "metadata_spec",
    "partition_eras",
    "policy_identity",
    "read_experiment_policy",
    "read_prediction_era_order",
    "resolve_active_spec",
    "resolve_evaluation_identity",
    "restriction_filter",
    "seal",
    "spec_from_metadata",
    "verify_fingerprint",
]
