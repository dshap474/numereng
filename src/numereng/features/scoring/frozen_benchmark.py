"""Bind a Classic scoring call's reads to one request-owned image per source: its scored predictions always, and the
bytes a frozen evaluation froze.

Classic scoring decodes the benchmark in several places (the evaluation replay, the scorer and the artifact joins),
normally through caches keyed by path and projection, and reads its label and feature columns from the dataset files
through the bounded Parquet reader. Inside `frozen_benchmark_reads`, each of them decodes ONE request-owned image
instead (unity_sources.PinnedSource: the bytes copied once at the pin, hashed as copied, one image per file shared by
every spelling and role), whose sha256 is compared with the frozen digest before any read:
- the benchmark predictions, and its metadata when the freeze named it (metadata the freeze did not name is consumed
  as absent);
- with a role inventory, every frozen label file (`labels`), each required present with its frozen digest; the
  bounded reader then decodes only those image bytes and refuses any other dataset source;
- a derivative a frozen metadata file points to (the per-era baseline correlation artifact) only when the freeze
  declares it IN THE DERIVATIVE ROLE for the scored target; otherwise it is not consumed and the caller derives the
  series from the frozen rows (a freeze with no derivative declaration, such as the Classic catalog producer's,
  always computes; another frozen file a reference is pointed at, such as the benchmark, is never a derivative). A
  freeze that associates each target's metadata reference with a digest (`scoring_derivative_associations`) is
  checked target by target: the reference must yield exactly that target's bytes, so pointing one target's link at
  another target's declared artifact is refused however the links are arranged. A legacy map keyed only by path
  associates nothing, so it proves a target's membership only for one per-era reference string and one declared
  byte string (that reference must yield it, else refused); any other legacy combination with a declaration is
  refused as ambiguous before any read (today's links are not proof of what was declared).
A replacement before the pin, a warm cache that holds other bytes, an A-B-A swap, a same-size/mtime rewrite or a write
through a shared mapping therefore cannot pair a frozen digest with other rows. Index and join semantics are
unchanged: the same decoders run on the image bytes. A bound read whose path now resolves to another file fails
closed, and on exit every pinned name and every live file's content are checked against the pins and images.

`classic_call` gives every Classic public call (frozen or not) the same treatment for the object it scores: the
predictions spelling is workspace-rebased and anchored ONCE at the public entry (symlinks kept, so the final check
judges the caller's own spelling), the file is acquired once into an image, and the population check, the metric
stage, the artifact stage and the provenance digest all consume that image, handed from stage to stage as an EXPLICIT
loan (the `scored` argument), never found again by its name. A public call made without a loan is a fresh call: it
inherits no binding and no image of an enclosing call, even when nested (a caller's filter that calls a scorer), and
the enclosing call's binding and image hold again when it returns. Caller code run from inside a call (an era filter)
runs outside it (unbound_reads). Nothing decoded is cached or shared: every read decodes its own frame from the
call's immutable image bytes, so caller code that keeps a frame (nested objects included) cannot reach another read.
A saved receipt's own logical spelling (`alias`, kept when the receipt resolver followed a symlink to its selection)
is pinned beside the selection and verified with it, so a persistent retarget of that name is refused.

Inside a call, another spelling of a file the call already acquired (a meta-model path that is a symlink or a
hardlink to the scored predictions or to a frozen input) is registered as its own alias pin over the SAME image:
lookups match the caller's exact spelling, then the file identity (device, inode), so a hardlink can never reach a
path-keyed cache, and the alias's spelling is verified with the call's other pins before it returns. Role and digest
checks are unchanged: an alias only shares bytes, it never confers a role.

A binding belongs to one public call: `unbound_reads` runs an unfrozen call with no binding and no scored image (a
nested public call does not inherit its caller's pins), and the caller's binding is restored when it returns.

USAGE:
    with frozen_benchmark_reads(request.benchmark_source, request.frozen_sources, request.frozen_inventory):
        frame = load_benchmark_predictions_from_path(path, ...)  # decodes the pinned, verified image
    with unbound_reads(), scored_predictions(request.predictions_path) as scored:
        _run_classic_scoring(..., scored=scored)  # an unfrozen call: live paths, its own image, no inherited pins
    with classic_call(predictions_path, scored=scored) as image:  # the loan, or a fresh call without one
        frame = _read_image_parquet(image)  # metrics.py: a fresh decode of the image's bytes
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from numereng.config.workspace import runtime_spelling
from numereng.features.scoring.models import BenchmarkSource, FrozenSource
from numereng.features.scoring.unity_sources import PinnedReader, PinnedSource, SourceImage, close_all, first_changed
from numereng.features.training._bounded_parquet import bound_parquet_sources
from numereng.features.training.errors import TrainingDataError, TrainingError

# --------------------------------------------------------------------------- #
# Binding
# --------------------------------------------------------------------------- #


class _Binding:
    """The pins of one frozen Classic call: benchmark roles, label files and verified derivatives, with one image per
    file shared by all of them."""

    def __init__(self, frozen: Mapping[str, str]) -> None:
        self.frozen = frozen
        self.images: dict[tuple[int, int], SourceImage] = {}
        self.pins: dict[str, PinnedSource] = {}
        self.labels: dict[str, PinnedSource] = {}
        self.derived: dict[str, PinnedSource] = {}
        self.declared: dict[str, str] = {}  # frozen derivative identities (resolved path -> sha256) of the inventory
        self.associations: dict[str, tuple[str | None, str]] = {}  # target -> (frozen reference, sha256)
        self.catalogs: set[str] = set()  # resolved paths of frozen feature catalogs (pinned when consumed)
        self.catalog_pins: dict[str, PinnedSource] = {}
        self.aliases: dict[str, PinnedSource] = {}  # other spellings of pinned files (registered by pinned_file)

    def all(self) -> list[PinnedSource]:
        return [
            *self.pins.values(),
            *self.labels.values(),
            *self.derived.values(),
            *self.catalog_pins.values(),
            *self.aliases.values(),
        ]


class _Scored:
    """The scored object of one Classic call: its predictions pin, the image registry it shares (the binding's in a
    frozen call) and the alias spellings registered for the call's images while no binding owns them."""

    def __init__(self, pin: PinnedSource, images: dict[tuple[int, int], SourceImage]) -> None:
        self.pin = pin
        self.images = images
        self.aliases: dict[str, PinnedSource] = {}

    def all(self) -> list[PinnedSource]:
        return [self.pin, *self.aliases.values()]


_BOUND: ContextVar[_Binding | None] = ContextVar("frozen_benchmark_reads", default=None)
_SCORED: ContextVar[_Scored | None] = ContextVar("scored_predictions", default=None)
UNFROZEN = object()  # bound_derivative: a derivative the freeze does not name, not to be consumed


def _pin_verified(
    path: Path, frozen: Mapping[str, str], error: str, images: dict[tuple[int, int], SourceImage]
) -> PinnedSource:
    pinned = PinnedSource(path, images)
    try:
        identity = pinned.fingerprint()
    except Exception:
        pinned.close()
        raise
    if frozen.get(str(identity["path"])) != identity["sha256"]:
        pinned.close()
        raise TrainingError(error)
    return pinned


@contextmanager
def frozen_benchmark_reads(
    source: BenchmarkSource,
    frozen: Mapping[str, str],
    inventory: Sequence[FrozenSource] | None = None,
    *,
    images: dict[tuple[int, int], SourceImage] | None = None,
) -> Iterator[None]:
    """Pin the benchmark (and frozen metadata) and, with an inventory, every frozen label file; verify their digests
    against `frozen` (resolved path -> sha256), then serve every such read in this context from those descriptors.
    `images` is the image registry of an enclosing owner that already acquired these files (the catalog producer's
    request): a file it holds is served from that very image (never copied again), and the owner closes the images."""
    binding = _Binding(frozen)
    if images is not None:
        binding.images = images
    try:
        for role, path in (("predictions", source.predictions_path), ("metadata", source.metadata_path)):
            if path is None:
                continue
            spelling = Path(path).expanduser().absolute()
            if role == "metadata" and str(spelling.resolve()) not in frozen:
                continue
            kind = "" if role == "predictions" else "metadata_"
            binding.pins[role] = _pin_verified(
                spelling, frozen, f"training_score_benchmark_{kind}identity_mismatch", binding.images
            )
        for entry in inventory or ():
            if entry.role == "feature_catalog":
                binding.catalogs.add(entry.path)
            if entry.role == "derivative":
                binding.declared[entry.path] = entry.sha256
                if entry.target is not None:
                    binding.associations[entry.target] = (entry.reference, entry.sha256)
            if entry.role != "labels":
                continue
            path = Path(entry.path)
            if not path.is_file():
                raise TrainingError(f"training_score_evaluation_dataset_identity_mismatch:{path.name}")
            binding.labels[entry.path] = _pin_verified(
                path, frozen, f"training_score_evaluation_dataset_identity_mismatch:{path.name}", binding.images
            )
        openers = {key: (lambda pin=pin: PinnedReader(pin)) for key, pin in binding.labels.items()}
        token, scored = _BOUND.set(binding), _SCORED.set(None)  # a frozen call never inherits a caller's scored image
        try:
            with bound_parquet_sources(openers if inventory is not None else None):
                yield
        finally:
            _SCORED.reset(scored)
            _BOUND.reset(token)
        changed = first_changed(binding.all(), content=True)
        if changed is not None:
            kind = "dataset" if changed in [*binding.labels.values(), *binding.catalog_pins.values()] else "benchmark"
            raise TrainingDataError(f"training_{kind}_source_changed:{changed.path}")
    finally:
        close_all(binding.all(), binding.images if images is None else {})


@contextmanager
def unbound_reads() -> Iterator[None]:
    """Run an unfrozen public call with no binding: its benchmark and dataset reads see live paths, whatever an
    enclosing call bound, and it holds no scored image of its caller; the enclosing binding is back in force when it
    returns."""
    token, scored = _BOUND.set(None), _SCORED.set(None)
    try:
        with bound_parquet_sources(None):
            yield
    finally:
        _SCORED.reset(scored)
        _BOUND.reset(token)


@contextmanager
def scored_predictions(path: str | Path, *, alias: str | Path | None = None) -> Iterator[PinnedSource]:
    """Acquire the scored object of one Classic call: the predictions spelling workspace-rebased and anchored ONCE
    (runtime_spelling: absolute, symlinks kept), acquired into a request-owned image that the population check, the
    metric stage, the artifact stage and the provenance digest all consume through the explicit loan it yields. A
    call never reuses an enclosing call's image: each entry acquires its own. `alias` is the receipt's own logical
    name of `path` (a saved receipt that names a symlink): it is pinned beside it and must name the very same file
    (`training_predictions_source_changed:<alias>`). On a successful exit the caller's spelling, the alias and every
    alias spelling the call registered must still name the pinned file with the image's content
    (`training_predictions_source_changed:<path>`)."""
    spelling = runtime_spelling(path)
    binding = _BOUND.get()
    images: dict[tuple[int, int], SourceImage] = binding.images if binding is not None else {}
    pinned = PinnedSource(spelling, images)
    scored = _Scored(pinned, images)
    token = _SCORED.set(scored)
    try:
        if alias is not None:
            _pin_alias(scored, runtime_spelling(alias), pinned)
        yield pinned
        changed = first_changed(scored.all(), content=True)
        if changed is not None:
            raise TrainingDataError(f"training_predictions_source_changed:{changed.path}")
    finally:
        _SCORED.reset(token)
        close_all(scored.all(), {} if binding is not None else images)


@contextmanager
def classic_call(path: str | Path, *, scored: PinnedSource | None = None) -> Iterator[PinnedSource]:
    """The scored image of one Classic public entry. With `scored`, the explicit loan of the run service that owns
    the call (it must be that active call's own image); without it, a FRESH call: no inherited binding or image, its
    own acquisition of `path`, verified before it returns, the enclosing call (if any) restored afterwards."""
    if scored is not None:
        current = _SCORED.get()
        if current is None or current.pin is not scored:
            raise ValueError("classic_scored_loan_requires_the_active_call")
        yield scored
        return
    with unbound_reads(), scored_predictions(path) as pinned:
        yield pinned


# --------------------------------------------------------------------------- #
# Reads
# --------------------------------------------------------------------------- #


def bound_benchmark(path: str | Path, role: str = "predictions") -> PinnedSource | None:
    """The pinned frozen bytes for this read (None outside a binding, or for metadata the freeze never named). A
    bound read whose path no longer resolves to the pinned file fails closed."""
    binding = _BOUND.get()
    if binding is None or role not in binding.pins:
        return None
    pinned = binding.pins[role]
    if str(Path(path).expanduser().resolve()) != pinned.resolved:
        raise TrainingDataError(f"training_benchmark_source_changed:{path}")
    return pinned


def pinned_file(path: str | Path) -> PinnedSource | None:
    """The call's image of `path` when this call already acquired that file in any role (the benchmark, its
    metadata, a label file, a declared derivative, the scored predictions), else None (outside a binding and a scored
    call, or a file the call does not hold). Every other read of an already-acquired file (a Classic meta-model path
    that names the frozen benchmark parquet or the scored predictions, its schema and every column projection) and
    every digest reported for it use this image, never a path-keyed cache or a re-hash of the path.

    Lookup is by the caller's exact absolute spelling, then by file identity: a spelling the call never pinned that
    names an acquired file (a symlink or a HARDLINK) is registered as an alias pin sharing that image, so its binding
    is verified with the call's other pins before the call returns."""
    binding, scored = _BOUND.get(), _SCORED.get()
    if binding is None and scored is None:
        return None
    spelling = Path(path).expanduser().absolute()
    pins = [*(binding.all() if binding is not None else ()), *(scored.all() if scored is not None else ())]
    found = next((pin for pin in pins if pin.key == str(spelling)), None)
    if found is not None:
        return found
    owner: _Scored | _Binding = scored if scored is not None else binding  # type: ignore[assignment]
    try:
        status = os.stat(spelling)
    except OSError:
        return None
    if (status.st_dev, status.st_ino) not in owner.images:
        return None
    alias = PinnedSource(spelling, owner.images)
    owner.aliases[alias.key] = alias
    return alias


def anchor_alias(spelling: str | Path, selection: str | Path) -> None:
    """Pin a caller's logical name of a file the call holds. `selection` is what a reader resolved `spelling` to (a
    configured meta-model or benchmark path that is a symlink): when the call already holds that file (an alias of
    its scored image or of a frozen input), `spelling` itself is registered as an alias pin of the same image, so the
    caller's own name is verified when the call returns, not only the name it resolved to. It must name that very
    file now (`training_predictions_source_changed:<spelling>`, or `training_benchmark_source_changed:<spelling>`
    inside a frozen binding without a scored call). A file the call does not hold is a live read with nothing to
    anchor."""
    held = pinned_file(selection)
    if held is None:
        return
    binding, scored = _BOUND.get(), _SCORED.get()
    owner: _Scored | _Binding = scored if scored is not None else binding  # type: ignore[assignment]
    _pin_alias(owner, Path(spelling).expanduser().absolute(), held)


def _pin_alias(owner: _Scored | _Binding, spelling: Path, held: PinnedSource) -> None:
    """Register `spelling` as an alias pin of `held`'s image with the call's other pins (verified when it returns);
    a spelling naming any other file is refused before it is read."""
    if str(spelling) == held.key:
        return
    error = "predictions" if isinstance(owner, _Scored) else "benchmark"
    if not _names(spelling, held):
        raise TrainingDataError(f"training_{error}_source_changed:{spelling}")
    alias = owner.aliases.get(str(spelling))
    if alias is None:
        alias = PinnedSource(spelling, owner.images)
        owner.aliases[alias.key] = alias
    if (alias.stat.st_dev, alias.stat.st_ino) != (held.stat.st_dev, held.stat.st_ino):
        raise TrainingDataError(f"training_{error}_source_changed:{spelling}")


def _names(spelling: Path, held: PinnedSource) -> bool:
    try:
        status = os.stat(spelling)
    except OSError:
        return False
    return (status.st_dev, status.st_ino) == (held.stat.st_dev, held.stat.st_ino)


def bound_feature_catalog(path: str | Path) -> PinnedSource | None:
    """The frozen features.json bytes for a feature-set selection (FNC neutralizers): pinned and verified against the
    frozen `feature_catalog_sha256` when first consumed (`training_score_feature_catalog_identity_mismatch:<path>`).
    Inside a binding that froze a catalog, a catalog read at any other path is refused
    (`training_score_feature_catalog_unfrozen:<path>`). None outside a binding, or for a freeze that recorded no
    catalog digest (read live)."""
    binding = _BOUND.get()
    if binding is None or not binding.catalogs:
        return None
    resolved = str(Path(path).expanduser().resolve())
    if resolved not in binding.catalogs:
        raise TrainingError(f"training_score_feature_catalog_unfrozen:{path}")
    if resolved not in binding.catalog_pins:
        error = f"training_score_feature_catalog_identity_mismatch:{path}"
        try:
            binding.catalog_pins[resolved] = _pin_verified(
                Path(path).expanduser().absolute(), binding.frozen, error, binding.images
            )
        except OSError as exc:
            raise TrainingError(error) from exc
    return binding.catalog_pins[resolved]


def labels_bound() -> bool:
    """Inside a binding that pinned the frozen label files (every label value must then come from those rows)."""
    binding = _BOUND.get()
    return binding is not None and bool(binding.labels)


def benchmark_bound() -> bool:
    """Inside a binding that pinned the benchmark predictions and verified them against the frozen digest: every
    benchmark read of this call is then that image (bound_benchmark), or refused when its path names another file."""
    binding = _BOUND.get()
    return binding is not None and "predictions" in binding.pins


def metadata_unfrozen() -> bool:
    """Inside a binding whose freeze named no benchmark metadata (none is consumed)."""
    binding = _BOUND.get()
    return binding is not None and "metadata" not in binding.pins


def require_unassociated(target: str) -> None:
    """A metadata exit that establishes no reference for `target` (frozen metadata absent, unfrozen, unreadable, not an
    object, or without an `artifacts` map) is computed from frozen rows only when the freeze associated no derivative
    with that target. A freeze that recorded the target's reference -> digest association but whose frozen metadata
    cannot yield that reference is internally inconsistent, even with every file digest matching:
    `training_score_benchmark_derivative_association_mismatch:<target>`, as for a metadata map that lacks the entry."""
    binding = _BOUND.get()
    if binding is not None and target in binding.associations:
        raise TrainingError(f"training_score_benchmark_derivative_association_mismatch:{target}")


def require_usable_association(target: str, cause: str) -> None:
    """After a target's associated derivative was bound (its recorded reference named it and the bytes matched the
    associated digest), every exit that cannot use those bytes (`cause`: unreadable or not Parquet, no era column, no
    value column, no real numeric values, era keys of another or a mixed type, a non-finite value or two different
    values for a scored era, no scored era or a scored era missing) is refused rather than computed from frozen rows:
    `training_score_benchmark_derivative_unusable:<target>:<cause>`. The freeze declared that derivative for the
    target, so a computed series would silently replace it. A target the freeze associated with nothing (and any
    target outside a binding or under a legacy map) keeps its computed fallback."""
    binding = _BOUND.get()
    if binding is not None and target in binding.associations:
        raise TrainingError(f"training_score_benchmark_derivative_unusable:{target}:{cause}")


def declared_derivative(
    candidates: Sequence[Path],
    *,
    references: Sequence[str] = (),
    target: str | None = None,
    reference: str | None = None,
) -> PinnedSource | object | None:
    """The derivative the freeze declares for `target`, whose frozen metadata names it by `reference` (`candidates`:
    the locations that reference can name; `references`: every per-era derivative reference string of that frozen
    metadata): pinned and verified BEFORE any optional discovery, so a declared derivative that went missing or was
    replaced is refused (`training_score_benchmark_derivative_missing:<path>` /
    `training_score_benchmark_derivative_mismatch:<path>`), never silently replaced by a series computed from rows.

    Only a DERIVATIVE declaration (an inventory entry of role `derivative`) authorizes a derivative read. Any other
    frozen file (the benchmark predictions, label files, the feature catalog) is never consumed as a derivative,
    whatever a metadata reference names today; a freeze declaring no derivative computes every target's series from
    its frozen rows (the caller's bound_derivative then reports UNFROZEN).

    With target associations (the freeze recorded target + reference -> digest), each target is judged alone: its
    recorded reference must be the frozen metadata's (`training_score_benchmark_derivative_association_mismatch`;
    the same when the metadata exits before any reference can be read: require_unassociated) and must yield exactly
    the associated bytes; a target the freeze associated with nothing is UNFROZEN (computed
    from the frozen rows), whatever declared file its reference reaches today.

    A legacy map (path -> digest only) associates no target, and today's links cannot prove which reference declared
    a digest at freeze time (retargeting a once-undeclared reference at a declared file keeps every file and every
    reachability intact). It is provable only for ONE per-era reference string with ONE declared byte string: that
    reference is the declared one and must yield those bytes (a candidate resolving to a declared path is verified;
    else an existing candidate must hold that digest, byte-identical copies included; else
    `training_score_benchmark_derivative_unresolved:<path>`). Any other legacy combination with a declaration
    (several reference strings, or several distinct declared byte strings) is refused for a target with a reference
    before any derivative is read (`training_score_benchmark_derivative_ambiguous:<path>`). None outside a binding,
    for no reference, or when the freeze declares no derivative."""
    binding = _BOUND.get()
    if binding is None:
        return None
    if binding.associations:
        return _associated_derivative(binding, candidates, target=target, reference=reference)
    if not candidates or not binding.declared:
        return None
    if len(set(binding.declared.values())) > 1 or len(set(references)) > 1:
        raise TrainingError(f"training_score_benchmark_derivative_ambiguous:{candidates[0]}")
    for candidate in candidates:
        resolved = str(Path(candidate).expanduser().resolve())
        if resolved in binding.derived:
            return binding.derived[resolved]
        if resolved not in binding.declared:
            continue
        spelling = Path(candidate).expanduser().absolute()
        try:
            binding.derived[resolved] = _pin_verified(
                spelling, binding.declared, f"training_score_benchmark_derivative_mismatch:{spelling}", binding.images
            )
        except OSError as exc:
            raise TrainingError(f"training_score_benchmark_derivative_missing:{spelling}") from exc
        return binding.derived[resolved]
    spelling = Path(candidates[0]).expanduser().absolute()
    existing = next((Path(path).expanduser().absolute() for path in candidates if Path(path).is_file()), None)
    if existing is not None:
        pinned = PinnedSource(existing, binding.images)
        try:
            declared = pinned.fingerprint()["sha256"] in binding.declared.values()
        except Exception:
            pinned.close()
            raise
        if declared:
            binding.derived[pinned.resolved] = pinned
            return pinned
        pinned.close()
    raise TrainingError(f"training_score_benchmark_derivative_unresolved:{spelling}")


def _associated_derivative(
    binding: _Binding, candidates: Sequence[Path], *, target: str | None, reference: str | None
) -> PinnedSource | object | None:
    """One target's derivative under a freeze that recorded target + reference -> digest (declared_derivative)."""
    association = binding.associations.get(target) if target is not None else None
    if association is None:
        return UNFROZEN if candidates else None
    recorded_reference, digest = association
    if reference != recorded_reference:
        raise TrainingError(f"training_score_benchmark_derivative_association_mismatch:{target}")
    existing = next((Path(path).expanduser().absolute() for path in candidates if Path(path).is_file()), None)
    if existing is None:
        raise TrainingError(f"training_score_benchmark_derivative_missing:{candidates[0] if candidates else target}")
    pinned = PinnedSource(existing, binding.images)
    try:
        actual = pinned.fingerprint()["sha256"]
    except Exception:
        pinned.close()
        raise
    if actual != digest:
        pinned.close()
        raise TrainingError(f"training_score_benchmark_derivative_mismatch:{existing}")
    held = binding.derived.get(pinned.resolved)
    if held is not None:  # the same file already pinned for another target: one pin per file (same image)
        pinned.close()
        return held
    binding.derived[pinned.resolved] = pinned
    return pinned


def bound_derivative(path: str | Path) -> PinnedSource | object | None:
    """A file a frozen input points to (a per-era artifact named by frozen metadata): None outside a binding (read by
    path), its pinned, digest-verified bytes when the freeze declares it as a DERIVATIVE, else UNFROZEN (not to be
    consumed; another frozen role, such as the benchmark predictions, is never a derivative)."""
    binding = _BOUND.get()
    if binding is None:
        return None
    resolved = str(Path(path).expanduser().resolve())
    if resolved not in binding.declared:
        return UNFROZEN
    if resolved not in binding.derived:
        binding.derived[resolved] = _pin_verified(
            Path(path).expanduser().absolute(),
            binding.declared,
            f"training_score_benchmark_derivative_mismatch:{path}",
            binding.images,
        )
    return binding.derived[resolved]
