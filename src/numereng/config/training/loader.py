"""Training config loading and canonical JSON validation helpers.

A receipted config name (a program's baseline config, a round's parent config) is read with
read_config_receipt: the name must be one `.json` file directly under its configs directory, and the
kernel's own lookup of the configs directory and name AS SPELLED (no pathlib normalization) must reach
that file, whose bytes are then read from the descriptor that lookup opened. Containment is proven on
descriptors: the opened file must be the direct regular child of the configs directory held open.
Its content is validated with parse_training_config_bytes.

USAGE:
    payload = load_training_config_json(Path("configs/baseline.json"))
    receipt = read_config_receipt(Path("experiments/x/configs"), "baseline.json")
    payload = parse_training_config_bytes(receipt.data)
    image = validate_training_config_payload(payload)  # an image already read, validated again (a fresh dump)
"""

from __future__ import annotations

import errno
import json
import os
import stat
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from numereng.config.training.contracts import TrainingConfig
from numereng.config.workspace import resolve_runtime_path

_JSON_EXTENSION = ".json"
_SCHEMA_PATH = Path(__file__).resolve().parent / "schema" / "training_config.schema.json"


class TrainingConfigLoaderError(ValueError):
    """Raised when one training config payload fails canonical validation."""


def ensure_json_config_path(value: str, *, field_name: str = "config_path") -> str:
    """Ensure one config path points to a `.json` file."""
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be empty")
    if not stripped.lower().endswith(_JSON_EXTENSION):
        raise ValueError(f"{field_name} must reference a .json file")
    return stripped


def ensure_json_config_uri(value: str, *, field_name: str = "config_s3_uri") -> str:
    """Ensure one config S3 URI points to a `.json` object."""
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be empty")
    if not stripped.startswith("s3://"):
        raise ValueError(f"{field_name} must be an s3:// URI")
    if not stripped.lower().endswith(_JSON_EXTENSION):
        raise ValueError(f"{field_name} must reference a .json object")
    return stripped


def load_training_config_json(config_path: Path) -> dict[str, object]:
    """Load and validate one canonical training config JSON file."""
    config_path = resolve_runtime_path(config_path)
    if not config_path.exists():
        raise TrainingConfigLoaderError(f"training_config_file_not_found:{config_path}")

    if config_path.suffix.lower() != _JSON_EXTENSION:
        raise TrainingConfigLoaderError("training_config_json_required")
    return _parse_training_config_text(config_path.read_text(encoding="utf-8"))


def parse_training_config_bytes(data: bytes) -> dict[str, object]:
    """Validate one training config file's bytes as load_training_config_json validates the file it reads: UTF-8 (a
    UnicodeDecodeError propagates), a JSON object, the TrainingConfig contract; returns its canonical dump."""
    return _parse_training_config_text(data.decode("utf-8"))


def validate_training_config_payload(payload: object) -> dict[str, object]:
    """Validate one config image already read (a mapping, say the payload a caller verified) as
    load_training_config_json validates a file's text: the TrainingConfig contract; returns a fresh canonical dump
    that shares no object with `payload`."""
    if not isinstance(payload, dict):
        raise TrainingConfigLoaderError("training_config_not_dict")
    return _validated_payload(deepcopy(payload))


def _parse_training_config_text(text: str) -> dict[str, object]:
    try:
        raw_payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise TrainingConfigLoaderError("training_config_json_invalid") from exc

    if not isinstance(raw_payload, dict):
        raise TrainingConfigLoaderError("training_config_not_dict")
    return _validated_payload(raw_payload)


def _validated_payload(raw_payload: object) -> dict[str, object]:
    try:
        validated = TrainingConfig.model_validate(raw_payload)
    except ValidationError as exc:
        detail = _first_validation_error(exc)
        raise TrainingConfigLoaderError(f"training_config_schema_invalid:{detail}") from exc

    dumped = validated.model_dump(mode="python", exclude_none=True)
    return {str(key): value for key, value in dumped.items()}


# --------------------------------------------------------------------------- #
# Config receipts
# --------------------------------------------------------------------------- #

# The kernel's lookup of a spelled name found no file: a component is missing (ENOENT), is not a directory (ENOTDIR)
# or loops (ELOOP). Any other failure (EACCES, EIO, ...) is an unreadable receipt, not an absent config.
_LOOKUP_MISSING = frozenset({errno.ENOENT, errno.ENOTDIR, errno.ELOOP})
# The configs directory is held by a search-only descriptor where the platform has one (O_SEARCH needs only the search
# permission a lookup through the directory already needs), otherwise a read-only directory descriptor.
_DIRECTORY_FLAGS = getattr(os, "O_SEARCH", os.O_RDONLY) | os.O_DIRECTORY


class ConfigReceiptError(ValueError):
    """A receipted config name that names no readable config. `kind` is one of:

    - `unnamed`: empty, or holding a NUL (no file name can);
    - `outside`: its resolution leaves the configs directory;
    - `invalid`: not one `.json` file directly under the configs directory;
    - `missing`: the kernel's lookup of the name as spelled finds no regular file (ENOENT, ENOTDIR, ELOOP, or a
      directory, FIFO or other non-regular file);
    - `unreadable`: any other lookup or read failure (EACCES, EIO), or a name that stopped naming the file it
      resolved to while it was read.
    Each consumer maps the kind to its own existing error codes."""

    def __init__(self, kind: str, name: str) -> None:
        super().__init__(f"training_config_receipt_{kind}:{name}")
        self.kind = kind
        self.name = name


@dataclass(frozen=True)
class ConfigReceipt:
    """One receipted config: the contained file its name reached (the configs directory resolved, plus the file's
    own name) and the bytes read from the descriptor the name's own lookup opened."""

    path: Path
    data: bytes


def read_config_receipt(config_dir: Path, name: str) -> ConfigReceipt:
    """Read the config a receipted `name` names under `config_dir` (ConfigReceiptError otherwise).

    Selection is the kernel's own lookup of the receipt AS SPELLED: the configs directory as the caller spells it (a
    symlink kept, never replaced by its resolution) joined to the name as a string (os.path.join), so nothing pathlib
    or realpath would normalize is lost. A trailing `/` or `/.` on the name requires a directory there (a file is
    ENOTDIR), and a configs-directory alias whose target cannot be looked up (`missing/../actualconfigs`) reaches no
    file (ENOENT), although the lexical resolution of either names the genuine config. Each of those, like a missing
    file, a loop or `missing/..`, `file/..` and `loop/..` before a genuine basename (ENOENT, ENOTDIR, ELOOP), is
    `missing`; any other lookup error (EACCES, EIO) is `unreadable`. A non-regular file (a directory, a FIFO: opened
    without blocking) is `missing`, as `Path.is_file` judged it.

    Containment keeps its rule, judged first on the resolution: os.path.realpath of the spelling must stay inside
    os.path.realpath of the configs directory (`outside`, never opened) and be one `.json` file directly under it
    (`invalid`). That judgment is of pathnames, which a concurrent replacement can redirect before the raw open, so
    the open is proven on the held descriptors: the configs directory, opened through the caller's spelling before
    the raw open and held, must have the device and inode of a later `stat` of the resolved root (one more pathname
    lookup, so the root's identity is established as of that check, not before the first open), and the file the
    raw open reached must be that held directory's direct child of the judged name, a regular file and not a symlink
    (`os.stat(child, dir_fd=..., follow_symlinks=False)`, relative to the held directory), with the opened device and
    inode. A child or directory replaced around the open (a symlink out of the directory swapped in, a directory
    swapped for another, a working directory changed under a relative spelling) is therefore `unreadable`; a
    hardlink or a contained alias is that very child. The bytes are read from the opened descriptor, and the read is
    one version of the file: its regular-file identity, size, modification and change times must be those the
    descriptor had before the read, and the bytes read must be that size, else `unreadable` (an in-place write
    during a chunked read would otherwise combine two versions; a write the file system does not show in those
    times, within their resolution, is not observable). So the receipt's spelling, the containment proof and the
    bytes a caller validates and hashes are one file. Directory searches use O_SEARCH where the platform has it and
    fall back to O_RDONLY elsewhere (only the macOS behavior is exercised). Before repair-23 the spelling was
    composed from the resolved directory with pathlib (`baseline.json/` became `baseline.json`); before repair-24
    containment compared the opened file with a second lookup of the resolved pathname, which followed the same
    replacement outside."""
    if not name.strip() or "\x00" in name:
        raise ConfigReceiptError("unnamed", name)
    directory = os.fspath(config_dir)
    spelling = os.path.join(directory, name)  # the raw selection: no normalization of the directory or the name
    root = Path(os.path.realpath(directory))
    resolved = Path(os.path.realpath(spelling))
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ConfigReceiptError("outside", name) from exc
    if resolved.parent != root or resolved.suffix.lower() != _JSON_EXTENSION:
        raise ConfigReceiptError("invalid", name)
    held = _open_receipt(directory, name, flags=_DIRECTORY_FLAGS)
    try:
        fd = _open_receipt(spelling, name, flags=os.O_RDONLY | os.O_NONBLOCK)
        try:
            data = _contained_bytes(held, fd, root=root, child=resolved.name, name=name)
        finally:
            os.close(fd)
    finally:
        os.close(held)
    return ConfigReceipt(resolved, data)


def _open_receipt(spelling: str, name: str, *, flags: int) -> int:
    """The kernel's own open of one receipt spelling: ENOENT, ENOTDIR or ELOOP `missing`, any other error
    `unreadable`."""
    try:
        return os.open(spelling, flags)
    except OSError as exc:
        raise ConfigReceiptError("missing" if exc.errno in _LOOKUP_MISSING else "unreadable", name) from exc


def _version(status: os.stat_result) -> tuple[int, ...]:
    """What a descriptor's status shows of the file version it reads: identity, size and modification/change times."""
    return status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns


def _contained_bytes(held: int, fd: int, *, root: Path, child: str, name: str) -> bytes:
    """The bytes of `fd` (the raw open of a receipt) once it is proven contained (read_config_receipt): `held` is the
    judged configs directory `root`, and `fd` is the regular file linked as `held`'s direct child `child`. The bytes
    are one version: the descriptor's status after the complete read must equal its status before it (_version) and
    the byte count its size, else `unreadable`."""
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode):
            raise ConfigReceiptError("missing", name)
        directory, judged = os.fstat(held), os.stat(root)
        linked = os.stat(child, dir_fd=held, follow_symlinks=False)
        if (
            (directory.st_dev, directory.st_ino) != (judged.st_dev, judged.st_ino)
            or not stat.S_ISREG(linked.st_mode)
            or (linked.st_dev, linked.st_ino) != (opened.st_dev, opened.st_ino)
        ):
            raise ConfigReceiptError("unreadable", name)
        chunks: list[bytes] = []
        while chunk := os.read(fd, 1 << 20):
            chunks.append(chunk)
        final = os.fstat(fd)
    except OSError as exc:
        raise ConfigReceiptError("unreadable", name) from exc
    data = b"".join(chunks)
    if not stat.S_ISREG(final.st_mode) or _version(final) != _version(opened) or len(data) != opened.st_size:
        raise ConfigReceiptError("unreadable", name)
    return data


# --------------------------------------------------------------------------- #
# Schema export
# --------------------------------------------------------------------------- #


def export_training_config_schema(path: Path) -> None:
    """Export canonical JSON schema for the training config contract."""
    schema = TrainingConfig.model_json_schema()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def canonical_schema_path() -> Path:
    """Return path for the checked-in canonical JSON schema."""
    return _SCHEMA_PATH


def _first_validation_error(exc: ValidationError) -> str:
    errors = exc.errors()
    if not errors:
        return "invalid payload"

    first = errors[0]
    location = ".".join(str(part) for part in first.get("loc", ()))
    message = str(first.get("msg", "invalid value"))
    if not location:
        return message
    return f"{location}:{message}"


__all__ = [
    "ConfigReceipt",
    "ConfigReceiptError",
    "TrainingConfigLoaderError",
    "canonical_schema_path",
    "ensure_json_config_path",
    "ensure_json_config_uri",
    "export_training_config_schema",
    "load_training_config_json",
    "parse_training_config_bytes",
    "read_config_receipt",
]
