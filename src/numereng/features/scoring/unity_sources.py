"""Serve every Unity source of one scoring request from one immutable, request-owned byte image.

A request acquires each source once, keyed by the absolute spelling its public entry froze before any caller code
ran (never re-resolved and never re-anchored to the working directory: a relative spelling is refused, so neither a
retargeted symlink nor a progress callback's chdir can redirect a lookup or its provenance). Acquisition opens the
file and copies its bytes, hashing exactly what it copies, into an unlinked temporary file that only this request
holds (the SourceImage: disk-backed beside the source, or in the temp directory when that is not writable). The
sha256, every schema check and every Parquet read (dated streams, population keys, fold labels) decode that image, so
neither a path swapped mid-request (atomic replace, delete and recreate, symlink A->B->A) nor a write through a shared
mapping of the file that changes no stat field can feed other bytes into the request: the bytes decoded are the bytes
hashed. Spellings of one file (symlink aliases, one parquet read as benchmark and meta-model) share one image per
request. Inside a request, a read of a path that was never pinned fails closed (`unity_source_unpinned:<path>`).

Acquisition is honest, not atomic: a writer active while the bytes are copied can leave a mixture in the image, and
its digest then names that mixture, which is what is decoded and what a frozen digest is compared with. Acquisition
fails closed when the file's size, mtime, ctime or name binding changed while it was copied. Before a public call
returns, one sweep over every source requires each caller path to still name its pinned file (symlinks followed)
with unchanged size, mtime and ctime AND the live bytes behind the descriptor to still hash to the image (the final
content check: an observable replacement, even one that changed no stat field, is caught). Any difference is
`unity_source_changed:<path>`, and a failure raised while a source's status had changed is reported as that change.
A change that was undone before the final check, and never reached the image, is not observable and is not claimed:
it cannot have affected the result.

Frozen identities: a request for a frozen experiment carries its expected map (resolved path -> sha256) and every
source consumed in a scientific role must match it (require_frozen), compared from the same pinned bytes; only the
predictions role is unfrozen, so a predictions file that also serves as the benchmark is checked as the benchmark.
With the role inventory, a frozen file must also be read in the role it was frozen for.

Boundaries: every public call opens its own request (request_scope). Only the canonical adapter shares its request
with the scorer it calls, by an explicit one-shot loan (lend/scorer_scope), because it keeps reading the same
predictions afterwards and verifies everything before it returns. Caller code run from inside a request (progress
callbacks) runs outside it (outside_request): its reads see live paths and any public call it makes is independent
and verified before it returns.

Cost and limits: each distinct source file costs one copy on disk for the life of its request (its full size, in an
unlinked file beside it; RAM stays bounded by the existing streaming reads) and one extra full read for the final
content check; every descriptor and image closes on every exit, and an unlinked image leaves nothing behind. The
sources are separate files and the final sweep checks them one after another, so it is not an atomic multi-file
snapshot: a change to a source after its own check in that sweep (or before the caller receives the result) is
outside any check this process can make; the result still names exactly the image bytes it decoded.

USAGE:
    with request_scope() as scope:
        scope.pin(path)
        frame = pd.read_parquet(parquet_source(path))  # the image bytes (the live path outside a request)
        with lend(scope):
            score_unity_predictions(...)  # claims the loan through scorer_scope; the lender verifies last
"""

from __future__ import annotations

import errno
import hashlib
import io
import os
import stat
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING

from numereng.features.training.errors import TrainingDataError

if TYPE_CHECKING:
    from numereng.features.scoring.models import FrozenSource

# --------------------------------------------------------------------------- #
# Pinned descriptors
# --------------------------------------------------------------------------- #

CHUNK_BYTES = 1 << 20
# A caller spelling that no longer reaches a file (removed, an ancestor replaced by a file or a link loop) has
# changed identity; other OSErrors (permissions, I/O, descriptor exhaustion) are environment failures and propagate.
IDENTITY_ERRNOS = frozenset({errno.ENOENT, errno.ENOTDIR, errno.ELOOP})


def _identity(stat: os.stat_result) -> tuple[int, ...]:
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def anchored(path: str | Path, cwd: Path) -> Path:
    """One caller spelling made absolute against the working directory its public entry captured ONCE (with `~`
    expanded; symlinks kept, never resolved), so a chdir by concurrent or re-entrant caller code between two
    spellings cannot anchor them to different directories."""
    spelling = Path(path).expanduser()
    return spelling if spelling.is_absolute() else cwd / spelling


def source_key(path: Path) -> str:
    """The absolute spelling frozen at public entry: symlinks are deliberately not resolved, so retargeting one cannot
    change which pinned descriptor a later lookup of the same spelling finds. A relative spelling would be re-anchored
    to the current working directory, which caller code may change mid-request, so it is refused."""
    spelling = Path(path)
    if not spelling.is_absolute():
        raise TrainingDataError(f"unity_source_path_not_absolute:{path}")
    return str(spelling)


def _hash_descriptor(fd: int, sink: Callable[[bytes], object] | None = None) -> tuple[str, int]:
    """sha256 and length of every byte currently readable through `fd` (positional reads from offset 0), each chunk
    handed to `sink` exactly as hashed."""
    digest, offset = hashlib.sha256(), 0
    while chunk := os.pread(fd, CHUNK_BYTES, offset):
        digest.update(chunk)
        if sink is not None:
            sink(chunk)
        offset += len(chunk)
    return digest.hexdigest(), offset


class SourceImage:
    """The request-owned, immutable copy of one source file's bytes: an unlinked temporary file that only this process
    holds and never writes after acquisition. `sha256` and `size` are of exactly the bytes copied, so every read served
    from it and every identity reported for it describe one and the same byte string."""

    def __init__(self, fd: int, resolved: Path) -> None:
        try:  # beside the source, so the copy lives on the source's own (disk-backed) storage
            self.file = tempfile.TemporaryFile(dir=resolved.parent, prefix=".numereng-image-")
        except OSError:  # a read-only or foreign directory: the process temp directory (TMPDIR)
            self.file = tempfile.TemporaryFile(prefix=".numereng-image-")
        try:
            self.sha256, self.size = _hash_descriptor(fd, self.file.write)
            self.file.flush()
        except BaseException:
            self.file.close()
            raise

    def read_at(self, size: int, offset: int) -> bytes:
        if self.file.closed:
            raise ValueError("unity_source_image_closed")
        return os.pread(self.file.fileno(), size, offset)

    def close(self) -> None:
        self.file.close()


class PinnedSource:
    """One source file opened once and acquired into a SourceImage; its caller spelling, resolved name and pin-time
    status identify it. `images` (file identity -> image) lets the pins of one request share one image per file, so
    every spelling and role of a file decodes the same bytes; without it the pin owns a private image."""

    def __init__(self, path: Path, images: dict[tuple[int, int], SourceImage] | None = None) -> None:
        self.key = source_key(path)
        self.path = path
        self.image: SourceImage | None = None
        self.owns_image = images is None
        resolved = Path(self.key).resolve()
        self.fd = os.open(self.key, os.O_RDONLY)
        try:
            self.stat = os.fstat(self.fd)
            named = os.stat(resolved)
        except OSError as exc:
            self.close()
            if exc.errno in IDENTITY_ERRNOS:  # opened, then its name stopped resolving while pinning
                raise TrainingDataError(f"unity_source_changed:{path}") from exc
            raise
        if (named.st_dev, named.st_ino) != (self.stat.st_dev, self.stat.st_ino):  # retargeted while pinning
            self.close()
            raise TrainingDataError(f"unity_source_changed:{path}")
        self.resolved = str(resolved)
        file_identity = (self.stat.st_dev, self.stat.st_ino)
        shared = images.get(file_identity) if images is not None else None
        if shared is not None:
            self.image = shared
            return
        image: SourceImage | None = None
        try:
            image = SourceImage(self.fd, resolved)
            coherent = image.size == self.stat.st_size and self.unchanged()  # not observably changed while copied
        except BaseException:
            if image is not None:
                image.close()
            self.close()
            raise
        if not coherent:
            image.close()
            self.close()
            raise TrainingDataError(f"unity_source_changed:{path}")
        self.image = image
        if images is not None:
            images[file_identity] = image

    def unchanged(self) -> bool:
        """The descriptor's file kept its pin-time status and the caller spelling still names that file."""
        try:
            live = os.stat(self.key)
        except OSError as exc:
            if exc.errno in IDENTITY_ERRNOS:
                return False
            raise
        current = os.fstat(self.fd)
        return _identity(current) == _identity(self.stat) and (live.st_dev, live.st_ino) == _identity(current)[:2]

    def intact(self) -> bool:
        """unchanged(), and the live bytes behind the descriptor still hash to the image (the final content check,
        which catches an observable replacement that changed no stat field, such as a write through a mapping)."""
        if not self.unchanged():
            return False
        image = self._image()
        digest, size = _hash_descriptor(self.fd)
        return (digest, size) == (image.sha256, image.size) and self.unchanged()

    def _image(self) -> SourceImage:
        if self.image is None or self.fd < 0:
            raise ValueError(f"unity_source_closed:{self.path}")
        return self.image

    def read_at(self, size: int, offset: int) -> bytes:
        """Bytes of the request's image (never of the live file)."""
        return self._image().read_at(size, offset)

    @property
    def size(self) -> int:
        return self._image().size

    def image_identity(self) -> tuple[str, int]:
        """sha256 and length of the image itself, whatever the live file did since (status is judged by the final
        sweep): the identity of every byte a read of this pin returns."""
        image = self._image()
        return image.sha256, image.size

    def fingerprint(self) -> dict[str, object]:
        """sha256 of exactly the image bytes every read of this request consumes."""
        if not self.unchanged():
            raise TrainingDataError(f"unity_source_changed:{self.path}")
        image = self._image()
        return {"path": self.resolved, "sha256": image.sha256, "bytes": image.size, "mtime_ns": self.stat.st_mtime_ns}

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1
        if self.owns_image and self.image is not None:
            self.image.close()


class NameNotAcquired(Exception):
    """acquire_named refused a file its name's own lookup opened: the descriptor is another or a non-regular file
    (`another`), or the file changed, could not be read or stopped being named while it was acquired (`changed`).
    Never a lookup failure, so a caller can keep an absent name (the lookup's ENOENT) distinct from this."""

    def __init__(self, reason: str, name: str) -> None:
        super().__init__(f"{reason}:{name}")
        self.reason = reason


def acquire_named(name: str, selected: Path, sink: Callable[[bytes], object] | None = None) -> tuple[str, int]:
    """Acquire one file THROUGH its raw configured name, under PinnedSource's acquisition rule but without an image:
    for a reader that needs only the digest, or the bytes it collects from `sink`.

    `name` is looked up by the kernel as spelled (a string with no pathlib normalization, so a trailing `/` or `/.`
    keeps its directory requirement and a regular file spelled that way is ENOTDIR). While the descriptor that lookup
    opened is held it must be the regular file `selected` names (same device and inode); every byte is read from that
    descriptor and hashed exactly as handed to `sink`; and the acquisition is coherent only when every byte of the
    opened size was read, the descriptor's size, mtime and ctime are unchanged, and `name` and `selected` still reach
    that file afterward. Returns (sha256, size) of exactly the bytes read.

    The lookup's own OSError propagates unchanged: its errno is the caller's classification (ENOENT: an absent name).
    Every later refusal is NameNotAcquired. Acquisition is honest, not atomic: a change that leaves no stat trace while
    the bytes are read is named by the digest it produced, as for PinnedSource."""
    fd = os.open(name, os.O_RDONLY | os.O_NONBLOCK)  # a FIFO opens without blocking, then fails as non-regular
    try:
        try:
            held = os.fstat(fd)
            chosen = os.stat(selected)
        except OSError as exc:
            raise NameNotAcquired("changed", name) from exc
        if not stat.S_ISREG(held.st_mode) or (chosen.st_dev, chosen.st_ino) != (held.st_dev, held.st_ino):
            raise NameNotAcquired("another", name)
        try:
            digest, size = _hash_descriptor(fd, sink)
            after = os.fstat(fd)
            named, still = os.stat(name), os.stat(selected)
        except OSError as exc:
            raise NameNotAcquired("changed", name) from exc
        identity = (held.st_dev, held.st_ino)
        if (
            size != held.st_size
            or _identity(after) != _identity(held)
            or (named.st_dev, named.st_ino) != identity
            or (still.st_dev, still.st_ino) != identity
        ):
            raise NameNotAcquired("changed", name)
        return digest, size
    finally:
        os.close(fd)


def reach_held(name: str, held: PinnedSource) -> None:
    """A role served from an image another role (or spelling) of this request already holds must still be named by its
    own configured `name`: the kernel's lookup of that name as spelled must reach, now, the very file the image was
    acquired from with its pin-time status (device, inode, size, mtime_ns, ctime_ns), and the held spelling must still
    name it. Sharing one image per file never lets a spelling the kernel cannot resolve borrow a file other names
    reached. The lookup's own OSError propagates (ENOENT: an absent name); any other file, or a changed one, is
    NameNotAcquired. The bytes stay the image's, verified by the request's final sweep."""
    reached = os.stat(name)
    if not stat.S_ISREG(reached.st_mode) or _identity(reached) != _identity(held.stat):
        raise NameNotAcquired("another", name)
    if not held.unchanged():
        raise NameNotAcquired("changed", name)


def still_held(name: str, held: PinnedSource) -> None:
    """reach_held once more, after the role has read the held image: the name is held for the same lifetime as
    acquire_named holds a live name (reached at the start and still reaching the same, unchanged file at the end of
    the read), so a name lost while its role was served is refused as acquire_named refuses it, and a name restored
    by then is accepted at that boundary. Same errors as reach_held."""
    reach_held(name, held)


class PinnedReader(io.RawIOBase):
    """An independent read position over a pinned source's image (os.pread never moves the image descriptor)."""

    def __init__(self, source: PinnedSource) -> None:
        super().__init__()
        self.source = source
        self.size = source.size
        self.position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        if base + offset < 0:
            raise ValueError("negative seek position")
        self.position = base + offset
        return self.position

    def read(self, size: int = -1) -> bytes:
        wanted = self.size - self.position if size is None or size < 0 else size
        parts, total = [], 0
        while total < wanted:
            chunk = self.source.read_at(wanted - total, self.position + total)
            if not chunk:
                break
            parts.append(chunk)
            total += len(chunk)
        self.position += total
        return b"".join(parts)

    def readall(self) -> bytes:
        return self.read(-1)

    def readinto(self, buffer) -> int:  # noqa: ANN001 - any writable buffer
        data = self.read(len(memoryview(buffer)))
        memoryview(buffer)[: len(data)] = data
        return len(data)


# --------------------------------------------------------------------------- #
# Request scope
# --------------------------------------------------------------------------- #


def first_changed(sources: Sequence[PinnedSource], *, content: bool) -> PinnedSource | None:
    """The first source whose status or name binding changed; with `content`, also the first whose live bytes no
    longer hash to its image (hashed once per image: aliases of one file share it)."""
    hashed: set[int] = set()
    for source in sources:
        if not source.unchanged():
            return source
        if content and id(source.image) not in hashed:
            if not source.intact():
                return source
            hashed.add(id(source.image))
    return None


def close_all(sources: Sequence[PinnedSource], images: Mapping[tuple[int, int], SourceImage]) -> None:
    for source in sources:
        source.close()
    for image in images.values():
        image.close()


class SourceScope:
    """Every source pinned by one request (one image per file), plus the scorer fingerprints its owner verifies
    last."""

    def __init__(self) -> None:
        self.sources: dict[str, PinnedSource] = {}
        self.images: dict[tuple[int, int], SourceImage] = {}
        self.deferred: list[tuple[list[Path], dict[str, dict[str, object]]]] = []

    def pin(self, path: Path) -> PinnedSource:
        key = source_key(path)
        if key not in self.sources:
            self.sources[key] = PinnedSource(path, self.images)
        return self.sources[key]

    def defer(self, path: Path) -> None:
        """Verify (and report) this pinned spelling after every source pinned so far: a caller's name pinned early,
        to decide a selection through it, is reported under the files it reached, as when it was pinned last."""
        key = source_key(path)
        self.sources[key] = self.sources.pop(key)

    def lookup(self, path: Path) -> PinnedSource:
        """The pinned source for this spelling; an unpinned read inside a request fails closed."""
        source = self.sources.get(source_key(path))
        if source is None:
            raise TrainingDataError(f"unity_source_unpinned:{path}")
        return source

    def changed(self) -> PinnedSource | None:
        """A source whose status or name binding changed (no content hashing: the failure path)."""
        return first_changed(list(self.sources.values()), content=False)

    def require_unchanged(self) -> None:
        """The final sweep: every caller path still names its pinned file with its pin-time status, and every file's
        live bytes still hash to the image this request decoded."""
        changed = first_changed(list(self.sources.values()), content=True)
        if changed is not None:
            raise TrainingDataError(f"unity_source_changed:{changed.path}")

    def close(self) -> None:
        close_all(list(self.sources.values()), self.images)


def pin_alias(scope: SourceScope, selected: Path, alias: Path) -> PinnedSource:
    """A caller's logical name of a file this request reads, held with it: `selected` (the file the name reached when
    it was decided: a saved receipt's or record's resolved selection, or the official split a direct benchmark
    argument matched) and `alias` (the name itself) are both pinned and must be one file now
    (`unity_source_changed:<alias>`); the request's final sweep then verifies both, so a persistent retarget of the
    name is refused while a transient one never reaches the image. Returns the pin of `selected`."""
    held = scope.pin(selected)
    named = scope.pin(alias)
    if (named.stat.st_dev, named.stat.st_ino) != (held.stat.st_dev, held.stat.st_ino):
        raise TrainingDataError(f"unity_source_changed:{alias}")
    return held


class _Loan:
    """A request offered to exactly one scorer call made directly by its owner."""

    def __init__(self, scope: SourceScope) -> None:
        self.scope = scope
        self.claimed = False


_SCOPE: ContextVar[SourceScope | None] = ContextVar("unity_source_scope", default=None)
_LOAN: ContextVar[_Loan | None] = ContextVar("unity_source_loan", default=None)


@contextmanager
def request_scope() -> Iterator[SourceScope]:
    """A new request with its own verification boundary (never joins an enclosing one). Closes every descriptor on
    exit and reports a failure raised while one of its sources had changed as that change."""
    scope = SourceScope()
    active, loan = _SCOPE.set(scope), _LOAN.set(None)
    try:
        yield scope
    except Exception as exc:
        changed = scope.changed()
        if changed is None or str(exc).startswith("unity_source_changed:"):
            raise
        raise TrainingDataError(f"unity_source_changed:{changed.path}") from exc
    finally:
        _LOAN.reset(loan)
        _SCOPE.reset(active)
        scope.close()


@contextmanager
def lend(scope: SourceScope) -> Iterator[None]:
    """Offer the owner's active request to the next scorer call it makes itself (claimed at most once)."""
    if _SCOPE.get() is not scope:
        raise ValueError("unity_source_loan_requires_the_active_request")
    token = _LOAN.set(_Loan(scope))
    try:
        yield
    finally:
        _LOAN.reset(token)


@contextmanager
def scorer_scope() -> Iterator[tuple[SourceScope, bool]]:
    """The scorer's request: its owner's explicit loan (owner=False; the lender verifies after its last read) or a new
    request of its own (owner=True; the scorer verifies before it returns)."""
    loan = _LOAN.get()
    if loan is not None and not loan.claimed and loan.scope is _SCOPE.get():
        loan.claimed = True
        token = _LOAN.set(None)  # nothing deeper can claim it
        try:
            yield loan.scope, False
        finally:
            _LOAN.reset(token)
        return
    with request_scope() as scope:
        yield scope, True


@contextmanager
def outside_request() -> Iterator[None]:
    """Run caller code (progress callbacks) outside the request: its reads open live paths and any public call it
    makes opens, verifies and closes its own request."""
    active, loan = _SCOPE.set(None), _LOAN.set(None)
    try:
        yield
    finally:
        _LOAN.reset(loan)
        _SCOPE.reset(active)


def require_frozen(
    identity: dict[str, object],
    frozen: Mapping[str, str],
    path: Path,
    *,
    role: str | None = None,
    inventory: Sequence[FrozenSource] | None = None,
    column: str | None = None,
) -> None:
    """A consumed source must be a file the frozen evaluation names (by the resolved name it was pinned under) with
    exactly the frozen digest. `identity` is the fingerprint of the pinned bytes every read consumed, so a
    replacement before the pin, an A-B-A swap or a same-size/mtime rewrite cannot pass with other bytes. With an
    inventory, the file must also have been frozen in the `role` it is read for (a frozen neutralizer is not a
    frozen benchmark) with that entry's own digest, and, when the freeze recorded the column that role read, `column`
    must be that column (the digest binds the bytes, not which of their columns is scored)."""
    resolved = str(identity["path"])
    expected = frozen.get(resolved)
    if expected is None:
        raise TrainingDataError(f"unity_source_identity_unfrozen:{path}")
    if inventory is not None and role is not None:
        entry = next((entry for entry in inventory if entry.role == role and entry.path == resolved), None)
        if entry is None:
            raise TrainingDataError(f"unity_source_role_unfrozen:{role}:{path}")
        if column is not None and entry.column is not None and entry.column != column:
            raise TrainingDataError(f"unity_source_column_unfrozen:{role}:{column}:{path}")
        if identity["sha256"] != entry.sha256:
            raise TrainingDataError(f"unity_source_identity_mismatch:{path}")
    if identity["sha256"] != expected:
        raise TrainingDataError(f"unity_source_identity_mismatch:{path}")


def pinned_source(path: Path) -> PinnedSource | None:
    """The request's pinned source (failing closed if unpinned), or None outside a request."""
    scope = _SCOPE.get()
    return None if scope is None else scope.lookup(path)


def held_source(path: str | Path) -> PinnedSource | None:
    """The active request's pin of exactly this absolute spelling, or None (outside a request, a relative spelling,
    or a spelling the request never pinned): never fails closed, for a reader that serves an owner's already
    acquired image when there is one and otherwise reads live (the model-baseline loader: the catalog producer pins
    its selection into its request, while training and saved replay read the live file and bind its digest)."""
    scope = _SCOPE.get()
    if scope is None or not Path(path).is_absolute():
        return None
    return scope.sources.get(str(Path(path)))


def parquet_source(path: Path) -> Path | PinnedReader:
    """What a Parquet reader should open: the request's pinned bytes, or the path itself outside a request."""
    pinned = pinned_source(path)
    return path if pinned is None else PinnedReader(pinned)
