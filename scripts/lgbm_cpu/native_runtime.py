"""Select a hash-verified isolated LightGBM build before importing LightGBM.

USAGE: set NUMERENG_LGBM_NATIVE to build_native.py's output; call activate().
Normal runs require validate_native.py evidence tied to this exact native library.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

# --------------------------------------------------------------------------- #
# Runtime identity and validation gate
# --------------------------------------------------------------------------- #


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def activate(*, require_validation=True):
    value = os.environ.get("NUMERENG_LGBM_NATIVE")
    if not value:
        return None
    root = Path(value).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["version"] != "4.6.0":
        raise RuntimeError("Native runtime must be LightGBM 4.6.0")
    dll = root / "python/lightgbm/lib/lib_lightgbm.dll"
    if digest(dll) != manifest["dll_sha256"]:
        raise RuntimeError("Native library digest mismatch")
    for relative, expected in manifest["python_files"].items():
        path = (root / "python" / relative).resolve()
        if not path.is_relative_to(root / "python") or digest(path) != expected:
            raise RuntimeError("Native Python package digest mismatch")
    if require_validation:
        validation = json.loads((root / "validation.json").read_text())
        if not validation["passed"] or validation["manifest_sha256"] != digest(root / "manifest.json"):
            raise RuntimeError("Native runtime has no matching parity evidence")
    if "lightgbm" in sys.modules:
        loaded = Path(sys.modules["lightgbm"].__file__).resolve()
        if not loaded.is_relative_to(root / "python"):
            raise RuntimeError("Stock LightGBM was imported before selecting native runtime")
    else:
        sys.path.insert(0, str(root / "python"))
    return {"manifest_sha256": digest(root / "manifest.json"), "dll_sha256": manifest["dll_sha256"]}


def configure_scratch(work):
    if os.environ.get("NUMERENG_LGBM_NATIVE"):
        scratch = Path(work).resolve() / "native-scratch"
        scratch.mkdir(exist_ok=True)
        os.environ["NUMERENG_LGBM_SCRATCH_DIR"] = str(scratch)
