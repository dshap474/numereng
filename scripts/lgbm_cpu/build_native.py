"""Build an isolated Windows CPU LightGBM with file-backed construction scratch.

USAGE (Linux/WSL with CMake >=3.28 and MinGW POSIX cross compilers):
    python build_native.py --output /path/to/new/build
Never installs into the training environment. Output contains python/ and manifest.json.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path

# --------------------------------------------------------------------------- #
# Frozen upstream and minimal storage-only patch
# --------------------------------------------------------------------------- #
VERSION = "4.6.0"
SOURCE_URL = "https://files.pythonhosted.org/packages/68/0b/a2e9f5c5da7ef047cc60cef37f86185088845e8433e54d2e7ed439cce8a3/lightgbm-4.6.0.tar.gz"
SOURCE_SHA256 = "cb1c59720eb569389c0ba74d14f52351b573af489f230032a1c9f314f8bab7fe"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def patch_source(source, header):
    path = source / "src/io/dense_bin.hpp"
    text = path.read_text()
    load_pointer = "    const VAL_T* mem_data = reinterpret_cast<const VAL_T*>(memory);"
    replacements = {
        "#include <LightGBM/bin.h>": '#include <LightGBM/bin.h>\n#include "mapped_scratch.hpp"',
        "  std::vector<uint8_t> buf_;": "  NumerengScratch buf_;",
        load_pointer: "    buf_.clear();  // Binary loading never pushes odd-row scratch.\n" + load_pointer,
    }
    for before, after in replacements.items():
        assert text.count(before) == 1, f"Upstream patch mismatch: {before}"
        text = text.replace(before, after)
    path.write_text(text)
    shutil.copyfile(header, source / "src/io/mapped_scratch.hpp")


# --------------------------------------------------------------------------- #
# Reproducible cross build; caller supplies resource limits
# --------------------------------------------------------------------------- #
def build(output):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    archive = output / "source.tar.gz"
    urllib.request.urlretrieve(SOURCE_URL, archive)
    assert digest(archive) == SOURCE_SHA256, "Upstream source digest mismatch"
    with tarfile.open(archive) as bundle:
        # The digest above pins the archive; reject traversal on older WSL Python too.
        for item in bundle.getmembers():
            assert not item.issym() and not item.islnk()
            assert (output / item.name).resolve().is_relative_to(output)
        bundle.extractall(output)
    source = output / f"lightgbm-{VERSION}"
    header = Path(__file__).with_name("mapped_scratch.hpp")
    original_dense_digest = digest(source / "src/io/dense_bin.hpp")
    patch_source(source, header)
    command = [
        "cmake",
        "-S",
        str(source),
        "-B",
        str(output / "build"),
        "-DCMAKE_SYSTEM_NAME=Windows",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_C_COMPILER=x86_64-w64-mingw32-gcc-posix",
        "-DCMAKE_CXX_COMPILER=x86_64-w64-mingw32-g++-posix",
        "-DCMAKE_SHARED_LINKER_FLAGS=-static -static-libgcc -static-libstdc++",
        "-DBUILD_CLI=OFF",
        "-DUSE_CUDA=OFF",
        "-DUSE_GPU=OFF",
        "-DUSE_OPENMP=ON",
    ]
    subprocess.run(command, check=True)
    subprocess.run(["cmake", "--build", str(output / "build"), "--parallel", "2"], check=True)
    dll = source / "lib_lightgbm.dll"
    assert dll.is_file()
    package = output / "python/lightgbm"
    shutil.copytree(source / "lightgbm", package)
    (package / "lib").mkdir(exist_ok=True)
    shutil.copyfile(dll, package / "lib/lib_lightgbm.dll")
    manifest = {
        "version": VERSION,
        "source_url": SOURCE_URL,
        "source_sha256": SOURCE_SHA256,
        "original_dense_sha256": original_dense_digest,
        "patched_dense_sha256": digest(source / "src/io/dense_bin.hpp"),
        "scratch_header_sha256": digest(header),
        "builder_sha256": digest(__file__),
        "dll_sha256": digest(dll),
        "cmake_command": command,
        "compiler": subprocess.check_output([command[8].split("=", 1)[1], "--version"], text=True),
        "python_files": {p.relative_to(package.parent).as_posix(): digest(p) for p in package.rglob("*.py")},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"output": str(output), "dll_sha256": manifest["dll_sha256"]}))


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args().output)
