# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Loads the cascade Rust runtime from a wheel-shaped tree.

The wheel installs the runtime extension in
``site-packages/max/experimental/cascade/rust_runtime/`` and libmax and the
Mach shims in ``site-packages/modular/lib/``. These tests check that the
extension finds those libraries through that relative layout alone, and never
through a runfiles tree or an rpath that only a Bazel build has.
"""

from __future__ import annotations

import importlib.util
import json
import mmap
import os
import shutil
import struct
import subprocess
import sys
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from python.runfiles import runfiles

_RUNTIME_MODULE = (
    "max.experimental.cascade.rust_runtime.local_rust_runtime_core"
)
_PACKAGE_DIR = Path("max/experimental/cascade/rust_runtime")
_LIB_DIR = Path("modular/lib")
_WHEEL_RPATH = "$ORIGIN/../../../../modular/lib"
_ORIGIN_TOKENS = ("${ORIGIN}", "$ORIGIN")

# The shared libraries the runtime links when it carries the Mach engine. The
# Bazel build links the xgrammar shim statically, so it is not one of them.
_REQUIRED_LIBS = (
    "libmax.so",
    "libmax_sys_internal_shim.so",
)

_PT_LOAD = 1
_PT_DYNAMIC = 2
_DT_NULL = 0
_DT_NEEDED = 1
_DT_STRTAB = 5
_DT_RPATH = 15
_DT_RUNPATH = 29

# Runs in a fresh interpreter, so nothing the test process loaded from the
# runfiles can satisfy a dependency. RTLD_LAZY because the extension leaves the
# Python C API undefined (-z,undefs) and the interpreter provides it.
_LOAD_AND_LIST_MAPPINGS = """
import ctypes, json, os, sys
ctypes.CDLL(sys.argv[1], mode=os.RTLD_LAZY | os.RTLD_GLOBAL)
with open("/proc/self/maps") as maps:
    fields = (line.split(maxsplit=5) for line in maps)
    paths = {f[5].strip() for f in fields if len(f) == 6}
print(json.dumps(sorted(p for p in paths if p.startswith("/"))))
"""


@dataclass(frozen=True)
class _DynamicSection:
    needed: tuple[str, ...]
    search_path: tuple[str, ...]


def _read_dynamic(path: Path) -> _DynamicSection:
    """Returns the ``DT_NEEDED`` names and the rpath entries of an ELF file.

    Reads the program headers rather than the section headers, so it also works
    on stripped files. Handles 64-bit little-endian ELF only, which covers
    x86_64 and aarch64.
    """
    with (
        path.open("rb") as f,
        mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data,
    ):
        if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
            raise ValueError(f"{path} is not a 64-bit little-endian ELF file")
        (phoff,) = struct.unpack_from("<Q", data, 0x20)
        phentsize, phnum = struct.unpack_from("<HH", data, 0x36)
        loads: list[tuple[int, int, int]] = []
        dynamic: tuple[int, int] | None = None
        for i in range(phnum):
            p_type, _, offset, vaddr, _, filesz, _, _ = struct.unpack_from(
                "<IIQQQQQQ", data, phoff + i * phentsize
            )
            if p_type == _PT_LOAD:
                loads.append((vaddr, offset, filesz))
            elif p_type == _PT_DYNAMIC:
                dynamic = (offset, filesz)
        if dynamic is None:
            raise ValueError(f"{path} has no dynamic section")

        entries: list[tuple[int, int]] = []
        start, size = dynamic
        for pos in range(start, start + size, 16):
            tag, value = struct.unpack_from("<qQ", data, pos)
            if tag == _DT_NULL:
                break
            entries.append((tag, value))

        # DT_STRTAB holds a virtual address; the PT_LOAD segment that maps it
        # gives its file offset.
        strtab_vaddr = next(v for t, v in entries if t == _DT_STRTAB)
        strtab = next(
            offset + strtab_vaddr - vaddr
            for vaddr, offset, filesz in loads
            if vaddr <= strtab_vaddr < vaddr + filesz
        )

        def string(index: int) -> str:
            begin = strtab + index
            return data[begin : data.find(b"\0", begin)].decode()

        return _DynamicSection(
            needed=tuple(string(v) for t, v in entries if t == _DT_NEEDED),
            search_path=tuple(
                entry
                for t, v in entries
                if t in (_DT_RPATH, _DT_RUNPATH)
                for entry in string(v).split(":")
            ),
        )


def _expand_origin(entry: str, origin: Path) -> Path | None:
    for token in _ORIGIN_TOKENS:
        if entry.startswith(token):
            return Path(str(origin) + entry[len(token) :])
    return None


def _find_needed(
    name: str, owner: Path, search_path: Iterable[str]
) -> Path | None:
    # The runfiles entry and the file it links to can sit at different depths,
    # and the build computed its rpaths for one of them.
    for origin in dict.fromkeys((owner.parent, owner.resolve().parent)):
        for entry in search_path:
            directory = _expand_origin(entry, origin)
            if directory is not None and (directory / name).is_file():
                return directory / name
    return None


def _built_closure(
    roots: Iterable[Path], seeds: Iterable[Path]
) -> dict[str, Path]:
    """Returns the build's libraries that the roots and seeds load, by name.

    The seeds are part of the result; the roots are not. A name that no
    ``$ORIGIN`` rpath reaches is a system library (libc, libstdc++), which the
    wheel does not ship either.
    """
    found = {seed.name: seed for seed in seeds}
    queue = deque([*roots, *found.values()])
    while queue:
        library = queue.popleft()
        dynamic = _read_dynamic(library)
        for name in dynamic.needed:
            if name in found:
                continue
            path = _find_needed(name, library, dynamic.search_path)
            if path is not None:
                found[name] = path
                queue.append(path)
    return found


def _rlocations(env_var: str) -> list[Path]:
    resolver = runfiles.Create()
    assert resolver is not None, "runfiles unavailable"
    paths = []
    for rlocation in os.environ[env_var].split():
        resolved = resolver.Rlocation(rlocation)
        assert resolved is not None, f"{rlocation} is not in the runfiles"
        paths.append(Path(resolved))
    assert paths, f"{env_var} names no files"
    return paths


def _runtime_extension() -> Path:
    spec = importlib.util.find_spec(_RUNTIME_MODULE)
    assert spec is not None and spec.origin is not None
    return Path(spec.origin)


def _place(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    # A hard link spares copying libLLVM and its peers and, unlike a symlink,
    # keeps /proc/self/maps naming the wheel path.
    try:
        os.link(source.resolve(), destination)
    except OSError:
        shutil.copyfile(source, destination)


def test_rpath_is_wheel_relative() -> None:
    search_path = _read_dynamic(_runtime_extension()).search_path
    assert _WHEEL_RPATH in search_path
    # The build also adds $ORIGIN-relative entries into its _solib tree. Those
    # name directories a wheel does not have, so they are harmless; an entry
    # not anchored at $ORIGIN would resolve against the build machine or the
    # working directory.
    offending = [
        entry
        for entry in search_path
        if not entry.startswith(_ORIGIN_TOKENS) or "bazel-" in entry
    ]
    assert not offending, f"rpath entries outside the wheel: {offending}"


def test_runtime_loads_from_wheel_layout(tmp_path: Path) -> None:
    site_packages = tmp_path / "site-packages"
    site_packages.mkdir()
    # /proc/self/maps reports canonical paths.
    site_packages = site_packages.resolve()
    lib_dir = site_packages / _LIB_DIR

    runtime = _runtime_extension()
    wheel_runtime = site_packages / _PACKAGE_DIR / runtime.name
    _place(runtime, wheel_runtime)

    # The wheel ships libmax's own dependencies (libMLIR, libnixl and so on)
    # flat in modular/lib too, so mirror the whole closure the build links.
    # A seed is in the bundled closure whatever the runtime links, so check
    # the runtime's own closure for the libraries it must link.
    linked = set(_read_dynamic(runtime).needed)
    linked |= _built_closure(roots=[runtime], seeds=[]).keys()
    missing = set(_REQUIRED_LIBS) - linked
    assert not missing, f"the runtime does not link {sorted(missing)}"
    bundled = _built_closure(
        roots=[runtime], seeds=_rlocations("NATIVE_LIB_RLOCATIONS")
    )
    for name, path in bundled.items():
        _place(path, lib_dir / name)

    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            _LOAD_AND_LIST_MAPPINGS,
            str(wheel_runtime),
        ],
        env={},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    mapped = [Path(p) for p in json.loads(result.stdout)]

    for name in _REQUIRED_LIBS:
        assert lib_dir / name in mapped, f"{name} was not loaded from the wheel"
    from_build = [
        p
        for p in mapped
        if (p.name in bundled and p.parent != lib_dir)
        or any(part.startswith("_solib_") for part in p.parts)
    ]
    assert not from_build, f"loaded from outside the wheel: {from_build}"


def test_sources_name_no_build_tree() -> None:
    offending = [
        f"{source}: {marker}"
        for source in _rlocations("RUNTIME_SRC_RLOCATIONS")
        for marker in ("runfiles", "bazel-bin")
        if marker in source.read_text()
    ]
    assert not offending, f"runtime sources name the build tree: {offending}"
