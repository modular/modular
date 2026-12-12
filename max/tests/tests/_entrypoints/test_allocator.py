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
"""Tests for the jemalloc preload the ``max`` CLI re-executes itself with."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest
from max._entrypoints.allocator import (
    _find_library,
    debug_build_library,
    warn_if_debug_build,
)

_EXECROOT = "/home/user/.cache/bazel/_bazel_user/abc/execroot/_main"


def _maps_line(path: str) -> str:
    return f"7f0000000000-7f0000001000 r-xp 00000000 103:02 123456    {path}\n"


def test_preload_library_interposes_jemalloc() -> None:
    """Checks that the preload library replaces the allocator of a process.

    A build that drops jemalloc from the link line still produces a library,
    and the loader still maps it, so every check short of this one passes
    while the process keeps the system allocator. ``mallctl`` belongs to
    jemalloc alone, so finding it in the global scope of a preloaded process
    proves the interposition took.
    """
    library = _find_library()
    assert library is not None
    result = subprocess.run(
        [sys.executable, "-c", "import ctypes; ctypes.CDLL(None).mallctl"],
        env=dict(os.environ, LD_PRELOAD=str(library)),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"{library} does not interpose jemalloc: {result.stderr}"
    )


@pytest.mark.parametrize(
    "output_dir", ["k8-dbg", "mojo_host_platform-dbg-ST-82e065b31b46"]
)
def test_debug_build_library_finds_a_debug_preload(output_dir: str) -> None:
    debug_path = (
        f"{_EXECROOT}/bazel-out/{output_dir}/bin/AsyncRT/libjemalloc_preload.so"
    )
    maps = [
        _maps_line("/usr/lib/x86_64-linux-gnu/libc.so.6"),
        _maps_line(debug_path),
    ]
    assert debug_build_library(maps) == debug_path


def test_debug_build_library_strips_the_deleted_suffix() -> None:
    debug_path = (
        f"{_EXECROOT}/bazel-out/k8-dbg/bin/AsyncRT/libjemalloc_preload.so"
    )
    assert debug_build_library([_maps_line(f"{debug_path} (deleted)")]) == (
        debug_path
    )


@pytest.mark.parametrize(
    "path",
    [
        f"{_EXECROOT}/bazel-out/k8-opt/bin/AsyncRT/libjemalloc_preload.so",
        f"{_EXECROOT}/bazel-out/k8-opt-ST-9dfe9018e3d4/bin/AsyncRT/libjemalloc_preload.so",
        "/venv/lib/python3.12/site-packages/max/_core/libjemalloc_preload.so",
    ],
)
def test_debug_build_library_ignores_a_non_debug_preload(path: str) -> None:
    assert debug_build_library([_maps_line(path)]) is None


def test_debug_build_library_ignores_other_debug_libraries() -> None:
    other = f"{_EXECROOT}/bazel-out/k8-dbg/bin/max/libother.so"
    assert debug_build_library([_maps_line(other)]) is None


def test_debug_build_library_skips_anonymous_mappings() -> None:
    assert (
        debug_build_library(
            ["7f0000002000-7f0000003000 rw-p 00000000 00:00 0\n"]
        )
        is None
    )


def test_warn_if_debug_build_logs_for_a_debug_preload(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    maps = tmp_path / "maps"
    maps.write_text(
        _maps_line(
            f"{_EXECROOT}/bazel-out/k8-dbg/bin/AsyncRT/libjemalloc_preload.so"
        )
    )
    with caplog.at_level(logging.WARNING, logger="max._entrypoints"):
        warn_if_debug_build(maps)
    assert "Running a debug build" in caplog.text


@pytest.mark.parametrize(
    "contents",
    [
        f"7f0000000000-7f0000001000 r-xp 00000000 103:02 1    {_EXECROOT}/bazel-out/k8-opt/bin/AsyncRT/libjemalloc_preload.so\n",
        None,
    ],
    ids=["optimized", "missing"],
)
def test_warn_if_debug_build_is_silent_otherwise(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, contents: str | None
) -> None:
    maps = tmp_path / "maps"
    if contents is not None:
        maps.write_text(contents)
    with caplog.at_level(logging.WARNING, logger="max._entrypoints"):
        warn_if_debug_build(maps)
    assert caplog.text == ""


def test_warn_if_debug_build_tolerates_undecodable_paths(
    tmp_path: Path,
) -> None:
    maps = tmp_path / "maps"
    maps.write_bytes(
        b"7f0000000000-7f0000001000 r-xp 00000000 103:02 1    /lib/\xff.so\n"
    )
    warn_if_debug_build(maps)
