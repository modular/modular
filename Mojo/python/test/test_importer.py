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

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import patch

from unittest.mock import MagicMock

from mojo.importer import (
    _calculate_mojo_source_hash,
    _mojo_version,
    _resolve_cache_dir,
)

_CACHE_FILENAME = "__init__.hash-0123456789abcdef.so"


def test_in_tree_cache_dir_is_default_when_writable() -> None:
    """A writable source tree uses the co-located `__mojocache__` directory."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        mojo_dir = Path(tmp_dir)

        result = _resolve_cache_dir(
            "pkg.mod", mojo_dir, cache_filename=_CACHE_FILENAME
        )

    assert result == mojo_dir / "__mojocache__"


def test_read_only_tree_redirects_to_modular_cache_root() -> None:
    """A read-only source tree falls back to the Modular cache folder.

    The fallback location is whatever the Modular configuration resolves to
    (the `cache_dir` key in `modular.cfg` or the `MODULAR_CACHE_DIR`
    environment variable), namespaced by the fully-qualified module name.
    """
    with (
        tempfile.TemporaryDirectory() as tmp_dir,
        tempfile.TemporaryDirectory() as cache_root,
        patch("mojo.importer._cache_dir_is_writable", return_value=False),
        patch(
            "mojo.importer._modular_cache_root",
            return_value=Path(cache_root),
        ),
    ):
        result = _resolve_cache_dir(
            "max._kv_cache_ops",
            Path(tmp_dir),
            cache_filename=_CACHE_FILENAME,
        )

    assert (
        result
        == Path(cache_root) / "python_extensions" / "max" / "_kv_cache_ops"
    )


def test_prebuilt_artifact_in_read_only_tree_is_used() -> None:
    """A prebuilt `.so` in a read-only tree is reused, not redirected.

    This protects installations that ship precompiled artifacts inside a
    read-only `site-packages`: we must not recompile into the cache folder
    when a valid in-tree artifact already exists.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        mojo_dir = Path(tmp_dir)
        in_tree_cache = mojo_dir / "__mojocache__"
        in_tree_cache.mkdir()
        (in_tree_cache / _CACHE_FILENAME).touch()

        with (
            patch("mojo.importer._cache_dir_is_writable", return_value=False),
            patch(
                "mojo.importer._modular_cache_root",
                return_value=Path("/should/not/be/used"),
            ),
        ):
            result = _resolve_cache_dir(
                "pkg.mod", mojo_dir, cache_filename=_CACHE_FILENAME
            )

    assert result == in_tree_cache


def test_read_only_tree_without_cache_root_falls_back_in_tree() -> None:
    """If the Modular cache folder can't be resolved, keep the in-tree path.

    Returning the in-tree directory preserves the original read-only error
    rather than masking it with an unrelated failure.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        mojo_dir = Path(tmp_dir)

        with (
            patch("mojo.importer._cache_dir_is_writable", return_value=False),
            patch("mojo.importer._modular_cache_root", return_value=None),
        ):
            result = _resolve_cache_dir(
                "pkg.mod", mojo_dir, cache_filename=_CACHE_FILENAME
            )

    assert result == mojo_dir / "__mojocache__"


def test_source_hash_changes_with_mojo_version() -> None:
    """Different Mojo versions must produce distinct cache keys."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        mojo_dir = Path(tmp_dir)
        (mojo_dir / "mod.mojo").write_text("fn foo(): pass\n")

        with (
            patch("mojo.importer.get_package_root", return_value=None),
            patch(
                "mojo.importer._build_target_key",
                return_value="linux-x86_64-.cpython-312-x86_64-linux-gnu.so",
            ),
            patch(
                "mojo.importer._mojo_version",
                return_value="mojo 26.1.0 (aaaaaaaa)",
            ),
        ):
            hash_v1 = _calculate_mojo_source_hash(mojo_dir)

        with (
            patch("mojo.importer.get_package_root", return_value=None),
            patch(
                "mojo.importer._build_target_key",
                return_value="linux-x86_64-.cpython-312-x86_64-linux-gnu.so",
            ),
            patch(
                "mojo.importer._mojo_version",
                return_value="mojo 26.2.0 (bbbbbbbb)",
            ),
        ):
            hash_v2 = _calculate_mojo_source_hash(mojo_dir)

    assert len(hash_v1) == 16
    assert len(hash_v2) == 16
    assert hash_v1 != hash_v2


def test_source_hash_changes_with_build_target() -> None:
    """Different OS/arch/Python ABI targets must produce distinct cache keys."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        mojo_dir = Path(tmp_dir)
        (mojo_dir / "mod.mojo").write_text("fn foo(): pass\n")

        with (
            patch("mojo.importer.get_package_root", return_value=None),
            patch(
                "mojo.importer._mojo_version",
                return_value="mojo 26.1.0 (aaaaaaaa)",
            ),
            patch(
                "mojo.importer._build_target_key",
                return_value="linux-x86_64-.cpython-312-x86_64-linux-gnu.so",
            ),
        ):
            hash_linux = _calculate_mojo_source_hash(mojo_dir)

        with (
            patch("mojo.importer.get_package_root", return_value=None),
            patch(
                "mojo.importer._mojo_version",
                return_value="mojo 26.1.0 (aaaaaaaa)",
            ),
            patch(
                "mojo.importer._build_target_key",
                return_value="darwin-arm64-.cpython-312-darwin.so",
            ),
        ):
            hash_macos = _calculate_mojo_source_hash(mojo_dir)

    assert hash_linux != hash_macos


def test_source_hash_is_deterministic() -> None:
    """Identical sources, target, and Mojo version yield the same cache key."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        mojo_dir = Path(tmp_dir)
        (mojo_dir / "mod.mojo").write_text("fn foo(): pass\n")

        with (
            patch("mojo.importer.get_package_root", return_value=None),
            patch(
                "mojo.importer._build_target_key",
                return_value="darwin-arm64-.cpython-312-darwin.so",
            ),
            patch(
                "mojo.importer._mojo_version",
                return_value="mojo 26.1.0 (aaaaaaaa)",
            ),
        ):
            first = _calculate_mojo_source_hash(mojo_dir)
            second = _calculate_mojo_source_hash(mojo_dir)

    assert first == second


def test_mojo_version_handles_subprocess_failures() -> None:
    """`_mojo_version` returns stripped stdout or None on failure."""
    _mojo_version.cache_clear()
    try:
        completed = MagicMock(stdout=b"mojo 26.2.0 (12345678)\n")
        with patch("mojo.importer.subprocess_run_mojo", return_value=completed):
            assert _mojo_version() == "mojo 26.2.0 (12345678)"

        _mojo_version.cache_clear()
        with patch(
            "mojo.importer.subprocess_run_mojo",
            side_effect=RuntimeError("mojo not found"),
        ):
            assert _mojo_version() is None
    finally:
        _mojo_version.cache_clear()
