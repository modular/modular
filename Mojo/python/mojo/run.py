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

import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import Any

from ._package_root import get_package_root


def _python_library() -> str | None:
    """Returns the shared Python library of the running interpreter, or None
    if it has none, such as a statically linked Python."""
    config = sysconfig.get_config_vars()
    version = f"{config.get('py_version_short')}{config.get('ABIFLAGS') or ''}"
    extension = "dylib" if sys.platform == "darwin" else "so"
    names = [
        config.get("LDLIBRARY"),
        config.get("INSTSONAME"),
        f"libpython{version}.{extension}",
    ]
    dirs = [
        config.get("LIBDIR"),
        config.get("LIBPL"),
        # A Python that moved after its build, as uv's do, can still report
        # its build-time LIBDIR.
        str(Path(sys.base_prefix) / "lib"),
        # A macOS framework names its library relative to the frameworks
        # directory.
        config.get("PYTHONFRAMEWORKPREFIX"),
    ]
    for dir in filter(None, dirs):
        for name in filter(None, names):
            library = Path(dir) / name
            if library.suffix != ".a" and library.is_file():
                return str(library.resolve())
    return None


def _sdk_default_env() -> dict[str, str]:
    root = get_package_root()

    # Running in Bazel
    if not root:
        return {}

    bin = root / "bin"
    lib = root / "lib"

    # Special case for wheel entrypoint - in
    # the venv it is actually put in the root `bin`.
    # lib/python3.13/site-packages/max/
    # ->
    # bin/mblack
    extra_env = {}

    # lldb embeds a Python it finds at startup; use this one, so its scripts
    # see the same Python as the Mojo tools.
    if python_library := _python_library():
        extra_env["LLDB_PYTHON_LIBRARY"] = python_library

    maybe_mblack_path = root.parent.parent.parent.parent / "bin/mblack"
    if maybe_mblack_path.exists():
        extra_env["MODULAR_MOJO_MAX_MBLACK_PATH"] = str(maybe_mblack_path)

    return {
        "MODULAR_MAX_PACKAGE_ROOT": str(root),
        "MODULAR_MOJO_MAX_PACKAGE_ROOT": str(root),
        "MODULAR_MOJO_MAX_DRIVER_PATH": str(bin / "mojo"),
        "MODULAR_MOJO_MAX_IMPORT_PATH": str(lib / "mojo"),
    } | extra_env


def _mojo_env() -> dict[str, str]:
    """Returns an environment variable set that uses the Mojo SDK environment
    paths by default, but with overrides from the ambient OS environment."""

    return _sdk_default_env() | dict(os.environ)


def subprocess_run_mojo(  # noqa: ANN201
    mojo_args: list[str],
    **kwargs: Any,
):
    """Launches the bundled `mojo` in a subprocess, configured to use the
    `mojo` assets in the `max` package.

    Arguments:
        mojo_args: Arguments supplied to the `mojo` command.
        kwargs: Additional arguments to pass to `subprocess.run()`
    """

    env = _mojo_env()
    mojo = env.get("MODULAR_MOJO_MAX_DRIVER_PATH") or shutil.which("mojo")
    if not mojo or not os.path.exists(mojo):
        raise RuntimeError("error: Could not find `mojo` executable")

    return subprocess.run(
        # Combine the `mojo` executable path with the provided argument list.
        [mojo] + mojo_args,
        env=env,
        **kwargs,
    )
