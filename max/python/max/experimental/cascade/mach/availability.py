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
"""Reports whether this build can serve on the Mach engine."""

from __future__ import annotations

import functools
import importlib
import importlib.util

# The extension is optional: the open-source build currently leaves it out,
# so it is found by name rather than imported at module load.
_RUNTIME_MODULE = (
    "max.experimental.cascade.rust_runtime.local_rust_runtime_core"
)
_MACH_WORKER = "MachModelWorker"


@functools.cache
def mach_unavailable_reason() -> str | None:
    """Returns why this build cannot serve on Mach, or ``None`` if it can.

    The build can serve on Mach when the cascade Rust runtime extension is
    present and registers the ``MachModelWorker``, which it does only when
    built with the ``mach`` feature. The check imports the extension, which
    loads the engine's native libraries, so the result is cached.

    Returns:
        ``None`` when Mach is available, otherwise a short reason suitable for
        a log line or an error message.

    Raises:
        RuntimeError: If the runtime extension is present but cannot be
            loaded.
    """
    try:
        spec = importlib.util.find_spec(_RUNTIME_MODULE)
    except ModuleNotFoundError:
        spec = None
    if spec is None:
        return "the cascade Rust runtime is not part of this build"
    try:
        runtime = importlib.import_module(_RUNTIME_MODULE)
    except ImportError as e:
        # The runtime ships only in builds that carry Mach, so a load failure
        # is a broken build, not a missing engine.
        raise RuntimeError(
            "The cascade Rust runtime is part of this build but failed to "
            f"load: {e}"
        ) from e
    if _MACH_WORKER not in runtime.registered_workers():
        return "the cascade Rust runtime was built without the mach feature"
    return None
