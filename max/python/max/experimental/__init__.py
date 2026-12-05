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
"""Reports where the removed ``max.experimental`` API moved in MAX 26.8.

``max.experimental`` holds only the ``torch`` and ``cascade`` integrations.
The experimental eager API it used to provide now lives in the top-level
``max`` modules, so importing a removed name raises ``ModuleNotFoundError``
that names the replacement instead of a bare import error. The stub modules
next to this one apply the same error to ``import max.experimental.nn`` and its
siblings.
"""

from __future__ import annotations

from typing import NoReturn

from . import _removed

__all__: list[str] = []


def __getattr__(name: str) -> NoReturn:
    """Raises the error for an experimental symbol removed in MAX 26.8."""
    if name in _removed.REPLACEMENTS or name in _removed.NO_REPLACEMENT:
        _removed.raise_removed(name)
    # Probe-only lookups (hasattr, the import system) must still see a plain
    # missing attribute.
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
