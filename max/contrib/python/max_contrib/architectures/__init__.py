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

"""Community architectures, one package per model family.

This module imports no family. MAX imports a family only when a request
resolves one of its architectures, and a family whose import fails must not
fail another family's request, so the list is built on access.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from max.pipelines.lib import SupportedArchitecture


def __getattr__(name: str) -> object:
    """Resolves :data:`ARCHITECTURES` on first use."""
    if name == "ARCHITECTURES":
        return _architectures()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _architectures() -> list[SupportedArchitecture]:
    """Imports every community family and returns its declarations."""
    from .gemma3 import gemma3_arch, gemma3_multimodal_arch
    from .qwen3 import qwen3_arch, qwen3_moe_arch

    return [gemma3_arch, gemma3_multimodal_arch, qwen3_arch, qwen3_moe_arch]


__all__ = ["ARCHITECTURES"]
