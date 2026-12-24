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
"""Config for Llama3 models.

The shared Llama3-family config moved to
:mod:`max.pipelines.architectures.llama3_common`; this module keeps the
Llama3 class for the package's own modules and re-exports the shared
helpers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from max.pipelines.modeling.config_enums import SupportedEncoding

from ..llama3_common.model_config import (
    Llama3CommonConfig,
    create_rope_embedding,
)

# Re-exported so existing import paths keep resolving.
__all__ = ["Llama3Config", "create_rope_embedding"]


@dataclass(kw_only=True)
class Llama3Config(Llama3CommonConfig):
    """Model configuration for Llama3 graph construction/execution."""

    DEFAULT_ENCODING: ClassVar[SupportedEncoding] = "q4_k"
    SUPPORTED_ENCODINGS: ClassVar[set[SupportedEncoding]] = {
        "gptq",
        "q4_k",
        "q4_0",
        "q6_k",
        "float32",
        "bfloat16",
        "float8_e4m3fn",
        "float4_e2m1fnx2",
    }
