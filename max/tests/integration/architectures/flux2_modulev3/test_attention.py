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
"""CPU tests for the FLUX.2 attention layers."""

from __future__ import annotations

import pytest
from max.pipelines.architectures.flux2_modulev3.layers.attention import (
    Flux2Attention,
)


def test_attention_has_no_bias() -> None:
    # The checkpoints have none, and a row-parallel projection would add
    # its bias once per device.
    with pytest.raises(ValueError, match="has no bias"):
        Flux2Attention(16, bias=True)
    with pytest.raises(ValueError, match="has no bias"):
        Flux2Attention(16, added_kv_proj_dim=16, added_proj_bias=True)
    with pytest.raises(ValueError, match="has no bias"):
        Flux2Attention(16, added_kv_proj_dim=16, out_bias=True)
