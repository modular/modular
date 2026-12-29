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
"""Tests the FLUX.2 First-Block Cache denoise graph on a tiny transformer.

The graph is traced on the CPU without compiling it, so the test checks its
structure rather than its numbers. FLUX.2-Klein has no First-Block Cache.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef
from max.pipelines.architectures.flux2_modulev3.components import (
    DenoiseComputeFirstBlockCacheModule,
)
from max.pipelines.architectures.flux2_modulev3.flux2_klein_executor import (
    Flux2KleinExecutor,
)
from max.pipelines.architectures.flux2_modulev3.model_config import Flux2Config
from max.pipelines.architectures.flux2_modulev3.transformer import (
    Flux2Transformer2DModel,
)
from max.pipelines.lib import PipelineRuntimeConfig
from max.tensor import default_device, default_dtype

_DTYPE = DType.bfloat16


def test_remaining_blocks_run_behind_one_conditional() -> None:
    config = Flux2Config(
        in_channels=8,
        num_layers=2,
        num_single_layers=1,
        attention_head_dim=8,
        num_attention_heads=4,
        joint_attention_dim=16,
        timestep_guidance_channels=16,
        axes_dims_rope=(2, 2, 2, 2),
        dtype=_DTYPE,
        devices=[DeviceRef.CPU()],
    )
    with F.lazy(), default_dtype(_DTYPE), default_device(CPU()):
        module = DenoiseComputeFirstBlockCacheModule(
            Flux2Transformer2DModel(config), _DTYPE, DeviceRef.CPU()
        )
    mlir = str(module.trace(*module.input_types()))
    assert mlir.count("mo.if") == 1


def test_klein_refuses_first_block_caching() -> None:
    runtime = PipelineRuntimeConfig()
    cache = runtime.denoising_cache.model_copy(
        update={"first_block_caching": True}
    )
    runtime = runtime.model_copy(update={"denoising_cache": cache})

    with pytest.raises(ValueError, match="first-block caching"):
        Flux2KleinExecutor(MagicMock(), MagicMock(), runtime)
