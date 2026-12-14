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
"""The per-row DFlash2 export's staging signature and compile, on a GPU."""

from __future__ import annotations

from collections.abc import Mapping
from unittest.mock import patch

import block_pair_fixtures
import pytest
from beam_dflash2_fixtures import fake_weights
from block_pair_fixtures import (
    BlockPair,
    pipeline_config,
    tiny_dflash2_checkpoint,
)
from max.driver import Accelerator, DeviceSpec
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import Dim
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    _SpecDecodeModule,
)
from max.pipelines.speculative import SpeculativeConfig
from max.tensor.compilation import CompiledCallable


def _pair() -> BlockPair:
    return BlockPair(
        pipeline_config(
            "DFlash2DraftModel",
            tiny_dflash2_checkpoint(),
            SpeculativeConfig(
                speculative_method="dflash2",
                num_speculative_tokens="1,2,3",
                per_row_verify=True,
                adaptive_speculative_min_batch_size=12,
            ),
        )
    )


def _outputs(
    graph: CompiledCallable[..., Mapping[str, object]],
) -> dict[str, tuple[DType, tuple[Dim, ...]]]:
    return {
        name: (layout.dtype, tuple(layout.shape))
        for name, layout in zip(
            graph.out_tree.leaf_paths, graph.out_layouts, strict=True
        )
    }


@pytest.fixture
def per_row_gpu_pair() -> tuple[Accelerator, BlockPair, _SpecDecodeModule]:
    device = Accelerator()
    pair = _pair()
    pair.config.model.device_specs[:] = [DeviceSpec.accelerator()]
    # The shared staging fixture normally constructs its mesh on the CPU.
    with patch.object(block_pair_fixtures, "CPU", return_value=device):
        module = pair.build_module()
    return device, pair, module


def test_a_per_row_and_ladder_export_compiles_on_gpu(
    per_row_gpu_pair: tuple[Accelerator, BlockPair, _SpecDecodeModule],
) -> None:
    """The on-arm signature compiles: per-row verify plus the ladder.

    The per-row prefix gather reads the merged window's extent before
    the merge that defines it, so the graph schedules only when an
    input pins the merged rows. The gated-delta kernels are GPU-only,
    so the compile is the step the CPU coverage cannot make.
    """
    device, pair, module = per_row_gpu_pair
    call = module.driver_call()
    run = module.compile(
        *call.arguments,
        weights=fake_weights(module),
        name=pair.graph_name(),
        session=InferenceSession(devices=[device]),
    )
    batch = Dim("batch_size")
    assert _outputs(run) == {
        "spec.num_accepted": (DType.int64, (batch,)),
        "spec.next_tokens": (DType.int64, (batch,)),
        "spec.next_draft_tokens": (DType.int64, (batch, Dim(3))),
        "spec.next_draft_scores": (DType.float32, (batch, Dim(3))),
        "spec.verify_lengths": (DType.int32, (batch,)),
    }
