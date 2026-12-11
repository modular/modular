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
"""The per-row MiMo DFlash export's staging signature and compile, on a GPU."""

from __future__ import annotations

from collections.abc import Mapping

import pytest
from max.driver import Accelerator
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Dim
from max.graph.weights import WeightData
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    _SpecDecodeModule,
)
from max.pipelines.speculative import SpeculativeConfig
from max.tensor.compilation import CompiledCallable
from mimo_dflash_v3_fixtures import (
    DRAFTS,
    build_module,
    build_parts,
    fused_weights,
    graph_name,
)


def _speculative() -> SpeculativeConfig:
    """The on-arm export's config: per-row verify at the widths 3,5,7."""
    return SpeculativeConfig(
        speculative_method="dflash",
        num_speculative_tokens="3,5,7",
        per_row_verify=True,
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
def per_row_gpu_module() -> tuple[
    Accelerator, _SpecDecodeModule, dict[str, WeightData]
]:
    # The fixture's mesh follows the config's device refs, so a GPU ref
    # traces the module on the accelerator the compile below runs on.
    config, draft, kv_tree = build_parts([DeviceRef.GPU()])
    module = build_module(
        config,
        draft,
        kv_tree,
        structured_output=False,
        speculative=_speculative(),
    )
    return Accelerator(), module, fused_weights(config, draft)


def test_a_per_row_export_compiles_on_gpu(
    per_row_gpu_module: tuple[
        Accelerator, _SpecDecodeModule, dict[str, WeightData]
    ],
) -> None:
    """The on-arm signature compiles: per-row verify at the adaptive widths.

    The per-row prefix gather reads the merged window's extent before the
    merge that defines it, so the graph schedules only when an input pins
    the merged rows. The W4A8 and paged-attention kernels are GPU-only, so
    the compile is the step the CPU coverage cannot make.
    """
    device, module, weights = per_row_gpu_module
    call = module.driver_call()
    run = module.compile(
        *call.arguments,
        weights=weights,
        name=graph_name(),
        session=InferenceSession(devices=[device]),
    )
    batch = Dim("batch_size")
    assert _outputs(run) == {
        "spec.num_accepted": (DType.int64, (batch,)),
        "spec.next_tokens": (DType.int64, (batch,)),
        "spec.next_draft_tokens": (DType.int64, (batch, Dim(DRAFTS))),
        "spec.next_draft_scores": (DType.float32, (batch, Dim(DRAFTS))),
        "spec.verify_lengths": (DType.int32, (batch,)),
    }
