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
"""Stages Ergo's routed-expert combine, without compiling.

The routed experts quantize each slot from its token row and combine in one
kernel, which returns the float32 ``[T, hidden]`` sum. On AMD, the grouped
matmul gathers the token rows before it quantizes them.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
from max.driver import (
    Accelerator,
    set_virtual_device_api,
    set_virtual_device_count,
    set_virtual_device_target_arch,
)

set_virtual_device_api("cuda")
set_virtual_device_target_arch("sm_100a")
set_virtual_device_count(1)

from max import mlir
from max.dtype import DType
from max.pipelines.architectures.ergo_modulev3.layers import moe
from max.tensor import Tensor
from max.tensor.compilation import StagedGraph, stage
from max.tensor.sharding import TensorLayout

TOKENS = 3
# The AMD W4A8 matmul takes a K that is a multiple of 128.
HIDDEN = 128
INTER = 128
LOCAL_EXPERTS = 4
FIRST = 4
"""The first local expert: slots routed below it belong to another device."""
TOP_K = 8
EPS = 1e-5


def _layouts() -> list[TensorLayout]:
    device = Accelerator(0)
    block = moe.MXFP4_BLOCK
    return [
        TensorLayout(DType.bfloat16, [TOKENS, HIDDEN], device),
        TensorLayout(DType.int32, [TOKENS, TOP_K], device),
        TensorLayout(DType.bfloat16, [TOKENS, TOP_K], device),
        TensorLayout(DType.uint8, [LOCAL_EXPERTS, INTER, HIDDEN // 2], device),
        TensorLayout(
            DType.float8_e8m0fnu,
            [LOCAL_EXPERTS, INTER, HIDDEN // block],
            device,
        ),
        TensorLayout(DType.uint8, [LOCAL_EXPERTS, HIDDEN, INTER // 2], device),
        TensorLayout(
            DType.float8_e8m0fnu,
            [LOCAL_EXPERTS, HIDDEN, INTER // block],
            device,
        ),
        TensorLayout(DType.float32, [LOCAL_EXPERTS, HIDDEN], device),
    ]


def _routed(
    x: Tensor,
    ids: Tensor,
    weights: Tensor,
    up: Tensor,
    up_scale: Tensor,
    down: Tensor,
    down_scale: Tensor,
    norm_weight: Tensor,
) -> Tensor:
    return moe._routed(
        x,
        ids,
        weights,
        up,
        up_scale,
        down,
        down_scale,
        norm_weight,
        FIRST,
        EPS,
    )


_CREATE_INDICES = "moe.create.indices"
_ORDER = 0
"""The result of ``moe_create_indices`` that lists the slots by expert."""


@pytest.fixture(scope="module")
def staged() -> StagedGraph[..., Tensor]:
    return stage(_routed)(*_layouts())


@pytest.fixture(scope="module")
def staged_on_amd() -> StagedGraph[..., Tensor]:
    # The module's virtual device is an SM100 GPU, so the kernel wrappers'
    # target queries report an MI355 instead.
    with (
        patch("max.nn._graph_ops.accelerator_api", return_value="hip"),
        patch(
            "max.nn._graph_ops.accelerator_architecture_name",
            return_value="gfx950",
        ),
    ):
        return stage(_routed)(*_layouts())


def _customs(staged: StagedGraph[..., Tensor]) -> list[str]:
    body = staged.graph._mlir_op.regions[0].blocks[0]
    return [
        mlir.StringAttr(op.attributes["symbol"]).value
        for op in body.operations
        if op.name == "mo.custom"
    ]


def test_the_combine_returns_a_float32_token_sum(
    staged: StagedGraph[..., Tensor],
) -> None:
    (out,) = staged.out_layouts
    assert out.dtype == DType.float32
    assert [int(d) for d in out.shape] == [TOKENS, HIDDEN]


def test_the_combine_calls_the_combine_kernel(
    staged: StagedGraph[..., Tensor],
) -> None:
    assert "routed_rows_expert_rms_norm_finalize" in str(staged)


def test_each_slot_is_quantized_from_its_token_row(
    staged: StagedGraph[..., Tensor],
) -> None:
    body = staged.graph._mlir_op.regions[0].blocks[0]
    customs = [
        (mlir.StringAttr(op.attributes["symbol"]).value, op)
        for op in body.operations
        if op.name == "mo.custom"
    ]
    (indices,) = (op for sym, op in customs if _CREATE_INDICES in sym)
    (quantize,) = (
        op for sym, op in customs if sym.endswith(".with_row_indices")
    )
    assert quantize.operands[0] == body.arguments[0]
    assert quantize.operands[-1] == indices.results[_ORDER]
    parameters = mlir.DictAttr(quantize.attributes["parameters"])
    assert mlir.IntegerAttr(parameters["row_index_divisor"]).value == TOP_K
    data, scales = (str(r.type) for r in quantize.results)
    assert f"[{TOKENS * TOP_K}, {HIDDEN}], f8e4m3fn" in data
    assert "f8e8m0fnu" in scales


def test_on_amd_each_slot_gathers_its_token_row(
    staged_on_amd: StagedGraph[..., Tensor],
) -> None:
    body = staged_on_amd.graph._mlir_op.regions[0].blocks[0]
    (gather,) = (op for op in body.operations if op.name == "mo.gather")
    assert gather.operands[0] == body.arguments[0]
    assert f"[{TOKENS * TOP_K}, {HIDDEN}], bf16" in str(gather.results[0].type)
    customs = _customs(staged_on_amd)
    assert not any(sym.endswith(".with_row_indices") for sym in customs)
    assert customs.count("matmul.grouped.block.scaled.amd") == 2
    assert "norm.routed_rows_expert_rms_norm_finalize" in customs
