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
"""Checkpoint requests the gated-delta and KDA ops refuse at graph build."""

from __future__ import annotations

import pytest
from max.dtype import DType
from max.graph import BufferType, DeviceRef, Graph, TensorType
from max.nn._graph_ops.state_space import (
    gated_delta_conv1d_verify_fwd,
    kda_chunk,
    kda_chunk_rows,
    kimi_delta,
    verify_width_operand,
)
from max.nn._graph_ops.state_space.kimi_delta import KdaGateMode

DEV = DeviceRef.GPU(0)
NK, NV, D = 16, 32, 128
CONV_DIM = 2 * NK * D + NV * D
SLOTS = 2
f32, bf16, u32, i32 = DType.float32, DType.bfloat16, DType.uint32, DType.int32


def _kda_inputs(pool: DType) -> list[TensorType | BufferType]:
    return [
        TensorType(bf16, ["t", NK, D], device=DEV),
        TensorType(bf16, ["t", NK, D], device=DEV),
        TensorType(bf16, ["t", NV, D], device=DEV),
        TensorType(f32, ["t", NV, D], device=DEV),
        TensorType(f32, ["t", NV], device=DEV),
        TensorType(f32, [NV], device=DEV),
        TensorType(f32, [NV, D], device=DEV),
        TensorType(i32, ["b1"], device=DEV),
        BufferType(pool, ["rows", NV, D, D], device=DEV),
        TensorType(i32, ["b"], device=DEV),
        TensorType(i32, ["b", SLOTS], device=DEV),
        TensorType(u32, ["b", SLOTS], device=DEV),
        TensorType(f32, ["t", NV, D], device=DEV),
    ]


@pytest.mark.parametrize(
    ("pool", "gate_mode"),
    [(f32, "original"), (bf16, "safe")],
)
def test_kda_chunk_rows_refuses_checkpoints_off_the_bt16_chain(
    pool: DType, gate_mode: KdaGateMode
) -> None:
    with Graph("rows", input_types=_kda_inputs(pool)) as g:
        q, k, v, a, beta, a_log, dt, cu = (x.tensor for x in g.inputs[:8])
        state_pool = g.inputs[8].buffer
        si, tokens, rows, passthrough = (x.tensor for x in g.inputs[9:])
        with pytest.raises(ValueError, match="bt16 chain"):
            kda_chunk_rows(
                q,
                k,
                v,
                a,
                beta,
                a_log,
                dt,
                cu,
                state_pool,
                si,
                passthrough,
                verify_width_operand(3),
                output_dtype=f32,
                gate_mode=gate_mode,
                beta_mode="probability",
                checkpoint_tokens=tokens,
                checkpoint_rows=rows,
            )


def test_kda_chunk_refuses_bt16_checkpoints_off_sm100(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(kimi_delta, "accelerator_api", lambda: "cuda")
    monkeypatch.setattr(kimi_delta, "has_blackwell_tcgen05", lambda: False)
    with Graph("chunk", input_types=_kda_inputs(bf16)) as g:
        q, k, v, a, beta, a_log, dt, cu = (x.tensor for x in g.inputs[:8])
        state_pool = g.inputs[8].buffer
        si, tokens, rows = (x.tensor for x in g.inputs[9:12])
        with pytest.raises(ValueError, match="only on SM100"):
            kda_chunk(
                q,
                k,
                v,
                a,
                beta,
                a_log,
                dt,
                cu,
                state_pool,
                si,
                output_dtype=f32,
                use_computebound=True,
                beta_mode="probability",
                checkpoint_tokens=tokens,
                checkpoint_rows=rows,
            )


def test_the_verify_conv_rollback_takes_no_checkpoints() -> None:
    with Graph(
        "conv",
        input_types=[
            TensorType(bf16, ["t", CONV_DIM], device=DEV),
            TensorType(bf16, [CONV_DIM, 4], device=DEV),
            BufferType(bf16, ["rows", CONV_DIM, 3], device=DEV),
            TensorType(u32, ["b"], device=DEV),
            TensorType(u32, ["b1"], device=DEV),
            TensorType(i32, ["b", SLOTS], device=DEV),
            TensorType(u32, ["b", SLOTS], device=DEV),
        ],
    ) as g:
        x, w = g.inputs[0].tensor, g.inputs[1].tensor
        pool = g.inputs[2].buffer
        slots, offsets, tokens, rows = (x.tensor for x in g.inputs[3:])
        with pytest.raises(ValueError, match="only the forward launch"):
            gated_delta_conv1d_verify_fwd(
                x,
                w,
                pool,
                slots,
                offsets,
                verify_width_operand(3),
                rollback=True,
                checkpoint_tokens=tokens,
                checkpoint_rows=rows,
            )
