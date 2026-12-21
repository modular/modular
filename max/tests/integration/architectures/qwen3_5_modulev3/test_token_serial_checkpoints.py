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
"""Builds the Qwen3.5 linear layer's checkpoint branch off the chunk path.

Where ``kda_chunk`` does not serve (H100, AMD, SM100 without the
closed-source kernels) a prefill writes its checkpoints through the
token-serial recurrence under an ``F.cond``. This builds that graph, so a
type mismatch between the branches fails here rather than on those GPUs.
"""

from __future__ import annotations

import pytest
from max import functional as F
from max.dtype import DType
from max.graph import BufferType, DeviceRef, TensorType
from max.pipelines.architectures.qwen3_5_modulev3 import state_cache
from max.pipelines.architectures.qwen3_5_modulev3.layers.gated_deltanet import (
    GatedDeltaStateAccess,
    _gated_delta_core,
)
from max.pipelines.architectures.qwen3_5_modulev3.layers.linear import (
    ProjectionTensors,
)
from max.tensor import Tensor, compilation

DEV = DeviceRef.CPU()
NK, NV, D = 1, 2, 128
HIDDEN = 64
KERNEL = 4
SLOTS = 2
LAYERS = 3
ROWS = 8
KEY_DIM = NK * D
VALUE_DIM = NV * D
CONV_DIM = 2 * KEY_DIM + VALUE_DIM
bf16, f32, u32, i32 = DType.bfloat16, DType.float32, DType.uint32, DType.int32


def _layer(
    x: Tensor,
    w_in: Tensor,
    conv_weight: Tensor,
    dt_bias: Tensor,
    a_log: Tensor,
    norm_weight: Tensor,
    w_out: Tensor,
    conv_pool: Tensor,
    conv_rows: Tensor,
    rec_pool: Tensor,
    rec_rows: Tensor,
    offsets: Tensor,
    tokens: Tensor,
    conv_ck_rows: Tensor,
    rec_ck_rows: Tensor,
) -> Tensor:
    state = GatedDeltaStateAccess(
        conv_pool=conv_pool,
        conv_row_id=conv_rows,
        recurrent_pool=rec_pool,
        recurrent_row_id=rec_rows,
        checkpoint_tokens=tokens,
        conv_checkpoint_rows=conv_ck_rows,
        recurrent_checkpoint_rows=rec_ck_rows,
        checkpoint_layer=F.constant([1], i32, device=x.device),
    )
    return _gated_delta_core(
        x,
        [ProjectionTensors(weight=w_in)],
        None,
        conv_weight,
        dt_bias,
        a_log,
        norm_weight,
        ProjectionTensors(weight=w_out),
        state,
        offsets,
        None,
        None,
        None,
        num_key_heads=NK,
        num_value_heads=NV,
        key_head_dim=D,
        value_head_dim=D,
        ssm_dtype=f32,
        norm_eps=1e-6,
        output_gate=F.sigmoid,
    )


def test_off_the_chunk_path_a_prefill_checkpoints_token_serially(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(state_cache, "accelerator_api", lambda: "hip")
    monkeypatch.setattr(state_cache, "has_blackwell_tcgen05", lambda: False)
    staged = compilation.stage(_layer, name="token_serial_checkpoints")(
        TensorType(bf16, ["t", HIDDEN], DEV),
        TensorType(bf16, [CONV_DIM + VALUE_DIM + 2 * NV, HIDDEN], DEV),
        TensorType(bf16, [CONV_DIM, 1, KERNEL], DEV),
        TensorType(f32, [NV], DEV),
        TensorType(f32, [NV], DEV),
        TensorType(bf16, [D], DEV),
        TensorType(bf16, [HIDDEN, VALUE_DIM], DEV),
        BufferType(bf16, [ROWS, CONV_DIM, KERNEL - 1], DEV),
        TensorType(u32, ["b"], DEV),
        BufferType(bf16, [ROWS, NV, D, D], DEV),
        TensorType(u32, ["b"], DEV),
        TensorType(u32, ["b1"], DEV),
        TensorType(i32, ["b", SLOTS], DEV),
        TensorType(u32, [LAYERS, "b", SLOTS], DEV),
        TensorType(u32, [LAYERS, "b", SLOTS], DEV),
    )
    mlir = str(staged)
    # The prefill branch writes checkpoints; the decode branch runs as before.
    assert "gated_delta_conv1d_fwd_checkpoint" in mlir
    assert "gated_delta_recurrence_fwd_checkpoint" in mlir
    assert '"gated_delta_recurrence_fwd"' in mlir
    assert "kda_chunk" not in mlir
