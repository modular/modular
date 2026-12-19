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
"""Kimi K3's fused q/k/v short convolution (ModuleV3).

``kimi_short_conv_qkv`` fuses three depthwise causal convs (one each on
q, k, v, no bias) into one call over the concatenated ``[q ; k ; v]``
channels, reusing MAX's shared ``gated_delta_conv1d_fwd`` kernel (also used
by Qwen3.5) rather than adding a new one. Bridges ``Tensor`` to the kernel's ``TensorValue``/``BufferValue``
interface the same way ``nemotron_h_modulev3/layers/mamba2.py`` bridges its
own conv/SSM pools.

With in-forward checkpoint operands the call runs
``gated_delta_conv1d_fwd_checkpoint``, which also writes each requested
window into its checkpoint row of the pool, reading the leaf's whole
checkpoint table at the layer's row.

The conv's fp32 output is returned without the per-channel ``silu`` and
cast: applied per q/k/v slice in the caller they fuse with the slice
itself into one elementwise launch, while applied here over the whole
output they would be a launch of their own.
"""

from __future__ import annotations

from max import functional as F
from max.dtype import DType
from max.graph import BufferValue, DeviceRef, TensorValue, ops
from max.nn._graph_ops.state_space import gated_delta_conv1d_fwd
from max.tensor import Tensor


def _kimi_short_conv_qkv(
    x_qkv_ragged: Tensor,
    conv_weight: Tensor,
    conv_pool: Tensor,
    conv_row_id: Tensor,
    input_row_offsets: Tensor,
    checkpoint_tokens: Tensor | None = None,
    checkpoint_rows: Tensor | None = None,
    checkpoint_layer: int | None = None,
) -> TensorValue:
    # The shared kernel binds one `work_dtype` across its input, weight and
    # output, and its MAX wrapper declares that output fp32 unconditionally
    # -- so the working dtype is fp32 whatever the model runs at; the pool
    # alone is free to stay narrower. With checkpoints, each requested window
    # lands in its row in the pool's dtype, as the final window does; the
    # fp32 inputs are bf16 values widened, so the bf16 pool holds them
    # exactly.
    return gated_delta_conv1d_fwd(
        qkv_input_ragged=ops.cast(TensorValue(x_qkv_ragged), DType.float32),
        conv_weight=ops.cast(TensorValue(conv_weight), DType.float32),
        conv_state=BufferValue(conv_pool),
        slot_idx=TensorValue(conv_row_id),
        input_row_offsets=TensorValue(input_row_offsets),
        checkpoint_tokens=None
        if checkpoint_tokens is None
        else TensorValue(checkpoint_tokens),
        checkpoint_rows=None
        if checkpoint_rows is None
        else TensorValue(checkpoint_rows),
        checkpoint_layer=None
        if checkpoint_layer is None
        else ops.constant(checkpoint_layer, DType.uint32, DeviceRef.CPU()),
    )


kimi_short_conv_qkv = F.functional(_kimi_short_conv_qkv)
