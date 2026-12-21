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
"""A verify writes no in-forward checkpoints, so the Kimi K3 KDA layer
refuses them under a verify binding. The refusal comes before any op runs,
so the test needs no GPU."""

from __future__ import annotations

import pytest
from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType
from max.pipelines.architectures.kimi_k3_modulev3.layers.kda_attention import (
    KdaLayerCheckpoints,
    KdaVerifyBinding,
    KimiK3KDAAttention,
)
from max.tensor import Tensor, default_device

HIDDEN = 64


def test_a_verify_takes_no_checkpoints() -> None:
    with Graph(
        "verify_width",
        input_types=[TensorType(DType.int32, [2], DeviceRef.CPU())],
    ) as graph:
        verify_width = graph.inputs[0].tensor
    with default_device(CPU()):
        layer = KimiK3KDAAttention(
            hidden_size=HIDDEN,
            num_heads=2,
            head_dim=32,
            conv_kernel_size=4,
            gate_lower_bound=-5.0,
        )
        layer.verify_binding = KdaVerifyBinding(
            verify_width=verify_width,
            ring_pool=Tensor.zeros([1, 1, 1, 1], dtype=DType.float32),
            ring_row_id=Tensor.zeros([1], dtype=DType.uint32),
            captures=[],
        )
        rows = Tensor.zeros([1, 1, 1], dtype=DType.uint32)
        with pytest.raises(ValueError, match="verify ops write no"):
            layer(
                Tensor.zeros([4, HIDDEN], dtype=DType.float32),
                Tensor.zeros([1, 1, 1], dtype=DType.float32),
                Tensor.zeros([1], dtype=DType.uint32),
                Tensor.zeros([1, 1, 1, 1], dtype=DType.float32),
                Tensor.zeros([1], dtype=DType.uint32),
                Tensor.zeros([2], dtype=DType.uint32),
                checkpoints=KdaLayerCheckpoints(
                    tokens=Tensor.zeros([1, 1], dtype=DType.int32),
                    conv_rows=rows,
                    recurrent_rows=rows,
                    layer=0,
                ),
            )
