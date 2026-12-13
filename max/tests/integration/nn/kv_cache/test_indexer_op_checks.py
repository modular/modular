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
"""The fused indexer query and key op refuses a bad call without staging ops.

A rejected call must leave the caller's graph as it found it, so a caller that
catches the error does not keep a stray ``freqs_cis`` transfer.
"""

from __future__ import annotations

import pytest
from max import tree
from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType
from max.nn import _graph_ops as kernels
from max.nn.kv_cache import MHAKVCacheParams

ROPE_DIM = 64


def _graph(params: MHAKVCacheParams) -> Graph:
    """A graph with the op's operands, then ``params``' cache inputs.

    ``freqs_cis`` is on the CPU, so a call that gets past the query checks
    stages a transfer to the device of ``q``.
    """
    gpu = DeviceRef.GPU()
    return Graph(
        "indexer_op_checks",
        input_types=[
            TensorType(DType.bfloat16, ["rows", 4, 128], gpu),  # q
            TensorType(DType.uint32, ["rows"], gpu),  # positions
            TensorType(DType.bfloat16, [4], gpu),  # ssmax_s
            TensorType(DType.bfloat16, [4], gpu),  # ssmax_b
            TensorType(DType.bfloat16, ["rows", 128], gpu),  # keys
            TensorType(DType.bfloat16, [128], gpu),  # k_norm_weight
            TensorType(DType.bfloat16, [128], gpu),  # k_norm_bias
            TensorType(DType.bfloat16, [512, ROPE_DIM], DeviceRef.CPU()),
            TensorType(DType.uint32, ["batch_plus_1"], gpu),  # row offsets
            TensorType(DType.uint32, ["batch"], gpu),  # start_pos
            TensorType(DType.uint32, [], DeviceRef.CPU()),  # layer_idx
            *tree.leaves(params.get_symbolic_inputs()),
        ],
    )


def test_rejected_call_leaves_the_graph_unchanged() -> None:
    """An unscaled cache is refused, and no ``freqs_cis`` transfer remains."""
    params = MHAKVCacheParams(
        dtype=DType.bfloat16,
        n_kv_heads=1,
        head_dim=128,
        num_layers=1,
        devices=[DeviceRef.GPU()],
        page_size=128,
    )
    graph = _graph(params)
    with graph:
        (q, positions, ssmax_s, ssmax_b, keys, norm_w, norm_b, freqs) = (
            value.tensor for value in graph.inputs[:8]
        )
        offsets, start_pos, layer_idx = (
            value.tensor for value in graph.inputs[8:11]
        )
        cache = params.unflatten_kv_inputs(iter(graph.inputs[11:]))[0]
        before = str(graph)
        with pytest.raises(ValueError, match="needs a cache with scales"):
            kernels.indexer_qk_ssmax_rope_quantize_store(
                q,
                positions,
                ssmax_s,
                ssmax_b,
                cache,
                keys,
                norm_w,
                norm_b,
                1e-6,
                freqs,
                offsets,
                start_pos,
                layer_idx,
                128,
                rope_dim=ROPE_DIM,
            )
        assert str(graph) == before
