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
"""One ModuleV3 KDA layer's mixed verify against its parts run apart.

A mixed verify carries decode rows of one token and its ``K`` drafts beside
a prompt row of real tokens and ``K`` placeholder drafts. It must leave each
row where its own step would: a decode row where a verify of the decode rows
alone and its fold land it, and the prompt row where a prefill of its real
tokens does. Each row runs the same arithmetic in both arms -- the ring a
K-group verify writes the same bits as, and the SM100 prefill on the same bf16
operands -- so pools and readouts must match exactly. The layer runs at
two of GLM-5.3-Flash's geometries: 8 heads a device, where the prompt row
takes the split prefill, and 32, where it takes the fused kernel.

Token and batch counts are symbolic, as in the served graph, so one verify
graph serves both verify arms and picks the mixed route at run time. Both
graphs compile before anything reaches the device, so the CPU recording
covers them.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest
from kda_layer_fixtures import (
    HIDDEN,
    POOL_ROWS,
    graph_value,
    layer_config,
    layer_pools,
    layer_weights,
    ring_row_shape,
    row_offsets,
)
from max import functional as F
from max.driver import CPU, Accelerator, Buffer
from max.dtype import DType
from max.graph import BufferType, DeviceRef, TensorType, ops
from max.nn import Module
from max.pipelines.architectures.glm5_next.layers.kda import (
    KdaStateAccess,
    KdaVerify,
    KimiDeltaAttention,
    carries_prompt_row,
    verify_width_operand,
)
from max.pipelines.architectures.glm5_next.layers.kda_replay import (
    KdaReplayInputs,
)
from max.pipelines.architectures.glm5_next.ring import ring_len_for_window
from max.pipelines.architectures.glm5_next.spec_state import (
    fold_kda_state_pools,
)
from max.pipelines.speculative.gated_delta_rollback import fold_lengths
from max.tensor import Tensor, default_device, default_dtype
from max.tensor.compilation import CompiledCallable
from max.tensor.sharding import DeviceMapping, DeviceMesh

# 64 runs the same dispatch as 32. `_compile`'s cache keeps every case's graphs
# resident, so the BUILD memory request covers all of them together.
HEAD_COUNTS = (8, 32)
NUM_DRAFTS = 5
WINDOW = NUM_DRAFTS + 1
PROMPT_TOKENS = 40

# Rows A, B (the prompt row) and C, distinct per leaf.
CONV_ROWS = (1, 4, 2)
RECURRENT_ROWS = (5, 0, 3)
RING_ROWS = (3, 1, 0)
ACCEPTED = (2, 0, NUM_DRAFTS)


def _ring_shape(heads: int) -> tuple[int, ...]:
    return (POOL_ROWS, *ring_row_shape(heads, ring_len_for_window(WINDOW)))


class _Step(Module[..., Tensor]):
    """One layer step: a verify and its fold, or a prefill."""

    def __init__(self, layer: KimiDeltaAttention, verify: bool) -> None:
        self.layer = layer
        self.verify = verify

    def forward(self, *inputs: Tensor) -> Tensor:
        x, offsets, accepted, conv_rows, rec_rows, ring_rows = inputs[:6]
        conv, rec, ring = inputs[6:]
        mapping = DeviceMapping.replicated(self.layer.o_proj.weight.mesh)

        def dist(value: Tensor) -> Tensor:
            return Tensor.from_shard_values([graph_value(value)], mapping)

        state = KdaStateAccess(
            conv_pool=dist(conv),
            conv_rows=dist(conv_rows),
            recurrent_pool=dist(rec),
            recurrent_rows=dist(rec_rows),
            layer=F.constant(0, DType.int64, device=CPU()),
        )
        if not self.verify:
            return self.layer(dist(x), state, dist(offsets))

        verify_width = verify_width_operand(NUM_DRAFTS)
        captures: list[KdaReplayInputs] = []
        self.layer.verify = KdaVerify(
            ring_pool=dist(ring),
            ring_rows=dist(ring_rows),
            verify_width=verify_width,
            captures=[captures],
            carries_prompt_row=[
                carries_prompt_row(
                    verify_width.shape[0], x.shape[0], offsets.shape[0] - 1
                )
            ],
        )
        out = self.layer(dist(x), state, dist(offsets))
        self.layer.verify = None
        fold_kda_state_pools(
            dist(rec),
            dist(rec_rows),
            dist(ring),
            dist(ring_rows),
            dist(conv),
            dist(conv_rows),
            [captures],
            Tensor.from_graph_value(
                fold_lengths(
                    graph_value(offsets),
                    graph_value(accepted),
                    ops.constant(
                        NUM_DRAFTS, DType.int64, device=DeviceRef.GPU()
                    ),
                )
            ),
            dist(offsets),
            verify_width,
        )
        return out


@functools.cache
def _compile(verify: bool, heads: int) -> CompiledCallable[..., Tensor]:
    gpu = DeviceRef.GPU()
    table = TensorType(DType.uint32, [1, "batch_size"], device=gpu)
    pools = layer_pools(heads)
    types: list[TensorType | BufferType] = [
        TensorType(DType.float32, ["total_tokens", HIDDEN], device=gpu),
        TensorType(DType.uint32, ["input_row_offsets_len"], device=gpu),
        TensorType(DType.int64, ["batch_size"], device=gpu),
        table,
        table,
        table,
        BufferType(DType.float32, pools["conv"].shape, device=gpu),
        BufferType(DType.float32, pools["recurrent"].shape, device=gpu),
        BufferType(DType.float32, _ring_shape(heads), device=gpu),
    ]
    mesh = DeviceMesh((Accelerator(),), (1,), ("tp",))
    with F.lazy(), default_dtype(DType.float32), default_device(mesh):
        module = _Step(KimiDeltaAttention(layer_config(heads)), verify)
    return module.compile(*types, weights=layer_weights(heads))


def _run(
    x: np.ndarray,
    lengths: list[int],
    members: list[int],
    pools: dict[str, Buffer],
    verify: bool,
    heads: int,
) -> np.ndarray:
    """Runs one step over the given rows on ``pools`` in place."""
    device = Accelerator()

    def put(value: np.ndarray) -> Buffer:
        return Buffer.from_numpy(np.ascontiguousarray(value)).to(device)

    def table(rows: tuple[int, ...]) -> Buffer:
        return put(np.array([[rows[b] for b in members]], dtype=np.uint32))

    out = _compile(verify, heads)(
        put(x),
        put(row_offsets(lengths)),
        put(np.array([ACCEPTED[b] for b in members], dtype=np.int64)),
        table(CONV_ROWS),
        table(RECURRENT_ROWS),
        table(RING_ROWS),
        pools["conv"],
        pools["recurrent"],
        pools["ring"],
    )
    return np.asarray(out.to(CPU()).driver_tensor.to_numpy())


@pytest.mark.parametrize("heads", HEAD_COUNTS)
def test_a_mixed_verify_lands_each_row_where_its_own_step_does(
    heads: int,
) -> None:
    _compile(True, heads)
    _compile(False, heads)
    lengths = [WINDOW, PROMPT_TOKENS + NUM_DRAFTS, WINDOW]
    starts = row_offsets(lengths)
    rng = np.random.default_rng(31)
    x = rng.integers(-1, 2, size=(sum(lengths), HIDDEN)).astype(np.float32)
    device = Accelerator()

    def fresh() -> dict[str, Buffer]:
        pools = layer_pools(heads)
        return {
            "conv": Buffer.from_numpy(pools["conv"]).to(device),
            "recurrent": Buffer.from_numpy(pools["recurrent"]).to(device),
            "ring": Buffer.from_numpy(
                np.zeros(_ring_shape(heads), dtype=np.float32)
            ).to(device),
        }

    mixed_pools, apart_pools = fresh(), fresh()
    mixed = _run(x, lengths, [0, 1, 2], mixed_pools, True, heads)
    decode_x = np.concatenate(
        [x[starts[0] : starts[1]], x[starts[2] : starts[3]]]
    )
    decode = _run(decode_x, [WINDOW, WINDOW], [0, 2], apart_pools, True, heads)
    prompt_x = x[starts[1] : starts[1] + PROMPT_TOKENS]
    prompt = _run(prompt_x, [PROMPT_TOKENS], [1], apart_pools, False, heads)

    for leaf in ("conv", "recurrent"):
        np.testing.assert_array_equal(
            mixed_pools[leaf].to(CPU()).to_numpy(),
            apart_pools[leaf].to(CPU()).to_numpy(),
            err_msg=f"the {leaf} pool",
        )
    np.testing.assert_array_equal(
        np.concatenate(
            [mixed[starts[0] : starts[1]], mixed[starts[2] : starts[3]]]
        ),
        decode,
        err_msg="the decode rows' readouts",
    )
    np.testing.assert_array_equal(
        mixed[starts[1] : starts[1] + PROMPT_TOKENS],
        prompt,
        err_msg="the prompt row's readouts",
    )
    np.testing.assert_array_equal(
        mixed[starts[1] + PROMPT_TOKENS : starts[2]],
        np.zeros((NUM_DRAFTS, HIDDEN), dtype=np.float32),
        err_msg="the prompt row's draft readouts",
    )
