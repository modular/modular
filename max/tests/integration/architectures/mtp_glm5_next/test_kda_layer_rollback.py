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
"""One ModuleV3 KDA layer's verify and rollback against decoding the accepted
tokens.

The speculative arm runs the layer over each request's
``K + 1`` window with the verify bound, then the rollback over the accepted
count. The base arm runs the same layer on its own copy of the pools, one
decode step per accepted token. Both pools must match exactly, which holds
only if the layer's decode pins its ``fma``s as the verify ring and the fold
do. Every projection is given exactly representable operands, so the row
count a matmul sees cannot change its result; the readouts pass through
``o_proj`` on non-dyadic inputs and are compared to a tolerance instead.
"""

from __future__ import annotations

import functools
from typing import Any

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
from max.graph import (
    BufferType,
    DeviceRef,
    TensorType,
    ops,
)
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
from max.pipelines.architectures.glm5_next.spec_state import (
    fold_kda_state_pools,
)
from max.pipelines.speculative.gated_delta_rollback import accepted_lengths
from max.tensor import Tensor, default_device, default_dtype
from max.tensor.sharding import DeviceMapping, DeviceMesh

HEADS = 2
NUM_DRAFTS = 3
READOUT_REL_RMS = 1e-4

CONV_ROWS = (1, 4)
RECURRENT_ROWS = (5, 2)
RING_ROWS = (3, 0)
"""Each leaf's rows for the batch, distinct per leaf."""


def _table(rows: tuple[int, ...]) -> np.ndarray:
    return np.array([rows], dtype=np.uint32)


def _rel_rms(a: np.ndarray, b: np.ndarray) -> float:
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    return float(
        np.sqrt(((a64 - b64) ** 2).mean()) / (np.sqrt((a64**2).mean()) + 1e-12)
    )


class _Rollback(Module[..., tuple[Tensor, ...]]):
    """The verify and rollback beside the decode steps, in one graph."""

    def __init__(self, layer: KimiDeltaAttention, num_steps: int) -> None:
        self.layer = layer
        self.num_steps = num_steps

    def forward(self, *inputs: Tensor) -> tuple[Tensor, ...]:
        x, offsets, accepted, conv_rows, rec_rows, ring_rows = inputs[:6]
        steps = inputs[6:-5]
        conv, rec, ring, base_conv, base_rec = inputs[-5:]
        mesh = self.layer.o_proj.weight.mesh
        mapping = DeviceMapping.replicated(mesh)

        def dist(value: Tensor) -> Tensor:
            return Tensor.from_shard_values([graph_value(value)], mapping)

        layer_idx = F.constant(0, DType.int64, device=CPU())

        def state(conv_pool: Tensor, rec_pool: Tensor) -> KdaStateAccess:
            return KdaStateAccess(
                conv_pool=dist(conv_pool),
                conv_rows=dist(conv_rows),
                recurrent_pool=dist(rec_pool),
                recurrent_rows=dist(rec_rows),
                layer=layer_idx,
            )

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
        spec_out = self.layer(dist(x), state(conv, rec), dist(offsets))
        self.layer.verify = None

        gpu = DeviceRef.GPU()
        offsets_v = graph_value(offsets)
        accepted_v = graph_value(accepted)
        num_drafts = ops.constant(NUM_DRAFTS, DType.int64, device=gpu)
        fold_kda_state_pools(
            dist(rec),
            dist(rec_rows),
            dist(ring),
            dist(ring_rows),
            dist(conv),
            dist(conv_rows),
            [captures],
            Tensor.from_graph_value(
                accepted_lengths(offsets_v, accepted_v, num_drafts)
            ),
            dist(offsets),
            verify_width,
        )
        base_outs = [
            self.layer(
                dist(steps[2 * t]),
                state(base_conv, base_rec),
                dist(steps[2 * t + 1]),
            )
            for t in range(self.num_steps)
        ]
        return (spec_out, *base_outs)


@functools.cache
def _compile(batch: int, num_steps: int) -> Any:
    """Compiles the verify, rollback and ``num_steps`` decode steps.

    Each step's row count is symbolic, so batches that differ only in which
    rows accept how many drafts share one compile.
    """
    device = Accelerator()
    gpu = DeviceRef.GPU()
    table = TensorType(DType.uint32, [1, "batch_size"], device=gpu)
    pools = layer_pools(HEADS)
    ring_shape = (POOL_ROWS, *ring_row_shape(HEADS, NUM_DRAFTS + 1))
    types: list[TensorType | BufferType] = [
        TensorType(
            DType.float32, [(NUM_DRAFTS + 1) * batch, HIDDEN], device=gpu
        ),
        TensorType(DType.uint32, [batch + 1], device=gpu),
        TensorType(DType.int64, ["batch_size"], device=gpu),
        table,
        table,
        table,
    ]
    for t in range(num_steps):
        types.append(
            TensorType(DType.float32, [f"step_{t}_rows", HIDDEN], device=gpu)
        )
        types.append(TensorType(DType.uint32, [batch + 1], device=gpu))
    conv_type = BufferType(DType.float32, pools["conv"].shape, device=gpu)
    rec_type = BufferType(DType.float32, pools["recurrent"].shape, device=gpu)
    types += [
        conv_type,
        rec_type,
        BufferType(DType.float32, ring_shape, device=gpu),
        conv_type,
        rec_type,
    ]

    mesh = DeviceMesh((device,), (1,), ("tp",))
    with F.lazy(), default_dtype(DType.float32), default_device(mesh):
        module = _Rollback(KimiDeltaAttention(layer_config(HEADS)), num_steps)
    return module.compile(*types, weights=layer_weights(HEADS))


@functools.cache
def _run_spec_against_decode(
    accepted: tuple[int, ...],
) -> tuple[dict[str, np.ndarray], list[tuple[np.ndarray, np.ndarray]]]:
    """Runs the verify and rollback, then the accepted tokens one at a time.

    Returns the pools, and each accepted token's readout from both arms.
    Cached, so a test reusing another's accepted counts compiles nothing.
    """
    batch = len(accepted)
    window = NUM_DRAFTS + 1
    offsets = row_offsets([window] * batch)
    rng = np.random.default_rng(31)
    x = rng.integers(-1, 2, size=(window * batch, HIDDEN)).astype(np.float32)

    # Step ``t`` decodes token ``t`` of every request that accepted it.
    steps = []
    for t in range(1 + max(accepted)):
        members = [b for b in range(batch) if t <= accepted[b]]
        steps.append(
            (
                x[[b * window + t for b in members]],
                row_offsets([int(t <= accepted[b]) for b in range(batch)]),
                members,
            )
        )

    device = Accelerator()
    pools = layer_pools(HEADS)
    ring_shape = (POOL_ROWS, *ring_row_shape(HEADS, NUM_DRAFTS + 1))
    compiled = _compile(batch, len(steps))

    def put(value: np.ndarray) -> Buffer:
        return Buffer.from_numpy(np.ascontiguousarray(value)).to(device)

    buffers = {
        "conv": put(pools["conv"]),
        "recurrent": put(pools["recurrent"]),
        "ring": put(np.zeros(ring_shape, dtype=np.float32)),
        "base_conv": put(pools["conv"]),
        "base_recurrent": put(pools["recurrent"]),
    }
    step_buffers = []
    for step_x, step_offsets, _ in steps:
        step_buffers += [put(step_x), put(step_offsets)]
    outputs = compiled(
        put(x),
        put(offsets),
        put(np.array(accepted, dtype=np.int64)),
        put(_table(CONV_ROWS)),
        put(_table(RECURRENT_ROWS)),
        put(_table(RING_ROWS)),
        *step_buffers,
        *buffers.values(),
    )
    host = [
        np.asarray(out.to(CPU()).driver_tensor.to_numpy()) for out in outputs
    ]
    spec, base = host[0], host[1:]
    readouts = [
        (spec[b * window + t], base[t][i])
        for t, (_, _, members) in enumerate(steps)
        for i, b in enumerate(members)
    ]
    return (
        {
            name: np.array(buf.to(CPU()).to_numpy())
            for name, buf in buffers.items()
        },
        readouts,
    )


# Each distinct decode-step count compiles its own graph: none accepted, then
# all accepted and a mixed batch whose shorter row stops partway, which share
# one.
@pytest.mark.parametrize(
    "accepted", [(0, 0), (NUM_DRAFTS, NUM_DRAFTS), (1, NUM_DRAFTS)]
)
def test_the_rollback_lands_where_decoding_the_accepted_tokens_does(
    accepted: tuple[int, ...],
) -> None:
    pools, readouts = _run_spec_against_decode(accepted)
    np.testing.assert_array_equal(pools["conv"], pools["base_conv"])
    np.testing.assert_array_equal(pools["recurrent"], pools["base_recurrent"])
    spec = np.stack([s for s, _ in readouts])
    base = np.stack([b for _, b in readouts])
    assert _rel_rms(base, spec) < READOUT_REL_RMS


def test_a_rejected_draft_changes_the_state() -> None:
    """Checks the fixture can tell an accepted count from another."""
    rejected, _ = _run_spec_against_decode((0, 0))
    accepted, _ = _run_spec_against_decode((NUM_DRAFTS, NUM_DRAFTS))
    assert not np.array_equal(rejected["recurrent"], accepted["recurrent"])
    assert not np.array_equal(rejected["conv"], accepted["conv"])
