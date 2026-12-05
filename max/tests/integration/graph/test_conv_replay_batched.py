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
"""The batched conv replay lands the same windows as the per-layer loop.

Two arms share one graph: the per-layer rollback loop the commit path
ran before the change, and the batched op. Each must leave the conv
pool bit-identical to a host reference over the accepted rows,
including a request that accepts nothing and a long row the verify
committed itself. A bf16 pool covers the window-to-pool conversion,
and at a verify width of zero neither arm writes anything. A plan or
row table that breaks the op's shape contract is rejected at compile
time.
"""

from __future__ import annotations

import numpy as np
import pytest
from max.driver import (
    CPU,
    Accelerator,
    Buffer,
    accelerator_count,
    bfloat16_as_uint16_to_float32,
    float32_array_to_buffer,
    float32_to_bfloat16_as_uint16,
)
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import (
    BufferType,
    DeviceRef,
    Dim,
    Graph,
    TensorType,
    TensorValue,
    ops,
)
from max.nn._graph_ops.state_space import (
    gated_delta_conv1d_verify_fwd,
    verify_width_operand,
)
from max.pipelines.speculative.gated_delta_rollback import (
    replay_conv_pools,
    window_row_plan,
)

KERNEL_SIZE = 4
STATE_LEN = KERNEL_SIZE - 1
NUM_LAYERS = 3
BATCH = 4
CONV_DIM = 256
POOL_ROWS = NUM_LAYERS * BATCH + 3
K = 3


class _Capture:
    """One layer's captured window copy, as the verify forward left it."""

    qkv_window: TensorValue

    def __init__(self, window: TensorValue) -> None:
        self.qkv_window = window


def _ring_accepted(
    seq_lengths: np.ndarray, accepted: np.ndarray, num_drafts: int
) -> np.ndarray:
    """Returns the replay length of each row, as ``window_row_plan``.

    A row longer than the verify window was committed by the verify, so
    it replays nothing. A decode row keeps its anchor plus its accepted
    drafts.
    """
    lengths = np.asarray(seq_lengths, dtype=np.int64)
    keep = lengths - num_drafts + accepted
    return np.where(lengths - 1 > num_drafts, 0, keep)


def _reference(
    windows: list[np.ndarray],
    pool_init: np.ndarray,
    row_ids: np.ndarray,
    seq_lengths: np.ndarray,
    accepted: np.ndarray,
    num_drafts: int,
) -> np.ndarray:
    """Returns the pool the per-layer rollback lands, computed on host.

    A request that replays nothing keeps its pre-verify window.
    Otherwise the window becomes the last ``STATE_LEN`` rows of the
    request's accepted prefix of its window copy, carrying the stored
    window when the prefix is shorter.
    """
    pool = pool_init.copy()
    keep = _ring_accepted(seq_lengths, accepted, num_drafts)
    for layer in range(NUM_LAYERS):
        for b in range(BATCH):
            slot = row_ids[layer, b]
            acc = int(keep[b])
            if acc == 0:
                continue
            # The window copy holds one verify window per row, so the
            # plan reads request b's rows from slot b * (K + 1) on.
            base = b * (num_drafts + 1)
            for j in range(STATE_LEN):
                pos = acc - STATE_LEN + j
                if pos >= 0:
                    pool[slot, :, j] = windows[layer][base + pos]
                else:
                    pool[slot, :, j] = pool_init[slot, :, acc + j]
    return pool


def _build(
    num_drafts: int, window_rows: int, pool_dtype: DType = DType.float32
) -> Model:
    """Builds the loop arm and the batched arm over separate pools."""
    gpu = DeviceRef.GPU()
    types: list[TensorType | BufferType] = [
        BufferType(pool_dtype, [POOL_ROWS, CONV_DIM, STATE_LEN], device=gpu),
        BufferType(pool_dtype, [POOL_ROWS, CONV_DIM, STATE_LEN], device=gpu),
        TensorType(DType.uint32, [NUM_LAYERS, "batch_size"], device=gpu),
        TensorType(DType.uint32, [BATCH + 1], device=gpu),
        TensorType(DType.int64, ["batch_size"], device=gpu),
        *[
            TensorType(DType.float32, [window_rows, CONV_DIM], device=gpu)
            for _ in range(NUM_LAYERS)
        ],
    ]

    with Graph("conv_replay_batched", input_types=types) as graph:
        loop_pool, batched_pool = (v.buffer for v in graph.inputs[:2])
        row_table = graph.inputs[2].tensor
        merged_offsets = graph.inputs[3].tensor
        accepted_in = graph.inputs[4].tensor
        windows = [v.tensor for v in graph.inputs[5:]]

        verify_width = verify_width_operand(num_drafts)
        num_drafts_v = ops.constant(num_drafts, DType.int64, device=gpu)
        row_indices, replay_offsets = window_row_plan(
            merged_offsets,
            accepted_in,
            num_drafts_v,
            Dim(window_rows),
            gpu,
        )
        # The window write never reads the weight, and the loop's conv
        # output is dead, so any nonzero weight exercises the launch.
        conv_weight = ops.constant(
            np.full((CONV_DIM, KERNEL_SIZE), 0.25, dtype=np.float32),
            DType.float32,
            device=gpu,
        )
        for layer in range(NUM_LAYERS):
            gated_delta_conv1d_verify_fwd(
                qkv_input_ragged=ops.gather(
                    windows[layer], row_indices, axis=0
                ),
                conv_weight=conv_weight,
                conv_state=loop_pool,
                slot_idx=row_table[layer],
                input_row_offsets=replay_offsets.cast(DType.uint32),
                verify_width=verify_width,
                rollback=True,
            )
        captures: list[list[_Capture]] = [
            [_Capture(window) for window in windows]
        ]
        replay_conv_pools(
            captures,
            [batched_pool],
            [row_table],
            row_indices,
            replay_offsets,
            [],
            verify_width,
        )
        # A zero-output graph breaks the MEF digest path; the plan
        # tensor is a free witness.
        graph.output(row_indices)

    session = InferenceSession(devices=[Accelerator()])
    model = session.load(graph)
    return model


def _run(
    model: Model,
    pool_init: np.ndarray,
    row_ids: np.ndarray,
    merged_offsets: np.ndarray,
    accepted: np.ndarray,
    windows: list[np.ndarray],
    pool_dtype: DType = DType.float32,
) -> list[np.ndarray]:
    """Runs the graph once and returns each arm's pool as float32."""
    device = Accelerator()

    def buf(values: np.ndarray) -> Buffer:
        return Buffer.from_numpy(np.ascontiguousarray(values)).to(device)

    def pool_buf(values: np.ndarray) -> Buffer:
        return float32_array_to_buffer(values, dtype=pool_dtype, device=device)

    pools = [pool_buf(pool_init), pool_buf(pool_init)]
    model.execute(
        pools[0],
        pools[1],
        buf(row_ids),
        buf(merged_offsets),
        buf(accepted),
        *(buf(window) for window in windows),
    )
    if pool_dtype == DType.bfloat16:
        return [
            bfloat16_as_uint16_to_float32(
                pool.to(CPU()).view(DType.uint16).to_numpy()
            )
            for pool in pools
        ]
    return [np.array(pool.to(CPU()).to_numpy()) for pool in pools]


def _case(
    rng: np.random.Generator,
    seq_lengths: list[int],
    accepted: list[int],
    window_rows: int,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns the window, pool fill, row table and plan inputs."""
    windows = [
        rng.standard_normal((window_rows, CONV_DIM)).astype(np.float32)
        for _ in range(NUM_LAYERS)
    ]
    pool_init = rng.standard_normal((POOL_ROWS, CONV_DIM, STATE_LEN)).astype(
        np.float32
    )
    row_ids = np.arange(NUM_LAYERS * BATCH, dtype=np.uint32).reshape(
        NUM_LAYERS, BATCH
    )
    merged_offsets = np.concatenate([[0], np.cumsum(seq_lengths)]).astype(
        np.uint32
    )
    accepted_arr = np.array(accepted, dtype=np.int64)
    return windows, pool_init, row_ids, merged_offsets, accepted_arr


def _reject_graph(
    row_table_shape: list[int],
    offsets_len: int,
    row_indices_len: int,
    window_rows: int,
    state_len: int = STATE_LEN,
) -> Graph:
    """Builds one conv replay op over the given, possibly broken, plan."""
    gpu = DeviceRef.GPU()
    types: list[TensorType | BufferType] = [
        BufferType(DType.float32, [POOL_ROWS, CONV_DIM, state_len], device=gpu),
        TensorType(DType.uint32, row_table_shape, device=gpu),
        TensorType(DType.uint32, [row_indices_len], device=gpu),
        TensorType(DType.uint32, [offsets_len], device=gpu),
        *[
            TensorType(DType.float32, [window_rows, CONV_DIM], device=gpu)
            for _ in range(NUM_LAYERS)
        ],
    ]
    with Graph("conv_replay_reject", input_types=types) as graph:
        conv_pool = graph.inputs[0].buffer
        row_table = graph.inputs[1].tensor
        row_indices = graph.inputs[2].tensor
        replay_offsets = graph.inputs[3].tensor
        windows = [v.tensor for v in graph.inputs[4:]]
        ops.inplace_custom(
            "gated_delta_conv_replay",
            gpu,
            [
                conv_pool,
                row_table,
                row_indices,
                replay_offsets,
                verify_width_operand(K),
                *windows,
            ],
        )
        graph.output(row_indices)
    return graph


@pytest.mark.skipif(
    accelerator_count() == 0, reason="the conv replay kernel is GPU-only"
)
def test_batched_replay_matches_the_per_layer_loop() -> None:
    """The batched op and the loop land the same windows, bit for bit."""
    rng = np.random.default_rng(7)
    # Four requests: full acceptance, partial, none, and a long row the
    # verify committed itself, which replays nothing.
    seq_lengths = [K + 1, K + 1, K + 1, K + 4]
    accepted = [K, 1, 0, 0]
    windows, pool_init, row_ids, merged_offsets, accepted_arr = _case(
        rng, seq_lengths, accepted, BATCH * (K + 1)
    )

    model = _build(K, BATCH * (K + 1))
    pools = _run(
        model, pool_init, row_ids, merged_offsets, accepted_arr, windows
    )

    reference = _reference(
        windows,
        pool_init,
        row_ids,
        np.array(seq_lengths),
        accepted_arr,
        K,
    )
    for arm, pool in enumerate(pools):
        np.testing.assert_array_equal(
            pool,
            reference,
            err_msg=f"arm {arm} diverged from the reference",
        )
    np.testing.assert_array_equal(
        pools[0],
        pools[1],
        err_msg="the loop and the batched op diverged",
    )
    # The committed long row and the pool's spare rows keep their fill.
    for arm, pool in enumerate(pools):
        for slot in range(POOL_ROWS - 3, POOL_ROWS):
            np.testing.assert_array_equal(
                pool[slot],
                pool_init[slot],
                err_msg=f"arm {arm} touched spare slot {slot}",
            )


@pytest.mark.skipif(
    accelerator_count() == 0, reason="the conv replay kernel is GPU-only"
)
def test_a_bf16_pool_lands_the_same_windows() -> None:
    """A float32 window replay into a bf16 pool rounds as the loop did."""
    rng = np.random.default_rng(29)
    seq_lengths = [K + 1, K + 1, K + 1, K + 4]
    accepted = [K, 1, 0, 0]
    windows, pool_init, row_ids, merged_offsets, accepted_arr = _case(
        rng, seq_lengths, accepted, BATCH * (K + 1)
    )
    # The pool holds bf16 values, so the reference must carry exactly
    # what the GPU pool carries, not the pre-rounding float32 fill.
    pool_init = bfloat16_as_uint16_to_float32(
        float32_to_bfloat16_as_uint16(pool_init)
    )

    model = _build(K, BATCH * (K + 1), DType.bfloat16)
    pools = _run(
        model,
        pool_init,
        row_ids,
        merged_offsets,
        accepted_arr,
        windows,
        DType.bfloat16,
    )

    reference = _reference(
        windows,
        pool_init,
        row_ids,
        np.array(seq_lengths),
        accepted_arr,
        K,
    )
    expected = bfloat16_as_uint16_to_float32(
        float32_to_bfloat16_as_uint16(reference)
    )
    for arm, pool in enumerate(pools):
        np.testing.assert_array_equal(
            pool,
            expected,
            err_msg=f"arm {arm} diverged from the reference",
        )
    np.testing.assert_array_equal(
        pools[0],
        pools[1],
        err_msg="the loop and the batched op diverged",
    )


@pytest.mark.skipif(
    accelerator_count() == 0, reason="the conv replay kernel is GPU-only"
)
def test_a_width_zero_replay_leaves_the_pool_alone() -> None:
    """At a verify width of zero no replay launch writes anything."""
    rng = np.random.default_rng(13)
    windows, pool_init, row_ids, merged_offsets, accepted_arr = _case(
        rng, [1] * BATCH, [0] * BATCH, BATCH
    )

    model = _build(0, BATCH)
    pools = _run(
        model, pool_init, row_ids, merged_offsets, accepted_arr, windows
    )
    for arm, pool in enumerate(pools):
        np.testing.assert_array_equal(
            pool,
            pool_init,
            err_msg=f"arm {arm} wrote at a verify width of zero",
        )


@pytest.mark.skipif(
    accelerator_count() == 0, reason="the conv replay kernel is GPU-only"
)
def test_a_broken_shape_contract_is_rejected() -> None:
    """The op rejects a plan or row table that breaks its shape contract."""
    device = Accelerator()
    session = InferenceSession(devices=[device])
    for row_table_shape, offsets_len, row_indices_len, window_rows in [
        # The offsets must hold one entry per request plus one.
        ([NUM_LAYERS, BATCH], BATCH + 2, BATCH * (K + 1), BATCH * (K + 1)),
        # The plan must hold one row per window row.
        (
            [NUM_LAYERS, BATCH],
            BATCH + 1,
            BATCH * (K + 1) - 1,
            BATCH * (K + 1),
        ),
        # A row shared by every layer is not one row per layer.
        ([1, BATCH], BATCH + 1, BATCH * (K + 1), BATCH * (K + 1)),
    ]:
        model = session.load(
            _reject_graph(
                row_table_shape, offsets_len, row_indices_len, window_rows
            )
        )
        # The op's checks run in its host launch, at execute.
        with pytest.raises(RuntimeError, match="gated_delta_conv_replay"):
            model.execute(
                *(
                    Buffer.from_numpy(
                        np.zeros(shape, dtype=np.float32)
                        if dtype == DType.float32
                        else np.zeros(shape, dtype=np.uint32)
                    ).to(device)
                    for shape, dtype in [
                        ((POOL_ROWS, CONV_DIM, STATE_LEN), DType.float32),
                        (tuple(row_table_shape), DType.uint32),
                        ((row_indices_len,), DType.uint32),
                        ((offsets_len,), DType.uint32),
                        *(
                            ((window_rows, CONV_DIM), DType.float32)
                            for _ in range(NUM_LAYERS)
                        ),
                    ]
                )
            )


@pytest.mark.skipif(
    accelerator_count() == 0, reason="the conv replay kernel is GPU-only"
)
def test_a_conv_kernel_size_other_than_four_is_rejected() -> None:
    """Reject a conv window whose kernel size is not four.

    The replay compiles only kernel_size=4 windows, so a checkpoint with
    another conv kernel size must fail loudly, by name, at the op.
    """
    device = Accelerator()
    session = InferenceSession(devices=[device])
    for state_len in (2, 4):
        model = session.load(
            _reject_graph(
                [NUM_LAYERS, BATCH],
                BATCH + 1,
                BATCH * (K + 1),
                BATCH * (K + 1),
                state_len=state_len,
            )
        )
        # The op's checks run in its host launch, at execute.
        with pytest.raises(
            RuntimeError, match="only kernel_size=4 windows are compiled"
        ):
            model.execute(
                *(
                    Buffer.from_numpy(
                        np.zeros(shape, dtype=np.float32)
                        if dtype == DType.float32
                        else np.zeros(shape, dtype=np.uint32)
                    ).to(device)
                    for shape, dtype in [
                        ((POOL_ROWS, CONV_DIM, state_len), DType.float32),
                        ((NUM_LAYERS, BATCH), DType.uint32),
                        ((BATCH * (K + 1),), DType.uint32),
                        ((BATCH + 1,), DType.uint32),
                        *(
                            ((BATCH * (K + 1), CONV_DIM), DType.float32)
                            for _ in range(NUM_LAYERS)
                        ),
                    ]
                )
            )
