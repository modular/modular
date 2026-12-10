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

"""Rollback matches the accepted-prefix forward in both live pools at every block width."""

from __future__ import annotations

import functools

import numpy as np
import pytest
from max.driver import CPU, Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops
from max.nn._graph_ops.state_space import (
    GatedDeltaReplayInputs,
    gated_delta_conv1d_fwd,
    gated_delta_conv1d_verify_fwd,
    gated_delta_recurrence_fwd,
    gated_delta_recurrence_verify_ring_fwd,
    verify_width_operand,
)
from max.pipelines.architectures.qwen3_5 import state_cache as graph_cache
from max.pipelines.architectures.qwen3_5_modulev3 import (
    state_cache as modulev3_cache,
)
from max.pipelines.speculative.gated_delta_rollback import (
    fold_state_pools,
    replay_conv_pools,
    window_row_plan,
)

DFLASH2_BLOCK = 8
"""DFlash2 verifies an anchor plus seven drafts in one window."""

BLOCKS = (DFLASH2_BLOCK, 16)
"""The second block spans the longest compiled ring."""

# The recurrence kernel is only compiled for 128 x 128 heads, and conv_dim is
# the layout the projections produce: 2 x num_key_heads x key_head_dim for
# Q/K plus num_value_heads x value_head_dim for V.
KEY_HEAD_DIM = 128
VALUE_HEAD_DIM = 128
NUM_K_HEADS = 1
NUM_V_HEADS = 2
CONV_DIM = 2 * NUM_K_HEADS * KEY_HEAD_DIM + NUM_V_HEADS * VALUE_HEAD_DIM
CONV_KERNEL = 4
CARRY_FORWARD_BELOW = CONV_KERNEL - 1
"""Accepted lengths below this carry window slots from the pre-verify window."""

MAX_SLOTS = 4
RING_SENTINEL = -12345.0
NARROWED_WIDTH = 4
"""A width three drafts below ``K``, so the step narrows below the block."""


def _ring_row_shape(block: int) -> tuple[int, ...]:
    """Returns the ring row the state cache declares for one block."""
    # Only the ModuleV3 cache's compiled ring lengths cover the 16-wide block.
    cache = graph_cache if block == DFLASH2_BLOCK else modulev3_cache
    (ring,) = (
        region
        for region in cache.linear_state_regions(
            num_linear_layers=1,
            key_head_dim=KEY_HEAD_DIM,
            num_key_heads=NUM_K_HEADS,
            value_head_dim=VALUE_HEAD_DIM,
            num_value_heads=NUM_V_HEADS,
            conv_kernel_dim=CONV_KERNEL,
            dtype=DType.float32,
            num_devices=1,
            ring_len=cache.ring_len_for_window(block),
        )
        if region.leaf_id == cache.RING_LEAF_ID
    )
    return ring.row_shape


def _rand(rng: np.random.Generator, *shape: int) -> np.ndarray:
    return rng.standard_normal(shape).astype(np.float32)


@functools.cache
def _device() -> Accelerator:
    return Accelerator()


@functools.cache
def _model(
    *,
    block: int,
    replay_full_window: bool,
    verify_writes_conv_window: bool,
    skip_long_rows: bool,
    symbolic_ring: bool,
    verify_width: int | None = None,
    merged_drafts: bool = False,
    ragged_rows: bool = False,
) -> Model:
    """Compiles the verify, rollback and reference graph once per variant.

    Args:
        block: Capacity of the verify window.
        replay_full_window: Roll back onto every verified row instead of the
            accepted prefix.
        verify_writes_conv_window: Plant a full-length conv window write.
        skip_long_rows: Leave long rows to the chunked forward.
        symbolic_ring: Declare the ring length as a symbolic dimension.
        verify_width: The step's verify width, defaulting to the window's
            ``block - 1``, so a narrower step keeps the block's ring.
        merged_drafts: Charge each row the drafts it merged, as a per-row
            verify does, instead of the width.
        ragged_rows: Let a row hold fewer than ``K + 1`` tokens, as a per-row
            verify does.
    """
    num_drafts = block - 1
    width = num_drafts if verify_width is None else verify_width
    gpu = DeviceRef.GPU()
    conv_pool_type = BufferType(
        DType.float32, [MAX_SLOTS, CONV_DIM, CONV_KERNEL - 1], device=gpu
    )
    rec_pool_type = BufferType(
        DType.float32,
        [MAX_SLOTS, NUM_V_HEADS, KEY_HEAD_DIM, VALUE_HEAD_DIM],
        device=gpu,
    )
    heads, ring_len, stride = _ring_row_shape(block)
    types: list[TensorType | BufferType] = [
        TensorType(DType.float32, ["total_seq_len", CONV_DIM], device=gpu),
        TensorType(DType.float32, [CONV_DIM, CONV_KERNEL], device=gpu),
        TensorType(DType.float32, ["total_seq_len", NUM_V_HEADS], device=gpu),
        TensorType(DType.float32, ["total_seq_len", NUM_V_HEADS], device=gpu),
        # Symbolic, as the served graph declares it. A static length lets
        # fusion vectorize the plan's and the fold's shared offsets slice as
        # if it were aligned, which faults on a misaligned address.
        TensorType(DType.uint32, ["offsets_len"], device=gpu),
        TensorType(DType.int64, ["batch_size"], device=gpu),
        TensorType(DType.uint32, ["batch_size"], device=gpu),
        TensorType(DType.int64, ["ref_rows"], device=gpu),
        TensorType(DType.uint32, ["ref_offsets_len"], device=gpu),
        *(
            [TensorType(DType.int64, ["batch_size"], device=gpu)]
            if merged_drafts
            else []
        ),
        conv_pool_type,  # live conv
        rec_pool_type,  # live recurrent
        BufferType(
            DType.float32,
            [
                MAX_SLOTS,
                heads,
                "ring_len" if symbolic_ring else ring_len,
                stride,
            ],
            device=gpu,
        ),
        conv_pool_type,  # reference conv
        rec_pool_type,  # reference recurrent
    ]

    with Graph("dflash2_block_rollback", input_types=types) as graph:
        (
            qkv_v,
            conv_w,
            decay_v,
            beta_v,
            offsets_v,
            accepted_v,
            slots_v,
            ref_rows_v,
            ref_offsets_v,
        ) = (v.tensor for v in graph.inputs[:9])
        merged_v = graph.inputs[9].tensor if merged_drafts else None
        live_conv, live_rec, ring, ref_conv, ref_rec = (
            v.buffer for v in graph.inputs[10 if merged_drafts else 9 :]
        )
        total_rows = qkv_v.shape[0]

        # One linear layer here, so each row table is one layer deep, and
        # request ``r`` holds row ``r`` of every pool.
        live_rows = ops.unsqueeze(slots_v, 0)
        width_operand = verify_width_operand(width)
        k_v = ops.constant(width, DType.int64, device=gpu)

        # The recurrence reads the live pool and records into the ring.
        verify_conv, qkv_window = gated_delta_conv1d_verify_fwd(
            qkv_input_ragged=qkv_v,
            conv_weight=conv_w,
            conv_state=live_conv,
            slot_idx=slots_v,
            input_row_offsets=offsets_v,
            verify_width=width_operand,
            rollback=False,
        )
        if verify_writes_conv_window:
            # The planted fault: the window written at the full verified
            # length. The verify op never writes it, so a plain forward does.
            gated_delta_conv1d_fwd(
                qkv_input_ragged=qkv_v,
                conv_weight=conv_w,
                conv_state=live_conv,
                slot_idx=slots_v,
                input_row_offsets=offsets_v,
            )
        readout = gated_delta_recurrence_verify_ring_fwd(
            qkv_conv_output=ops.silu(verify_conv),
            decay_per_token=decay_v,
            beta_per_token=beta_v,
            recurrent_state=live_rec,
            ring=ring,
            slot_idx=slots_v,
            ring_slot_idx=slots_v,
            input_row_offsets=offsets_v,
            verify_width=width_operand,
            skip_long_rows=skip_long_rows,
            ragged_rows=ragged_rows,
        )

        rows, replay_offsets = window_row_plan(
            offsets_v,
            accepted_v,
            k_v,
            qkv_window.shape[0],
            gpu,
            merged_v,
        )
        # Telling the fold every draft was accepted folds a whole window,
        # the stale-count bug the full-window replay exists to plant.
        fold_num_accepted = accepted_v
        if replay_full_window:
            rows = ops.range(
                start=0,
                stop=total_rows,
                out_dim=total_rows,
                device=gpu,
                dtype=DType.int64,
            )
            replay_offsets = offsets_v.cast(DType.int64)
            fold_num_accepted = accepted_v * 0 + num_drafts
        replay_conv_pools(
            [
                [
                    GatedDeltaReplayInputs(
                        qkv_v,
                        conv_w,
                        decay_v,
                        beta_v,
                        ops.silu(verify_conv),
                        qkv_window=qkv_window,
                    )
                ]
            ],
            [live_conv],
            [live_rows],
            rows,
            replay_offsets,
            [],
            width_operand,
        )
        fold_state_pools(
            [live_rec],
            [live_rows],
            [ring],
            [live_rows],
            offsets_v,
            fold_num_accepted,
            k_v,
            [],
            width_operand,
            merged_v,
        )

        # The independent reference: the same kernels over the host-sliced
        # accepted prefix, from a pool seeded with the same initial values.
        ref_conv_out = gated_delta_conv1d_fwd(
            qkv_input_ragged=ops.gather(qkv_v, ref_rows_v, axis=0),
            conv_weight=conv_w,
            conv_state=ref_conv,
            slot_idx=slots_v,
            input_row_offsets=ref_offsets_v,
        )
        ref_readout = gated_delta_recurrence_fwd(
            qkv_conv_output=ops.silu(ref_conv_out),
            decay_per_token=ops.gather(decay_v, ref_rows_v, axis=0),
            beta_per_token=ops.gather(beta_v, ref_rows_v, axis=0),
            recurrent_state=ref_rec,
            slot_idx=slots_v,
            input_row_offsets=ref_offsets_v,
        )
        graph.output(readout, ref_readout)

    return InferenceSession(devices=[_device()]).load(graph)


def _run(
    accepted: list[int],
    *,
    block: int = DFLASH2_BLOCK,
    row_lengths: list[int] | None = None,
    symbolic_ring: bool = False,
    skip_long_rows: bool = False,
    replay_full_window: bool = False,
    verify_writes_conv_window: bool = False,
    verify_width: int | None = None,
    merged_drafts: list[int] | None = None,
    ragged_rows: bool = False,
) -> dict[str, np.ndarray]:
    """Verifies a window, rolls back, and independently runs the prefix.

    Args:
        accepted: Drafts each request accepted.
        block: Capacity of the verify window.
        row_lengths: Packed row lengths, with full windows before the last row.
        replay_full_window: Roll back onto every verified row instead of the
            accepted prefix.
        verify_writes_conv_window: Plant a full-length conv window write.
        skip_long_rows: Leave long rows to the chunked forward.
        symbolic_ring: Declare the ring length as a symbolic dimension.
        verify_width: The step's verify width, defaulting to ``block - 1``.
        merged_drafts: Drafts each row merged, defaulting to ``verify_width``.
        ragged_rows: Let a row hold fewer than ``K + 1`` tokens.

    Returns:
        Initial recurrent state, final pools and recurrence readouts.
    """
    batch = len(accepted)
    rng = np.random.default_rng(7)
    width = block - 1 if verify_width is None else verify_width
    lengths = [block] * batch if row_lengths is None else row_lengths
    if any(length != block for length in lengths[:-1]):
        raise ValueError("Every row before the last must be a full window")
    total = sum(lengths)
    qkv = _rand(rng, total, CONV_DIM)
    conv_weight = _rand(rng, CONV_DIM, CONV_KERNEL)
    decay = -np.abs(_rand(rng, total, NUM_V_HEADS))
    beta = np.abs(_rand(rng, total, NUM_V_HEADS))
    merged_offsets = np.cumsum([0, *lengths], dtype=np.uint32)
    slots = np.arange(batch, dtype=np.uint32)
    init_conv = _rand(rng, MAX_SLOTS, CONV_DIM, CONV_KERNEL - 1)
    init_rec = _rand(rng, MAX_SLOTS, NUM_V_HEADS, KEY_HEAD_DIM, VALUE_HEAD_DIM)

    # Host slicing keeps the reference independent of the graph replay plan.
    drafts_per_row = [width] * batch if merged_drafts is None else merged_drafts
    keep = [
        length - drafts + a
        for length, drafts, a in zip(
            lengths, drafts_per_row, accepted, strict=True
        )
    ]
    ref_rows = np.concatenate(
        [
            np.arange(start, start + n)
            for start, n in zip(merged_offsets[:-1], keep, strict=True)
        ]
    ).astype(np.int64)
    ref_offsets = np.concatenate([[0], np.cumsum(keep)]).astype(np.uint32)

    model = _model(
        block=block,
        replay_full_window=replay_full_window,
        verify_writes_conv_window=verify_writes_conv_window,
        skip_long_rows=skip_long_rows,
        symbolic_ring=symbolic_ring,
        verify_width=width,
        merged_drafts=merged_drafts is not None,
        ragged_rows=ragged_rows,
    )
    device = _device()

    def pool(values: np.ndarray) -> Buffer:
        return Buffer.from_numpy(np.ascontiguousarray(values)).to(device)

    buffers = {
        "live_conv": pool(init_conv),
        "live_rec": pool(init_rec),
        "ring": pool(
            np.full(
                (MAX_SLOTS, *_ring_row_shape(block)), RING_SENTINEL, np.float32
            )
        ),
        "ref_conv": pool(init_conv),
        "ref_rec": pool(init_rec),
    }
    readout, ref_readout = model.execute(
        pool(qkv),
        pool(conv_weight),
        pool(decay),
        pool(beta),
        pool(merged_offsets),
        pool(np.array(accepted, dtype=np.int64)),
        pool(slots),
        pool(ref_rows),
        pool(ref_offsets),
        *(
            [pool(np.array(merged_drafts, dtype=np.int64))]
            if merged_drafts is not None
            else []
        ),
        *buffers.values(),
    )
    buffers.update(readout=readout, ref_readout=ref_readout)
    result = {
        name: np.array(buf.to(CPU()).to_numpy())
        for name, buf in buffers.items()
    }
    result["init_rec"] = init_rec
    return result


def _assert_rolled_back(pools: dict[str, np.ndarray]) -> None:
    """Asserts both live pools match the reference replay exactly."""
    np.testing.assert_array_equal(pools["live_conv"], pools["ref_conv"])
    np.testing.assert_array_equal(pools["live_rec"], pools["ref_rec"])


def test_a_narrowed_step_verifies_a_row_of_k_drafts() -> None:
    """A row may merge K drafts on a narrowed step, so the state kernels
    read K there; the step's own width leaves the row uncommitted.
    Both arms stage the width by hand; the driver's rule is
    `test_sequential_per_row_width_is_k_once_drafts_pack`."""
    # Two rows spend a 2 x 4 budget: one keeps all K drafts, the other one.
    _assert_rolled_back(
        _run(
            [1, 0],
            row_lengths=[DFLASH2_BLOCK, 2],
            merged_drafts=[DFLASH2_BLOCK - 1, 1],
            skip_long_rows=True,
            ragged_rows=True,
            verify_width=DFLASH2_BLOCK - 1,
        )
    )
    narrow = _run(
        [1, 0],
        row_lengths=[DFLASH2_BLOCK, 2],
        merged_drafts=[DFLASH2_BLOCK - 1, 1],
        skip_long_rows=True,
        ragged_rows=True,
        verify_width=NARROWED_WIDTH,
    )
    np.testing.assert_array_equal(narrow["live_rec"][0], narrow["init_rec"][0])
    np.testing.assert_array_equal(narrow["live_rec"][1], narrow["ref_rec"][1])
    assert not np.array_equal(narrow["live_rec"][0], narrow["ref_rec"][0])


@pytest.mark.parametrize(
    ("block", "accepted"),
    [
        pytest.param(block, accepted, id=f"block{block}-{name}")
        for block in BLOCKS
        for accepted, name in (
            (0, "nothing-accepted-carries-window-slots"),
            (1, "one-accepted-carries-window-slots"),
            (2, "two-accepted-is-the-carry-boundary"),
            (3, "three-accepted-rebuilds-the-window"),
            (block - 1, "every-draft-accepted"),
        )
    ],
)
def test_the_block_rollback_lands_on_the_accepted_prefix(
    block: int, accepted: int
) -> None:
    """Checks the rollback matches the reference at each accepted length.

    Accepted lengths 0 and 1 carry window slots forward from the pool, and 2
    is the boundary.
    """
    _assert_rolled_back(_run([accepted], block=block))


@pytest.mark.parametrize("block", BLOCKS)
def test_each_request_rolls_back_to_its_own_length(block: int) -> None:
    """Checks four requests on both sides of the carry-forward boundary."""
    _assert_rolled_back(_run([block - 1, 3, 1, 0], block=block))


@pytest.mark.parametrize(
    "accepted",
    [
        pytest.param(0, id="nothing-accepted-carries-window-slots"),
        pytest.param(1, id="one-accepted-carries-window-slots"),
        pytest.param(3, id="three-accepted-rebuilds-the-window"),
        pytest.param(DFLASH2_BLOCK - 1, id="every-draft-accepted"),
    ],
)
def test_a_conv_window_written_by_a_plain_forward_is_detectable(
    accepted: int,
) -> None:
    """Checks a plain forward that writes the conv window breaks the conv
    rollback.

    The conv window differs only below ``CARRY_FORWARD_BELOW``, since longer
    lengths rebuild it from input rows. The recurrent pool matches, since
    the ring records the verify's conv output rather than the conv replay's.
    """
    pools = _run([accepted], verify_writes_conv_window=True)
    np.testing.assert_array_equal(pools["live_rec"], pools["ref_rec"])
    keep = 1 + accepted
    if keep < CARRY_FORWARD_BELOW:
        assert not np.array_equal(pools["live_conv"], pools["ref_conv"])
    else:
        np.testing.assert_array_equal(
            pools["live_conv"],
            pools["ref_conv"],
        )


def test_rolling_back_onto_the_whole_window_is_detectable() -> None:
    """Checks keeping every verified row differs from the reference."""
    pools = _run([3], replay_full_window=True)
    assert not np.array_equal(pools["live_conv"], pools["ref_conv"])
    assert not np.array_equal(pools["live_rec"], pools["ref_rec"])


@pytest.mark.parametrize("skip_long_rows", [False, True], ids=["plain", "skip"])
def test_mixed_verify_handles_long_rows(skip_long_rows: bool) -> None:
    block = 16
    lengths = [block, block + 1]
    pools = _run(
        [block - 1, 0],
        block=block,
        row_lengths=lengths,
        skip_long_rows=skip_long_rows,
    )
    np.testing.assert_array_equal(pools["ring"][1:], RING_SENTINEL)
    np.testing.assert_array_equal(pools["live_rec"][0], pools["ref_rec"][0])
    np.testing.assert_array_equal(
        pools["readout"][:block], pools["ref_readout"][:block]
    )
    if skip_long_rows:
        np.testing.assert_array_equal(
            pools["live_rec"][1], pools["init_rec"][1]
        )
        np.testing.assert_array_equal(pools["readout"][block:], 0)
    else:
        np.testing.assert_array_equal(pools["live_rec"][1], pools["ref_rec"][1])
        full = _run([block - 1, block - 1], block=block, row_lengths=lengths)
        np.testing.assert_array_equal(
            pools["readout"][block:], full["ref_readout"][block:]
        )


def test_symbolic_ring_rolls_back_to_the_accepted_prefix() -> None:
    _assert_rolled_back(_run([15], block=16, symbolic_ring=True))


def test_replay_rejects_a_long_row_before_a_full_window() -> None:
    with pytest.raises(ValueError, match="Every row before the last"):
        _run([0, 15], block=16, row_lengths=[17, 16])
