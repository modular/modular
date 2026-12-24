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
operands -- so the pools compare exactly, save a gfx950 prompt row, whose
launch splits its tokens by the step's row count and is graded on that
pipeline's chunk tolerance. The layer runs at GLM-5.3-Flash's geometries: 8
heads a device, where the prompt row takes the split prefill, and 32, where it
takes the fused kernel. On gfx950 both take its chunk pipeline.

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
from max.driver import (
    CPU,
    Accelerator,
    Buffer,
    accelerator_api,
    accelerator_architecture_name,
    accelerator_count,
)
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


def _is_gfx950_gpu() -> bool:
    """Checks if the accelerator is AMD gfx950 (MI355X)."""
    # The architecture query raises on a host without an accelerator.
    return (
        accelerator_count() > 0
        and accelerator_api() == "hip"
        and accelerator_architecture_name().startswith("gfx950")
    )


# 8 heads takes B200's split prefill and 32 its fused kernel; gfx950 the
# chunk pipeline at both. `_compile`'s cache keeps every case's graphs resident.
HEAD_COUNTS = (8, 32)
NUM_DRAFTS = 5
WINDOW = NUM_DRAFTS + 1
PROMPT_TOKENS = 40
SEGMENT_SPLIT_TOKENS = 4096
"""Prompt tokens past the point where the mixed step's launch splits it."""

# The bounds the gfx950 chunk pipeline is held to against a standalone
# prefill, as `test_kda_chunk_prefill.py` holds it.
REL_RMSE_TOL = 5e-3
MAX_ABS_TOL = 1e-2


def _assert_close(actual: np.ndarray, desired: np.ndarray, what: str) -> None:
    """Asserts ``actual`` is within the gfx950 chunk pipeline's tolerance."""
    actual64 = actual.astype(np.float64)
    desired64 = desired.astype(np.float64)
    rel_rmse = np.sqrt(np.mean((actual64 - desired64) ** 2)) / (
        np.sqrt(np.mean(desired64**2)) + 1e-8
    )
    assert rel_rmse < REL_RMSE_TOL, f"{what}: rel_rmse={rel_rmse:.3e}"
    max_abs = float(np.abs(actual64 - desired64).max())
    assert max_abs < MAX_ABS_TOL, f"{what}: max_abs={max_abs:.3e}"


# Rows A, B (the prompt row) and C, distinct per leaf. C accepts every draft,
# so the fold advances it by its whole window.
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
    _check_mixed_step(heads, PROMPT_TOKENS)


@pytest.mark.skipif(
    not _is_gfx950_gpu(),
    reason="the gfx950 chunk pipeline splits by the step's row count",
)
@pytest.mark.parametrize("heads", [32])
def test_a_prompt_across_the_segment_split_lands_where_its_step_does(
    heads: int,
) -> None:
    """A prompt past the point where the launch splits it into segments.

    The mixed step passes a row table with empty decode rows, which moves the
    launcher's average-chunks rule across its threshold; the standalone
    prefill passes one sequence.
    """
    _check_mixed_step(heads, SEGMENT_SPLIT_TOKENS)


def _check_mixed_step(heads: int, prompt_tokens: int) -> None:
    _compile(True, heads)
    _compile(False, heads)
    lengths = [WINDOW, prompt_tokens + NUM_DRAFTS, WINDOW]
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
    prompt_x = x[starts[1] : starts[1] + prompt_tokens]
    prompt = _run(prompt_x, [prompt_tokens], [1], apart_pools, False, heads)

    conv_after = mixed_pools["conv"].to(CPU()).to_numpy()
    conv_apart = apart_pools["conv"].to(CPU()).to_numpy()
    rec_after = mixed_pools["recurrent"].to(CPU()).to_numpy()
    rec_apart = apart_pools["recurrent"].to(CPU()).to_numpy()
    ring_after = mixed_pools["ring"].to(CPU()).to_numpy()
    ring_apart = apart_pools["ring"].to(CPU()).to_numpy()

    # The conv window is the verify's own in both steps; the recurrent pool
    # differs only where the prompt row commits it through its own route.
    np.testing.assert_array_equal(
        conv_after, conv_apart, err_msg="the conv pool"
    )
    on_gfx950 = _is_gfx950_gpu()
    prompt_slot = RECURRENT_ROWS[1]
    for slot in range(rec_after.shape[0]):
        if slot == prompt_slot and on_gfx950:
            _assert_close(
                rec_after[slot], rec_apart[slot], "the prompt row's state"
            )
        else:
            np.testing.assert_array_equal(
                rec_after[slot],
                rec_apart[slot],
                err_msg=f"recurrent slot {slot}",
            )
    # The decode rows' readouts differ only through ``o_proj``, whose GEMM
    # fixes its accumulation order from the row count; the rest is exact.
    mixed_decode = np.concatenate(
        [mixed[starts[0] : starts[1]], mixed[starts[2] : starts[3]]]
    )
    if on_gfx950:
        np.testing.assert_allclose(
            mixed_decode,
            decode,
            rtol=1e-5,
            atol=1e-6,
            equal_nan=False,
            err_msg="the decode rows' readouts",
        )
    else:
        np.testing.assert_array_equal(
            mixed_decode, decode, err_msg="the decode rows' readouts"
        )
    if on_gfx950:
        # The gfx950 chunk pipeline splits the prompt row's tokens into
        # segments from the step's row count, so its readout reassociates.
        _assert_close(
            mixed[starts[1] : starts[1] + prompt_tokens],
            prompt,
            "the prompt row's readouts",
        )
    else:
        np.testing.assert_array_equal(
            mixed[starts[1] : starts[1] + prompt_tokens],
            prompt,
            err_msg="the prompt row's readouts",
        )
    np.testing.assert_array_equal(
        mixed[starts[1] + prompt_tokens : starts[2]],
        np.zeros((NUM_DRAFTS, HIDDEN), dtype=np.float32),
        err_msg="the prompt row's draft readouts",
    )
    # The decode rows record into their own ring rows on either route; the
    # prompt row records nothing and the ring keeps its zeros.
    for b in (0, 2):
        np.testing.assert_array_equal(
            ring_after[RING_ROWS[b], :, :WINDOW],
            ring_apart[RING_ROWS[b], :, :WINDOW],
            err_msg=f"ring row {RING_ROWS[b]}",
        )
    np.testing.assert_array_equal(
        ring_after[RING_ROWS[1]],
        0.0,
        err_msg="the prompt row's ring",
    )
