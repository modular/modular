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
"""The Kimi K3 KDA layer's in-forward checkpoints.

A plain forward given :class:`KdaLayerCheckpoints` runs the conv and
``kda_decode`` as their checkpoint ops: each requested checkpoint row of the
conv pool and of the recurrent pool must hold the window and the state a
cold forward over the row's first ``t`` tokens leaves, and every unrequested
row stays as it was. The cold forward packs fewer tokens, so its projection
GEMM rounds differently; the kernels' own tests hold the checkpoints to the
bit (``test_kda_decode_checkpoints.mojo``, ``test_gated_delta_conv1d.mojo``).
On gfx950 the bf16 build's batches take the chunk pipeline and the fp32
build's the token-serial kernel.

The layer's refusal of checkpoints under a verify binding runs on the CPU,
in ``test_kda_attention_verify_refusal.py``.
"""

from __future__ import annotations

import numpy as np
import pytest
from max.driver import Accelerator
from max.dtype import DType
from max.pipelines.architectures.kimi_k3_modulev3.layers.kda_attention import (
    KdaLayerCheckpoints,
    KimiK3KDAAttention,
)
from max.tensor import Tensor, default_device

HIDDEN = 64
NUM_HEADS = 2
CONV_KERNEL = 4
LENS = (96, 70)
TOKENS = ((32, 64), (64, -1))
"""Each row's checkpoint offsets, ``-1`` for an unused slot."""
SLOTS = len(TOKENS[0])
NUM_ROWS = len(LENS) * (1 + SLOTS)
"""The live rows, then a checkpoint row per (row, slot)."""
LAYERS = 3
LAYER = 1
"""The layer row of the checkpoint tables the layer under test reads."""
REL_TOL = 2e-2
"""A cold forward's GEMM retiles for its token count; see the docstring."""


def _layer(head_dim: int, dtype: DType) -> KimiK3KDAAttention:
    rng = np.random.default_rng(20261217)
    inner = NUM_HEADS * head_dim
    layer = KimiK3KDAAttention(
        hidden_size=HIDDEN,
        num_heads=NUM_HEADS,
        head_dim=head_dim,
        conv_kernel_size=CONV_KERNEL,
        gate_lower_bound=-5.0,
    )

    def weight(*shape: int) -> Tensor:
        arr = rng.standard_normal(shape) / np.sqrt(shape[-1])
        return Tensor(arr.astype(np.float32), dtype=DType.float32).cast(dtype)

    for name, rows, cols in (
        ("q_proj", inner, HIDDEN),
        ("k_proj", inner, HIDDEN),
        ("v_proj", inner, HIDDEN),
        ("g_proj", inner, HIDDEN),
        ("b_proj", NUM_HEADS, HIDDEN),
        ("f_a_proj", head_dim, HIDDEN),
        ("f_b_proj", inner, head_dim),
        ("o_proj", HIDDEN, inner),
    ):
        getattr(layer, name).weight = weight(rows, cols)
    conv = rng.standard_normal((3 * inner, CONV_KERNEL)) / 2
    layer.q_conv1d, layer.k_conv1d, layer.v_conv1d = (
        Tensor(
            part.reshape(inner, 1, CONV_KERNEL).astype(np.float32),
            dtype=DType.float32,
        )
        for part in np.split(conv, 3)
    )
    layer.a_log = Tensor(
        np.linspace(-1.0, 0.5, NUM_HEADS, dtype=np.float32),
        dtype=DType.float32,
    )
    layer.dt_bias = Tensor(
        rng.standard_normal(inner).astype(np.float32), dtype=DType.float32
    )
    layer.o_norm.weight = Tensor(
        np.ones(head_dim, dtype=np.float32), dtype=DType.float32
    )
    return layer


def _run(
    head_dim: int,
    dtype: DType,
    x: np.ndarray,
    lens: tuple[int, ...],
    tokens: tuple[tuple[int, ...], ...] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Runs ``x`` as rows of ``lens`` in pool rows ``0..``, from zeroed
    pools, with ``tokens`` checkpoints into rows ``len(lens) + b * SLOTS +
    c``; returns the conv and recurrent pools, as float32."""
    inner = NUM_HEADS * head_dim
    with default_device(Accelerator()):
        layer = _layer(head_dim, dtype)
        conv_pool = Tensor.zeros(
            [NUM_ROWS, 3 * inner, CONV_KERNEL - 1], dtype=dtype
        )
        state_pool = Tensor.zeros(
            [NUM_ROWS, NUM_HEADS, head_dim, head_dim], dtype=DType.float32
        )
        rows = Tensor(np.arange(len(lens), dtype=np.uint32), dtype=DType.uint32)
        offsets = np.cumsum([0, *lens]).astype(np.uint32)
        checkpoints = None
        if tokens is not None:
            ck_rows = len(lens) + np.arange(len(lens) * SLOTS, dtype=np.uint32)
            # The leaf's whole table, read at the layer's row: another
            # layer's row points at a live row, which a wrong read would
            # overwrite and leave the checkpoint rows empty.
            table = np.zeros((LAYERS, len(lens), SLOTS), dtype=np.uint32)
            table[LAYER] = ck_rows.reshape(len(lens), SLOTS)
            ck_rows_t = Tensor(table, dtype=DType.uint32)
            checkpoints = KdaLayerCheckpoints(
                tokens=Tensor(
                    np.asarray(tokens, dtype=np.int32), dtype=DType.int32
                ),
                conv_rows=ck_rows_t,
                recurrent_rows=ck_rows_t,
                layer=LAYER,
            )
        layer(
            Tensor(x, dtype=DType.float32).cast(dtype),
            conv_pool,
            rows,
            state_pool,
            rows,
            Tensor(offsets, dtype=DType.uint32),
            checkpoints=checkpoints,
        )
        return (
            conv_pool.cast(DType.float32).to_numpy(),
            state_pool.to_numpy(),
        )


def _rel(got: np.ndarray, want: np.ndarray) -> float:
    scale = max(float(np.max(np.abs(want))), 1e-12)
    return float(np.max(np.abs(got - want))) / scale


@pytest.mark.compile_on_gpu("the checkpoint ops mutate their pools in place")
@pytest.mark.parametrize(
    ("head_dim", "dtype"), [(128, DType.bfloat16), (32, DType.float32)]
)
def test_checkpoint_rows_hold_the_cold_forwards_state(
    head_dim: int, dtype: DType
) -> None:
    rng = np.random.default_rng(7)
    x = rng.standard_normal((sum(LENS), HIDDEN)).astype(np.float32)
    conv, state = _run(head_dim, dtype, x, LENS, TOKENS)
    start = 0
    for b, (length, row_tokens) in enumerate(zip(LENS, TOKENS, strict=True)):
        for c, t in enumerate(row_tokens):
            row = len(LENS) + b * SLOTS + c
            if t == -1:
                assert not conv[row].any() and not state[row].any(), (
                    f"unrequested checkpoint row {row} was written"
                )
                continue
            cold_conv, cold_state = _run(
                head_dim, dtype, x[start : start + t], (t,), None
            )
            assert state[row].any(), f"row {b} checkpoint at {t} is empty"
            assert _rel(state[row], cold_state[0]) < REL_TOL, (
                f"row {b} state checkpoint at {t}"
            )
            assert _rel(conv[row], cold_conv[0]) < REL_TOL, (
                f"row {b} conv checkpoint at {t}"
            )
        start += length
