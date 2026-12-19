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
"""In-forward checkpoints in a Qwen3.5 speculative verify.

A mixed verify runs its decode rows (a token and ``K`` drafts) through the
verify ring and its prompt rows (a chunk and ``K`` trailing tokens no state
keeps) through the verify conv and ``kda_chunk_rows``; the fold then lands
the decode rows on their accepted prefix, here with rejected drafts left in
the ring. The batch runs twice, without and with checkpoint operands:

- The decode rows' outputs, window copies and folded states, and every pool
  row that takes no checkpoint and is no prompt row's, do not move.
- A prompt row's outputs before its first checkpoint do not move.
- Each prompt row's checkpoints, its outputs and its final state match, bit
  for bit, the chain of plain prefills cut at its checkpoints, each resumed
  from the one before.

The draft-free prefill a verify graph runs is the plain prefill these
references are, so it needs no case of its own.
"""

from __future__ import annotations

import max.driver as md
import numpy as np
import numpy.typing as npt
import pytest
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import (
    BufferType,
    DeviceRef,
    Graph,
    TensorType,
    TensorValue,
    ops,
)
from max.nn._graph_ops.state_space import (
    gated_delta_conv1d_fwd,
    gated_delta_conv1d_verify_fwd,
    gated_delta_recurrence_verify_ring_fwd,
    gated_delta_state_fold,
    has_blackwell_tcgen05,
    kda_chunk,
    kda_chunk_rows,
    verify_width_operand,
)
from max.pipelines.architectures.qwen3_5_modulev3.state_cache import (
    gated_delta_in_forward_checkpoints,
)

NK, NV, D = 2, 4, 128
CONV_DIM = 2 * NK * D + NV * D
KERNEL = 4
K = 3
RING_LEN = 4
RECORD = 416
"""A ring record: the raw key, then each value head's delta row and decay,
padded to 32 elements."""
SLOTS = 2
POOL_ROWS = 16
f32, bf16, u32, i32 = DType.float32, DType.bfloat16, DType.uint32, DType.int32

pytestmark = pytest.mark.skipif(
    md.accelerator_count() == 0 or not has_blackwell_tcgen05(),
    reason="the bt16 chain runs on SM100",
)


def _recurrent_inputs(
    conv_out: TensorValue,
    a: TensorValue,
    beta: TensorValue,
    a_log: TensorValue,
    dt: TensorValue,
) -> tuple[
    TensorValue,
    TensorValue,
    TensorValue,
    TensorValue,
    TensorValue,
    TensorValue,
    TensorValue,
]:
    q, k, v = ops.split(conv_out, [NK * D, NK * D, NV * D], axis=-1)
    q = ops.cast(ops.reshape(q, [-1, NK, D]), bf16)
    k = ops.cast(ops.reshape(k, [-1, NK, D]), bf16)
    v = ops.cast(ops.reshape(v, [-1, NV, D]), bf16)
    gpu = DeviceRef.GPU()
    ones = ops.constant(np.ones((1, 1, D), np.float32), f32, device=gpu)
    raw_gate = ops.reshape(a, [-1, NV, 1]) * ones
    dt_2d = ops.reshape(dt, [NV, 1]) * ops.constant(
        np.ones((1, D), np.float32), f32, device=gpu
    )
    return q, k, v, raw_gate, beta, a_log, dt_2d


def _common_types() -> list[TensorType | BufferType]:
    gpu = DeviceRef.GPU()
    return [
        TensorType(f32, ["T", CONV_DIM], device=gpu),
        TensorType(f32, [CONV_DIM, KERNEL], device=gpu),
        TensorType(f32, ["T", NV], device=gpu),
        TensorType(f32, ["T", NV], device=gpu),
        TensorType(f32, [NV], device=gpu),
        TensorType(f32, [NV], device=gpu),
        BufferType(bf16, [POOL_ROWS, CONV_DIM, KERNEL - 1], device=gpu),
        BufferType(bf16, [POOL_ROWS, NV, D, D], device=gpu),
        TensorType(u32, ["B"], device=gpu),
        TensorType(u32, ["B1"], device=gpu),
        TensorType(i32, ["B", SLOTS], device=gpu),
        TensorType(u32, ["B", SLOTS], device=gpu),
        TensorType(u32, ["B", SLOTS], device=gpu),
    ]


def _prefill_graph(session: InferenceSession) -> Model:
    """The plain prefill: conv, then the chunk recurrence, all rows -1."""
    with Graph("qwen_prefill", input_types=_common_types()) as g:
        qkv, w, a, beta, a_log, dt = (v.tensor for v in g.inputs[:6])
        conv_pool, rec_pool = g.inputs[6].buffer, g.inputs[7].buffer
        slots, offsets, tokens, conv_rows, rec_rows = (
            v.tensor for v in g.inputs[8:]
        )
        conv = ops.silu(
            gated_delta_conv1d_fwd(
                qkv,
                w,
                conv_pool,
                slots,
                offsets,
                checkpoint_tokens=tokens,
                # The plain conv reads a whole `[layers, batch, C]` table at
                # a CPU layer row: here, a one-layer table at row 0.
                checkpoint_rows=ops.reshape(
                    conv_rows, [1, conv_rows.shape[0], conv_rows.shape[1]]
                ),
                checkpoint_layer=ops.constant(0, u32, device=DeviceRef.CPU()),
            )
        )
        out = kda_chunk(
            *_recurrent_inputs(conv, a, beta, a_log, dt),
            ops.cast(offsets, i32),
            rec_pool,
            ops.cast(slots, i32),
            output_dtype=f32,
            gate_mode="original",
            beta_mode="probability",
            state_layout="K_FIRST",
            use_computebound=True,
            checkpoint_tokens=tokens,
            checkpoint_rows=rec_rows,
        )
        g.output(ops.reshape(out, [-1, NV * D]))
    return session.load(g)


def _verify_graph(session: InferenceSession, checkpoints: bool) -> Model:
    """A mixed verify at width ``K`` and its fold."""
    gpu = DeviceRef.GPU()
    types = _common_types() + [
        BufferType(f32, [POOL_ROWS, NK, RING_LEN, RECORD], device=gpu),
        TensorType(u32, ["B"], device=gpu),
        TensorType(u32, ["B"], device=gpu),
    ]
    with Graph(f"qwen_verify_{checkpoints}", input_types=types) as g:
        qkv, w, a, beta, a_log, dt = (v.tensor for v in g.inputs[:6])
        conv_pool, rec_pool = g.inputs[6].buffer, g.inputs[7].buffer
        slots, offsets = g.inputs[8].tensor, g.inputs[9].tensor
        tokens: TensorValue | None = None
        conv_rows: TensorValue | None = None
        rec_rows: TensorValue | None = None
        if checkpoints:
            tokens, conv_rows, rec_rows = (v.tensor for v in g.inputs[10:13])
        ring = g.inputs[13].buffer
        ring_slots, accepted = g.inputs[14].tensor, g.inputs[15].tensor
        vw = verify_width_operand(K)
        conv, window = gated_delta_conv1d_verify_fwd(
            qkv,
            w,
            conv_pool,
            slots,
            offsets,
            vw,
            rollback=False,
            checkpoint_tokens=tokens,
            checkpoint_rows=conv_rows,
        )
        conv = ops.silu(conv)
        # The ring's per-token decay, as the layer computes it.
        decay = ops.exp(-ops.exp(a_log) * ops.log(1.0 + ops.exp(a + dt)))
        ring_out = gated_delta_recurrence_verify_ring_fwd(
            conv,
            decay,
            beta,
            rec_pool,
            ring,
            slots,
            ring_slots,
            offsets,
            vw,
            skip_long_rows=True,
        )
        out = kda_chunk_rows(
            *_recurrent_inputs(conv, a, beta, a_log, dt),
            ops.cast(offsets, i32),
            rec_pool,
            ops.cast(slots, i32),
            ops.reshape(ring_out, [-1, NV, D]),
            vw,
            output_dtype=f32,
            gate_mode="original",
            beta_mode="probability",
            state_layout="K_FIRST",
            checkpoint_tokens=tokens,
            checkpoint_rows=rec_rows,
        )
        gated_delta_state_fold(
            rec_pool,
            ring,
            ops.unsqueeze(slots, 0),
            ops.unsqueeze(ring_slots, 0),
            accepted,
            vw,
        )
        g.output(ops.reshape(out, [-1, NV * D]), window)
    return session.load(g)


def _bf16_exact(
    rng: np.random.Generator, *shape: int, scale: float
) -> npt.NDArray[np.float32]:
    """Normal draws that round-trip through bf16, so a conv window stored
    in the bf16 pool holds the inputs bit for bit."""
    x = (rng.standard_normal(shape) * scale).astype(np.float32)
    bits = x.view(np.uint32) & np.uint32(0xFFFF0000)
    return bits.view(np.float32)


class _Case:
    def __init__(self) -> None:
        rng = np.random.default_rng(5)
        # Rows: decode, prompt (70 real tokens), decode, prompt (40).
        self.lens = [K + 1, 70 + K, K + 1, 40 + K]
        self.prompt = {1: 70, 3: 40}
        self.ck = {1: [16, 64], 3: [32, -1]}
        self.accepted = np.array([1, 0, 2, 0], np.uint32)
        total = sum(self.lens)
        self.qkv = _bf16_exact(rng, total, CONV_DIM, scale=1.0)
        self.w = rng.standard_normal((CONV_DIM, KERNEL)).astype(np.float32)
        self.a = (rng.standard_normal((total, NV)) * 0.3).astype(np.float32)
        self.beta = rng.uniform(0.05, 0.95, (total, NV)).astype(np.float32)
        self.a_log = rng.uniform(-1.2, 0.2, NV).astype(np.float32)
        self.dt = rng.uniform(-7.0, -3.5, NV).astype(np.float32)
        self.conv_pool = _bf16_exact(
            rng, POOL_ROWS, CONV_DIM, KERNEL - 1, scale=1.0
        )
        self.rec_pool = _bf16_exact(rng, POOL_ROWS, NV, D, D, scale=0.05)
        self.offsets = np.concatenate([[0], np.cumsum(self.lens)]).astype(
            np.uint32
        )
        self.slots = np.arange(len(self.lens), dtype=np.uint32)
        tokens = np.full((len(self.lens), SLOTS), -1, np.int32)
        for b, ts in self.ck.items():
            tokens[b] = ts
        self.tokens = tokens
        # Checkpoint (b, c) goes to pool row 8 + 2b + c.
        self.ck_rows = (
            8 + 2 * np.arange(len(self.lens))[:, None] + np.arange(SLOTS)
        ).astype(np.uint32)


def _bf16_buffer(x: npt.NDArray[np.float32], dev: md.Device) -> md.Buffer:
    """A bf16 device buffer holding ``x``, which must be bf16-exact."""
    bits = (x.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    return md.Buffer.from_numpy(bits).view(bf16).to(dev)


def _bf16_host(buf: md.Buffer) -> npt.NDArray[np.float32]:
    bits = buf.to(md.CPU()).view(DType.uint16).to_numpy().astype(np.uint32)
    return (bits << 16).view(np.float32)


def _dev(x: npt.NDArray[np.generic], dev: md.Device) -> md.Buffer:
    return md.Buffer.from_numpy(np.ascontiguousarray(x)).to(dev)


def test_a_verify_writes_its_prompt_rows_checkpoints() -> None:
    dev = md.Accelerator()
    session = InferenceSession(devices=[dev])
    c = _Case()
    verify = {ck: _verify_graph(session, ck) for ck in (False, True)}
    prefill = _prefill_graph(session)

    def run_verify(ck: bool) -> tuple[npt.NDArray[np.float32], ...]:
        conv_pool = _bf16_buffer(c.conv_pool, dev)
        rec_pool = _bf16_buffer(c.rec_pool, dev)
        ring = _dev(
            np.zeros((POOL_ROWS, NK, RING_LEN, RECORD), np.float32), dev
        )
        out, window = verify[ck].execute(
            _dev(c.qkv, dev),
            _dev(c.w, dev),
            _dev(c.a, dev),
            _dev(c.beta, dev),
            _dev(c.a_log, dev),
            _dev(c.dt, dev),
            conv_pool,
            rec_pool,
            _dev(c.slots, dev),
            _dev(c.offsets, dev),
            _dev(c.tokens, dev),
            _dev(c.ck_rows, dev),
            _dev(c.ck_rows, dev),
            ring,
            _dev(c.slots + 4, dev),
            _dev(c.accepted, dev),
        )
        return (
            out.to_numpy(),
            window.to_numpy(),
            _bf16_host(conv_pool),
            _bf16_host(rec_pool),
        )

    out_a, win_a, conv_a, rec_a = run_verify(False)
    out_b, win_b, conv_b, rec_b = run_verify(True)
    # The copy holds the decode rows; a prompt row's slot stays unwritten.
    for b in range(len(c.lens)):
        if b not in c.prompt:
            rows = slice(b * (K + 1), (b + 1) * (K + 1))
            np.testing.assert_array_equal(win_a[rows], win_b[rows])
    # Only the slots a row asks for take a write; an unused (-1) slot's
    # row must not move.
    ck_rows = {
        int(c.ck_rows[b][s])
        for b, ts in c.ck.items()
        for s, t in enumerate(ts)
        if t != -1
    }
    for row in range(POOL_ROWS):
        if row in ck_rows or row in c.prompt:
            continue
        np.testing.assert_array_equal(conv_a[row], conv_b[row], f"conv {row}")
        np.testing.assert_array_equal(rec_a[row], rec_b[row], f"state {row}")
    for b in range(len(c.lens)):
        lo = int(c.offsets[b])
        until = c.ck[b][0] if b in c.ck else c.lens[b]
        np.testing.assert_array_equal(
            out_a[lo : lo + until], out_b[lo : lo + until], f"row {b}"
        )

    # Each prompt row against the cut chain of plain prefills.
    for b, real in c.prompt.items():
        lo = int(c.offsets[b])
        cuts = [t for t in c.ck[b] if t != -1] + [real]
        conv_pool = _bf16_buffer(c.conv_pool, dev)
        rec_pool = _bf16_buffer(c.rec_pool, dev)
        none = np.full((1, SLOTS), -1, np.int32)
        start = 0
        for i, t in enumerate(cuts):
            piece = slice(lo + start, lo + t)
            (out_r,) = prefill.execute(
                _dev(c.qkv[piece], dev),
                _dev(c.w, dev),
                _dev(c.a[piece], dev),
                _dev(c.beta[piece], dev),
                _dev(c.a_log, dev),
                _dev(c.dt, dev),
                conv_pool,
                rec_pool,
                _dev(np.array([b], np.uint32), dev),
                _dev(np.array([0, t - start], np.uint32), dev),
                _dev(none, dev),
                _dev(np.zeros((1, SLOTS), np.uint32), dev),
                _dev(np.zeros((1, SLOTS), np.uint32), dev),
            )
            np.testing.assert_array_equal(
                out_r.to_numpy(), out_b[piece], f"row {b} tokens {start}..{t}"
            )
            want_row = b if t == real else int(c.ck_rows[b][i])
            np.testing.assert_array_equal(
                _bf16_host(rec_pool)[b], rec_b[want_row], f"row {b} state {t}"
            )
            np.testing.assert_array_equal(
                _bf16_host(conv_pool)[b], conv_b[want_row], f"row {b} conv {t}"
            )
            start = t


def test_a_b200_build_declares_verify_checkpoints() -> None:
    """With the closed-source kernels the cache sees ``kda_chunk`` before
    any graph exists, so a speculative graph declares its checkpoints."""
    assert gated_delta_in_forward_checkpoints(
        key_head_dim=D,
        value_head_dim=D,
        state_dtype=bf16,
        page_size=256,
        staged=False,
        speculative=True,
    )
