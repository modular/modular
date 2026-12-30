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
"""The registered checkpoint ops of one Mamba layer, as the model runs them.

Each case runs the layer's conv and scan three ways on copies of one pool:
plain, with in-forward checkpoints, and, for each checkpoint, a plain forward
over the row's first ``t`` tokens. The kernel tests call the kernels with
their own ``Checkpoints``; this runs the registered ops, so it covers their
host dispatch and operand wiring:

- the ``_rows`` ops a DSpark graph runs, at verify width ``K`` and at 0;
- the plain ops a graph without a drafter runs;
- a decode-only and a verify-only launch, which run the plain scan, one of
  them with a request the scan must ignore (the layer's conv traps on it);
- a prefill row that takes the chunked or the serial checkpoint kernel by its
  length.

Checked:

- The checkpoint launch's outputs and every pool row but the checkpoint rows
  equal the plain launch's, bit for bit.
- Each checkpoint equals the state of the forward cut at ``t``, bit for bit.
"""

from __future__ import annotations

from dataclasses import dataclass

import max.driver as md
import numpy as np
import pytest
import torch
from max.driver import Accelerator, accelerator_count
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import (
    BufferType,
    BufferValue,
    DeviceRef,
    Graph,
    TensorType,
    TensorValue,
    ops,
)
from max.nn._graph_ops.state_space import (
    causal_conv1d_varlen_fwd,
    causal_conv1d_varlen_fwd_rows,
    mamba2_ssd_chunk_scan_varlen_fwd_inplace,
    mamba2_ssd_chunk_scan_varlen_fwd_inplace_rows,
    verify_width_operand,
)
from max.pipelines.architectures.nemotron_h_modulev3.state_rollback import (
    verify_update_state,
)

_NHEADS = 8
_HEAD_DIM = 64
_NGROUPS = 2
_DSTATE = 128
_WIDTH = 4
_INTERMEDIATE = _NHEADS * _HEAD_DIM
_CONV_DIM = _INTERMEDIATE + 2 * _NGROUPS * _DSTATE
_PROJECTED = _INTERMEDIATE + _CONV_DIM + _NHEADS
_SLOTS = 16
_C = 2
_LAYERS = 2
_LAYER = 1


def _layer(
    projected: TensorValue,
    weights: list[TensorValue],
    conv_pool: BufferValue,
    ssm_pool: BufferValue,
    offsets: TensorValue,
    rows: TensorValue,
    update_state: TensorValue,
    verify_width: TensorValue | None,
    checkpoints: tuple[TensorValue, TensorValue, TensorValue, TensorValue]
    | None = None,
    conv_checkpoints: bool = True,
) -> TensorValue:
    """One Mamba layer's conv and scan; the ``_rows`` ops with a width.

    With ``conv_checkpoints`` false only the scan takes the checkpoints.
    """
    A, dt_bias, conv_bias, D, conv_weight = weights
    device = projected.device
    has_initial_state = ops.constant(
        True, DType.bool, device=device
    ).broadcast_to([rows.shape[1]])
    tokens = conv_rows = ssm_rows = layer = None
    if checkpoints is not None:
        tokens, conv_rows, ssm_rows, layer = checkpoints
    conv_tokens = tokens if conv_checkpoints else None
    conv_layer = layer if conv_checkpoints else None
    if not conv_checkpoints:
        conv_rows = None
    conv_in = projected[:, _INTERMEDIATE : _INTERMEDIATE + _CONV_DIM]
    if verify_width is None:
        convolved = causal_conv1d_varlen_fwd(
            conv_in,
            conv_weight,
            conv_bias,
            conv_pool,
            offsets,
            rows,
            has_initial_state,
            channels_last=True,
            update_state=update_state,
            checkpoint_tokens=conv_tokens,
            checkpoint_rows=conv_rows,
            layer=conv_layer,
        )
    else:
        convolved = causal_conv1d_varlen_fwd_rows(
            conv_in,
            conv_weight,
            conv_bias,
            conv_pool,
            offsets,
            rows,
            has_initial_state,
            update_state,
            verify_width,
            channels_last=True,
            checkpoint_tokens=conv_tokens,
            checkpoint_rows=conv_rows,
            layer=conv_layer,
        )
    group_dim = _NGROUPS * _DSTATE
    x, B, C = ops.split(
        convolved, [_INTERMEDIATE, group_dim, group_dim], axis=1
    )
    x = ops.reshape(x, [-1, _NHEADS, _HEAD_DIM])
    B = ops.reshape(B, [-1, _NGROUPS, _DSTATE])
    C = ops.reshape(C, [-1, _NGROUPS, _DSTATE])
    dt = projected[:, _INTERMEDIATE + _CONV_DIM :]
    if verify_width is None:
        return mamba2_ssd_chunk_scan_varlen_fwd_inplace(
            x=x,
            dt=dt,
            A=A,
            B=B,
            C=C,
            D=D,
            dt_bias=dt_bias,
            ssm_pool=ssm_pool,
            query_start_loc=offsets,
            has_initial_state=has_initial_state,
            cache_indices=rows,
            update_state=update_state,
            xbc=convolved,
            checkpoint_tokens=tokens,
            checkpoint_rows=ssm_rows,
            layer=layer,
        )
    return mamba2_ssd_chunk_scan_varlen_fwd_inplace_rows(
        x=x,
        dt=dt,
        A=A,
        B=B,
        C=C,
        D=D,
        dt_bias=dt_bias,
        ssm_pool=ssm_pool,
        query_start_loc=offsets,
        has_initial_state=has_initial_state,
        cache_indices=rows,
        update_state=update_state,
        xbc=convolved,
        verify_width=verify_width,
        checkpoint_tokens=tokens,
        checkpoint_rows=ssm_rows,
        layer=layer,
    )


@dataclass(frozen=True)
class _Graph:
    """Which ops a graph runs."""

    rows_ops: bool
    """The ``_rows`` ops with a verify width, as a DSpark graph runs them;
    else the plain ops, as a graph without a drafter does."""
    conv_checkpoints: bool = True
    """Whether the conv takes the checkpoints too, or only the scan."""


_GRAPHS = {
    "rows": _Graph(rows_ops=True),
    "plain": _Graph(rows_ops=False),
    "rows_scan_only": _Graph(rows_ops=True, conv_checkpoints=False),
}


def _build_graph(device: DeviceRef, kind: _Graph) -> Graph:
    conv_pool = BufferType(
        DType.bfloat16, [_SLOTS, _CONV_DIM, _WIDTH - 1], device=device
    )
    ssm_pool = BufferType(
        DType.float32, [_SLOTS, _NHEADS, _HEAD_DIM, _DSTATE], device=device
    )
    with Graph(
        "nemotron_h_checkpoint_ops_"
        + next(name for name, g in _GRAPHS.items() if g == kind),
        input_types=[
            *([conv_pool, ssm_pool] * 3),
            TensorType(DType.bfloat16, ["tokens", _PROJECTED], device),
            TensorType(DType.int64, ["batch", "k"], device),
            TensorType(DType.int32, ["offsets"], device),
            TensorType(DType.uint32, [1, "batch"], device),
            TensorType(DType.int32, ["batch", _C], device),
            TensorType(DType.uint32, [_LAYERS, "batch", _C], device),
            TensorType(DType.uint32, [_LAYERS, "batch", _C], device),
            TensorType(DType.int64, ["cut_tokens"], device),
            TensorType(DType.int32, ["cut_offsets"], device),
            TensorType(DType.uint32, [1, "cut_batch"], device),
            TensorType(DType.bfloat16, [_NHEADS], device),
            TensorType(DType.bfloat16, [_NHEADS], device),
            TensorType(DType.bfloat16, [_CONV_DIM], device),
            TensorType(DType.bfloat16, [_NHEADS], device),
            TensorType(DType.bfloat16, [_CONV_DIM, _WIDTH], device),
        ],
    ) as graph:
        pools = [v.buffer for v in graph.inputs[:6]]
        (
            projected,
            drafts,
            offsets,
            rows,
            tokens,
            conv_ckpt,
            ssm_ckpt,
            cut_tokens,
            cut_offsets,
            cut_rows,
        ) = (v.tensor for v in graph.inputs[6:16])
        weights = [v.tensor for v in graph.inputs[16:]]
        k = drafts.shape[1]
        batch = rows.shape[1]
        verify_width: TensorValue | None = None
        if kind.rows_ops:
            verify_width = verify_width_operand(k)
            update_state = verify_update_state(k, batch, device)
        else:
            update_state = ops.constant(
                True, DType.bool, device=device
            ).broadcast_to([batch])
        layer = ops.constant(_LAYER, DType.uint32, device=DeviceRef.CPU())
        plain = _layer(
            projected,
            weights,
            pools[0],
            pools[1],
            offsets,
            rows,
            update_state,
            verify_width,
        )
        checkpointed = _layer(
            projected,
            weights,
            pools[2],
            pools[3],
            offsets,
            rows,
            update_state,
            verify_width,
            (tokens, conv_ckpt, ssm_ckpt, layer),
            conv_checkpoints=kind.conv_checkpoints,
        )
        # Main's plain forward over each prefix, every row updating.
        cut_batch = cut_rows.shape[1]
        _layer(
            ops.gather(projected, cut_tokens, axis=0),
            weights,
            pools[4],
            pools[5],
            cut_offsets,
            cut_rows,
            ops.constant(True, DType.bool, device=device).broadcast_to(
                [cut_batch]
            ),
            None,
        )
        graph.output(plain, checkpointed)
    return graph


def _bf16(array: np.ndarray, device: md.Device) -> md.Buffer:
    return md.Buffer.from_dlpack(
        torch.from_numpy(array).to(torch.bfloat16).contiguous()
    ).to(device)


def _host(buffer: md.Buffer) -> np.ndarray:
    return torch.from_dlpack(buffer.to(md.CPU())).float().numpy()


@pytest.fixture(scope="module")
def models() -> dict[str, Model]:
    # Every graph compiles before any device buffer exists, so
    # `precompile_mefs` records them all.
    session = InferenceSession(devices=[Accelerator()])
    return {
        name: session.load(_build_graph(DeviceRef.GPU(), kind))
        for name, kind in _GRAPHS.items()
    }


@dataclass(frozen=True)
class _Case:
    graph: str
    """The `_GRAPHS` entry the case runs."""
    k: int
    """The verify width; 0 for the plain ops."""
    lens: list[int]
    """Each row's tokens. A row longer than ``k + 1`` is a prefill row."""
    ckpts: list[int]
    """The checkpoints of the first prefill row, in its real tokens, or, with
    no prefill row, requests on row 0 the scan must ignore."""


_CASES: dict[str, _Case] = {
    # A decode-only step: every row one token, so the scan runs plain.
    "decode": _Case("rows", 0, [1, 1, 1, 1], []),
    # A verify-only step: every row K + 1 tokens.
    "verify": _Case("rows", 3, [4, 4, 4], []),
    # Decode-only and verify-only launches with a request: the scan skips
    # the check and runs plain, so it writes no checkpoint and no trap.
    "decode_scan_request": _Case("rows_scan_only", 0, [1, 1, 1], [1]),
    "verify_scan_request": _Case("rows_scan_only", 3, [4, 4, 4], [2, 3]),
    # A prefill row the chunked scan owns beside verify rows; one
    # checkpoint inside a chunk, one at a chunk end.
    "mixed_chunked": _Case("rows", 3, [4, 1300 + 3, 4], [640, 1024]),
    # A short prefill row the serial checkpoint scan runs.
    "mixed_serial": _Case("rows", 3, [4, 40 + 3, 4], [2, 17]),
    # Verify width 0: prefill rows write their final state beside their
    # checkpoints, a decode row beside them. Each launch stays on one side of
    # the 512-token chunked threshold with its cut forward, since the two
    # scans round differently.
    "width0_serial": _Case("rows", 0, [40, 300, 1], [1, 33]),
    "width0_chunked": _Case("rows", 0, [1, 1300, 40], [256, 700]),
    # The plain ops, as a graph without a drafter runs them.
    "plain_serial": _Case("plain", 0, [40, 1, 1], [2, 17]),
    "plain_chunked": _Case("plain", 0, [1, 1300, 40], [640, 1024]),
}


@pytest.mark.skipif(accelerator_count() == 0, reason="Requires GPU")
@pytest.mark.parametrize("case", sorted(_CASES))
def test_checkpoint_ops_match_plain_and_cut(
    models: dict[str, Model], case: str
) -> None:
    spec = _CASES[case]
    model = models[spec.graph]
    k, lens, ckpts = spec.k, spec.lens, spec.ckpts
    device = model.input_devices[0]
    rng = np.random.default_rng(11)
    batch = len(lens)
    total = sum(lens)
    offsets = np.cumsum([0, *lens]).astype(np.int32)
    slots = np.arange(batch, dtype=np.uint32)
    prefill = [b for b, n in enumerate(lens) if n > k + 1]
    # With no prefill row the requests go to row 0, and the scan ignores
    # them: no cut forward, and the checkpoint rows stay as they were.
    written = bool(prefill)
    owner = prefill[0] if prefill else 0

    tokens = np.full((batch, _C), -1, dtype=np.int32)
    ckpt_rows = np.zeros((_LAYERS, batch, _C), dtype=np.uint32)
    # Other layers' rows name the row's own slot: a misread would overwrite
    # its live state.
    ckpt_rows[:] = slots[None, :, None]
    cut_tokens: list[int] = []
    cut_offsets = [0]
    cut_slots: list[int] = []
    for c, t in enumerate(ckpts):
        tokens[owner, c] = t
        ckpt_rows[_LAYER, owner, c] = 8 + c
        if written:
            start = int(offsets[owner])
            cut_tokens.extend(range(start, start + t))
            cut_offsets.append(len(cut_tokens))
            cut_slots.append(12 + c)
    if not cut_slots:
        # One token of row 0 into a spare slot keeps the cut arm's shapes
        # non-empty; nothing reads it.
        cut_tokens, cut_offsets, cut_slots = [0], [0, 1], [15]

    conv = rng.standard_normal((_SLOTS, _CONV_DIM, _WIDTH - 1)).astype(
        np.float32
    )
    ssm = rng.standard_normal((_SLOTS, _NHEADS, _HEAD_DIM, _DSTATE)).astype(
        np.float32
    )
    for c in range(len(ckpts)):
        conv[12 + c] = conv[owner]
        ssm[12 + c] = ssm[owner]
    conv = torch.from_numpy(conv).to(torch.bfloat16).float().numpy()
    pools: list[md.Buffer] = []
    for _ in range(3):
        pools.append(_bf16(conv, device))
        pools.append(md.Buffer.from_numpy(ssm.copy()).to(device))

    projected = 0.5 * rng.standard_normal((total, _PROJECTED))
    weights = [
        _bf16(-(0.5 + rng.uniform(size=_NHEADS)), device),
        _bf16(0.3 * rng.standard_normal(_NHEADS), device),
        _bf16(0.1 * rng.standard_normal(_CONV_DIM), device),
        _bf16(rng.standard_normal(_NHEADS), device),
        _bf16(0.5 * rng.standard_normal((_CONV_DIM, _WIDTH)), device),
    ]
    plain, checkpointed = model.execute(
        *pools,
        _bf16(projected, device),
        md.Buffer.from_numpy(np.zeros((batch, k), dtype=np.int64)).to(device),
        md.Buffer.from_numpy(offsets).to(device),
        md.Buffer.from_numpy(slots[None, :].copy()).to(device),
        md.Buffer.from_numpy(tokens).to(device),
        md.Buffer.from_numpy(ckpt_rows).to(device),
        md.Buffer.from_numpy(ckpt_rows.copy()).to(device),
        md.Buffer.from_numpy(np.asarray(cut_tokens, dtype=np.int64)).to(device),
        md.Buffer.from_numpy(np.asarray(cut_offsets, dtype=np.int32)).to(
            device
        ),
        md.Buffer.from_numpy(np.asarray([cut_slots], dtype=np.uint32)).to(
            device
        ),
        *weights,
    )
    np.testing.assert_array_equal(_host(checkpointed), _host(plain))
    host = [_host(p) for p in pools]
    ckpt_slots = {8 + c for c in range(len(ckpts))} if written else set()
    for slot in range(_SLOTS):
        if slot in ckpt_slots:
            continue
        np.testing.assert_array_equal(host[2][slot], host[0][slot])
        np.testing.assert_array_equal(host[3][slot], host[1][slot])
    for c in range(len(ckpts) if written else 0):
        np.testing.assert_array_equal(host[2][8 + c], host[4][12 + c])
        np.testing.assert_array_equal(host[3][8 + c], host[5][12 + c])
