# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Graph-level gate for the QAIC `gated_delta_recurrence_fwd` registration."""

from __future__ import annotations

import numpy as np
import pytest
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops

_EPS = 1e-6
_MAX_SLOTS = 4
_SEQ_LENS = [3, 1, 5]
_SLOTS = [2, 0, 3]


def _graph(kd: int, vd: int, nk: int, nv: int, dev: DeviceRef) -> Graph:
    conv_dim = 2 * nk * kd + nv * vd
    input_types = [
        TensorType(DType.float32, ["total", conv_dim], device=dev),
        TensorType(DType.float32, ["total", nv], device=dev),
        TensorType(DType.float32, ["total", nv], device=dev),
        BufferType(DType.float32, [_MAX_SLOTS, nv, kd, vd], device=dev),
        TensorType(DType.uint32, ["batch"], device=dev),
        TensorType(DType.uint32, ["batch_p1"], device=dev),
    ]
    with Graph(
        f"qaic_gdn_recurrence_kd{kd}_vd{vd}",
        input_types=input_types,
    ) as graph:
        qkv, decay, beta, state, slots, roff = graph.inputs
        out = ops.inplace_custom(
            "gated_delta_recurrence_fwd",
            device=dev,
            values=[
                qkv.tensor,
                decay.tensor,
                beta.tensor,
                state.buffer,
                slots.tensor,
                roff.tensor,
            ],
            out_types=[
                TensorType(DType.float32, ["total", nv * vd], device=dev)
            ],
        )[0].tensor
        graph.output(out)
    return graph


def _reference(
    qkv: np.ndarray,
    decay: np.ndarray,
    beta: np.ndarray,
    state: np.ndarray,
    kd: int,
    vd: int,
    nk: int,
    nv: int,
) -> tuple[np.ndarray, np.ndarray]:
    key_dim = nk * kd
    ratio = nv // nk
    out = np.zeros((qkv.shape[0], nv * vd))
    state = state.astype(np.float64).copy()
    t0 = 0
    for seq_len, slot in zip(_SEQ_LENS, _SLOTS, strict=True):
        for h in range(nv):
            kh = h // ratio
            s = state[slot, h]
            for t in range(t0, t0 + seq_len):
                q = qkv[t, kh * kd : (kh + 1) * kd].astype(np.float64)
                k = qkv[t, key_dim + kh * kd : key_dim + (kh + 1) * kd].astype(
                    np.float64
                )
                v = qkv[t, 2 * key_dim + h * vd : 2 * key_dim + (h + 1) * vd]
                q_factor = 1 / np.sqrt(q @ q + _EPS) / np.sqrt(kd)
                k_inv = 1 / np.sqrt(k @ k + _EPS)
                s *= decay[t, h]
                kv_mem = (k @ s) * k_inv
                delta = beta[t, h] * (v - kv_mem)
                s += np.outer(k, delta * k_inv)
                out[t, h * vd : (h + 1) * vd] = (q @ s) * q_factor
        t0 += seq_len
    return out, state


@pytest.mark.parametrize(
    ("kd", "vd", "nk", "nv"),
    [(128, 128, 2, 4), (64, 64, 1, 2)],
    ids=["kd128_vd128", "kd64_vd64"],
)
def test_qaic_gdn_recurrence_reads_head_dims_from_state(
    kd: int, vd: int, nk: int, nv: int
) -> None:
    """The registration specializes on the state pool's static head dims."""
    rng = np.random.default_rng(7)
    total = sum(_SEQ_LENS)
    conv_dim = 2 * nk * kd + nv * vd
    qkv = (0.8 * rng.standard_normal((total, conv_dim))).astype(np.float32)
    decay = rng.uniform(0.81, 0.99, (total, nv)).astype(np.float32)
    beta = rng.uniform(0.1, 0.9, (total, nv)).astype(np.float32)
    state = (0.1 * rng.standard_normal((_MAX_SLOTS, nv, kd, vd))).astype(
        np.float32
    )
    slots = np.array(_SLOTS, dtype=np.uint32)
    roff = np.concatenate([[0], np.cumsum(_SEQ_LENS)]).astype(np.uint32)

    dev = Accelerator(0)
    session = InferenceSession(devices=[dev])
    model = session.load(_graph(kd, vd, nk, nv, DeviceRef.from_device(dev)))
    state_buf = Buffer.from_numpy(state.copy()).to(dev)
    args = (
        [Buffer.from_numpy(a).to(dev) for a in (qkv, decay, beta)]
        + [state_buf]
        + [Buffer.from_numpy(a).to(dev) for a in (slots, roff)]
    )
    got = model.execute(*args)[0].to_numpy()

    want_out, want_state = _reference(qkv, decay, beta, state, kd, vd, nk, nv)
    out_err = np.abs(got - want_out).max()
    state_err = np.abs(state_buf.to_numpy() - want_state).max()
    assert out_err <= 1e-3 * max(1.0, np.abs(want_out).max()), out_err
    assert state_err <= 1e-3 * max(1.0, np.abs(want_state).max()), state_err
