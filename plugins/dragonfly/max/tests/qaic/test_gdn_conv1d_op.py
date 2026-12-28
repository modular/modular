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
"""Graph-level gate for the QAIC `gated_delta_conv1d_fwd` registration."""

from __future__ import annotations

import numpy as np
import pytest
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops

_MAX_SLOTS = 5
# A prefill, a decode step, an empty sequence, and one shorter than the
# window at kernel_size 4, each on its own pool slot out of order.
_SEQ_LENS = [6, 1, 0, 2]
_SLOTS = [3, 0, 4, 1]


def _graph(
    kernel_size: int, conv_dim: int, write_state: bool, dev: DeviceRef
) -> Graph:
    input_types = [
        TensorType(DType.float32, ["total", conv_dim], device=dev),
        TensorType(DType.float32, [conv_dim, kernel_size], device=dev),
        BufferType(
            DType.float32, [_MAX_SLOTS, conv_dim, kernel_size - 1], device=dev
        ),
        TensorType(DType.uint32, ["batch"], device=dev),
        TensorType(DType.uint32, ["batch_p1"], device=dev),
    ]
    with Graph(
        f"qaic_gdn_conv1d_k{kernel_size}_c{conv_dim}_w{int(write_state)}",
        input_types=input_types,
    ) as graph:
        qkv, weight, state, slots, roff = graph.inputs
        out = ops.inplace_custom(
            "gated_delta_conv1d_fwd",
            device=dev,
            values=[
                qkv.tensor,
                weight.tensor,
                state.buffer,
                slots.tensor,
                roff.tensor,
            ],
            out_types=[
                TensorType(DType.float32, ["total", conv_dim], device=dev)
            ],
            parameters={"write_state": write_state},
        )[0].tensor
        graph.output(out)
    return graph


def _reference(
    qkv: np.ndarray,
    weight: np.ndarray,
    state: np.ndarray,
    write_state: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Per sequence, convolves the old window followed by its inputs."""
    kernel_size = weight.shape[1]
    out = np.zeros(qkv.shape)
    new_state = state.astype(np.float64).copy()
    t0 = 0
    for seq_len, slot in zip(_SEQ_LENS, _SLOTS, strict=True):
        ext = np.concatenate(
            [state[slot].T, qkv[t0 : t0 + seq_len]], axis=0
        ).astype(np.float64)
        for t in range(seq_len):
            out[t0 + t] = np.sum(ext[t : t + kernel_size].T * weight, axis=1)
        if write_state:
            new_state[slot] = ext[len(ext) - (kernel_size - 1) :].T
        t0 += seq_len
    return out, new_state


@pytest.mark.parametrize(
    ("kernel_size", "conv_dim", "write_state"),
    [(4, 64, True), (4, 40, True), (4, 64, False), (2, 64, True)],
    ids=["k4_c64", "k4_c40", "k4_c64_read_only", "k2_c64"],
)
def test_qaic_gdn_conv1d_reads_kernel_size_from_weight(
    kernel_size: int, conv_dim: int, write_state: bool
) -> None:
    """The registration specializes on the conv weight's static width."""
    rng = np.random.default_rng(11)
    total = sum(_SEQ_LENS)
    qkv = (0.8 * rng.standard_normal((total, conv_dim))).astype(np.float32)
    weight = (0.5 * rng.standard_normal((conv_dim, kernel_size))).astype(
        np.float32
    )
    state = rng.standard_normal((_MAX_SLOTS, conv_dim, kernel_size - 1)).astype(
        np.float32
    )
    slots = np.array(_SLOTS, dtype=np.uint32)
    roff = np.concatenate([[0], np.cumsum(_SEQ_LENS)]).astype(np.uint32)

    dev = Accelerator(0)
    session = InferenceSession(devices=[dev])
    model = session.load(
        _graph(kernel_size, conv_dim, write_state, DeviceRef.from_device(dev))
    )
    state_buf = Buffer.from_numpy(state.copy()).to(dev)
    args = (
        [Buffer.from_numpy(a).to(dev) for a in (qkv, weight)]
        + [state_buf]
        + [Buffer.from_numpy(a).to(dev) for a in (slots, roff)]
    )
    got = model.execute(*args)[0].to_numpy()

    want_out, want_state = _reference(qkv, weight, state, write_state)
    out_err = np.abs(got - want_out).max()
    state_err = np.abs(state_buf.to_numpy() - want_state).max()
    assert out_err <= 1e-5 * max(1.0, np.abs(want_out).max()), out_err
    assert state_err == 0.0, state_err
