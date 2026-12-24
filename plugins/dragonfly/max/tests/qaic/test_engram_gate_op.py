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
"""Graph-level gate for the QAIC `engram.dragonfly.gate` and
`engram.dragonfly.gate_masked` registrations, fp16 as the model runs them."""

from __future__ import annotations

import numpy as np
import pytest
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops

_HC = 4
_D = 5120
_EPS = 1e-20


def _graph(masked: bool, dev: DeviceRef) -> Graph:
    input_types = [
        TensorType(DType.float16, ["tokens", _HC, _D], device=dev),
        TensorType(DType.float16, ["kv_tokens", (_HC + 1) * _D], device=dev),
        TensorType(DType.float16, [_HC, _D], device=dev),
        TensorType(DType.float16, [_HC, _D], device=dev),
    ]
    if masked:
        input_types.append(TensorType(DType.bool, ["kv_tokens"], device=dev))
    with Graph(
        f"qaic_engram_gate_m{int(masked)}",
        input_types=input_types,
    ) as graph:
        hidden = graph.inputs[0].tensor
        out = ops.custom(
            "engram.dragonfly.gate_masked"
            if masked
            else "engram.dragonfly.gate",
            device=dev,
            values=[v.tensor for v in graph.inputs],
            out_types=[hidden.type],
            parameters={"epsilon": _EPS},
        )[0].tensor
        graph.output(out)
    return graph


def _reference(
    hidden: np.ndarray,
    kv: np.ndarray,
    q: np.ndarray,
    k: np.ndarray,
    mask: np.ndarray | None,
) -> np.ndarray:
    """`layers/engram.py` `Engram._gate` in float64."""
    h = hidden.astype(np.float64)
    out = h.copy()
    for t in range(kv.shape[0]):
        if mask is not None and not mask[t]:
            continue
        row = kv[t].astype(np.float64).reshape(_HC + 1, _D)
        value = row[_HC]
        for c in range(_HC):
            key = row[c]
            x = np.sum(h[t, c] * q[c] * k[c] * key)
            x *= 1 / np.sqrt(np.mean(h[t, c] ** 2) + _EPS)
            x *= 1 / np.sqrt(np.mean(key**2) + _EPS)
            x /= np.sqrt(_D)
            g = np.sqrt(max(abs(x), 1e-6)) * np.sign(x)
            out[t, c] = h[t, c] + value / (1 + np.exp(-g))
    return out


@pytest.mark.parametrize(
    ("tokens", "kv_tokens", "masked"),
    [(1, 1, False), (3, 2, False), (19, 19, True)],
    ids=["decode", "kv_short", "masked"],
)
def test_qaic_engram_gate_op(tokens: int, kv_tokens: int, masked: bool) -> None:
    rng = np.random.default_rng(7)
    hidden = rng.standard_normal((tokens, _HC, _D)).astype(np.float16)
    kv = rng.standard_normal((kv_tokens, (_HC + 1) * _D)).astype(np.float16)
    q = rng.uniform(0.5, 1.5, (_HC, _D)).astype(np.float16)
    k = rng.uniform(-1.0, 1.0, (_HC, _D)).astype(np.float16)
    mask = rng.random(kv_tokens) < 0.75 if masked else None

    dev = Accelerator(0)
    session = InferenceSession(devices=[dev])
    model = session.load(_graph(masked, DeviceRef.from_device(dev)))
    inputs = [hidden, kv, q, k] + ([mask] if mask is not None else [])
    got = model.execute(*[Buffer.from_numpy(a).to(dev) for a in inputs])[
        0
    ].to_numpy()

    want = _reference(hidden, kv, q, k, mask)
    # One fp16 rounding of the output plus the fp32 gate's error.
    value = np.zeros_like(want)
    value[:kv_tokens] = kv[:, None, _HC * _D :].astype(np.float64)
    bound = 2.0**-10 * np.abs(want) + 1e-4 * np.abs(value) + 2.0**-24
    err = np.abs(got.astype(np.float64) - want)
    assert np.all(err <= bound), (err - bound).max()
    np.testing.assert_array_equal(got[kv_tokens:], hidden[kv_tokens:])
