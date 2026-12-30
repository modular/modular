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
"""Two graphs in one process must each run their own kernels.

Each case compiles and runs one graph, then a second graph on the same
device that differs from the first only in a width fixed at compile time.
A kernel compiled through a closure wrapper is named by its closure type,
which does not record that width, so the two graphs' kernels can have the
same mangled name with different bodies. The runtime caches loaded kernels
per device (``QAICDeviceContext::loadJitFunction`` in
``runtime/lib/qaic/QAICDeviceContext.cpp``). The second graph must still
run its own kernels and return its own result.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from max.driver import Accelerator, Buffer, accelerator_count
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, TensorValue, ops


def _accel() -> Accelerator:
    if accelerator_count() < 1:
        pytest.fail("requires a Dragonfly device", pytrace=False)
    return Accelerator(id=0)


def _run(
    name: str,
    shape: tuple[int, ...],
    body: Callable[[TensorValue], TensorValue],
    x: np.ndarray,
) -> np.ndarray:
    accel = _accel()
    with Graph(
        name,
        input_types=[TensorType(DType.float16, shape, DeviceRef.GPU(0))],
    ) as g:
        g.output(body(g.inputs[0].tensor))
    session = InferenceSession(devices=[accel])
    model = session.load(g)
    (out,) = model.execute(Buffer.from_numpy(x).to(accel))
    return out.to_numpy().astype(np.float32)


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _swiglu(x: TensorValue) -> TensorValue:
    x1, x2 = ops.chunk(x, chunks=2, axis=-1)
    return ops.silu(x1) * x2


def _swiglu_np(x: np.ndarray) -> np.ndarray:
    x1, x2 = np.split(x.astype(np.float32), 2, axis=-1)
    return _silu(x1) * x2


def _check(label: str, got: np.ndarray, expected: np.ndarray) -> None:
    err = float(np.abs(got - expected).max())
    scale = float(np.abs(expected).max())
    assert err <= 1e-2 * max(scale, 1.0), (
        f"{label}: max abs error {err:.4g} against values up to {scale:.4g}"
    )


def test_swiglu_split_second_graph() -> None:
    """SwiGLU over a [64, 1536] input runs first (split at 768), then over
    a [64, 384] input (split at 192)."""
    rng = np.random.default_rng(2)
    wide = rng.standard_normal((64, 1536)).astype(np.float16)
    narrow = rng.standard_normal((64, 384)).astype(np.float16)
    first = _run("swiglu_1536", wide.shape, _swiglu, wide)
    second = _run("swiglu_384", narrow.shape, _swiglu, narrow)
    _check("swiglu split at 768 (first graph)", first, _swiglu_np(wide))
    _check("swiglu split at 192 (second graph)", second, _swiglu_np(narrow))


def _feed_forward(
    x: np.ndarray, w_in: np.ndarray, w_out: np.ndarray, name: str
) -> np.ndarray:
    """Runs ``swiglu(x @ w_in.T) @ w_out.T`` with the weights as inputs."""
    accel = _accel()
    dev = DeviceRef.GPU(0)
    with Graph(
        name,
        input_types=[
            TensorType(DType.float16, a.shape, dev) for a in (x, w_in, w_out)
        ],
    ) as g:
        xv, wi, wo = (v.tensor for v in g.inputs)
        g.output(_swiglu(xv @ wi.T) @ wo.T)
    session = InferenceSession(devices=[accel])
    model = session.load(g)
    (out,) = model.execute(
        *(Buffer.from_numpy(a).to(accel) for a in (x, w_in, w_out))
    )
    return out.to_numpy().astype(np.float32)


def _feed_forward_np(
    x: np.ndarray, w_in: np.ndarray, w_out: np.ndarray
) -> np.ndarray:
    up = x.astype(np.float32) @ w_in.astype(np.float32).T
    return _swiglu_np(up) @ w_out.astype(np.float32).T


def test_feed_forward_width_second_graph() -> None:
    """A SwiGLU feed-forward with inner width 768 runs first, then one with
    inner width 192 (one tensor-parallel shard of the first)."""
    rng = np.random.default_rng(3)

    def weights(inner: int) -> tuple[np.ndarray, np.ndarray]:
        w_in = (rng.standard_normal((2 * inner, 256)) * 0.1).astype(np.float16)
        w_out = (rng.standard_normal((256, inner)) * 0.1).astype(np.float16)
        return w_in, w_out

    x = rng.standard_normal((64, 256)).astype(np.float16)
    wide = weights(768)
    narrow = weights(192)
    first = _feed_forward(x, *wide, name="feed_forward_768")
    second = _feed_forward(x, *narrow, name="feed_forward_192")
    _check(
        "feed-forward width 768 (first graph)",
        first,
        _feed_forward_np(x, *wide),
    )
    _check(
        "feed-forward width 192 (second graph)",
        second,
        _feed_forward_np(x, *narrow),
    )
