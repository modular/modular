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
"""End-to-end test: allreduce -> residual add -> RMSNorm across `QAIC_DEVICE_COUNT` devices.

The graph compiler fuses this chain into
`mo.composite.distributed.allreduce_add_rms_norm_quant_fp8` (Dragonfly overlay in
`allreduce_add_rms_norm.mojo`) when the norm keeps the input dtype, as in
every tensor-parallel transformer block.

A separate target for the same reason as `test_qaic_allreduce.py`.
"""

import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from max.driver import Accelerator, Buffer, accelerator_count
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops

# The target's `QAIC_DEVICE_COUNT`, so one file covers the 2- and 16-rank targets.
_NUM_DEVICES = int(os.environ.get("QAIC_DEVICE_COUNT", "2"))
_HIDDEN = 2880
_EPS = 1e-5
_SIG_BYTES = 1024


def _reference(
    partials: list[np.ndarray], residual: np.ndarray, gamma: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    reduced = sum(p.astype(np.float32) for p in partials).astype(np.float16)
    summed = (reduced.astype(np.float32) + residual).astype(np.float16)
    x = summed.astype(np.float32)
    inv = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + _EPS)
    normed = (x * inv * gamma.astype(np.float32)).astype(np.float16)
    return summed, normed


@pytest.mark.parametrize(
    ("rows", "static_rows"),
    [
        # A step with no tokens on this rank, with the row count in the graph
        # and known only at execute time.
        (0, True),
        (0, False),
        (1, True),
        (64, True),
    ],
)
def test_qaic_allreduce_add_rms_norm(
    rows: int, static_rows: bool, tmp_path: Path
) -> None:
    if accelerator_count() < _NUM_DEVICES:
        pytest.skip(f"requires >={_NUM_DEVICES} dragonfly devices")

    shape = (rows, _HIDDEN)
    devs = [Accelerator(i) for i in range(_NUM_DEVICES)]
    dev_refs = [DeviceRef.from_device(d) for d in devs]

    rng = np.random.default_rng(rows)
    partials = [
        rng.standard_normal(shape, dtype=np.float32).astype(np.float16)
        for _ in range(_NUM_DEVICES)
    ]
    residual = rng.standard_normal(shape, dtype=np.float32).astype(np.float16)
    gamma = rng.uniform(0.5, 1.5, size=(_HIDDEN,)).astype(np.float16)
    want_summed, want_normed = _reference(partials, residual, gamma)

    def tensor(dims: Sequence[int | str], i: int) -> TensorType:
        return TensorType(DType.float16, dims, device=dev_refs[i])

    graph_shape = [rows if static_rows else "rows", _HIDDEN]
    input_types = [
        *[tensor(graph_shape, i) for i in range(_NUM_DEVICES)],
        *[tensor(graph_shape, i) for i in range(_NUM_DEVICES)],
        *[tensor((_HIDDEN,), i) for i in range(_NUM_DEVICES)],
        *[
            BufferType(DType.uint8, (_SIG_BYTES,), device=dev_refs[i])
            for i in range(_NUM_DEVICES)
        ],
    ]
    n = _NUM_DEVICES
    with Graph(
        "qaic_allreduce_add_rms_norm",
        input_types=input_types,
    ) as graph:
        ins = [graph.inputs[i].tensor for i in range(n)]
        residuals = [graph.inputs[n + i].tensor for i in range(n)]
        gammas = [graph.inputs[2 * n + i].tensor for i in range(n)]
        signals = [graph.inputs[3 * n + i].buffer for i in range(n)]
        reduced = ops.allreduce.sum(ins, signals)
        summed = [residuals[i] + reduced[i] for i in range(n)]
        normed = [
            ops.rms_norm(summed[i], gammas[i], _EPS, multiply_before_cast=True)
            for i in range(n)
        ]
        graph.output(*summed, *normed)

    ir_output_dir = InferenceSession.debug.ir_output_dir
    InferenceSession.debug.ir_output_dir = str(tmp_path)
    try:
        model = InferenceSession(devices=devs).load(graph)
    finally:
        InferenceSession.debug.ir_output_dir = ir_output_dir
    emitted = "\n".join(p.read_text() for p in tmp_path.rglob("*.mojo"))
    assert "DistributedAllReduceAddRMSNormQuantFP8" in emitted
    args = [
        *[Buffer.from_numpy(partials[i]).to(devs[i]) for i in range(n)],
        *[Buffer.from_numpy(residual).to(devs[i]) for i in range(n)],
        *[Buffer.from_numpy(gamma).to(devs[i]) for i in range(n)],
        *[
            Buffer.zeros((_SIG_BYTES,), dtype=DType.uint8).to(devs[i])
            for i in range(n)
        ],
    ]
    for d in devs:
        d.synchronize()

    results = model.execute(*args)

    assert len(results) == 2 * n
    for i, result in enumerate(results):
        assert isinstance(result, Buffer)
        want = want_summed if i < n else want_normed
        np.testing.assert_allclose(
            result.to_numpy().astype(np.float32),
            want.astype(np.float32),
            rtol=1e-2,
            atol=1e-2,
        )
