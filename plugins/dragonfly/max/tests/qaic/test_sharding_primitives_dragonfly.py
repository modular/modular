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
"""Graph-API probe for the primitives the simulated sharding path lowers to.

The ``max.tensor.sharding`` collectives, on a *simulated* mesh, reduce
to a handful of plain graph ops: ``concat`` (allgather), ``split`` /
``slice_tensor`` (scatter to Sharded / reduce_scatter), ``add`` (allreduce),
``transfer`` (colocate/redistribute).

This probe isolates each primitive on QAIC in plain graph API (no experimental
Tensor, so no repr sampling), and **in fp16** — the dragonfly custom kernels
(``mo.concat`` etc.) are fp16/bf16-oriented, so an fp32 graph silently falls
through to the generic GPU kernel, which the NPU cannot compile. Running the
same primitives the way models actually run them (fp16) is what tells us
whether the sharding path is viable.

The suspected-broken ``split`` runs last so the others report first even if it
hangs the device.
"""

from __future__ import annotations

import numpy as np
import pytest
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops

_DT = DType.float16
_NP = np.float16


def _run(
    graph: Graph, dev: Accelerator, *inputs: np.ndarray
) -> list[np.ndarray]:
    session = InferenceSession(devices=[dev])
    model = session.load(graph)
    bufs = [
        Buffer.from_numpy(a).to(model.input_devices[i])
        for i, a in enumerate(inputs)
    ]
    results = model.execute(*bufs)
    return [r.to_numpy() for r in results]


def test_concat_axis0_fp16() -> None:
    """allgather lowers to concat: join two row-chunks back into one tensor."""
    dev = Accelerator(0)
    ref = DeviceRef.from_device(dev)
    t = TensorType(dtype=_DT, shape=(2, 4), device=ref)
    with Graph("qaic_concat0_fp16", input_types=[t, t]) as graph:
        out = ops.concat([graph.inputs[0], graph.inputs[1]], axis=0)
        graph.output(out)

    a = np.arange(8, dtype=_NP).reshape(2, 4)
    b = np.arange(8, 16, dtype=_NP).reshape(2, 4)
    (result,) = _run(graph, dev, a, b)
    np.testing.assert_allclose(
        result, np.concatenate([a, b], axis=0), rtol=1e-3
    )


def test_slice_tensor_rows_fp16() -> None:
    """Dynamic-dim scatter lowers to slice_tensor: take rows [2:4)."""
    dev = Accelerator(0)
    ref = DeviceRef.from_device(dev)
    t = TensorType(dtype=_DT, shape=(8, 4), device=ref)
    with Graph("qaic_slice_fp16", input_types=[t]) as graph:
        out = graph.inputs[0][2:4, :]
        graph.output(out)

    a = np.arange(32, dtype=_NP).reshape(8, 4)
    (result,) = _run(graph, dev, a)
    np.testing.assert_allclose(result, a[2:4, :], rtol=1e-3)


@pytest.mark.xfail(
    strict=True,
    reason="dragonfly mo.split overlay now exists (see test_ops.py::test_qaic_split) but is not reached without custom_extensions; the eager/default graph path does not load the kernel library (HWB-308), so the generic GPU split kernel is still selected and hangs the NPU at submit (QS_ERROR)",
)
def test_split_axis0_fp16() -> None:
    """Static-dim scatter / reduce_scatter lowers to split along axis 0."""
    dev = Accelerator(0)
    ref = DeviceRef.from_device(dev)
    t = TensorType(dtype=_DT, shape=(8, 4), device=ref)
    with Graph("qaic_split0_fp16", input_types=[t]) as graph:
        chunks = ops.split(graph.inputs[0], [2, 2, 2, 2], axis=0)
        graph.output(*chunks)

    a = np.arange(32, dtype=_NP).reshape(8, 4)
    results = _run(graph, dev, a)
    for i, r in enumerate(results):
        np.testing.assert_allclose(r, a[i * 2 : i * 2 + 2], rtol=1e-3)
