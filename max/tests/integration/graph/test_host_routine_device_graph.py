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
"""Device-graph synthesis of graphs with host routines.

A host routine has no recording form: it runs while the graph records, and the
host inputs it reads key the graph's cache, so the recorded graph is valid for
their values. Two shapes of host routine: the shape function of ``ops.range``
with a tensor bound, and a host compute kernel whose output sizes a device
launch.
"""

from __future__ import annotations

import numpy as np
import pytest
from max.driver import CPU, Accelerator, Buffer, accelerator_count
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops

GPU = DeviceRef.GPU(0)


def _build_value_sized_range(is_device_graph: bool) -> Graph:
    name = f"value_sized_range_{'dg' if is_device_graph else 'plain'}"
    with Graph(
        name,
        input_types=[
            TensorType(DType.int64, [1], device=DeviceRef.CPU()),
            TensorType(DType.float32, [8], device=GPU),
        ],
        is_device_graph=is_device_graph,
    ) as graph:
        n = graph.inputs[0].tensor
        x = graph.inputs[1].tensor
        countdown = ops.range(
            start=n[0],
            stop=0,
            step=-1,
            out_dim="n",
            dtype=DType.int64,
            device=GPU,
        )
        graph.output(ops.gather(x, countdown, axis=0))
    return graph


@pytest.mark.skipif(accelerator_count() == 0, reason="needs a GPU")
@pytest.mark.parametrize("is_device_graph", [False, True], ids=["plain", "dg"])
def test_value_sized_range(is_device_graph: bool) -> None:
    session = InferenceSession(devices=[Accelerator()])
    model = session.load(_build_value_sized_range(is_device_graph))
    x = np.arange(8, dtype=np.float32) * 10
    x_dev = Buffer.from_numpy(x).to(session.devices[0])
    for n in (3, 5, 3):
        (out,) = model.execute(
            Buffer.from_numpy(np.array([n], dtype=np.int64)), x_dev
        )
        expected = x[np.arange(n, 0, -1)]
        np.testing.assert_array_equal(out.to(CPU()).to_numpy(), expected)


def _build_host_concat(is_device_graph: bool) -> Graph:
    name = f"host_concat_{'dg' if is_device_graph else 'plain'}"
    with Graph(
        name,
        input_types=[
            TensorType(DType.int64, [2], device=DeviceRef.CPU()),
            TensorType(DType.float32, [8], device=GPU),
        ],
        is_device_graph=is_device_graph,
    ) as graph:
        meta = graph.inputs[0].tensor
        x = graph.inputs[1].tensor
        # The concat is a host kernel whose output sizes the device slice.
        built = ops.concat(
            [
                meta[0:1],
                ops.constant(3, DType.int64, device=DeviceRef.CPU()).reshape(
                    (1,)
                ),
            ],
            axis=0,
        )
        # The multiply is the device kernel: the slice alone is a view.
        graph.output(ops.slice_tensor(x, [(slice(0, built[1]), "n")]) * 2)
    return graph


@pytest.mark.skipif(accelerator_count() == 0, reason="needs a GPU")
@pytest.mark.parametrize("is_device_graph", [False, True], ids=["plain", "dg"])
def test_host_concat_sizes_device_launch(is_device_graph: bool) -> None:
    session = InferenceSession(devices=[Accelerator()])
    model = session.load(_build_host_concat(is_device_graph))
    x = np.arange(8, dtype=np.float32)
    x_dev = Buffer.from_numpy(x).to(session.devices[0])
    for first in (5, 6, 5):
        (out,) = model.execute(
            Buffer.from_numpy(np.array([first, 0], dtype=np.int64)), x_dev
        )
        np.testing.assert_array_equal(out.to(CPU()).to_numpy(), x[:3] * 2)
