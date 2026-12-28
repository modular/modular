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
"""Tests the ``collective_init`` graph a serving engine runs at startup, and
the ``distributed.dragonfly.qshmem.regions`` op it ends in.

The graph sets up the process-wide qshmem group of the target's
``QAIC_DEVICE_COUNT`` devices and returns each device's DATA, SIGNAL and TCM
region. The group lives for the rest of the process once set up, so the
``fresh_process`` test runs in a target of its own, as does the
``without_qshmem`` test, which needs ``QAIC_ENABLE_QSHMEM=0`` from the start.
"""

import os

import numpy as np
import pytest
from dragonfly_collectives import (
    REGION_WORDS,
    CollectiveInitGraph,
    setup_collectives,
)
from max.driver import Accelerator, Buffer, accelerator_count
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops

_NUM_DEVICES = int(os.environ.get("QAIC_DEVICE_COUNT", "4"))

_SIGNAL_BYTES = 4096
"""The size of one rank's qshmem SIGNAL region."""


@pytest.fixture(scope="module")
def devices() -> list[Accelerator]:
    if accelerator_count() < _NUM_DEVICES:
        pytest.skip(f"needs {_NUM_DEVICES} devices")
    return [Accelerator(i) for i in range(_NUM_DEVICES)]


@pytest.fixture(scope="module")
def session(devices: list[Accelerator]) -> InferenceSession:
    return InferenceSession(devices=devices)


def _placement(devices: list[Accelerator]) -> list[Buffer]:
    return [
        Buffer.from_numpy(np.zeros(1, dtype=np.int32)).to(device)
        for device in devices
    ]


def _run(model: Model, devices: list[Accelerator]) -> np.ndarray:
    """Runs a graph of the ``collective_init`` convention and returns its
    outputs as one ``[devices, REGION_WORDS]`` array."""
    results = model.execute(*_placement(devices))
    rows = []
    for result in results:
        assert isinstance(result, Buffer)
        rows.append(result.to_numpy())
    return np.stack(rows)


def _collective_init(
    session: InferenceSession, devices: list[Accelerator]
) -> Model:
    init = CollectiveInitGraph(
        tuple(DeviceRef.from_device(device) for device in devices)
    )
    return session.load(init.trace(*init.input_types()))


def test_collective_init_returns_each_devices_regions(
    session: InferenceSession, devices: list[Accelerator]
) -> None:
    """Each device gets its own regions of one group, with the sizes the
    per-device all-reduce checks for, and a second run of the graph finds
    the same group rather than building another."""
    model = _collective_init(session, devices)
    words = _run(model, devices)
    assert words.shape == (len(devices), REGION_WORDS)
    assert words.dtype == np.int64
    addresses = words[:, 0::2]
    sizes = words[:, 1::2]
    assert (addresses != 0).all(), words
    # Every device's region has the same size, so one symbolic dim covers it.
    assert (sizes == sizes[0]).all(), words
    assert sizes[0, 1] == _SIGNAL_BYTES, words
    assert (sizes[0] > 0).all(), words
    # Peers put into each other's DATA, so each rank's must be its own.
    assert len(set(addresses[:, 0].tolist())) == len(devices), words

    np.testing.assert_array_equal(_run(model, devices), words)


def test_setup_collectives_keeps_the_collective_init_group(
    session: InferenceSession, devices: list[Accelerator]
) -> None:
    """A later ``setup_collectives`` on the same devices keeps the group
    ``collective_init`` built rather than rebuilding or retiring it, so MAX
    serve's setup path and the startup graph can run in either order."""
    words = _run(_collective_init(session, devices), devices)
    setup_collectives(session, devices)
    np.testing.assert_array_equal(
        _run(_collective_init(session, devices), devices), words
    )


def test_collective_init_reports_no_regions_on_spaced_devices(
    session: InferenceSession, devices: list[Accelerator]
) -> None:
    """Spaced devices form no flat group whose regions a graph can read, so
    ``collective_init`` reports zeros for them."""
    spaced = devices[::2]
    words = _run(_collective_init(session, spaced), spaced)
    assert (words == 0).all(), words


def test_collective_init_keeps_the_host_allreduce_working(
    session: InferenceSession, devices: list[Accelerator]
) -> None:
    """The host all-reduce runs on the group ``collective_init`` set up."""
    _run(_collective_init(session, devices), devices)
    _assert_host_allreduce_sums(session, devices)


def test_collective_init_without_qshmem_reports_no_regions(
    session: InferenceSession, devices: list[Accelerator]
) -> None:
    """Where the collectives use QCCL, ``collective_init`` sets up no group
    and reports zeros, and the host all-reduce still runs."""
    if os.environ.get("QAIC_ENABLE_QSHMEM") != "0":
        pytest.skip("needs QAIC_ENABLE_QSHMEM=0 from the process start")
    words = _run(_collective_init(session, devices), devices)
    assert (words == 0).all(), words
    _assert_host_allreduce_sums(session, devices)


def _assert_host_allreduce_sums(
    session: InferenceSession, devices: list[Accelerator]
) -> None:
    refs = [DeviceRef.from_device(device) for device in devices]
    with Graph(
        "allreduce_after_collective_init",
        input_types=[
            *(TensorType(DType.float16, [8], device=ref) for ref in refs),
            *(BufferType(DType.uint8, [_SIGNAL_BYTES], ref) for ref in refs),
        ],
    ) as graph:
        n = len(refs)
        xs = [value.tensor for value in graph.inputs[:n]]
        # The host all-reduce on this target ignores its signal buffers.
        signals = [value.buffer for value in graph.inputs[n:]]
        graph.output(*ops.allreduce.sum(xs, signals))
    inputs = [
        *(
            Buffer.from_numpy(np.full(8, i + 1, dtype=np.float16)).to(device)
            for i, device in enumerate(devices)
        ),
        *(
            Buffer.from_numpy(np.zeros(_SIGNAL_BYTES, dtype=np.uint8)).to(
                device
            )
            for device in devices
        ),
    ]
    expected = float(sum(range(1, len(devices) + 1)))
    for result in session.load(graph).execute(*inputs):
        assert isinstance(result, Buffer)
        np.testing.assert_array_equal(
            result.to_numpy(), np.full(8, expected, dtype=np.float16)
        )


def _regions_graph(refs: list[DeviceRef]) -> Graph:
    """A graph that runs only the regions lookup, with no setup before it."""
    with Graph(
        "qshmem_regions_only",
        input_types=[TensorType(DType.int32, [1], device=r) for r in refs],
    ) as graph:
        regions = ops.custom(
            "distributed.dragonfly.qshmem.regions",
            device=refs[0],
            values=[value.tensor for value in graph.inputs],
            out_types=[
                TensorType(DType.int64, [REGION_WORDS], device=r) for r in refs
            ],
        )
        graph.output(*(r.tensor.to(DeviceRef.CPU()) for r in regions))
    return graph


def test_fresh_process_lookup_runs_only_after_the_graphs_setup(
    session: InferenceSession, devices: list[Accelerator]
) -> None:
    """In a process with no group yet, the lookup alone fails and names the
    op that must run first, while ``collective_init`` succeeds: inside the
    graph, the data dependency runs the setup before the lookup."""
    refs = [DeviceRef.from_device(device) for device in devices]
    model = session.load(_regions_graph(refs))
    with pytest.raises(Exception, match=r"collectives\.setup first"):
        _run(model, devices)
    words = _run(_collective_init(session, devices), devices)
    assert (words[:, 0::2] != 0).all(), words
