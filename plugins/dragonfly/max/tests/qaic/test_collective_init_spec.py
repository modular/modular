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
"""Tests the ``collective_init`` graph spec a pipeline exports, without a
device."""

from pathlib import Path

import pytest
from dragonfly_collectives import CollectiveInitGraph, collective_init_spec
from max.dtype import DType
from max.graph import DeviceRef, TensorType


@pytest.mark.parametrize("num_devices", [2, 4, 9, 16, 17])
def test_every_multi_device_export_carries_collective_init(
    num_devices: int,
) -> None:
    """Any group of two or more devices gets the graph, whatever route its
    collectives take: the graph works that out on the serving host."""
    devices = [DeviceRef.GPU(i) for i in range(num_devices)]
    assert collective_init_spec(devices) is not None


def test_one_device_runs_no_collective_init() -> None:
    assert collective_init_spec([DeviceRef.GPU(0)]) is None


def test_collective_init_spec_takes_one_placement_input_per_device() -> None:
    """The graph is named for its role, takes one ``int32[1]`` placement
    input per device in device order, and keeps the kernel packages."""
    devices = [DeviceRef.GPU(i) for i in range(4)]
    extensions = [Path("/kernels")]
    spec = collective_init_spec(devices, extensions)
    assert spec is not None
    assert spec.name == "collective_init"
    assert isinstance(spec.module, CollectiveInitGraph)
    assert spec.module.devices == tuple(devices)
    assert list(spec.input_types) == [
        TensorType(DType.int32, [1], device=d) for d in devices
    ]
    assert list(spec.custom_extensions) == extensions
