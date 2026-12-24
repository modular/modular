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
"""Tests the grouped collectives setup's layout checks and graph, without a
device."""

import pytest
from dragonfly_collectives import collectives_setup_graph, group_ranks
from max.graph import DeviceRef
from max.graph import graph as _graph_module


@pytest.fixture(autouse=True)
def _host_kernel_library(monkeypatch: pytest.MonkeyPatch) -> None:
    """Builds the graph without the device kernel library."""
    monkeypatch.setattr(
        _graph_module.KernelLibrary, "verify_custom_op", lambda self, op: None
    )
    monkeypatch.setattr(
        _graph_module.KernelLibrary, "has_shape_function", lambda self, k: False
    )


def test_one_group_ranks_every_device() -> None:
    assert group_ranks(8) == list(range(8))
    assert group_ranks(8, 8) == list(range(8))


def test_grouped_ranks_restart_per_group() -> None:
    assert group_ranks(16, 8) == [i % 8 for i in range(16)]
    assert group_ranks(4, 2) == [0, 1, 0, 1]


@pytest.mark.parametrize("group_size", [-2, 1, 3, 16])
def test_bad_group_size_raises(group_size: int) -> None:
    with pytest.raises(ValueError, match="group_size"):
        group_ranks(8, group_size)


@pytest.mark.parametrize("group_size", [-2, 3])
def test_setup_graph_rejects_a_bad_group_size(group_size: int) -> None:
    devices = [DeviceRef.GPU(i) for i in range(8)]
    with pytest.raises(ValueError, match="group_size"):
        collectives_setup_graph(devices, group_size=group_size)


def test_setup_graph_puts_group_size_on_the_op() -> None:
    devices = [DeviceRef.GPU(i) for i in range(8)]
    ir = str(collectives_setup_graph(devices, group_size=4))
    assert "distributed.dragonfly.collectives.setup" in ir
    assert "group_size = 4" in ir
    flat = str(collectives_setup_graph(devices))
    assert "group_size" not in flat
