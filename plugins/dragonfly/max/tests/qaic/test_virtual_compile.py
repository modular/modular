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

"""A dragonfly graph compiles on a host with no accelerator attached.

Compilation is host work: the compiler plugin cross-compiles the device object
itself, and the accelerators a compile holds are never dispatched to. Without a
compilation device for this API the graph compiler could not be reached at all
without opening a real device, so a long compile sat on hardware it never used.

Virtual-device mode latches process-wide at the first device creation, so the
knobs below run at import and this file needs a target of its own.
"""

from __future__ import annotations

from max.driver import (
    set_virtual_device_api,
    set_virtual_device_count,
    set_virtual_device_target_arch,
)

_API = "qaic"
_ARCH = "aic100"

set_virtual_device_api(_API)
set_virtual_device_target_arch(_ARCH)
set_virtual_device_count(1)


from max.driver import (
    Accelerator,
    accelerator_count,
    is_virtual_device_mode,
)
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType

_M, _K, _N = 64, 128, 64


def test_graph_compiles_without_a_device() -> None:
    assert is_virtual_device_mode(), (
        "the virtual-device knobs must run before any device is created"
    )
    # A real device would make this pass whether or not the compilation
    # device works, which is the whole thing under test.
    assert accelerator_count() == 1, "expected the one virtual accelerator"

    device = DeviceRef.GPU(0)
    with Graph(
        "dragonfly_virtual_compile",
        input_types=[
            TensorType(DType.float16, [_M, _K], device),
            TensorType(DType.float16, [_K, _N], device),
        ],
    ) as graph:
        lhs, rhs = (value.tensor for value in graph.inputs)
        graph.output(lhs @ rhs)

    session = InferenceSession(devices=[Accelerator(id=0)])
    assert session.compile(graph) is not None
