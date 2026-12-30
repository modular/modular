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
"""`mo.distributed.reducescatter.sum` compiles for dragonfly at TP2 and TP4.

The dragonfly kernel for the op is instantiated only when the graph compiler
binds the op to it, so a registration whose signature or compile-time checks
do not fit the op fails at graph compile and nowhere earlier. These graphs
feed the op from graph inputs: a matmul producer would be fused with it into
`mo.composite.distributed.matmul_reduce_scatter.sum`, which has no dragonfly
kernel.

The row counts do not divide by the rank count, so the outputs differ in
shape across ranks.

Virtual-device mode latches process-wide at the first device creation, so the
knobs below run at import and this file needs a target of its own.
"""

from __future__ import annotations

from max.driver import (
    set_virtual_device_api,
    set_virtual_device_count,
    set_virtual_device_target_arch,
)

_MAX_TP = 4

set_virtual_device_api("qaic")
set_virtual_device_target_arch("aic100")
set_virtual_device_count(_MAX_TP)


import pytest
from max.driver import Accelerator, accelerator_count, is_virtual_device_mode
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops

_HIDDEN = 64
_SIG_BYTES = 1024


@pytest.mark.parametrize(("tp", "rows"), [(2, 5), (4, 10)])
def test_reducescatter_sum_compiles(tp: int, rows: int) -> None:
    assert is_virtual_device_mode(), (
        "the virtual-device knobs must run before any device is created"
    )
    assert accelerator_count() == _MAX_TP, "expected the virtual accelerators"

    devices = [DeviceRef.GPU(i) for i in range(tp)]
    with Graph(
        f"dragonfly_reducescatter_tp{tp}",
        input_types=[
            *(TensorType(DType.float16, [rows, _HIDDEN], d) for d in devices),
            *(BufferType(DType.uint8, [_SIG_BYTES], d) for d in devices),
        ],
    ) as graph:
        tensors = [value.tensor for value in graph.inputs[:tp]]
        signal_buffers = [value.buffer for value in graph.inputs[tp:]]
        outputs = ops.reducescatter.sum(tensors, signal_buffers)
        base, remainder = divmod(rows, tp)
        assert [int(out.shape[0]) for out in outputs] == [
            base + (1 if i < remainder else 0) for i in range(tp)
        ]
        graph.output(*outputs)

    session = InferenceSession(devices=[Accelerator(id=i) for i in range(tp)])
    assert session.compile(graph) is not None
