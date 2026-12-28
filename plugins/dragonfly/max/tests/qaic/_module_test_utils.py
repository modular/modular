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
"""Shared eager and compiled module execution for Dragonfly tests."""

from collections.abc import Sequence

from max import _interpreter
from max.driver import Accelerator, Buffer, Device
from max.nn import Module
from max.tensor import Tensor
from max.tensor import realization_context as rc
from max.tensor.tensor import TensorType


def _placements(
    args: Sequence[Tensor], arg_devices: Sequence[Device] | None
) -> list[Device]:
    """Returns the device each argument belongs on."""
    if arg_devices is None:
        return [Accelerator(0)] * len(args)
    assert len(arg_devices) == len(args), (
        f"got {len(arg_devices)} devices for {len(args)} arguments"
    )
    return list(arg_devices)


def run_compiled(module: Module[..., Tensor], *args: Tensor) -> Tensor:
    """Compiles and runs a module on accelerator 0.

    Args:
        module: The module returning a single tensor.
        *args: Input tensors, transferred after compilation so graph recording
            does not allocate on the accelerator.

    Returns:
        The compiled module's output tensor.
    """
    dev = Accelerator(0)
    compiled = module.compile(
        *(
            TensorType(dtype=arg.dtype, shape=arg.shape, device=dev)
            for arg in args
        )
    )
    return compiled(*(arg.to(dev) for arg in args))


def run_eager(
    module: Module[..., Tensor],
    *args: Tensor,
    arg_devices: Sequence[Device] | None = None,
) -> Tensor:
    """Runs a module through the interpreter on accelerator 0.

    Args:
        module: The module returning a single tensor.
        *args: Input tensors, transferred inside the realization context.
        arg_devices: Device for each argument. Defaults to accelerator 0.

    Returns:
        The interpreter's output tensor.
    """
    devices = _placements(args, arg_devices)
    ctx = rc.LazyRealizationContext()
    with ctx, rc.realization_context(ctx):
        out = module(
            *(arg.to(dev) for arg, dev in zip(args, devices, strict=True))
        )
        outputs, graph = ctx.finalize_graph()

    assert _interpreter.can_execute(graph), (
        "the interpreter must serve the eager test"
    )
    inputs = [
        ctx.sources[inp._mlir_value].driver_tensor for inp in graph.inputs
    ]
    results = _interpreter.execute(graph, inputs)
    index = {id(tensor): i for i, tensor in enumerate(outputs)}
    buffer = results[index[id(out)]]
    assert isinstance(buffer, Buffer)
    return Tensor(storage=buffer)
