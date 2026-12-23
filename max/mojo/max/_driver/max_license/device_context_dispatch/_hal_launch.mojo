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
"""The HAL launch of external functions, shared by `DeviceContext` and
`DeviceStream`.

An external launch goes to the stream directly, never to the plugin's
`enqueue`, so its dims are checked here.
"""

from std.collections.optional import OptionalReg
from std.reflection import SourceLocation
from std.sys import CompilationTarget

from max._driver.max_license.device_context_dispatch.device_function import (
    DeviceExternalFunction,
)
from max._driver.max_license.device_context_dispatch.device_context import (
    use_legacy_backend,
)
from max._driver.max_license.hal import Stream
from max._driver.max_license.hal.plugins import (
    M_driver_dim,
    M_driver_queue_execute_config_gpu,
)
from max.gpu.host._driver_common import _check_dim_in_range
from max.gpu.host._legacy.constant_memory_mapping import ConstantMemoryMapping
from max.gpu.host._legacy.dim import Dim
from max.gpu.host._legacy.launch_attribute import LaunchAttribute
from max.gpu.host.info import default_accelerator
from max.gpu.host.launch_config import GridBlockExecutionConfig


@inline(.always)
def _check_grid_block_dims[
    func_name: StringLiteral
](grid_dim: Dim, block_dim: Dim, location: SourceLocation) raises:
    _check_dim_in_range[func_name, "grid_dim"](grid_dim, location=location)
    _check_dim_in_range[func_name, "block_dim"](block_dim, location=location)


@inline(.always)
def _hal_enqueue_external[
    target: CompilationTarget,
    //,
    func_name: StringLiteral,
    *Ts: AnyType,
](
    mut stream: Stream[target],
    f: DeviceExternalFunction[target=target, ...],
    *args: *Ts,
    grid_dim: Dim,
    block_dim: Dim,
    cluster_dim: Optional[Dim],
    shared_mem_bytes: OptionalReg[Int],
    var attributes: List[LaunchAttribute],
    var constant_memory: List[ConstantMemoryMapping],
    location: SourceLocation,
) raises where not use_legacy_backend():
    """Launches an external function with grid/block dims on `stream`.

    An external launch goes to the stream directly, never to the MAX plugin's
    `enqueue`, so its dims are always checked.
    """
    var grid = M_driver_dim.checked[func_name, "grid_dim"](
        grid_dim, location=location
    )
    var block = M_driver_dim.checked[func_name, "block_dim"](
        block_dim, location=location
    )

    # Launch `attributes` (e.g. PDL / programmatic stream serialization,
    # cluster dimensions) are forwarded to the plugin via the attribute
    # array assembled below. `constant_memory` mappings DO change
    # semantics and are not yet plumbed through, so refuse them rather
    # than silently dropping them.
    if case .some(cluster_dim) = cluster_dim:
        attributes.append(LaunchAttribute.from_cluster_dim(cluster_dim))
    if constant_memory:
        raise Error(
            "HAL DeviceContext.enqueue_function does not support"
            " `constant_memory` mappings."
        )

    # Kernels that use `with PDL()` emit `griddepcontrol` instructions
    # and require the launch to be configured with the matching attribute;
    # dropping it faults the launch.
    f._external_call_with_pack(
        stream,
        *args,
        config=M_driver_queue_execute_config_gpu(
            grid=grid,
            block=block,
            shared_mem_bytes=UInt32(shared_mem_bytes.or_else(0)),
            attributes=Optional(Span(attributes).as_imm()),
        ),
        location=location,
    )


@inline(.always)
def _hal_enqueue_external[
    target: CompilationTarget,
    ExecutionConfigType: GridBlockExecutionConfig,
    //,
    func_name: StringLiteral,
    *Ts: AnyType,
](
    mut stream: Stream[target],
    execution_config: ExecutionConfigType,
    f: DeviceExternalFunction[target=target, ...],
    *args: *Ts,
    location: SourceLocation,
) raises where not use_legacy_backend():
    """Launches an external function with an execution config on `stream`,
    as the grid/block overload does."""
    _check_grid_block_dims[func_name](
        execution_config.get_grid_dim(),
        execution_config.get_block_dim(),
        location,
    )
    f._external_call_with_pack_and_config(
        stream,
        execution_config,
        *args,
        location=location,
    )
