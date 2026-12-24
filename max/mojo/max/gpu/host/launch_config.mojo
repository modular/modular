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
"""Capability-typed kernel launch configurations.

A launch configuration's type says which launch capabilities it uses. The
portable tier (grid, block, and dynamic shared memory) works on every GPU
target. A performance-tier capability, such as thread-block clusters, is a
separate trait, so launching with it on a target that lacks it fails to
compile rather than raising at run time.

A `DeviceContext` publishes `ExecutionConfigType`, the configuration type
with every capability its target supports, so generic code can check for a
capability with `conforms_to` before using it. The HAL `DeviceContext`
accepts the same configuration types.

```mojo
from max.gpu.host import ClusterLaunchConfig, DeviceContext, Dim

def kernel():
    pass

with DeviceContext() as ctx:
    ctx.enqueue_function[kernel](
        execution_config=ClusterLaunchConfig(grid_dim=4, block_dim=128, cluster_dim=Dim(2, 1, 1)),
    )
```
"""

from max._driver.max_license.hal.execution_config.gpu_execution_config import (
    GPUExecutionConfiguration,
)
from max._driver.max_license.hal.status import HALError, STATUS_UNSUPPORTED
from ._legacy.dim import Dim


trait ExecutionConfig:
    """Describes how to launch a kernel.

    Generic code checks which capabilities a configuration has with
    `conforms_to`.
    """

    def normalize_to[
        U: Defaultable & Deinitable & Movable
    ](self) raises HALError -> U:
        """Makes a `U` and copies this configuration's fields onto it with its
        setters.

        If `U` has no setter for a field, the call doesn't compile when this
        configuration always sets that field. It raises when the field holds a
        non-default value.

        Parameters:
            U: The type of the destination configuration.

        Returns:
            The destination configuration, filled in.

        Raises:
            If `U` has no setter for a non-default field, or refuses a value.

        Examples:

        ```mojo
        var source = ClusterLaunchConfig(
            grid_dim=Dim(4), block_dim=Dim(128), cluster_dim=Dim(2, 1, 1)
        )
        # Raises: `GridBlockLaunchConfig` has no cluster dimension.
        var destination = source.normalize_to[GridBlockLaunchConfig]()
        ```
        """
        ...


trait BlockExecutionConfig(ExecutionConfig):
    """An `ExecutionConfig` that launches SIMT thread blocks.

    It promises no grid, so it also fits SIMT devices without one.
    """

    def get_block_dim(self) -> Dim:
        """Returns the block dimensions.

        Returns:
            The number of threads in each dimension of a thread block.
        """
        ...

    def set_block_dim(mut self, var block_dim: Dim) raises HALError:
        """Sets the block dimensions.

        The default refuses, for a configuration whose block dimensions are
        fixed.

        Args:
            block_dim: The number of threads in each dimension of a block.

        Raises:
            If the configuration can't hold `block_dim`.
        """
        raise HALError(
            STATUS_UNSUPPORTED,
            message="this configuration's block dimensions can't be set",
        )


trait GridBlockExecutionConfig(BlockExecutionConfig):
    """An `ExecutionConfig` that launches a grid of thread blocks."""

    def get_grid_dim(self) -> Dim:
        """Returns the grid dimensions.

        Returns:
            The number of thread blocks in each dimension of the grid.
        """
        ...

    def set_grid_dim(mut self, var grid_dim: Dim) raises HALError:
        """Sets the grid dimensions.

        The default refuses, for a configuration whose grid is fixed.

        Args:
            grid_dim: The number of thread blocks in each dimension of the grid.

        Raises:
            If the configuration can't hold `grid_dim`.
        """
        raise HALError(
            STATUS_UNSUPPORTED,
            message="this configuration's grid dimensions can't be set",
        )


trait NearComputeGeneralPurposeScratchpadExecutionConfig(ExecutionConfig):
    """An `ExecutionConfig` that requests dynamic near-compute scratchpad
    memory, which is shared memory on GPUs."""

    def get_near_compute_scratchpad_usage(self) -> Int:
        """Returns the dynamic scratchpad memory to allocate.

        Returns:
            The number of bytes of dynamic shared memory per thread block.
        """
        ...

    def set_near_compute_scratchpad_usage(
        mut self, var usage: Int
    ) raises HALError:
        """Sets the dynamic scratchpad memory to allocate.

        Args:
            usage: The number of bytes of dynamic shared memory per block.

        Raises:
            If the configuration can't hold `usage`.
        """
        ...


trait ClusterExecutionConfig(GridBlockExecutionConfig):
    """An `ExecutionConfig` that groups thread blocks into clusters.

    Launching one on a target without cluster launch fails to compile.
    """

    def get_cluster_dim(self) -> Dim:
        """Returns the cluster dimensions.

        Returns:
            The number of thread blocks in each dimension of a cluster.
        """
        ...

    def set_cluster_dim(mut self, var cluster_dim: Dim) raises HALError:
        """Sets the cluster dimensions.

        Args:
            cluster_dim: The number of thread blocks in each dimension of a
                cluster.

        Raises:
            If the configuration can't hold `cluster_dim`.
        """
        ...


comptime GridBlockLaunchConfig = GPUExecutionConfiguration[]
"""A portable launch configuration: grid, block, and dynamic shared memory.

A dynamic shared memory request above the target's default limit raises
the kernel's limit, so no `func_attribute` is needed.
"""


comptime ClusterLaunchConfig = GPUExecutionConfiguration[has_cluster_dim=True]
"""A launch configuration that groups thread blocks into clusters.

Launching with this configuration fails to compile on a target without
cluster launch.
"""
