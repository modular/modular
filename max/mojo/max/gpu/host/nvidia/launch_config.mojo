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
"""NVIDIA launch configurations that carry CUDA launch attributes.

Launch attributes, such as programmatic dependent launch (PDL), are an NVIDIA
performance capability, so they live here rather than on the portable
`GridBlockLaunchConfig` and `ClusterLaunchConfig`. On an NVIDIA target,
`DeviceContext[].ContextExecutionConfigType` is one of the two configurations
below. Launching one on a target without launch attributes fails to compile.

```mojo
from max.gpu.host import DeviceContext, Dim
from max.gpu.host.nvidia import ClusterAttributeLaunchConfig
from max.gpu.primitives.grid_controls import PDLLevel, pdl_launch_attributes

def kernel():
    pass

with DeviceContext() as ctx:
    ctx.enqueue_function[kernel](
        execution_config=ClusterAttributeLaunchConfig(
            grid_dim=4,
            block_dim=128,
            cluster_dim=Dim(2, 1, 1),
            shared_mem_bytes=64 * 1024,
            attributes=pdl_launch_attributes(PDLLevel.ON),
        ),
    )
```
"""

from max._driver.max_license.hal.execution_config.gpu_execution_config import (
    GPUExecutionConfiguration,
)
from max._driver.max_license.hal.status import HALError

from .._legacy.launch_attribute import LaunchAttribute, LaunchAttributeID
from ..launch_config import ExecutionConfig


trait LaunchAttributeHolderExecutionConfig(ExecutionConfig):
    """An `ExecutionConfig` that carries CUDA launch attributes.

    Launching one on a target without launch attributes fails to compile. The
    attributes can't set a cluster dimension: a cluster comes only from a
    `ClusterExecutionConfig`'s `get_cluster_dim()`, and a launch whose
    attributes hold one raises.
    """

    def get_launch_attributes[
        o: ImmOrigin
    ](ref[o] self) -> Span[LaunchAttribute, o]:
        """Returns the launch attributes.

        Parameters:
            o: The origin of `self`.

        Returns:
            The attributes to apply to the launch.
        """
        ...

    def set_launch_attributes(
        mut self, var attributes: List[LaunchAttribute]
    ) raises HALError:
        """Sets the launch attributes.

        Args:
            attributes: The attributes to apply to the launch.

        Raises:
            If the configuration can't hold `attributes`.
        """
        ...

    def prepend_launch_attributes[
        o: ImmOrigin
    ](mut self, attributes: Span[LaunchAttribute, o]):
        """Puts `attributes` before the launch attributes already set.

        Parameters:
            o: The origin of `attributes`.

        Args:
            attributes: The attributes to put first.
        """
        ...


def _holds_cluster_dim_attribute[
    o: ImmOrigin
](attributes: Span[LaunchAttribute, o]) -> Bool:
    for ref attribute in attributes:
        if attribute.id == LaunchAttributeID.CLUSTER_DIMENSION:
            return True
    return False


comptime _CLUSTER_DIM_ATTRIBUTE_ERROR = (
    "a launch configuration's attributes can't set the cluster dimension;"
    " use ClusterAttributeLaunchConfig and its cluster_dim"
)


comptime GridBlockAttributeLaunchConfig = GPUExecutionConfiguration[
    has_launch_attributes=True
]
"""A launch configuration with grid, block, dynamic shared memory, and CUDA
launch attributes.

It works on every NVIDIA target. A dynamic shared memory request above the
target's default limit raises the kernel's limit, so no `func_attribute` is
needed.
"""


comptime ClusterAttributeLaunchConfig = GPUExecutionConfiguration[
    has_cluster_dim=True, has_launch_attributes=True
]
"""A launch configuration with thread block clusters, dynamic shared memory,
and CUDA launch attributes.

Launching with this configuration fails to compile on a target without
cluster launch, such as NVIDIA GPUs before sm_90.
"""
