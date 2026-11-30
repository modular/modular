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

from std.sys.info import CompilationTarget

from .._trait import HalPluginHooks
from ..._machine import DeviceRef, DeviceSpec
from ...execution_config.gpu_execution_config import GPUExecutionConfiguration
from ...extensions.cuda import CUDAHALExtensions


def _supports_cluster_launch[target: CompilationTarget]() -> Bool:
    """Returns whether a target can launch thread block clusters.

    True on sm_90, sm_100, sm_101, sm_103 and sm_110, with or without the `a`
    suffix.

    sm_120 and sm_121 can launch clusters but have no multicast, which cluster
    kernels rely on, so they are left out.

    Parameters:
        target: The compilation target to check.

    Returns:
        True if `target` supports cluster launch.
    """
    return (
        target._is_sm_9x()
        or target._has_blackwell_tcgen05()
        or target._is_sm_110x()
    )


struct CudaHalPluginHooks(HalPluginHooks):
    comptime ExecutionConfigType[device: DeviceRef] = GPUExecutionConfiguration[
        has_cluster_dim=_supports_cluster_launch[
            DeviceSpec.target[device.spec]()
        ](),
        has_launch_attributes=True,
        has_constant_memory=True,
    ]
    """Returns the execution configuration for the given device."""

    comptime extensions = CUDAHALExtensions
