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
"""Implements the gpu host package."""


from .info import default_accelerator, get_gpu_target
from ._dump import dump_kernel

from ._legacy.constant_memory_mapping import ConstantMemoryMapping
from ._legacy.device_attribute import DeviceAttribute
from max._driver.max_license.device_context_dispatch.device_context import (
    DeviceContext,
)
from max._driver.max_license.device_context_dispatch.device_buffer import (
    DeviceBuffer,
)
from max._driver.max_license.device_context_dispatch.dma_buf import (
    export_dma_buf,
)
from max._driver.max_license.device_context_dispatch.host_buffer import (
    HostBuffer,
)
from max._driver.max_license.device_context_dispatch.device_pointer import (
    DevicePointer,
)
from max._driver.max_license.device_context_dispatch.device_function import (
    DeviceExternalFunction,
    DeviceFunction,
)
from max._driver.max_license.device_context_dispatch.host_types import (
    CompletionFlag,
    Device,
    DeviceContextArray,
    DeviceEvent,
    DeviceMulticastBuffer,
    DeviceStream,
)
from max._driver.max_license.device_context_dispatch.backend_names import (
    CUDA_get_current_context,
)
from max.gpu.host._legacy.device_context import DefaultDeviceTypeEncoder
from max.gpu.host._driver_handles import (
    _CString,
    _DeviceBufferCpp,
    _DeviceContextPtr,
    _DeviceFunctionPtr,
)
from max.gpu.host._driver_common import HostRegisterFlags, _checked
from max.gpu.host._vendor_handles import (
    CUcontext,
    CUmodule,
    CUstream,
    _CUstream_st,
    hipDevice_t,
    hipStream_t,
)
from max.gpu.host._driver_common import (
    _check_dim_in_range,
)
from std.builtin.device_passable import DeviceTypeEncoder
from max._driver.max_license.hal.execution_config import (
    GPUExecutionConfiguration,
)
from ._legacy.dim import Dim
from .launch_config import (
    BlockExecutionConfig,
    ClusterExecutionConfig,
    ClusterLaunchConfig,
    ExecutionConfig,
    GridBlockExecutionConfig,
    GridBlockLaunchConfig,
    NearComputeGeneralPurposeScratchpadExecutionConfig,
)
from ._legacy.func_attribute import Attribute, FuncAttribute
from ._legacy.launch_attribute import (
    LaunchAttribute,
    LaunchAttributeID,
    LaunchAttributeValue,
    SharedMemoryMode,
)
from max._driver.max_license.device_context_dispatch.graph_names import (
    DeviceGraph,
    DeviceGraphBuilder,
    DeviceGraphCache,
    DeviceGraphInput,
    DeviceGraphInputKind,
    DeviceGraphNode,
    StableAddr,
)
from max._driver.max_license.device_context_dispatch.vendor import (
    CUDA,
    CUDA_MODULE,
    HIP,
    HIP_MODULE,
)
from ._legacy._kernel_load_gate import (
    CollectiveEnqueueScope,
    CollectiveGate,
    KernelLoadScope,
)
from max._driver.max_license.device_context_dispatch.metal_capture import (
    _end_metal_trace_capture,
    _set_metal_gpu_print_enabled,
    _start_metal_trace_capture,
)
from ._legacy._tensormap import SwizzleMode, create_tensormap_im2col
from ._legacy._tracing import (
    LIBRARY_PATHS,
    Color,
    RangeID,
    _end_range,
    _is_enabled,
    _is_enabled_details,
    _load_library,
    _mark,
    _start_range,
)
