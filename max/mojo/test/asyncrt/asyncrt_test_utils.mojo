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

from std.sys.defines import get_defined_string
from std.sys import CompilationTarget

from max.gpu.host import DeviceContext
from max.gpu.host.info import get_gpu_info, default_accelerator

comptime api_cfg = get_defined_string["MODULAR_ASYNCRT_DEVICE_CONTEXT_V2"]()

comptime test_target = CompilationTarget[
    _mlir_value=(
        CompilationTarget.current()
        ._mlir_value if (api_cfg == "cpu") else default_accelerator()
        ._mlir_value
    )
]()


def create_test_device_context(
    *, device_id: Int = 0
) raises -> DeviceContext[test_target]:
    return DeviceContext[test_target](device_id=device_id)
