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
"""Static Device Information.

Provides types and helpers for describing individual computational
devices to be used within the Mojo metaprogramm.
"""

from std.sys.info import CompilationTarget

from max.gpu.host.info import GPUInfo


@fieldwise_init
struct DeviceSpec[device_target: CompilationTarget](
    Copyable,
    Movable,
):
    """
    A DeviceSpec represents a single model/sku of device.
    It enumerates identifying information and provides sufficiently
    detailed information to compile for a device and to set up a
    control plane for it at runtime.

    Fields within this should be considered const,
    with DeviceSpec being a _static_ description
    of the device as it exists.

    Parameters:
        device_target: The compilation target of the device.
    """

    var info: Optional[GPUInfo]
    """
    Extended device information that has not yet been inlined into DeviceSpec.
    This is not expected to be optional "forever", but is necessary to allow the Python
    HAL bindings to not require a non-CPU-device be connected to the system to import them.
    See DRIV-208.
    """

    @staticmethod
    def target[
        comptime_self: Self
    ]() -> CompilationTarget[_mlir_value=Self.device_target._mlir_value]:
        """Returns the compilation target for this spec, to be used when setting
        up offload compilation for the device.

        Parameters:
            comptime_self: The `DeviceSpec` instance, available at compile time.

        Returns:
            The `CompilationTarget` instance for this device.
        """
        return {}
