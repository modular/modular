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
"""Adds `DeviceContext.qaic()`, which builds a context for a QAIC device."""

from max.gpu.host import DeviceContext

from qaic_max._qaic_target_info import default_qaic_accelerator


__extension DeviceContext:
    # Note: Does not depend on `default_accelerator()` being able to resolve to
    #       a QAIC target.
    @staticmethod
    def qaic(
        device_id: Int = 0,
    ) raises -> DeviceContext[default_qaic_accelerator()]:
        """Constructs a `DeviceContext` for a QAIC device.

        Args:
            device_id: ID of the QAIC device.

        Returns:
            A context for the QAIC device `device_id`.

        Raises:
            If device initialization fails or the device is not available.
        """
        return DeviceContext[default_qaic_accelerator()](
            device_id=device_id, api="qaic"
        )
