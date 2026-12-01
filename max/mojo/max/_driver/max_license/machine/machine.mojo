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
"""Static Machine Information.

Provides types and helpers for describing a machine,
including its compositional view ("set of devices"),
control plane view (NUMA domains, device network
interconnects, etc), and associated data and metadata.
"""

from . import DeviceSpec
from std.sys.info import _accelerator_arch
from max.gpu.host.info import default_accelerator, get_gpu_info

comptime _arch = _accelerator_arch()

comptime machine_definition_spec = DeviceSpec[
    device_target=default_accelerator()
](Optional(get_gpu_info[_arch]()) if _arch != "" else None)
"""The spec of the one device this build targets.

It is the `--target-accelerator` device, or a device with no `info` and an
unknown target when the build has no accelerator."""
