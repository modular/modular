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
from max.gpu.host.info import get_gpu_info


def machine_definition_spec() -> DeviceSpec:
    comptime arch = _accelerator_arch()
    comptime if arch != "":
        comptime info = get_gpu_info[arch]()

        return DeviceSpec(arch, materialize[info]())
    else:
        return DeviceSpec(arch, None)
