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
"""Lists the target collections and the name-keyed MAX plugins of a build.

Replaces the base `max/mojo/max/_plugin/_overlay.mojo` in the
plugin's overlay layer to add `OpenCLTargetCollection`. Keep it
in sync with the base file.
"""

from std._plugin.selector import PluginSelector
from std._gpu.host.info import TargetAcceleratorCollection

from ._trait import DefaultTargets, MaxPlugin
from .cuda.targets import CudaTargets
from .hip.targets import HipTargets
from .metal.targets import MetalTargets
from .opencl.targets import OpenCLTargetCollection

# The OpenCL targets carry their MAX plugin in their payload, as the builtin
# targets do, so this stays the same as the base.
comptime MAX_PLUGINS = PluginSelector[Trait=MaxPlugin]

# `DefaultTargets` must stay first: it holds the "no accelerator" placeholder
# that target-list consumers skip by position.
comptime TARGETS = TypeList.Of[
    Trait=TargetAcceleratorCollection,
    DefaultTargets,
    CudaTargets,
    HipTargets,
    MetalTargets,
    OpenCLTargetCollection,
]()
