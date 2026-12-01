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

Provides the type that describes an individual computational device to be
used within the Mojo metaprogram.
"""

from std.sys.info import CompilationTarget

comptime DeviceSpec = CompilationTarget
"""Describes a device by the compilation target that code for it is built for."""
