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
"""The dim check for HAL launches of external functions.

An external launch goes to the stream directly, never to the plugin's
`enqueue`, so the launch path itself must check its dims.
"""

from std.reflection import SourceLocation

from max.gpu.host._driver_common import _check_dim_in_range
from max.gpu.host._legacy.dim import Dim


@inline(.always)
def _check_grid_block_dims[
    func_name: StringLiteral
](grid_dim: Dim, block_dim: Dim, location: SourceLocation) raises:
    _check_dim_in_range[func_name, "grid_dim"](grid_dim, location=location)
    _check_dim_in_range[func_name, "block_dim"](block_dim, location=location)
