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
"""Dragonfly state-space kernels for the Gated DeltaNet linear-attention path.

`conv1d` / `recurrence` are the two prefill+decode passes of the gated delta
rule, both mutating a slot-indexed pool in place; `group_rmsnorm` is the
per-head grouped output norm, including the sigmoid-after-norm output used by
Qwen's Gated DeltaNet; `decode_core` is the three fused into one decode-step
launch. `registrations` carries the
`@extensibility.register` structs and MUST be re-exported here (and this package
from the qaic `__init__.mojo`) or `mojo precompile` will not emit them and the
graph silently falls back to the builtin GPU kernels.
"""

from .conv1d import *
from .decode_core import *
from .decode_core2 import *
from .group_rmsnorm import *
from .recurrence import *
from .registrations import *
