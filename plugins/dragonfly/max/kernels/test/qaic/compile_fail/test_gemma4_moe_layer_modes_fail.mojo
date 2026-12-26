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

# RUN: not %mojo -D MODE=1 %s 2>&1 | FileCheck %s --check-prefix=EARLY
# RUN: not %mojo -D MODE=2 %s 2>&1 | FileCheck %s --check-prefix=MEGA
# RUN: not %mojo -D MODE=3 %s 2>&1 | FileCheck %s --check-prefix=ROUTE
# RUN: not %mojo -D MODE=4 %s 2>&1 | FileCheck %s --check-prefix=DEFERRED
# RUN: not %mojo -D MODE=5 %s 2>&1 | FileCheck %s --check-prefix=EXCLUSIVE
# RUN: not %mojo -D MODE=6 %s 2>&1 | FileCheck %s --check-prefix=INT8
#
# The fused Gemma 4 MoE layer group rejects the mode combinations its
# multi-row bodies can't run.

from std.sys.defines import get_defined_int

from builtin_kernels.qaic.ffn_mega_moe.ffn_route_layer import (
    check_route_ffn_modes,
)
from builtin_kernels.qaic.ffn_mega_moe.gemma4_moe_layer import (
    check_layer_modes,
)


def main():
    comptime mode = get_defined_int["MODE", 0]()
    # EARLY: the early transfers are one-row only
    comptime if mode == 1:
        check_layer_modes[True, False, True, 0]()
    # MEGA: mega_ffn is multi-row
    comptime if mode == 2:
        check_layer_modes[False, True, False, 0]()
    # ROUTE: route_only is multi-row
    comptime if mode == 3:
        check_route_ffn_modes[True, False, False, False, True]()
    # DEFERRED: the deferred-KV mode is one-row only
    comptime if mode == 4:
        check_layer_modes[True, False, False, 0, True]()
    # EXCLUSIVE: the deferred-KV and DMA-KV modes are exclusive
    comptime if mode == 5:
        check_layer_modes[False, False, False, 0, True, True]()
    # INT8: the deferred-KV and DMA-KV modes are fp16 only
    comptime if mode == 6:
        check_layer_modes[True, False, False, 0, False, True, True]()
