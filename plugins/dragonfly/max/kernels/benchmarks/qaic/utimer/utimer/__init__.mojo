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
"""Reads the NSP UTIMER, a fixed-rate timer that benchmarks use when the
PCYCLE rate differs between targets.
"""

from std.sys import inlined_assembly

comptime UTIMER_HZ: Int = 19_200_000
"""UTIMER tick rate, the same on every QAIC target."""


@inline(.always)
def read_utimer() -> UInt64:
    """Reads the UTIMER, a counter that ticks at `UTIMER_HZ`.

    Returns:
        The current UTIMER count, in ticks.
    """
    return inlined_assembly[
        "$0=c31:30", UInt64, constraints="=r", has_side_effect=True
    ]()
