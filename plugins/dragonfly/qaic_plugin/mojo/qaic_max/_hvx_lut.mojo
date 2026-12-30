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
"""`vlut16` table lookups for HVX float32 coefficient tables."""

from std.memory import bitcast
from std.sys import llvm_intrinsic


def half_table(c: SIMD[.float32, 16], hi: Bool) -> SIMD[.int32, 32]:
    """Returns a `vlut16` table with the low or high 16 bits of `c` in the
    low half of words 0 to 15."""
    var bits = bitcast[.int32, 16](c)
    var half = ((bits >> 16) if hi else bits) & 0xFFFF
    return half.join(SIMD[.int32, 16](0))


@inline(.always)
def vlut16(idx: SIMD[.int32, 32], table: SIMD[.int32, 32]) -> SIMD[.int32, 32]:
    """Returns `table.h[2 * idx[i]]` for each halfword `i`, in lane order.

    `idx` holds one index in 0..15 per halfword, in the low byte. The high
    byte must not match, so set it to 0xF0.
    """
    var pair = llvm_intrinsic[
        "llvm.hexagon.V6.vlutvwh.128B",
        SIMD[.int32, 64],
        has_side_effect=False,
    ](idx, table, Int32(0))
    # Even bytes go to the low vector, odd bytes (all unmatched) to the high.
    return pair.slice[32]()


@inline(.always)
def lookup_f32[
    length: SIMDLength, //, c: SIMD[.float32, 16]
](idx: SIMD[.uint16, length]) -> SIMD[.float32, length]:
    """Returns `c[idx[i]]` for each of the 64 indices in `idx`."""
    comptime lo_table = half_table(c, False)
    comptime hi_table = half_table(c, True)
    var i = bitcast[.int32, 32](idx)
    var lo = vlut16(i, lo_table)
    var hi = vlut16(i, hi_table)
    # Interleave halfwords: word i = lo.h[i] | hi.h[i] << 16.
    var words = llvm_intrinsic[
        "llvm.hexagon.V6.vshuffvdd.128B",
        SIMD[.int32, 64],
        has_side_effect=False,
    ](hi, lo, Int32(-2))
    return bitcast[.float32, length](words)
