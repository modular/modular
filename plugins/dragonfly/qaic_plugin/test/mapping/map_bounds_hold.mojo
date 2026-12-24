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

# The bounds predicate `DeferredBuffer.map` refuses a region through, on the
# host: a zero count, a region past the buffer's end, a count past the
# device `Int` range, and a byte size past the map's 32-bit parameter.

# RUN: %mojo %s

from qaic_max.mapping import map_bounds_hold

comptime _SHIFT = 2  # A 4-byte element type.


def main():
    comptime elems = UInt64(1 << 28)  # 2^28 elements of 4 bytes: 1 GiB.

    # A region the buffer holds.
    assert map_bounds_hold(elems, UInt64(0), UInt32(1), _SHIFT)
    assert map_bounds_hold(elems, UInt64(1 << 27), UInt32(1 << 27), _SHIFT)

    # A zero count maps nothing.
    assert not map_bounds_hold(elems, UInt64(0), UInt32(0), _SHIFT)

    # Past the end: the offset alone, or the offset and count together.
    assert not map_bounds_hold(elems, UInt64(elems + 1), UInt32(1), _SHIFT)
    assert not map_bounds_hold(
        elems, UInt64(1 << 27), UInt32(1 << 27) + 1, _SHIFT
    )

    # A count past the device `Int` range is refused, not read as its
    # `UInt32` bit pattern.
    assert not map_bounds_hold(elems, UInt64(0), UInt32(Int.max) + 1, _SHIFT)

    # A byte size past the map's 32-bit parameter: 2^30 elements of 4
    # bytes is 4 GiB.
    assert not map_bounds_hold(
        UInt64(1 << 32), UInt64(0), UInt32(1 << 30), _SHIFT
    )
    print("map_bounds_hold: all cases hold")
