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

from layout.coord import Coord
from layout.layout import row_major
from layout.tile_tensor import TileTensor
from std.sys import size_of

comptime DTYPE = DType.float32

# An HVX vector register is 128 B wide (see `+hvx-length128b` in build.sh).
# Deriving the lane count from that is deliberate: `simd_width_of[DTYPE]()`
# without an explicit target reports the *host* width — 4 here — and silently
# emits near-scalar code.
comptime LANES = 128 // size_of[DTYPE]()

# Extent is a call-time argument, so the layout is runtime-shaped.
comptime Buffer = TileTensor[
    DTYPE, type_of(row_major(0)), origin=MutUnsafeAnyOrigin
]


@export
def mojo_vadd_f32(
    lhs: Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin],
    rhs: Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin],
    result: Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin],
    element_count: Int,
) abi(.c):
    """Adds two vectors elementwise.

    Raw pointers appear only because the skel calls this across the C ABI. They
    are wrapped immediately so all indexing goes through `TileTensor`.
    """
    var extent = row_major(element_count)
    var lhs_buffer = Buffer(ptr=lhs, layout=extent)
    var rhs_buffer = Buffer(ptr=rhs, layout=extent)
    var result_buffer = Buffer(ptr=result, layout=extent)

    var vectorized_end = element_count - (element_count % LANES)
    for i in range(0, vectorized_end, LANES):
        result_buffer.store[LANES](
            Coord(i),
            lhs_buffer.load[LANES](Coord(i)) + rhs_buffer.load[LANES](Coord(i)),
        )

    for i in range(vectorized_end, element_count):
        result_buffer.store[1](
            Coord(i),
            lhs_buffer.load[1](Coord(i)) + rhs_buffer.load[1](Coord(i)),
        )
