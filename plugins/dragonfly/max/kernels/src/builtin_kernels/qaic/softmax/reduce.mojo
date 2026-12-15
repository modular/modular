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

from std.math import iota as std_iota, max
from std.sys import simd_width_of
from std.utils import StaticTuple
from qaic_std.qshim import QShimThreadSyncStruct

comptime bin_op = def(lhs: SIMD, rhs: type_of(lhs)) thin -> type_of(lhs)


@inline(.always)
def reduce[op: bin_op](vec: SIMD) -> type_of(vec):
    var reduced = vec

    comptime for i in range(8, -1, -1):
        comptime if (1 << i) < vec.length:
            reduced = op(reduced, reduced.rotate_right[1 << i]())
    return reduced


@inline(.always)
def reduce_tuple[
    dtype: DType,
    width: SIMDLength,
    //,
    op: bin_op,
](tuple: StaticTuple[SIMD[dtype, width], _]) -> SIMD[dtype, width]:
    comptime assert (
        tuple.size & (tuple.size - 1)
    ) == 0, "size must be power of two"

    var result = tuple

    comptime for i in range(tuple.size):
        comptime step = tuple.size >> (i + 1)

        comptime if step > 0:
            comptime for j in range(step):
                result[j] = op(result[j], result[j + step])

    return result[0]


@inline(.always)
def reduce_tuple[
    dtype: DType,
    width: SIMDLength,
    element_type: TrivialRegisterPassable,
    //,
    op: def(element_type, element_type) thin -> element_type,
](tuple: StaticTuple[element_type, _]) -> element_type:
    comptime assert (
        tuple.size & (tuple.size - 1)
    ) == 0, "size must be power of two"

    var result = tuple

    comptime for i in range(tuple.size):
        comptime step = tuple.size >> (i + 1)

        comptime if step > 0:
            comptime for j in range(step):
                result[j] = op(result[j], result[j + step])

    return result[0]


comptime reduce_add = reduce[SIMD.__add__]
comptime reduce_max = reduce[max]


@inline(.always)
def reduce_sum_f32x4(
    a0: SIMD[.float32, 64],
    a1: SIMD[.float32, 64],
    a2: SIMD[.float32, 64],
    a3: SIMD[.float32, 64],
) -> SIMD[.float32, 32]:
    """Reduces four 64-lane fp32 accumulators to their four horizontal sums,
    packed four-per-group and replicated across a 32-lane vector.

    Amortizes the horizontal reduction across the four inputs: each key is
    first packed into its own lane of a group-of-four, then a single shared
    fold tree collapses all four sums at once (instead of four independent
    64-lane log-tree reduces). Lane `4*m + r` of the result holds
    `reduce_add(a_r)` for every group `m` (`r = 0..3`), so a caller can splice
    four adjacent scores straight into a packed score vector.

    This is the Mojo/HVX analogue of llama.cpp `hvx_vec_reduce_sum_f32x4`
    (`hvx-reduce.h`), adapted to the width-64 fp32 accumulator the decode QK
    GEMV produces (the fp16 x fp16 -> fp32 MAC lands a vector pair). The
    reduction is order-independent, so it is not bit-identical to a per-key
    64-lane reduce; callers must tolerate fp32 reassociation noise.

    Args:
        a0: Key-0 partial products (summing all 64 lanes gives its dot).
        a1: Key-1 partial products.
        a2: Key-2 partial products.
        a3: Key-3 partial products.

    Returns:
        A 32-lane vector with `[s0, s1, s2, s3]` replicated every four lanes.
    """
    # Fold each 64-lane accumulator to 32 lanes. Offsets 0 and 32 are
    # multiples of the native fp32 vector width, so the slices lower to
    # `vector.extract` rather than a scalar copy loop.
    var h0 = a0.slice[32, offset=0]() + a0.slice[32, offset=32]()
    var h1 = a1.slice[32, offset=0]() + a1.slice[32, offset=32]()
    var h2 = a2.slice[32, offset=0]() + a2.slice[32, offset=32]()
    var h3 = a3.slice[32, offset=0]() + a3.slice[32, offset=32]()

    # Reduce keys 0 and 1 together. Interleaving gives one 64-lane vector with
    # key 0 in the even lanes and key 1 in the odd lanes; folding by even-lane
    # rotations keeps the two parity classes independent, so a single shared
    # log-tree reduces both at once. Widths stay <= 64 (two HVX registers) --
    # a 128-lane intermediate legalizes into a very large / slow-to-compile
    # unroll on the 32-lane-fp32 HVX target, so it is deliberately avoided.
    var p01 = h0.interleave(h1)
    p01 = p01 + p01.rotate_right[32]()
    p01 = p01 + p01.rotate_right[16]()
    p01 = p01 + p01.rotate_right[8]()
    p01 = p01 + p01.rotate_right[4]()
    p01 = p01 + p01.rotate_right[2]()  # even lanes = s0, odd lanes = s1

    var p23 = h2.interleave(h3)
    p23 = p23 + p23.rotate_right[32]()
    p23 = p23 + p23.rotate_right[16]()
    p23 = p23 + p23.rotate_right[8]()
    p23 = p23 + p23.rotate_right[4]()
    p23 = p23 + p23.rotate_right[2]()  # even lanes = s2, odd lanes = s3

    # Merge into a 32-lane vector holding [s0, s1, s2, s3] every four lanes:
    # lanes with (lane % 4) < 2 take p01 (s0 at even, s1 at odd); the rest take
    # p23 (s2 at even, s3 at odd).
    comptime pick01 = (std_iota[.int32, 32]() & SIMD[.int32, 32](3)).lt(
        SIMD[.int32, 32](2)
    )
    return pick01.select(p01.slice[32, offset=0](), p23.slice[32, offset=0]())
