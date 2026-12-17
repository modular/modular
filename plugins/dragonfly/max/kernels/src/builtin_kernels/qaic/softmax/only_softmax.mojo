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

from .exp import exp_approx, pred
from qaic_max._qaic_target_info import default_qaic_accelerator
from std.math import max
from .reduce import (
    reduce,
    reduce_tuple,
    reduce_add,
    reduce_max,
)
from std.utils import StaticTuple
from std.utils.numerics import min_or_neg_inf
from std.sys import (
    bit_width_of,
    simd_width_of,
    align_of,
    masked_load,
    masked_store,
)


@inline(.always)
def get_unroll_factor[dtype: DType]() -> Int:
    return bit_width_of[dtype, target=default_qaic_accelerator()]() // 8


@fieldwise_init
struct OnlineState[dtype: DType, width: Int](TrivialRegisterPassable):
    var max: SIMD[Self.dtype, Self.width]
    var sum: SIMD[Self.dtype, Self.width]

    def __init__(out self):
        self.max = SIMD[Self.dtype, Self.width](min_or_neg_inf[Self.dtype]())
        self.sum = SIMD[Self.dtype, Self.width](0)

    @inline(.always)
    def update(mut self, vec: SIMD[Self.dtype, Self.width]):
        var new_max = reduce_max(max(self.max, vec))
        self.sum = self.sum * exp_approx((self.max - new_max)) + exp_approx(
            (vec - new_max)
        )
        self.max = new_max

    @inline(.always)
    def reduce(mut self):
        self.max = reduce_max(self.max)
        self.sum = reduce_add(self.sum)

    # followed the exact update pattern;
    # not sure about the correctness
    # as of now this is unused, but will be helpul for flash attn;
    @staticmethod
    @inline(.always)
    def merge(lhs: Self, rhs: Self) -> Self:
        var new_max = reduce_max(max(lhs.max, rhs.max))

        var scale_lhs = exp_approx(lhs.max - new_max)
        var scale_rhs = exp_approx(rhs.max - new_max)

        return Self(max=new_max, sum=lhs.sum * scale_lhs + rhs.sum * scale_rhs)


# this 2pass algorithm will useful for flash attn;
# but anyway we are going to use the softmax crouton for hmx;
# this will be useful when working with hvx version of flash attn;
@align(128)
struct OnlineSoftmax[
    dtype: DType,
    unroll: Int = get_unroll_factor[dtype](),
    /,
    *,
    partial: Bool = False,
]:
    # ===-----------------------------------------------------------------------===
    # Comptime Constants
    # ===-----------------------------------------------------------------------===

    comptime width = simd_width_of[
        Self.dtype, target=default_qaic_accelerator()
    ]()
    comptime unrolled_size = Self.width * Self.unroll

    comptime min = SIMD[Self.dtype, Self.width](min_or_neg_inf[Self.dtype]())

    # ===-----------------------------------------------------------------------===
    # Runtime Variables
    # ===-----------------------------------------------------------------------===

    var unrolled_elems: Int
    var hw_width_elems: Int
    var has_tail: Bool
    var tail_elems: Int
    var mask: SIMD[.bool, Self.width]

    @inline(.always)
    def __init__(out self, length: Int):
        assert length > 0, "length must be greater than 0"
        self.hw_width_elems = (length // Self.width) * Self.width
        self.unrolled_elems = (
            length // Self.unrolled_size
        ) * Self.unrolled_size
        self.tail_elems = length - self.hw_width_elems
        self.has_tail = self.tail_elems > 0
        self.mask = pred[Self.width](self.tail_elems)

    # ===-----------------------------------------------------------------------===
    # STEP 1: find the runningMax and runningSum in each batch.
    #   runningMax = -∞
    #   runningSum = 0
    #   STAGE 1:
    #   for i = 0 to N do
    #     newMax = max(runningMax, Input[i])
    #     runningSum = runningSum*exp(runningMax-newMax) + exp(Input[i]-newMax)
    #     runningMax = newMax
    #   end for
    # ===-----------------------------------------------------------------------===

    @inline(.always)
    def pass1(
        self,
        input: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        old_states: Optional[OnlineState[Self.dtype, Self.width]],
    ) -> OnlineState[Self.dtype, Self.width]:
        var states = old_states.or_else(OnlineState[Self.dtype, Self.width]())

        for i in range(0, self.hw_width_elems, Self.width):
            var vec = input.unsafe_load[Self.width](i)

            states.update(vec)

        # We currently use masked SIMD ops for tail handling.
        # for very small tails (eg. 1 or 2) can directly use scalar handling;
        # TODO: later add a knob to switch between scalar and masked;
        # anyway exp is expensive; if tail is width // 4 or 3; then we go to scalar
        if self.has_tail:
            var vec = masked_load[
                dtype=Self.dtype,
                size=Self.width,
                alignment=align_of[Self.dtype](),
            ](
                addr=(input.unsafe_offset(self.hw_width_elems)),
                mask=self.mask,
                passthrough=Self.min,
            )
            states.update(vec)

        comptime if not Self.partial:
            states.reduce()

        return states

    # ===-----------------------------------------------------------------------===
    # Step 2:
    #   for i = 0 to N do
    #     Output[i] = exp(Input[i] - runningMax) / runningSum
    #   end for
    # ===-----------------------------------------------------------------------===

    @inline(.always)
    def pass2(
        self,
        output: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        input: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        states: OnlineState[Self.dtype, Self.width],
    ):
        var row_max = states.max
        var row_sum = states.sum[0]

        var inv = Scalar[Self.dtype](1) / row_sum

        var inv_vec = SIMD[Self.dtype, Self.width](inv)

        for i in range(0, self.unrolled_elems, Self.unrolled_size):
            comptime for k in range(Self.unroll):
                var vec = input.unsafe_load[Self.width](i + k * Self.width)
                var norm = exp_approx((vec - row_max)) * inv_vec
                output.unsafe_store[width=Self.width](i + k * Self.width, norm)

        for i in range(self.unrolled_elems, self.hw_width_elems, Self.width):
            var vec = input.unsafe_load[Self.width](i)
            var norm = exp_approx((vec - row_max)) * inv_vec
            output.unsafe_store[width=Self.width](i, norm)

        # We currently use masked SIMD ops for tail handling.
        # for very small tails (eg. 1 or 2) can directly use scalar handling;
        # TODO: later add a knob to switch between scalar and masked;
        # anyway exp is expensive; if tail is width // 4 or 3; then we go to scalar
        if self.has_tail:
            var vec = masked_load[
                dtype=Self.dtype,
                size=Self.width,
                alignment=align_of[Self.dtype](),
            ](
                addr=(input.unsafe_offset(self.hw_width_elems)),
                mask=self.mask,
                passthrough=SIMD[Self.dtype, Self.width](0),
            )

            var norm = exp_approx((vec - row_max)) * inv_vec

            masked_store[size=Self.width, alignment=align_of[Self.dtype]()](
                value=norm,
                addr=(output.unsafe_offset(self.hw_width_elems)),
                mask=self.mask,
            )

    @inline(.always)
    def __call__(
        self,
        output: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        input: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
    ):
        var states = self.pass1(input, None)
        self.pass2(output, input, states)


@align(128)
struct Softmax3Pass[
    dtype: DType,
    unroll: Int = get_unroll_factor[dtype](),
    /,
    *,
    partial: Bool = False,
]:
    # ===-----------------------------------------------------------------------===
    # Comptime Constants
    # ===-----------------------------------------------------------------------===

    comptime width = simd_width_of[
        Self.dtype, target=default_qaic_accelerator()
    ]()
    comptime unrolled_size = Self.width * Self.unroll

    comptime min = min_or_neg_inf[Self.dtype]()

    # ===-----------------------------------------------------------------------===
    # Runtime Variables
    # ===-----------------------------------------------------------------------===

    var unrolled_elems: Int
    var hw_width_elems: Int
    var has_tail: Bool
    var tail_elems: Int
    var mask: SIMD[.bool, Self.width]

    @inline(.always)
    def __init__(out self, length: Int):
        assert length > 0, "length must be greater than 0"
        self.hw_width_elems = (length // Self.width) * Self.width
        self.unrolled_elems = (
            length // Self.unrolled_size
        ) * Self.unrolled_size
        self.tail_elems = length - self.hw_width_elems
        self.has_tail = self.tail_elems > 0
        self.mask = pred[Self.width](self.tail_elems)

    # ===-----------------------------------------------------------------------===
    # Pass 1: compute row_max
    # ===-----------------------------------------------------------------------===

    @inline(.always)
    def pass1(
        self,
        input: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
    ) -> SIMD[Self.dtype, Self.width]:
        # here we use static array which compiler reduces to individual registers;
        # only if accessed through comptime index;
        # so that we can get ILP;
        var unrolled_max: StaticTuple[
            SIMD[Self.dtype, Self.width], Self.unroll
        ] = {fill = SIMD[Self.dtype, Self.width](Self.min)}

        for i in range(0, self.unrolled_elems, Self.unrolled_size):
            comptime for k in range(Self.unroll):
                var vec = input.unsafe_load[Self.width](i + k * Self.width)
                unrolled_max[k] = max(unrolled_max.get[k](), vec)

        var running_max = reduce_tuple[max](unrolled_max)

        for i in range(self.unrolled_elems, self.hw_width_elems, Self.width):
            running_max = max(running_max, input.unsafe_load[Self.width](i))

        # We currently use masked SIMD ops for tail handling.
        # for very small tails (eg. 1 or 2) can directly use scalar handling;
        # TODO: later add a knob to switch between scalar and masked;
        if self.has_tail:
            var vec = masked_load[
                dtype=Self.dtype,
                size=Self.width,
                alignment=align_of[Self.dtype](),
            ](
                addr=(input.unsafe_offset(self.hw_width_elems)),
                mask=self.mask,
                passthrough=SIMD[Self.dtype, Self.width](Self.min),
            )
            running_max = max(running_max, vec)

        comptime if Self.partial:
            return running_max

        return reduce_max(running_max)

    # ===-----------------------------------------------------------------------===
    # Pass 2: exp(x - max), accumulate sum, write exp to output
    # ===-----------------------------------------------------------------------===

    @inline(.always)
    def pass2(
        self,
        output: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        input: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        row_max: SIMD[Self.dtype, Self.width],
    ) -> SIMD[Self.dtype, Self.width]:
        # here we use static array which compiler reduces to individual registers;
        # only if accessed through comptime index;
        # so that we can get ILP;
        var unrolled_sum: StaticTuple[
            SIMD[Self.dtype, Self.width], Self.unroll
        ] = {fill = SIMD[Self.dtype, Self.width](0)}

        for i in range(0, self.unrolled_elems, Self.unrolled_size):
            comptime for k in range(Self.unroll):
                var vec = input.unsafe_load[Self.width](i + k * Self.width)
                var exp_vec = exp_approx(vec - row_max)
                unrolled_sum[k] = unrolled_sum.get[k]() + exp_vec
                output.unsafe_store[Self.width](i + k * Self.width, exp_vec)

        var running_sum = reduce_tuple[SIMD.__add__](unrolled_sum)

        for i in range(self.unrolled_elems, self.hw_width_elems, Self.width):
            var vec = input.unsafe_load[Self.width](i)
            var exp_vec = exp_approx(vec - row_max)
            running_sum += exp_vec
            output.unsafe_store[Self.width](i, exp_vec)

        # We currently use masked SIMD ops for tail handling.
        # for very small tails (eg. 1 or 2) can directly use scalar handling;
        # TODO: later add a knob to switch between scalar and masked;
        # anyway exp is expensive; if tail is width // 4 or 3; then we go to scalar
        if self.has_tail:
            var vec = masked_load[
                dtype=Self.dtype,
                size=Self.width,
                alignment=align_of[Self.dtype](),
            ](
                addr=(input.unsafe_offset(self.hw_width_elems)),
                mask=self.mask,
                passthrough=SIMD[Self.dtype, Self.width](0),
            )
            var exp_vec = exp_approx(vec - row_max)
            var exp_valid = self.mask.select(
                exp_vec, SIMD[Self.dtype, Self.width](0)
            )
            running_sum += exp_valid
            masked_store[size=Self.width, alignment=align_of[Self.dtype]()](
                value=exp_valid,
                addr=(output.unsafe_offset(self.hw_width_elems)),
                mask=self.mask,
            )

        comptime if Self.partial:
            return running_sum

        return reduce_add(running_sum)

    # ===-----------------------------------------------------------------------===
    # Pass 3: divide stored exp values by sum and store back to output
    # ===-----------------------------------------------------------------------===

    @inline(.always)
    def pass3(
        self,
        output: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        sum: Scalar[Self.dtype],
    ):
        var inv = Scalar[Self.dtype](1) / sum
        var inv_vec = SIMD[Self.dtype, Self.width](inv)

        for i in range(0, self.unrolled_elems, Self.unrolled_size):
            comptime for k in range(Self.unroll):
                var vec = output.unsafe_load[Self.width](i + k * Self.width)
                output.unsafe_store[Self.width](
                    i + k * Self.width, vec * inv_vec
                )

        for i in range(self.unrolled_elems, self.hw_width_elems, Self.width):
            var vec = output.unsafe_load[Self.width](i)
            output.unsafe_store[Self.width](i, vec * inv_vec)

        # We currently use masked SIMD ops for tail handling.
        # for very small tails (eg. 1 or 2) can directly use scalar handling;
        # TODO: later add a knob to switch between scalar and masked;
        if self.has_tail:
            var vec = masked_load[
                dtype=Self.dtype,
                size=Self.width,
                alignment=align_of[Self.dtype](),
            ](
                addr=(output.unsafe_offset(self.hw_width_elems)),
                mask=self.mask,
                passthrough=SIMD[Self.dtype, Self.width](0),
            )
            masked_store[size=Self.width, alignment=align_of[Self.dtype]()](
                value=vec * inv_vec,
                addr=(output.unsafe_offset(self.hw_width_elems)),
                mask=self.mask,
            )

    @inline(.always)
    def __call__(
        self,
        output: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        input: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
    ):
        var row_max = self.pass1(input)
        var row_sum = self.pass2(output, input, row_max)
        self.pass3(output, row_sum[0])
