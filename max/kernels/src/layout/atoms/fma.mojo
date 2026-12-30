# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Defines the multiply-accumulate atom every target has.

`Fma` is the matrix multiply-accumulate that needs no matrix unit: one A
element times `width` adjacent B elements, added into `width` adjacent
accumulators. A CPU issues it as one vector multiply-add. A GPU issues it as
`width` scalar `fma` instructions on one thread. All three operands are
registers, and the accumulators are updated when the call returns.

It conforms to `MmaAtom`, so code written against that trait runs on a
target with no tensor cores, and on a CPU.

You can import these APIs from the `layout.atoms.fma` module:

```mojo
from layout.atoms.fma import Fma
```
"""

from layout import ImmTileTensor, MutTileTensor, coord
from layout.atoms import (
    MmaAtom,
    Synchronous,
    broadcast_map,
    registers_map,
    same_engine,
)
from layout.layout import TensorLayout
from layout.tensor_engine import DefaultEngine, TensorEngine

from std.sys import align_of


@fieldwise_init
struct Fma[a_dt: DType, b_dt: DType, c_dt: DType, width: Int](MmaAtom):
    """A 1 x `width` x 1 multiply-accumulate on one thread's registers.

    A and B are converted to the accumulator's type before the multiply, so
    narrow inputs accumulate at the accumulator's precision.

    Parameters:
        a_dt: The element type of A.
        b_dt: The element type of B.
        c_dt: The element type of the accumulators.
        width: The B elements and accumulators of one issue, a power of two.
    """

    comptime shape_values = ParameterList.Of[1, Self.width, 1]().values
    """One issue is a 1 x `width` x 1 product."""
    comptime AsyncEngine = Synchronous
    """Ready when the call returns."""
    comptime a_dtype = Self.a_dt
    """The element type of A."""
    comptime b_dtype = Self.b_dt
    """The element type of B."""
    comptime c_dtype = Self.c_dt
    """The element type of the accumulators."""
    comptime AEngine = DefaultEngine[element_width=1]
    """A is a register."""
    comptime BEngine = DefaultEngine[element_width=1]
    """B is `width` registers."""
    comptime CEngine = DefaultEngine[element_width=1]
    """The accumulators are `width` registers."""
    comptime a_map = broadcast_map(Self.width)
    """Every index reads the one A register."""
    comptime b_map = registers_map(Self.width)
    """Index `v` reads B register `v`."""
    comptime c_map = registers_map(Self.width)
    """Index `v` updates accumulator register `v`."""

    @always_inline
    def __call__[
        TC: DType,
        LC: TensorLayout,
        EC: TensorEngine,
        TA: DType,
        LA: TensorLayout,
        EA: TensorEngine,
        TB: DType,
        LB: TensorLayout,
        EB: TensorEngine,
    ](
        self,
        c: MutTileTensor[TC, LC, Engine=EC, ...],
        a: ImmTileTensor[TA, LA, Engine=EA, ...],
        b: ImmTileTensor[TB, LB, Engine=EB, ...],
    ):
        """Issues the multiply-accumulate.

        Parameters:
            TC: The accumulators' element type.
            LC: The accumulator view's layout.
            EC: The accumulator view's engine.
            TA: A's element type.
            LA: A's view layout.
            EA: A's view engine.
            TB: B's element type.
            LB: B's view layout.
            EB: B's view engine.

        Args:
            c: This thread's `width` accumulators.
            a: The A element.
            b: This thread's `width` B elements.
        """
        comptime assert TC == Self.c_dt, "Fma: accumulator dtype"
        comptime assert TA == Self.a_dt, "Fma: A dtype"
        comptime assert TB == Self.b_dt, "Fma: B dtype"
        comptime assert same_engine[EC, Self.CEngine](), "Fma: accumulator"
        comptime assert same_engine[EA, Self.AEngine](), "Fma: A"
        comptime assert same_engine[EB, Self.BEngine](), "Fma: B"
        # `a` and `b` may be GENERIC stack tiles this thread rewrites between
        # issues, and an immutable GENERIC view loads invariant by default,
        # so the compiler could reuse a value read before the last write.
        # TODO(HWABS-565): Drop `invariant=False` when that default is safe.
        var x = a.load[
            width=1, alignment=align_of[Scalar[TA]](), invariant=False
        ](coord[0, 0]).cast[TC]()
        var y = b.load[
            width=Self.width,
            alignment=align_of[Scalar[TB]](),
            invariant=False,
        ](coord[0, 0]).cast[TC]()
        comptime c_align = align_of[Scalar[TC]]()
        var acc = c.load[width=Self.width, alignment=c_align](coord[0, 0])
        c.store[width=Self.width, alignment=c_align](
            coord[0, 0], SIMD[TC, Self.width](x[0]).fma(y, acc)
        )
