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

# RUN: %mojo %s

# Regression test for MOCO-5530: a trait method takes a `Tuple` whose elements
# depend on `Self` and on the method's own parameter and are not all the same
# type. Calling it through the trait bound has to find the conformer's witness.

from std.testing import assert_equal


comptime _Vec[width: Int, i: Int]: AnyType = SIMD[
    DType.float32 if i == 0 else DType.int32, width
]
comptime Vecs[width: Int, T: Counted] = Tuple[
    *TypeList.Tabulate[T.N, _Vec[width, _]]()
]


trait Counted:
    comptime N: Int

    def total[width: Int](self, operands: Vecs[width, Self]) -> Float32:
        ...


@fieldwise_init
struct Two(Counted):
    comptime N = 2

    def total[width: Int](self, operands: Vecs[width, Self]) -> Float32:
        return (
            rebind[SIMD[DType.float32, width]](operands[0]).reduce_add()
            + 10
            * rebind[SIMD[DType.int32, width]](operands[1])
            .reduce_add()
            .cast[DType.float32]()
        )


def total_of[T: Counted](t: T) -> Float32:
    return t.total[2](
        rebind[Vecs[2, T]](
            Tuple(SIMD[DType.float32, 2](1, 2), SIMD[DType.int32, 2](3, 4))
        )
    )


# The same shape built by mapping an associated `TypeList`.
trait HasDType:
    comptime dtype: DType


struct F32(HasDType):
    comptime dtype = DType.float32


struct I32(HasDType):
    comptime dtype = DType.int32


comptime _TypedVec[width: Int, T: HasDType]: AnyType = SIMD[T.dtype, width]
comptime MappedVecs[width: Int, T: Mapped] = Tuple[
    *T.Types.Map[_TypedVec[width, _]]()
]


trait Mapped:
    comptime __types: TypeList[Trait=HasDType, _]._mlir_type
    comptime Types: TypeList[Trait=HasDType, Self.__types]

    def first[width: Int](self, operands: MappedVecs[width, Self]) -> Float32:
        ...


@fieldwise_init
struct FloatAndInt(Mapped):
    comptime Types = TypeList.Of[Trait=HasDType, F32, I32]()
    comptime __types = Self.Types.values

    def first[width: Int](self, operands: MappedVecs[width, Self]) -> Float32:
        return rebind[SIMD[DType.float32, width]](operands[0]).reduce_add()


def first_of[T: Mapped](t: T) -> Float32:
    return t.first[4](
        rebind[MappedVecs[4, T]](
            Tuple(SIMD[DType.float32, 4](1, 2, 3, 4), SIMD[DType.int32, 4](2))
        )
    )


# An element that is the method's own type parameter has no conformance to
# check yet, while the other element's does.
comptime _Elt[A: AnyType, i: Int]: AnyType = A if i == 0 else SIMD[
    DType.int32, i
]
comptime Elts[A: AnyType, T: Counted] = Tuple[
    *TypeList.Tabulate[T.N, _Elt[A, _]]()
]


trait Generic(Counted):
    def second[A: AnyType](self, operands: Elts[A, Self]) -> Int32:
        ...


@fieldwise_init
struct GenericTwo(Generic):
    comptime N = 2

    def total[width: Int](self, operands: Vecs[width, Self]) -> Float32:
        return 0

    def second[A: AnyType](self, operands: Elts[A, Self]) -> Int32:
        return rebind[Int32](operands[1])


def second_of[T: Generic](t: T) -> Int32:
    return t.second[Int](rebind[Elts[Int, T]](Tuple(1, Int32(5))))


def main() raises:
    assert_equal(total_of(Two()), 73)
    assert_equal(first_of(FloatAndInt()), 10)
    assert_equal(second_of(GenericTwo()), 5)
