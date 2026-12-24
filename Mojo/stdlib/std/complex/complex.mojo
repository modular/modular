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
"""Implements the Complex dtype.

You can import these APIs from the `complex` package. For example:

```mojo
from std.complex import ComplexSIMD
```
"""

import std.math
from std.sys import llvm_intrinsic
from std.format._utils import FormatStruct

comptime ComplexScalar = ComplexSIMD[..., length=1]
"""Represents a scalar complex value."""
comptime ComplexFloat32 = ComplexScalar[.float32]
"""A complex number with 32-bit floating point components."""

comptime ComplexFloat64 = ComplexScalar[.float64]
"""A complex number with 64-bit floating point components."""


# ===-----------------------------------------------------------------------===#
# ComplexSIMD
# ===-----------------------------------------------------------------------===#


struct ComplexSIMD[dtype: DType, length: SIMDLength](
    Equatable, TrivialRegisterPassable, Writable
):
    """Represents a complex SIMD value.

    The class provides basic methods for manipulating complex values.

    Parameters:
        dtype: DType of the value.
        length: SIMD width of the value.
    """

    # ===-------------------------------------------------------------------===#
    # Fields
    # ===-------------------------------------------------------------------===#

    comptime type = Self.dtype
    """The data type of the complex components."""

    comptime ElementType = SIMD[Self.dtype, Self.length]
    """The SIMD type used for real and imaginary parts."""

    @doc_hidden
    @deprecated(use=ElementType)
    comptime element_type = Self.ElementType
    """Alias for `ElementType`."""

    var re: Self.ElementType
    """The real part of the complex SIMD value."""
    var im: Self.ElementType
    """The imaginary part of the complex SIMD value."""

    # ===-------------------------------------------------------------------===#
    # Initialization
    # ===-------------------------------------------------------------------===#

    def __init__(out self, re: Self.ElementType, im: Self.ElementType = 0):
        """Initializes a complex SIMD value.

        Args:
            re: The real part of the complex value.
            im: The imaginary part of the complex value.
        """
        self.re = re
        self.im = im

    def __init__(
        out self, *, from_interleaved: SIMD[Self.dtype, 2 * Self.length]
    ):
        """Initializes a complex SIMD value.

        Args:
            from_interleaved: An interleaved vector of complex values e.g.
                `[0, 1, 1, 0]` where the pattern is `[re0, im0, re1, im1]`.
        """
        comptime T = Tuple[Self.ElementType, Self.ElementType]
        self.re, self.im = rebind[T](from_interleaved.deinterleave())

    def __init__(
        out self, *, from_deinterleaved: SIMD[Self.dtype, 2 * Self.length]
    ):
        """Initializes a complex SIMD value.

        Args:
            from_deinterleaved: A deinterleaved vector of complex values e.g.
                `[0, 1, 1, 0]` where the pattern is `[re0, re1, im0, im1]`.
        """
        comptime T = Self.ElementType
        self.re = rebind[T](from_deinterleaved.slice[Self.length]())
        self.im = rebind[T](
            from_deinterleaved.slice[Self.length, offset=Self.length]()
        )

    # ===-------------------------------------------------------------------===#
    # Trait implementations
    # ===-------------------------------------------------------------------===#

    def write_to(self, mut writer: Some[Writer]):
        """
        Formats this complex value to the provided Writer.

        Args:
            writer: The object to write to.
        """

        # Print an opening `[`.
        comptime if Self.length > 1:
            writer.write_string("[")

        # Print each element.
        for i in range(Self.length):
            var re = self.re[i]
            var im = self.im[i]
            # Print separators between each element.
            if i != 0:
                writer.write_string(", ")

            writer.write(re)

            if im != 0:
                writer.write(" + ", im, "i")

        # Print a closing `]`.
        comptime if Self.length > 1:
            writer.write_string("]")

    @inline(.never)
    def write_repr_to(self, mut writer: Some[Writer]):
        """Formats the complex value for debug representation.

        Args:
            writer: The Writer to write the representation to.
        """
        FormatStruct(writer, "ComplexSIMD").params(
            Self.dtype,
            Int(Self.length),
        ).fields(self)

    @inline(.always)
    def __abs__(self) -> SIMD[Self.dtype, Self.length]:
        """Returns the magnitude of the complex value.

        Returns:
            Value of `sqrt(re*re + im*im)`.
        """
        return self.norm()

    # ===-------------------------------------------------------------------===#
    # Operator dunders
    # ===-------------------------------------------------------------------===#

    @inline(.always)
    def __add__(self, rhs: Self) -> Self:
        """Adds two complex values.

        Args:
            rhs: Complex value to add.

        Returns:
            A sum of this and RHS complex values.
        """
        return Self(self.re + rhs.re, self.im + rhs.im)

    @inline(.always)
    def __mul__(self, rhs: Self) -> Self:
        """Multiplies two complex values.

        Args:
            rhs: Complex value to multiply with.

        Returns:
            A product of this and RHS complex values.
        """
        return Self(
            self.re.fma(rhs.re, -self.im * rhs.im),
            self.re.fma(rhs.im, self.im * rhs.re),
        )

    @inline(.always)
    def __mul__(self, rhs: Scalar[Self.dtype]) -> Self:
        """Multiplies a complex value to a scalar.

        Args:
            rhs: Scalar value to multiply with.

        Returns:
            A product of self and rhs.
        """
        return Self(self.re * rhs, self.im * rhs)

    @inline(.always)
    def __rmul__(self, lhs: Scalar[Self.dtype]) -> Self:
        """Multiplies a complex value to a scalar.

        Args:
            lhs: Scalar value to multiply with.

        Returns:
            A product of self and lhs.
        """
        return Self(self.re * lhs, self.im * lhs)

    @inline(.always)
    def __imul__(mut self, rhs: Self):
        """Multiplies two complex values inplace.

        Args:
            rhs: Complex value to multiply with.
        """
        self = self * rhs

    @inline(.always)
    def __imul__(mut self, rhs: Scalar[Self.dtype]):
        """Multiplies a complex value to a scalar inplace.

        Args:
            rhs: Scalar value to multiply with.
        """
        self.re *= rhs
        self.im *= rhs

    @inline(.always)
    def __sub__(self, rhs: Self) -> Self:
        """Subtracts two complex values.

        Args:
            rhs: Complex value to subtract.

        Returns:
            A difference of this and RHS complex values.
        """
        return Self(self.re - rhs.re, self.im - rhs.im)

    @inline(.always)
    def __truediv__(self, rhs: Self) -> Self:
        """Divides two complex values.

        Args:
            rhs: Complex value to divide by.

        Returns:
            A quotient of this and RHS complex values.
        """
        comptime if Self.dtype.is_floating_point():
            # Smith's algorithm (as in CPython) avoids overflow and underflow.
            var re_is_larger = std.math.abs(rhs.re).ge(std.math.abs(rhs.im))
            var larger = re_is_larger.select(rhs.re, rhs.im)
            var smaller = re_is_larger.select(rhs.im, rhs.re)
            var ratio = smaller / larger
            var denom = smaller.fma(ratio, larger)
            var re = re_is_larger.select(
                self.im.fma(ratio, self.re), self.re.fma(ratio, self.im)
            )
            var im = re_is_larger.select(
                self.re.fma(-ratio, self.im), self.im.fma(ratio, -self.re)
            )
            return Self(re / denom, im / denom)

        var denom = rhs.squared_norm()
        return Self(
            self.re.fma(rhs.re, self.im * rhs.im) / denom,
            self.im.fma(rhs.re, -(self.re * rhs.im)) / denom,
        )

    @inline(.always)
    def __neg__(self) -> Self:
        """Negates the complex value.

        Returns:
            The negative of the complex value.
        """
        return ComplexSIMD(-self.re, -self.im)

    @inline(.always)
    def __eq__(self, rhs: Self) -> Bool:
        """Compares two ComplexSIMD for equality.

        Args:
            rhs: The ComplexSIMD to compare with.

        Returns:
            True if all elements of the ComplexSIMD are equal, False otherwise.
        """
        return Bool((self.re.eq(rhs.re) & self.im.eq(rhs.im)).reduce_and())

    # ===-------------------------------------------------------------------===#
    # Methods
    # ===-------------------------------------------------------------------===#

    @inline(.always)
    def conj(self) -> Self:
        """Returns the complex conjugate of self.

        Returns:
            The complex conjugate of self.
        """
        return Self(self.re, -self.im)

    @inline(.always)
    def norm(self) -> SIMD[Self.dtype, Self.length]:
        """Returns the magnitude of the complex value.

        Returns:
            Value of `sqrt(re*re + im*im)`.
        """
        return llvm_intrinsic["llvm.sqrt", SIMD[Self.dtype, Self.length]](
            self.squared_norm()
        )

    @inline(.always)
    def squared_norm(self) -> SIMD[Self.dtype, Self.length]:
        """Returns the squared magnitude of the complex value.

        Returns:
            Value of `re*re + im*im`.
        """
        return self.re.fma(self.re, self.im * self.im)

    # fma(self, b, c)
    @inline(.always)
    def fma(self, b: Self, c: Self) -> Self:
        """Computes FMA operation.

        Compute fused multiple-add with two other complex values:
        `result = self * b + c`

        Args:
            b: Multiplier complex value.
            c: Complex value to add.

        Returns:
            Computed `Self * B + C` complex value.
        """
        return Self(
            self.re.fma(b.re, -(self.im.fma(b.im, -c.re))),
            self.re.fma(b.im, self.im.fma(b.re, c.im)),
        )

    # fma(self, self, c)
    @inline(.always)
    def squared_add(self, c: Self) -> Self:
        """Computes Square-Add operation.

        Compute `Self * Self + C`.

        Args:
            c: Complex value to add.

        Returns:
            Computed `Self * Self + C` complex value.
        """
        return Self(
            self.re.fma(self.re, self.im.fma(-self.im, c.re)),
            self.re.fma(self.im + self.im, c.im),
        )

    @inline(.always)
    def __exp__(self) -> Self:
        """Computes the exponential of the complex value.

        Returns:
            The exponential of the complex value.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "dtype must be floating point"
        var exp_re = std.math.exp(self.re)
        return Self(
            exp_re * std.math.cos(self.im), exp_re * std.math.sin(self.im)
        )


# TODO: we need this overload, because the Absable trait requires returning Self
# dtype. We could maybe get rid of this if we had associated dtypes?
@inline(.always)
def abs(x: ComplexSIMD[...]) -> SIMD[x.dtype, x.length]:
    """Performs elementwise abs (norm) on each element of the complex value.

    Args:
        x: The complex vector to perform absolute value on.

    Returns:
        The elementwise abs of x.
    """
    return x.__abs__()
