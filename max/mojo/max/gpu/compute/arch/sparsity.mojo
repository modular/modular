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
"""NVIDIA Rubin (SM107) structured-sparsity instructions.

These wrappers cover the PTX 9.4 `spcompress` and `spdecompress` instructions,
which exist only on `sm_107a`. The `x1` forms process one instruction group
at a time; callers that need a wider vector can issue several in a row.
"""

from std.sys import _RegisterPackType
from std.sys._assembly import inlined_assembly
from std.sys.info import current_accelerator


@inline(.nodebug)
def _check_rubin_sparsity_constraint():
    """Compile-time check for the SM107A structured-sparsity instructions."""
    comptime assert current_accelerator()._is_sm_107x(), (
        "spcompress/spdecompress are only available on Rubin "
        "(sm_107/sm_107a) targets"
    )


enum SparsityOp(Intable, Writable):
    """Operation that selects the non-zero elements of a 2:4 group."""

    case max
    """Select the two largest elements of each group of four."""

    case maxabs
    """Select the two elements with the largest magnitude."""

    case min
    """Select the two smallest elements of each group of four."""

    case minabs
    """Select the two elements with the smallest magnitude."""

    def value(self) -> UInt32:
        """Returns the operation selector, bits 0-1 of the descriptor.

        Returns:
            The operation selector encoded in bits 0-1 of the descriptor.
        """
        match self:
            case .max:
                return 0
            case .maxabs:
                return 1
            case .min:
                return 2
            case .minabs:
                return 3

    def __int__(self) -> Int:
        """Returns the operation selector as an integer.

        Returns:
            The operation selector as an integer.
        """
        return Int(self.value())


enum SparsityDataType(Intable, Writable):
    """Element type encoded in a sparsity descriptor."""

    case f16
    """IEEE float16 when the instruction uses 16-bit elements."""

    case u8
    """Unsigned 8-bit integer when the instruction uses 8-bit elements."""

    case bf16
    """BF16 when the instruction uses 16-bit elements."""

    case s8
    """Signed 8-bit integer when the instruction uses 8-bit elements."""

    case e5m2
    """FP8 E5M2."""

    case e4m3
    """FP8 E4M3."""

    case e3m2
    """FP6 E3M2."""

    case e2m3
    """FP6 E2M3."""

    def value(self) -> UInt32:
        """Returns the element type selector, bits 2-3 of the descriptor.

        Returns:
            The element type selector encoded in bits 2-3 of the descriptor.
        """
        match self:
            case .f16 | .u8:
                return 0
            case .bf16 | .s8:
                return 1
            case .e5m2:
                return 2
            case .e4m3:
                return 3
            case .e3m2:
                return 4
            case .e2m3:
                return 5

    def __int__(self) -> Int:
        """Returns the element type selector as an integer.

        Returns:
            The element type selector as an integer.
        """
        return Int(self.value())


@fieldwise_init
struct SparsityDescriptor(Copyable, Movable, TrivialRegisterPassable):
    """The 32-bit `spdesc` operand of `spcompress`."""

    var value: UInt32
    """Packed operation and element-type selectors."""

    @staticmethod
    def create(op: SparsityOp, dtype: SparsityDataType) -> Self:
        """Builds a descriptor from its selection operation and element type.

        Args:
            op: Selection operation for each 2:4 group.
            dtype: Element type encoded in the descriptor.

        Returns:
            The packed sparsity descriptor.
        """
        return Self(op.value() | (dtype.value() << UInt32(2)))


@fieldwise_init
struct SparseCompressed2to4(Copyable, Movable):
    """The metadata and compressed data words produced by `spcompress`."""

    var mdata: UInt32
    """Index metadata for the selected elements."""

    var cdata: UInt32
    """Compressed data words."""


@fieldwise_init
struct SparseDecompressed(Copyable, Movable):
    """The decompressed data words produced by `spdecompress`."""

    var data0: UInt32
    """First 32-bit word of the dense result."""

    var data1: UInt32
    """Second word when the result spans 64 bits, otherwise zero."""


@inline(.always)
def spcompress_x1[
    elemsize: Int, idxsize: Int
](
    data0: UInt32,
    data1: UInt32,
    spdesc: SparsityDescriptor,
) -> SparseCompressed2to4:
    """Compresses one 2:4 group with `spcompress`.

    Parameters:
        elemsize: Element width in bits, 8 or 16.
        idxsize: Metadata index width in bits, 2 or 4.

    Args:
        data0: First data word, holding the first half of the dense vector.
        data1: Second data word, holding the second half of the dense vector.
        spdesc: Selection operation and element type descriptor.

    Returns:
        The metadata and compressed data words.
    """
    comptime assert elemsize in (8, 16), "elemsize must be 8 or 16 bits"
    comptime assert idxsize in (2, 4), "idxsize must be 2 or 4 bits"
    _check_rubin_sparsity_constraint()

    comptime asm = String(
        "spcompress.b",
        elemsize,
        ".b",
        idxsize,
        ".sp::2:4.x1 {$0}, {$1}, {$2, $3}, $4;",
    )
    var regs = inlined_assembly[
        asm,
        _RegisterPackType[UInt32, UInt32],
        constraints="=r,=r,r,r,r",
        has_side_effect=False,
    ](data0, data1, spdesc.value)
    return SparseCompressed2to4(mdata=regs[0], cdata=regs[1])


@inline(.always)
def spdecompress_x1[
    elemsize: Int, idxsize: Int, num_src: Int, num_target: Int
](compressed: SparseCompressed2to4,) -> SparseDecompressed:
    """Decompresses one sparse group with `spdecompress`.

    The `x1` form requires the compressed span to fit one 32-bit register and
    the dense result to span one or two registers.

    Parameters:
        elemsize: Element width in bits, 8 or 16.
        idxsize: Metadata index width in bits, 2 or 4.
        num_src: Number of compressed source elements per iteration.
        num_target: Number of dense target elements per iteration.

    Args:
        compressed: The metadata and compressed data words.

    Returns:
        The decompressed words, with `data1 == 0` for a one-word result.
    """
    comptime assert elemsize in (8, 16), "elemsize must be 8 or 16 bits"
    comptime assert idxsize in (2, 4), "idxsize must be 2 or 4 bits"
    comptime assert (num_src, num_target) in (
        (1, 2),
        (1, 4),
        (1, 8),
        (1, 16),
        (2, 4),
        (2, 8),
        (2, 16),
        (4, 8),
        (4, 16),
    ), "unsupported sparsity ratio"
    comptime assert (
        num_src * elemsize <= 32
    ), "a single decompress iteration's compressed span must fit 32 bits"
    comptime assert (
        num_src * idxsize <= 32
    ), "a single decompress iteration's metadata must fit 32 bits"
    comptime output_bits = num_target * elemsize
    comptime assert output_bits in (32, 64), String(
        "x1 decompression supports 32-bit or 64-bit dense results, got ",
        output_bits,
    )
    _check_rubin_sparsity_constraint()

    comptime head = String(
        "spdecompress.b",
        elemsize,
        ".b",
        idxsize,
        ".sp::",
        num_src,
        ":",
        num_target,
        ".x1 ",
    )
    comptime if output_bits == 32:
        var data = inlined_assembly[
            head + "{$0}, {$1}, {$2};",
            UInt32,
            constraints="=r,r,r",
            has_side_effect=False,
        ](compressed.mdata, compressed.cdata)
        return SparseDecompressed(data0=data, data1=0)
    else:
        var regs = inlined_assembly[
            head + "{$0, $1}, {$2}, {$3};",
            _RegisterPackType[UInt32, UInt32],
            constraints="=r,=r,r,r",
            has_side_effect=False,
        ](compressed.mdata, compressed.cdata)
        return SparseDecompressed(data0=regs[0], data1=regs[1])
