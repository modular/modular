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
"""This module includes utilities for working with the SM100 MMA instructions."""

from std.builtin._enum import EnumLike
from std.os import abort
from std.sys import size_of
from std.sys._assembly import inlined_assembly
from std.sys.info import current_accelerator

from max.gpu.host.info import default_accelerator_or_unknown
from max.gpu.host.nvidia.tma import TensorMapSwizzle
from max.gpu.compute.mma_operand_descriptor import MMAOperandDescriptor

from std.utils.coord import DynamicCoord
from std.hash.hasher import Hasher

# ===----------------------------------------------------------------------=== #
# MMA Instruction Descriptor
# ===----------------------------------------------------------------------=== #


@fieldwise_init("implicit")
struct UMMAKind(
    EnumLike, Equatable, Hashable, TrivialRegisterPassable, Writable
):
    """Struct for UMMA instruction types.

    This struct defines the different types of UMMA instructions that is supported by BlackWell.
    """

    var _value: Int32

    comptime KIND_TF32 = Self(0)
    """TF32 type."""

    comptime KIND_F16 = Self(2)
    """F16 type."""

    comptime KIND_F8F6F4 = Self(3)
    """F8F6F4 type."""

    comptime KIND_I8 = Self(4)
    """I8 type."""

    comptime KIND_MXF8F6F4 = Self(5)
    """MXF8F6F4 type."""

    comptime KIND_MXF4 = Self(6)
    """MXF4 type."""

    comptime KIND_MXF4NVF4 = Self(7)
    """MXF4NVF4 type."""

    # The implicit fieldwise initializer permits raw backing values the named
    # cases do not cover (e.g. the -1 sentinel from unsupported-dtype
    # lookups); `write_to` keeps its `unknown` catch-all for them, so the
    # enum is not exhaustive.
    comptime _enum_is_exhaustive = False

    comptime _enum_case_names = ParameterList.Of[
        "KIND_TF32".value,
        "KIND_F16".value,
        "KIND_F8F6F4".value,
        "KIND_I8".value,
        "KIND_MXF8F6F4".value,
        "KIND_MXF4".value,
        "KIND_MXF4NVF4".value,
    ].values

    comptime _enum_case_types = TypeList.Splat[
        ParameterList[Self._enum_case_names].length, Tuple[]
    ].values

    @inline(.always)
    def _get_enum_discriminant(self) -> Int:
        """Returns the active case index.

        The raw backing values are not the case indices (there is no case 1
        between TF32 and F16), so this maps the raw value to its position in
        the case list; unknown backing values return -1.
        """
        match self._value:
            case Self.KIND_TF32._value:
                return 0
            case Self.KIND_F16._value:
                return 1
            case Self.KIND_F8F6F4._value:
                return 2
            case Self.KIND_I8._value:
                return 3
            case Self.KIND_MXF8F6F4._value:
                return 4
            case Self.KIND_MXF4._value:
                return 5
            case Self.KIND_MXF4NVF4._value:
                return 6
            case _:
                return -1

    @inline(.always)
    def _unsafe_get_enum_payload[
        id: Int
    ](ref self) -> ref[self] TypeList[Trait=AnyType, Self._enum_case_types]()[
        id
    ]:
        """Returns the payload of case `id`. UMMAKind cases carry no payload."""
        comptime assert False, "UMMAKind has no payload"

    @inline(.nodebug)
    def __int__(self) -> Int:
        """Converts UMMA kind to an integer value.

        Returns:
            The integer value representing the UMMA instruction type.
        """
        return Int(self._value)

    @inline(.always)
    def __eq__(self, other: Self) -> Bool:
        """Checks if two UMMA kinds are equal.

        Args:
            other: The other UMMA kind to compare with.

        Returns:
            True if the UMMA kinds are equal, False otherwise.
        """
        return self._value == other._value

    @inline(.always)
    def __ne__(self, other: Self) -> Bool:
        """Checks if two UMMA kinds are not equal.

        Args:
            other: The other UMMA kind to compare with.

        Returns:
            True if the UMMA kinds are not equal, False otherwise.
        """
        return self._value != other._value

    @inline(.always)
    def write_to(self, mut writer: Some[Writer]):
        """Writes the UMMA kind to a writer.

        Args:
            writer: The writer to write the UMMA kind to.
        """
        match self:
            case .KIND_TF32:
                writer.write("kind::tf32")
            case .KIND_F16:
                writer.write("kind::f16")
            case .KIND_F8F6F4:
                writer.write("kind::f8f6f4")
            case .KIND_MXF8F6F4:
                writer.write("kind::mxf8f6f4")
            case .KIND_I8:
                writer.write("kind::i8")
            case .KIND_MXF4:
                writer.write("kind::mxf4")
            case .KIND_MXF4NVF4:
                writer.write("kind::mxf4nvf4")
            case _:
                writer.write("kind::unknown")


enum UMMABReuse(Equatable, TrivialRegisterPassable, Writable):
    """B-operand collector buffer usage for `tcgen05.mma` on Rubin (sm_107).

    Two MMAs that read the same B tile can share one shared-memory read: the
    first loads B into the tensor core's collector buffer and keeps it there
    (`keep`), and the next reads B from the buffer and then releases it
    (`reuse`). Only the FP8-class kinds (`KIND_F8F6F4`, `KIND_MXF8F6F4`,
    `KIND_MXF4NVF4`) accept a collector qualifier.
    """

    case none
    """Read B from shared memory and discard it after the MMA."""

    case keep
    """Read B from shared memory and keep it: `.collector::b::fill`."""

    case reuse
    """Read the kept B and release it: `.collector::b::lastuse`."""

    def _collector_qualifier(self) -> String:
        """Returns the PTX qualifier that follows the MMA kind.

        Returns:
            The `.collector::b::*` qualifier, or an empty string for `none`.
        """
        match self:
            case .none:
                return ""
            case .keep:
                return ".collector::b::fill"
            case .reuse:
                return ".collector::b::lastuse"


@inline(.always)
def _check_b_reuse[kind: UMMAKind, b_reuse: UMMABReuse]():
    """Checks at compile time that `kind` and the target support `b_reuse`.

    Parameters:
        kind: The MMA kind.
        b_reuse: The requested B collector buffer usage.
    """
    comptime if b_reuse != UMMABReuse.none:
        comptime assert kind in (
            UMMAKind.KIND_F8F6F4,
            UMMAKind.KIND_MXF8F6F4,
            UMMAKind.KIND_MXF4NVF4,
        ), String(
            "B reuse requires an FP8-class MMA kind (F8F6F4, MXF8F6F4 or",
            " MXF4NVF4), got ",
            kind,
        )
        comptime assert (
            current_accelerator()._is_sm_107x()
        ), "B reuse (tcgen05.mma .collector::b) requires Rubin (sm_107/sm_107a)"


@inline(.always)
def _mxf8f6f4_operand_format[dtype: DType]() -> UInt32:
    """Encodes one operand's format for the `kind::mxf8f6f4` descriptor.

    The A and B format fields are three bits each and independent, which is
    what makes mixed-precision operands (W4A8: E4M3 activations against E2M1
    weights) expressible under this kind. `uint8` stands in for E2M1, matching
    the placeholder used throughout the block-scaled kernels; under this kind
    an E2M1 operand is read from shared memory padded to one byte per element
    (`PACKED_FP4_ALIGN16B`), not from the densely packed layout the FP4-only
    kinds read.
    """
    comptime match dtype:
        case .float8_e4m3fn:
            return 0
        case .float8_e5m2:
            return 1
        case _:
            comptime assert dtype == .uint8, String(
                "Unsupported operand type for kind::mxf8f6f4: ", dtype
            )
            return 5


struct UMMAInsDescriptor[
    mma_kind: UMMAKind,
](TrivialRegisterPassable):
    """Descriptor for UMMA instructions.

    This struct represents a descriptor that encodes information about UMMA instructions.
    The descriptor contains the following bit fields:

    - Sparsity (2 bits): The sparsity of the input matrices. Currently defaults to dense matrices.
    - Saturate for integer types (1 bits): Whether to saturate the result for integer types. Currently not supported.
    - Matrix D type (2 bits): Data type of matrix D.
    - Matrix A type (3 bits): Data type of matrix A.
    - Matrix B type (3 bits): Data type of matrix B.
    - Negate A matrix (1 bit): Whether to negate matrix A. Currently defaults to False.
    - Negate B matrix (1 bit): Whether to negate matrix B. Currently defaults to False.
    - Transpose A (1 bit): Whether to transpose matrix A.
    - Transpose B (1 bit): Whether to transpose matrix B.
    - N, Dimension of Matrix B (6 bits): Number of columns in matrix B. 3 LSBs are unused.
    - M, Dimension of Matrix A (6 bits): Number of rows in matrix A. 3 LSBs are unused.

    Parameters:
        mma_kind: The kind of UMMA instruction.

    See: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html?highlight=tcgen05%2520mma#tcgen05-instuction-desc-kind-tf32-f16-f8f6f4
    """

    var desc: UInt32
    """The 32-bit descriptor value that encodes UMMA instruction information.

    This field stores the complete descriptor with all bit fields packed into a single 32-bit integer:
    - Bits 0-1: Sparsity selector(2 bits)
    - Bits 2: Sparsity enable(1 bit)
    - Bits 3: Saturate for integer types (1 bit)
    - Bits 4-5: Matrix D type (2 bits)
    - Bits 6: Reserved (1 bit)
    - Bits 7-9: Matrix A type (3 bits)
    - Bits 10-12: Matrix B type (3 bits)
    - Bits 13: Negate A matrix (1 bit)
    - Bits 14: Negate B matrix (1 bit)
    - Bits 15: Transpose A (1 bit)
    - Bits 16: Transpose B (1 bit)
    - Bits 17-22: N, Dimension of Matrix B (6 bits)
    - Bits 23: Reserved (1 bit)
    - Bits 24-28: M, Dimension of Matrix A (5 bits)
    - Bits 29: Reserved (1 bit)
    - Bits 30-31: Maximum shift while attempting B matrix (2 bits)
    """

    def __init__(out self, value: UInt32):
        """Initializes descriptor with raw 32-bit value.

        This constructor allows creating a descriptor directly from a 32-bit integer
        that already contains the properly formatted bit fields for the descriptor.

        Args:
            value: A 32-bit integer containing the complete descriptor bit layout.
        """
        self.desc = value

    @staticmethod
    def _insert_bit[start_bit: Int](desc: UInt32, val: UInt32) -> UInt32:
        """Inserts bits at specified position in descriptor.

        Parameters:
            start_bit: Starting bit position.

        Args:
            desc: Descriptor value.
            val: Value to insert.

        Returns:
            Updated descriptor value with inserted bits.
        """

        return desc | (val << UInt32(start_bit))

    @staticmethod
    def _create_tf32_desc[
        d_type: DType, a_type: DType, b_type: DType
    ]() -> UInt32:
        """Creates a descriptor for TF32 UMMA instructions.

        This function creates a descriptor for TF32 UMMA instructions based on the provided parameters.

        Parameters:
            d_type: The data type of matrix D.
            a_type: The data type of matrix A.
            b_type: The data type of matrix B.

        Returns:
            A 32-bit integer containing the descriptor bit layout.
        """

        comptime assert (
            d_type == .float32 and a_type == .float32 and b_type == .float32
        ), String(
            "Invalid operand data type for UMMA instruction: ",
            d_type,
            " and ",
            a_type,
            " and ",
            b_type,
        )

        comptime d_type_bit = Self._insert_bit[4](0x0, 0x1)
        comptime a_type_bit = Self._insert_bit[7](d_type_bit, 0x2)
        comptime desc = Self._insert_bit[10](a_type_bit, 0x2)

        return desc

    @staticmethod
    def _create_f16_desc[
        d_type: DType, a_type: DType, b_type: DType
    ]() -> UInt32:
        """Creates a descriptor for F16 UMMA instructions.

        This function creates a descriptor for F16 UMMA instructions based on the provided parameters.

        Parameters:
            d_type: The data type of matrix D.
            a_type: The data type of matrix A.
            b_type: The data type of matrix B.

        Returns:
            A 32-bit integer containing the descriptor bit layout.
        """

        comptime available_d_types = (DType.float32, DType.float16)
        comptime available_operand_types = (DType.bfloat16, DType.float16)

        comptime assert d_type in available_d_types, String(
            "Invalid d data type for UMMA instruction: ", d_type
        )

        comptime assert (
            a_type in available_operand_types
            and b_type in available_operand_types
        ), String(
            "Invalid operand data type for UMMA instruction: ",
            a_type,
            " and ",
            b_type,
        )

        comptime d_type_bit = Self._insert_bit[4](
            0x0, UInt32(1) if d_type == .float32 else UInt32(0)
        )
        comptime a_type_bit = Self._insert_bit[7](
            d_type_bit, UInt32(1) if a_type == .bfloat16 else UInt32(0)
        )
        comptime desc = Self._insert_bit[10](
            a_type_bit, UInt32(1) if b_type == .bfloat16 else UInt32(0)
        )

        return desc

    @staticmethod
    def _create_f8f6f4_desc[
        d_type: DType, a_type: DType, b_type: DType
    ]() -> UInt32:
        """Creates a descriptor for F8F6F4 UMMA instructions.

        This function creates a descriptor for F8F6F4 UMMA instructions based on the provided parameters.

        Parameters:
            d_type: The data type of matrix D.
            a_type: The data type of matrix A.
            b_type: The data type of matrix B.

        Returns:
            A 32-bit integer containing the descriptor bit layout.
        """

        comptime available_d_types = (DType.float16, DType.float32)
        comptime available_operand_types = (
            DType.float8_e4m3fn,
            DType.float8_e5m2,
        )

        comptime assert d_type in available_d_types, String(
            "Invalid d data type for UMMA instruction: ", d_type
        )

        comptime assert (
            a_type in available_operand_types
            and b_type in available_operand_types
        ), String(
            "Currently only support E4M3 and E5M2 for UMMA kind: ",
            Self.mma_kind,
        )

        comptime d_type_bit = Self._insert_bit[4](
            0x0, UInt32(1) if d_type == .float32 else UInt32(0)
        )

        comptime a_type_bit = Self._insert_bit[7](
            d_type_bit, UInt32(1) if a_type == .float8_e5m2 else UInt32(0)
        )
        comptime desc = Self._insert_bit[10](
            a_type_bit, UInt32(1) if b_type == .float8_e5m2 else UInt32(0)
        )

        return desc

    @staticmethod
    def _create_mxf8f6f4_desc[
        d_type: DType, a_type: DType, b_type: DType, scale_type: DType
    ]() -> UInt32:
        """Creates a descriptor for MXF8F6F4 UMMA instructions.

        This function creates a descriptor for MXF8F6F4 UMMA instructions based on the provided parameters.

        Parameters:
            d_type: The data type of matrix D.
            a_type: The data type of matrix A.
            b_type: The data type of matrix B.
            scale_type: The data type of the scale factors.

        Returns:
            A 32-bit integer containing the descriptor bit layout.
        """

        comptime available_d_types = (DType.float32,)
        comptime available_scale_types = (DType.float8_e8m0fnu,)

        comptime assert d_type in available_d_types, String(
            "Invalid d data type for UMMA instruction: ", d_type
        )

        comptime assert scale_type in available_scale_types, String(
            "Invalid scale data type for UMMA instruction: ", scale_type
        )

        comptime a_type_bit = Self._insert_bit[7](
            0x0, _mxf8f6f4_operand_format[a_type]()
        )

        comptime b_type_bit = Self._insert_bit[10](
            a_type_bit, _mxf8f6f4_operand_format[b_type]()
        )

        comptime desc = Self._insert_bit[23](b_type_bit, 1)

        return desc

    @staticmethod
    def _create_mxf4_mxf4nvf4_desc[
        d_type: DType, a_type: DType, b_type: DType, scale_type: DType
    ]() -> UInt32:
        """Creates a descriptor for MXF4/MXF4NVF4 UMMA instructions.

        This function creates a descriptor for MXF4/MXF4NVF4 UMMA instructions based on the provided parameters.

        Parameters:
            d_type: The data type of matrix D.
            a_type: The data type of matrix A.
            b_type: The data type of matrix B.
            scale_type: The data type of the scale factors.

        Returns:
            A 32-bit integer containing the descriptor bit layout.
        """

        comptime available_d_types = (DType.float32,)
        comptime available_operand_types = (
            DType.uint8,  # TODO: (KERN-2238) replace with FP4-E2M1
        )
        comptime available_scale_types = (
            DType.float8_e4m3fn,
            DType.float8_e8m0fnu,
        )

        comptime assert d_type in available_d_types, String(
            "Invalid d data type for UMMA instruction: ", d_type
        )

        comptime assert (
            a_type in available_operand_types
            and b_type in available_operand_types
        ), String("Currently only support E2M1 for UMMA kind: ", Self.mma_kind)

        comptime assert scale_type in available_scale_types, String(
            "Invalid scale data type for UMMA instruction: ", scale_type
        )

        comptime a_type_bit = Self._insert_bit[7](0x0, 1)

        comptime b_type_bit = Self._insert_bit[10](a_type_bit, 1)

        comptime desc = Self._insert_bit[23](
            b_type_bit,
            UInt32(0) if scale_type == .float8_e4m3fn else UInt32(1),
        )

        return desc

    @staticmethod
    def create[
        d_type: DType,
        a_type: DType,
        b_type: DType,
        output_shape: DynamicCoord[.uint32, 2],
        /,
        *,
        transpose_a: Bool = False,
        transpose_b: Bool = True,
    ]() -> Self:
        """Creates a descriptor for UMMA instructions.

        This function creates a descriptor for UMMA instructions based on the provided parameters.

        Parameters:
            d_type: The data type of matrix D.
            a_type: The data type of matrix A.
            b_type: The data type of matrix B.
            output_shape: The shape of the output matrix.
            transpose_a: Whether to transpose matrix A.
            transpose_b: Whether to transpose matrix B.

        Returns:
            A 32-bit integer containing the complete descriptor bit layout.
        """

        comptime M_bit = Self._insert_bit[17](0x0, UInt32(output_shape[1] >> 3))
        comptime desc = Self._insert_bit[24](
            M_bit, UInt32(output_shape[0] >> 4)
        )

        comptime transpose_a_bit = Self._insert_bit[15](
            0x0, UInt32(1) if transpose_a else UInt32(0)
        )
        comptime transpose_bit = Self._insert_bit[16](
            transpose_a_bit, UInt32(0) if transpose_b else UInt32(1)
        )

        comptime match Self.mma_kind:
            case .KIND_TF32:
                return Self(
                    desc
                    | Self._create_tf32_desc[d_type, a_type, b_type]()
                    | transpose_bit
                )

            case .KIND_F16:
                return Self(
                    desc
                    | Self._create_f16_desc[d_type, a_type, b_type]()
                    | transpose_bit
                )

            case .KIND_F8F6F4:
                return Self(
                    desc
                    | Self._create_f8f6f4_desc[d_type, a_type, b_type]()
                    | transpose_bit
                )
            case _:
                comptime assert False, String(
                    "Unsupported UMMA kind: ", Self.mma_kind
                )

    @staticmethod
    def create[
        d_type: DType,
        a_type: DType,
        b_type: DType,
        scale_type: DType,
        output_shape: DynamicCoord[.uint32, 2],
        /,
        *,
        transpose_a: Bool = False,
        transpose_b: Bool = True,
    ]() -> Self:
        """Creates a descriptor for UMMA MXF8F6F4 instructions.

        This function creates a descriptor for UMMA MXF8F6F4 instructions based on the provided parameters.

        Parameters:
            d_type: The data type of matrix D.
            a_type: The data type of matrix A.
            b_type: The data type of matrix B.
            scale_type: The data type of the scale factors (only applicable to MXF8F6F4).
            output_shape: The shape of the output matrix.
            transpose_a: Whether to transpose matrix A.
            transpose_b: Whether to transpose matrix B.

        Returns:
            A 32-bit integer containing the complete descriptor bit layout.
        """

        comptime M_bit = Self._insert_bit[17](0x0, UInt32(output_shape[1] >> 3))
        comptime desc = Self._insert_bit[27](
            M_bit, UInt32(output_shape[0] >> 7)
        )

        comptime transpose_a_bit = Self._insert_bit[15](
            0x0, UInt32(1) if transpose_a else UInt32(0)
        )
        comptime transpose_bit = Self._insert_bit[16](
            transpose_a_bit, UInt32(0) if transpose_b else UInt32(1)
        )

        comptime match Self.mma_kind:
            case .KIND_MXF8F6F4:
                return Self(
                    desc
                    | Self._create_mxf8f6f4_desc[
                        d_type, a_type, b_type, scale_type
                    ]()
                    | transpose_bit
                )
            case .KIND_MXF4NVF4 | .KIND_MXF4:
                return Self(
                    desc
                    | Self._create_mxf4_mxf4nvf4_desc[
                        d_type, a_type, b_type, scale_type
                    ]()
                    | transpose_bit
                )
            case _:
                comptime assert False, String(
                    "Unsupported UMMA kind: ", Self.mma_kind
                )

    @staticmethod
    def update_desc_with_sf_id[
        sf_id: UInt32
    ](inst_desc: UMMAInsDescriptor[Self.mma_kind],) -> Self:
        """Updates the descriptor with the scale factor ID.

        Parameters:
            sf_id: The scale factor ID.

        Args:
            inst_desc: The descriptor to update.

        Returns:
            The updated descriptor.
        """

        comptime sfa_bit = Self._insert_bit[4](0x0, sf_id)
        comptime sfb_bit = Self._insert_bit[29](sfa_bit, sf_id)

        return Self(inst_desc.desc | sfb_bit)

    def with_sparsity(
        self, selector: UInt32 = 0, *, sparse: Bool = True
    ) -> Self:
        """Returns this descriptor configured for structured sparsity.

        Args:
            selector: The two-bit sparsity selector written to bits 0-1.
            sparse: Whether to enable the sparsity bit.

        Returns:
            The updated descriptor. For `mxf4` and `mxf4nvf4` on Rubin this
            also sets the v1 sparsity-version bit required by SM107A.
        """
        comptime sparse_bit = UInt32(1) << UInt32(2)
        comptime selector_mask = UInt32(3)
        comptime version_bit = UInt32(1) << UInt32(12)
        var value = (self.desc & ~selector_mask) | (selector & selector_mask)
        if sparse:
            value |= sparse_bit
            comptime if Self.mma_kind in (
                UMMAKind.KIND_MXF4,
                UMMAKind.KIND_MXF4NVF4,
            ):
                comptime if default_accelerator_or_unknown()._is_sm_107x():
                    value |= version_bit
                else:
                    value &= ~version_bit
        else:
            value &= ~(sparse_bit | version_bit)
        return Self(value)

    def with_n(self, n: UInt32) -> Self:
        """Returns this descriptor with its N dimension set to `n`.

        N is bits 17-22, as `n >> 3`; every other field is kept, so a
        run-time `n` narrows one instruction's B operand and accumulator
        columns without building a new descriptor.

        Args:
            n: The N dimension: a multiple of 8 below 512 that the
                instruction kind and CTA group accept.

        Returns:
            The updated descriptor.
        """

        comptime n_mask = UInt32(0x3F) << UInt32(17)
        return Self((self.desc & ~n_mask) | ((n >> 3) << UInt32(17)))


# ===----------------------------------------------------------------------=== #
# MMA Shared Memory Descriptor
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _smem_desc_addr_bits() -> Int:
    """Returns the width of the descriptor's start-address and LBO fields.

    Rubin (SM107) has 327 KiB of shared memory, which a 14-bit field of
    16-byte units (256 KiB) cannot address, so SM107 widens both fields to
    15 bits using the previously reserved bits 14 and 30. Other tcgen05
    targets keep 14 bits, where bits 14 and 30 must stay zero. The SBO
    field is 14 bits on every target.
    """
    return 15 if default_accelerator_or_unknown()._is_sm_107x() else 14


@inline(.always)
def _check_smem_desc_offsets[
    stride_byte_offset: Int, leading_byte_offset: Int
]():
    """Compile-time check that LBO and SBO fit their descriptor fields."""
    comptime addr_bits = _smem_desc_addr_bits()
    comptime assert leading_byte_offset >= 0 and (leading_byte_offset >> 4) < (
        1 << addr_bits
    ), String(
        "leading_byte_offset ",
        leading_byte_offset,
        " does not fit the ",
        addr_bits,
        "-bit LBO field of the tcgen05 smem descriptor",
    )
    comptime assert stride_byte_offset >= 0 and (stride_byte_offset >> 4) < (
        1 << 14
    ), String(
        "stride_byte_offset ",
        stride_byte_offset,
        " does not fit the 14-bit SBO field of the tcgen05 smem descriptor",
    )


struct MMASmemDescriptor(MMAOperandDescriptor, TrivialRegisterPassable):
    """Descriptor for shared memory operands tcgen05 mma instructions.

    This struct represents a descriptor that encodes information about shared memory layout
    and access patterns for warp group matrix multiply operations. The descriptor contains
    the following bit fields:

    | Bit field | Size | Description |
    |-----------|------|-------------|
    | 0-13   |  14  | Base address in shared memory (0-14, 15 bits, on SM107) |
    | 16-29   |  14  | LBO: leading dim byte offset (16-30, 15 bits, on SM107) |
    | 32-45   |  14  | SBO: stride dim byte offset |
    | 46-48   |   3  | Fixed constant value: 0b001 |
    | 49-51   |   3  | Matrix base offset, 0 for canonical layouts |
    | 52      |   1  | Leading dimension stride mode:<br>&nbsp;&nbsp;0: byte offset relative<br>&nbsp;&nbsp;1: byte address absolute<br>(only used for 48B K tile) |
    | 53-60   |   8  | Fixed constant value: 0 |
    | 61-63   |   3  | Swizzle mode:<br>&nbsp;&nbsp;0: No swizzling<br>&nbsp;&nbsp;1: 128-Byte with 32B atomic swizzling<br>&nbsp;&nbsp;2: 128-Byte swizzling<br>&nbsp;&nbsp;4: 64-Byte swizzling<br>&nbsp;&nbsp;6: 32-Byte swizzling |

    Note:

    - Some bits are unused.
    - Base address, LBO, and SBO ignore 4 least significant bits.

    See https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-shared-memory-desc-layout

    """

    var desc: UInt64
    """The 64-bit descriptor encodes shared memory operand information."""

    comptime mask_14_bits: Int = (1 << 14) - 1
    """Mask with the lower 14 bits set."""

    @inline(.always)
    def __init__(out self, val: UInt64):
        """Initializes descriptor with raw 64-bit value.

        This constructor allows creating a descriptor directly from a 64-bit integer
        that already contains the properly formatted bit fields for the descriptor.

        The implicit attribute enables automatic conversion from `UInt64` to `MMASmemDescriptor`.

        Args:
            val: A 64-bit integer containing the complete descriptor bit layout.
        """
        self.desc = val

    @inline(.always)
    def _insert_bit[start_bit: Int](self, val: UInt64) -> Self:
        """Inserts bits at specified position in descriptor.

        Parameters:
            start_bit: Starting bit position.

        Args:
            val: Value to insert.

        Returns:
            Updated descriptor value with inserted bits.
        """
        return Self(self.desc | (val << UInt64(start_bit)))

    @staticmethod
    @inline(.always)
    def create[
        stride_byte_offset: Int,
        leading_byte_offset: Int,
        swizzle_mode: TensorMapSwizzle = TensorMapSwizzle.SWIZZLE_NONE,
    ](smem_ptr: Pointer[_, _, address_space=.shared]) -> Self:
        """Creates a descriptor for shared memory operand.

        Parameters:
            stride_byte_offset: Stride dimension offset in bytes.
            leading_byte_offset: Leading dimension stride in bytes.
            swizzle_mode: Memory access pattern mode.

        Args:
            smem_ptr: Pointer to shared memory operand.

        Returns:
            Initialized descriptor for the shared memory operand.
        """

        # TMA enumerates no swizzle, 32, 64, 128B as 0, 1, 2, 3.
        # WGMMA enumerates these as 0, 3, 2, 1.
        def _convert_swizzle_enum[mode: TensorMapSwizzle]() -> Int64:
            comptime match mode:
                case .SWIZZLE_NONE:
                    return 0
                case .SWIZZLE_32B:
                    return 6
                case .SWIZZLE_64B:
                    return 4
                case .SWIZZLE_128B:
                    return 2
                case _:
                    comptime assert False, String(
                        "Unsupported swizzle mode: ", mode
                    )

        comptime swizzle = _convert_swizzle_enum[swizzle_mode._value]()

        _check_smem_desc_offsets[stride_byte_offset, leading_byte_offset]()
        comptime addr_mask = (1 << _smem_desc_addr_bits()) - 1

        # Ignore 4 LSB. The address field is 14 bits (256 KiB), or 15 bits
        # (512 KiB) on SM107.
        var base_ptr = UInt32(Int(smem_ptr))
        var start_address = UInt64((base_ptr >> 4) & UInt32(addr_mask))

        # Ignore 4 LSB.
        var sbo = UInt64((stride_byte_offset >> 4) & Self.mask_14_bits)
        var lbo = UInt64((leading_byte_offset >> 4) & addr_mask)

        # Start from LSB. Mask out higher bits to avoid overwriting.
        var desc = Self(0)
        # bits  0-13 address in share memory (0-14 on SM107)
        desc = desc._insert_bit[0](start_address)
        # bits 14-15 unused (bit 14 is the address MSB on SM107)
        # bits 16-29 leading dim byte offset (16-30 on SM107)
        desc = desc._insert_bit[16](lbo)
        # bits 30-31 unused (bit 30 is the LBO MSB on SM107)
        # bits 32-45 stride dim byte offset
        desc = desc._insert_bit[32](sbo)
        # bits 46-48 001
        desc = desc._insert_bit[46](1)
        # bits 49-51 matrix base offset, not supported
        # bits 52    LBO mode, only matters for 48B K tile and not supported
        # bits 53-60 fixed, 0
        # bits 61-63 swizzle type
        desc = desc._insert_bit[61](UInt64(swizzle))

        return desc

    @inline(.always)
    def __iadd__(mut self, offset: Int):
        """Adds offset to descriptor's base address in-place.

        Args:
            offset: Byte offset to add to base address.
        """
        self = self + offset

    @inline(.always)
    def __add__(self, offset: Int) -> Self:
        """Adds offset to descriptor's base address.

        Args:
            offset: Byte offset to add to base address.

        Returns:
            New descriptor with updated base address.
        """
        comptime addr_mask = (1 << _smem_desc_addr_bits()) - 1
        return Self(self.desc + UInt64((offset >> 4) & addr_mask))


struct MMASmemDescriptorPair(TrivialRegisterPassable):
    """Descriptor for shared memory operands tcgen05 mma instructions.

    This struct represents a descriptor that encodes information about shared memory layout
    and access patterns for warp group matrix multiply operations. The descriptor contains
    the following bit fields:

    | Bit field | Size | Description |
    |-----------|------|-------------|
    | 0-13   |  14  | Base address in shared memory (0-14, 15 bits, on SM107) |
    | 16-29   |  14  | LBO: leading dim byte offset (16-30, 15 bits, on SM107) |
    | 32-45   |  14  | SBO: stride dim byte offset |
    | 46-48   |   3  | Fixed constant value: 0b001 |
    | 49-51   |   3  | Matrix base offset, 0 for canonical layouts |
    | 52      |   1  | Leading dimension stride mode:<br>&nbsp;&nbsp;0: byte offset relative<br>&nbsp;&nbsp;1: byte address absolute<br>(only used for 48B K tile) |
    | 53-60   |   8  | Fixed constant value: 0 |
    | 61-63   |   3  | Swizzle mode:<br>&nbsp;&nbsp;0: No swizzling<br>&nbsp;&nbsp;1: 128-Byte with 32B atomic swizzling<br>&nbsp;&nbsp;2: 128-Byte swizzling<br>&nbsp;&nbsp;4: 64-Byte swizzling<br>&nbsp;&nbsp;6: 32-Byte swizzling |

    Note:

    - Some bits are unused.
    - Base address, LBO, and SBO ignore 4 least significant bits.

    See https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-shared-memory-desc-layout

    """

    var hi: UInt32
    """The low 32-bits of the descriptor."""
    var lo: UInt32
    """The high 32-bits of the descriptor."""

    comptime mask_14_bits: UInt32 = (1 << 14) - 1
    """Mask with the lower 14 bits set."""

    @inline(.always)
    def __init__(out self, hi: UInt32, lo: UInt32):
        """Initializes descriptor with raw 64-bit value.

        This constructor allows creating a descriptor directly from a 64-bit integer
        that already contains the properly formatted bit fields for the descriptor.

        The implicit attribute enables automatic conversion from `UInt64` to `MMASmemDescriptor`.

        Args:
            hi: A 32-bit integer containing the upper half of the descriptor layout.
            lo: A 32-bit integer containing the lower half of the descriptor layout.
        """
        self.hi = hi
        self.lo = lo

    @inline(.always)
    def _insert_bit[start_bit: Int](self, val: UInt32) -> Self:
        """Inserts bits at specified position in descriptor.

        Parameters:
            start_bit: Starting bit position.

        Args:
            val: Value to insert.

        Returns:
            Updated descriptor value with inserted bits.
        """

        comptime if start_bit < 32:
            return Self(self.hi, self.lo | (val << UInt32(start_bit)))
        else:
            return Self(self.hi | (val << UInt32(start_bit - 32)), self.lo)

    @staticmethod
    @inline(.always)
    def create[
        stride_byte_offset: Int,
        leading_byte_offset: Int,
        swizzle_mode: TensorMapSwizzle = TensorMapSwizzle.SWIZZLE_NONE,
    ](smem_ptr: Pointer[_, _, address_space=.shared],) -> Self:
        """Creates a descriptor for shared memory operand.

        Parameters:
            stride_byte_offset: Stride dimension offset in bytes.
            leading_byte_offset: Leading dimension stride in bytes.
            swizzle_mode: Memory access pattern mode.

        Args:
            smem_ptr: Pointer to shared memory operand.

        Returns:
            Initialized descriptor for the shared memory operand.
        """

        # TMA enumerates no swizzle, 32, 64, 128B as 0, 1, 2, 3.
        # WGMMA enumerates these as 0, 3, 2, 1.
        def _convert_swizzle_enum[mode: TensorMapSwizzle]() -> Int64:
            comptime match mode:
                case .SWIZZLE_NONE:
                    return 0
                case .SWIZZLE_32B:
                    return 6
                case .SWIZZLE_64B:
                    return 4
                case .SWIZZLE_128B:
                    return 2
                case _:
                    comptime assert False, String(
                        "Unsupported swizzle mode: ", mode
                    )

        comptime swizzle = _convert_swizzle_enum[swizzle_mode._value]()

        _check_smem_desc_offsets[stride_byte_offset, leading_byte_offset]()
        comptime addr_mask = UInt32((1 << _smem_desc_addr_bits()) - 1)

        # Ignore 4 LSB. The address field is 14 bits (256 KiB), or 15 bits
        # (512 KiB) on SM107.
        var base_ptr = UInt32(Int(smem_ptr))
        var start_address = (base_ptr >> 4) & addr_mask

        # Ignore 4 LSB.
        var sbo: UInt32 = UInt32(stride_byte_offset >> 4) & Self.mask_14_bits
        var lbo: UInt32 = UInt32(leading_byte_offset >> 4) & addr_mask

        # Start from LSB. Mask out higher bits to avoid overwriting.
        var desc = Self(0, 0)
        # bits  0-13 address in share memory (0-14 on SM107)
        desc = desc._insert_bit[0](start_address)
        # bits 14-15 unused (bit 14 is the address MSB on SM107)
        # bits 16-29 leading dim byte offset (16-30 on SM107)
        desc = desc._insert_bit[16](lbo)
        # bits 30-31 unused (bit 30 is the LBO MSB on SM107)
        # bits 32-45 stride dim byte offset
        desc = desc._insert_bit[32](sbo)
        # bits 46-48 001
        desc = desc._insert_bit[46](1)
        # bits 49-51 matrix base offset, not supported
        # bits 52    LBO mode, only matters for 48B K tile and not supported
        # bits 53-60 fixed, 0
        # bits 61-63 swizzle type
        desc = desc._insert_bit[61](UInt32(swizzle))

        return desc

    @inline(.always)
    def __iadd__(mut self, offset: UInt32):
        """Adds offset to descriptor's base address in-place.

        Args:
            offset: Byte offset to add to base address.
        """
        self = self + offset

    @inline(.always)
    def __add__(self, offset: UInt32) -> Self:
        """Adds offset to descriptor's base address.

        Args:
            offset: Byte offset to add to base address.

        Returns:
            New descriptor with updated base address.
        """
        comptime addr_mask = UInt32((1 << _smem_desc_addr_bits()) - 1)
        return Self(self.hi, self.lo + ((offset >> 4) & addr_mask))

    @inline(.always)
    def descriptor(self) -> MMASmemDescriptor:
        """Gets the descriptor for the shared memory operand.

        Returns:
            The descriptor for the shared memory operand as a `MMASmemDescriptor`.
        """
        return MMASmemDescriptor(UInt64(self.hi) << 32 | UInt64(self.lo))


# ===----------------------------------------------------------------------=== #
# UMMA
# ===----------------------------------------------------------------------=== #


@inline(.always)
def mma[
    kind: UMMAKind,
    //,
    cta_group: Int = 1,
    /,
    *,
    c_scale: UInt32 = 1,
    b_reuse: UMMABReuse = UMMABReuse.none,
](
    a_desc: MMASmemDescriptor,
    b_desc: MMASmemDescriptor,
    c_tmem: UInt32,
    inst_desc: UMMAInsDescriptor[kind],
):
    """Performs a matrix multiply-accumulate operation using the tcgen05.mma instruction.

    Parameters:
        kind: Data type of the matrices.
        cta_group: Number of ctas used by MMA.
        c_scale: Scale factor for the C matrix, 0 or 1.
        b_reuse: B collector buffer usage. Anything but `none` requires an
            FP8-class kind and a Rubin (sm_107) target.

    Args:
        a_desc: The descriptor for the A matrix.
        b_desc: The descriptor for the B matrix.
        c_tmem: The address of the C matrix in the tensor memory.
        inst_desc: The descriptor for the MMA instruction.
    """
    comptime assert (
        current_accelerator()._has_blackwell_tcgen05()
    ), "tcgen05.mma not supported on this GPU"

    comptime assert c_scale == 0 or c_scale == 1, String(
        "Invalid c_scale: ", c_scale
    )
    _check_b_reuse[kind, b_reuse]()
    comptime collector = b_reuse._collector_qualifier()

    comptime match cta_group:
        case 1:
            var masks = DynamicCoord[.uint32, 4]()

            inlined_assembly[
                """{
                    .reg .pred p;
                    setp.ne.b32 p, $4, 0;
                    tcgen05.mma.cta_group::1."""
                + String(kind)
                + collector
                + """ [$0], $1, $2, $3, {$5, $6, $7, $8}, p;
                }""",
                NoneType,
                constraints="r,l,l,r,n,r,r,r,r",
            ](
                c_tmem,
                a_desc,
                b_desc,
                inst_desc,
                c_scale,
                masks[0],
                masks[1],
                masks[2],
                masks[3],
            )
        case 2:
            var masks = DynamicCoord[.uint32, 8]()

            inlined_assembly[
                """{
                    .reg .pred p;
                    setp.ne.b32 p, $4, 0;
                    tcgen05.mma.cta_group::2."""
                + String(kind)
                + collector
                + """ [$0], $1, $2, $3, {$5, $6, $7, $8, $9, $10, $11, $12}, p;
                }""",
                NoneType,
                constraints="r,l,l,r,n,r,r,r,r,r,r,r,r",
            ](
                c_tmem,
                a_desc,
                b_desc,
                inst_desc,
                c_scale,
                masks[0],
                masks[1],
                masks[2],
                masks[3],
                masks[4],
                masks[5],
                masks[6],
                masks[7],
            )
        case _:
            comptime assert False, String("Unsupported cta group: ", cta_group)


@inline(.always)
def _get_scale_vector_size[kind: UMMAKind]() -> String:
    """Returns the block-scale qualifier for `kind`."""
    var value = String(".block_scale")
    comptime if kind == UMMAKind.KIND_MXF4NVF4:
        value = value + String(".block16")
    return value


@inline(.always)
def mma[
    kind: UMMAKind,
    //,
    cta_group: Int = 1,
    /,
    *,
    b_reuse: UMMABReuse = UMMABReuse.none,
](
    a_desc: MMASmemDescriptor,
    b_desc: MMASmemDescriptor,
    c_tmem: UInt32,
    inst_desc: UMMAInsDescriptor[kind],
    sfa_tmem: UInt32,
    sfb_tmem: UInt32,
    c_scale: UInt32,
):
    """Performs a matrix multiply-accumulate operation using the tcgen05.mma instruction.

    Parameters:
        kind: Data type of the matrices.
        cta_group: Number of ctas used by MMA.
        b_reuse: B collector buffer usage. Anything but `none` requires an
            FP8-class kind and a Rubin (sm_107) target.

    Args:
        a_desc: The descriptor for the A matrix.
        b_desc: The descriptor for the B matrix.
        c_tmem: The address of the C matrix in the tensor memory.
        inst_desc: The descriptor for the MMA instruction.
        sfa_tmem: The address of the block scale factor A in the tensor memory.
        sfb_tmem: The address of the block scale factor B in the tensor memory.
        c_scale: Scale factor for the C matrix, 0 or 1.
    """
    comptime assert (
        current_accelerator()._has_blackwell_tcgen05()
    ), "tcgen05.mma not supported on this GPU"

    comptime assert kind in (
        UMMAKind.KIND_MXF8F6F4,
        UMMAKind.KIND_MXF4,
        UMMAKind.KIND_MXF4NVF4,
    ), "Only MXF8F6F4, MXF4, or MXF4NVF4 MMA kind supports block scale factors"

    comptime scale_vector_size = _get_scale_vector_size[kind]()
    _check_b_reuse[kind, b_reuse]()
    comptime collector = b_reuse._collector_qualifier()

    comptime match cta_group:
        case 1:
            inlined_assembly[
                """{
                    .reg .pred p;
                    setp.ne.b32 p, $4, 0;
                    tcgen05.mma.cta_group::1."""
                + String(kind)
                + scale_vector_size
                + collector
                + """ [$0], $1, $2, $3, [$5], [$6], p;
                }""",
                NoneType,
                constraints="r,l,l,r,r,r,r",
            ](
                c_tmem,
                a_desc,
                b_desc,
                inst_desc,
                c_scale,
                sfa_tmem,
                sfb_tmem,
            )
        case 2:
            inlined_assembly[
                """{
                    .reg .pred p;
                    setp.ne.b32 p, $4, 0;
                    tcgen05.mma.cta_group::2."""
                + String(kind)
                + scale_vector_size
                + collector
                + """ [$0], $1, $2, $3, [$5], [$6], p;
                }""",
                NoneType,
                constraints="r,l,l,r,r,r,r",
            ](
                c_tmem,
                a_desc,
                b_desc,
                inst_desc,
                c_scale,
                sfa_tmem,
                sfb_tmem,
            )
        case _:
            comptime assert False, String("Unsupported cta group: ", cta_group)


@inline(.always)
def mma[
    kind: UMMAKind,
    //,
    cta_group: Int = 1,
    /,
    *,
    b_reuse: UMMABReuse = UMMABReuse.none,
](
    a_desc: MMASmemDescriptor,
    b_desc: MMASmemDescriptor,
    c_tmem: UInt32,
    inst_desc: UMMAInsDescriptor[kind],
    c_scale: UInt32,
):
    """Performs a matrix multiply-accumulate operation using the tcgen05.mma instruction.

    Parameters:
        kind: Data type of the matrices.
        cta_group: Number of ctas used by MMA.
        b_reuse: B collector buffer usage. Anything but `none` requires an
            FP8-class kind and a Rubin (sm_107) target.

    Args:
        a_desc: The descriptor for the A matrix.
        b_desc: The descriptor for the B matrix.
        c_tmem: The address of the C matrix in the tensor memory.
        inst_desc: The descriptor for the MMA instruction.
        c_scale: Scale factor for the C matrix. Any non-zero value is translated to `1`.
    """
    comptime assert (
        current_accelerator()._has_blackwell_tcgen05()
    ), "tcgen05.mma not supported on this GPU"
    _check_b_reuse[kind, b_reuse]()
    comptime collector = b_reuse._collector_qualifier()

    comptime match cta_group:
        case 1:
            var masks = DynamicCoord[.uint32, 4]()

            inlined_assembly[
                """{
                    .reg .pred p;
                    setp.ne.b32 p, $4, 0;
                    tcgen05.mma.cta_group::1."""
                + String(kind)
                + collector
                + """ [$0], $1, $2, $3, {$5, $6, $7, $8}, p;
                }""",
                NoneType,
                constraints="r,l,l,r,r,r,r,r,r",
            ](
                c_tmem,
                a_desc,
                b_desc,
                inst_desc,
                c_scale,
                masks[0],
                masks[1],
                masks[2],
                masks[3],
            )
        case 2:
            var masks = DynamicCoord[.uint32, 8]()

            inlined_assembly[
                """{
                    .reg .pred p;
                    setp.ne.b32 p, $4, 0;
                    tcgen05.mma.cta_group::2."""
                + String(kind)
                + collector
                + """ [$0], $1, $2, $3, {$5, $6, $7, $8, $9, $10, $11, $12}, p;
                }""",
                NoneType,
                constraints="r,l,l,r,r,r,r,r,r,r,r,r,r",
            ](
                c_tmem,
                a_desc,
                b_desc,
                inst_desc,
                c_scale,
                masks[0],
                masks[1],
                masks[2],
                masks[3],
                masks[4],
                masks[5],
                masks[6],
                masks[7],
            )
        case _:
            comptime assert False, String("Unsupported cta group: ", cta_group)


@inline(.always)
def mma[
    kind: UMMAKind,
    //,
    cta_group: Int = 1,
    /,
](
    a_desc: UInt32,
    b_desc: MMASmemDescriptor,
    c_tmem: UInt32,
    inst_desc: UMMAInsDescriptor[kind],
    c_scale: UInt32,
):
    """Performs a matrix multiply-accumulate operation using the tcgen05.mma instruction.

    Parameters:
        kind: Data type of the matrices.
        cta_group: Number of ctas used by MMA.

    Args:
        a_desc: The descriptor for the A matrix.
        b_desc: The descriptor for the B matrix.
        c_tmem: The address of the C matrix in the tensor memory.
        inst_desc: The descriptor for the MMA instruction.
        c_scale: Scale factor for the C matrix. Any non-zero value is interpreted as `1`.
    """
    comptime assert (
        current_accelerator()._has_blackwell_tcgen05()
    ), "tcgen05.mma not supported on this GPU"

    comptime match cta_group:
        case 1:
            var masks = DynamicCoord[.uint32, 4]()

            inlined_assembly[
                """{
                    .reg .pred p;
                    setp.ne.b32 p, $4, 0;
                    tcgen05.mma.cta_group::1."""
                + String(kind)
                + """ [$0], [$1], $2, $3, {$5, $6, $7, $8}, p;
                }""",
                NoneType,
                constraints="r,r,l,r,r,r,r,r,r",
            ](
                c_tmem,
                a_desc,
                b_desc,
                inst_desc,
                c_scale,
                masks[0],
                masks[1],
                masks[2],
                masks[3],
            )
        case 2:
            var masks = DynamicCoord[.uint32, 8]()

            inlined_assembly[
                """{
                    .reg .pred p;
                    setp.ne.b32 p, $4, 0;
                    tcgen05.mma.cta_group::2."""
                + String(kind)
                + """ [$0], [$1], $2, $3, {$5, $6, $7, $8, $9, $10, $11, $12}, p;
                }""",
                NoneType,
                constraints="r,r,l,r,r,r,r,r,r,r,r,r,r",
            ](
                c_tmem,
                a_desc,
                b_desc,
                inst_desc,
                c_scale,
                masks[0],
                masks[1],
                masks[2],
                masks[3],
                masks[4],
                masks[5],
                masks[6],
                masks[7],
            )
        case _:
            comptime assert False, String("Unsupported cta group: ", cta_group)


@inline(.always)
def mma[
    kind: UMMAKind,
    //,
    cta_group: Int = 1,
    /,
    *,
    c_scale: UInt32 = 1,
](
    a_desc: UInt32,
    b_desc: MMASmemDescriptor,
    c_tmem: UInt32,
    inst_desc: UMMAInsDescriptor[kind],
):
    """Performs a matrix multiply-accumulate operation using the tcgen05.mma instruction.

    Parameters:
        kind: Data type of the matrices.
        cta_group: Number of ctas used by MMA.
        c_scale: Scale factor for the C matrix, 0 or 1.

    Args:
        a_desc: The descriptor for the A matrix.
        b_desc: The descriptor for the B matrix.
        c_tmem: The address of the C matrix in the tensor memory.
        inst_desc: The descriptor for the MMA instruction.
    """
    comptime assert (
        current_accelerator()._has_blackwell_tcgen05()
    ), "tcgen05.mma not supported on this GPU"

    comptime assert c_scale == 0 or c_scale == 1, String(
        "Invalid c_scale: ", c_scale
    )

    comptime match cta_group:
        case 1:
            var masks = DynamicCoord[.uint32, 4]()

            inlined_assembly[
                """{
                    .reg .pred p;
                    setp.ne.b32 p, $4, 0;
                    tcgen05.mma.cta_group::1."""
                + String(kind)
                + """ [$0], [$1], $2, $3, {$5, $6, $7, $8}, p;
                }""",
                NoneType,
                constraints="r,r,l,r,n,r,r,r,r",
            ](
                c_tmem,
                a_desc,
                b_desc,
                inst_desc,
                c_scale,
                masks[0],
                masks[1],
                masks[2],
                masks[3],
            )
        case 2:
            var masks = DynamicCoord[.uint32, 8]()

            inlined_assembly[
                """{
                    .reg .pred p;
                    setp.ne.b32 p, $4, 0;
                    tcgen05.mma.cta_group::2."""
                + String(kind)
                + """ [$0], [$1], $2, $3, {$5, $6, $7, $8, $9, $10, $11, $12}, p;
                }""",
                NoneType,
                constraints="r,r,l,r,n,r,r,r,r,r,r,r,r",
            ](
                c_tmem,
                a_desc,
                b_desc,
                inst_desc,
                c_scale,
                masks[0],
                masks[1],
                masks[2],
                masks[3],
                masks[4],
                masks[5],
                masks[6],
                masks[7],
            )
        case _:
            comptime assert False, String("Unsupported cta group: ", cta_group)


# ===----------------------------------------------------------------------=== #
# UMMA Sync
# ===----------------------------------------------------------------------=== #


@inline(.always)
def mma_sp[
    kind: UMMAKind,
    //,
    cta_group: Int = 1,
    /,
    *,
    c_scale: UInt32 = 1,
](
    a_desc: MMASmemDescriptor,
    b_desc: MMASmemDescriptor,
    c_tmem: UInt32,
    sp_meta_tmem: UInt32,
    inst_desc: UMMAInsDescriptor[kind],
):
    """Performs a sparse-A `tcgen05.mma.sp` operation.

    Parameters:
        kind: Data type of the matrices.
        cta_group: Number of CTAs used by MMA.
        c_scale: Scale factor for the C matrix, 0 or 1.

    Args:
        a_desc: The descriptor for the A matrix.
        b_desc: The descriptor for the B matrix.
        c_tmem: The address of the C matrix in the tensor memory.
        sp_meta_tmem: The address of the sparsity metadata in tensor memory.
        inst_desc: The descriptor for the MMA instruction.
    """
    comptime assert (
        current_accelerator()._has_blackwell_tcgen05()
    ), "tcgen05.mma.sp not supported on this GPU"
    comptime assert c_scale == 0 or c_scale == 1, "c_scale must be 0 or 1"
    comptime assert kind not in (
        UMMAKind.KIND_MXF4,
        UMMAKind.KIND_MXF4NVF4,
        UMMAKind.KIND_MXF8F6F4,
    ), "block-scaled kinds require the sparse block-scaled mma_sp overload"
    comptime match cta_group:
        case 1:
            var masks = DynamicCoord[.uint32, 4]()
            inlined_assembly[
                """{
                    .reg .pred p;
                    setp.ne.b32 p, $5, 0;
                    tcgen05.mma.sp.cta_group::1."""
                + String(kind)
                + """ [$0], $1, $2, [$3], $4, {$6, $7, $8, $9}, p;
                }""",
                NoneType,
                constraints="r,l,l,r,r,r,r,r,r,r",
            ](
                c_tmem,
                a_desc,
                b_desc,
                sp_meta_tmem,
                inst_desc,
                c_scale,
                masks[0],
                masks[1],
                masks[2],
                masks[3],
            )
        case 2:
            var masks = DynamicCoord[.uint32, 8]()
            inlined_assembly[
                """{
                    .reg .pred p;
                    setp.ne.b32 p, $5, 0;
                    tcgen05.mma.sp.cta_group::2."""
                + String(kind)
                + """ [$0], $1, $2, [$3], $4, {$6, $7, $8, $9, $10, $11, $12, $13}, p;
                }""",
                NoneType,
                constraints="r,l,l,r,r,r,r,r,r,r,r,r,r,r",
            ](
                c_tmem,
                a_desc,
                b_desc,
                sp_meta_tmem,
                inst_desc,
                c_scale,
                masks[0],
                masks[1],
                masks[2],
                masks[3],
                masks[4],
                masks[5],
                masks[6],
                masks[7],
            )
        case _:
            comptime assert False, String("Unsupported cta group: ", cta_group)


@inline(.always)
def mma_sp[
    kind: UMMAKind,
    //,
    cta_group: Int = 1,
    /,
](
    a_desc: MMASmemDescriptor,
    b_desc: MMASmemDescriptor,
    c_tmem: UInt32,
    sp_meta_tmem: UInt32,
    inst_desc: UMMAInsDescriptor[kind],
    sfa_tmem: UInt32,
    sfb_tmem: UInt32,
    c_scale: UInt32,
):
    """Performs a block-scaled sparse-A `tcgen05.mma.sp` operation.

    Parameters:
        kind: Data type of the matrices (MXF8F6F4, MXF4, or MXF4NVF4).
        cta_group: Number of CTAs used by MMA.

    Args:
        a_desc: The descriptor for the A matrix.
        b_desc: The descriptor for the B matrix.
        c_tmem: The address of the C matrix in the tensor memory.
        sp_meta_tmem: The address of the sparsity metadata in tensor memory.
        inst_desc: The descriptor for the MMA instruction.
        sfa_tmem: The address of the block scale factor A in the tensor memory.
        sfb_tmem: The address of the block scale factor B in the tensor memory.
        c_scale: Scale factor for the C matrix, 0 or 1.
    """
    comptime assert (
        current_accelerator()._has_blackwell_tcgen05()
    ), "tcgen05.mma.sp not supported on this GPU"
    comptime assert kind in (
        UMMAKind.KIND_MXF8F6F4,
        UMMAKind.KIND_MXF4,
        UMMAKind.KIND_MXF4NVF4,
    ), "Only MXF8F6F4, MXF4, or MXF4NVF4 supports sparse block scaling"
    comptime assert (
        current_accelerator()._is_sm_107x()
    ), "sparse block-scaled tcgen05.mma.sp requires Rubin (sm_107/sm_107a)"

    comptime scale_vector_size = _get_scale_vector_size[kind]()
    comptime match cta_group:
        case 1:
            inlined_assembly[
                """{
                    .reg .pred p;
                    setp.ne.b32 p, $7, 0;
                    tcgen05.mma.sp.cta_group::1."""
                + String(kind)
                + scale_vector_size
                + """ [$0], $1, $2, [$3], $4, [$5], [$6], p;
                }""",
                NoneType,
                constraints="r,l,l,r,r,r,r,r",
            ](
                c_tmem,
                a_desc,
                b_desc,
                sp_meta_tmem,
                inst_desc,
                sfa_tmem,
                sfb_tmem,
                c_scale,
            )
        case 2:
            inlined_assembly[
                """{
                    .reg .pred p;
                    setp.ne.b32 p, $7, 0;
                    tcgen05.mma.sp.cta_group::2."""
                + String(kind)
                + scale_vector_size
                + """ [$0], $1, $2, [$3], $4, [$5], [$6], p;
                }""",
                NoneType,
                constraints="r,l,l,r,r,r,r,r",
            ](
                c_tmem,
                a_desc,
                b_desc,
                sp_meta_tmem,
                inst_desc,
                sfa_tmem,
                sfb_tmem,
                c_scale,
            )
        case _:
            comptime assert False, String("Unsupported cta group: ", cta_group)


@inline(.always)
def mma_arrive[
    cta_group: Int = 1,
    *,
    sync_restrict: Bool = False,
](mbar_ptr: Pointer[_, _, address_space=.shared]):
    """Arrives at the mbar pointer for the MMA instruction.

    Parameters:
        cta_group: Number of ctas used by MMA.
        sync_restrict: Whether to restrict the commit to the A operand's
            shared-memory reads. Requires Rubin and is combined into the
            instruction.

    Args:
        mbar_ptr: Pointer to the mbar.
    """

    comptime assert cta_group in (1, 2), String(
        "Unsupported cta group: ", cta_group
    )
    comptime if sync_restrict:
        comptime assert (
            current_accelerator()._is_sm_107x()
        ), "tcgen05.commit sync_restrict requires Rubin (sm_107/sm_107a)"

    comptime type = mbar_ptr.T
    comptime assert size_of[type]() == 8, "mbar_ptr must be 8 bytes"

    comptime restrict_suffix = (
        ".sync_restrict::shared::read::mma::a" if sync_restrict else ""
    )
    inlined_assembly[
        "tcgen05.commit.cta_group::"
        + String(cta_group)
        + ".mbarrier::arrive::one"
        + restrict_suffix
        + ".shared::cluster.b64 [$0];",
        NoneType,
        constraints="r",
        has_side_effect=True,
    ](Int32(Int(mbar_ptr)))


@inline(.always)
def mma_arrive_multicast[
    cta_group: Int = 1,
](mbar_ptr: Pointer[_, _, address_space=.shared], cta_mask: UInt16,):
    """Arrives at the mbar pointer for the MMA instruction for multiple ctas.

    Parameters:
        cta_group: Number of ctas used by MMA.

    Args:
        mbar_ptr: Pointer to the mbar.
        cta_mask: Mask of ctas to signal.
    """

    comptime assert cta_group in (1, 2), String(
        "Unsupported cta group: ", cta_group
    )

    comptime type = mbar_ptr.T
    comptime assert size_of[type]() == 8, "mbar_ptr must be 8 bytes"

    inlined_assembly[
        "tcgen05.commit.cta_group::"
        + String(cta_group)
        + ".mbarrier::arrive::one.shared::cluster.multicast::cluster.b64"
        " [$0], $1;",
        NoneType,
        constraints="r,h",
    ](Int32(Int(mbar_ptr)), cta_mask)


@inline(.always)
def mma_arrive_multicast[
    cta_group: Int = 1,
    *,
    sync_restrict: Bool = False,
](mbar_ptr: Pointer[_, _, address_space=.shared], cta_mask: UInt32):
    """Multicasts a tcgen05.commit arrival with a 32-bit CTA mask.

    Parameters:
        cta_group: Number of CTAs used by MMA.
        sync_restrict: Whether to restrict the commit to the A operand's
            shared-memory reads.

    Args:
        mbar_ptr: Pointer to the mbarrier.
        cta_mask: 32-bit mask of destination CTAs in the cluster.
    """
    comptime assert cta_group in (1, 2), String(
        "Unsupported cta group: ", cta_group
    )
    comptime assert (
        current_accelerator()._is_sm_107x()
    ), "tcgen05.commit multicast::cluster::32b requires Rubin (sm_107/sm_107a)"
    comptime assert size_of[mbar_ptr.T]() == 8, "mbar_ptr must be 8 bytes"
    comptime restrict_suffix = (
        ".sync_restrict::shared::read::mma::a" if sync_restrict else ""
    )
    inlined_assembly[
        "tcgen05.commit.cta_group::"
        + String(cta_group)
        + ".mbarrier::arrive::one"
        + restrict_suffix
        + ".shared::cluster.multicast::cluster::32b.b64 [$0], $1;",
        NoneType,
        constraints="r,r",
        has_side_effect=True,
    ](Int32(Int(mbar_ptr)), cta_mask)
