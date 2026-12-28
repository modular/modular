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
"""Runs HMX (Hexagon Matrix eXtension) operations on dragonfly targets.

The module has two parts:

- Instructions: one HMX operation each (`load_bias`, `clear`, `mac`,
  `store`, `swap`). They use the LLVM HMX intrinsics where LLVM defines the
  operation and encoded instruction words where it does not.
- Matmul entry points (`hmx_*`): the bias init, crouton matmuls and thread
  barriers, built on the instructions above.

HMX operations run on the HMX thread. Other threads read stored output after
the barrier that follows the store (`qaic_max.sync.sync_threads`). A matmul
converts its row-major inputs to croutons on the HVX threads
(`builtin_kernels.qaic.tile.hmx_crouton`), multiplies them on the HMX thread,
and converts the output back to row-major.

These functions work only in device code compiled for a dragonfly target.
"""

from std.ffi import external_call
from std.os import abort
from std.sys import inlined_assembly, llvm_intrinsic
from qaic_max.sync import sync_hvx_and_dma_threads, sync_hvx_and_hmx_threads
from qaic_max.target import is_aic200, is_qaic
from qaic_sdk.device.qaic_hexagon_hmx import QAicHMXDims


# ===-----------------------------------------------------------------------===#
# Constants
# ===-----------------------------------------------------------------------===#

comptime HMX_ALIGNMENT: Int = 2048
"""Alignment for HMX crouton buffers (32x32 FP16 tile = 2048 bytes)."""

comptime HMX_INPUT_ALIGNMENT: Int = 128
"""Alignment for LHS input matrix in VTCM."""

comptime HMX_WEIGHT_ALIGNMENT: Int = 128
"""Alignment for RHS weight matrix in VTCM."""

comptime HMX_CROUTON_TILE_Y: Int = 32
"""Crouton tile size along Y dimension."""

comptime HMX_CROUTON_TILE_D: Int = 32
"""Crouton tile size along D dimension."""

comptime HMX_CROUTON_TILE_X: Int = 1
"""Crouton tile size along X dimension."""

comptime HMX_FLOAT_BIAS_WORDS: Int = 64
"""Words in a float bias table: one 64-bit bias state per output channel."""
comptime HMX_FLOAT_BIAS_ALIGNMENT: Int = 256
"""Alignment of a float bias table: V68 ignores the low 8 address bits."""
comptime HMX_WEIGHT_RANGE_UNIT_BYTES = 128


# ===-----------------------------------------------------------------------===#
# Instructions
# ===-----------------------------------------------------------------------===#


@inline(.always)
def spatial_field(value: Int) -> UInt32:
    """Encodes an HMX filter or spatial-mask descriptor field."""
    comptime lower_control_bits = 3
    comptime spatial_field_shift = 5
    return UInt32(
        ((value & ~lower_control_bits) << spatial_field_shift)
        | (value & lower_control_bits)
    )


enum ActivationMode(ImplicitlyCopyable):
    """HMX activation-side traversal modes."""

    case normal
    case deep


enum WeightMode(ImplicitlyCopyable):
    """HMX weight-side traversal modes."""

    case normal
    case deep


@inline(.always)
def _require_hmx():
    comptime assert is_qaic(), "HMX requires a QAIC target"


@inline(.always)
def _require_dtype[dtype: DType]():
    comptime assert (
        dtype == .float16 or dtype == .bfloat16
    ), "HMX floating-point operations support FP16 or BF16"
    comptime if dtype == .bfloat16:
        comptime assert is_aic200(), "BF16 HMX requires a V81 target"


@inline(.always)
def _mac_packet[
    activation_mode: ActivationMode, weight_mode: WeightMode
]() -> StaticString:
    """Returns the activation and weight halves of a MAC as one packet."""
    comptime match activation_mode:
        case .normal:
            comptime match weight_mode:
                case .normal:
                    return (
                        "{ activation.hf = mxmem($0, $1)\n"
                        "  weight.hf = mxmem($2, $3) }"
                    )
                case .deep:
                    return (
                        "{ activation.hf = mxmem($0, $1)\n"
                        "  weight.hf = mxmem($2, $3):deep }"
                    )
        case .deep:
            comptime match weight_mode:
                case .normal:
                    return (
                        "{ activation.hf = mxmem($0, $1):deep\n"
                        "  weight.hf = mxmem($2, $3) }"
                    )
                case .deep:
                    return (
                        "{ activation.hf = mxmem($0, $1):deep\n"
                        "  weight.hf = mxmem($2, $3):deep }"
                    )


@inline(.always)
def _vtcm_address(pointer: Pointer[_, _, address_space=.shared]) -> UInt32:
    """Returns the 32-bit VTCM address that HMX takes in a register."""
    return UInt32(Int(pointer))


@inline(.always)
def _intrinsic_pointer(
    pointer: Pointer[_, _, address_space=.shared]
) -> Pointer[UInt8, MutUnsafeUntrackedOrigin]:
    """Returns `pointer` in the generic address space the intrinsics take."""
    return Pointer[UInt8, MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(pointer)
    )


@inline(.always)
def load_bias[
    dtype: DType = .float16
](bias: ImmPointer[UInt32, _, address_space=.shared]):
    """Loads the floating-point conversion bias from VTCM.

    Output channel `c` takes words `c` and `c + 32` of the table. V68 reads
    only word `c`: an FP16 output bias in bits 31:16 and a signed power-of-two
    output scale in bits 5:0. On V81, word `c` holds the output scale and
    bias, and word `c + 32` holds the accumulator bias, negation and shaping
    fields; zero leaves the accumulator unchanged.

    Parameters:
        dtype: Payload format. BF16 requires a V81 target.

    Args:
        bias: The float bias table in VTCM.

    Safety:
        The table holds `HMX_FLOAT_BIAS_WORDS` words aligned to
        `HMX_FLOAT_BIAS_ALIGNMENT` bytes. Run on the HMX thread with exclusive
        bias ownership.
    """
    _require_hmx()
    _require_dtype[dtype]()
    # LLVM models `llvm.hexagon.M8.mxmem2.bias` as write-only, which lets dead
    # store elimination drop the stores that fill the table. The memory
    # clobber makes the table stores visible to the load.
    inlined_assembly[
        "bias = mxmem2($0)",
        NoneType,
        constraints="r,~{memory}",
        has_side_effect=True,
    ](_vtcm_address(bias))


@inline(.always)
def clear():
    """Clears the floating-point accumulators before a reduction.

    Safety:
        Run on the HMX thread with exclusive accumulator ownership.
    """
    _require_hmx()
    llvm_intrinsic["llvm.hexagon.M8.mxclracc.hf", NoneType]()


@inline(.always)
def swap():
    """Exchanges the two floating-point accumulators.

    A store without `retain` already swaps them, so this is needed only to
    reach the second accumulator after a store with `retain`.

    Safety:
        Run on the HMX thread with exclusive accumulator ownership.
    """
    _require_hmx()
    llvm_intrinsic["llvm.hexagon.M8.mxswapacc.hf", NoneType]()


@inline(.always)
def mac[
    dtype: DType, //
](
    activation: ImmPointer[Scalar[dtype], _, address_space=.shared],
    weight: ImmPointer[Scalar[dtype], _, address_space=.shared],
):
    """Accumulates one 32-by-32 floating-point crouton pair.

    This convenience form uses normal activation and weight traversal for one
    32-channel block. Use `mac` when the operation requires explicit modes or
    descriptors.

    Parameters:
        dtype: Activation and weight format. BF16 requires a V81 target.
            Select the output format separately with `store`.

    Args:
        activation: The 2048-byte-aligned activation crouton in VTCM.
        weight: The 128-byte-aligned weight crouton in VTCM.

    Safety:
        Both pointers must name complete spatial-major croutons in `dtype`.
        Run on the HMX thread after input producers finish.
    """
    comptime channels_per_atom = 32
    comptime channel_field_shift = 2
    comptime last_channel = channels_per_atom - 1
    comptime activation_descriptor = UInt32(last_channel << channel_field_shift)
    comptime vector_bytes = HMX_WEIGHT_RANGE_UNIT_BYTES
    comptime weight_atom_bytes = 2048
    comptime weight_descriptor = UInt32(weight_atom_bytes - vector_bytes)
    mac[.normal, .normal](
        activation, activation_descriptor, weight, weight_descriptor
    )


@inline(.always)
def mac[
    dtype: DType,
    //,
    activation_mode: ActivationMode = .normal,
    weight_mode: WeightMode = .normal,
](
    activation: ImmPointer[Scalar[dtype], _, address_space=.shared],
    activation_descriptor: UInt32,
    weight: ImmPointer[Scalar[dtype], _, address_space=.shared],
    weight_descriptor: UInt32,
    *,
    activation_fields: UInt32 = 0,
    weight_fields: UInt32 = 0,
):
    """Accumulates a floating-point crouton pair using explicit descriptors.

    Parameters:
        dtype: Activation and weight format. BF16 requires a V81 target.
            Select the output format separately with `store`.
        activation_mode: Activation traversal mode.
        weight_mode: Weight traversal mode.

    Args:
        activation: The 2048-byte-aligned activation crouton in VTCM.
        activation_descriptor: The activation range and channel fields.
        weight: The 128-byte-aligned weight crouton in VTCM.
        weight_descriptor: The weight range field.
        activation_fields: Filter fields that share the low bits of the
            activation address register.
        weight_fields: Control fields that share the low bits of the weight
            address register.

    Safety:
        Descriptors must match the VTCM operand extents. Run on the HMX
        thread after input producers finish.
    """
    _require_hmx()
    _require_dtype[dtype]()
    # BF16 uses the FP16 opcodes; bit 6 of the weight address selects it.
    comptime bf16_weight = UInt32(1 << 6 if dtype == .bfloat16 else 0)
    # HMX requires both halves in one packet. The LLVM intrinsics rely on a
    # pass that cannot always pair them after register allocation, so the
    # packet is written out here.
    inlined_assembly[
        _mac_packet[activation_mode, weight_mode](),
        NoneType,
        constraints="r,r,r,r,~{memory}",
        has_side_effect=True,
    ](
        _vtcm_address(activation) | activation_fields,
        activation_descriptor,
        _vtcm_address(weight) | weight_fields | bf16_weight,
        weight_descriptor,
    )


@inline(.always)
def store[
    dtype: DType, //, *, retain: Bool = False
](output: MutPointer[Scalar[dtype], _, address_space=.shared]):
    """Converts and stores one floating-point result crouton.

    Parameters:
        dtype: Output format. BF16 requires a V81 target.
        retain: Whether to preserve the accumulator after storing.

    Args:
        output: The 2048-byte-aligned output crouton in VTCM.

    Safety:
        Initialize matching float bias and accumulate a result before
        storing. BF16 output requires V81. Run on the HMX thread with
        exclusive accumulator and bias ownership. Other threads read the stored
        output after the barrier that follows the store.
    """
    _require_hmx()
    _require_dtype[dtype]()
    comptime output_descriptor = UInt32(0)
    comptime if is_aic200():
        # Convert control: bit 0 keeps the accumulator, bit 1 is set for a
        # float output without ReLU, and bit 7 selects BF16 output.
        comptime control = UInt32(
            (1 if retain else 0)
            | (1 << 1)
            | (1 << 7 if dtype == .bfloat16 else 0)
        )
        llvm_intrinsic["llvm.hexagon.M8.cvt.rs.hf", NoneType](control)
        llvm_intrinsic["llvm.hexagon.M8.mxmem", NoneType](
            _intrinsic_pointer(output), output_descriptor
        )
    else:
        # V68 has only the fused convert and store.
        comptime store_instruction = (
            "mxmem($0, $1):after:retain.hf = acc" if retain else "mxmem($0, $1):after.hf = acc"
        )
        inlined_assembly[
            store_instruction,
            NoneType,
            constraints="r,r,~{memory}",
            has_side_effect=True,
        ](_vtcm_address(output), output_descriptor)


# ===-----------------------------------------------------------------------===#
# HMX dimension descriptors
# ===-----------------------------------------------------------------------===#
#
# `QAicHMXDims` mirrors the SDK class layout (five `Int32` fields, 20 bytes)
# and lives in `qaic_sdk.device`.


def hmx_flat_dims_yd(m: Int, k: Int) -> QAicHMXDims:
    """Creates flat (row-major) HMX dims for a [M, K] matrix.

    For HMXShapeKind::YD: N=1, X=1, Y=M, D=K.
    """
    return QAicHMXDims(
        n_dim=Int32(1),
        x_dim=Int32(1),
        y_dim=Int32(m),
        d_dim=Int32(k),
        elem_size=Int32(2),
    )


def hmx_crouton_dims_from_flat(flat: QAicHMXDims) -> QAicHMXDims:
    """Converts flat dims to crouton (tiled) dims.

    Aligns Y and D up to multiples of 32, then divides by tile size.
    """
    var y_aligned = _align_to(Int(flat.y_dim), HMX_CROUTON_TILE_Y)
    var d_aligned = _align_to(Int(flat.d_dim), HMX_CROUTON_TILE_D)
    return QAicHMXDims(
        n_dim=flat.n_dim,
        x_dim=flat.x_dim,
        y_dim=Int32(y_aligned // HMX_CROUTON_TILE_Y),
        d_dim=Int32(d_aligned // HMX_CROUTON_TILE_D),
        elem_size=flat.elem_size,
    )


def hmx_crouton_size_in_bytes(crouton: QAicHMXDims) -> Int:
    """Computes total size in bytes for a crouton-layout tensor."""
    var total_elements = (
        Int(crouton.n_dim)
        * Int(crouton.x_dim)
        * Int(crouton.y_dim)
        * Int(crouton.d_dim)
        * HMX_CROUTON_TILE_X
        * HMX_CROUTON_TILE_Y
        * HMX_CROUTON_TILE_D
    )
    return total_elements * Int(crouton.elem_size)


def hmx_weight_dims(k: Int, n: Int) -> QAicHMXDims:
    """Creates the HMX weight dims for a [K, N] right-hand operand.

    The weight descriptor puts K in `x_dim` and N in `y_dim`, unlike the
    flat dims, which put rows in `y_dim`.

    Args:
        k: The reduction dimension.
        n: The output column count.

    Returns:
        The weight descriptor HMX matmuls take as `wt_dims`.
    """
    return QAicHMXDims(
        n_dim=Int32(1),
        x_dim=Int32(k),
        y_dim=Int32(n),
        d_dim=Int32(0),
        elem_size=Int32(0),
    )


struct HMXMatmulDims(TrivialRegisterPassable):
    """The four dimension descriptors of one HMX crouton matmul.

    Describes `C[M, N] = A[M, K] * B[K, N]`. Build it once per shape and
    reuse it across `hmx_crouton_matmul_16b` calls.
    """

    var out_flat: QAicHMXDims
    """Flat dims of the [M, N] output."""
    var out_crouton: QAicHMXDims
    """Crouton dims of the [M, N] output."""
    var lhs_crouton: QAicHMXDims
    """Crouton dims of the [M, K] left-hand operand."""
    var weight: QAicHMXDims
    """Weight dims of the [K, N] right-hand operand."""

    def __init__(out self, m: Int, n: Int, k: Int):
        """Builds the descriptors for an M x K by K x N matmul.

        Args:
            m: The output row count.
            n: The output column count.
            k: The reduction dimension.
        """
        self.out_flat = hmx_flat_dims_yd(m, n)
        self.out_crouton = hmx_crouton_dims_from_flat(self.out_flat)
        self.lhs_crouton = hmx_crouton_dims_from_flat(hmx_flat_dims_yd(m, k))
        self.weight = hmx_weight_dims(k, n)


def _align_to(value: Int, alignment: Int) -> Int:
    """Aligns value up to the nearest multiple of alignment (power of 2)."""
    return (value + alignment - 1) & ~(alignment - 1)


# ===-----------------------------------------------------------------------===#
# Matmul
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _vtcm_base() -> Int:
    # Asks `qshimQuery` rather than calling `qshimGetBaseVtcmAddr`: the
    # compiler declares that symbol itself for VTCM allocations, and a second
    # declaration from `external_call` conflicts with it.
    comptime base_vtcm_address_query = UInt32(7)
    var base: Int64 = 0
    _ = external_call["qshimQuery", UInt32](
        base_vtcm_address_query, Pointer(to=base)
    )
    return Int(base)


def init_matmul_bias[dtype: DType = .float16]():
    """Loads the identity conversion bias that `crouton_matmul` expects.

    Parameters:
        dtype: Output format. BF16 requires a V81 target.

    Safety:
        Run on the HMX thread before `crouton_matmul`. The bias table is
        staged in the first 256 bytes of VTCM, so they must not hold live
        data.
    """
    _require_hmx()
    _require_dtype[dtype]()
    comptime output_channels = HMX_FLOAT_BIAS_WORDS // 2
    # On V68, 64 sets no bit of the scale exponent, so the scale is 1.
    comptime identity = UInt32(
        (0x3F80 if dtype == .bfloat16 else 0x3C00) if is_aic200() else 64
    )
    var bias = Pointer[UInt32, MutUnsafeUntrackedOrigin, address_space=.shared](
        unsafe_from_address=_vtcm_base()
    )
    for channel in range(output_channels):
        bias.unsafe_offset(channel)[] = identity
        bias.unsafe_offset(output_channels + channel)[] = 0
    load_bias[dtype](bias)


@inline(.always)
def _clear_accumulators():
    clear()


@inline(.always)
def _mac_channels[
    dtype: DType, //
](
    activation: ImmPointer[Scalar[dtype], _, address_space=.shared],
    weight: ImmPointer[Scalar[dtype], _, address_space=.shared],
    channels: Int,
    deep: Bool,
):
    var weight_descriptor = UInt32(channels * 64 - HMX_WEIGHT_RANGE_UNIT_BYTES)
    if deep:
        var blocks = UInt32(channels // 32 - 1)
        mac[.deep, .normal](
            activation, (blocks << 11) | (31 << 2), weight, weight_descriptor
        )
    else:
        mac[.normal, .normal](
            activation, UInt32((channels - 1) << 2), weight, weight_descriptor
        )


def crouton_matmul[
    dtype: DType, //
](
    output: MutPointer[Scalar[dtype], _, address_space=.shared],
    lhs: ImmPointer[Scalar[dtype], _, address_space=.shared],
    rhs: ImmPointer[Scalar[dtype], _, address_space=.shared],
    lhs_dims: QAicHMXDims,
    output_dims: QAicHMXDims,
    weight_dims: QAicHMXDims,
    *,
    clear: Bool,
    write: Bool,
):
    """Multiplies crouton operands. The result must match the reference
    output bit for bit.

    For each output crouton, the reduction uses `:deep` MACs of up to 1024
    channels when there are at least 64 channels, one-crouton MACs otherwise,
    and a partial MAC for the channels after the last full crouton.

    Parameters:
        dtype: Operand and output format. BF16 requires a V81 target.

    Args:
        output: The [M, N] output croutons.
        lhs: The [M, K] left-hand croutons.
        rhs: The [K, N] weight croutons.
        lhs_dims: Crouton dims of `lhs`, as `hmx_crouton_dims_from_flat`.
        output_dims: Crouton dims of `output`.
        weight_dims: Weight dims of `rhs`, as `hmx_weight_dims`.
        clear: Whether to clear the accumulators first.
        write: Whether to store each output crouton. Without it the
            accumulator carries over, which is meaningful only for a single
            output crouton.

    Safety:
        Run on the HMX thread after `init_matmul_bias`, with `lhs` and
        `output` 2048-byte aligned and `rhs` 128-byte aligned in VTCM. The
        dims describe one batch: `n_dim` is 1.
    """
    comptime crouton_elements = 1024
    comptime max_deep_channels = 1024
    # One input channel of a weight crouton holds 32 output channels.
    comptime weight_channel_elements = 32
    var k_padded = _align_to(Int(weight_dims.x_dim), 4)
    var n_padded = _align_to(Int(weight_dims.y_dim), 32)
    var channels = min(Int(lhs_dims.d_dim) * 32, k_padded)
    var deep = channels >= 64
    var chunk = min(max_deep_channels, channels // 32 * 32) if deep else 32
    var single_mac = channels <= chunk
    var lhs_row = Int(lhs_dims.d_dim) * crouton_elements
    var output_row = Int(output_dims.d_dim) * crouton_elements
    debug_assert(
        Int(lhs_dims.n_dim) == 1 and Int(weight_dims.n_dim) == 1,
        "crouton_matmul supports one batch",
    )

    if clear:
        _clear_accumulators()
    var weights = rhs
    for n_tile in range(n_padded // 32):
        for m_tile in range(Int(output_dims.y_dim)):
            var activation = lhs.unsafe_offset(m_tile * lhs_row)
            if channels <= 0:
                # A MAC encodes `channels - 1`, so an empty reduction would
                # issue a malformed descriptor.
                pass
            elif single_mac:
                _mac_channels(activation, weights, channels, deep)
            else:
                var weight = weights
                var done = 0
                while done < channels - 31:
                    var step = min(
                        max_deep_channels, (channels - done) // 32 * 32
                    ) if deep else 32
                    _mac_channels(activation, weight, step, deep)
                    activation = activation.unsafe_offset(step * 32)
                    weight = weight.unsafe_offset(
                        step * weight_channel_elements
                    )
                    done += step
                if done < channels:
                    _mac_channels(activation, weight, channels - done, False)
            if write:
                store(
                    output.unsafe_offset(
                        m_tile * output_row + n_tile * crouton_elements
                    )
                )
        weights = weights.unsafe_offset(channels * weight_channel_elements)


# ===-----------------------------------------------------------------------===#
# Matmul entry points
# ===-----------------------------------------------------------------------===#


# BF16 is a runtime flag at the entry points, but BF16 HMX only encodes on V81.
comptime _bf16_unsupported = "BF16 HMX requires a V81 target"


@inline(.never)
def hmx_matmul_bias_init_16b(is_bf16: Bool = False) -> UInt32:
    """Initializes HMX bias registers for 16-bit crouton matmul.

    Must be called once at kernel start by the HMX thread only. `is_bf16`
    selects the operand interpretation; BF16 requires a V81 target.

    Returns:
        0, the success status.
    """
    if is_bf16:
        comptime if is_aic200():
            init_matmul_bias[.bfloat16]()
        else:
            abort(_bf16_unsupported)
    else:
        init_matmul_bias[.float16]()
    return 0


@inline(.always)
def _shared[
    dtype: DType
](address: Int) -> Pointer[
    Scalar[dtype], MutUnsafeUntrackedOrigin, address_space=.shared
]:
    return Pointer[
        Scalar[dtype], MutUnsafeUntrackedOrigin, address_space=.shared
    ](unsafe_from_address=address)


@inline(.always)
def _crouton_matmul_16b(
    dst: Int,
    lhs: Int,
    rhs: Int,
    lhs_dims: QAicHMXDims,
    out_dims: QAicHMXDims,
    weight_dims: QAicHMXDims,
    clear_acc: Bool,
    write_dst: Bool,
    is_bf16: Bool,
):
    @inline(.always)
    def run[dtype: DType]() {imm}:
        crouton_matmul(
            _shared[dtype](dst),
            _shared[dtype](lhs),
            _shared[dtype](rhs),
            lhs_dims,
            out_dims,
            weight_dims,
            clear=clear_acc,
            write=write_dst,
        )

    if is_bf16:
        comptime if is_aic200():
            run[.bfloat16]()
        else:
            abort(_bf16_unsupported)
    else:
        run[.float16]()


@inline(.never)
def hmx_crouton_matmul_16b(
    dst: MutPointer[UInt8, _],
    lhs: ImmPointer[UInt8, _],
    rhs: ImmPointer[UInt8, _],
    dims: ImmPointer[HMXMatmulDims, _],
    *,
    clear_acc: Bool,
    write_dst: Bool,
    is_bf16: Bool = False,
) -> UInt32:
    """Runs an HMX matmul on 16-bit crouton operands from one set of
    descriptors.

    Must be called by the HMX thread only.

    Args:
        dst: The [M, N] output, in crouton format.
        lhs: The [M, K] left-hand operand, in crouton format.
        rhs: The [K, N] right-hand operand, in crouton format.
        dims: The descriptors for this shape. Passed by pointer because a
            by-value or `ref` struct is copied onto the stack at this
            out-of-line call, which costs spills in the tile loop.
        clear_acc: Whether to zero the accumulator before multiplying.
        write_dst: Whether to write the accumulator to `dst` afterwards.
        is_bf16: Whether the operands are bf16 rather than fp16.

    Returns:
        0, the success status.
    """
    _crouton_matmul_16b(
        Int(dst),
        Int(lhs),
        Int(rhs),
        dims[].lhs_crouton,
        dims[].out_crouton,
        dims[].weight,
        clear_acc,
        write_dst,
        is_bf16,
    )
    return 0


# ===-----------------------------------------------------------------------===#
# HMX Thread Synchronization
# ===-----------------------------------------------------------------------===#


@inline(.never)
def hmx_sync_hvx_and_hmx_threads(thread_id: UInt32):
    """Synchronizes HVX and HMX threads (barrier)."""
    sync_hvx_and_hmx_threads(thread_id)


@inline(.never)
def hmx_sync_hvx_and_dma_threads(thread_id: UInt32):
    """Synchronizes HVX and DMA threads (barrier)."""
    sync_hvx_and_dma_threads(thread_id)
