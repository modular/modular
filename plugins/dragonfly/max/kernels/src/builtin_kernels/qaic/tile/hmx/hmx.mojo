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
"""Provides floating-point HMX operations over shared Crouton TileTensors."""

from layout import ImmTileTensor, MutTileTensor, row_major
from layout.layout import TensorLayout
from qaic_max import hmx as isa
from qaic_max.hmx import HMX_FLOAT_BIAS_ALIGNMENT, HMX_FLOAT_BIAS_WORDS
from qaic_max.target import is_aic200

from ..crouton_layout import (
    CROUTON_DEPTH,
    CROUTON_TILE_BYTES,
    _crouton_layout_row_group,
    _validate_crouton_layout,
)


comptime HMXBiasLayout = type_of(row_major[HMX_FLOAT_BIAS_WORDS]())

# Weight operands need the low seven address bits clear.
comptime WEIGHT_ALIGNMENT = 128


@inline(.always)
def _check_alignment[
    alignment: Int
](pointer: Pointer[_, _, address_space=.shared]):
    """Checks an HMX operand alignment.

    HMX ignores the low address bits, so a misaligned operand reads or writes
    the wrong bytes instead of faulting.
    """
    assert Int(pointer) % alignment == 0, "HMX operand is misaligned"


@inline(.always)
def _aligned_pointer[
    dtype: DType,
    L: TensorLayout,
    origin: ImmOrigin,
    //,
    alignment: Int = CROUTON_TILE_BYTES,
](
    tensor: ImmTileTensor[dtype, L, origin, address_space=.shared, ...]
) -> ImmPointer[Scalar[dtype], origin, address_space=.shared]:
    """Returns the VTCM pointer of a scalar operand after checking its
    alignment.

    Parameters:
        dtype: The element dtype.
        L: The operand layout.
        origin: The origin of the operand.
        alignment: The required byte alignment of the operand.

    Args:
        tensor: The shared VTCM operand.

    Returns:
        The VTCM pointer of the operand.
    """
    comptime assert tensor.element_size == 1, "HMX requires scalar elements"
    var pointer = tensor.unsafe_ptr()
    _check_alignment[alignment](pointer)
    return pointer


@inline(.always)
def _check_crouton[
    dtype: DType, L: TensorLayout, //, rows: Int, cols: Int
](tensor: ImmTileTensor[dtype, L, address_space=.shared, ...]):
    """Checks that an operand is a spatial-major Crouton grid of the shape.

    Parameters:
        dtype: The element dtype.
        L: The operand layout.
        rows: The expected row count.
        cols: The expected column count.

    Args:
        tensor: The shared VTCM operand.
    """
    assert (
        Int(tensor.dim[0]()) == rows and Int(tensor.dim[1]()) == cols
    ), "HMX TileTensor dimensions do not match the operation shape"
    _validate_crouton_layout[dtype](tensor.layout, rows, cols)
    comptime assert (
        _crouton_layout_row_group[L] == 2
    ), "floating HMX requires spatial-major Crouton tiles"


struct HMX[
    dtype: DType,
    *,
    out_dtype: DType = dtype,
    shape: Tuple[Int, Int, Int] = (32, 32, 32),
]:
    """Issues HMX operations on the HMX thread using shared Crouton tiles.

    `mac()` accepts one logical operation of shape `(32, 32, K)` and
    accumulates one Crouton pair for each reduction block, up to 512 blocks
    (`K` of 16384). Output conversion uses `out_dtype`.

    Parameters:
        dtype: The matching activation and weight dtype, FP16 or BF16.
        out_dtype: The floating-point output dtype. BF16 requires V81.
        shape: The logical `(M, N, K)` operation shape.

    Safety:
        Provide complete spatial-major Croutons in shared VTCM. Synchronize
        producers before use and keep accumulator and bias ownership exclusive
        through the operation. Synchronize participating threads before a
        consumer reads stored results or reuses VTCM.

    Examples:

    ```mojo
    comptime Hmx = HMX[.float16, shape=(32, 32, 64)]
    Hmx.init_bias(bias)
    Hmx.clear()
    Hmx.mac(a.tile[32, 64](m, k), b.tile[64, 32](k, n))
    Hmx.store(c.tile[32, 32](m, n))
    ```
    """

    comptime M: Int = Self.shape[0]
    comptime N: Int = Self.shape[1]
    comptime K: Int = Self.shape[2]

    @staticmethod
    @inline(.always)
    def _validate():
        comptime assert Self.M == 32, "floating HMX requires 32 spatial rows"
        comptime assert Self.N == 32, "this HMX operation produces 32 channels"
        comptime assert (
            Self.K > 0 and Self.K % CROUTON_DEPTH == 0
        ), "HMX reduction depth must contain complete Crouton tiles"
        # `mac` issues one instruction per block, so the hardware sets no
        # per-call limit. 512 blocks (K of 16384) is the deepest reduction
        # checked on device. Larger operands also stop fitting in VTCM.
        comptime assert (
            Self.K // CROUTON_DEPTH <= 512
        ), "HMX reduction exceeds the 512 blocks verified on hardware"

    @staticmethod
    @inline(.always)
    def init_bias(
        scratch: MutTileTensor[
            .uint32, HMXBiasLayout, address_space=.shared, ...
        ],
    ):
        """Loads identity scale and zero bias from shared scratch."""
        Self._validate()
        comptime if is_aic200():
            comptime is_bf16 = Self.out_dtype == .bfloat16
            comptime scale = UInt32(0x3F80) if is_bf16 else UInt32(0x3C00)
            for channel in range(32):
                scratch[channel] = scale
                scratch[channel + 32] = UInt32(0)
        else:
            for channel in range(32):
                scratch[channel] = UInt32(64)
                scratch[channel + 32] = UInt32(0)
        isa.load_bias[Self.out_dtype](
            _aligned_pointer[alignment=HMX_FLOAT_BIAS_ALIGNMENT](
                scratch.as_imm()
            )
        )

    @staticmethod
    @inline(.always)
    def load_bias(
        bias: ImmTileTensor[.uint32, HMXBiasLayout, address_space=.shared, ...],
    ):
        """Loads caller-provided conversion bias and scale from shared VTCM."""
        Self._validate()
        isa.load_bias[Self.out_dtype](
            _aligned_pointer[alignment=HMX_FLOAT_BIAS_ALIGNMENT](bias)
        )

    @staticmethod
    @inline(.always)
    def clear():
        """Clears the floating accumulators before starting a reduction."""
        Self._validate()
        isa.clear()

    @staticmethod
    @inline(.always)
    def swap():
        """Swaps the primary and secondary floating accumulators."""
        Self._validate()
        isa.swap()

    @staticmethod
    @inline(.always)
    def mac[
        A: TensorLayout, B: TensorLayout
    ](
        a: ImmTileTensor[Self.dtype, A, address_space=.shared, ...],
        b: ImmTileTensor[Self.dtype, B, address_space=.shared, ...],
    ):
        """Accumulates one `(32, 32, K)` product from shared Crouton views.

        The reduction is issued one Crouton pair at a time in normal mode.
        Deep mode reads a different operand layout.
        """
        Self._validate()
        _check_crouton[Self.M, Self.K](a)
        _check_crouton[Self.K, Self.N](b)
        for block in range(Self.K // CROUTON_DEPTH):
            isa.mac(
                _aligned_pointer(a.tile[32, 32](0, block)),
                _aligned_pointer[alignment=WEIGHT_ALIGNMENT](
                    b.tile[32, 32](block, 0)
                ),
            )

    @staticmethod
    @inline(.always)
    def store[
        L: TensorLayout, //, *, retain: Bool = False
    ](c: MutTileTensor[Self.out_dtype, L, address_space=.shared, ...]):
        """Converts and stores the accumulated result to one shared Crouton.

        A store without `retain` leaves the accumulator cleared, so the next
        output tile needs no `clear()` before its first `mac()`. With
        `retain=True` the running sum stays in place for further `mac()`
        calls.

        Parameters:
            L: The output layout.
            retain: Whether to keep the accumulator after the store.

        Args:
            c: The shared Crouton that receives the converted result.
        """
        Self._validate()
        _check_crouton[Self.M, Self.N](c.as_imm())
        var output = c.unsafe_ptr()
        _check_alignment[CROUTON_TILE_BYTES](output)
        isa.store[retain=retain](output)
