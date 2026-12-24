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

"""
Library for compressing and decompressing FP16 weights into MXFP6 for QAIC
targets.

Provides APIs to:
- Convert FP16 tensors (in "D32 Weights"/"Crouton weights" layout) to a
compressed representation using MXFP6. Targeted for CPU.
- Convert compressed MXFP6 tensors to FP16 tensors in D32 weights layout.
Targeted for AIC.

The compression function `compress_fp16_d32_weights_tensor_to_mxfp6` compresses
an entire tensor.

The decompression function:
`decompress_tensor_mxfp6_to_fp16_multi_thread_kernel` decompresses an entire
tensor but is not meant for production use cases. Instead
`decompress_mxfp6_chunk_to_fp16_kernel` is to be used. It's written to run on a
single thread and only decompresses a "chunk" (explained below) at a time. It's
meant to be integrated into a fused decompress->matmul kernel.

MXFP6 compressed data is divided into "chunks". This consists of 128 E8M0
scales followed by 4096 MXFP6 values packed into 3072 bytes.

The packed MXFP6 data can further be divided into "packs" of 512 MXFP6 values
packed into 384 bytes (3 HVX vectors' worth). More info on the packing layout
is described in the `pack_mxfp6_elements` function definition.
"""

from std.math import exp2, align_up, align_down, ceildiv, max, min
from std.memory import bitcast
from std.utils import StaticTuple
from std.utils.numerics import FPUtils
from std.sys import size_of

from qaic_max.backend import _is_qaic
from qaic_max.target import npu_thread_idx, HVX_VECTOR_SIZE

# Per the OCP MX specification
comptime MXFP6_BLOCK_SIZE = 32

# 512 MXFP6 values are packed into 3 HVX vectors at a time.
comptime MXFP6_NUM_ELEMENTS_PER_PACK = 512

# Number of E8M0 scales per chunk (128)
comptime MXFP6_NUM_SCALES_PER_CHUNK = HVX_VECTOR_SIZE

# Size of a chunk including only the MXFP6 values, not the scales
comptime MXFP6_NUM_ELEMENT_BYTES_PER_CHUNK = MXFP6_NUM_ELEMENTS_PER_CHUNK * 6 / 8

# Number of values per chunk (4096)
comptime MXFP6_NUM_ELEMENTS_PER_CHUNK = MXFP6_NUM_SCALES_PER_CHUNK * MXFP6_BLOCK_SIZE

# Size of a compressed MXFP6 chunk in bytes
# (3072 bytes of MXFP6 values + 128 bytes of scales = 3200 bytes)
comptime MXFP6_NUM_BYTES_PER_CHUNK = MXFP6_NUM_ELEMENT_BYTES_PER_CHUNK + MXFP6_NUM_SCALES_PER_CHUNK

# Size of an uncompressed (FP16) chunk in bytes (8192)
comptime FP16_NUM_BYTES_PER_CHUNK = HVX_VECTOR_SIZE * MXFP6_BLOCK_SIZE * size_of[
    DType.float16
]()

# ===-----------------------------------------------------------------------===#
# Scalar functions for converting between FP16 & MXFP6
# ===-----------------------------------------------------------------------===#

comptime FP16_MIN_VAL_AS_POW_2 = -24  # 2^-24 is smallest representable FP16 val

# FIXME: Add FP6_E2M3 dtype?
comptime E2M3_MAX_EXPONENT = 2
comptime E2M3_EXPONENT_BIAS = 1
comptime E2M3_EXPONENT_WIDTH = 2
comptime E2M3_EXPONENT_MASK = ((1 << E2M3_EXPONENT_WIDTH) - 1)
comptime E2M3_MANTISSA_WIDTH = 3
comptime E2M3_PADDING_WIDTH = 2
comptime E2M3_MANTISSA_MASK = ((1 << E2M3_MANTISSA_WIDTH) - 1)

# FIXME: Add FP8_E8M0 support to `max_exponent` in dtype.mojo
comptime E8M0_EXPONENT_BIAS = 127


def get_scale(v: Float16) -> Float8_e8m0fnu:
    """Calculates the MX scale factor from FP16 value `v`.

    Args:
        v: The value to extract the scale from.

    Returns:
        The E8M0 scale factor.
    """
    if v == 0:
        return bitcast[.float8_e8m0fnu](
            Int8(FP16_MIN_VAL_AS_POW_2 + E8M0_EXPONENT_BIAS)
        )

    var exp_unbiased: Int = (
        FPUtils.get_exponent_biased(v) - FPUtils[.float16].exponent_bias()
    )

    var exp_adjusted: Int = max(
        exp_unbiased - E2M3_MAX_EXPONENT + 1, FP16_MIN_VAL_AS_POW_2
    )

    var exp_e8m0: Int = exp_adjusted + E8M0_EXPONENT_BIAS

    return bitcast[.float8_e8m0fnu](Int8(exp_e8m0))


def fp16_to_e2m3(v: Float16, scale: Float8_e8m0fnu) -> UInt8:
    """Converts an FP16 value with a scale factor to E2M3.

    Args:
        v: Source FP16 value.
        scale: E8M0 scale factor.

    Returns:
        A uint8 with the E2M3 in the 6 most significant bits, padded with zeros.
    """
    var scaled_v: Float32 = Float32(v) / Float32(scale)

    var s: Bool = FPUtils.get_sign(scaled_v)
    var e: Int = (
        FPUtils.get_exponent_biased(scaled_v)
        - FPUtils[.float32].exponent_bias()
        + E2M3_EXPONENT_BIAS
    )
    var m: Int = FPUtils.get_mantissa(scaled_v)

    # Add implicit 1 if E2M3 value is subnormal
    if e <= 0:
        m |= 1 << FPUtils[.float32].mantissa_width()
        m >>= min(-e + 1, 31)
        e = 0

    # Round to nearest even on mantissa bits we are going to truncate
    var round_bit: Int = (
        FPUtils[.float32].mantissa_width() - E2M3_MANTISSA_WIDTH - 1
    )
    var round_bits: Int = 1 << round_bit
    if (m & (1 << (round_bit + 1))) == 0:
        round_bits -= 1
    m += round_bits

    # Bump exponent if mantissa rounded up
    e += m >> FPUtils[.float32].mantissa_width()

    # Truncate mantissa low bits to fit in compressed bits
    m >>= (
        FPUtils[.float32].mantissa_width()
        - E2M3_MANTISSA_WIDTH
        - E2M3_PADDING_WIDTH
    )
    m &= E2M3_MANTISSA_MASK << E2M3_PADDING_WIDTH

    var max_exp: Int = (1 << E2M3_EXPONENT_WIDTH) - 1
    if e > max_exp:
        # Saturate to the max value
        e = E2M3_EXPONENT_MASK
        m = E2M3_MANTISSA_MASK << E2M3_PADDING_WIDTH

    var e2m3: UInt8 = 0
    e2m3 |= UInt8(s) << (
        E2M3_EXPONENT_WIDTH + E2M3_MANTISSA_WIDTH + E2M3_PADDING_WIDTH
    )
    e2m3 |= UInt8(e) << (E2M3_MANTISSA_WIDTH + E2M3_PADDING_WIDTH)
    e2m3 |= UInt8(m)

    return e2m3


def e2m3_to_fp16(v: UInt8, scale: Float8_e8m0fnu) -> Float16:
    """Converts an E2M3 value with a scale factor to FP16.

    Args:
        v: Source E2M3 value.
        scale: E8M0 scale factor.

    Returns:
        Float16 value resulting from `v * scale`.
    """
    var s: Float16 = Float16(
        v >> (E2M3_EXPONENT_WIDTH + E2M3_MANTISSA_WIDTH + E2M3_PADDING_WIDTH)
    )
    var e: Float16 = Float16(
        (v >> (E2M3_MANTISSA_WIDTH + E2M3_PADDING_WIDTH)) & E2M3_EXPONENT_MASK
    )
    var m: Float16 = Float16((v >> E2M3_PADDING_WIDTH) & E2M3_MANTISSA_MASK)

    var sign: Float16 = -1.0 if s else 1.0
    var exp: Float16 = exp2(
        1 - E2M3_EXPONENT_BIAS if e == 0 else e - E2M3_EXPONENT_BIAS
    )
    var man: Float16 = (
        exp2(Float16(-E2M3_MANTISSA_WIDTH)) * m if e
        == 0 else 1 + exp2(Float16(-E2M3_MANTISSA_WIDTH)) * m
    )

    return sign * exp * man * Float16(scale)


# ===-----------------------------------------------------------------------===#
# Functions for converting a D32 Weights K fiber of FP16 data to MXFP6
# ===-----------------------------------------------------------------------===#

# It's a happy coincidence that the D32 weights layout interleaves the N
# dimension in blocks of 32 values -- same as MXFP6 block size
comptime NUM_INTERLEAVED_BLOCKS = 2

comptime MIN_SCALE = bitcast[.float8_e8m0fnu](
    Int8(FP16_MIN_VAL_AS_POW_2 + E8M0_EXPONENT_BIAS)
)


def find_interleaved_scales[
    w_origin: MutOrigin,
    s_origin: MutOrigin,
    //,
    K_D32: Int,
    num_scales_per_k_d32: Int,
    /,
](
    weights: Pointer[Float16, w_origin],
    scales: Pointer[Float8_e8m0fnu, s_origin],
):
    """Calculates MX block scales of a crouton K fiber.

    Parameters:
        K_D32: K dimension of D32 weights tensor. Number of elements in `weights` vector. Constraints: Must multiple of MX block size (32).
        num_scales_per_k_d32: Number of scales per N dimension of the D32 weights tensor.

    Args:
        weights: K vector from a tensor in D32 Weights layout.
        scales: Output pointer. MX block scales of `weights`. Must be allocated with at `K_D32 / 32` elements.
    """
    comptime assert (
        K_D32 % MXFP6_BLOCK_SIZE == 0
    ), "K_D32 must be a multiple of 32"

    for i in range(num_scales_per_k_d32):
        scales.unsafe_offset(i)[] = MIN_SCALE

    for k in range(0, K_D32 / MXFP6_BLOCK_SIZE, NUM_INTERLEAVED_BLOCKS):
        for n in range(MXFP6_BLOCK_SIZE):
            for k2 in range(NUM_INTERLEAVED_BLOCKS):
                var i: Int = (
                    k * MXFP6_BLOCK_SIZE + n * NUM_INTERLEAVED_BLOCKS + k2
                )
                if i >= K_D32:
                    break

                var weight: Float16 = weights.unsafe_offset(i)[]
                var scale: Float8_e8m0fnu = get_scale(weight)
                var scale_idx: Int = n + align_down(k, MXFP6_BLOCK_SIZE)
                if scale_idx > num_scales_per_k_d32:
                    continue

                # FIXME: Unable to directly compare E8M0 values
                # e.g. `if scale > scales[scale_idx]`
                # "Invalid operand types for FCmp instruction"
                # "%131 = fcmp contract ogt i8 %126, %130"
                if bitcast[.uint8](scale) > bitcast[.uint8](
                    scales.unsafe_offset(scale_idx)[]
                ):
                    scales.unsafe_offset(scale_idx)[] = scale


def process_elements[
    fp16_weights_origin: MutOrigin,
    scales_origin: MutOrigin,
    e2m3_weights_origin: MutOrigin,
    //,
    K_D32: Int,
    /,
](
    fp16_weights: Pointer[Float16, fp16_weights_origin],
    scales: Pointer[Float8_e8m0fnu, scales_origin],
    e2m3_weights: Pointer[UInt8, e2m3_weights_origin],
):
    """Calculates MX block scales of a crouton K fiber.

    Parameters:
        K_D32: K dimension of D32 weights tensor. Number of elements in `weights` vector. Constraints: Must multiple of MX block size (32).

    Args:
        fp16_weights: K vector from a tensor in D32 Weights layout.
        scales: Scales pointer from `find_interleaved_scales`. Must be allocated with at `K_D32 / 32` elements.
        e2m3_weights: Output. The weights scaled and compressed to E2M3. Each uint8 contains one E2M3 value with 0 padding in the least significant bits.
    """
    comptime assert (
        K_D32 % MXFP6_BLOCK_SIZE == 0
    ), "K_D32 must be a multiple of 32"

    for k in range(0, K_D32 / MXFP6_BLOCK_SIZE, NUM_INTERLEAVED_BLOCKS):
        for n in range(MXFP6_BLOCK_SIZE):
            for k2 in range(NUM_INTERLEAVED_BLOCKS):
                var weight_idx: Int = (
                    k * MXFP6_BLOCK_SIZE + n * NUM_INTERLEAVED_BLOCKS + k2
                )
                var fp16_weight: Float16 = fp16_weights.unsafe_offset(
                    weight_idx
                )[]

                var scale_idx: Int = n + align_down(k, MXFP6_BLOCK_SIZE)
                var scale: Float8_e8m0fnu = scales.unsafe_offset(scale_idx)[]

                e2m3_weights.unsafe_offset(weight_idx)[] = fp16_to_e2m3(
                    fp16_weight, scale
                )


def pack_mxfp6_elements[
    w_origin: MutOrigin, p_origin: MutOrigin, //, num_elems: Int, /
](
    e2m3_elems: Pointer[UInt8, w_origin],
    packed_e2m3_elems: Pointer[UInt8, p_origin],
):
    """Packs E2M3 values into a format optimized for HVX decompression.

    Parameters:
        num_elems: Number of E2M3 elements to be packed. Constraints: Must be a multiple of 512.

    Args:
        e2m3_elems: E2M3 elements to be packed. Each uint8 should contain one entire E2M3 value in the most significant bits.
        packed_e2m3_elems: Output. Must be allocated with at `num_elems * 3 / 4` elements.

    Notes:
        The diagram below describes the packing of 8 MXFP6 elements into the
        corresponding 16-bit lanes of 3 HVX_Vectors. Each HVX_Vector contains
        64 such lanes, so 3 HVX_Vectors store up to 512 elements altogether.
        The notation i:j refers to the jth bit of the ith MXFP6 element.

        packed 16-bit lanes
        15   14   13   12   11   10    9    8    7    6    5    4    3    2    1    0
        0:5  6:2-------6:0  0:4-----------------0:0  3:4-----------------3:0  3:5  4:5
        1:5  7:2-------7:0  1:4-----------------1:0  4:4-----------------4:0  7:4--7:3
        2:5  6:4--6:3  5:5  2:4-----------------2:0  5:4-----------------5:0  6:5  7:5

        unpacked 16-bit lanes
        0:5                 0:4-----------------0:0
        1:5                 1:4-----------------1:0
        2:5                 2:4-----------------2:0
        3:5                 3:4-----------------3:0
        ... etc.
    """
    # number of fp16 lanes in an HVX vector
    comptime num_lanes = 64

    comptime assert (
        num_elems % MXFP6_NUM_ELEMENTS_PER_PACK == 0
    ), "num_elems must be a multiple of 512"

    comptime sign_mask: UInt16 = 0b1000000000000000
    comptime em_mask: UInt16 = 0b0000111110000000
    comptime e_mask: UInt16 = 0b0000110000000000
    comptime m_mask: UInt16 = 0b0000001110000000

    def map_to_fp16(elem: UInt8) -> UInt16:
        return ((UInt16(elem) << 8) & sign_mask) | (
            (UInt16(elem) << 5) & em_mask
        )

    var packed: Pointer[UInt16, p_origin] = packed_e2m3_elems.unsafe_bitcast[
        UInt16
    ]()
    for i in range(num_elems / MXFP6_NUM_ELEMENTS_PER_PACK):
        var packed_0 = packed.unsafe_offset(3 * num_lanes * i).unsafe_offset(
            0 * num_lanes
        )
        var packed_1 = packed.unsafe_offset(3 * num_lanes * i).unsafe_offset(
            1 * num_lanes
        )
        var packed_2 = packed.unsafe_offset(3 * num_lanes * i).unsafe_offset(
            2 * num_lanes
        )

        for j in range(num_lanes):
            var elem: UInt16 = map_to_fp16(
                e2m3_elems.unsafe_offset(
                    MXFP6_NUM_ELEMENTS_PER_PACK * i + num_lanes * 0 + j
                )[]
            )
            packed_0.unsafe_offset(j)[] = elem

        for j in range(num_lanes):
            var elem: UInt16 = map_to_fp16(
                e2m3_elems.unsafe_offset(
                    MXFP6_NUM_ELEMENTS_PER_PACK * i + num_lanes * 1 + j
                )[]
            )
            packed_1.unsafe_offset(j)[] = elem

        for j in range(num_lanes):
            var elem: UInt16 = map_to_fp16(
                e2m3_elems.unsafe_offset(
                    MXFP6_NUM_ELEMENTS_PER_PACK * i + num_lanes * 2 + j
                )[]
            )
            packed_2.unsafe_offset(j)[] = elem

        for j in range(num_lanes):
            var elem: UInt16 = map_to_fp16(
                e2m3_elems.unsafe_offset(
                    MXFP6_NUM_ELEMENTS_PER_PACK * i + num_lanes * 3 + j
                )[]
            )
            packed_0.unsafe_offset(j)[] |= ((elem & sign_mask) >> 14) | (
                (elem & em_mask) >> 5
            )

        for j in range(num_lanes):
            var elem: UInt16 = map_to_fp16(
                e2m3_elems.unsafe_offset(
                    MXFP6_NUM_ELEMENTS_PER_PACK * i + num_lanes * 4 + j
                )[]
            )
            packed_0.unsafe_offset(j)[] |= (elem & sign_mask) >> 15
            packed_1.unsafe_offset(j)[] |= (elem & em_mask) >> 5

        for j in range(num_lanes):
            var elem: UInt16 = map_to_fp16(
                e2m3_elems.unsafe_offset(
                    MXFP6_NUM_ELEMENTS_PER_PACK * i + num_lanes * 5 + j
                )[]
            )
            packed_2.unsafe_offset(j)[] |= ((elem & sign_mask) >> 3) | (
                (elem & em_mask) >> 5
            )

        for j in range(num_lanes):
            var elem: UInt16 = map_to_fp16(
                e2m3_elems.unsafe_offset(
                    MXFP6_NUM_ELEMENTS_PER_PACK * i + num_lanes * 6 + j
                )[]
            )
            packed_2.unsafe_offset(j)[] |= ((elem & sign_mask) >> 14) | (
                (elem & e_mask) << 3
            )
            packed_0.unsafe_offset(j)[] |= (elem & m_mask) << 5

        for j in range(num_lanes):
            var elem: UInt16 = map_to_fp16(
                e2m3_elems.unsafe_offset(
                    MXFP6_NUM_ELEMENTS_PER_PACK * i + num_lanes * 7 + j
                )[]
            )
            packed_2.unsafe_offset(j)[] |= (elem & sign_mask) >> 15
            packed_1.unsafe_offset(j)[] |= ((elem & e_mask) >> 10) | (
                (elem & m_mask) << 5
            )


# ===-----------------------------------------------------------------------===#
# Functions for performing entire compression process (targeted for CPU)
# ===-----------------------------------------------------------------------===#


def get_num_scales_per_k_d32[](N: Int, K: Int) -> Int:
    """Given the N and K dimension of a flat [B, N, K] weights tensor,
    calculate the number of MX block scales per K dimension (after D32 weights
    conversion) needed for MXFP6 compression.

    Args:
        N: N dimension of associated flat tensor.
        K: K dimension of associated flat tensor.

    Returns:
        Number of MX block scales per K dimension of associated D32 weights
        tensor.
    """
    return min(N, 32) * ceildiv(K, MXFP6_BLOCK_SIZE)


def get_compressed_k_d32_size(N: Int, K: Int) -> Int:
    """Given the N and K dimension of a flat [B, N, K] weights tensor,
    calculate the size of the K dimension after D32 weights conversion and
    MXFP6 compression.

    Every chunk (128 scale bytes + `MXFP6_NUM_ELEMENT_BYTES_PER_CHUNK` packed
    code bytes) occupies a UNIFORM `MXFP6_NUM_BYTES_PER_CHUNK` (3200) bytes,
    including a ragged last chunk (`num_scales_per_k_d32` not a multiple of
    128, e.g. any K not a multiple of 128) -- `compress_slice` pads that
    chunk's unused code tail rather than shortening it, so every fiber has a
    UNIFORM stride. This must stay in lockstep with `_dma_b`'s
    `b_mxfp6_fixed_grid` branch (`matmul_universal_impl.mojo`), which derives
    the same per-fiber stride independently via `chunks_per_tile *
    MXFP6_NUM_BYTES_PER_CHUNK`, and with the real checkpoint converter
    (`max/tests/data/gemma4/convert_fp16_to_crouton_to_mxfp6.py`'s
    `get_compressed_k_d32_size`, which already uses this uniform formula).

    Args:
        N: N dimension of associated flat tensor.
        K: K dimension of associated flat tensor.

    Returns:
        Size of MXFP6 compressed K dimension in bytes.
    """
    var num_scales_per_k_d32 = get_num_scales_per_k_d32(N, K)
    var num_chunks = ceildiv(num_scales_per_k_d32, MXFP6_NUM_SCALES_PER_CHUNK)
    return num_chunks * MXFP6_NUM_BYTES_PER_CHUNK


def get_compressed_tensor_size(B: Int, N: Int, K: Int) -> Int:
    """Given the dims of a flat [B, N, K] weights tensor, calculate the size of
    the tensor after MXFP6 compression.

    Args:
        B: Batch dimension of associated tensor.
        N: N dimension of associated flat tensor.
        K: K dimension of associated flat tensor.

    Returns:
        Size of MXFP6 compressed tensor in bytes.
    """
    var N_D32 = align_up(N, 32) / 32
    var compressed_k_d32_size = get_compressed_k_d32_size(N, K)
    return B * N_D32 * compressed_k_d32_size


def compress_slice[
    dst_origin: MutOrigin,
    src_origin: MutOrigin,
    //,
    K_D32: Int,
    num_scales_per_k_d32: Int,
](
    dst_mxfp6: Pointer[UInt8, dst_origin],
    src_fp16: Pointer[Float16, src_origin],
):
    """Compresses a K fiber (`src_fp16`) of B, N, K D32 weights tensor.

    Constraints:
        The FP16 tensor must be in the crouton weights layout.

    Parameters:
        K_D32: K dimension of larger [B, N, K] D32 weights tensor.
        num_scales_per_k_d32: Number of scales per N dimension of the D32 weights tensor.

    Args:
        dst_mxfp6: Output compressed MXFP6 data.
        src_fp16: K fiber in D32 weights layout.
    """
    comptime num_packed_bytes = ceildiv(K_D32 * 6, 8)
    comptime num_chunks = ceildiv(
        num_scales_per_k_d32, MXFP6_NUM_SCALES_PER_CHUNK
    )

    # Get scales
    var scales = List(length=num_scales_per_k_d32, fill=Float8_e8m0fnu(0))
    find_interleaved_scales[K_D32, num_scales_per_k_d32](
        src_fp16, scales.unsafe_ptr()
    )

    # Convert scaled FP16 to E2M3
    var unpacked_e2m3_elems = List[UInt8](length=K_D32, fill=0)
    process_elements[K_D32](
        src_fp16, scales.unsafe_ptr(), unpacked_e2m3_elems.unsafe_ptr()
    )

    # Pack E2M3 values
    var packed_e2m3_elems = List[UInt8](length=num_packed_bytes, fill=0)
    pack_mxfp6_elements[K_D32](
        unpacked_e2m3_elems.unsafe_ptr(), packed_e2m3_elems.unsafe_ptr()
    )

    # Write scales and packed values to compressed tensor
    var dst_idx = 0
    for c in range(num_chunks):
        # Write scales (always 128 at a time, padded with a decodable filler
        # byte if needed -- see `MXFP6_CHUNK_FILLER_SCALE_BYTE`; a literal 0
        # decodes to an exponent far outside the folded decode's valid range
        # and trips `decompress_mxfp6_chunk_to_fp16_kernel`'s debug_assert on
        # any tensor whose `num_scales_per_k_d32` isn't a multiple of 128).
        for s in range(MXFP6_NUM_SCALES_PER_CHUNK):
            var scale_idx = c * MXFP6_NUM_SCALES_PER_CHUNK + s
            dst_mxfp6.unsafe_offset(dst_idx)[] = (
                bitcast[.uint8](scales[scale_idx]) if scale_idx
                < num_scales_per_k_d32 else MXFP6_CHUNK_FILLER_SCALE_BYTE
            )
            dst_idx += 1

        # Write values: always the full MXFP6_NUM_ELEMENT_BYTES_PER_CHUNK
        # bytes (padded with a harmless 0 filler past `num_packed_bytes`, on
        # a ragged last chunk), NOT `min(..., num_remaining_elems)` -- a
        # shorter code region on the last chunk would make the per-chunk
        # stride non-uniform, breaking every consumer that addresses chunks
        # (and fibers) via a fixed `MXFP6_NUM_BYTES_PER_CHUNK`-multiple
        # stride (`get_compressed_k_d32_size`, `_dma_b`'s b_mxfp6_fixed_grid
        # branch). The packed-code region is never range-validated on
        # decode (unlike the scale region), so a plain 0 filler is fine here.
        for e in range(MXFP6_NUM_ELEMENT_BYTES_PER_CHUNK):
            var elem_idx = c * MXFP6_NUM_ELEMENT_BYTES_PER_CHUNK + e
            dst_mxfp6.unsafe_offset(dst_idx)[] = (
                packed_e2m3_elems[elem_idx] if elem_idx
                < num_packed_bytes else 0
            )
            dst_idx += 1


def compress_fp16_d32_weights_tensor_to_mxfp6[
    dst_origin: MutOrigin,
    src_origin: MutOrigin,
    //,
    B: Int,
    N_D32: Int,
    K_D32: Int,
    num_scales_per_k_d32: Int,
](
    dst_mxfp6: Pointer[UInt8, dst_origin],
    src_fp16: Pointer[Float16, src_origin],
):
    """Compresses an FP16 tensor to MXFP6.

    Constraints:
        The FP16 tensor must be in the D32 weights layout.

    Parameters:
        B: Batch dimension.
        N_D32: N (D32 weights) dimension.
        K_D32: K (D32 weights) dimension.
        num_scales_per_k_d32: Number of scales per N dimension of the D32 weights tensor.

    Args:
        dst_mxfp6: Output tensor of compressed MXFP6 data.
        src_fp16: Input FP16 tensor in crouton weights layout to be compressed.
    """
    # Per-slice stride: must match `compress_slice`'s actual (now uniform,
    # `MXFP6_NUM_BYTES_PER_CHUNK`-per-chunk) byte count exactly -- see
    # `get_compressed_k_d32_size`'s docstring.
    comptime K_compressed = ceildiv(
        num_scales_per_k_d32, MXFP6_NUM_SCALES_PER_CHUNK
    ) * MXFP6_NUM_BYTES_PER_CHUNK

    for b in range(B):
        for n in range(N_D32):
            var dst_offset = b * N_D32 * K_compressed + n * K_compressed
            var src_offset = b * N_D32 * K_D32 + n * K_D32
            compress_slice[K_D32, num_scales_per_k_d32](
                dst_mxfp6.unsafe_offset(dst_offset),
                src_fp16.unsafe_offset(src_offset),
            )


# ===-----------------------------------------------------------------------===#
# Functions for performing decompression process (targeted for AIC)
# ===-----------------------------------------------------------------------===#


comptime HVX_FP16_VECTOR_LEN = HVX_VECTOR_SIZE / size_of[DType.float16]()

# The unit of the MXFP6 packing layout here is a "pack" of 512 values (6 bytes each) packed in 3 HVX vectors (128 bytes each)
comptime NUM_INPUT_HVX_VECS_PER_PACK = 3
# Each FP16 output HVX vector has 64 lanes. 512 values / 64 lanes = 8 vecs
comptime NUM_OUTPUT_HVX_VECS_PER_PACK = 8
# The optimized swizzle pattern for the 128 scales per chunk is across 4 HVX vectors
# The unit of decompression is a "chunk" which is defined by the number of scales per HVX vector load (128) times the number of elements per scale (32)
comptime NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK = 4
# Each swizzled scale vector corresponds to 2 "packs"
comptime NUM_PACKS_PER_SWIZZLED_HVX_VEC = 2

# `unpack_vecs` leaves each E2M3 code in the low bits of the FP16 exponent
# field, i.e. holding 2**-MXFP6_GRID_EXPONENT times the grid value it stands
# for. Decode restores that factor through the block scale rather than as a
# separate per-vector multiply, which is exact (both are powers of two) and
# costs nothing: it is one added constant in a once-per-chunk conversion
# instead of one multiply per output vector.
comptime MXFP6_GRID_EXPONENT = 14

# Widest E8M0 exponent byte the folded conversion below represents: an FP16
# exponent field of 30 (2**15). A chunk holding a wider byte takes the slower
# path `wide_chunk_scales` sets up.
comptime MXFP6_MAX_FOLDED_SCALE_BYTE = 128
# Widest E8M0 byte the decode handles: 7.5 * 2**(140 - 127) is the largest
# decoded value that fits in FP16.
comptime MXFP6_MAX_SCALE_BYTE = 140
# Narrowest one, an FP16 exponent field of 0 handled by the subnormal path.
comptime MXFP6_MIN_FOLDED_SCALE_BYTE = 98

# Filler E8M0 byte `compress_slice` writes for the out-of-range scale slots
# of a chunk whose `num_scales_per_k_d32` isn't a multiple of 128 (a ragged
# last chunk -- e.g. any K not a multiple of 128, such as Gemma4 MoE's
# down-projection K=704). Must itself decode within
# [MXFP6_MIN_FOLDED_SCALE_BYTE, MXFP6_MAX_FOLDED_SCALE_BYTE]: the folded
# decode (`decompress_mxfp6_chunk_to_fp16_kernel`) validates ALL 128 scale
# lanes of a chunk unconditionally via one SIMD-wide load, even the padding
# lanes of a partial chunk that a correct caller never reads the decoded
# VALUE of. 127 decodes to 2**0 == 1.0 (harmless, never read for real data).
comptime MXFP6_CHUNK_FILLER_SCALE_BYTE: UInt8 = 127


@inline(.always)
def e8m0_to_fp16_by_hand[
    extra_exponent: Int = 0
](vals: SIMD[.uint8, HVX_VECTOR_SIZE]) -> SIMD[.float16, HVX_VECTOR_SIZE]:
    """Converts E8M0 scale bytes to FP16, times `2 ** extra_exponent`.

    Parameters:
        extra_exponent: Power of two folded into the result. Shifts the
            representable range of `vals` down by the same amount.

    Args:
        vals: E8M0 scale bytes.

    Returns:
        The scales as FP16.
    """
    var biased: SIMD[.uint8, HVX_VECTOR_SIZE] = (
        vals
        - SIMD[.uint8, HVX_VECTOR_SIZE](127)
        + SIMD[.uint8, HVX_VECTOR_SIZE](
            FPUtils[.float16].exponent_bias() + extra_exponent
        )
    )
    var unpacked = SIMD[.int16, HVX_VECTOR_SIZE](biased)
    var rs: SIMD[.int16, HVX_VECTOR_SIZE] = 1 - unpacked
    var gtz: SIMD[.bool, HVX_VECTOR_SIZE] = rs.gt(0)
    var norms = bitcast[.float16](unpacked << 10)
    var denorms = bitcast[.float16]((1 << 10) >> rs)
    var fp16: SIMD[.float16, HVX_VECTOR_SIZE] = gtz.select(denorms, norms)
    return fp16


@inline(.always)
def unpack_vecs(
    src: StaticTuple[
        SIMD[.uint16, HVX_FP16_VECTOR_LEN], NUM_INPUT_HVX_VECS_PER_PACK
    ]
) -> StaticTuple[
    SIMD[.float16, HVX_FP16_VECTOR_LEN], NUM_OUTPUT_HVX_VECS_PER_PACK
]:
    var res = StaticTuple[
        SIMD[.uint16, HVX_FP16_VECTOR_LEN], NUM_OUTPUT_HVX_VECS_PER_PACK
    ]()
    var inplace_mask: SIMD[.uint16, HVX_FP16_VECTOR_LEN] = SIMD[
        DType.uint16, HVX_FP16_VECTOR_LEN
    ](0b1 << 15 | 0b11111 << 7)
    res[0] = src[0] & inplace_mask
    res[1] = src[1] & inplace_mask
    res[2] = src[2] & inplace_mask

    var left_shift_full_mask = SIMD[.uint16, HVX_FP16_VECTOR_LEN](0b11111 << 2)
    var q5_sign_mask = SIMD[.uint16, HVX_FP16_VECTOR_LEN](0b1 << 12)
    res[3] = ((src[0] << 14) & inplace_mask) + (
        (src[0] & left_shift_full_mask) << 5
    )
    res[4] = (src[0] << 15) + ((src[1] & left_shift_full_mask) << 5)
    res[5] = ((src[2] & q5_sign_mask) << 3) + (
        (src[2] & left_shift_full_mask) << 5
    )

    var right_shift_hi_2_mask = SIMD[.uint16, HVX_FP16_VECTOR_LEN](0b11 << 13)
    var right_shift_low_3_mask = SIMD[.uint16, HVX_FP16_VECTOR_LEN](0b111 << 12)
    res[6] = (
        ((src[2] << 14) & inplace_mask)
        + ((src[2] & right_shift_hi_2_mask) >> 3)
    ) + ((src[0] & right_shift_low_3_mask) >> 5)

    var left_shift_hi_2_mask = SIMD[.uint16, HVX_FP16_VECTOR_LEN](0b11)
    res[7] = ((src[2] << 15) + ((src[1] & left_shift_hi_2_mask) << 10)) + (
        (src[1] & right_shift_low_3_mask) >> 5
    )

    return StaticTuple[
        SIMD[.float16, HVX_FP16_VECTOR_LEN], NUM_OUTPUT_HVX_VECS_PER_PACK
    ](
        bitcast[.float16, HVX_FP16_VECTOR_LEN](res[0]),
        bitcast[.float16, HVX_FP16_VECTOR_LEN](res[1]),
        bitcast[.float16, HVX_FP16_VECTOR_LEN](res[2]),
        bitcast[.float16, HVX_FP16_VECTOR_LEN](res[3]),
        bitcast[.float16, HVX_FP16_VECTOR_LEN](res[4]),
        bitcast[.float16, HVX_FP16_VECTOR_LEN](res[5]),
        bitcast[.float16, HVX_FP16_VECTOR_LEN](res[6]),
        bitcast[.float16, HVX_FP16_VECTOR_LEN](res[7]),
    )


# We have:
# 0,1,2,3,...,63 fp16 lanes
# Create:
# 0,0,1,1,2,2,3,3,...,31,31 and 32,32,33,33,...,63,63
#
# Each output vector is a permutation of one half of the input, so it is
# built as a same-width shuffle of that half. Reaching the same result by
# doubling the width (interleaving a half with itself and splitting the
# 128-lane result) does not lower to a single vector permute here.
comptime _SWIZZLE_LANES = 64


def _scale_dup_mask(offset: Int) -> Array[SIMDLength, _SWIZZLE_LANES]:
    var m = Array[SIMDLength, _SWIZZLE_LANES](fill=0)
    for j in range(_SWIZZLE_LANES):
        m[j] = offset + j // 2
    return m^


comptime _SCALE_DUP_MASK_LO = _scale_dup_mask(0)
comptime _SCALE_DUP_MASK_HI = _scale_dup_mask(_SWIZZLE_LANES // 2)


@inline(.always)
def swizzle_fp16_scales(
    scales: SIMD[.float16, HVX_VECTOR_SIZE]
) -> StaticTuple[
    SIMD[.float16, HVX_FP16_VECTOR_LEN],
    NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK,
]:
    comptime assert _SWIZZLE_LANES == HVX_FP16_VECTOR_LEN
    var split = scales.split()
    var lo = rebind[SIMD[.float16, _SWIZZLE_LANES]](split[0])
    var hi = rebind[SIMD[.float16, _SWIZZLE_LANES]](split[1])
    return StaticTuple[
        SIMD[.float16, HVX_FP16_VECTOR_LEN],
        NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK,
    ](
        rebind[SIMD[.float16, HVX_FP16_VECTOR_LEN]](
            lo.shuffle[_SCALE_DUP_MASK_LO]()
        ),
        rebind[SIMD[.float16, HVX_FP16_VECTOR_LEN]](
            lo.shuffle[_SCALE_DUP_MASK_HI]()
        ),
        rebind[SIMD[.float16, HVX_FP16_VECTOR_LEN]](
            hi.shuffle[_SCALE_DUP_MASK_LO]()
        ),
        rebind[SIMD[.float16, HVX_FP16_VECTOR_LEN]](
            hi.shuffle[_SCALE_DUP_MASK_HI]()
        ),
    )


comptime SwizzledScales = StaticTuple[
    SIMD[.float16, HVX_FP16_VECTOR_LEN], NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK
]


@inline(.always)
def has_wide_scales(scale_bytes: SIMD[.uint8, HVX_VECTOR_SIZE]) -> Bool:
    """Returns whether a chunk's scale bytes need `wide_chunk_scales`."""
    return Bool(scale_bytes.reduce_max() > MXFP6_MAX_FOLDED_SCALE_BYTE)


@inline(.always)
def wide_chunk_scales(
    scale_bytes: SIMD[.uint8, HVX_VECTOR_SIZE],
) -> Tuple[SwizzledScales, SwizzledScales]:
    """Splits a chunk's scales into a folded part and a residual.

    The folded part caps each byte at `MXFP6_MAX_FOLDED_SCALE_BYTE`; the
    residual is `2 ** max(byte - 128, 0)`. Both are powers of two, so applying
    them one after the other is exact.

    Args:
        scale_bytes: The chunk's E8M0 scale bytes.

    Returns:
        The swizzled folded scales and the swizzled residuals.
    """
    var cap = SIMD[.uint8, HVX_VECTOR_SIZE](MXFP6_MAX_FOLDED_SCALE_BYTE)
    var folded = swizzle_fp16_scales(
        e8m0_to_fp16_by_hand[MXFP6_GRID_EXPONENT](min(scale_bytes, cap))
    )
    # The decode maps byte `b` to `2 ** (b - 127)`, so `b - 1` gives the
    # residual `2 ** (b - 128)`.
    var residual = swizzle_fp16_scales(
        e8m0_to_fp16_by_hand(max(scale_bytes, cap) - 1)
    )
    return (folded, residual)


@inline(.always)
def mx_block_scales_f32[
    grid_exponent: Int
](scale_bytes: SIMD[.uint8, HVX_VECTOR_SIZE]) -> StaticTuple[
    SIMD[.float32, 64], NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK
]:
    """Block scales `2 ** (byte - 127 + grid_exponent)` of one chunk as fp32,
    one `[row 0..31, row 0..31]` vector per K group, in the multiply-accumulate
    result pair's lane order; exact for bytes whose sum is in `[1, 254]`."""
    var field = scale_bytes + SIMD[.uint8, HVX_VECTOR_SIZE](grid_exponent)
    var bits = bitcast[.float32, HVX_VECTOR_SIZE](field.cast[.uint32]() << 23)
    comptime W = HVX_VECTOR_SIZE // 4
    var s0 = bits.slice[W, offset=0 * W]()
    var s1 = bits.slice[W, offset=1 * W]()
    var s2 = bits.slice[W, offset=2 * W]()
    var s3 = bits.slice[W, offset=3 * W]()
    # `join` returns a symbolic `W + W` width; rebind pins it to 64.
    return StaticTuple[
        SIMD[.float32, 64], NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK
    ](
        rebind[SIMD[.float32, 64]](s0.join(s0)),
        rebind[SIMD[.float32, 64]](s1.join(s1)),
        rebind[SIMD[.float32, 64]](s2.join(s2)),
        rebind[SIMD[.float32, 64]](s3.join(s3)),
    )


@inline(.always)
def decompress_chunk[
    partial_chunk: Bool = False,
    num_elems: Int = MXFP6_NUM_ELEMENTS_PER_CHUNK,
    wide: Bool = False,
](
    dst: MutPointer[Float16, _],
    src: ImmPointer[UInt8, _],
    scales: SwizzledScales,
    residual: SwizzledScales,
):
    """Decodes one chunk with its swizzled scales.

    `residual` is read only when `wide` (see `wide_chunk_scales`).
    """
    var src_fp16_idx = HVX_FP16_VECTOR_LEN
    var dst_idx = 0
    comptime for i in range(NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK):
        comptime for j in range(NUM_PACKS_PER_SWIZZLED_HVX_VEC):
            comptime if partial_chunk:
                comptime num_packs_to_process = num_elems / MXFP6_NUM_ELEMENTS_PER_PACK
                var num_packs_processed = i * NUM_PACKS_PER_SWIZZLED_HVX_VEC + j
                if num_packs_processed >= num_packs_to_process:
                    break

            var src_vecs = StaticTuple[
                SIMD[.uint16, HVX_FP16_VECTOR_LEN],
                NUM_INPUT_HVX_VECS_PER_PACK,
            ](
                src.unsafe_bitcast[UInt16]().unsafe_load[
                    width=HVX_FP16_VECTOR_LEN
                ](src_fp16_idx + HVX_FP16_VECTOR_LEN * 0),
                src.unsafe_bitcast[UInt16]().unsafe_load[
                    width=HVX_FP16_VECTOR_LEN
                ](src_fp16_idx + HVX_FP16_VECTOR_LEN * 1),
                src.unsafe_bitcast[UInt16]().unsafe_load[
                    width=HVX_FP16_VECTOR_LEN
                ](src_fp16_idx + HVX_FP16_VECTOR_LEN * 2),
            )

            src_fp16_idx += 3 * HVX_FP16_VECTOR_LEN

            var unpacked_fp16: StaticTuple[
                SIMD[.float16, HVX_FP16_VECTOR_LEN], 8
            ] = unpack_vecs(src_vecs)

            comptime for k in range(NUM_OUTPUT_HVX_VECS_PER_PACK):
                # `scales` carries 2**MXFP6_GRID_EXPONENT.
                var result: SIMD[.float16, HVX_FP16_VECTOR_LEN] = (
                    unpacked_fp16[k] * scales[i]
                )
                comptime if wide:
                    result = result * residual[i]

                dst.unsafe_store[width=HVX_FP16_VECTOR_LEN](dst_idx, result)
                dst_idx += HVX_FP16_VECTOR_LEN


@inline(.always)
def decompress_mxfp6_chunk_to_fp16_kernel[
    partial_chunk: Bool = False, num_elems: Int = MXFP6_NUM_ELEMENTS_PER_CHUNK
](dst: MutPointer[Float16, _], src: ImmPointer[UInt8, _],):
    """Decompresses a single "chunk" of compressed MXFP6 data.

    Parameters:
        partial_chunk: Whether this is a partial chunk or full chunk.
        num_elems: Only read if `partial_chunk` is True. Number of elements in the chunk. Constraints: Must be a multiple of 512 (pack size).

    Args:
        dst: Output. Chunk of FP16 tensor in D32 weights layout.
        src: Input pointer to compressed MXFP6 data.

    Constraints:
        Every block scale byte must lie in
        `[MXFP6_MIN_FOLDED_SCALE_BYTE, MXFP6_MAX_SCALE_BYTE]`. A chunk with a
        byte above `MXFP6_MAX_FOLDED_SCALE_BYTE` costs one more multiply per
        decoded vector.
    """
    # # Ideally we could just use Mojo's stdlib to cast from E8M0 to FP16. But it's slightly faster to use the hand-written version.
    # var scales = swizzle_fp16_scales(
    #     SIMD[DType.float16, HVX_VECTOR_SIZE](
    #         src.unsafe_bitcast[Float8_e8m0fnu]().load[width=HVX_VECTOR_SIZE]()
    #     )
    # )
    var scale_bytes = src.unsafe_load[width=HVX_VECTOR_SIZE]()
    debug_assert(
        Bool(scale_bytes.reduce_min() >= MXFP6_MIN_FOLDED_SCALE_BYTE)
        and Bool(scale_bytes.reduce_max() <= MXFP6_MAX_SCALE_BYTE),
        "MXFP6 block scale outside the range the decode covers",
    )
    if has_wide_scales(scale_bytes):
        var (folded, residual) = wide_chunk_scales(scale_bytes)
        decompress_chunk[partial_chunk, num_elems, wide=True](
            dst, src, folded, residual
        )
        return
    var scales = swizzle_fp16_scales(
        e8m0_to_fp16_by_hand[MXFP6_GRID_EXPONENT](scale_bytes)
    )
    decompress_chunk[partial_chunk, num_elems](dst, src, scales, scales)


@inline(.always)
def decompress_tensor_mxfp6_to_fp16_multi_thread_kernel[
    B: Int, N: Int, K: Int, num_threads: Int
](dst: Pointer[Float16, MutAnyOrigin], src: Pointer[UInt8, MutAnyOrigin],):
    """Decompresses a tensor of compressed MXFP6 data.

    For testing and illustration purposes.

    Parameters:
        B: Batch dimension of tensor.
        N: N dimension of associated flat weights tensor.
        K: K dimension of associated flat weights tensor.
        num_threads: Number of threads the decompression is split across.

    Args:
        dst: Output. Decompressed FP16 tensor in D32 weights layout.
        src: Input pointer to compressed MXFP6 data.
    """
    var thread_id = 0
    comptime if _is_qaic():
        thread_id = npu_thread_idx()

    comptime K_D32 = align_up(K, 4) * 32
    comptime N_D32 = align_up(N, 32) / 32
    comptime num_full_chunks_per_n_d32 = K_D32 / MXFP6_NUM_ELEMENTS_PER_CHUNK
    comptime has_partial_chunks = K_D32 % MXFP6_NUM_ELEMENTS_PER_CHUNK != 0
    comptime compressed_k_d32_size = get_compressed_k_d32_size(N, K)

    for i in range(B * N_D32):
        for k in range(thread_id, num_full_chunks_per_n_d32, num_threads):
            decompress_mxfp6_chunk_to_fp16_kernel(
                dst.unsafe_offset(i * K_D32).unsafe_offset(
                    k * MXFP6_NUM_ELEMENTS_PER_CHUNK
                ),
                src.unsafe_offset(i * compressed_k_d32_size).unsafe_offset(
                    k * MXFP6_NUM_BYTES_PER_CHUNK
                ),
            )

        comptime if has_partial_chunks:
            if thread_id == 0:
                decompress_mxfp6_chunk_to_fp16_kernel[
                    True, K_D32 % MXFP6_NUM_ELEMENTS_PER_CHUNK
                ](
                    dst.unsafe_offset(i * K_D32).unsafe_offset(
                        num_full_chunks_per_n_d32 * MXFP6_NUM_ELEMENTS_PER_CHUNK
                    ),
                    src.unsafe_offset(i * compressed_k_d32_size).unsafe_offset(
                        num_full_chunks_per_n_d32 * MXFP6_NUM_BYTES_PER_CHUNK
                    ),
                )
