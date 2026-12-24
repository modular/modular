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

"""MXFP4 weight codec for QAIC targets: the MXFP6 chunk grid with the value
width narrowed to 4-bit E2M1 codes.

Mirrors `qaic/mxfp6.mojo`'s API shape (which see for the crouton/"D32
weights" layout the compression input must be in):

- Convert FP16 tensors in D32 weights layout to compressed MXFP4
  (`compress_fp16_d32_weights_tensor_to_mxfp4`). Targeted for CPU, like the
  MXFP6 packer.
- Decompress chunk-by-chunk on a single HVX thread
  (`decompress_mxfp4_chunk_to_fp16_kernel`), meant to be integrated into a
  fused decompress->matmul kernel. `decompress_tensor_mxfp4_to_fp16_multi_
  thread_kernel` decompresses a whole tensor, for testing.

## On-disk chunk layout (the contract the checkpoint converter implements)

The grid is the MXFP6 fixed grid verbatim -- one chunk covers 32 rows (N) of
one row-tile times 128 K values -- with only the value packing changed:

- Grid: a `[B, N, K]` fp16 weights tensor in crouton layout occupies
  `ceildiv(N, 32)` row-tiles x `ceildiv(K, 128)` chunks per tile, each fiber
  `ceildiv(K, 128) * MXFP4_NUM_BYTES_PER_CHUNK` bytes, uniform strides
  everywhere. Ragged tails pad, never shorten: the last chunk's unused
  scale slots hold the decodable filler byte 127 and its unused code bytes
  hold 0, exactly as `mxfp6.compress_slice` pads, so every chunk (and every
  fiber) is decodable at the fixed stride.

- Chunk (2176 bytes): `[0, 128)` holds 128 raw E8M0 scale bytes,
  `[128, 2176)` holds 2048 packed-value bytes (4096 E2M1 codes, two per
  byte).

- Scale byte `s` of a chunk belongs to row `s % 32` and K-group `s // 32`
  (the 32 consecutive K values `[32 * (s // 32), ... + 32)` of the chunk's
  128-K span) -- the scale index `row + 32 * k_group` of
  `mxfp6.find_interleaved_scales`, written out in that order.

- Values keep the crouton order both device paths consume without a
  shuffle: chunk value index `v` is element `(row, k)` with
  `v = 64 * (k // 2) + 2 * row + (k % 2)`, `k` in `[0, 128)`, `row` in
  `[0, 32)` -- the lane mapping `gemv_mxfp6.mojo` documents. Value `v`'s
  E2M1 code lives in chunk byte `128 + v // 2`: the LOW nibble when `v` is
  even, the HIGH nibble when `v` is odd. The low nibble carries the even
  index because that is the nibble order this repo's other 4-bit format
  already packs (`msa_indexer_ops._nvfp4_pair`: "element 0 in the low
  nibble"), so a converter handles one convention for both formats, and
  because the even-index code stream is then a bare `& 0x0F` of the raw
  byte vector while the odd-index stream pays the single `>> 4`.

- E2M1 code (4 bits): sign (bit 3), exponent (bits 2..1, bias 1), mantissa
  (bit 0) -- values `+-{0, 0.5, 1, 1.5, 2, 3, 4, 6}`.

## Decode exactness

E2M1 x E8M0 is exact in fp16: every code value is fp16-exact and every
E8M0 scale is a power of two, so the decode is one fp16 multiply per
element. The vectorized decode reuses `mxfp6`'s folded-scale machinery
unchanged (`e8m0_to_fp16_by_hand`, `swizzle_fp16_scales`,
`has_wide_scales`, `wide_chunk_scales`): E2M1 codes embed in fp16 with the
same `2**-14` factor (`MXFP4_GRID_EXPONENT == MXFP6_GRID_EXPONENT`), and
E2M1's largest code magnitude (6.0) sits below E2M3's (7.5), so the mxfp6
scale-byte bounds are this decode's bounds too. The scalar reference
`e2m1_to_fp16` multiplies by `Float16(scale)`, which is exact only down to
`MIN_SCALE`'s byte (103); the folded vector decode covers the wider
`[98, 140]` folded range, but bytes below 103 cannot occur in packed data
(the packer's floor is `MIN_SCALE`).

The decode bounds the packer as well: `get_scale` maps a block whose
largest magnitude reaches `2**15` to scale byte 141, one above the decode's
140 ceiling, so the compression contract is `|v| < 2**15` per element.
That is five orders of magnitude above any real linear weight, and a
producer that would exceed it must refuse the block rather than emit an
undecodable byte -- this is inherited from `mxfp6.get_scale`, whose byte
computation has the identical one-past-the-bound cliff.
"""

from std.builtin.globals import global_constant
from std.collections import Array
from std.math import align_down, align_up, ceildiv, exp2, max, min
from std.memory import bitcast
from std.utils import StaticTuple
from std.utils.numerics import FPUtils

from qaic_max.backend import _is_qaic
from qaic_max.target import HVX_VECTOR_SIZE, npu_thread_idx

from .mxfp6 import (
    E8M0_EXPONENT_BIAS,
    FP16_MIN_VAL_AS_POW_2,
    HVX_FP16_VECTOR_LEN,
    MIN_SCALE,
    MXFP6_BLOCK_SIZE,
    MXFP6_CHUNK_FILLER_SCALE_BYTE,
    MXFP6_GRID_EXPONENT,
    MXFP6_MAX_SCALE_BYTE,
    MXFP6_MIN_FOLDED_SCALE_BYTE,
    MXFP6_NUM_SCALES_PER_CHUNK,
    NUM_INTERLEAVED_BLOCKS,
    NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK,
    SwizzledScales,
    e8m0_to_fp16_by_hand,
    get_num_scales_per_k_d32,
    has_wide_scales,
    swizzle_fp16_scales,
    wide_chunk_scales,
)

# Per the OCP MX specification
comptime MXFP4_BLOCK_SIZE = MXFP6_BLOCK_SIZE

# Number of E8M0 scales per chunk (128)
comptime MXFP4_NUM_SCALES_PER_CHUNK = MXFP6_NUM_SCALES_PER_CHUNK

# Number of values per chunk (4096)
comptime MXFP4_NUM_ELEMENTS_PER_CHUNK = (
    MXFP4_NUM_SCALES_PER_CHUNK * MXFP4_BLOCK_SIZE
)

# Size of a chunk including only the E2M1 codes, not the scales (2048)
comptime MXFP4_NUM_ELEMENT_BYTES_PER_CHUNK = MXFP4_NUM_ELEMENTS_PER_CHUNK * 4 / 8

# Size of a compressed MXFP4 chunk in bytes
# (2048 bytes of E2M1 codes + 128 bytes of scales = 2176 bytes)
comptime MXFP4_NUM_BYTES_PER_CHUNK = (
    MXFP4_NUM_ELEMENT_BYTES_PER_CHUNK + MXFP4_NUM_SCALES_PER_CHUNK
)

# Packed-value HVX vectors per chunk (16): 128 code bytes each.
comptime MXFP4_NUM_INPUT_HVX_VECS_PER_CHUNK = (
    MXFP4_NUM_ELEMENT_BYTES_PER_CHUNK / HVX_VECTOR_SIZE
)

# One packed-value HVX vector (128 bytes = 256 codes) decodes to 4 fp16
# output vectors.
comptime MXFP4_OUTPUT_VECS_PER_INPUT_VEC = (
    2 * HVX_VECTOR_SIZE / HVX_FP16_VECTOR_LEN
)

comptime MXFP4_INPUT_VECS_PER_SCALE_VEC = (
    MXFP4_NUM_INPUT_HVX_VECS_PER_CHUNK / NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK
)

# ===-----------------------------------------------------------------------===#
# Scalar functions for converting between FP16 & MXFP4
# ===-----------------------------------------------------------------------===#

comptime E2M1_EXPONENT_BIAS = 1
comptime E2M1_EXPONENT_WIDTH = 2
comptime E2M1_EXPONENT_MASK = ((1 << E2M1_EXPONENT_WIDTH) - 1)
comptime E2M1_MANTISSA_WIDTH = 1
comptime E2M1_MANTISSA_MASK = ((1 << E2M1_MANTISSA_WIDTH) - 1)

# Largest E2M1 magnitude is 6 = 2 * 3. `get_scale` keeps a block's largest
# element in [2, 4), so round-to-nearest-even's worst-case round-up (to
# exactly 4.0) is representable and no element ever saturates -- the same
# one-binade-below-max choice `mxfp6.get_scale` makes for E2M3's 7.5 max.
comptime E2M1_MAX_EXPONENT = 2


def get_scale(v: Float16) -> Float8_e8m0fnu:
    """Calculates the MX scale factor from FP16 value `v`.

    Args:
        v: The value to extract the scale from.

    Returns:
        The E8M0 scale factor.
    """
    if v == 0:
        return MIN_SCALE

    var exp_unbiased: Int = (
        FPUtils.get_exponent_biased(v) - FPUtils[.float16].exponent_bias()
    )

    var exp_adjusted: Int = max(
        exp_unbiased - E2M1_MAX_EXPONENT + 1, FP16_MIN_VAL_AS_POW_2
    )

    var exp_e8m0: Int = exp_adjusted + E8M0_EXPONENT_BIAS

    return bitcast[.float8_e8m0fnu](Int8(exp_e8m0))


def fp16_to_e2m1(v: Float16, scale: Float8_e8m0fnu) -> UInt8:
    """Converts an FP16 value with a scale factor to E2M1, round to nearest
    even.

    Args:
        v: Source FP16 value.
        scale: E8M0 scale factor.

    Returns:
        The E2M1 code in the low 4 bits: sign (bit 3), exponent (bits 2..1),
        mantissa (bit 0).
    """
    var scaled_v: Float32 = Float32(v) / Float32(scale)

    var s: Bool = FPUtils.get_sign(scaled_v)
    var e: Int = (
        FPUtils.get_exponent_biased(scaled_v)
        - FPUtils[.float32].exponent_bias()
        + E2M1_EXPONENT_BIAS
    )
    var m: Int = FPUtils.get_mantissa(scaled_v)

    # Add implicit 1 if the E2M1 value is subnormal
    if e <= 0:
        m |= 1 << FPUtils[.float32].mantissa_width()
        m >>= min(-e + 1, 31)
        e = 0

    # Round to nearest even on the mantissa bits we are going to truncate.
    # The bit above the round position is the kept mantissa bit, so the
    # `round_bits - 1` adjustment sends exact ties toward an even code.
    var round_bit: Int = (
        FPUtils[.float32].mantissa_width() - E2M1_MANTISSA_WIDTH - 1
    )
    var round_bits: Int = 1 << round_bit
    if (m & (1 << (round_bit + 1))) == 0:
        round_bits -= 1
    m += round_bits

    # Bump exponent if mantissa rounded up
    e += m >> FPUtils[.float32].mantissa_width()

    # Truncate mantissa low bits to fit the code
    m >>= FPUtils[.float32].mantissa_width() - E2M1_MANTISSA_WIDTH
    m &= E2M1_MANTISSA_MASK

    var max_exp: Int = (1 << E2M1_EXPONENT_WIDTH) - 1
    if e > max_exp:
        # Saturate to the max magnitude, 6.0
        e = E2M1_EXPONENT_MASK
        m = E2M1_MANTISSA_MASK

    var code: UInt8 = 0
    code |= UInt8(s) << (E2M1_EXPONENT_WIDTH + E2M1_MANTISSA_WIDTH)
    code |= UInt8(e) << E2M1_MANTISSA_WIDTH
    code |= UInt8(m)

    return code


def _e2m1_table() -> Array[Float16, 16]:
    """The 16 E2M1 code values: sign (bit 3) times `0.5 * m` for exponent 0,
    `2 ** (e - 1) * (1 + 0.5 * m)` otherwise."""
    var t = Array[Float16, 16](fill=Float16(0))
    for c in range(16):
        var e: Int = (c >> 1) & E2M1_EXPONENT_MASK
        var m: Int = c & E2M1_MANTISSA_MASK
        var mag: Float16 = Float16(0.5) * Float16(m) if e == 0 else exp2(
            Float16(e - E2M1_EXPONENT_BIAS)
        ) * (Float16(1) + Float16(0.5) * Float16(m))
        t[c] = -mag if c & 8 else mag
    return t^


comptime E2M1_LUT = _e2m1_table()


def e2m1_to_fp16(v: UInt8, scale: Float8_e8m0fnu) -> Float16:
    """Converts an E2M1 code with a scale factor to FP16.

    Args:
        v: Source E2M1 code, in the low 4 bits.
        scale: E8M0 scale factor.

    Returns:
        Float16 value of `v * scale`: one exact multiply of an LUT value by
        a power of two, exact for every scale byte at or above MIN_SCALE's
        (see the module docstring).
    """
    ref t = global_constant[E2M1_LUT]()
    return t[Int(v & 0xF)] * Float16(scale)


# ===-----------------------------------------------------------------------===#
# Functions for converting a D32 Weights K fiber of FP16 data to MXFP4
# ===-----------------------------------------------------------------------===#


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
    """Calculates the MX block scales of a crouton K fiber (the mxfp6
    namesake with this format's `get_scale`).

    Args:
        weights: K vector from a tensor in D32 weights layout.
        scales: Output pointer. MX block scales of `weights`. Must be
            allocated with `num_scales_per_k_d32` elements.
    """
    comptime assert (
        K_D32 % MXFP4_BLOCK_SIZE == 0
    ), "K_D32 must be a multiple of 32"

    for i in range(num_scales_per_k_d32):
        scales.unsafe_offset(i)[] = MIN_SCALE

    for k in range(0, K_D32 / MXFP4_BLOCK_SIZE, NUM_INTERLEAVED_BLOCKS):
        for n in range(MXFP4_BLOCK_SIZE):
            for k2 in range(NUM_INTERLEAVED_BLOCKS):
                var i: Int = (
                    k * MXFP4_BLOCK_SIZE + n * NUM_INTERLEAVED_BLOCKS + k2
                )
                if i >= K_D32:
                    break

                var weight: Float16 = weights.unsafe_offset(i)[]
                var scale: Float8_e8m0fnu = get_scale(weight)
                var scale_idx: Int = n + align_down(k, MXFP4_BLOCK_SIZE)
                if scale_idx > num_scales_per_k_d32:
                    continue

                # E8M0 has no ordered compare yet, so compare the raw bytes:
                # the exponent bits are the whole value.
                if bitcast[.uint8](scale) > bitcast[.uint8](
                    scales.unsafe_offset(scale_idx)[]
                ):
                    scales.unsafe_offset(scale_idx)[] = scale


def process_elements[
    fp16_weights_origin: MutOrigin,
    scales_origin: MutOrigin,
    e2m1_weights_origin: MutOrigin,
    //,
    K_D32: Int,
    /,
](
    fp16_weights: Pointer[Float16, fp16_weights_origin],
    scales: Pointer[Float8_e8m0fnu, scales_origin],
    e2m1_weights: Pointer[UInt8, e2m1_weights_origin],
):
    """Quantizes a crouton K fiber to E2M1 codes under its block scales.

    Args:
        fp16_weights: K vector from a tensor in D32 weights layout.
        scales: Scales from `find_interleaved_scales`.
        e2m1_weights: Output. One E2M1 code per element, in value order.
    """
    comptime assert (
        K_D32 % MXFP4_BLOCK_SIZE == 0
    ), "K_D32 must be a multiple of 32"

    for k in range(0, K_D32 / MXFP4_BLOCK_SIZE, NUM_INTERLEAVED_BLOCKS):
        for n in range(MXFP4_BLOCK_SIZE):
            for k2 in range(NUM_INTERLEAVED_BLOCKS):
                var weight_idx: Int = (
                    k * MXFP4_BLOCK_SIZE + n * NUM_INTERLEAVED_BLOCKS + k2
                )
                var fp16_weight: Float16 = fp16_weights.unsafe_offset(
                    weight_idx
                )[]

                var scale_idx: Int = n + align_down(k, MXFP4_BLOCK_SIZE)
                var scale: Float8_e8m0fnu = scales.unsafe_offset(scale_idx)[]

                e2m1_weights.unsafe_offset(weight_idx)[] = fp16_to_e2m1(
                    fp16_weight, scale
                )


def pack_mxfp4_elements[
    w_origin: MutOrigin, p_origin: MutOrigin, //, num_elems: Int, /
](
    e2m1_elems: Pointer[UInt8, w_origin],
    packed_e2m1_elems: Pointer[UInt8, p_origin],
):
    """Packs E2M1 codes two to a byte, in value order.

    Parameters:
        num_elems: Number of E2M1 codes to pack. Constraints: must be even
            (a whole fiber `K_D32` always is: 32 rows x an even K).

    Args:
        e2m1_elems: E2M1 codes to pack, one per element in value order.
        packed_e2m1_elems: Output. Must be allocated with `num_elems / 2`
            elements. Value `v`'s code lands in byte `v // 2`: low nibble
            for even `v`, high nibble for odd `v` (the module docstring's
            nibble contract).
    """
    comptime assert num_elems % 2 == 0, "num_elems must be even"

    for p in range(num_elems // 2):
        packed_e2m1_elems.unsafe_offset(p)[] = (
            (e2m1_elems.unsafe_offset(2 * p + 1)[] & 0xF) << 4
        ) | (e2m1_elems.unsafe_offset(2 * p)[] & 0xF)


# ===-----------------------------------------------------------------------===#
# Functions for performing entire compression process (targeted for CPU)
# ===-----------------------------------------------------------------------===#


def get_compressed_k_d32_size(N: Int, K: Int) -> Int:
    """Given the N and K dimension of a flat [B, N, K] weights tensor,
    calculate the size of the K dimension after D32 weights conversion and
    MXFP4 compression.

    Every chunk (128 scale bytes + `MXFP4_NUM_ELEMENT_BYTES_PER_CHUNK` code
    bytes) occupies a UNIFORM `MXFP4_NUM_BYTES_PER_CHUNK` bytes, including a
    ragged last chunk -- `compress_slice` pads rather than shortens, the same
    uniform-stride contract as `mxfp6.get_compressed_k_d32_size`.

    Args:
        N: N dimension of associated flat tensor.
        K: K dimension of associated flat tensor.

    Returns:
        Size of the MXFP4 compressed K dimension in bytes.
    """
    var num_scales_per_k_d32 = get_num_scales_per_k_d32(N, K)
    var num_chunks = ceildiv(num_scales_per_k_d32, MXFP4_NUM_SCALES_PER_CHUNK)
    return num_chunks * MXFP4_NUM_BYTES_PER_CHUNK


def get_compressed_tensor_size(B: Int, N: Int, K: Int) -> Int:
    """Given the dims of a flat [B, N, K] weights tensor, calculate the size
    of the tensor after MXFP4 compression.

    Args:
        B: Batch dimension of associated tensor.
        N: N dimension of associated flat tensor.
        K: K dimension of associated flat tensor.

    Returns:
        Size of the MXFP4 compressed tensor in bytes.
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
    dst_mxfp4: Pointer[UInt8, dst_origin],
    src_fp16: Pointer[Float16, src_origin],
):
    """Compresses a K fiber (`src_fp16`) of a [B, N, K] D32 weights tensor.

    Parameters:
        K_D32: K dimension of the larger tensor.
        num_scales_per_k_d32: Number of scales per N dimension of the D32
            weights tensor.

    Args:
        dst_mxfp4: Output compressed MXFP4 data.
        src_fp16: K fiber in D32 weights layout.
    """
    comptime num_packed_bytes = K_D32 // 2
    comptime num_chunks = ceildiv(
        num_scales_per_k_d32, MXFP4_NUM_SCALES_PER_CHUNK
    )

    var scales = List(length=num_scales_per_k_d32, fill=Float8_e8m0fnu(0))
    find_interleaved_scales[K_D32, num_scales_per_k_d32](
        src_fp16, scales.unsafe_ptr()
    )

    var e2m1_elems = List[UInt8](length=K_D32, fill=0)
    process_elements[K_D32](
        src_fp16, scales.unsafe_ptr(), e2m1_elems.unsafe_ptr()
    )

    var packed_e2m1_elems = List[UInt8](length=num_packed_bytes, fill=0)
    pack_mxfp4_elements[K_D32](
        e2m1_elems.unsafe_ptr(), packed_e2m1_elems.unsafe_ptr()
    )

    # Scale slots past `num_scales_per_k_d32` (a ragged last chunk) take the
    # decodable filler byte, and the code region always runs the full chunk
    # width with 0 filler -- both for the same uniform-stride reasons as
    # `mxfp6.compress_slice` (see its comments).
    var dst_idx = 0
    for c in range(num_chunks):
        for s in range(MXFP4_NUM_SCALES_PER_CHUNK):
            var scale_idx = c * MXFP4_NUM_SCALES_PER_CHUNK + s
            dst_mxfp4.unsafe_offset(dst_idx)[] = (
                bitcast[.uint8](scales[scale_idx]) if scale_idx
                < num_scales_per_k_d32 else MXFP6_CHUNK_FILLER_SCALE_BYTE
            )
            dst_idx += 1

        for e in range(MXFP4_NUM_ELEMENT_BYTES_PER_CHUNK):
            var elem_idx = c * MXFP4_NUM_ELEMENT_BYTES_PER_CHUNK + e
            dst_mxfp4.unsafe_offset(dst_idx)[] = (
                packed_e2m1_elems[elem_idx] if elem_idx
                < num_packed_bytes else 0
            )
            dst_idx += 1


def compress_fp16_d32_weights_tensor_to_mxfp4[
    dst_origin: MutOrigin,
    src_origin: MutOrigin,
    //,
    B: Int,
    N_D32: Int,
    K_D32: Int,
    num_scales_per_k_d32: Int,
](
    dst_mxfp4: Pointer[UInt8, dst_origin],
    src_fp16: Pointer[Float16, src_origin],
):
    """Compresses an FP16 tensor to MXFP4.

    Constraints:
        The FP16 tensor must be in the D32 weights layout.

    Parameters:
        B: Batch dimension.
        N_D32: N (D32 weights) dimension.
        K_D32: K (D32 weights) dimension.
        num_scales_per_k_d32: Number of scales per N dimension of the D32
            weights tensor.

    Args:
        dst_mxfp4: Output tensor of compressed MXFP4 data.
        src_fp16: Input FP16 tensor in crouton weights layout to be
            compressed.
    """
    comptime K_compressed = ceildiv(
        num_scales_per_k_d32, MXFP4_NUM_SCALES_PER_CHUNK
    ) * MXFP4_NUM_BYTES_PER_CHUNK

    for b in range(B):
        for n in range(N_D32):
            var dst_offset = b * N_D32 * K_compressed + n * K_compressed
            var src_offset = b * N_D32 * K_D32 + n * K_D32
            compress_slice[K_D32, num_scales_per_k_d32](
                dst_mxfp4.unsafe_offset(dst_offset),
                src_fp16.unsafe_offset(src_offset),
            )


# ===-----------------------------------------------------------------------===#
# Functions for performing decompression process (targeted for AIC)
# ===-----------------------------------------------------------------------===#

# E2M1 embeds in fp16 with the same factor as E2M3: sign to bit 15,
# exponent to bits 11..10, mantissa to bit 9, so the embedded fp16 holds the
# code's value times 2**-MXFP4_GRID_EXPONENT and the folded E8M0 scale
# restores it exactly (see `mxfp6.MXFP6_GRID_EXPONENT`).
comptime MXFP4_GRID_EXPONENT = MXFP6_GRID_EXPONENT


@inline(.always)
def unpack_mxfp4_vecs[
    aligned: Bool = False
](
    src: Pointer[UInt8, MutAnyOrigin],
) -> StaticTuple[
    SIMD[.float16, HVX_FP16_VECTOR_LEN], MXFP4_OUTPUT_VECS_PER_INPUT_VEC
]:
    """Decodes 128 packed bytes (256 values) into 4 fp16 vectors of 64 values in
    value order, scaled by `2**-MXFP4_GRID_EXPONENT`. `aligned`: `src` is
    128-byte aligned (one vector load)."""
    var pk: SIMD[.uint8, HVX_VECTOR_SIZE]
    comptime if aligned:
        pk = src.unsafe_load[width=HVX_VECTOR_SIZE, alignment=HVX_VECTOR_SIZE]()
    else:
        pk = src.unsafe_load[width=HVX_VECTOR_SIZE]()
    var p16 = bitcast[DType.uint16, HVX_FP16_VECTOR_LEN](pk)
    # Even-index codes are a bare mask of the raw bytes; one shift of the
    # 16-bit view lands each byte's high nibble in the low nibble of both
    # its 16-bit lanes, so `interleave` restores value order in one op.
    var lo = pk & SIMD[.uint8, HVX_VECTOR_SIZE](0x0F)
    var hi = bitcast[DType.uint8, HVX_VECTOR_SIZE](
        (p16 >> 4) & SIMD[.uint16, HVX_FP16_VECTOR_LEN](0x0F0F)
    )
    var codes = lo.interleave(hi)
    var emb = codes.cast[DType.uint16]()
    var fp16 = bitcast[DType.float16, 2 * HVX_VECTOR_SIZE](
        ((emb & SIMD[DType.uint16, 2 * HVX_VECTOR_SIZE](8)) << 12)
        | ((emb & SIMD[DType.uint16, 2 * HVX_VECTOR_SIZE](7)) << 9)
    )
    return StaticTuple[
        SIMD[.float16, HVX_FP16_VECTOR_LEN], MXFP4_OUTPUT_VECS_PER_INPUT_VEC
    ](
        fp16.slice[HVX_FP16_VECTOR_LEN, offset=0](),
        fp16.slice[HVX_FP16_VECTOR_LEN, offset=HVX_FP16_VECTOR_LEN](),
        fp16.slice[HVX_FP16_VECTOR_LEN, offset=2 * HVX_FP16_VECTOR_LEN](),
        fp16.slice[HVX_FP16_VECTOR_LEN, offset=3 * HVX_FP16_VECTOR_LEN](),
    )


@inline(.always)
def decompress_chunk[
    partial_chunk: Bool = False,
    num_elems: Int = MXFP4_NUM_ELEMENTS_PER_CHUNK,
    wide: Bool = False,
](
    dst: Pointer[Float16, MutAnyOrigin],
    src: Pointer[UInt8, MutAnyOrigin],
    scales: SwizzledScales,
    residual: SwizzledScales,
):
    """Decodes one chunk with its swizzled scales, `mxfp6.decompress_chunk`'s
    counterpart at 4-bit width. `residual` is read only when `wide` (see
    `mxfp6.wide_chunk_scales`)."""
    var dst_idx = 0
    comptime for i in range(NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK):
        comptime for q in range(MXFP4_INPUT_VECS_PER_SCALE_VEC):
            comptime if partial_chunk:
                if dst_idx >= num_elems:
                    break

            var vecs = unpack_mxfp4_vecs(
                src.unsafe_offset(
                    MXFP4_NUM_SCALES_PER_CHUNK
                    + HVX_VECTOR_SIZE * (MXFP4_INPUT_VECS_PER_SCALE_VEC * i + q)
                )
            )

            comptime for t in range(MXFP4_OUTPUT_VECS_PER_INPUT_VEC):
                comptime if partial_chunk:
                    if dst_idx >= num_elems:
                        break

                var result: SIMD[.float16, HVX_FP16_VECTOR_LEN] = (
                    vecs[t] * scales[i]
                )
                comptime if wide:
                    result = result * residual[i]

                dst.unsafe_store[width=HVX_FP16_VECTOR_LEN](dst_idx, result)
                dst_idx += HVX_FP16_VECTOR_LEN


@inline(.always)
def decompress_mxfp4_chunk_to_fp16_kernel[
    partial_chunk: Bool = False, num_elems: Int = MXFP4_NUM_ELEMENTS_PER_CHUNK
](dst: Pointer[Float16, MutAnyOrigin], src: Pointer[UInt8, MutAnyOrigin],):
    """Decompresses a single "chunk" of compressed MXFP4 data.

    Parameters:
        partial_chunk: Whether this is a partial chunk or full chunk.
        num_elems: Only read if `partial_chunk` is True. Number of elements
            in the chunk. Constraints: multiple of 64.

    Args:
        dst: Output. Chunk of FP16 tensor in D32 weights layout.
        src: Input pointer to compressed MXFP4 data.

    Constraints:
        Every block scale byte must lie in
        `[MXFP6_MIN_FOLDED_SCALE_BYTE, MXFP6_MAX_SCALE_BYTE]`: E2M1's max
        code magnitude (6.0) is below E2M3's (7.5) at the same fold, so the
        mxfp6 bounds are this decode's bounds. A chunk with a byte above
        `MXFP6_MAX_FOLDED_SCALE_BYTE` costs one more multiply per decoded
        vector.
    """
    var scale_bytes = src.unsafe_load[width=HVX_VECTOR_SIZE]()
    debug_assert(
        Bool(scale_bytes.reduce_min() >= MXFP6_MIN_FOLDED_SCALE_BYTE)
        and Bool(scale_bytes.reduce_max() <= MXFP6_MAX_SCALE_BYTE),
        "MXFP4 block scale outside the range the decode covers",
    )
    if has_wide_scales(scale_bytes):
        var (folded, residual) = wide_chunk_scales(scale_bytes)
        decompress_chunk[partial_chunk, num_elems, wide=True](
            dst, src, folded, residual
        )
        return
    var scales = swizzle_fp16_scales(
        e8m0_to_fp16_by_hand[MXFP4_GRID_EXPONENT](scale_bytes)
    )
    decompress_chunk[partial_chunk, num_elems](dst, src, scales, scales)


def decompress_tensor_mxfp4_to_fp16_multi_thread_kernel[
    B: Int, N: Int, K: Int, num_threads: Int
](dst: Pointer[Float16, MutAnyOrigin], src: Pointer[UInt8, MutAnyOrigin],):
    """Decompresses a tensor of compressed MXFP4 data.

    For testing and illustration purposes, like its mxfp6 counterpart. Two
    device caveats that counterpart does not spell out: only the first
    `num_threads` threads of the launch block may reach the body (a wider
    block would run the vector decode on non-HVX threads), and the runtime
    chunk loop below drives heavily unrolled HVX code, so a production
    device caller inlining this shape needs the `llvm.hexagon_hvx`
    function metadata on the loop -- the fused paths call the chunk kernel
    directly instead.

    Parameters:
        B: Batch dimension of tensor.
        N: N dimension of associated flat weights tensor.
        K: K dimension of associated flat weights tensor.
        num_threads: Number of threads the decompression is split across.

    Args:
        dst: Output. Decompressed FP16 tensor in D32 weights layout.
        src: Input pointer to compressed MXFP4 data.
    """
    var thread_id = 0
    comptime if _is_qaic():
        thread_id = npu_thread_idx()

    if thread_id >= num_threads:
        return

    comptime K_D32 = align_up(K, 4) * 32
    comptime N_D32 = align_up(N, 32) / 32
    comptime num_full_chunks_per_n_d32 = K_D32 / MXFP4_NUM_ELEMENTS_PER_CHUNK
    comptime has_partial_chunks = K_D32 % MXFP4_NUM_ELEMENTS_PER_CHUNK != 0
    comptime compressed_k_d32_size = get_compressed_k_d32_size(N, K)

    for i in range(B * N_D32):
        for k in range(thread_id, num_full_chunks_per_n_d32, num_threads):
            decompress_mxfp4_chunk_to_fp16_kernel(
                dst.unsafe_offset(i * K_D32).unsafe_offset(
                    k * MXFP4_NUM_ELEMENTS_PER_CHUNK
                ),
                src.unsafe_offset(i * compressed_k_d32_size).unsafe_offset(
                    k * MXFP4_NUM_BYTES_PER_CHUNK
                ),
            )

        comptime if has_partial_chunks:
            if thread_id == 0:
                decompress_mxfp4_chunk_to_fp16_kernel[
                    True, K_D32 % MXFP4_NUM_ELEMENTS_PER_CHUNK
                ](
                    dst.unsafe_offset(i * K_D32).unsafe_offset(
                        num_full_chunks_per_n_d32 * MXFP4_NUM_ELEMENTS_PER_CHUNK
                    ),
                    src.unsafe_offset(i * compressed_k_d32_size).unsafe_offset(
                        num_full_chunks_per_n_d32 * MXFP4_NUM_BYTES_PER_CHUNK
                    ),
                )
