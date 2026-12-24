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

"""MXFP8 weight codec for QAIC targets: the MXFP6 chunk grid with the value
width widened to 8-bit E4M3 codes.

Mirrors `qaic/mxfp6.mojo`'s API shape (which see for the crouton/"D32
weights" layout the compression input must be in):

- Convert FP16 tensors in D32 weights layout to compressed MXFP8
  (`compress_fp16_d32_weights_tensor_to_mxfp8`). Targeted for CPU, like the
  MXFP6 packer.
- Decompress chunk-by-chunk on a single HVX thread
  (`decompress_mxfp8_chunk_to_fp16_kernel`), meant to be integrated into a
  fused decompress->matmul kernel. `decompress_tensor_mxfp8_to_fp16_multi_
  thread_kernel` decompresses a whole tensor, for testing.

## On-disk chunk layout (the contract the checkpoint converter implements)

The grid is the MXFP6 fixed grid verbatim -- one chunk covers 32 rows (N) of
one row-tile times 128 K values -- with only the value packing changed:

- Grid: a `[B, N, K]` fp16 weights tensor in crouton layout occupies
  `ceildiv(N, 32)` row-tiles x `ceildiv(K, 128)` chunks per tile, each fiber
  `ceildiv(K, 128) * MXFP8_NUM_BYTES_PER_CHUNK` bytes, uniform strides
  everywhere. Ragged tails pad, never shorten: the last chunk's unused
  scale slots hold the decodable filler byte 127 and its unused code bytes
  hold 0, exactly as `mxfp6.compress_slice` pads, so every chunk (and every
  fiber) is decodable at the fixed stride.

- Chunk (4224 bytes): `[0, 128)` holds 128 raw E8M0 scale bytes,
  `[128, 4224)` holds 4096 code bytes, one E4M3 code per value. There is no
  separate pack step: value `v`'s code IS chunk byte `128 + v`.

- Scale byte `s` of a chunk belongs to row `s % 32` and K-group `s // 32`
  (the 32 consecutive K values `[32 * (s // 32), ... + 32)` of the chunk's
  128-K span) -- the scale index `row + 32 * k_group` of
  `mxfp6.find_interleaved_scales`, written out in that order.

- Values keep the crouton order both device paths consume without a
  shuffle: chunk value index `v` is element `(row, k)` with
  `v = 64 * (k // 2) + 2 * row + (k % 2)`, `k` in `[0, 128)`, `row` in
  `[0, 32)` -- the lane mapping `gemv_mxfp6.mojo` documents.

- E4M3 code (8 bits, the OCP MX `float_e4m3` variant: sign bit 7, exponent
  bits 6..3 with bias 7, mantissa bits 2..0; no infinities; largest finite
  `+-448` = `0x7E`/`0xFE`; `0x7F`/`0xFF` are NaN). The quantizer never
  emits the NaN codes: round-to-nearest-even saturates at `+-448` and the
  scale derivation keeps every scaled element below 256, a full binade
  clear of them. The decode applies one uniform rebias to every byte, so
  `0x7F`/`0xFF` decode as `+-480` rather than NaN -- the same choice
  `mxfp6.e2m3_to_fp16` makes for E2M3's full code space, it keeps the
  vector decode free of a per-code special case, and no packed chunk from
  this packer ever contains the codes.

## Decode exactness

E4M3 x E8M0 is exact in fp16: every code value is fp16-exact and every
E8M0 scale is a power of two, so the decode is one fp16 multiply per
element. The vectorized decode rebases each code into fp16's exponent
field with a `2**-MXFP8_GRID_EXPONENT` factor (sign to bit 15, exponent to
bits 13..10, mantissa to bits 9..7) and multiplies by the folded scale
from `_e8m0_to_fp16_folded_mxfp8`. The `2**8` fold is shallower than
MXFP6/MXFP4's `2**14`, which buys the whole valid scale range in one
multiply: no `wide_chunk_scales` residual path is needed (and the mxfp6
one could not be reused as-is, since it hardcodes the `2**14` fold -- and
`mxfp6.e8m0_to_fp16_by_hand` itself is not reusable either, see the
helper's docstring).

The decode bounds the packer as well: `get_scale` maps a block whose
largest magnitude reaches `2**15` to scale byte 135, one above the decode's
134 ceiling (`MXFP8_MAX_SCALE_BYTE` -- byte 135 would land fp16's
exponent field at inf), so the compression contract is `|v| < 2**15` per
element. That is five orders of magnitude above any real linear weight,
and a producer that would exceed it must refuse the block rather than emit
a byte this decode turns into inf.
"""

from std.math import align_down, align_up, ceildiv, exp2, max, min
from std.memory import bitcast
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
    MXFP6_NUM_SCALES_PER_CHUNK,
    NUM_INTERLEAVED_BLOCKS,
    NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK,
    SwizzledScales,
    get_num_scales_per_k_d32,
    swizzle_fp16_scales,
)
from .utils import interleave_pair

# Per the OCP MX specification
comptime MXFP8_BLOCK_SIZE = MXFP6_BLOCK_SIZE

# Number of E8M0 scales per chunk (128)
comptime MXFP8_NUM_SCALES_PER_CHUNK = MXFP6_NUM_SCALES_PER_CHUNK

# Number of values per chunk (4096)
comptime MXFP8_NUM_ELEMENTS_PER_CHUNK = (
    MXFP8_NUM_SCALES_PER_CHUNK * MXFP8_BLOCK_SIZE
)

# Size of a chunk including only the E4M3 codes, not the scales (4096)
comptime MXFP8_NUM_ELEMENT_BYTES_PER_CHUNK = MXFP8_NUM_ELEMENTS_PER_CHUNK * 1

# Size of a compressed MXFP8 chunk in bytes
# (4096 bytes of E4M3 codes + 128 bytes of scales = 4224 bytes)
comptime MXFP8_NUM_BYTES_PER_CHUNK = (
    MXFP8_NUM_ELEMENT_BYTES_PER_CHUNK + MXFP8_NUM_SCALES_PER_CHUNK
)

# Code HVX vectors per chunk (32): 128 bytes each.
comptime MXFP8_NUM_INPUT_HVX_VECS_PER_CHUNK = (
    MXFP8_NUM_ELEMENT_BYTES_PER_CHUNK / HVX_VECTOR_SIZE
)

comptime MXFP8_INPUT_VECS_PER_SCALE_VEC = (
    MXFP8_NUM_INPUT_HVX_VECS_PER_CHUNK / NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK
)

# One code HVX vector (128 bytes = 128 codes) decodes to 2 fp16 vectors.
comptime MXFP8_OUTPUT_VECS_PER_INPUT_VEC = (
    HVX_VECTOR_SIZE / HVX_FP16_VECTOR_LEN
)

# ===-----------------------------------------------------------------------===#
# Scalar functions for converting between FP16 & MXFP8
# ===-----------------------------------------------------------------------===#

comptime E4M3_EXPONENT_BIAS = 7
comptime E4M3_EXPONENT_WIDTH = 4
comptime E4M3_EXPONENT_MASK = ((1 << E4M3_EXPONENT_WIDTH) - 1)
comptime E4M3_MANTISSA_WIDTH = 3
comptime E4M3_MANTISSA_MASK = ((1 << E4M3_MANTISSA_WIDTH) - 1)

# Largest E4M3 magnitude is 448. `get_scale` keeps a block's largest
# element in [128, 256), so round-to-nearest-even's worst-case round-up (to
# exactly 256.0 = code 0x78) is representable and no element ever
# saturates -- the same one-binade-below-max choice `mxfp6.get_scale` makes
# for E2M3's 7.5 max.
comptime E4M3_MAX_EXPONENT = 8

# Saturation target `e = 15, m = 6` (448). The all-ones top-exponent code,
# `e = 15, m = 7`, is E4M3's NaN slot.
comptime E4M3_MAX_FINITE_MANTISSA = 6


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
        exp_unbiased - E4M3_MAX_EXPONENT + 1, FP16_MIN_VAL_AS_POW_2
    )

    var exp_e8m0: Int = exp_adjusted + E8M0_EXPONENT_BIAS

    return bitcast[.float8_e8m0fnu](Int8(exp_e8m0))


def fp16_to_e4m3(v: Float16, scale: Float8_e8m0fnu) -> UInt8:
    """Converts an FP16 value with a scale factor to E4M3, round to nearest
    even.

    Args:
        v: Source FP16 value.
        scale: E8M0 scale factor.

    Returns:
        The E4M3 code: sign (bit 7), exponent (bits 6..3), mantissa (bits
        2..0). Saturation lands on `0x7E`/`0xFE` (`+-448`), never the NaN
        codes.
    """
    var scaled_v: Float32 = Float32(v) / Float32(scale)

    var s: Bool = FPUtils.get_sign(scaled_v)
    var e: Int = (
        FPUtils.get_exponent_biased(scaled_v)
        - FPUtils[.float32].exponent_bias()
        + E4M3_EXPONENT_BIAS
    )
    var m: Int = FPUtils.get_mantissa(scaled_v)

    # Add implicit 1 if the E4M3 value is subnormal
    if e <= 0:
        m |= 1 << FPUtils[.float32].mantissa_width()
        m >>= min(-e + 1, 31)
        e = 0

    # Round to nearest even on the mantissa bits we are going to truncate.
    # The bit above the round position is the kept mantissa's LSB, so the
    # `round_bits - 1` adjustment sends exact ties toward an even code.
    var round_bit: Int = (
        FPUtils[.float32].mantissa_width() - E4M3_MANTISSA_WIDTH - 1
    )
    var round_bits: Int = 1 << round_bit
    if (m & (1 << (round_bit + 1))) == 0:
        round_bits -= 1
    m += round_bits

    # Bump exponent if mantissa rounded up
    e += m >> FPUtils[.float32].mantissa_width()

    # Truncate mantissa low bits to fit the code
    m >>= FPUtils[.float32].mantissa_width() - E4M3_MANTISSA_WIDTH
    m &= E4M3_MANTISSA_MASK

    var max_exp: Int = (1 << E4M3_EXPONENT_WIDTH) - 1
    if e > max_exp:
        # Saturate to the max finite magnitude, 448: the all-ones code at
        # the top exponent is E4M3's NaN slot, not a value.
        e = E4M3_EXPONENT_MASK
        m = E4M3_MAX_FINITE_MANTISSA

    var code: UInt8 = 0
    code |= UInt8(s) << (E4M3_EXPONENT_WIDTH + E4M3_MANTISSA_WIDTH)
    code |= UInt8(e) << E4M3_MANTISSA_WIDTH
    code |= UInt8(m)

    return code


def e4m3_to_fp16(v: UInt8, scale: Float8_e8m0fnu) -> Float16:
    """Converts an E4M3 code with a scale factor to FP16.

    Every code decodes as its bit pattern's finite value (see the module
    docstring for the NaN-slot codes).

    Args:
        v: Source E4M3 code.
        scale: E8M0 scale factor.

    Returns:
        Float16 value of `v * scale`.
    """
    var s: Float16 = Float16(v >> (E4M3_EXPONENT_WIDTH + E4M3_MANTISSA_WIDTH))
    var e: Float16 = Float16((v >> E4M3_MANTISSA_WIDTH) & E4M3_EXPONENT_MASK)
    var m: Float16 = Float16(v & E4M3_MANTISSA_MASK)

    var sign: Float16 = -1.0 if s else 1.0
    var exp: Float16 = exp2(
        1 - E4M3_EXPONENT_BIAS if e == 0 else e - E4M3_EXPONENT_BIAS
    )
    var man: Float16 = (
        exp2(Float16(-E4M3_MANTISSA_WIDTH)) * m if e
        == 0 else 1 + exp2(Float16(-E4M3_MANTISSA_WIDTH)) * m
    )

    return sign * exp * man * Float16(scale)


# ===-----------------------------------------------------------------------===#
# Functions for converting a D32 Weights K fiber of FP16 data to MXFP8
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
        K_D32 % MXFP8_BLOCK_SIZE == 0
    ), "K_D32 must be a multiple of 32"

    for i in range(num_scales_per_k_d32):
        scales.unsafe_offset(i)[] = MIN_SCALE

    for k in range(0, K_D32 / MXFP8_BLOCK_SIZE, NUM_INTERLEAVED_BLOCKS):
        for n in range(MXFP8_BLOCK_SIZE):
            for k2 in range(NUM_INTERLEAVED_BLOCKS):
                var i: Int = (
                    k * MXFP8_BLOCK_SIZE + n * NUM_INTERLEAVED_BLOCKS + k2
                )
                if i >= K_D32:
                    break

                var weight: Float16 = weights.unsafe_offset(i)[]
                var scale: Float8_e8m0fnu = get_scale(weight)
                var scale_idx: Int = n + align_down(k, MXFP8_BLOCK_SIZE)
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
    e4m3_weights_origin: MutOrigin,
    //,
    K_D32: Int,
    /,
](
    fp16_weights: Pointer[Float16, fp16_weights_origin],
    scales: Pointer[Float8_e8m0fnu, scales_origin],
    e4m3_weights: Pointer[UInt8, e4m3_weights_origin],
):
    """Quantizes a crouton K fiber to E4M3 codes under its block scales.

    Args:
        fp16_weights: K vector from a tensor in D32 weights layout.
        scales: Scales from `find_interleaved_scales`.
        e4m3_weights: Output. One E4M3 code per element, in value order --
            also the on-disk packed form (one byte per value).
    """
    comptime assert (
        K_D32 % MXFP8_BLOCK_SIZE == 0
    ), "K_D32 must be a multiple of 32"

    for k in range(0, K_D32 / MXFP8_BLOCK_SIZE, NUM_INTERLEAVED_BLOCKS):
        for n in range(MXFP8_BLOCK_SIZE):
            for k2 in range(NUM_INTERLEAVED_BLOCKS):
                var weight_idx: Int = (
                    k * MXFP8_BLOCK_SIZE + n * NUM_INTERLEAVED_BLOCKS + k2
                )
                var fp16_weight: Float16 = fp16_weights.unsafe_offset(
                    weight_idx
                )[]

                var scale_idx: Int = n + align_down(k, MXFP8_BLOCK_SIZE)
                var scale: Float8_e8m0fnu = scales.unsafe_offset(scale_idx)[]

                e4m3_weights.unsafe_offset(weight_idx)[] = fp16_to_e4m3(
                    fp16_weight, scale
                )


# ===-----------------------------------------------------------------------===#
# Functions for performing entire compression process (targeted for CPU)
# ===-----------------------------------------------------------------------===#


def get_compressed_k_d32_size(N: Int, K: Int) -> Int:
    """Given the N and K dimension of a flat [B, N, K] weights tensor,
    calculate the size of the K dimension after D32 weights conversion and
    MXFP8 compression.

    Every chunk (128 scale bytes + `MXFP8_NUM_ELEMENT_BYTES_PER_CHUNK` code
    bytes) occupies a UNIFORM `MXFP8_NUM_BYTES_PER_CHUNK` bytes, including a
    ragged last chunk -- `compress_slice` pads rather than shortens, the
    same uniform-stride contract as `mxfp6.get_compressed_k_d32_size`.

    Args:
        N: N dimension of associated flat tensor.
        K: K dimension of associated flat tensor.

    Returns:
        Size of the MXFP8 compressed K dimension in bytes.
    """
    var num_scales_per_k_d32 = get_num_scales_per_k_d32(N, K)
    var num_chunks = ceildiv(num_scales_per_k_d32, MXFP8_NUM_SCALES_PER_CHUNK)
    return num_chunks * MXFP8_NUM_BYTES_PER_CHUNK


def get_compressed_tensor_size(B: Int, N: Int, K: Int) -> Int:
    """Given the dims of a flat [B, N, K] weights tensor, calculate the size
    of the tensor after MXFP8 compression.

    Args:
        B: Batch dimension of associated tensor.
        N: N dimension of associated flat tensor.
        K: K dimension of associated flat tensor.

    Returns:
        Size of the MXFP8 compressed tensor in bytes.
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
    dst_mxfp8: Pointer[UInt8, dst_origin],
    src_fp16: Pointer[Float16, src_origin],
):
    """Compresses a K fiber (`src_fp16`) of a [B, N, K] D32 weights tensor.

    Parameters:
        K_D32: K dimension of the larger tensor.
        num_scales_per_k_d32: Number of scales per N dimension of the D32
            weights tensor.

    Args:
        dst_mxfp8: Output compressed MXFP8 data.
        src_fp16: K fiber in D32 weights layout.
    """
    comptime num_chunks = ceildiv(
        num_scales_per_k_d32, MXFP8_NUM_SCALES_PER_CHUNK
    )

    var scales = List(length=num_scales_per_k_d32, fill=Float8_e8m0fnu(0))
    find_interleaved_scales[K_D32, num_scales_per_k_d32](
        src_fp16, scales.unsafe_ptr()
    )

    # E4M3 codes are their own packed form: one byte per value, so
    # `process_elements` produces the packed stream directly.
    var packed_e4m3_elems = List[UInt8](length=K_D32, fill=0)
    process_elements[K_D32](
        src_fp16, scales.unsafe_ptr(), packed_e4m3_elems.unsafe_ptr()
    )

    # Scale slots past `num_scales_per_k_d32` (a ragged last chunk) take the
    # decodable filler byte, and the code region always runs the full chunk
    # width with 0 filler -- both for the same uniform-stride reasons as
    # `mxfp6.compress_slice` (see its comments).
    var dst_idx = 0
    for c in range(num_chunks):
        for s in range(MXFP8_NUM_SCALES_PER_CHUNK):
            var scale_idx = c * MXFP8_NUM_SCALES_PER_CHUNK + s
            dst_mxfp8.unsafe_offset(dst_idx)[] = (
                bitcast[.uint8](scales[scale_idx]) if scale_idx
                < num_scales_per_k_d32 else MXFP6_CHUNK_FILLER_SCALE_BYTE
            )
            dst_idx += 1

        for e in range(MXFP8_NUM_ELEMENT_BYTES_PER_CHUNK):
            var elem_idx = c * MXFP8_NUM_ELEMENT_BYTES_PER_CHUNK + e
            dst_mxfp8.unsafe_offset(dst_idx)[] = (
                packed_e4m3_elems[elem_idx] if elem_idx < K_D32 else 0
            )
            dst_idx += 1


def compress_fp16_d32_weights_tensor_to_mxfp8[
    dst_origin: MutOrigin,
    src_origin: MutOrigin,
    //,
    B: Int,
    N_D32: Int,
    K_D32: Int,
    num_scales_per_k_d32: Int,
](
    dst_mxfp8: Pointer[UInt8, dst_origin],
    src_fp16: Pointer[Float16, src_origin],
):
    """Compresses an FP16 tensor to MXFP8.

    Constraints:
        The FP16 tensor must be in the D32 weights layout.

    Parameters:
        B: Batch dimension.
        N_D32: N (D32 weights) dimension.
        K_D32: K (D32 weights) dimension.
        num_scales_per_k_d32: Number of scales per N dimension of the D32
            weights tensor.

    Args:
        dst_mxfp8: Output tensor of compressed MXFP8 data.
        src_fp16: Input FP16 tensor in crouton weights layout to be
            compressed.
    """
    comptime K_compressed = ceildiv(
        num_scales_per_k_d32, MXFP8_NUM_SCALES_PER_CHUNK
    ) * MXFP8_NUM_BYTES_PER_CHUNK

    for b in range(B):
        for n in range(N_D32):
            var dst_offset = b * N_D32 * K_compressed + n * K_compressed
            var src_offset = b * N_D32 * K_D32 + n * K_D32
            compress_slice[K_D32, num_scales_per_k_d32](
                dst_mxfp8.unsafe_offset(dst_offset),
                src_fp16.unsafe_offset(src_offset),
            )


# ===-----------------------------------------------------------------------===#
# Functions for performing decompression process (targeted for AIC)
# ===-----------------------------------------------------------------------===#

# E4M3 rebases into fp16 with a 2**-8 factor: sign to bit 15, exponent to
# bits 13..10, mantissa to bits 9..7 (the same embedding
# `msa_indexer_ops._e4m3_to_f16` uses), so the embedded fp16 holds the
# code's value times 2**-MXFP8_GRID_EXPONENT and the folded E8M0 scale
# restores it exactly.
comptime MXFP8_GRID_EXPONENT = 8

# Folded-scale coverage of `_e8m0_to_fp16_folded_mxfp8`: byte b maps to
# fp16 exponent field b - 104; the normal path covers fields [1, 30] and
# the subnormal path (exact for these powers of two) reaches field -9,
# byte 95. The packer's floor is MIN_SCALE (byte 103), well inside.
comptime MXFP8_MIN_FOLDED_SCALE_BYTE = 95

# Largest byte whose decoded values fit fp16: 448 * 2**(134 - 127) = 57344;
# byte 135 would land exponent field 31 (inf). The whole valid range folds
# in one multiply, so unlike MXFP6/MXFP4 there is no wide/residual path.
comptime MXFP8_MAX_SCALE_BYTE = 134


@inline(.always)
def _e8m0_to_fp16_folded_mxfp8(
    vals: SIMD[.uint8, HVX_VECTOR_SIZE],
) -> SIMD[.float16, HVX_VECTOR_SIZE]:
    """E8M0 scale bytes to fp16 times `2**MXFP8_GRID_EXPONENT`, the mxfp8
    counterpart of `mxfp6.e8m0_to_fp16_by_hand` -- local rather than shared
    because the shared helper computes its rebased exponent in uint8
    (`vals - 127 + 15 + extra`), which only stays wrap-free where that sum
    is non-negative: true across mxfp6's whole folded range ([98, 140] at
    the 2**14 fold), but at this fold bytes below 104 wrap and the `<< 10`
    carries into the fp16 sign bit. Signed int16 bias arithmetic covers
    [MXFP8_MIN_FOLDED_SCALE_BYTE, MXFP8_MAX_SCALE_BYTE] whole, subnormal
    folded scales included, still one multiply per decoded vector."""
    var biased: SIMD[.int16, HVX_VECTOR_SIZE] = (
        vals.cast[DType.int16]()
        - SIMD[.int16, HVX_VECTOR_SIZE](127)
        + SIMD[.int16, HVX_VECTOR_SIZE](
            FPUtils[.float16].exponent_bias() + MXFP8_GRID_EXPONENT
        )
    )
    var rs: SIMD[.int16, HVX_VECTOR_SIZE] = 1 - biased
    var gtz: SIMD[.bool, HVX_VECTOR_SIZE] = rs.gt(0)
    var norms = bitcast[.float16](biased << 10)
    var denorms = bitcast[.float16]((1 << 10) >> rs)
    return gtz.select(denorms, norms)


@inline(.always)
def _e4m3_bytes_to_fp16(
    pk: SIMD[.uint8, HVX_VECTOR_SIZE],
) -> SIMD[.float16, 2 * HVX_FP16_VECTOR_LEN]:
    """Decodes 128 E4M3 codes to 128 fp16, each exactly its code's value
    times `2**-MXFP8_GRID_EXPONENT`."""
    # Interleaving with zero bytes puts each code in the high byte of its
    # halfword; an arithmetic >> 1 then mirrors the sign into bit 14, which
    # the mask clears, leaving sign, 4 exponent and 3 mantissa bits in place.
    var wide = bitcast[DType.int16, 2 * HVX_FP16_VECTOR_LEN](
        interleave_pair[1](SIMD[.int32, 32](0), bitcast[DType.int32, 32](pk))
    )
    return bitcast[DType.float16, 2 * HVX_FP16_VECTOR_LEN](
        (wide >> 1) & SIMD[.int16, 2 * HVX_FP16_VECTOR_LEN](-16512)
    )


@inline(.always)
def decompress_chunk[
    partial_chunk: Bool = False,
    num_elems: Int = MXFP8_NUM_ELEMENTS_PER_CHUNK,
](
    dst: Pointer[Float16, MutAnyOrigin],
    src: Pointer[UInt8, MutAnyOrigin],
    scales: SwizzledScales,
):
    """Decodes one chunk with its swizzled, fold-`MXFP8_GRID_EXPONENT`
    scales."""
    var dst_idx = 0
    comptime for i in range(NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK):
        comptime for q in range(MXFP8_INPUT_VECS_PER_SCALE_VEC):
            comptime if partial_chunk:
                if dst_idx >= num_elems:
                    break

            var decoded = _e4m3_bytes_to_fp16(
                src.unsafe_offset(
                    MXFP8_NUM_SCALES_PER_CHUNK
                    + HVX_VECTOR_SIZE * (MXFP8_INPUT_VECS_PER_SCALE_VEC * i + q)
                ).unsafe_load[width=HVX_VECTOR_SIZE]()
            )

            comptime for t in range(MXFP8_OUTPUT_VECS_PER_INPUT_VEC):
                comptime if partial_chunk:
                    if dst_idx >= num_elems:
                        break

                dst.unsafe_store[width=HVX_FP16_VECTOR_LEN](
                    dst_idx,
                    decoded.slice[
                        HVX_FP16_VECTOR_LEN,
                        offset=HVX_FP16_VECTOR_LEN * t,
                    ]()
                    * scales[i],
                )
                dst_idx += HVX_FP16_VECTOR_LEN


@inline(.always)
def decompress_mxfp8_chunk_to_fp16_kernel[
    partial_chunk: Bool = False, num_elems: Int = MXFP8_NUM_ELEMENTS_PER_CHUNK
](dst: Pointer[Float16, MutAnyOrigin], src: Pointer[UInt8, MutAnyOrigin],):
    """Decompresses a single "chunk" of compressed MXFP8 data.

    Parameters:
        partial_chunk: Whether this is a partial chunk or full chunk.
        num_elems: Only read if `partial_chunk` is True. Number of elements
            in the chunk. Constraints: multiple of 64.

    Args:
        dst: Output. Chunk of FP16 tensor in D32 weights layout.
        src: Input pointer to compressed MXFP8 data.

    Constraints:
        Every block scale byte must lie in
        `[MXFP8_MIN_FOLDED_SCALE_BYTE, MXFP8_MAX_SCALE_BYTE]`. The decode has
        no wide path: a byte above the bound cannot be folded in one
        multiply and its values would not fit fp16 anyway.
    """
    var scale_bytes = src.unsafe_load[width=HVX_VECTOR_SIZE]()
    debug_assert(
        Bool(scale_bytes.reduce_min() >= MXFP8_MIN_FOLDED_SCALE_BYTE)
        and Bool(scale_bytes.reduce_max() <= MXFP8_MAX_SCALE_BYTE),
        "MXFP8 block scale outside the range the decode covers",
    )
    var scales = swizzle_fp16_scales(_e8m0_to_fp16_folded_mxfp8(scale_bytes))
    decompress_chunk[partial_chunk, num_elems](dst, src, scales)


def decompress_tensor_mxfp8_to_fp16_multi_thread_kernel[
    B: Int, N: Int, K: Int, num_threads: Int
](dst: Pointer[Float16, MutAnyOrigin], src: Pointer[UInt8, MutAnyOrigin],):
    """Decompresses a tensor of compressed MXFP8 data.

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
        src: Input pointer to compressed MXFP8 data.
    """
    var thread_id = 0
    comptime if _is_qaic():
        thread_id = npu_thread_idx()

    if thread_id >= num_threads:
        return

    comptime K_D32 = align_up(K, 4) * 32
    comptime N_D32 = align_up(N, 32) / 32
    comptime num_full_chunks_per_n_d32 = K_D32 / MXFP8_NUM_ELEMENTS_PER_CHUNK
    comptime has_partial_chunks = K_D32 % MXFP8_NUM_ELEMENTS_PER_CHUNK != 0
    comptime compressed_k_d32_size = get_compressed_k_d32_size(N, K)

    for i in range(B * N_D32):
        for k in range(thread_id, num_full_chunks_per_n_d32, num_threads):
            decompress_mxfp8_chunk_to_fp16_kernel(
                dst.unsafe_offset(i * K_D32).unsafe_offset(
                    k * MXFP8_NUM_ELEMENTS_PER_CHUNK
                ),
                src.unsafe_offset(i * compressed_k_d32_size).unsafe_offset(
                    k * MXFP8_NUM_BYTES_PER_CHUNK
                ),
            )

        comptime if has_partial_chunks:
            if thread_id == 0:
                decompress_mxfp8_chunk_to_fp16_kernel[
                    True, K_D32 % MXFP8_NUM_ELEMENTS_PER_CHUNK
                ](
                    dst.unsafe_offset(i * K_D32).unsafe_offset(
                        num_full_chunks_per_n_d32 * MXFP8_NUM_ELEMENTS_PER_CHUNK
                    ),
                    src.unsafe_offset(i * compressed_k_d32_size).unsafe_offset(
                        num_full_chunks_per_n_d32 * MXFP8_NUM_BYTES_PER_CHUNK
                    ),
                )
