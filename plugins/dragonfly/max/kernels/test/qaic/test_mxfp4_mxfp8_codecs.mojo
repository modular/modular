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
"""Codec correctness for `qaic.mxfp4` / `qaic.mxfp8` (the lane C MXFP4
experts / MXFP8 linears weight formats).

Four layers, each against an independently computed reference:

1. Scalar decoders vs ground truth: every E2M1 nibble against the explicit
   value set `+-{0, 0.5, 1, 1.5, 2, 3, 4, 6}`; every E4M3 byte against
   Float64 arithmetic on the code's bits -- including the NaN-slot codes
   0x7F/0xFF, which the format contract (both module docstrings) defines as
   `+-480`, and which the packer never emits.
2. Exhaustive device decode: one hand-built chunk per format whose 128
   scale bytes sweep the decode's whole valid byte range (98..140 for
   MXFP4, exercising the denormal folded-scale branch and the wide-scale
   residual path; 95..134 for MXFP8, the folded range end to end) and whose
   code bytes sweep every code pattern. The device's vectorized chunk
   decode must match the scalar rebias reference bit for bit, zero signs
   included.
3. Pack/decompress round trips on device: random fp16 tiles in the crouton
   layout, compressed with the reference packer, decompressed by the chunk
   kernel on the AI100, and compared bit-exactly against a host-side scalar
   dequant of the exact codes the packer wrote (quantization is lossy, so
   the original fp16 is only checked against a round-to-nearest error
   bound: half each format's largest code gap, 0.5x the block scale for
   E2M1 and 8x for E4M3). Every round trip runs three decode variants:
   partial-tail (the multi-thread
   kernel's split), full-chunk (proving the ragged pad chunk decodes and
   the uniform chunk stride addresses correctly), and the CPU build of the
   same vector code.
4. Ragged geometry: K=96 (a 3072-element fiber in one padded chunk) with
   N=48 (a half-padded row-tile), so neither N nor K divides the
   32x128 chunk geometry; K=160 makes a two-chunk fiber whose second
   chunk is partial (the multi-chunk pad addressing), plus the
   compressed-size formulas.

Run with:
  ./bazelw test --config=local-ai100 \\
    //plugins/dragonfly/max/kernels/test/qaic:test_mxfp4_mxfp8_codecs.mojo.test
"""

from std.math import ceildiv, exp2, max
from std.memory import bitcast
from std.testing import assert_true

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.backend import _is_qaic
from qaic_max.target import npu_thread_idx

from builtin_kernels.qaic.mxfp4 import (
    MXFP4_NUM_BYTES_PER_CHUNK,
    MXFP4_NUM_ELEMENTS_PER_CHUNK,
    compress_fp16_d32_weights_tensor_to_mxfp4,
    decompress_mxfp4_chunk_to_fp16_kernel,
    decompress_tensor_mxfp4_to_fp16_multi_thread_kernel,
    e2m1_to_fp16,
    get_compressed_tensor_size as get_mxfp4_compressed_tensor_size,
)
from builtin_kernels.qaic.mxfp8 import (
    MXFP8_NUM_BYTES_PER_CHUNK,
    MXFP8_NUM_ELEMENTS_PER_CHUNK,
    compress_fp16_d32_weights_tensor_to_mxfp8,
    decompress_mxfp8_chunk_to_fp16_kernel,
    decompress_tensor_mxfp8_to_fp16_multi_thread_kernel,
    e4m3_to_fp16,
    get_compressed_tensor_size as get_mxfp8_compressed_tensor_size,
)


def _rand_u32(mut rng: UInt32) -> UInt32:
    rng ^= rng << 13
    rng ^= rng >> 17
    rng ^= rng << 5
    return rng


# ===----------------------------------------------------------------------=== #
# Scalar references
# ===----------------------------------------------------------------------=== #


def _e2m1_expected(c: Int) -> Float16:
    """The E2M1 value set written out by hand (independent of the module)."""
    var m = c % 8
    var mag: Float16 = 0.0
    if m == 1:
        mag = 0.5
    if m == 2:
        mag = 1.0
    if m == 3:
        mag = 1.5
    if m == 4:
        mag = 2.0
    if m == 5:
        mag = 3.0
    if m == 6:
        mag = 4.0
    if m == 7:
        mag = 6.0
    return -mag if c >= 8 else mag


def _e4m3_expected(c: Int) -> Float16:
    """An E4M3 byte's finite value by Float64 arithmetic on its bits: sign,
    `m * 2**-9` for exponent 0, `2**(e - 7) * (1 + m/8)` otherwise."""
    var sign = -1.0 if c >= 128 else 1.0
    var e = (c >> 3) & 15
    var m = c & 7
    var mag = Float64(m) * exp2(Float64(-9)) if e == 0 else exp2(
        Float64(e - 7)
    ) * (1.0 + Float64(m) / 8.0)
    return Float16(sign * mag)


def _expected_mxfp4(code: Int, scale_byte: Int) -> Float16:
    """The scalar dequant the MXFP4 vector decode is specified to produce,
    built from the code's bits and the documented fold: the code's value
    times `2**-14`, then one exact power-of-two multiply for the folded
    scale -- two, mirroring `wide_chunk_scales`, past byte 128. Same fp16
    operands and multiply order as the decode, so agreement is bit-exact
    by construction of the check, not of the code."""
    var sign = -1.0 if code >= 8 else 1.0
    var e = (code >> 1) & 3
    var m = code & 1
    var value = Float64(m) * 0.5 if e == 0 else exp2(Float64(e - 1)) * (
        1.0 + Float64(m) * 0.5
    )
    var embedded = Float16(sign * value * exp2(Float64(-14)))
    if scale_byte <= 128:
        return embedded * Float16(exp2(Float64(scale_byte - 113)))
    return (
        embedded
        * Float16(exp2(Float64(15)))
        * Float16(exp2(Float64(scale_byte - 128)))
    )


def _expected_mxfp8(code: Int, scale_byte: Int) -> Float16:
    """The MXFP8 counterpart of `_expected_mxfp4`: the code's value times
    `2**-8`, one exact power-of-two multiply for the folded scale."""
    var embedded = Float16(Float64(_e4m3_expected(code)) * exp2(Float64(-8)))
    return embedded * Float16(exp2(Float64(scale_byte - 119)))


def _dequant_mxfp4_elem[
    o: MutOrigin
](comp: Pointer[UInt8, o], comp_stride: Int, fiber: Int, v: Int) -> Float16:
    """Host scalar dequant of one packed element, reading the chunk layout
    the module docstring specifies (the reference the device decode is
    diffed against)."""
    var chunk = comp.unsafe_offset(
        fiber * comp_stride
        + (v // MXFP4_NUM_ELEMENTS_PER_CHUNK) * MXFP4_NUM_BYTES_PER_CHUNK
    )
    var w = v % MXFP4_NUM_ELEMENTS_PER_CHUNK
    var row = (w % 64) // 2
    var k = 2 * (w // 64) + w % 2
    var scale_byte = Int(chunk.unsafe_offset(row + 32 * (k // 32))[])
    var code = Int(
        (chunk.unsafe_offset(128 + w // 2)[] >> UInt8(4 if w % 2 else 0)) & 0xF
    )
    return e2m1_to_fp16(UInt8(code), bitcast[.float8_e8m0fnu](Int8(scale_byte)))


def _dequant_mxfp8_elem[
    o: MutOrigin
](comp: Pointer[UInt8, o], comp_stride: Int, fiber: Int, v: Int) -> Float16:
    """`_dequant_mxfp4_elem`'s MXFP8 counterpart."""
    var chunk = comp.unsafe_offset(
        fiber * comp_stride
        + (v // MXFP8_NUM_ELEMENTS_PER_CHUNK) * MXFP8_NUM_BYTES_PER_CHUNK
    )
    var w = v % MXFP8_NUM_ELEMENTS_PER_CHUNK
    var row = (w % 64) // 2
    var k = 2 * (w // 64) + w % 2
    var scale_byte = Int(chunk.unsafe_offset(row + 32 * (k // 32))[])
    var code = Int(chunk.unsafe_offset(128 + w)[])
    return e4m3_to_fp16(UInt8(code), bitcast[.float8_e8m0fnu](Int8(scale_byte)))


def _compare_bits[
    ro: MutOrigin, go: MutOrigin
](
    expect: Pointer[Float16, ro],
    decoded: Pointer[Float16, go],
    num_fibers: Int,
    elems_per_fiber: Int,
    expect_stride: Int,
    decoded_stride: Int,
    label: String,
) raises:
    """Diffs `num_fibers` fibers of `elems_per_fiber` valid elements each,
    at their respective strides -- device decodes land in padded
    whole-chunk-stride buffers while the reference is compact."""
    var mismatches = 0
    for f in range(num_fibers):
        for v in range(elems_per_fiber):
            var e = expect.unsafe_offset(f * expect_stride + v)[]
            var g = decoded.unsafe_offset(f * decoded_stride + v)[]
            if bitcast[.uint16](e) != bitcast[.uint16](g):
                mismatches += 1
                if mismatches <= 4:
                    print(
                        label,
                        "mismatch at fiber",
                        f,
                        "value",
                        v,
                        "want",
                        e,
                        "got",
                        g,
                    )
    print(label, "->", "PASS" if mismatches == 0 else "FAIL")
    assert_true(mismatches == 0, label + " (bit-exact dequant mismatch)")


# ===----------------------------------------------------------------------=== #
# Device decode wrapper: one fiber stack, chunks unrolled at compile time
# (a runtime loop over the chunk kernel needs the llvm.hexagon_hvx
# treatment, `gemv_mxfp6._gemv_accumulate`; the fused paths keep it
# comptime and so does this test).
# ===----------------------------------------------------------------------=== #


def _decompress_npu[
    mxfp4: Bool,
    N_D32: Int,
    K_D32: Int,
    num_chunks: Int,
    tail: Int,
    comp_stride: Int,
    dst_stride: Int,
](dst: Pointer[Float16, MutAnyOrigin], src: Pointer[UInt8, MutAnyOrigin],):
    comptime if _is_qaic():
        if npu_thread_idx() != 0:
            return

    comptime for f in range(N_D32):
        comptime for c in range(num_chunks):
            comptime if tail > 0 and c == num_chunks - 1:
                comptime if mxfp4:
                    decompress_mxfp4_chunk_to_fp16_kernel[True, tail](
                        dst.unsafe_offset(f * dst_stride + c * 4096),
                        src.unsafe_offset(
                            f * comp_stride + c * MXFP4_NUM_BYTES_PER_CHUNK
                        ),
                    )
                else:
                    decompress_mxfp8_chunk_to_fp16_kernel[True, tail](
                        dst.unsafe_offset(f * dst_stride + c * 4096),
                        src.unsafe_offset(
                            f * comp_stride + c * MXFP8_NUM_BYTES_PER_CHUNK
                        ),
                    )
            else:
                comptime if mxfp4:
                    decompress_mxfp4_chunk_to_fp16_kernel(
                        dst.unsafe_offset(f * dst_stride + c * 4096),
                        src.unsafe_offset(
                            f * comp_stride + c * MXFP4_NUM_BYTES_PER_CHUNK
                        ),
                    )
                else:
                    decompress_mxfp8_chunk_to_fp16_kernel(
                        dst.unsafe_offset(f * dst_stride + c * 4096),
                        src.unsafe_offset(
                            f * comp_stride + c * MXFP8_NUM_BYTES_PER_CHUNK
                        ),
                    )


def _decode_on_device[
    mxfp4: Bool,
    N_D32: Int,
    K_D32: Int,
    num_chunks: Int,
    tail: Int,
    comp_stride: Int,
    dst_stride: Int,
    do: MutOrigin,
    co: MutOrigin,
](
    dst: Pointer[Float16, do],
    comp: Pointer[UInt8, co],
    num_comp_bytes: Int,
) raises:
    """Uploads `comp`, decodes it with `_decompress_npu` into `dst` (a
    padded `[N_D32, dst_stride]` host buffer), and copies the result back."""
    with DeviceContext.qaic() as ctx:
        var comp_dev = ctx.enqueue_create_buffer[DType.uint8](num_comp_bytes)
        var dst_dev = ctx.enqueue_create_buffer[DType.float16](
            N_D32 * dst_stride
        )
        ctx.enqueue_copy(comp_dev, comp)
        ctx.synchronize()

        comptime npu_fn = _decompress_npu[
            mxfp4=mxfp4,
            N_D32=N_D32,
            K_D32=K_D32,
            num_chunks=num_chunks,
            tail=tail,
            comp_stride=comp_stride,
            dst_stride=dst_stride,
        ]
        var compiled = ctx.compile_function[npu_fn]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=1),
            compiled,
            dst_dev.unsafe_ptr().as_unsafe_any_origin(),
            comp_dev.unsafe_ptr().as_unsafe_any_origin(),
        )
        ctx.synchronize()
        ctx.enqueue_copy(dst, dst_dev)
        ctx.synchronize()


# ===----------------------------------------------------------------------=== #
# Tests
# ===----------------------------------------------------------------------=== #


def test_e2m1_scalar_values() raises:
    """Every E2M1 code against the hand-written value set, at scale 1.0."""
    var scale = bitcast[.float8_e8m0fnu](Int8(127))
    for c in range(16):
        var decoded = e2m1_to_fp16(UInt8(c), scale)
        var want = _e2m1_expected(c)
        assert_true(
            bitcast[.uint16](decoded) == bitcast[.uint16](want),
            "e2m1_to_fp16 code "
            + String(c)
            + ": got "
            + String(decoded)
            + ", want "
            + String(want),
        )
    print("e2m1 scalar LUT (16 codes) -> PASS")


def test_e4m3_scalar_values() raises:
    """Every E4M3 byte against Float64 bit arithmetic, at scale 1.0 -- the
    NaN-slot codes included, per the documented `+-480` contract."""
    var scale = bitcast[.float8_e8m0fnu](Int8(127))
    for c in range(256):
        var decoded = e4m3_to_fp16(UInt8(c), scale)
        var want = _e4m3_expected(c)
        assert_true(
            bitcast[.uint16](decoded) == bitcast[.uint16](want),
            "e4m3_to_fp16 code "
            + String(c)
            + ": got "
            + String(decoded)
            + ", want "
            + String(want),
        )
    print("e4m3 scalar decode (256 codes) -> PASS")


def test_exhaustive_decode_mxfp4() raises:
    """One chunk sweeping every E2M1 code pattern against scale bytes
    98..140: the denormal folded-scale branch, the folded path's top (byte
    128) and the wide residual path above it."""
    comptime CHUNK_BYTES = MXFP4_NUM_BYTES_PER_CHUNK
    comptime ELEMS = MXFP4_NUM_ELEMENTS_PER_CHUNK

    var comp = List(length=CHUNK_BYTES, fill=UInt8(0))
    for s in range(128):
        comp[s] = UInt8(98 + (s % 43))
    for p in range(CHUNK_BYTES - 128):
        comp[128 + p] = UInt8(p)

    var expect = List(length=ELEMS, fill=Float16(0))
    for v in range(ELEMS):
        var row = (v % 64) // 2
        var k = 2 * (v // 64) + v % 2
        var scale_byte = Int(comp[row + 32 * (k // 32)])
        var code = Int((comp[128 + v // 2] >> UInt8(4 if v % 2 else 0)) & 0xF)
        expect[v] = _expected_mxfp4(code, scale_byte)

    var decoded_buf = List(length=ELEMS, fill=Float16(0))
    _decode_on_device[
        mxfp4=True,
        N_D32=1,
        K_D32=ELEMS,
        num_chunks=1,
        tail=0,
        comp_stride=CHUNK_BYTES,
        dst_stride=ELEMS,
    ](decoded_buf.unsafe_ptr(), comp.unsafe_ptr(), CHUNK_BYTES)

    _compare_bits(
        expect.unsafe_ptr(),
        decoded_buf.unsafe_ptr(),
        1,
        ELEMS,
        ELEMS,
        ELEMS,
        "mxfp4 exhaustive decode (all codes x scale bytes 98..140)",
    )


def test_exhaustive_decode_mxfp8() raises:
    """One chunk sweeping every E4M3 code (NaN slots included) against scale
    bytes 95..134: the whole folded range, subnormal folded scales and the
    fp16-fitting top included."""
    comptime CHUNK_BYTES = MXFP8_NUM_BYTES_PER_CHUNK
    comptime ELEMS = MXFP8_NUM_ELEMENTS_PER_CHUNK

    var comp = List(length=CHUNK_BYTES, fill=UInt8(0))
    for s in range(128):
        comp[s] = UInt8(95 + (s % 40))
    for p in range(CHUNK_BYTES - 128):
        comp[128 + p] = UInt8(p)

    var expect = List(length=ELEMS, fill=Float16(0))
    for v in range(ELEMS):
        var row = (v % 64) // 2
        var k = 2 * (v // 64) + v % 2
        var scale_byte = Int(comp[row + 32 * (k // 32)])
        expect[v] = _expected_mxfp8(Int(comp[128 + v]), scale_byte)

    var decoded_buf = List(length=ELEMS, fill=Float16(0))
    _decode_on_device[
        mxfp4=False,
        N_D32=1,
        K_D32=ELEMS,
        num_chunks=1,
        tail=0,
        comp_stride=CHUNK_BYTES,
        dst_stride=ELEMS,
    ](decoded_buf.unsafe_ptr(), comp.unsafe_ptr(), CHUNK_BYTES)

    _compare_bits(
        expect.unsafe_ptr(),
        decoded_buf.unsafe_ptr(),
        1,
        ELEMS,
        ELEMS,
        ELEMS,
        "mxfp8 exhaustive decode (all codes x scale bytes 95..134)",
    )


def run_codec_roundtrip[
    mxfp4: Bool, N: Int, K: Int
](label: String, weight_span: Float64) raises:
    """Compresses a random [N, K] fp16 tile stack, decompresses it on device
    (partial-tail and full-chunk, the latter proving the ragged pad chunk
    decodes under the uniform stride) and on CPU, and diffs all three
    against a host scalar dequant of the packed bytes."""
    comptime CHUNK_BYTES = (
        MXFP4_NUM_BYTES_PER_CHUNK if mxfp4 else MXFP8_NUM_BYTES_PER_CHUNK
    )
    comptime ELEMS_PER_CHUNK = (
        MXFP4_NUM_ELEMENTS_PER_CHUNK if mxfp4 else MXFP8_NUM_ELEMENTS_PER_CHUNK
    )
    comptime K_D32 = 32 * K
    comptime N_D32 = ceildiv(N, 32)
    comptime num_scales = 32 * ceildiv(K, 32)
    comptime num_chunks = ceildiv(num_scales, 128)
    comptime comp_stride = num_chunks * CHUNK_BYTES
    comptime tail = K_D32 % ELEMS_PER_CHUNK
    # Full-chunk decodes write a whole chunk per fiber, so the padded dst
    # keeps the pad spill of fiber f off fiber f+1's valid region.
    comptime dst_stride = num_chunks * ELEMS_PER_CHUNK

    assert_true(
        (
            get_mxfp4_compressed_tensor_size(
                1, N, K
            ) if mxfp4 else get_mxfp8_compressed_tensor_size(1, N, K)
        )
        == N_D32 * comp_stride,
        label + " (get_compressed_tensor_size)",
    )

    var rng = UInt32(0xC0FFEE01)
    var W = List(length=N * K, fill=Float16(0))
    for i in range(N * K):
        W[i] = Float16(
            (Float64(_rand_u32(rng) & 0xFFFF) / 65536.0 * 2.0 - 1.0)
            * weight_span
        )

    # Crouton ("D32 weights") view of the row-tile stack: value index
    # v = 64 * (k // 2) + 2 * row + (k % 2); rows past N pad with zeros.
    var crouton = List(length=N_D32 * K_D32, fill=Float16(0))
    for f in range(N_D32):
        for v in range(K_D32):
            var row = (v % 64) // 2
            var k = 2 * (v // 64) + v % 2
            var n = f * 32 + row
            crouton[f * K_D32 + v] = W[n * K + k] if n < N else Float16(0)

    var comp = List(length=N_D32 * comp_stride, fill=UInt8(0))
    comptime if mxfp4:
        compress_fp16_d32_weights_tensor_to_mxfp4[1, N_D32, K_D32, num_scales](
            comp.unsafe_ptr(), crouton.unsafe_ptr()
        )
    else:
        compress_fp16_d32_weights_tensor_to_mxfp8[1, N_D32, K_D32, num_scales](
            comp.unsafe_ptr(), crouton.unsafe_ptr()
        )

    # Reference: scalar dequant of the exact packed codes, plus the
    # round-to-nearest error bound against the original fp16 (half the
    # block's top-biende gap: 0.5 x scale for E2M1, 8 x scale for E4M3).
    var expect = List(length=N_D32 * K_D32, fill=Float16(0))
    var bound = Float64(0.5) if mxfp4 else Float64(8.0)
    var worst_err = Float64(0)
    for f in range(N_D32):
        for v in range(K_D32):
            var elem: Float16
            comptime if mxfp4:
                elem = _dequant_mxfp4_elem(comp.unsafe_ptr(), comp_stride, f, v)
            else:
                elem = _dequant_mxfp8_elem(comp.unsafe_ptr(), comp_stride, f, v)
            expect[f * K_D32 + v] = elem

            var w = v % ELEMS_PER_CHUNK
            var row = (w % 64) // 2
            var k = 2 * (w // 64) + w % 2
            var scale_byte = Int(
                comp[
                    f * comp_stride
                    + (v // ELEMS_PER_CHUNK) * CHUNK_BYTES
                    + row
                    + 32 * (k // 32)
                ]
            )
            var scale_val = exp2(Float64(scale_byte - 127))
            var err = abs(Float64(elem) - Float64(crouton[f * K_D32 + v]))
            worst_err = max(worst_err, err)
            assert_true(
                err <= bound * scale_val + 1e-30,
                label
                + ": quantization error "
                + String(err)
                + " exceeds RTN bound "
                + String(bound * scale_val)
                + " at fiber "
                + String(f)
                + " value "
                + String(v),
            )
    print(label, "RTN worst error", worst_err)

    # Device, partial tail (the production split).
    var decoded_buf = List(length=N_D32 * dst_stride, fill=Float16(0))
    _decode_on_device[
        mxfp4=mxfp4,
        N_D32=N_D32,
        K_D32=K_D32,
        num_chunks=num_chunks,
        tail=tail,
        comp_stride=comp_stride,
        dst_stride=dst_stride,
    ](decoded_buf.unsafe_ptr(), comp.unsafe_ptr(), N_D32 * comp_stride)
    _compare_bits(
        expect.unsafe_ptr(),
        decoded_buf.unsafe_ptr(),
        N_D32,
        K_D32,
        K_D32,
        dst_stride,
        label + " device decode (partial tail)",
    )

    # Device, full chunks: the ragged last chunk decodes whole (valid scale
    # filler, decodable code pad) and the fixed stride addresses fibers.
    if tail > 0:
        var decoded_full = List(length=N_D32 * dst_stride, fill=Float16(0))
        _decode_on_device[
            mxfp4=mxfp4,
            N_D32=N_D32,
            K_D32=K_D32,
            num_chunks=num_chunks,
            tail=0,
            comp_stride=comp_stride,
            dst_stride=dst_stride,
        ](decoded_full.unsafe_ptr(), comp.unsafe_ptr(), N_D32 * comp_stride)
        _compare_bits(
            expect.unsafe_ptr(),
            decoded_full.unsafe_ptr(),
            N_D32,
            K_D32,
            K_D32,
            dst_stride,
            label + " device decode (full chunks incl. pad)",
        )

    # CPU build of the same vector decode, via the whole-tensor kernel.
    var cpu = List(length=N_D32 * K_D32, fill=Float16(0))
    comptime if mxfp4:
        decompress_tensor_mxfp4_to_fp16_multi_thread_kernel[1, N, K, 1](
            cpu.unsafe_ptr(), comp.unsafe_ptr()
        )
    else:
        decompress_tensor_mxfp8_to_fp16_multi_thread_kernel[1, N, K, 1](
            cpu.unsafe_ptr(), comp.unsafe_ptr()
        )
    _compare_bits(
        expect.unsafe_ptr(),
        cpu.unsafe_ptr(),
        N_D32,
        K_D32,
        K_D32,
        K_D32,
        label + " cpu decode",
    )


def test_compressed_sizes() raises:
    """The size formulas at chunk-exact and ragged geometry, both formats."""
    assert_true(
        get_mxfp4_compressed_tensor_size(1, 32, 384)
        == 3 * MXFP4_NUM_BYTES_PER_CHUNK,
        "mxfp4 size: 3 chunks",
    )
    assert_true(
        get_mxfp4_compressed_tensor_size(1, 48, 96)
        == 2 * MXFP4_NUM_BYTES_PER_CHUNK,
        "mxfp4 size: ragged N=48 K=96",
    )
    assert_true(
        get_mxfp8_compressed_tensor_size(1, 32, 384)
        == 3 * MXFP8_NUM_BYTES_PER_CHUNK,
        "mxfp8 size: 3 chunks",
    )
    assert_true(
        get_mxfp8_compressed_tensor_size(1, 48, 96)
        == 2 * MXFP8_NUM_BYTES_PER_CHUNK,
        "mxfp8 size: ragged N=48 K=96",
    )
    assert_true(
        get_mxfp4_compressed_tensor_size(2, 33, 130)
        == 2 * 2 * 2 * MXFP4_NUM_BYTES_PER_CHUNK,
        "mxfp4 size: B=2 N=33 K=130",
    )
    print("compressed tensor sizes -> PASS")


def main() raises:
    test_e2m1_scalar_values()
    test_e4m3_scalar_values()
    test_compressed_sizes()
    test_exhaustive_decode_mxfp4()
    test_exhaustive_decode_mxfp8()

    run_codec_roundtrip[mxfp4=True, N=32, K=384](
        "mxfp4 roundtrip chunk-exact K=384 N=32", 0.5
    )
    run_codec_roundtrip[mxfp4=True, N=48, K=96](
        "mxfp4 roundtrip ragged K=96 N=48", 0.5
    )
    run_codec_roundtrip[mxfp4=True, N=48, K=160](
        "mxfp4 roundtrip ragged multi-chunk K=160 N=48", 0.5
    )
    run_codec_roundtrip[mxfp4=True, N=32, K=384](
        "mxfp4 roundtrip wide scales (bytes > 128)", 16384.0
    )

    run_codec_roundtrip[mxfp4=False, N=32, K=384](
        "mxfp8 roundtrip chunk-exact K=384 N=32", 0.5
    )
    run_codec_roundtrip[mxfp4=False, N=48, K=96](
        "mxfp8 roundtrip ragged K=96 N=48", 0.5
    )
    run_codec_roundtrip[mxfp4=False, N=48, K=160](
        "mxfp8 roundtrip ragged multi-chunk K=160 N=48", 0.5
    )
    run_codec_roundtrip[mxfp4=False, N=32, K=384](
        "mxfp8 roundtrip max scale bytes (up to 134)", 32767.0
    )
    print("All MXFP4/MXFP8 codec tests passed.")
