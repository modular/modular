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
"""MXFP6 chunk-decompress (`qaic.mxfp6`) in isolation: element order and
unpack throughput, with no DMA in the timed window.

Two things this measures that `bench_matmul_mxfp6.mojo` cannot:

  1. ELEMENT ORDER. A chunk is built here from a `(row, k)`-indexed code and
     scale table, placed at the position this format claims
     (`64 * (k // 2) + 2 * row + (k % 2)` within the chunk, block scale at
     `32 * (k // 32) + row` within the 128-byte scale header), and the
     decompressed chunk is checked value-by-value against an
     independently-computed E2M3 grid reference. A wrong lane order or a
     wrong scale-to-lane mapping fails.

  2. UNPACK COST. The compressed chunks are DMA'd into VTCM once, OUTSIDE
     the timed window; the window then repeats VTCM -> VTCM chunk
     decompression, so the cycle count is the unpack + scale arithmetic
     alone. Reported as cycles per 64-lane output vector.

Variants (all bit-compared against the shipped kernel before any timing):
  0  shipped `decompress_mxfp6_chunk_to_fp16_kernel`
  1  local transcription of variant 0 (control: isolates the cost of the
     local copy itself from the cost of the change in variant 2)
  2  variant 1 with the pack's 2**14 grid factor folded into the E8M0 ->
     fp16 scale conversion, so the per-output-vector `* 2**14 * scale` pair
     becomes a single multiply.
"""

from std.math import align_up, exp2
from std.memory import AddressSpace, bitcast
from std.sys import inlined_assembly
from std.utils import StaticTuple
from std.utils.numerics import FPUtils
from max.gpu.host import Dim
from qaic_max import DeviceContext  # extend DeviceContext
from std.time import perf_counter_ns

from builtin_kernels.qaic.mxfp6 import (
    HVX_FP16_VECTOR_LEN,
    MXFP6_NUM_BYTES_PER_CHUNK,
    MXFP6_NUM_ELEMENTS_PER_CHUNK,
    NUM_INPUT_HVX_VECS_PER_PACK,
    NUM_OUTPUT_HVX_VECS_PER_PACK,
    NUM_PACKS_PER_SWIZZLED_HVX_VEC,
    NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK,
    decompress_mxfp6_chunk_to_fp16_kernel,
    pack_mxfp6_elements,
    swizzle_fp16_scales,
    unpack_vecs,
)
from builtin_kernels.qaic.utils import DMAOps
from qaic_std.hmx import hmx_sync_hvx_and_dma_threads
from qaic_std.qshim import qshim_get_base_vtcm_addr
from qaic_std.target import npu_thread_idx, HVX_VECTOR_SIZE

comptime CHUNK_BYTES: Int = Int(MXFP6_NUM_BYTES_PER_CHUNK)
comptime CHUNK_ELEMS: Int = Int(MXFP6_NUM_ELEMENTS_PER_CHUNK)
comptime CHUNK_SCALES: Int = 128
# Literal fp16 lane count. `HVX_FP16_VECTOR_LEN` is built with `/`, which
# stays symbolic and will not unify with a literal-width `Array`.
comptime FP16_LANES: Int = 64
comptime TILE_ROWS: Int = 32
comptime CHUNK_K: Int = 128

comptime NUM_CHUNKS: Int = 8
comptime SRC_BYTES: Int = NUM_CHUNKS * CHUNK_BYTES
comptime DST_ELEMS: Int = NUM_CHUNKS * CHUNK_ELEMS

comptime ITERS: Int = 1024
comptime DMA_THREAD: UInt32 = 4
comptime NUM_STATS: Int = 8

# Scale-byte window used by the test data. The real checkpoint's E8M0 bytes
# span [115, 125] (measured over every MXFP6 tensor of the 31B checkpoint);
# [112, 128] is the widest window every variant here decodes identically, so
# it is what the bit-exactness gate runs over.
comptime SCALE_X_LO: Int = 112
comptime SCALE_X_HI: Int = 128


@inline(.always)
def get_cyclecount() -> UInt64:
    """Global cycle counter (`c15:14`), read via inline assembly."""
    return inlined_assembly[
        "$0=c15:14", UInt64, constraints="=r", has_side_effect=True
    ]()


# ===----------------------------------------------------------------------=== #
# Decompress variants
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _e8m0_to_fp16_scaled[
    extra_exponent: Int
](vals: SIMD[.uint8, HVX_VECTOR_SIZE]) -> SIMD[.float16, HVX_VECTOR_SIZE]:
    """`qaic.mxfp6.e8m0_to_fp16_by_hand` with `2 ** extra_exponent` folded in.

    `extra_exponent == 0` reproduces it exactly; `extra_exponent == 14`
    additionally carries the grid factor `decompress_chunk` otherwise applies
    as a separate multiply.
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


def _dup_mask(offset: Int) -> Array[SIMDLength, FP16_LANES]:
    """Lane j takes source lane `offset + j // 2` — the block-scale duplication
    `swizzle_fp16_scales` performs with a pair of width-doubling interleaves.
    """
    var m = Array[SIMDLength, FP16_LANES](fill=0)
    for j in range(FP16_LANES):
        m[j] = offset + j // 2
    return m^


comptime DUP_MASK_LO = _dup_mask(0)
comptime DUP_MASK_HI = _dup_mask(FP16_LANES // 2)


@inline(.always)
def _swizzle_fp16_scales_shuffle(
    scales: SIMD[.float16, HVX_VECTOR_SIZE]
) -> StaticTuple[
    SIMD[.float16, HVX_FP16_VECTOR_LEN],
    NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK,
]:
    """Same result as `swizzle_fp16_scales`, built from same-width 64->64
    permutations of each half instead of width-doubling interleaves."""
    comptime assert FP16_LANES == HVX_FP16_VECTOR_LEN
    var split = scales.split()
    var lo = rebind[SIMD[.float16, FP16_LANES]](split[0])
    var hi = rebind[SIMD[.float16, FP16_LANES]](split[1])
    return StaticTuple[
        SIMD[.float16, HVX_FP16_VECTOR_LEN],
        NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK,
    ](
        rebind[SIMD[.float16, HVX_FP16_VECTOR_LEN]](lo.shuffle[DUP_MASK_LO]()),
        rebind[SIMD[.float16, HVX_FP16_VECTOR_LEN]](lo.shuffle[DUP_MASK_HI]()),
        rebind[SIMD[.float16, HVX_FP16_VECTOR_LEN]](hi.shuffle[DUP_MASK_LO]()),
        rebind[SIMD[.float16, HVX_FP16_VECTOR_LEN]](hi.shuffle[DUP_MASK_HI]()),
    )


@inline(.always)
def _decompress_chunk_local[
    folded: Bool,
    fast_swizzle: Bool = False,
    no_scale_build: Bool = False,
    aligned_store: Bool = False,
](dst: Pointer[Float16, MutAnyOrigin], src: Pointer[UInt8, MutAnyOrigin],):
    """Local transcription of `decompress_mxfp6_chunk_to_fp16_kernel`.

    `folded=False` is line-for-line the shipped kernel. `folded=True` moves
    the `* 2**14` out of the per-output-vector epilogue and into the
    once-per-chunk scale conversion.
    """
    comptime extra = 14 if folded else 0
    var scales: StaticTuple[
        SIMD[.float16, HVX_FP16_VECTOR_LEN],
        NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK,
    ]
    comptime if no_scale_build:
        # Diagnostic only (values are wrong): four runtime-opaque splats, so
        # the scale multiply survives but the E8M0 conversion and the
        # duplication permute do not.
        var w = src.unsafe_bitcast[UInt16]().unsafe_load[width=4](0)
        scales = StaticTuple[
            SIMD[.float16, HVX_FP16_VECTOR_LEN],
            NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK,
        ](
            SIMD[.float16, HVX_FP16_VECTOR_LEN](bitcast[.float16](w[0])),
            SIMD[.float16, HVX_FP16_VECTOR_LEN](bitcast[.float16](w[1])),
            SIMD[.float16, HVX_FP16_VECTOR_LEN](bitcast[.float16](w[2])),
            SIMD[.float16, HVX_FP16_VECTOR_LEN](bitcast[.float16](w[3])),
        )
    elif fast_swizzle:
        scales = _swizzle_fp16_scales_shuffle(
            _e8m0_to_fp16_scaled[extra](
                src.unsafe_load[width=HVX_VECTOR_SIZE]()
            )
        )
    else:
        scales = swizzle_fp16_scales(
            _e8m0_to_fp16_scaled[extra](
                src.unsafe_load[width=HVX_VECTOR_SIZE]()
            )
        )

    var src_fp16_idx = HVX_FP16_VECTOR_LEN
    var dst_idx = 0
    comptime for i in range(NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK):
        comptime for j in range(NUM_PACKS_PER_SWIZZLED_HVX_VEC):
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
                var result: SIMD[.float16, HVX_FP16_VECTOR_LEN]
                comptime if folded:
                    result = unpacked_fp16[k] * scales[i]
                else:
                    result = (
                        unpacked_fp16[k]
                        * SIMD[.float16, HVX_FP16_VECTOR_LEN](1 << 14)
                        * scales[i]
                    )

                comptime if aligned_store:
                    dst.unsafe_store[
                        width=HVX_FP16_VECTOR_LEN, alignment=HVX_VECTOR_SIZE
                    ](dst_idx, result)
                else:
                    dst.unsafe_store[width=HVX_FP16_VECTOR_LEN](dst_idx, result)
                dst_idx += HVX_FP16_VECTOR_LEN


@inline(.always)
def _decompress_chunk_ablate[
    stage: Int
](dst: Pointer[Float16, MutAnyOrigin], src: Pointer[UInt8, MutAnyOrigin],):
    """Cost attribution, NOT a correct decompress.

    stage=0: the load/store skeleton only (3 loads and 8 stores per pack).
    stage=1: skeleton plus `unpack_vecs`, no scale multiply at all.
    """
    var src_fp16_idx = HVX_FP16_VECTOR_LEN
    var dst_idx = 0
    comptime for i in range(NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK):
        comptime for j in range(NUM_PACKS_PER_SWIZZLED_HVX_VEC):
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

            comptime if stage == 0:
                comptime for k in range(NUM_OUTPUT_HVX_VECS_PER_PACK):
                    dst.unsafe_store[width=HVX_FP16_VECTOR_LEN](
                        dst_idx,
                        bitcast[.float16, HVX_FP16_VECTOR_LEN](
                            src_vecs[k % NUM_INPUT_HVX_VECS_PER_PACK]
                        ),
                    )
                    dst_idx += HVX_FP16_VECTOR_LEN
            else:
                var unpacked_fp16 = unpack_vecs(src_vecs)
                comptime for k in range(NUM_OUTPUT_HVX_VECS_PER_PACK):
                    dst.unsafe_store[width=HVX_FP16_VECTOR_LEN](
                        dst_idx, unpacked_fp16[k]
                    )
                    dst_idx += HVX_FP16_VECTOR_LEN


@inline(.always)
def _decompress_one[
    variant: Int
](dst: Pointer[Float16, MutAnyOrigin], src: Pointer[UInt8, MutAnyOrigin],):
    comptime if variant == 0:
        decompress_mxfp6_chunk_to_fp16_kernel(dst, src)
    elif variant == 1:
        _decompress_chunk_local[False](dst, src)
    elif variant == 2:
        _decompress_chunk_local[True](dst, src)
    elif variant == 3:
        _decompress_chunk_ablate[0](dst, src)
    elif variant == 4:
        _decompress_chunk_ablate[1](dst, src)
    elif variant == 6:
        _decompress_chunk_local[True, False, True](dst, src)
    elif variant == 7:
        _decompress_chunk_local[True, True](dst, src)
    elif variant == 8:
        _decompress_chunk_local[False, True](dst, src)


# ===----------------------------------------------------------------------=== #
# Device kernels
# ===----------------------------------------------------------------------=== #


def _kern_decompress[
    variant: Int
](
    src_ddr: Pointer[UInt8, MutUnsafeAnyOrigin],
    dst_ddr: Pointer[Float16, MutUnsafeAnyOrigin],
):
    """Correctness vehicle: decompress every chunk straight to DDR."""
    var thread_id = UInt32(npu_thread_idx())
    if thread_id == UInt32(0):
        for c in range(NUM_CHUNKS):
            _decompress_one[variant](
                dst_ddr.unsafe_offset(c * CHUNK_ELEMS).as_unsafe_any_origin(),
                src_ddr.unsafe_offset(c * CHUNK_BYTES).as_unsafe_any_origin(),
            )
    _ = hmx_sync_hvx_and_dma_threads(thread_id)


def _kern_bench[
    variant: Int, nthreads: Int, iters: Int = ITERS
](
    src_ddr: Pointer[UInt8, MutUnsafeAnyOrigin],
    stats_ddr: Pointer[UInt64, MutUnsafeAnyOrigin],
):
    """Timed VTCM -> VTCM repeat of the chunk decompress, no DMA inside."""
    var vtcm_base_ptr = qshim_get_base_vtcm_addr()
    var src_vtcm = Pointer[UInt8, MutUnsafeAnyOrigin](
        unsafe_from_address=align_up(Int(vtcm_base_ptr), Int(HVX_VECTOR_SIZE))
    )
    var dst_vtcm = (
        src_vtcm.unsafe_offset(align_up(SRC_BYTES, Int(HVX_VECTOR_SIZE)))
    ).unsafe_bitcast[Float16]()

    var thread_id = UInt32(npu_thread_idx())
    if thread_id == DMA_THREAD:
        var h = DMAOps.submit_linear(
            thread_id, src_ddr, UInt32(SRC_BYTES), src_vtcm, True, 0
        )
        _ = DMAOps.wait(h)
    _ = hmx_sync_hvx_and_dma_threads(thread_id)

    var tid = Int(thread_id)
    if tid < nthreads:
        # Two output buffers per thread: the timed loop alternates between
        # them and reads back from the one written by the previous
        # iteration, so no store can be sunk out of the loop.
        var my_dst = dst_vtcm.unsafe_offset(tid * 2 * CHUNK_ELEMS)
        comptime if variant != 5:
            _decompress_one[variant](
                my_dst.as_unsafe_any_origin(), src_vtcm.as_unsafe_any_origin()
            )
            _decompress_one[variant](
                my_dst.unsafe_offset(CHUNK_ELEMS).as_unsafe_any_origin(),
                src_vtcm.as_unsafe_any_origin(),
            )

        var acc: UInt64 = 0
        var start = get_cyclecount()
        for i in range(iters):
            var half = i & 1
            comptime if variant != 5:
                _decompress_one[variant](
                    my_dst.unsafe_offset(
                        half * CHUNK_ELEMS
                    ).as_unsafe_any_origin(),
                    (
                        src_vtcm.unsafe_offset(
                            (i & (NUM_CHUNKS - 1)) * CHUNK_BYTES
                        )
                    ).as_unsafe_any_origin(),
                )
            acc ^= UInt64(
                my_dst.unsafe_offset((1 - half) * CHUNK_ELEMS)
                .unsafe_bitcast[UInt16]()
                .unsafe_offset((i * 37) & (CHUNK_ELEMS - 1))[]
            )
        var end = get_cyclecount()
        stats_ddr.unsafe_offset(tid * 2)[] = end - start
        stats_ddr.unsafe_offset(tid * 2 + 1)[] = acc
    _ = hmx_sync_hvx_and_dma_threads(thread_id)


# ===----------------------------------------------------------------------=== #
# Host helpers
# ===----------------------------------------------------------------------=== #


def _next_rand(mut rng: UInt32) -> UInt32:
    rng ^= rng << 13
    rng ^= rng >> 17
    rng ^= rng << 5
    return rng


def _grid_times_pow2(code: Int, e2: Int) -> Float16:
    """E2M3 grid value of `code` times `2 ** e2`, rounded once to fp16."""
    var s = code >> 5
    var e = (code >> 3) & 3
    var m = code & 7
    var v: Float32
    if e == 0:
        v = Float32(m) / 8.0
    else:
        v = exp2(Float32(e - 1)) * (1.0 + Float32(m) / 8.0)
    if s != 0:
        v = -v
    return Float16(v * exp2(Float32(e2)))


def main() raises:
    var codes = List(length=DST_ELEMS, fill=UInt8(0))
    var scale_x = List(length=NUM_CHUNKS * CHUNK_SCALES, fill=UInt8(0))
    var e2m3 = List(length=CHUNK_ELEMS, fill=UInt8(0))
    var src_host = List(length=SRC_BYTES, fill=UInt8(0))
    var ref_host = List(length=DST_ELEMS, fill=Float16(0))
    var out_host = List(length=DST_ELEMS, fill=Float16(0))
    var base_host = List(length=DST_ELEMS, fill=Float16(0))
    var stats_host = List(length=NUM_STATS, fill=UInt64(0))

    # ---- test data, indexed by (row, k) ---------------------------------
    var rng: UInt32 = 0x1234567
    for c in range(NUM_CHUNKS):
        for row in range(TILE_ROWS):
            for kl in range(CHUNK_K):
                var pos = 64 * (kl // 2) + 2 * row + (kl % 2)
                codes[c * CHUNK_ELEMS + pos] = UInt8(_next_rand(rng) & 63)
        for g in range(CHUNK_K // 32):
            for row in range(TILE_ROWS):
                scale_x[c * CHUNK_SCALES + 32 * g + row] = UInt8(
                    SCALE_X_LO
                    + Int(_next_rand(rng) % UInt32(SCALE_X_HI - SCALE_X_LO + 1))
                )

    # Coverage: every code value must reach every one of the 8 pack slots,
    # and every scale byte in the window must appear. The `res[6]`
    # exponent-bit placement is only exercised if slot 6 sees all 64 codes.
    var slot_seen = List(length=8 * 64, fill=UInt8(0))
    for c in range(NUM_CHUNKS):
        for p in range(CHUNK_ELEMS):
            var slot = (p // 64) % 8
            slot_seen[slot * 64 + Int(codes[c * CHUNK_ELEMS + p])] = 1
    var missing = 0
    for i in range(8 * 64):
        if slot_seen[i] == 0:
            missing += 1
    if missing != 0:
        raise Error("test data does not cover every (slot, code) pair")
    var x_seen = List(length=256, fill=UInt8(0))
    for i in range(NUM_CHUNKS * CHUNK_SCALES):
        x_seen[Int(scale_x[i])] = 1
    for x in range(SCALE_X_LO, SCALE_X_HI + 1):
        if x_seen[x] == 0:
            raise Error("test data does not cover every scale byte")

    # ---- pack (host, via the shipped packer) ----------------------------
    for c in range(NUM_CHUNKS):
        for p in range(CHUNK_ELEMS):
            e2m3[p] = codes[c * CHUNK_ELEMS + p] << 2
        for s in range(CHUNK_SCALES):
            src_host[c * CHUNK_BYTES + s] = scale_x[c * CHUNK_SCALES + s]
        pack_mxfp6_elements[CHUNK_ELEMS](
            e2m3.unsafe_ptr(),
            src_host.unsafe_ptr()
            .unsafe_offset(c * CHUNK_BYTES)
            .unsafe_offset(CHUNK_SCALES),
        )

    # ---- reference, from the claimed (row, k) -> position mapping -------
    for c in range(NUM_CHUNKS):
        for row in range(TILE_ROWS):
            for kl in range(CHUNK_K):
                var pos = 64 * (kl // 2) + 2 * row + (kl % 2)
                var x = Int(scale_x[c * CHUNK_SCALES + 32 * (kl // 32) + row])
                ref_host[c * CHUNK_ELEMS + pos] = _grid_times_pow2(
                    Int(codes[c * CHUNK_ELEMS + pos]), x - 127
                )

    var ctx = DeviceContext.qaic()
    var src_d = ctx.enqueue_create_buffer[.uint8](SRC_BYTES)
    var dst_d = ctx.enqueue_create_buffer[.float16](DST_ELEMS)
    var stats_d = ctx.enqueue_create_buffer[.uint64](NUM_STATS)
    ctx.enqueue_copy(src_d, src_host)
    ctx.synchronize()

    var src_ptr = src_d.unsafe_ptr().as_unsafe_any_origin()
    var dst_ptr = dst_d.unsafe_ptr().as_unsafe_any_origin()
    var stats_ptr = stats_d.unsafe_ptr().as_unsafe_any_origin()

    @__allow_legacy_any_origin_fields
    def kern_dec0() {var src_ptr, var dst_ptr}:
        _kern_decompress[0](src_ptr, dst_ptr)

    var c_dec0 = ctx.compile_closure[type_of(kern_dec0)]()

    # ---- variant 0 vs the analytic reference ----------------------------
    ctx.enqueue_closure(c_dec0, kern_dec0, grid_dim=Dim(1), block_dim=Dim(0x1F))
    ctx.synchronize()
    ctx.enqueue_copy(base_host, dst_d)
    ctx.synchronize()

    var bad = 0
    var first_bad = -1
    for i in range(DST_ELEMS):
        if bitcast[.uint16](base_host[i]) != bitcast[.uint16](ref_host[i]):
            bad += 1
            if first_bad < 0:
                first_bad = i
    print("layout check: elements", DST_ELEMS, "mismatches", bad)
    if bad != 0:
        print("  first mismatch at", first_bad)
        print(
            "  got",
            base_host[first_bad],
            "want",
            ref_host[first_bad],
        )
        raise Error("element order / scale mapping does not match the claim")

    # ---- every correct variant vs variant 0, bit for bit ----------------
    comptime CORRECT_VARIANTS = (1, 2, 7, 8)
    comptime for vi in range(4):
        comptime v = CORRECT_VARIANTS[vi]

        @__allow_legacy_any_origin_fields
        def kern_dec() {var src_ptr, var dst_ptr}:
            _kern_decompress[v](src_ptr, dst_ptr)

        var c_dec = ctx.compile_closure[type_of(kern_dec)]()
        ctx.enqueue_closure(
            c_dec, kern_dec, grid_dim=Dim(1), block_dim=Dim(0x1F)
        )
        ctx.synchronize()
        ctx.enqueue_copy(out_host, dst_d)
        ctx.synchronize()
        var diff = 0
        for i in range(DST_ELEMS):
            if bitcast[.uint16](out_host[i]) != bitcast[.uint16](base_host[i]):
                diff += 1
        print("variant", v, "vs variant 0: differing elements", diff)
        if diff != 0:
            raise Error("variant is not bit-identical to the shipped kernel")

    # ---- timing ---------------------------------------------------------
    print("")
    print("variant threads cycles/chunk cycles/vec in-B/cyc out-B/cyc")
    comptime for nt in range(2):
        comptime nthreads = 1 if nt == 0 else 4
        comptime for v in range(9):

            @__allow_legacy_any_origin_fields
            def kern_bench() {var src_ptr, var stats_ptr}:
                _kern_bench[v, nthreads](src_ptr, stats_ptr)

            var compiled = ctx.compile_closure[type_of(kern_bench)]()
            var best: UInt64 = 0xFFFFFFFFFFFFFFFF
            var guard_value: UInt64 = 0
            for _ in range(5):
                ctx.enqueue_closure(
                    compiled,
                    kern_bench,
                    grid_dim=Dim(1),
                    block_dim=Dim(0x1F),
                )
                ctx.synchronize()
                ctx.enqueue_copy(stats_host, stats_d)
                ctx.synchronize()
                if stats_host[0] < best:
                    best = stats_host[0]
                guard_value = stats_host[1]
            comptime if v != 5:
                if guard_value == 0:
                    raise Error("DCE guard_value tripped (checksum == 0)")
            var cyc_per_chunk = Float64(best) / Float64(ITERS)
            print(
                v,
                nthreads,
                cyc_per_chunk,
                cyc_per_chunk / 64.0,
                Float64(CHUNK_BYTES) / cyc_per_chunk,
                Float64(CHUNK_ELEMS * 2) / cyc_per_chunk,
            )

    # ---- cycle -> wall-clock calibration --------------------------------
    # Two run lengths of the same kernel: the slope of host wall time against
    # device cycles removes launch overhead and gives the counter frequency.
    @__allow_legacy_any_origin_fields
    def kern_cal_short() {var src_ptr, var stats_ptr}:
        _kern_bench[0, 1, ITERS](src_ptr, stats_ptr)

    @__allow_legacy_any_origin_fields
    def kern_cal_long() {var src_ptr, var stats_ptr}:
        _kern_bench[0, 1, 8 * ITERS](src_ptr, stats_ptr)

    var c_cal_s = ctx.compile_closure[type_of(kern_cal_short)]()
    var c_cal_l = ctx.compile_closure[type_of(kern_cal_long)]()

    var ns_short: Int = 0
    var ns_long: Int = 0
    var cyc_short: UInt64 = 0
    var cyc_long: UInt64 = 0
    for r in range(5):
        var t0 = perf_counter_ns()
        ctx.enqueue_closure(
            c_cal_s, kern_cal_short, grid_dim=Dim(1), block_dim=Dim(0x1F)
        )
        ctx.synchronize()
        var t1 = perf_counter_ns()
        ctx.enqueue_copy(stats_host, stats_d)
        ctx.synchronize()
        var s_cyc = stats_host[0]
        var t2 = perf_counter_ns()
        ctx.enqueue_closure(
            c_cal_l, kern_cal_long, grid_dim=Dim(1), block_dim=Dim(0x1F)
        )
        ctx.synchronize()
        var t3 = perf_counter_ns()
        ctx.enqueue_copy(stats_host, stats_d)
        ctx.synchronize()
        var l_cyc = stats_host[0]
        if r == 0 or Int(t1 - t0) < ns_short:
            ns_short = Int(t1 - t0)
            cyc_short = s_cyc
        if r == 0 or Int(t3 - t2) < ns_long:
            ns_long = Int(t3 - t2)
            cyc_long = l_cyc
    var ghz = Float64(cyc_long - cyc_short) / Float64(ns_long - ns_short)
    print("")
    print(
        "calibration: short",
        cyc_short,
        "cyc /",
        ns_short,
        "ns; long",
        cyc_long,
        "cyc /",
        ns_long,
        "ns",
    )
    print("counter frequency (GHz):", ghz)

    # The kernels reach the device buffers through pointers that don't keep
    # them alive, and the host list's last use is an async copy; keep them all
    # alive past the sync.
    _ = src_host^
    _ = src_d^
    _ = dst_d^
    _ = stats_d^
