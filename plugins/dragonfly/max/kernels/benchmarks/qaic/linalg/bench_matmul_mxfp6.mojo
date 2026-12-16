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
"""`b_packed` (fp16 tile-major crouton) vs `b_mxfp6` (MXFP6-compressed
tile-major grid) — memory-copy / unpack / compute comparison for the same
HMX matmul, matching `matmul_universal_impl.mojo`'s two B-source modes.

Two measurements per shape:

  1. Per-tile ablation (`_ablate_*_tile`, see `_run_ablation`): cycle-counted
     DMA-only vs DMA+unpack at the production (KC, NC) tile shape, for both
     the fp16 tile (no unpack) and the MXFP6 tile (HVX chunk-decompress).
     Each stage XOR-folds its landed VTCM tile into a DDR word so a
     DMA/decompress the compiler eliminated shows up as a checksum of 0.
  2. End-to-end kernel timing (`matmul_universal_combined_kernel[b_packed=
     True]` vs `[b_mxfp6=True]`): host wall-clock median over repeated
     enqueue+synchronize cycles. Each mode gets its OWN fresh
     `DeviceContext` — reusing one across two different comptime
     specializations of this kernel fails enqueue (see
     `test_matmul_mxfp6.mojo`'s device-context-reuse comment).

The fp16 packed-crouton grid used as both the `b_packed=True` input and the
MXFP6-compression source is built via the PRODUCTION `b_auto_prepack=True`
path (`matmul_universal.mojo`'s in-kernel cross-NSP prepack), not a
test-only helper, and is checked against the CPU reference before reuse.

Correctness (`b_mxfp6` vs `b_packed`, both against a CPU fp32 reference) is
checked before ANY timing, at every shape — a wrong kernel reports nothing.
"""
from std.math import ceildiv, align_up
from std.memory import AddressSpace
from std.time import perf_counter_ns
from max.gpu.host import Dim
from std.sys import inlined_assembly
from layout import TileTensor, row_major
from linalg.matmul import matmul as max_matmul

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.matmul.matmul_hmx import get_matmul_params_generic
from builtin_kernels.qaic.matmul.adapter import matmul_universal_combined_kernel
from builtin_kernels.qaic.matmul.matmul_universal import MATMUL_GENERIC_KIND
from builtin_kernels.qaic.matmul.matmul_smem_alloc import (
    generic_b_scratch_elems,
    MatmulGenericVtcm,
)
from builtin_kernels.qaic.matmul.epilogue import (
    EpilogueStore,
    matmul_no_epilogue,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES
from qaic_std.dma import DMAOps
from builtin_kernels.qaic.mxfp6 import (
    compress_fp16_d32_weights_tensor_to_mxfp6,
    decompress_tensor_mxfp6_to_fp16_multi_thread_kernel,
    get_compressed_tensor_size,
)
from qaic_std.hmx import (
    hmx_sync_hvx_and_dma_threads,
    hmx_sync_hvx_and_hmx_threads,
    hmx_crouton_matmul_16b,
    hmx_matmul_bias_init_16b,
)
from qaic_std.qshim import qshim_get_base_vtcm_addr
from qaic_std.target import npu_thread_idx, HVX_VECTOR_SIZE

comptime dtype = DType.float16
comptime HMX_M: Int = 32
comptime NUM_CORES: Int = DRAGONFLY_NUM_CORES
comptime DMA_THREAD: UInt32 = 4
comptime STATS_WORDS: Int = 2  # [0]=cycles, [1]=XOR-fold checksum (DCE guard)


def _rand_fp16(mut rng: UInt32) -> Float16:
    rng ^= rng << 13
    rng ^= rng >> 17
    rng ^= rng << 5
    return Float16((Float64(rng & 0xFFFF) / 65536.0 * 2.0 - 1.0) * 0.5)


@inline(.always)
def get_cyclecount() -> UInt64:
    """Hexagon global cycle counter (`c15:14`), read via inline assembly."""
    return inlined_assembly[
        "$0=c15:14", UInt64, constraints="=r", has_side_effect=True
    ]()


def run_max_matmul(
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    B: Pointer[Float16, MutUnsafeAnyOrigin],
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    M: Int,
    K: Int,
    N: Int,
) raises:
    """CPU reference: C[M,N] = A[M,K] @ B[K,N] (row-major, b_transposed=False).
    """
    max_matmul(
        TileTensor(C, row_major(M, N)),
        TileTensor(A, row_major(M, K)),
        TileTensor(B, row_major(K, N)),
    )


# ===----------------------------------------------------------------------=== #
# Per-tile ablation: DMA-only vs DMA+unpack, for one representative (KC, NC)
# tile of each format, cycle-counted on the DMA/HMX thread (thread 4) that
# actually does the work.
# ===----------------------------------------------------------------------=== #


def _ablate_mxfp6_tile[
    KC: Int, NC: Int, stage: Int
](
    src_ddr: Pointer[UInt8, MutUnsafeAnyOrigin],
    stats_ddr: Pointer[UInt64, MutUnsafeAnyOrigin],
):
    """stage=0: DMA-only (compressed tile, DDR -> VTCM). stage=1: DMA then
    HVX decompress to fp16 in VTCM (matches `_decompress_mxfp6_b_tile_generic`
    minus the runtime-KC/NC fiber-splitting -- KC/NC are comptime here, so
    this calls the single-shot multi-thread kernel directly)."""
    comptime tile_bytes = get_compressed_tensor_size(1, NC, KC)

    var vtcm_base_ptr = qshim_get_base_vtcm_addr()
    var vtcm_base = Pointer[UInt8, MutUnsafeAnyOrigin](
        unsafe_from_address=align_up(Int(vtcm_base_ptr), Int(HVX_VECTOR_SIZE))
    )
    var src_vtcm = vtcm_base
    var dst_vtcm = src_vtcm.unsafe_offset(tile_bytes).unsafe_bitcast[Float16]()

    var thread_id = UInt32(npu_thread_idx())
    var start: UInt64 = 0
    if thread_id == DMA_THREAD:
        start = get_cyclecount()
        var h = DMAOps.submit_linear(
            thread_id, src_ddr, UInt32(tile_bytes), src_vtcm, True, 0
        )
        _ = DMAOps.wait(h)
    _ = hmx_sync_hvx_and_dma_threads(thread_id)  # DMA landed for every thread

    comptime if stage >= 1:
        if thread_id != DMA_THREAD:
            decompress_tensor_mxfp6_to_fp16_multi_thread_kernel[1, NC, KC, 4](
                dst_vtcm, src_vtcm
            )
        _ = hmx_sync_hvx_and_dma_threads(thread_id)  # decompress landed

    if thread_id == DMA_THREAD:
        var end = get_cyclecount()
        stats_ddr.unsafe_offset(0)[] = end - start
        # DCE guard: fold whichever buffer this stage actually produced.
        var acc: UInt64 = 0
        comptime if stage >= 1:
            var p = dst_vtcm.unsafe_bitcast[UInt16]()
            for i in range(0, KC * NC, 997):
                acc ^= UInt64(p.unsafe_offset(i)[])
        else:
            for i in range(0, Int(tile_bytes), 997):
                acc ^= UInt64(src_vtcm.unsafe_offset(i)[])
        stats_ddr.unsafe_offset(1)[] = acc
    _ = hmx_sync_hvx_and_dma_threads(thread_id)


def _ablate_fp16_tile[
    KC: Int, NC: Int
](
    src_ddr: Pointer[UInt8, MutUnsafeAnyOrigin],
    stats_ddr: Pointer[UInt64, MutUnsafeAnyOrigin],
):
    """DMA-only ablation for the fp16 packed-crouton tile: there is no unpack
    stage on this path (the crouton bytes feed HMX directly), so this DMA is
    also, trivially, the "full" per-tile memory cost for the b_packed side."""
    comptime tile_bytes = KC * NC * 2

    var vtcm_base_ptr = qshim_get_base_vtcm_addr()
    var dst_vtcm = Pointer[UInt8, MutUnsafeAnyOrigin](
        unsafe_from_address=align_up(Int(vtcm_base_ptr), Int(HVX_VECTOR_SIZE))
    )

    var thread_id = UInt32(npu_thread_idx())
    if thread_id == DMA_THREAD:
        var start = get_cyclecount()
        var h = DMAOps.submit_linear(
            thread_id, src_ddr, UInt32(tile_bytes), dst_vtcm, True, 0
        )
        _ = DMAOps.wait(h)
        var end = get_cyclecount()
        stats_ddr.unsafe_offset(0)[] = end - start
        var acc: UInt64 = 0
        for i in range(0, Int(tile_bytes), 997):
            acc ^= UInt64(dst_vtcm.unsafe_offset(i)[])
        stats_ddr.unsafe_offset(1)[] = acc
    _ = hmx_sync_hvx_and_dma_threads(thread_id)


def _ablate_compute_tile[
    MC: Int, KC: Int, NC: Int
](
    a_src_ddr: Pointer[UInt8, MutUnsafeAnyOrigin],
    b_src_ddr: Pointer[UInt8, MutUnsafeAnyOrigin],
    stats_ddr: Pointer[UInt64, MutUnsafeAnyOrigin],
):
    """Pure-compute ablation: times ONLY the HMX matmul instruction pair
    (`hmx_matmul_bias_init_16b` + `hmx_crouton_matmul_16b`) for one
    (MC, KC, NC) tile -- the same call `run_matmul_generic_batch` issues at
    matmul_universal_impl.mojo:1125-1154 -- against VTCM-resident crouton
    data filled by DMA *before* the timed window (HMX MAC latency is
    fixed-cycle, not data-dependent, so the fill content doesn't matter).

    This number is the SAME for `b_packed` and `b_mxfp6` by construction:
    `vtcm.Bc_crouton` is the matmul's RHS operand in both cases (fed
    directly for `b_packed`, written by the HVX decompress for `b_mxfp6`)
    -- the HMX instruction doesn't know or care how those bytes arrived. So
    "compute" is measured once and reused for both columns below.
    """
    comptime a_bytes = MC * KC * 2
    comptime b_bytes = KC * NC * 2

    var vtcm = MatmulGenericVtcm(MC, KC, NC, 1)
    var thread_id = UInt32(npu_thread_idx())

    # Fill the matmul's real operand buffers via DMA, OUTSIDE the timed
    # window below.
    if thread_id == DMA_THREAD:
        var ha = DMAOps.submit_linear(
            thread_id, a_src_ddr, UInt32(a_bytes), vtcm.Ac_crouton, True, 0
        )
        _ = DMAOps.wait(ha)
        var hb = DMAOps.submit_linear(
            thread_id, b_src_ddr, UInt32(b_bytes), vtcm.Bc_crouton, True, 0
        )
        _ = DMAOps.wait(hb)
    _ = hmx_sync_hvx_and_dma_threads(thread_id)

    if (
        thread_id == DMA_THREAD
    ):  # the HMX thread on this target, see module KB note
        var dims = vtcm.dims

        var start = get_cyclecount()
        _ = hmx_matmul_bias_init_16b()
        _ = hmx_crouton_matmul_16b(
            vtcm.Cc_crouton,
            vtcm.Ac_crouton,
            vtcm.Bc_crouton,
            Pointer(to=dims),
            clear_acc=True,
            write_dst=True,
        )
        var end = get_cyclecount()
        stats_ddr.unsafe_offset(0)[] = end - start
        var acc: UInt64 = 0
        var cp = vtcm.Cc_crouton.unsafe_bitcast[UInt16]()
        for i in range(0, MC * NC, 997):
            acc ^= UInt64(cp.unsafe_offset(i)[])
        stats_ddr.unsafe_offset(1)[] = acc
    _ = hmx_sync_hvx_and_hmx_threads(thread_id)


def _run_ablation[
    MC: Int, KC: Int, NC: Int
](
    ctx: DeviceContext,
    mxfp6_tile_host: Pointer[UInt8, MutUnsafeAnyOrigin],
) raises -> Tuple[UInt64, UInt64, UInt64, UInt64]:
    """Returns (fp16 DMA-only cycles, mxfp6 DMA-only cycles, mxfp6 DMA+unpack
    cycles, compute-only cycles) for tile 0, each the min of 5 repeats."""
    comptime tile_bytes_mxfp6 = get_compressed_tensor_size(1, NC, KC)
    comptime tile_bytes_fp16 = KC * NC * 2
    comptime a_bytes = MC * KC * 2

    var fp16_tile_host = List(
        length=tile_bytes_fp16,
        fill_with=lambda (i: Int) -> UInt8: UInt8(i & 0xFF),
    )
    var a_tile_host = List(
        length=a_bytes,
        fill_with=lambda (i: Int) -> UInt8: UInt8((i * 7) & 0xFF),
    )

    var fp16_src_d = ctx.enqueue_create_buffer[.uint8](tile_bytes_fp16)
    var mxfp6_src_d = ctx.enqueue_create_buffer[.uint8](tile_bytes_mxfp6)
    var a_src_d = ctx.enqueue_create_buffer[.uint8](a_bytes)
    var stats_d = ctx.enqueue_create_buffer[.uint64](STATS_WORDS)
    ctx.enqueue_copy(fp16_src_d, fp16_tile_host)
    ctx.enqueue_copy(mxfp6_src_d, mxfp6_tile_host)
    ctx.enqueue_copy(a_src_d, a_tile_host)
    ctx.synchronize()
    var stats_host = List(length=STATS_WORDS, fill=UInt64(0))

    var fp16_ptr = fp16_src_d.unsafe_ptr().as_unsafe_any_origin()
    var mxfp6_ptr = mxfp6_src_d.unsafe_ptr().as_unsafe_any_origin()
    var a_ptr = a_src_d.unsafe_ptr().as_unsafe_any_origin()
    var stats_ptr = stats_d.unsafe_ptr().as_unsafe_any_origin()

    var fp16_best: UInt64 = 0xFFFFFFFFFFFFFFFF
    var mxfp6_dma_best: UInt64 = 0xFFFFFFFFFFFFFFFF
    var mxfp6_full_best: UInt64 = 0xFFFFFFFFFFFFFFFF
    var compute_best: UInt64 = 0xFFFFFFFFFFFFFFFF

    # Compile each ablation kernel ONCE and reuse the compiled handle across
    # all 5 reps -- recompiling per rep exhausts the device's JIT-image
    # slots across a 4-shape sweep (matches `_launch_matmul`'s compile-once
    # pattern).
    @__allow_legacy_any_origin_fields
    def kern_fp16() {var fp16_ptr, var stats_ptr}:
        _ablate_fp16_tile[KC, NC](fp16_ptr, stats_ptr)

    @__allow_legacy_any_origin_fields
    def kern_dma() {var mxfp6_ptr, var stats_ptr}:
        _ablate_mxfp6_tile[KC, NC, 0](mxfp6_ptr, stats_ptr)

    @__allow_legacy_any_origin_fields
    def kern_full() {var mxfp6_ptr, var stats_ptr}:
        _ablate_mxfp6_tile[KC, NC, 1](mxfp6_ptr, stats_ptr)

    @__allow_legacy_any_origin_fields
    def kern_compute() {var a_ptr, var fp16_ptr, var stats_ptr}:
        # Reuses the fp16-pattern buffer as the (arbitrary-content, valid-
        # shape) B crouton operand -- compute timing does not depend on
        # which path the bytes came from, see _ablate_compute_tile's doc.
        _ablate_compute_tile[MC, KC, NC](a_ptr, fp16_ptr, stats_ptr)

    var compiled_fp16 = ctx.compile_closure[type_of(kern_fp16)]()
    var compiled_dma = ctx.compile_closure[type_of(kern_dma)]()
    var compiled_full = ctx.compile_closure[type_of(kern_full)]()
    var compiled_compute = ctx.compile_closure[type_of(kern_compute)]()

    for _ in range(5):
        ctx.enqueue_closure(
            compiled_fp16, kern_fp16, grid_dim=Dim(1), block_dim=Dim(0x1F)
        )
        ctx.synchronize()
        ctx.enqueue_copy(stats_host, stats_d)
        ctx.synchronize()
        if stats_host[0] < fp16_best:
            fp16_best = stats_host[0]
        if stats_host[1] == 0:
            raise Error(
                "fp16 DMA-only ablation DCE guard tripped (checksum==0)"
            )

        ctx.enqueue_closure(
            compiled_dma, kern_dma, grid_dim=Dim(1), block_dim=Dim(0x1F)
        )
        ctx.synchronize()
        ctx.enqueue_copy(stats_host, stats_d)
        ctx.synchronize()
        if stats_host[0] < mxfp6_dma_best:
            mxfp6_dma_best = stats_host[0]
        if stats_host[1] == 0:
            raise Error(
                "mxfp6 DMA-only ablation DCE guard tripped (checksum==0)"
            )

        ctx.enqueue_closure(
            compiled_full, kern_full, grid_dim=Dim(1), block_dim=Dim(0x1F)
        )
        ctx.synchronize()
        ctx.enqueue_copy(stats_host, stats_d)
        ctx.synchronize()
        if stats_host[0] < mxfp6_full_best:
            mxfp6_full_best = stats_host[0]
        if stats_host[1] == 0:
            raise Error(
                "mxfp6 DMA+unpack ablation DCE guard tripped (checksum==0)"
            )

        ctx.enqueue_closure(
            compiled_compute,
            kern_compute,
            grid_dim=Dim(1),
            block_dim=Dim(0x1F),
        )
        ctx.synchronize()
        ctx.enqueue_copy(stats_host, stats_d)
        ctx.synchronize()
        if stats_host[0] < compute_best:
            compute_best = stats_host[0]
        if stats_host[1] == 0:
            raise Error("compute-only ablation DCE guard tripped (checksum==0)")

    # The kernels reach the device buffers through pointers that don't keep
    # them alive, and the host lists' last use is an async copy; keep them all
    # alive past the sync.
    _ = fp16_tile_host^
    _ = a_tile_host^
    _ = fp16_src_d^
    _ = mxfp6_src_d^
    _ = a_src_d^
    _ = stats_d^
    return (fp16_best, mxfp6_dma_best, mxfp6_full_best, compute_best)


# ===----------------------------------------------------------------------=== #
# End-to-end kernel launch / timing helpers. Both b_packed and b_mxfp6 read
# the same shape of positional args into `matmul_universal_combined_kernel`;
# the only difference is which comptime B-source flag is set and what bytes
# back the (already-crouton or already-compressed) B_dev grid.
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct MatmulDimsI32(ImplicitlyCopyable, RegisterPassable):
    """The `matmul_universal_combined_kernel` positional-arg block, as `Int32`.
    """

    var M: Int32
    var K: Int32
    var N: Int32
    var M_pad: Int32
    var K_pad: Int32
    var N_pad: Int32
    var MC: Int32
    var KC: Int32
    var NC: Int32
    var num_cores: Int32


def _matmul_dims_i32[
    M: Int, K: Int, N: Int, MC: Int, KC: Int, NC: Int
]() -> MatmulDimsI32:
    comptime M_pad = ceildiv(M, HMX_M) * HMX_M
    comptime K_pad = ceildiv(K, HMX_M) * HMX_M
    comptime N_pad = ceildiv(N, HMX_M) * HMX_M
    return MatmulDimsI32(
        Int32(M),
        Int32(K),
        Int32(N),
        Int32(M_pad),
        Int32(K_pad),
        Int32(N_pad),
        Int32(MC),
        Int32(KC),
        Int32(NC),
        Int32(NUM_CORES),
    )


def _b_grid_bytes[K: Int, N: Int, KC: Int, NC: Int, b_mxfp6: Bool]() -> Int:
    """Total B-grid bytes for one (K, N) tile grid (MXFP6 or fp16 crouton)."""
    comptime K_pad = ceildiv(K, HMX_M) * HMX_M
    comptime N_pad = ceildiv(N, HMX_M) * HMX_M
    comptime num_tiles = (K_pad // KC) * ceildiv(N_pad, NC)
    return num_tiles * (
        get_compressed_tensor_size(1, NC, KC) if b_mxfp6 else KC * NC * 2
    )


def _launch_matmul[
    M: Int,
    K: Int,
    N: Int,
    MC: Int,
    KC: Int,
    NC: Int,
    b_mxfp6: Bool,
    timed: Bool,
    EpiType: RegisterPassable
    & ImplicitlyCopyable
    & def[w: SIMDLength, ot: DType](Int, Int, SIMD[ot, w]) -> SIMD[ot, w],
](
    A: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    B_grid: Pointer[UInt8, MutUnsafeAnyOrigin],
    epilogue: EpiType,
    C_out: Optional[Pointer[Scalar[dtype], MutUnsafeAnyOrigin]] = None,
    num_iters: Int = 0,
) raises -> Float64:
    """Shared b_packed/b_mxfp6 launch core; `timed` picks single-shot vs. warmup+median.
    """
    var b_grid_bytes = _b_grid_bytes[K, N, KC, NC, b_mxfp6]()

    with DeviceContext.qaic() as ctx:
        var A_d = ctx.enqueue_create_buffer[dtype](M * K)
        var C_d = ctx.enqueue_create_buffer[dtype](M * N)
        var B_d = ctx.enqueue_create_buffer[.uint8](b_grid_bytes)
        ctx.enqueue_copy(A_d, A)
        ctx.enqueue_copy(B_d, B_grid)
        ctx.synchronize()

        var a_ptr = (
            A_d.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin()
        )
        var c_ptr = (
            C_d.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin()
        )
        var b_ptr = B_d.unsafe_ptr().as_unsafe_any_origin()
        var dims = _matmul_dims_i32[M, K, N, MC, KC, NC]()
        var epi = epilogue
        comptime b_packed_flag = not b_mxfp6

        @__allow_legacy_any_origin_fields
        def kern() {var a_ptr, var b_ptr, var c_ptr, var dims, var epi}:
            matmul_universal_combined_kernel[
                dtype,
                MATMUL_GENERIC_KIND,
                False,
                b_packed_flag,
                False,
                b_mxfp6,
            ](
                a_ptr,
                b_ptr,
                EpilogueStore(
                    c_ptr.unsafe_bitcast[Scalar[dtype]](),
                    Int(dims.M),
                    Int(dims.N),
                    epi,
                ),
                dims.M,
                dims.K,
                dims.N,
                dims.M_pad,
                dims.K_pad,
                dims.N_pad,
                dims.MC,
                dims.KC,
                dims.NC,
                dims.num_cores,
                Int32(0),
            )

        var compiled = ctx.compile_closure[type_of(kern)]()

        comptime if timed:
            for _ in range(3):  # warmup
                ctx.enqueue_closure(
                    compiled,
                    kern,
                    grid_dim=Dim(NUM_CORES),
                    block_dim=Dim(0x1F),
                )
            ctx.synchronize()

            var times = List(length=num_iters, fill=Float64(0))
            for it in range(num_iters):
                var t0 = perf_counter_ns()
                ctx.enqueue_closure(
                    compiled,
                    kern,
                    grid_dim=Dim(NUM_CORES),
                    block_dim=Dim(0x1F),
                )
                ctx.synchronize()
                var t1 = perf_counter_ns()
                times[it] = Float64(t1 - t0) / 1000.0  # ns -> us

            for i in range(1, num_iters):  # insertion sort -> median
                var key = times[i]
                var j = i - 1
                while j >= 0 and times[j] > key:
                    times[j + 1] = times[j]
                    j -= 1
                times[j + 1] = key
            var median = times[num_iters // 2]
            _ = A_d^
            _ = B_d^
            _ = C_d^
            return median
        else:
            ctx.enqueue_closure(
                compiled, kern, grid_dim=Dim(NUM_CORES), block_dim=Dim(0x1F)
            )
            ctx.synchronize()
            ctx.enqueue_copy(C_out.value(), C_d)
            ctx.synchronize()
            _ = A_d^
            _ = B_d^
            _ = C_d^
            return 0.0


def _run_prepack_once[
    M: Int,
    K: Int,
    N: Int,
    MC: Int,
    KC: Int,
    NC: Int,
    EpiType: RegisterPassable
    & ImplicitlyCopyable
    & def[w: SIMDLength, ot: DType](Int, Int, SIMD[ot, w]) -> SIMD[ot, w],
](
    A: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    B_raw: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    C_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    B_packed_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    scratch_elems: Int,
    epilogue: EpiType,
) raises:
    """Runs `matmul_universal_combined_kernel[b_auto_prepack=True]` once, producing `B_packed_out`.
    """
    with DeviceContext.qaic() as ctx:
        var A_d = ctx.enqueue_create_buffer[dtype](M * K)
        var B_d = ctx.enqueue_create_buffer[dtype](K * N)
        var C_d = ctx.enqueue_create_buffer[dtype](M * N)
        var Bscr_d = ctx.enqueue_create_buffer[dtype](scratch_elems)
        ctx.enqueue_copy(A_d, A)
        ctx.enqueue_copy(B_d, B_raw)
        ctx.synchronize()

        var a_ptr = (
            A_d.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin()
        )
        var b_ptr = (
            B_d.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin()
        )
        var c_ptr = (
            C_d.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin()
        )
        var bscr_ptr = (
            Bscr_d.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin()
        )
        var dims = _matmul_dims_i32[M, K, N, MC, KC, NC]()
        var epi = epilogue

        @__allow_legacy_any_origin_fields
        def kern() {
            var a_ptr, var b_ptr, var c_ptr, var bscr_ptr, var dims, var epi
        }:
            matmul_universal_combined_kernel[
                dtype,
                MATMUL_GENERIC_KIND,
                False,
                False,
                True,
                False,  # b_packed=False, b_auto_prepack=True
            ](
                a_ptr,
                b_ptr,
                EpilogueStore(
                    c_ptr.unsafe_bitcast[Scalar[dtype]](),
                    Int(dims.M),
                    Int(dims.N),
                    epi,
                ),
                dims.M,
                dims.K,
                dims.N,
                dims.M_pad,
                dims.K_pad,
                dims.N_pad,
                dims.MC,
                dims.KC,
                dims.NC,
                dims.num_cores,
                Int32(0),
                bscr_ptr,
            )

        ctx.enqueue_closure(
            ctx.compile_closure[type_of(kern)](),
            kern,
            grid_dim=Dim(NUM_CORES),
            block_dim=Dim(0x1F),
        )
        ctx.synchronize()
        ctx.enqueue_copy(C_out, C_d)
        ctx.enqueue_copy(B_packed_out, Bscr_d)
        ctx.synchronize()
        _ = A_d^
        _ = B_d^
        _ = C_d^
        _ = Bscr_d^


def _run_mxfp6_correctness_and_corruption_check[
    M: Int,
    K: Int,
    N: Int,
    MC: Int,
    KC: Int,
    NC: Int,
    EpiType: RegisterPassable
    & ImplicitlyCopyable
    & def[w: SIMDLength, ot: DType](Int, Int, SIMD[ot, w]) -> SIMD[ot, w],
](
    A: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    B_correct: Pointer[UInt8, MutUnsafeAnyOrigin],
    B_corrupt: Pointer[UInt8, MutUnsafeAnyOrigin],
    C_correct_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    C_corrupt_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    epilogue: EpiType,
) raises:
    """Runs the SAME `b_mxfp6=True` specialization TWICE against two
    different B buffers (the correct compressed grid, then a corrupted
    copy) on ONE `DeviceContext` with ONE compile. Safe because the
    closure's captured `b_ptr` VALUE never changes between the two launches
    -- only the device MEMORY behind it is overwritten via `enqueue_copy`
    between runs -- so this is one specialization launched twice, not two
    different specializations sharing a context (the pattern that breaks
    enqueue, see the module KB note). Also keeps the correctness and
    corruption checks under one `DeviceContext` instead of two, to stay
    under this device's per-process JIT-device budget across a 4-shape
    sweep with a growing number of ablation kernels."""
    var b_grid_bytes = _b_grid_bytes[K, N, KC, NC, True]()

    with DeviceContext.qaic() as ctx:
        var A_d = ctx.enqueue_create_buffer[dtype](M * K)
        var C_d = ctx.enqueue_create_buffer[dtype](M * N)
        var B_d = ctx.enqueue_create_buffer[.uint8](b_grid_bytes)
        ctx.enqueue_copy(A_d, A)
        ctx.enqueue_copy(B_d, B_correct)
        ctx.synchronize()

        var a_ptr = (
            A_d.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin()
        )
        var c_ptr = (
            C_d.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin()
        )
        var b_ptr = B_d.unsafe_ptr().as_unsafe_any_origin()
        var dims = _matmul_dims_i32[M, K, N, MC, KC, NC]()
        var epi = epilogue

        @__allow_legacy_any_origin_fields
        def kern() {var a_ptr, var b_ptr, var c_ptr, var dims, var epi}:
            matmul_universal_combined_kernel[
                dtype,
                MATMUL_GENERIC_KIND,
                False,
                False,
                False,
                True,
            ](
                a_ptr,
                b_ptr,
                EpilogueStore(
                    c_ptr.unsafe_bitcast[Scalar[dtype]](),
                    Int(dims.M),
                    Int(dims.N),
                    epi,
                ),
                dims.M,
                dims.K,
                dims.N,
                dims.M_pad,
                dims.K_pad,
                dims.N_pad,
                dims.MC,
                dims.KC,
                dims.NC,
                dims.num_cores,
                Int32(0),
            )

        var compiled = ctx.compile_closure[type_of(kern)]()

        # Run 1: correct compressed buffer.
        ctx.enqueue_closure(
            compiled, kern, grid_dim=Dim(NUM_CORES), block_dim=Dim(0x1F)
        )
        ctx.synchronize()
        ctx.enqueue_copy(C_correct_out, C_d)
        ctx.synchronize()

        # Run 2: overwrite the same device B buffer with the corrupted
        # bytes, relaunch the identical compiled kernel.
        ctx.enqueue_copy(B_d, B_corrupt)
        ctx.synchronize()
        ctx.enqueue_closure(
            compiled, kern, grid_dim=Dim(NUM_CORES), block_dim=Dim(0x1F)
        )
        ctx.synchronize()
        ctx.enqueue_copy(C_corrupt_out, C_d)
        ctx.synchronize()

        _ = A_d^
        _ = B_d^
        _ = C_d^


# ===----------------------------------------------------------------------=== #
# Per-shape driver: build data, check correctness, then measure.
# ===----------------------------------------------------------------------=== #


def _max_abs_diff[
    M: Int, N: Int, ptr_dtype: DType, cmp_dtype: DType
](
    got: ImmPointer[Scalar[ptr_dtype], _],
    want: ImmPointer[Scalar[ptr_dtype], _],
) -> Scalar[cmp_dtype]:
    """max(|got[i] - want[i]|) over M*N elements, compared at `cmp_dtype` precision.
    """
    var max_abs: Scalar[cmp_dtype] = 0
    for i in range(M * N):
        var d = abs(
            Scalar[cmp_dtype](got.unsafe_offset(i)[])
            - Scalar[cmp_dtype](want.unsafe_offset(i)[])
        )
        if d > max_abs:
            max_abs = d
    return max_abs


def _report_max_abs_diff[
    M: Int, N: Int, ptr_dtype: DType, cmp_dtype: DType
](
    got: ImmPointer[Scalar[ptr_dtype], _],
    want: ImmPointer[Scalar[ptr_dtype], _],
    tol: Scalar[cmp_dtype],
    label: String,
) -> Bool:
    """Prints `<label><max_abs_diff> (atol=<tol>) PASS|FAIL` and returns whether it passed.
    """
    var max_abs = _max_abs_diff[M, N, ptr_dtype, cmp_dtype](got, want)
    var ok = max_abs <= tol
    print(label, max_abs, " (atol=", tol, ") ", "PASS" if ok else "FAIL")
    return ok


def _bench_one[
    M: Int,
    K: Int,
    N: Int,
    MC: Int,
    KC: Int,
    NC: Int,
    EpiType: RegisterPassable
    & ImplicitlyCopyable
    & def[w: SIMDLength, ot: DType](Int, Int, SIMD[ot, w]) -> SIMD[ot, w],
](epilogue: EpiType) raises:
    comptime M_pad = ceildiv(M, HMX_M) * HMX_M
    comptime K_pad = ceildiv(K, HMX_M) * HMX_M
    comptime N_pad = ceildiv(N, HMX_M) * HMX_M
    comptime num_k_tiles = K_pad // KC
    comptime num_n_tiles = ceildiv(N_pad, NC)
    comptime num_tiles = num_k_tiles * num_n_tiles
    comptime N_D32 = NC // 32
    comptime K_D32 = KC * 32
    # NC >= 32 => get_num_scales_per_k_d32(NC, KC) == min(NC,32)*ceildiv(KC,32)
    # == 32 * (KC/32) == KC exactly, since KC is always an HMX_M=32 multiple
    # (matches matmul_universal_impl.mojo's `_decompress_mxfp6_b_tile_generic`
    # and test_matmul_mxfp6.mojo's identical derivation).
    comptime num_scales_per_k_d32 = KC
    comptime tile_compressed_bytes = get_compressed_tensor_size(1, NC, KC)
    comptime fp16_bytes = num_tiles * KC * NC * 2
    comptime mxfp6_bytes = num_tiles * tile_compressed_bytes
    comptime reduction_pct = Float64(mxfp6_bytes) / Float64(fp16_bytes) * 100.0
    comptime scratch_elems = generic_b_scratch_elems(
        KC, NC, num_n_tiles, num_k_tiles, NUM_CORES
    )

    print(
        "\n=== shape M=",
        M,
        " K=",
        K,
        " N=",
        N,
        " MC=",
        MC,
        " KC=",
        KC,
        " NC=",
        NC,
        " num_tiles=",
        num_tiles,
        " ===",
    )

    var p = get_matmul_params_generic[dtype](M_pad, N_pad, K_pad)
    if p.MC != MC or p.KC != KC or p.NC != NC:
        raise Error(
            "get_matmul_params_generic returned (MC="
            + String(p.MC)
            + ", KC="
            + String(p.KC)
            + ", NC="
            + String(p.NC)
            + ") -- update this shape's pinned (MC, KC, NC) to match"
        )

    # ---- Build A/B host data + CPU fp32 reference. ----
    var A = List(length=M * K, fill=Scalar[dtype](0))
    var B = List(length=K * N, fill=Scalar[dtype](0))
    var C_ref = List(length=M * N, fill=Scalar[dtype](0))
    var rng = UInt32(0xC0FFEE42)
    for i in range(M * K):
        A[i] = _rand_fp16(rng)
    for i in range(K * N):
        B[i] = _rand_fp16(rng)
    run_max_matmul(
        A.unsafe_ptr(),
        B.unsafe_ptr(),
        C_ref.unsafe_ptr(),
        M,
        K,
        N,
    )

    # ---- Data prep: build the fp16 crouton grid via the PRODUCTION
    # b_auto_prepack=True path (own scoped DeviceContext, destroyed before
    # any other specialization launches -- see module docstring). ----
    var B_packed_host = List(length=num_tiles * KC * NC, fill=Scalar[dtype](0))
    var C_prepack = List(length=M * N, fill=Scalar[dtype](0))
    _run_prepack_once[M, K, N, MC, KC, NC](
        A.unsafe_ptr(),
        B.unsafe_ptr(),
        C_prepack.unsafe_ptr(),
        B_packed_host.unsafe_ptr(),
        scratch_elems,
        epilogue,
    )

    var atol = Scalar[dtype](Float64(K) * 0.001)
    var prepack_ok = _report_max_abs_diff[M, N, dtype, dtype](
        C_prepack.unsafe_ptr(),
        C_ref.unsafe_ptr(),
        atol,
        "  correctness: b_auto_prepack vs CPU ref max_err=",
    )
    if not prepack_ok:
        raise Error(
            "b_auto_prepack correctness failed -- refusing to reuse its"
            " output as the b_packed baseline"
        )

    # ---- MXFP6-compress each now-verified tile (CPU, offline data prep). ----
    var B_mxfp6_host = List(length=mxfp6_bytes, fill=UInt8(0))
    for t in range(num_tiles):
        compress_fp16_d32_weights_tensor_to_mxfp6[
            1, N_D32, K_D32, num_scales_per_k_d32
        ](
            B_mxfp6_host.unsafe_ptr().unsafe_offset(t * tile_compressed_bytes),
            B_packed_host.unsafe_ptr().unsafe_offset(t * KC * NC),
        )

    # ---- Corruption-check buffer, built now so the merged run below can
    # produce both the correct and corrupted b_mxfp6 outputs in ONE
    # DeviceContext (see _run_mxfp6_correctness_and_corruption_check). ----
    var B_mxfp6_corrupt = List(length=mxfp6_bytes, fill=UInt8(0))
    for i in range(mxfp6_bytes):
        B_mxfp6_corrupt[i] = B_mxfp6_host[i]
    comptime CORRUPT_LEN = 64
    var corrupt_off = mxfp6_bytes // 2
    var corrupt_end = corrupt_off + CORRUPT_LEN
    if corrupt_end > mxfp6_bytes:
        corrupt_end = mxfp6_bytes
    for i in range(corrupt_off, corrupt_end):
        B_mxfp6_corrupt[i] = B_mxfp6_corrupt[i] ^ UInt8(0xFF)

    # ---- Correctness: b_packed vs CPU ref (own context), then b_mxfp6
    # correct + corrupted (one shared context+compile). ----
    var C_packed = List(length=M * N, fill=Scalar[dtype](0))
    var C_mxfp6 = List(length=M * N, fill=Scalar[dtype](0))
    var C_corrupt = List(length=M * N, fill=Scalar[dtype](0))
    _ = _launch_matmul[M, K, N, MC, KC, NC, False, False](
        A.unsafe_ptr(),
        B_packed_host.unsafe_ptr().unsafe_bitcast[UInt8](),
        epilogue,
        C_out=C_packed.unsafe_ptr().as_unsafe_any_origin(),
    )
    _run_mxfp6_correctness_and_corruption_check[M, K, N, MC, KC, NC](
        A.unsafe_ptr(),
        B_mxfp6_host.unsafe_ptr(),
        B_mxfp6_corrupt.unsafe_ptr(),
        C_mxfp6.unsafe_ptr(),
        C_corrupt.unsafe_ptr(),
        epilogue,
    )

    var atol_mxfp6 = Float64(K) * 0.01
    var packed_ok = _report_max_abs_diff[M, N, dtype, dtype](
        C_packed.unsafe_ptr(),
        C_ref.unsafe_ptr(),
        atol,
        "  correctness: b_packed vs CPU ref max_err=",
    )
    var mxfp6_ok = _report_max_abs_diff[M, N, dtype, .float64](
        C_mxfp6.unsafe_ptr(),
        C_packed.unsafe_ptr(),
        atol_mxfp6,
        "  correctness: b_mxfp6 vs b_packed max_abs=",
    )
    if not packed_ok or not mxfp6_ok:
        raise Error(
            "correctness failed for this shape -- refusing to report timing"
        )

    # ---- Volume check: bytes moved per tile must match the compressed-size
    # formula (kc*nc*0.78125 = 39.06% of the fp16 tile), NOT the fp16 size.
    # Non-negotiable evidence the b_mxfp6 DMA requests the smaller buffer,
    # not a silently fp16-sized one. ----
    var expected_compressed_bytes = Int(Float64(KC * NC) * 0.78125)
    var volume_ok = tile_compressed_bytes == expected_compressed_bytes
    print(
        "  volume check: per-tile compressed bytes=",
        tile_compressed_bytes,
        " expected (kc*nc*0.78125)=",
        expected_compressed_bytes,
        " fp16 tile bytes=",
        KC * NC * 2,
        " ratio=",
        Float64(tile_compressed_bytes) / Float64(KC * NC * 2) * 100.0,
        "% ",
        "PASS" if volume_ok else "FAIL",
    )
    if not volume_ok:
        raise Error(
            "volume check failed -- compressed tile size does not match"
            " kc*nc*0.78125; the b_mxfp6 path is not moving the bytes it"
            " should be"
        )

    # ---- Corruption check: compare the corrupted-B output (computed above,
    # same context as the correct b_mxfp6 run) against the correct output.
    # It MUST change beyond the MXFP6 quantization tolerance, or fail --
    # otherwise the kernel is not reading the compressed buffer we think it
    # is and every number here is void. ----
    var max_abs_corrupt_delta = _max_abs_diff[M, N, dtype, .float64](
        C_corrupt.unsafe_ptr(), C_mxfp6.unsafe_ptr()
    )
    # The delta must exceed the tolerance already granted to legitimate MXFP6
    # quantization noise -- otherwise "changed" could just be more of that
    # same noise, not proof the corrupted bytes were actually read.
    var corruption_detected = max_abs_corrupt_delta > atol_mxfp6
    print(
        "  corruption check: flipped ",
        CORRUPT_LEN,
        " bytes (XOR 0xFF) at",
        " offset ",
        corrupt_off,
        " of ",
        mxfp6_bytes,
        " total compressed",
        " bytes; output max_abs delta vs uncorrupted b_mxfp6=",
        max_abs_corrupt_delta,
        " (must exceed atol_mxfp6=",
        atol_mxfp6,
        ") ",
        (
            "PASS (output changed -- treatment confirmed delivered)" if corruption_detected else "FAIL (output UNCHANGED -- kernel is not reading the compressed buffer)"
        ),
    )
    if not corruption_detected:
        raise Error(
            "corruption check failed -- b_mxfp6 output did not change after"
            " corrupting the compressed B buffer; every number for this"
            " shape is void"
        )

    # ---- Ablation (per representative tile, cycle-counted; see the module
    # docstring and `_run_ablation` for what each number is). DMA overlaps
    # compute in the real batched k-loop (matmul_universal_impl.mojo's
    # `run_matmul_generic_batch` 1-ahead prefetch), so these per-phase
    # numbers do NOT sum to the full-kernel wall time reported below. ----
    with DeviceContext.qaic() as ctx_abl:
        var (fp16_dma, mxfp6_dma, mxfp6_full, compute_cyc) = _run_ablation[
            MC, KC, NC
        ](ctx_abl, B_mxfp6_host.unsafe_ptr())
        var mxfp6_unpack = mxfp6_full - mxfp6_dma
        print(
            "  three-way split (1 tile, KC=",
            KC,
            " NC=",
            NC,
            ", cycles, min-of-5):",
        )
        print(
            "    fp16  : copy(counter)=",
            fp16_dma,
            " unpack(n/a)=0 compute(counter)=",
            compute_cyc,
        )
        print(
            "    mxfp6 : copy(counter)=",
            mxfp6_dma,
            " unpack(by-subtraction, DMA+unpack - DMA-only)=",
            mxfp6_unpack,
            " compute(counter, same call as fp16's)=",
            compute_cyc,
        )

    # ---- End-to-end kernel timing: each mode on its OWN fresh context. ----
    comptime NUM_ITERS = 20
    var t_packed = _launch_matmul[M, K, N, MC, KC, NC, False, True](
        A.unsafe_ptr(),
        B_packed_host.unsafe_ptr().unsafe_bitcast[UInt8](),
        epilogue,
        num_iters=NUM_ITERS,
    )
    var t_mxfp6 = _launch_matmul[M, K, N, MC, KC, NC, True, True](
        A.unsafe_ptr(),
        B_mxfp6_host.unsafe_ptr(),
        epilogue,
        num_iters=NUM_ITERS,
    )
    print(
        "  full-kernel (median of ",
        NUM_ITERS,
        " iters): b_packed=",
        t_packed,
        "us  b_mxfp6=",
        t_mxfp6,
        "us  speedup=",
        (Float64(t_packed) / Float64(t_mxfp6)) if t_mxfp6 > 0 else 0.0,
        "x  (B bytes/grid: fp16=",
        fp16_bytes,
        " mxfp6=",
        mxfp6_bytes,
        " = ",
        reduction_pct,
        "%)",
    )


def main() raises:
    print(
        "fp16 packed-crouton (b_packed) vs MXFP6-compressed (b_mxfp6)"
        " B-tile matmul comparison"
    )
    print("Dragonfly MATMUL_GENERIC_KIND, M=128 fixed, sweeping (K, N)")

    # (M, K, N, MC, KC, NC) -- MC/KC/NC pinned from a real
    # get_matmul_params_generic run for each shape (re-asserted at runtime
    # in _bench_one), smallest-K to largest-K (K=21504,N=5376 is the
    # production Gemma4 down_proj-style shape).
    _bench_one[128, 512, 512, 128, 512, 256](matmul_no_epilogue)
    _bench_one[128, 2048, 2048, 128, 2048, 256](matmul_no_epilogue)
    _bench_one[128, 8192, 5376, 128, 2048, 256](matmul_no_epilogue)
    _bench_one[128, 21504, 5376, 128, 1792, 256](matmul_no_epilogue)
