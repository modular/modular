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
"""Host-side matmul entry point — routes to DragonflyMatmulUniversal.

`_matmul_impl_inner` routes memory-bound decode shapes to the HVX GEMV kernels —
a single row (M=1), or a few rows inside the `_GEMV_BATCH_*` band — and
compiles+enqueues a `matmul_universal_combined_kernel` (the generic per-NSP tile
backend) specialization for every other shape. The single `has_epilogue`
comptime flag generates fused and unfused paths from one source body.

Public API (`matmul`) is unchanged; internal implementation no longer allocates
DDR scratch buffers for any path.
"""

from extensibility import Storable
from std.math import ceildiv
from std.sys import size_of
from max.gpu.host import DeviceContext, Dim

from qaic_max import NPUExecutionConfiguration

from qaic_max.target import (
    hmx_thread_id,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
    NPU_ALL_THREADS,
)

from .matmul_hmx import (
    MatmulParams,
    get_matmul_params_generic,
    get_matmul_params_packed,
    packed_kc_ok,
    packed_nc_ok,
)
from .matmul_universal import (
    DragonflyMatmulUniversal,
    MATMUL_GENERIC_KIND,
)
from .matmul_smem_alloc import (
    GENERIC_VTCM_SLACK,
    GENERIC_VTCM_TOTAL,
    generic_b_scratch_elems,
    generic_use_prepack,
)
from .device_adapter import matmul_hmx_body
from .epilogue import EpilogueStore, matmul_no_epilogue
from ..gemv import (
    gemv_batched_kernel,
    gemv_batched_store_kernel,
    gemv_kernel,
    gemv_store_kernel,
)
from ..gemv_mxfp6 import (
    MXFP6_GEMV_WIN_CHUNKS,
    gemv_mxfp6_batched_kernel,
    gemv_mxfp6_batched_store_kernel,
    gemv_mxfp6_kernel,
    gemv_mxfp6_store_kernel,
    gemv_mxfp6_vtcm_bytes,
)
from ..gemv_mxfp8 import (
    MXFP8_GEMV_WIN_CHUNKS,
    gemv_mxfp8_batched_kernel,
    gemv_mxfp8_kernel,
    gemv_mxfp8_rms_norm_kernel,
    gemv_mxfp8_vtcm_bytes,
)
from ..rms_norm import rms_norm
from ..utils import DRAGONFLY_VTCM_BYTES
from qaic_max.dma import UINT16_MAX_U32


@inline(.always)
def _enqueue_epi_closure[
    Closure: RegisterPassable & ImplicitlyCopyable & def() -> None,
](cb: Closure, num_cores: Int, ctx: DeviceContext) raises:
    """Compiles and enqueues a zero-arg capturing closure over `num_cores` NSPs.

    Every `has_epilogue=True` GEMV dispatch branch below builds a
    `def name() {captures}:` closure over its own EpiType-specialized kernel
    (the closure is what lets the compile+enqueue call bind a runtime
    `epilogue` value into the device kernel) and then repeats this exact
    `compile_function`/`enqueue_function`/grid_dim/block_dim shape. Factoring
    that shape out here leaves each call site with only what actually
    differs: which kernel it targets and what it bitcasts.
    """
    ctx.enqueue_closure(
        ctx.compile_closure[type_of(cb)](),
        cb,
        grid_dim=Dim(num_cores),
        block_dim=Dim(NPU_ALL_THREADS),
    )


# `GENERIC_BPACKED_MIN_M_TILES` (the generic auto-prepack dispatch threshold) now
# lives in matmul_smem_alloc.mojo so the host (this file) and device
# (device_adapter.mojo) dispatchers share one definition; it is re-exported here
# for existing importers (`from qaic.matmul.adapter import ...`).


# Few-row GEMV band. The generic backend pads M up to the 32-row crouton tile and
# croutonizes B fresh on every call, so its cost is nearly flat in M. The GEMV
# instead streams each B row from DDR once and applies it to all M rows, so its
# cost grows with M. Inside the bounds below the GEMV is the cheaper of the two.
# All three were chosen at 16 cores, fp16, by timing both kernels against each
# other over M 1..32 at K in {2048, 5376} and N in
# {5376, 8192, 16384, 32768, 65536}. Re-run that comparison before moving one.
#
# M: the crossover moves with N. The GEMV is still ahead at M=12 for N=5376 but
#   has already lost by M=6 at N=65536, and nothing between those two N was
#   sampled above M=8. 8 is the conservative choice inside that unresolved
#   range, not a measured optimum.
comptime _GEMV_BATCH_M_MAX: Int = 8
# N: the generic backend's per-call cost is roughly constant in absolute terms,
#   so a wide-N call amortizes it and the GEMV's edge disappears. M=8 turns over
#   first, between 8192 and 16384, which makes 8192 the widest single bound safe
#   for the whole band.
comptime _GEMV_BATCH_N_MAX: Int = 8192
# unroll: one B row is `K * 2` bytes, and below roughly 8 KB a per-tile DMA is
#   too small to amortize, so pair rows into one transfer. That pays at K=2048
#   for every even M in the band including M=8 — where `M * unroll`
#   accumulators do cost registers, but less than the extra DMAs cost. At K=5376
#   the two unrolls tie. Odd M are interpolated between their measured
#   neighbours, not measured.
comptime _GEMV_BATCH_UNROLL2_K_MAX: Int = 4096


@inline(.always)
def _gemv_batch_band_applies(M: Int, K: Int, N: Int) -> Bool:
    """Whether the batched GEMV beats the generic backend for this shape.

    The caller must additionally have `b_transposed`, raw (unpacked) B. K
    needs no bound here: the kernel's VTCM footprint is about
    `32 * K` bytes at unroll=1 and `48 * K` at unroll=2, which leaves it well
    inside VTCM for any K a model produces, and `gemv_batched_impl`
    debug-asserts the exact figure.
    """
    return (
        2 <= M <= _GEMV_BATCH_M_MAX and N <= _GEMV_BATCH_N_MAX and K % 64 == 0
    )


@inline(.always)
def _gemv_applies(M: Int, K: Int) -> Bool:
    """Whether a one-row matmul runs the GEMV.

    The caller must additionally have `b_transposed`, raw (unpacked) B.
    """
    return M == 1 and K % 64 == 0


@inline(.always)
def _gemv_batch_unroll(K: Int) -> Int:
    """The number of B rows the batched GEMV moves in one transfer."""
    return 2 if K < _GEMV_BATCH_UNROLL2_K_MAX else 1


# Few-row MXFP6 GEMV band. Same lever as the fp16 band above, but the bounds
# are NOT the fp16 ones and must not be copied from them: an MXFP6 row carries
# 6.25 bits per element against fp16's 16, so the weight read that has to hide
# the per-row accumulate is 2.5x smaller and both bounds land lower.
#
# The bounds come from sweeping M 1..12 against the tiled path at the four real
# projection shapes, 16 cores (benchmarks/qaic/linalg/bench_gemv_mxfp6_batched
# .mojo). Re-run it before moving either bound.
#
# M: at M=1 the accumulate already fills the weight DMA, so every added row
#   adds accumulate time. From M=5 that cost per row grows, where the
#   accumulators stop fitting in the vector register file -- two accumulator
#   vectors plus one of activation words per row, against ~15 for the unpacked
#   weights, scales and packed source. The sweep predates the batched body
#   reading its activation words from a per-chunk stack copy, so the M bound is
#   the old kernel's.
# N: the tiled backend's overhead is roughly fixed, so a wide projection
#   amortizes it best and leaves the GEMV least room. N=10752 therefore turns
#   over before M=4 and stays on the tiled path. 5376 is the widest N measured
#   to win, not an interpolated boundary -- nothing between it and 10752 was
#   sampled. N=10752 does win at M=2 and M=3, which would need a second rung
#   rather than a wider bound.
comptime _GEMV_MXFP6_BATCH_M_MAX: Int = 5
comptime _GEMV_MXFP6_BATCH_N_MAX: Int = 5376


@inline(.always)
def _gemv_mxfp6_applies[win_chunks: Int](M: Int, K: Int) -> Bool:
    """Whether a one-row MXFP6 matmul runs the GEMV with this window.

    The caller must additionally have `b_mxfp6` and `b_transposed`. The
    kernel's VTCM check is a `debug_assert`, so a K whose scratch it can't hold
    goes to the tiled backend here.
    """
    return (
        M == 1
        and gemv_mxfp6_vtcm_bytes[win_chunks](K)
        <= GENERIC_VTCM_TOTAL - GENERIC_VTCM_SLACK
    )


@inline(.always)
def gemv_mxfp6_batch_band_applies[
    fold_gelu_gate_up: Bool = False
](M: Int, K: Int, N: Int) -> Bool:
    """Whether the batched MXFP6 GEMV beats the tiled backend for this shape.

    The caller must additionally have `b_mxfp6` and `b_transposed`.
    `fold_gelu_gate_up` selects the folded variant's larger scratch
    and its `K` constraint; the band bounds themselves are the same, because
    the fold changes what fills the staged activation and not what the
    accumulation over it costs.

    K is bounded here by scratch rather than by performance. The kernel stages
    all M activation rows in VTCM, so its footprint carries an `M *` that the
    M=1 kernel's does not, and a shape that overran it would corrupt VTCM
    rather than fail. Checking the budget in the predicate means an
    over-budget shape declines to the tiled path, which is correct and merely
    slower. `gemv_mxfp6_batched_impl` keeps a `debug_assert` on the same
    figure, but that is an invariant, not this guard: it is compiled out at
    the default assert level, so it cannot be what stands between a dispatch
    decision and silent corruption.

    Every real shape today is far inside the budget -- M=5 at K=5376 stages
    about 52 KB -- so this bound does not currently exclude anything. It is
    here because the band is a general dispatch guard that the next MXFP6
    model will hit with shapes nobody has measured.
    """
    if not (2 <= M <= _GEMV_MXFP6_BATCH_M_MAX and N <= _GEMV_MXFP6_BATCH_N_MAX):
        return False
    comptime if fold_gelu_gate_up:
        # `_gelu_gate_up_prod_row` vectorizes over K with no scalar tail.
        if K % 64 != 0:
            return False
    # The same device VTCM the generic backend sizes against, taken with its
    # slack so the two dispatchers cannot disagree about how much there is.
    return (
        gemv_mxfp6_vtcm_bytes[MXFP6_GEMV_WIN_CHUNKS, fold_gelu_gate_up](
            K, rows=M
        )
        <= GENERIC_VTCM_TOTAL - GENERIC_VTCM_SLACK
    )


# Few-row MXFP8 GEMV band. Unlike the fp16 and MXFP6 bands above, these bounds
# are NOT backed by a measurement: MXFP8's 8.25 bits per weight element sit
# between MXFP6's 6.25 and fp16's 16, and nobody has swept M against the tiled
# backend at this width. This lane is correctness-first, so the bounds adopt
# the fp16 band's rather than MXFP6's: a bound that admits a shape the tiled
# backend would win costs speed only, while a bound that excludes a decode
# shape (M3.1's decode band runs up to 8 rows, its projections reach N=6144)
# would silently route decode to the padded tiled path. Re-run the MXFP6
# sweep's methodology (benchmarks/qaic/linalg/bench_gemv_mxfp6_batched.mojo)
# before moving either.
comptime _GEMV_MXFP8_BATCH_M_MAX: Int = 8
comptime _GEMV_MXFP8_BATCH_N_MAX: Int = 8192


@inline(.always)
def gemv_mxfp8_batch_band_applies(M: Int, K: Int, N: Int) -> Bool:
    """Whether the batched MXFP8 GEMV should take this shape off the tiled
    backend.

    The caller must additionally have `b_mxfp8` and `b_transposed`. VTCM is
    checked in the predicate for the same reason as
    `gemv_mxfp6_batch_band_applies`: the kernel's `debug_assert` on the same
    figure is an invariant compiled out at the default assert level, not a
    guard, so this is what stands between a dispatch decision and silent
    corruption. The K bound keeps the batched kernel's activation staging
    on `submit_2d`'s packed-descriptor fast path: past a 16-bit width or
    stride field, `submit_2d_region` degrades to chunked linear submits
    (correct, slower), so the bound buys a predictable DMA, not safety --
    the kernel's matching `debug_assert` is an invariant either way.
    """
    if not (2 <= M <= _GEMV_MXFP8_BATCH_M_MAX and N <= _GEMV_MXFP8_BATCH_N_MAX):
        return False
    if Int(UINT16_MAX_U32) < K * 2:
        return False
    # The target's VTCM, less the slack the generic backend keeps.
    return (
        gemv_mxfp8_vtcm_bytes[MXFP8_GEMV_WIN_CHUNKS](K, rows=M)
        <= DRAGONFLY_VTCM_BYTES - GENERIC_VTCM_SLACK
    )


@inline(.always)
def _dispatch_gemv_mxfp6_batched[
    dtype: DType,
    //,
    num_cores: Int,
    has_epilogue: Bool,
    EpiType: RegisterPassable
    & ImplicitlyCopyable
    & def[w: SIMDLength, ot: DType](Int, Int, SIMD[ot, w]) -> SIMD[ot, w],
](
    c: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    a: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    M: Int,
    K: Int,
    N: Int,
    epilogue: EpiType,
    ctx: DeviceContext,
) raises:
    """Picks the batched-GEMV specialization for a shape already in the band.

    M is the accumulator count, so it has to reach the kernel as a comptime
    parameter; the `comptime for` plus runtime `if` bridges it.
    """
    comptime for M_rows in range(2, _GEMV_MXFP6_BATCH_M_MAX + 1):
        if M == M_rows:
            comptime if has_epilogue:

                @__allow_legacy_any_origin_fields
                def gemv_mx_batched_epi_kern() {
                    var c, var a, var b, var K, var N, var epilogue
                }:
                    gemv_mxfp6_batched_kernel[
                        num_cores=num_cores,
                        M=M_rows,
                        EpiType=EpiType,
                        win_chunks=MXFP6_GEMV_WIN_CHUNKS,
                    ](
                        c.unsafe_bitcast[Float16](),
                        a.unsafe_bitcast[Float16](),
                        b.unsafe_bitcast[UInt8](),
                        K,
                        N,
                        epilogue,
                    )

                _enqueue_epi_closure(gemv_mx_batched_epi_kern, num_cores, ctx)
            else:
                var compiled = ctx.compile_function[
                    gemv_mxfp6_batched_kernel[
                        num_cores=num_cores,
                        M=M_rows,
                        win_chunks=MXFP6_GEMV_WIN_CHUNKS,
                    ]
                ]()
                ctx.enqueue_function(
                    NPUExecutionConfiguration(num_cores=num_cores),
                    compiled,
                    c.unsafe_bitcast[Float16](),
                    a.unsafe_bitcast[Float16](),
                    b.unsafe_bitcast[UInt8](),
                    K,
                    N,
                )
            return


@inline(.always)
def _dispatch_gemv_mxfp8_batched[
    dtype: DType,
    //,
    num_cores: Int,
    has_epilogue: Bool,
    EpiType: RegisterPassable
    & ImplicitlyCopyable
    & def[w: SIMDLength, ot: DType](Int, Int, SIMD[ot, w]) -> SIMD[ot, w],
](
    c: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    a: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    M: Int,
    K: Int,
    N: Int,
    epilogue: EpiType,
    ctx: DeviceContext,
) raises:
    """`_dispatch_gemv_mxfp6_batched`'s MXFP8 counterpart: picks the
    batched-GEMV specialization for a shape already in the band. M is the
    accumulator count, so it has to reach the kernel as a comptime parameter;
    the `comptime for` plus runtime `if` bridges it."""
    comptime for M_rows in range(2, _GEMV_MXFP8_BATCH_M_MAX + 1):
        if M == M_rows:
            comptime if has_epilogue:

                @__allow_legacy_any_origin_fields
                def gemv_mx8_batched_epi_kern() {
                    var c, var a, var b, var K, var N, var epilogue
                }:
                    gemv_mxfp8_batched_kernel[
                        num_cores=num_cores,
                        M=M_rows,
                        EpiType=EpiType,
                        win_chunks=MXFP8_GEMV_WIN_CHUNKS,
                    ](
                        c.unsafe_bitcast[Float16](),
                        a.unsafe_bitcast[Float16](),
                        b.unsafe_bitcast[UInt8](),
                        K,
                        N,
                        epilogue,
                    )

                _enqueue_epi_closure(gemv_mx8_batched_epi_kern, num_cores, ctx)
            else:
                var compiled = ctx.compile_function[
                    gemv_mxfp8_batched_kernel[
                        num_cores=num_cores,
                        M=M_rows,
                        win_chunks=MXFP8_GEMV_WIN_CHUNKS,
                    ]
                ]()
                ctx.enqueue_function(
                    NPUExecutionConfiguration(num_cores=num_cores),
                    compiled,
                    c.unsafe_bitcast[Float16](),
                    a.unsafe_bitcast[Float16](),
                    b.unsafe_bitcast[UInt8](),
                    K,
                    N,
                )
            return


def dispatch_gemv_mxfp6_batched_gelu_gate_up[
    num_cores: Int,
    gelu_scale: Float64,
](
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    gate_up: Pointer[Float16, MutUnsafeAnyOrigin],
    W_down: Pointer[UInt8, MutUnsafeAnyOrigin],
    M: Int,
    K: Int,
    N: Int,
    ctx: DeviceContext,
) raises:
    """Few-row down-projection with the gate/up activation folded in.

    `C[M, N] = prod @ dequant(W_down).T` where
    `prod[m][k] = gelu(gate_up[m][k]) * (gate_up[m][K+k] * gelu_scale)`, built
    inside the kernel's own activation staging. The batched counterpart of
    `gemv_mxfp6.gemv_mxfp6_gelu_gate_up`, and the MXFP6 counterpart of what
    `matmul.gelu_gate_up_down_gemv` does on the fp16 side.

    The caller checks
    `gemv_mxfp6_batch_band_applies[fold_gelu_gate_up=True]` first; this only
    bridges the runtime M to the kernel's comptime one.
    """
    comptime for M_rows in range(2, _GEMV_MXFP6_BATCH_M_MAX + 1):
        if M == M_rows:
            var compiled = ctx.compile_function[
                gemv_mxfp6_batched_kernel[
                    num_cores=num_cores,
                    M=M_rows,
                    win_chunks=MXFP6_GEMV_WIN_CHUNKS,
                    fold_gelu_gate_up=True,
                    gelu_scale=gelu_scale,
                ]
            ]()
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=num_cores),
                compiled,
                C,
                gate_up,
                W_down,
                K,
                N,
            )
            return


@inline(.always)
def _enqueue_gemv_batched[
    dtype: DType,
    //,
    num_cores: Int,
    M: Int,
    has_epilogue: Bool,
    EpiType: RegisterPassable
    & ImplicitlyCopyable
    & def[w: SIMDLength, ot: DType](Int, Int, SIMD[ot, w]) -> SIMD[ot, w],
    unroll: Int,
](
    c: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    a: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
    epilogue: EpiType,
    ctx: DeviceContext,
) raises:
    """Compiles and enqueues one `(M, unroll)` batched-GEMV specialization."""
    comptime if has_epilogue:

        @__allow_legacy_any_origin_fields
        def gemv_batched_epi_kern() {
            var c, var a, var b, var K, var N, var epilogue
        }:
            gemv_batched_store_kernel[num_cores=num_cores, M=M, unroll=unroll](
                EpilogueStore(c, M, N, epilogue), a, b, K, N
            )

        _enqueue_epi_closure(gemv_batched_epi_kern, num_cores, ctx)
    else:
        var compiled = ctx.compile_function[
            gemv_batched_kernel[
                dtype=dtype, num_cores=num_cores, M=M, unroll=unroll
            ]
        ]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=num_cores),
            compiled,
            c,
            a,
            b,
            K,
            N,
        )


@inline(.always)
def _dispatch_gemv_batched[
    dtype: DType,
    //,
    num_cores: Int,
    has_epilogue: Bool,
    EpiType: RegisterPassable
    & ImplicitlyCopyable
    & def[w: SIMDLength, ot: DType](Int, Int, SIMD[ot, w]) -> SIMD[ot, w],
](
    c: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    a: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    M: Int,
    K: Int,
    N: Int,
    epilogue: EpiType,
    ctx: DeviceContext,
) raises:
    """Picks the batched-GEMV specialization for a shape already in the band.

    M sets the accumulator count, so it has to reach the kernel as a comptime
    parameter; the `comptime for` plus runtime `if` bridges it. K only chooses
    the unroll.
    """
    comptime for M_rows in range(2, _GEMV_BATCH_M_MAX + 1):
        if M == M_rows:
            if _gemv_batch_unroll(K) == 2:
                _enqueue_gemv_batched[
                    num_cores=num_cores,
                    M=M_rows,
                    has_epilogue=has_epilogue,
                    EpiType=EpiType,
                    unroll=2,
                ](c, a, b, K, N, epilogue, ctx)
            else:
                _enqueue_gemv_batched[
                    num_cores=num_cores,
                    M=M_rows,
                    has_epilogue=has_epilogue,
                    EpiType=EpiType,
                    unroll=1,
                ](c, a, b, K, N, epilogue, ctx)
            return


@inline(.never)
def matmul_universal_combined_kernel[
    dtype: DType,
    kernel_kind: Int,
    b_transposed: Bool,
    b_packed: Bool = False,
    b_auto_prepack: Bool = False,
    b_mxfp6: Bool = False,
    b_mxfp6_fixed_grid: Bool = False,
    b_mxfp8: Bool = False,
    b_packed_2d_dma: Bool = False,
](
    A_dev: Pointer[UInt8, MutUnsafeAnyOrigin],
    B_dev: Pointer[UInt8, MutUnsafeAnyOrigin],
    C_dev: Some[Storable],
    M_real: Int32,
    K_real: Int32,
    N_real: Int32,
    M_pad: Int32,
    K_pad: Int32,
    N_pad: Int32,
    MC: Int32,
    KC: Int32,
    NC: Int32,
    num_cores: Int32,
    NC_per_nsp: Int32,
    b_scratch: Pointer[UInt8, MutUnsafeAnyOrigin] = Pointer[
        UInt8, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
):
    """Device entry point for the matmul universal controller.

    `kernel_kind` is retained for specialization identity / API stability; the
    sole backend is `MATMUL_GENERIC_KIND`. The controller writes no output
    itself: it hands each finished output vector to `C_dev.store`, which
    writes it (see `DragonflyMatmulUniversal`).
    `NC_per_nsp` is accepted for signature compatibility but
    unused by the generic backend (pass 0). `b_mxfp6=True` reads B_dev as a
    caller-supplied MXFP6-compressed tile-major grid (see
    `DragonflyMatmulUniversal`'s b_mxfp6 docs); `matmul.mxfp6` (registrations.mojo)
    reaches this via `matmul()`'s `b_mxfp6` dispatch (`_matmul_impl_inner`'s F2b
    branch), always with `b_mxfp6_fixed_grid=True` (the real Gemma4-31B
    checkpoint grid) — `test_matmul_mxfp6.mojo` reaches it directly, at the
    default `b_mxfp6_fixed_grid=False` (its own per-tile mini-tensor fixture).
    `b_mxfp8=True` is the same read at MXFP8's width (`matmul.mxfp8`'s
    dispatch, the M3.1 linears' fixed grid).

    `num_cores` is the host-requested launch width, baked in at enqueue time
    from a comptime dispatch tactic; it is not necessarily the number of NSPs
    that actually run. On hardware with fewer live NSPs than requested, the
    driver silently clamps the launch (see `QAICDeviceContext::
    enqueueFunctionExecDirect`'s `actualNumCores`), so `nsp_id` here only ever
    ranges over the clamped count while `num_cores` still carries the
    unclamped, larger request. Feeding that unclamped value into the
    per-NSP tile-partition math below under-covers the output: tiles
    assigned to NSPs that requested-but-never-ran are left uncomputed.
    Re-derive the count this dispatch actually got via `npu_num_cores()` and
    take the min, mirroring the driver's own clamp.

    `@inline(.never)` is load-bearing: fusing this whole chain into the enqueued
    closure hangs the Dragonfly JIT (see plugins/dragonfly/CLAUDE.md).
    """
    var nsp_id = Int(npu_core_idx())
    var effective_num_cores = min(Int(num_cores), Int(npu_num_cores()))
    var thread_id = UInt32(npu_thread_idx())
    var is_hmx = thread_id == UInt32(hmx_thread_id())

    DragonflyMatmulUniversal[
        dtype,
        b_transposed,
        b_packed,
        b_auto_prepack,
        b_mxfp6,
        b_mxfp6_fixed_grid,
        False,  # b_mxfp4: grouped-matmul-only; this entry point never sets it
        b_mxfp8,
        b_packed_2d_dma,
    ].run(
        A_dev,
        B_dev,
        # b_scratch: the cross-NSP shared B-crouton prepack grid for
        # MATMUL_GENERIC_KIND (a real DDR buffer only when the generic host
        # dispatch allocates one, i.e. use_prepack; dangling default for
        # M-partition / N-partition / B-VTCM, which never dereference it).
        b_scratch,
        Int(M_real),
        Int(K_real),
        Int(N_real),
        Int(M_pad),
        Int(K_pad),
        Int(N_pad),
        Int(MC),
        Int(KC),
        Int(NC),
        effective_num_cores,
        Int(NC_per_nsp),
        nsp_id,
        thread_id,
        is_hmx,
        C_dev,
    )


@inline(.always)
def _matmul_impl_inner[
    dtype: DType,
    num_cores_max: Int,
    b_transposed: Bool,
    has_epilogue: Bool,
    EpiType: RegisterPassable
    & ImplicitlyCopyable
    & def[w: SIMDLength, ot: DType](Int, Int, SIMD[ot, w]) -> SIMD[ot, w],
    b_packed: Bool = False,
    b_mxfp6: Bool = False,
    b_mxfp8: Bool = False,
    few_row_gemv: Bool = True,
](
    c: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    a: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    M: Int,
    K: Int,
    N: Int,
    epilogue: EpiType,
    ctx: DeviceContext,
    packed_kc: Int = 0,
    packed_nc: Int = 0,
) raises:
    """Unified inner dispatch: shape routing → compile → enqueue universal kernel.

    With `b_packed`, `packed_kc` and `packed_nc` give the tile size `b` was
    packed with. They must pass `packed_kc_ok` and `packed_nc_ok` and divide
    the padded K and N, or the call raises.
    """
    # MXFP6 decode fast path: `gemv_mxfp6_kernel` consumes the compressed grid
    # directly, skipping the crouton padding and fp16 expansion the tiled
    # backend below needs to produce one output row. M>1 is unchanged.
    comptime if b_mxfp6 and b_transposed:
        if _gemv_mxfp6_applies[MXFP6_GEMV_WIN_CHUNKS](M, K):
            comptime if has_epilogue:

                @__allow_legacy_any_origin_fields
                def gemv_mx_epi_kern() {
                    var c, var a, var b, var K, var N, var epilogue
                }:
                    gemv_mxfp6_kernel[
                        num_cores=num_cores_max,
                        EpiType=EpiType,
                        win_chunks=MXFP6_GEMV_WIN_CHUNKS,
                    ](
                        c.unsafe_bitcast[Float16](),
                        a.unsafe_bitcast[Float16](),
                        b.unsafe_bitcast[UInt8](),
                        K,
                        N,
                        epilogue,
                    )

                _enqueue_epi_closure(gemv_mx_epi_kern, num_cores_max, ctx)
            else:
                var gemv_mx_compiled = ctx.compile_function[
                    gemv_mxfp6_kernel[
                        num_cores=num_cores_max,
                        win_chunks=MXFP6_GEMV_WIN_CHUNKS,
                    ]
                ]()
                ctx.enqueue_function(
                    NPUExecutionConfiguration(num_cores=num_cores_max),
                    gemv_mx_compiled,
                    c,
                    a,
                    b.unsafe_bitcast[UInt8](),
                    K,
                    N,
                )
            return

        # Few-row decode: a speculative-decode verify forward runs at
        # `k + 1` rows, which is nowhere near enough to amortize the tiled
        # backend's padding to 32. The batched GEMV reads the same grid bytes
        # it would have read at M=1.
        if gemv_mxfp6_batch_band_applies(M, K, N):
            _dispatch_gemv_mxfp6_batched[
                num_cores=num_cores_max,
                has_epilogue=has_epilogue,
                EpiType=EpiType,
            ](c, a, b, M, K, N, epilogue, ctx)
            return

    # MXFP8 decode fast path, the b_mxfp6 branch's counterpart: the M3.1
    # linears' decode projections are GEMVs over the same fixed-grid geometry
    # at MXFP8's width, so they take the same M=1 / few-row routing.
    comptime if b_mxfp8 and b_transposed:
        if M == 1:
            comptime if has_epilogue:

                @__allow_legacy_any_origin_fields
                def gemv_mx8_epi_kern() {
                    var c, var a, var b, var K, var N, var epilogue
                }:
                    gemv_mxfp8_kernel[
                        num_cores=num_cores_max,
                        EpiType=EpiType,
                        win_chunks=MXFP8_GEMV_WIN_CHUNKS,
                        standalone=True,
                    ](
                        c.unsafe_bitcast[Float16](),
                        a.unsafe_bitcast[Float16](),
                        b.unsafe_bitcast[UInt8](),
                        K,
                        N,
                        epilogue,
                    )

                _enqueue_epi_closure(gemv_mx8_epi_kern, num_cores_max, ctx)
            else:
                var gemv_mx8_compiled = ctx.compile_function[
                    gemv_mxfp8_kernel[
                        num_cores=num_cores_max,
                        win_chunks=MXFP8_GEMV_WIN_CHUNKS,
                        standalone=True,
                    ]
                ]()
                ctx.enqueue_function(
                    NPUExecutionConfiguration(num_cores=num_cores_max),
                    gemv_mx8_compiled,
                    c,
                    a,
                    b.unsafe_bitcast[UInt8](),
                    K,
                    N,
                )
            return

        if few_row_gemv and gemv_mxfp8_batch_band_applies(M, K, N):
            _dispatch_gemv_mxfp8_batched[
                num_cores=num_cores_max,
                has_epilogue=has_epilogue,
                EpiType=EpiType,
            ](c, a, b, M, K, N, epilogue, ctx)
            return

    # Decode fast path: a single-row (M=1) matmul against N×K weights is a pure
    # memory-bound GEMV. GEMV consumes raw N×K B (not crouton), so pre-packed B
    # cannot use it — falls through to the HMX backends instead.
    comptime if b_transposed and not b_packed and not (b_mxfp6 or b_mxfp8):
        if _gemv_applies(M, K):
            comptime if has_epilogue:

                @__allow_legacy_any_origin_fields
                def gemv_epi_kern() {
                    var c, var a, var b, var K, var N, var epilogue
                }:
                    gemv_store_kernel[num_cores=num_cores_max, unroll=8](
                        EpilogueStore(c, 1, N, epilogue), a, b, K, N
                    )

                _enqueue_epi_closure(gemv_epi_kern, num_cores_max, ctx)
            else:
                var gemv_compiled = ctx.compile_function[
                    gemv_kernel[dtype=dtype, num_cores=num_cores_max, unroll=8]
                ]()
                ctx.enqueue_function(
                    NPUExecutionConfiguration(num_cores=num_cores_max),
                    gemv_compiled,
                    c,
                    a,
                    b,
                    K,
                    N,
                )
            return

        # Few-row decode (speculative decode, small batches) stays on the GEMV
        # for the shapes where the generic backend's M padding still dominates.
        if _gemv_batch_band_applies(M, K, N):
            _dispatch_gemv_batched[
                num_cores=num_cores_max,
                has_epilogue=has_epilogue,
                EpiType=EpiType,
            ](c, a, b, M, K, N, epilogue, ctx)
            return

    comptime HMX_M: Int = 32

    var M_pad = ceildiv(M, HMX_M) * HMX_M
    var N_pad = ceildiv(N, HMX_M) * HMX_M
    var K_pad = ceildiv(K, HMX_M) * HMX_M

    var a_u8 = a.unsafe_bitcast[UInt8]()
    var b_u8 = b.unsafe_bitcast[UInt8]()
    var c_u8 = c.unsafe_bitcast[UInt8]()
    var M_r = Int32(M)
    var K_r = Int32(K)
    var N_r = Int32(N)
    var M_p = Int32(M_pad)
    var K_p = Int32(K_pad)
    var N_p = Int32(N_pad)
    var epi = epilogue

    # Every non-GEMV shape runs the generic backend: each NSP owns a disjoint
    # block of output tiles and runs a batched (k-outer, tile-inner) k-loop that
    # croutonizes A once per k-slice and B fresh per tile (or reads a caller-
    # packed / auto-prepacked crouton grid). All num_cores_max NSPs are launched
    # (the tile grid is 2-D, so every NSP can have work); there is no cross-NSP
    # sync in the fresh path, so idle NSPs exit cleanly.
    var num_cores = num_cores_max

    # `mxfp6_fixed_grid=b_mxfp6 or b_mxfp8`: this adapter's compressed-B
    # callers (`matmul.mxfp6`, `matmul.mxfp8` — the F2b/F2c branches
    # below) always set `b_mxfp6_fixed_grid=True`, so the picker must respect
    # that decode's CHUNK_K-alignment precondition (see
    # `get_matmul_params_generic`'s docstring).
    var p: MatmulParams
    comptime if b_packed:
        if (
            not packed_kc_ok(packed_kc)
            or not packed_nc_ok(packed_nc)
            or K_pad % packed_kc != 0
            or N_pad % packed_nc != 0
        ):
            raise Error(
                String(
                    (
                        "matmul: packed B needs kc a multiple of 32 up to 2048"
                        " and nc a multiple of 32 up to 256, each dividing the"
                        " padded K or N, got kc="
                    ),
                    packed_kc,
                    " nc=",
                    packed_nc,
                )
            )
        p = get_matmul_params_packed(M_pad, N_pad, packed_kc, packed_nc)
    else:
        p = get_matmul_params_generic[
            dtype, mxfp6_fixed_grid=b_mxfp6 or b_mxfp8
        ](M_pad, N_pad, K_pad)
    var MC_m = Int32(p.MC)
    var KC_m = Int32(p.KC)
    var NC_m = Int32(p.NC)
    var ncm_m = Int32(num_cores)

    var num_m_tiles = ceildiv(M_pad, p.MC)
    var num_n_tiles = ceildiv(N_pad, p.NC)
    var num_k_tiles = ceildiv(K_pad, p.KC)

    # F2 (caller-packed B): the caller supplied B already in tile-major crouton
    # layout (b_packed=True), with the tile size in packed_kc/packed_nc.
    # MATMUL_GENERIC_KIND reads B_dev directly — no in-kernel prepack, no DDR
    # scratch. Handled as a comptime branch so nothing below compiles for the
    # packed instantiation.
    comptime if b_packed:

        @__allow_legacy_any_origin_fields
        def kern_pk() {
            var a_u8,
            var b_u8,
            var c_u8,
            var M_r,
            var K_r,
            var N_r,
            var M_p,
            var K_p,
            var N_p,
            var MC_m,
            var KC_m,
            var NC_m,
            var ncm_m,
            var epi,
        }:
            matmul_universal_combined_kernel[
                dtype,
                MATMUL_GENERIC_KIND,
                b_transposed,
                True,  # b_packed: caller already packed B; read B_dev directly
                False,  # b_auto_prepack
                b_packed_2d_dma=True,
            ](
                a_u8,
                b_u8,
                EpilogueStore(
                    c_u8.unsafe_bitcast[Scalar[dtype]](),
                    Int(M_r),
                    Int(N_r),
                    epi,
                ),
                M_r,
                K_r,
                N_r,
                M_p,
                K_p,
                N_p,
                MC_m,
                KC_m,
                NC_m,
                ncm_m,
                Int32(0),
            )

        ctx.enqueue_closure(
            ctx.compile_closure[type_of(kern_pk)](),
            kern_pk,
            grid_dim=Dim(num_cores),
            block_dim=Dim(NPU_ALL_THREADS),
        )
        return

    # F2b (MXFP6-compressed B): the caller supplied B as the real Gemma4-31B
    # checkpoint's fixed MXFP6 grid (see `DragonflyMatmulUniversal`'s b_mxfp6 /
    # `_dma_b`'s b_mxfp6_fixed_grid docs) — mutually exclusive with
    # b_packed/b_auto_prepack, so this branch mirrors F2's caller-packed-crouton
    # shape exactly, just with b_mxfp6=True instead of b_packed=True.
    # b_mxfp6_fixed_grid=True unconditionally: `matmul.mxfp6`
    # (registrations.mojo) is this dispatch's ONLY caller, and it only ever
    # produces the real checkpoint's fixed (row-tile, K-chunk) grid, never
    # the per-tile mini-tensor scheme `test_matmul_mxfp6.mojo` exercises by
    # calling `matmul_universal_combined_kernel` directly instead.
    comptime if b_mxfp6:

        @__allow_legacy_any_origin_fields
        def kern_mx() {
            var a_u8,
            var b_u8,
            var c_u8,
            var M_r,
            var K_r,
            var N_r,
            var M_p,
            var K_p,
            var N_p,
            var MC_m,
            var KC_m,
            var NC_m,
            var ncm_m,
            var epi,
        }:
            matmul_universal_combined_kernel[
                dtype,
                MATMUL_GENERIC_KIND,
                b_transposed,
                False,  # b_packed
                False,  # b_auto_prepack
                True,  # b_mxfp6: caller-supplied MXFP6-compressed tile grid
                True,  # b_mxfp6_fixed_grid: real Gemma4-31B checkpoint grid
            ](
                a_u8,
                b_u8,
                EpilogueStore(
                    c_u8.unsafe_bitcast[Scalar[dtype]](),
                    Int(M_r),
                    Int(N_r),
                    epi,
                ),
                M_r,
                K_r,
                N_r,
                M_p,
                K_p,
                N_p,
                MC_m,
                KC_m,
                NC_m,
                ncm_m,
                Int32(0),
            )

        ctx.enqueue_closure(
            ctx.compile_closure[type_of(kern_mx)](),
            kern_mx,
            grid_dim=Dim(num_cores),
            block_dim=Dim(NPU_ALL_THREADS),
        )
        return

    # F2c (MXFP8-compressed B): `matmul.mxfp8`'s (registrations.mojo) tiled
    # arm -- the same fixed-grid read as F2b at MXFP8's width
    # (`qaic.mxfp8`'s layout contract, the M3.1 linears' format), reached by
    # every shape the M=1 GEMV and the few-row band above decline.
    # b_mxfp6_fixed_grid=True unconditionally, for the same single-caller
    # reason as F2b.
    comptime if b_mxfp8:

        @__allow_legacy_any_origin_fields
        def kern_mx8() {
            var a_u8,
            var b_u8,
            var c_u8,
            var M_r,
            var K_r,
            var N_r,
            var M_p,
            var K_p,
            var N_p,
            var MC_m,
            var KC_m,
            var NC_m,
            var epi,
        }:
            matmul_hmx_body[
                dtype,
                num_cores_max,
                b_transposed,
                EpiType,
                b_mxfp8=True,  # caller-supplied MXFP8-compressed grid
            ](
                c_u8,
                a_u8,
                b_u8,
                M_r,
                K_r,
                N_r,
                M_p,
                K_p,
                N_p,
                MC_m,
                KC_m,
                NC_m,
                epi,
            )

        ctx.enqueue_closure(
            ctx.compile_closure[type_of(kern_mx8)](),
            kern_mx8,
            grid_dim=Dim(num_cores),
            block_dim=Dim(NPU_ALL_THREADS),
        )
        return

    # F1 (raw B, in-kernel prepack): at runtime pick the in-kernel cross-NSP
    # B-crouton prepack variant (b_auto_prepack=True kernel) over the fresh
    # per-tile croutonize (both flags False) when `generic_use_prepack` fires —
    # enough m-rows to amortize the one-time prepack, or a B panel wide enough
    # that the per-m-tile redundant croutonize dominates (see its definition for
    # the measured crossovers). Both variants consume the SAME
    # raw B_dev (the prepack croutonizes B in-kernel), so this is a pure
    # internal-strategy choice: it changes only MATMUL_GENERIC_KIND's own path
    # (not the disabled M/N/B-VTCM branches), needs no packed_b input, and leaves
    # the mo.matmul `not packed_b` assert untouched — but note it DOES apply on
    # the live mo.matmul path (large-M generic matmuls run the prepack variant
    # plus a per-call synchronize to free the shared grid, mirroring the old
    # cache branch's alloc/sync/free discipline).
    var use_prepack = generic_use_prepack(num_m_tiles, num_n_tiles)

    if use_prepack:
        var scratch_elems = generic_b_scratch_elems(
            p.KC, p.NC, num_n_tiles, num_k_tiles, num_cores
        )
        var b_scr = ctx.enqueue_create_buffer[dtype](scratch_elems)
        var b_scr_ptr = (
            b_scr.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin()
        )

        @__allow_legacy_any_origin_fields
        def kern_packed() {
            var a_u8,
            var b_u8,
            var c_u8,
            var M_r,
            var K_r,
            var N_r,
            var M_p,
            var K_p,
            var N_p,
            var MC_m,
            var KC_m,
            var NC_m,
            var epi,
            var b_scr_ptr,
        }:
            matmul_hmx_body[
                dtype,
                num_cores_max,
                b_transposed,
                EpiType,
                b_auto_prepack=True,  # in-kernel cross-NSP prepack of raw B_dev
            ](
                c_u8,
                a_u8,
                b_u8,
                M_r,
                K_r,
                N_r,
                M_p,
                K_p,
                N_p,
                MC_m,
                KC_m,
                NC_m,
                epi,
                b_scr_ptr,
            )

        ctx.enqueue_closure(
            ctx.compile_closure[type_of(kern_packed)](),
            kern_packed,
            grid_dim=Dim(num_cores),
            block_dim=Dim(NPU_ALL_THREADS),
        )
        ctx.synchronize()
        _ = b_scr^
        return

    @__allow_legacy_any_origin_fields
    def kern_m() {
        var a_u8,
        var b_u8,
        var c_u8,
        var M_r,
        var K_r,
        var N_r,
        var M_p,
        var K_p,
        var N_p,
        var MC_m,
        var KC_m,
        var NC_m,
        var epi,
    }:
        matmul_hmx_body[dtype, num_cores_max, b_transposed, EpiType](
            c_u8,
            a_u8,
            b_u8,
            M_r,
            K_r,
            N_r,
            M_p,
            K_p,
            N_p,
            MC_m,
            KC_m,
            NC_m,
            epi,
        )

    ctx.enqueue_closure(
        ctx.compile_closure[type_of(kern_m)](),
        kern_m,
        grid_dim=Dim(num_cores),
        block_dim=Dim(NPU_ALL_THREADS),
    )


def matmul_device_workspace_size[
    dtype: DType, num_cores: Int
](M: Int, K: Int, N: Int) -> Int:
    """Returns the bytes of the workspace that `matmul_device` takes for a
    matmul of `[M, K]` by `[K, N]`.

    Where the generic backend packs B once for every core, the workspace holds
    the packed grid. Elsewhere `matmul_device` doesn't read it, and the size is
    one element, because a launch rejects a buffer argument at address 0.

    Parameters:
        dtype: The element type.
        num_cores: The number of cores `matmul_device` is launched on.

    Args:
        M: The rows of `a` and `c`.
        K: The reduction length.
        N: The columns of `c`.

    Returns:
        The size of the workspace in bytes.
    """
    return (
        max(_generic_b_grid_elems[dtype, num_cores](M, K, N), 1)
        * size_of[dtype]()
    )


@inline(.always)
def _generic_b_grid_elems[
    dtype: DType, num_cores: Int
](M: Int, K: Int, N: Int) -> Int:
    """Returns the elements of the B grid that the generic backend packs B into
    once for every core, or 0 where `generic_use_prepack` leaves each tile to
    croutonize its own B.

    `matmul_device_workspace_size` and `_generic_device` both decide through
    this function, so the grid is never smaller than the prepack writes.
    """
    var M_pad = _pad_to_hmx(M)
    var N_pad = _pad_to_hmx(N)
    var K_pad = _pad_to_hmx(K)
    var p = get_matmul_params_generic[dtype, mxfp6_fixed_grid=False](
        M_pad, N_pad, K_pad
    )
    var num_n_tiles = ceildiv(N_pad, p.NC)
    if not generic_use_prepack(ceildiv(M_pad, p.MC), num_n_tiles):
        return 0
    return generic_b_scratch_elems(
        p.KC, p.NC, num_n_tiles, ceildiv(K_pad, p.KC), num_cores
    )


@inline(.always)
def _pad_to_hmx(dim: Int) -> Int:
    """Returns `dim` rounded up to the HMX tile edge of 32."""
    return ceildiv(dim, 32) * 32


def matmul_device[
    dtype: DType,
    //,
    num_cores: Int,
    b_transposed: Bool,
    static_M: Int = -1,
    static_K: Int = -1,
    static_N: Int = -1,
](
    c: Some[Storable],
    a: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    M: Int,
    K: Int,
    N: Int,
    workspace: Pointer[UInt8, MutUnsafeAnyOrigin],
):
    """Computes `C[M, N] = A[M, K] @ B` on the device, choosing the body there,
    for a launch on `num_cores` cores with every thread.

    It makes `_matmul_impl_inner`'s choice for a plain matmul of raw B and
    calls the body that `matmul` would launch, with the same parameters: the
    GEMV for one row, the batched GEMV in its band, and the generic backend
    for every other shape. Where `generic_use_prepack` picks it, the generic
    backend packs B once into `workspace`, a grid that every core reads, in
    place of the grid that `matmul` allocates for each call.

    When `static_M`, `static_K` and `static_N` are all known, the choice is
    made at compile time and the kernel holds only the chosen body. Otherwise
    it holds every body and chooses on the device.

    The bodies write `c` through `c.store[w](Coord(row, col), vals)`, once for
    each run of `w` columns of each output row, covering the `[M, N]` output
    exactly once and never a padded row or column. A declarative matmul passes
    its fused output, whose `store` runs the fused epilogue and writes the
    result.

    Parameters:
        dtype: The element type; fp16 only.
        num_cores: The number of cores the launch asks for.
        b_transposed: Whether `b` is `[N, K]` in place of `[K, N]`.
        static_M: `M` if it is known at compile time, or -1.
        static_K: `K` if it is known at compile time, or -1.
        static_N: `N` if it is known at compile time, or -1.

    Args:
        c: The `[M, N]` output.
        a: The `[M, K]` left operand.
        b: The right operand, `[N, K]` if `b_transposed`, else `[K, N]`.
        M: The rows of `a` and `c`.
        K: The reduction length.
        N: The columns of `c`.
        workspace: At least
            `matmul_device_workspace_size[dtype, num_cores](M, K, N)` bytes,
            which the call overwrites.
    """
    comptime assert dtype == .float16, "matmul_device: fp16 only"
    # Every launch pays for the size of the kernel's image, so with the shape
    # static only the chosen body is compiled in. M alone is not enough: the
    # rules also read K and N. The static values only choose the body; the
    # bodies still take M, K and N as run-time arguments.
    comptime static_shape = static_M >= 0 and static_K >= 0 and static_N >= 0
    comptime if static_shape:
        # `assert_mode="safe"` keeps this check in a normal build: the GEMVs
        # take their row count only from `static_M`, so a wrong one writes past
        # the output or leaves rows unwritten instead of failing.
        debug_assert[assert_mode="safe"](
            M == static_M and K == static_K and N == static_N,
            "matmul_device: the shape differs from its static shape",
        )
        comptime if b_transposed and _gemv_applies(static_M, static_K):
            gemv_store_kernel[dtype=dtype, num_cores=num_cores, unroll=8](
                c, a, b, K, N
            )
        elif b_transposed and _gemv_batch_band_applies(
            static_M, static_K, static_N
        ):
            gemv_batched_store_kernel[
                dtype=dtype,
                num_cores=num_cores,
                M=static_M,
                unroll=_gemv_batch_unroll(static_K),
            ](c, a, b, K, N)
        else:
            _generic_device[
                num_cores=num_cores,
                b_transposed=b_transposed,
                b_auto_prepack=_generic_b_grid_elems[dtype, num_cores](
                    static_M, static_K, static_N
                )
                > 0,
            ](c, a, b, M, K, N, workspace)
    else:
        comptime if b_transposed:
            if _gemv_applies(M, K):
                gemv_store_kernel[dtype=dtype, num_cores=num_cores, unroll=8](
                    c, a, b, K, N
                )
                return
            if _gemv_batch_band_applies(M, K, N):
                # M is a comptime parameter of the kernel, as in
                # `_dispatch_gemv_batched`.
                comptime for M_rows in range(2, _GEMV_BATCH_M_MAX + 1):
                    if M == M_rows:
                        if _gemv_batch_unroll(K) == 2:
                            gemv_batched_store_kernel[
                                dtype=dtype,
                                num_cores=num_cores,
                                M=M_rows,
                                unroll=2,
                            ](c, a, b, K, N)
                        else:
                            gemv_batched_store_kernel[
                                dtype=dtype,
                                num_cores=num_cores,
                                M=M_rows,
                                unroll=1,
                            ](c, a, b, K, N)
                return
        if _generic_b_grid_elems[dtype, num_cores](M, K, N) > 0:
            _generic_device[
                num_cores=num_cores,
                b_transposed=b_transposed,
                b_auto_prepack=True,
            ](c, a, b, M, K, N, workspace)
        else:
            _generic_device[
                num_cores=num_cores,
                b_transposed=b_transposed,
                b_auto_prepack=False,
            ](c, a, b, M, K, N, workspace)


@inline(.always)
def _generic_device[
    dtype: DType,
    //,
    num_cores: Int,
    b_transposed: Bool,
    b_auto_prepack: Bool,
](
    c: Some[Storable],
    a: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    M: Int,
    K: Int,
    N: Int,
    workspace: Pointer[UInt8, MutUnsafeAnyOrigin],
):
    """Runs the generic backend with `matmul`'s tiling. With `b_auto_prepack`
    the cores pack B once into `workspace`; without it each tile croutonizes
    its own B and `workspace` is unused."""
    var M_pad = _pad_to_hmx(M)
    var N_pad = _pad_to_hmx(N)
    var K_pad = _pad_to_hmx(K)
    var p = get_matmul_params_generic[dtype, mxfp6_fixed_grid=False](
        M_pad, N_pad, K_pad
    )
    matmul_universal_combined_kernel[
        dtype,
        MATMUL_GENERIC_KIND,
        b_transposed,
        b_auto_prepack=b_auto_prepack,
    ](
        a.unsafe_bitcast[UInt8](),
        b.unsafe_bitcast[UInt8](),
        c,
        Int32(M),
        Int32(K),
        Int32(N),
        Int32(M_pad),
        Int32(K_pad),
        Int32(N_pad),
        Int32(p.MC),
        Int32(p.KC),
        Int32(p.NC),
        Int32(num_cores),
        Int32(0),
        workspace,
    )


def matmul_mxfp6_device[
    num_cores: Int,
    gemv_win_chunks: Int = MXFP6_GEMV_WIN_CHUNKS,
    static_M: Int = -1,
    static_K: Int = -1,
    static_N: Int = -1,
](
    c: Some[Storable],
    a: Pointer[Float16, MutUnsafeAnyOrigin],
    b: Pointer[UInt8, MutUnsafeAnyOrigin],
    M: Int,
    K: Int,
    N: Int,
):
    """Computes `C[M, N] = A[M, K] @ dequant(B).T` on the device for the fixed
    MXFP6 grid `B`, choosing the body there, for a launch on `num_cores` cores
    with every thread.

    It makes `_matmul_impl_inner`'s choice for `b_mxfp6` and calls the body
    that `matmul` would launch, with the same parameters: the GEMV for one row,
    the batched GEMV in its band, and the generic backend's fixed-grid read for
    every other shape. `gemv_win_chunks` sets the one-row GEMV's window.

    The kernel holds only the bodies that a shape with the static dims can
    choose. With M, K and N all static, that is one body. A model's weights
    give K and N, which leave out the batched GEMV when N is past its band.

    The bodies write `c` through `c.store[w](Coord(row, col), vals)`, covering
    the `[M, N]` output exactly once.

    Parameters:
        num_cores: The number of cores the launch asks for.
        gemv_win_chunks: The one-row GEMV's chunks per weight transfer.
        static_M: `M` if it is known at compile time, or -1.
        static_K: `K` if it is known at compile time, or -1.
        static_N: `N` if it is known at compile time, or -1.

    Args:
        c: The `[M, N]` fp16 output.
        a: The `[M, K]` fp16 left operand.
        b: The MXFP6 grid of the `[N, K]` weight: `ceildiv(N, 32)` row-tiles
            of `ceildiv(K, 128)` chunks.
        M: The rows of `a` and `c`.
        K: The reduction length.
        N: The columns of `c`.
    """
    # Every launch pays for the size of the kernel's image. A dynamic dim
    # stands in as the value that admits the most bodies: one row for the
    # GEMV, the band's fewest rows for the batched GEMV, and K and N of 0,
    # since both rules bound them only from above.
    comptime gemv_M = static_M if static_M >= 0 else 1
    comptime band_M = static_M if static_M >= 0 else 2
    comptime any_K = static_K if static_K >= 0 else 0
    comptime any_N = static_N if static_N >= 0 else 0
    comptime gemv_reachable = _gemv_mxfp6_applies[gemv_win_chunks](
        gemv_M, any_K
    )
    comptime gemv_certain = static_M >= 0 and static_K >= 0 and gemv_reachable
    comptime band_reachable = (
        not gemv_certain and gemv_mxfp6_batch_band_applies(band_M, any_K, any_N)
    )
    comptime band_certain = (
        band_reachable and static_M >= 0 and static_K >= 0 and static_N >= 0
    )
    comptime if static_M >= 0 or static_K >= 0 or static_N >= 0:
        # `assert_mode="safe"` keeps this check in a normal build: the static
        # dims choose the bodies, so a wrong one writes past the output or
        # leaves rows unwritten instead of failing.
        debug_assert[assert_mode="safe"](
            (static_M < 0 or M == static_M)
            and (static_K < 0 or K == static_K)
            and (static_N < 0 or N == static_N),
            "matmul_mxfp6_device: the shape differs from its static dims",
        )
    comptime if gemv_reachable:
        if _gemv_mxfp6_applies[gemv_win_chunks](M, K):
            gemv_mxfp6_store_kernel[
                num_cores=num_cores, win_chunks=gemv_win_chunks
            ](c, a, b, K, N)
            return
    comptime if band_reachable:
        if gemv_mxfp6_batch_band_applies(M, K, N):
            # M is a comptime parameter of the kernel, as in
            # `_dispatch_gemv_mxfp6_batched`.
            comptime if static_M >= 0:
                gemv_mxfp6_batched_store_kernel[
                    num_cores=num_cores, M=static_M
                ](c, a, b, K, N)
            else:
                comptime for M_rows in range(2, _GEMV_MXFP6_BATCH_M_MAX + 1):
                    if M == M_rows:
                        gemv_mxfp6_batched_store_kernel[
                            num_cores=num_cores, M=M_rows
                        ](c, a, b, K, N)
            return
    comptime if not (gemv_certain or band_certain):
        _generic_mxfp6_device[num_cores=num_cores](c, a, b, M, K, N)


@inline(.always)
def _generic_mxfp6_device[
    num_cores: Int
](
    c: Some[Storable],
    a: Pointer[Float16, MutUnsafeAnyOrigin],
    b: Pointer[UInt8, MutUnsafeAnyOrigin],
    M: Int,
    K: Int,
    N: Int,
):
    """Runs the generic backend's fixed-grid MXFP6 read with `matmul`'s
    tiling."""
    comptime HMX_M: Int = 32
    var M_pad = ceildiv(M, HMX_M) * HMX_M
    var N_pad = ceildiv(N, HMX_M) * HMX_M
    var K_pad = ceildiv(K, HMX_M) * HMX_M
    var p = get_matmul_params_generic[.float16, mxfp6_fixed_grid=True](
        M_pad, N_pad, K_pad
    )
    matmul_universal_combined_kernel[
        .float16,
        MATMUL_GENERIC_KIND,
        b_transposed=True,
        b_mxfp6=True,
        b_mxfp6_fixed_grid=True,
    ](
        a.unsafe_bitcast[UInt8](),
        b,
        c,
        Int32(M),
        Int32(K),
        Int32(N),
        Int32(M_pad),
        Int32(K_pad),
        Int32(N_pad),
        Int32(p.MC),
        Int32(p.KC),
        Int32(p.NC),
        Int32(num_cores),
        Int32(0),
    )


def matmul[
    dtype: DType,
    //,
    num_cores: Int,
    tile_mode: Int = 1,
    b_transposed: Bool = False,
    b_packed: Bool = False,
    b_mxfp6: Bool = False,
    b_mxfp8: Bool = False,
](
    c: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    a: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    m: Int32,
    k: Int32,
    n: Int32,
    ctx: DeviceContext,
    packed_kc: Int = 0,
    packed_nc: Int = 0,
) raises:
    """`C[m, n] = sum_k A[m, k] * B[k, n]` (or B^T if b_transposed=True).

    `tile_mode` is accepted for signature compatibility but ignored.

    `b_packed=True` means `b` is already in HMX tile-major crouton layout, in
    tiles of `packed_kc` × `packed_nc` (see `matmul.packed`), so the per-call
    DMA+crouton pack of B is skipped. The generic backend reads it with that
    tile size. The tile size must pass `packed_kc_ok` and `packed_nc_ok` and
    divide the padded K and N, or the call raises. When `b_packed=False` and
    the shape routes to M-partition, B is auto-packed once into crouton layout
    on device (for both B layouts) before the matmul, so the thin M-partition
    k-loop always consumes pre-packed B.

    `b_mxfp6=True` means `b` is a caller-supplied tile-major grid of
    independently MXFP6-compressed (KC, NC) crouton tiles (see
    `DragonflyMatmulUniversal`'s b_mxfp6 docs); mutually exclusive with `b_packed`.

    `b_mxfp8=True` means `b` is the fixed, M-independent MXFP8 grid
    (`qaic.mxfp8`'s layout contract; the `matmul.mxfp8` dispatch):
    `ceildiv(N, 32)` row-tiles of `ceildiv(K, 128)` 4224-byte chunks. M=1 and
    the few-row decode band route to the HVX GEMV (`gemv_mxfp8.mojo`);
    everything else to the tiled fixed-grid decompress. Mutually exclusive
    with `b_packed` and `b_mxfp6`.
    """
    comptime assert (
        dtype == .float16
    ), "adapter matmul currently supports fp16 only"
    comptime assert not (
        b_mxfp8 and (b_packed or b_mxfp6)
    ), "b_mxfp8 names a different B format than b_packed/b_mxfp6"
    _matmul_impl_inner[
        dtype,
        num_cores,
        b_transposed,
        False,
        b_packed=b_packed,
        b_mxfp6=b_mxfp6,
        b_mxfp8=b_mxfp8,
    ](
        c,
        a,
        b,
        Int(m),
        Int(k),
        Int(n),
        matmul_no_epilogue,
        ctx,
        packed_kc=packed_kc,
        packed_nc=packed_nc,
    )


def matmul[
    dtype: DType,
    //,
    num_cores: Int,
    FuncType: RegisterPassable
    & ImplicitlyCopyable
    & def[w: SIMDLength, ot: DType](Int, Int, SIMD[ot, w]) -> SIMD[ot, w],
    tile_mode: Int = 1,
    b_transposed: Bool = False,
    b_packed: Bool = False,
    b_mxfp8: Bool = False,
    few_row_gemv: Bool = True,
](
    c: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    a: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    m: Int32,
    k: Int32,
    n: Int32,
    epilogue: FuncType,
    ctx: DeviceContext,
    packed_kc: Int = 0,
    packed_nc: Int = 0,
) raises:
    """Overload of `matmul` that takes a fused elementwise epilogue closure.

    `C[m, n] = epilogue(sum_k A[m, k] * B[k, n])`. The closure is invoked
    per HVX vector at the output store with no extra DDR pass. All three
    backends (M-partition, N-partition, B-VTCM) support fused epilogue.

    Closure signature:
        `def[w: SIMDLength, ot: DType](row: Int, col: Int, val: SIMD[ot, w]) -> SIMD[ot, w]`

    With `b_packed`, `packed_kc` and `packed_nc` give the tile size `b` was
    packed in, as in the overload without an epilogue.
    """
    comptime assert (
        dtype == .float16
    ), "adapter matmul currently supports fp16 only"
    comptime assert not (
        b_mxfp8 and b_packed
    ), "b_mxfp8 names a different B format than b_packed"
    _matmul_impl_inner[
        dtype,
        num_cores,
        b_transposed,
        True,
        b_packed=b_packed,
        b_mxfp8=b_mxfp8,
        few_row_gemv=few_row_gemv,
    ](
        c,
        a,
        b,
        Int(m),
        Int(k),
        Int(n),
        epilogue,
        ctx,
        packed_kc=packed_kc,
        packed_nc=packed_nc,
    )


def rms_norm_matmul_mxfp8[
    num_cores: Int, norm_eps: Float32
](
    c: Pointer[Float16, MutUnsafeAnyOrigin],
    normed: Pointer[Float16, MutUnsafeAnyOrigin],
    a: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    b: Pointer[UInt8, MutUnsafeAnyOrigin],
    m: Int,
    k: Int,
    n: Int,
    ctx: DeviceContext,
) raises:
    """`normed = rms_norm(a) * gamma`, then `c = normed @ dequant(b).T` over
    the fixed MXFP8 grid of `matmul[b_mxfp8=True]`.

    The norm is `mo.composite.reduce.rms_norm` with no weight offset, rounded
    before the weight. At M=1 the MXFP8 GEMV runs it on its staged
    activation, so both results take one launch; otherwise the `rms_norm`
    launch and then `matmul`. Both are bit-identical to the two launches.
    """
    if m == 1:
        var compiled = ctx.compile_function[
            gemv_mxfp8_rms_norm_kernel[
                num_cores=num_cores,
                norm_eps=norm_eps,
                win_chunks=MXFP8_GEMV_WIN_CHUNKS,
            ]
        ]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=num_cores),
            compiled,
            c,
            normed,
            a,
            gamma,
            b,
            k,
            n,
        )
        return
    rms_norm[num_cores=num_cores, multiply_before_cast=False](
        a, normed, gamma, m, k, norm_eps, Float16(0), ctx
    )
    matmul[num_cores=num_cores, tile_mode=1, b_transposed=True, b_mxfp8=True](
        c,
        normed,
        b.unsafe_bitcast[Float16](),
        Int32(m),
        Int32(k),
        Int32(n),
        ctx,
    )
