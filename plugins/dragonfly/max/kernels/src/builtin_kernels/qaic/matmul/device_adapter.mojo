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
"""Device-side adapter: exposes the matmul as `matmul_kernel` /
`matmul_impl` callable from inside another NSP kernel (e.g. convd,
sdpa.step1/step2/batched_step2, MLP.fused, MHA.in/out_projection).

The API accepts 3 scratch pointer arguments (a_scratch, b_scratch, c_packed)
for backward compatibility. They are no longer used internally — DragonflyMatmulUniversal
writes C directly from VTCM, eliminating the DDR packed-C round-trip.

The `has_epilogue: Bool` comptime flag selects fused vs unfused output:
- `has_epilogue=False` (default): plain matmul, no epilogue.
- `has_epilogue=True`: fused elementwise epilogue applied to each output
  vector as it is stored. Pass the epilogue closure; `EpiType` must satisfy
  the standard constraint.

`matmul_impl_with_rp_epi` is removed; callers use
`matmul_impl[..., has_epilogue=True](..., epilogue)` instead.
"""

from std.math import ceildiv
from std.sys import size_of
from qaic_std.target import (
    hmx_thread_id,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)

from qaic_max.sync import sync_threads

from ..pipeline import sync_threads_nsp_group
from .matmul_hmx import get_matmul_params_generic, spread_tiling
from .matmul_universal import DragonflyMatmulUniversal
from .matmul_smem_alloc import (
    generic_b_scratch_elems,
    generic_use_prepack,
)
from .epilogue import EpilogueStore, NoMatmulEpilogue, matmul_no_epilogue
from ..gemv import gemv_impl


# =====================================================================
# Scratch sizing helper. Computes worst-case (a, b, c_packed) element
# counts for a single matmul of shape (M, K, N). Callers allocate once
# and pass the pointers down. Scratch buffers are accepted by matmul_impl
# for backward compatibility but are unused by DragonflyMatmulUniversal.
# =====================================================================


def matmul_scratch_sizes[
    dtype: DType,
](M: Int, K: Int, N: Int, num_cores_max: Int) -> Tuple[Int, Int, Int]:
    """Returns (a_scratch_elems, b_scratch_elems, c_packed_elems) for a matmul
    of (M, K, N) at `num_cores_max`.

    Only `b_scratch_elems` is load-bearing. It sizes the shared DDR B-crouton
    grid that MATMUL_GENERIC_KIND's `b_auto_prepack` variant croutonizes B into
    (`generic_b_scratch_elems`), computed with the SAME `get_matmul_params_generic`
    tiling and the SAME `generic_use_prepack` gate that
    `matmul_impl` uses to take that branch — so the grid is exactly the size the
    device consumes (an undersized grid would be an out-of-bounds write on the
    shared, poison-prone device). When the prepack does not fire, `b_scratch` is
    never dereferenced, so a 1-element placeholder suffices (mirroring
    adapter.mojo, which only allocates the grid when the prepack fires).

    `a_scratch` / `c_packed` are legacy: `matmul_impl` accepts them for signature
    compatibility (fused-layer callers still pre-allocate + thread them through)
    but never dereferences them, so they are sized to a 1-element placeholder.
    """
    comptime HMX_M: Int = 32
    var M_pad = ceildiv(M, HMX_M) * HMX_M
    var N_pad = ceildiv(N, HMX_M) * HMX_M
    var K_pad = ceildiv(K, HMX_M) * HMX_M

    var num_cores = num_cores_max

    var pg = get_matmul_params_generic[dtype](M_pad, N_pad, K_pad)
    var num_m_tiles_g = ceildiv(M_pad, pg.MC)
    var num_n_tiles_g = ceildiv(N_pad, pg.NC)
    var b_elems = 1
    if generic_use_prepack(num_m_tiles_g, num_n_tiles_g):
        var num_k_tiles_g = ceildiv(K_pad, pg.KC)
        b_elems = generic_b_scratch_elems(
            pg.KC, pg.NC, num_n_tiles_g, num_k_tiles_g, num_cores
        )

    # a_scratch / c_packed are unused by the generic backend (see matmul_impl):
    # a 1-element placeholder keeps callers' enqueue_create_buffer valid.
    return Tuple[Int, Int, Int](1, b_elems, 1)


# =====================================================================
# matmul_impl — device-callable, @inline(.always). Routes through
# DragonflyMatmulUniversal with shape-driven backend selection. Scratch
# args (a_scratch, b_scratch, c_packed) are accepted but unused.
# =====================================================================


def matmul_impl[
    dtype: DType,
    //,
    num_cores: Int,
    EpiType: RegisterPassable
    & ImplicitlyCopyable
    & def[w: SIMDLength, ot: DType](Int, Int, SIMD[ot, w]) -> SIMD[ot, w],
    has_epilogue: Bool = False,
    tile_mode: Int = 1,
    b_transposed: Bool = False,
    b_packed: Bool = False,
](
    C: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    A: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    B: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    M: Int32,
    K: Int32,
    N: Int32,
    a_scratch: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    b_scratch: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    c_packed: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    epilogue: EpiType,
) -> Bool:
    """`C[M, N] = epilogue(sum_K A[M, K] * B[K, N])` (or B^T if b_transposed).

    Device-callable inline matmul. Caller allocates a/b/c_packed scratches
    once on the host (sized via `matmul_scratch_sizes`) and threads the
    pointers through for backward compatibility; they are unused internally.

    Set `has_epilogue=True` and pass an epilogue closure to fuse an
    elementwise transform at the output store. For no-epilogue calls, pass
    `NoMatmulEpilogue()` explicitly (or use the `has_epilogue=False` default).
    """
    comptime assert (
        dtype == .float16
    ), "device matmul currently supports fp16 only"

    # Decode fast path: a single-row (M=1) matmul against N×K weights is a
    # pure memory-bound GEMV. GEMV consumes raw N×K B (not crouton), so
    # pre-packed B cannot use it — packed M=1 falls through to the HMX backends.
    comptime if b_transposed and not b_packed:
        if Int(M) == 1 and Int(K) % 64 == 0:
            gemv_impl[num_cores=num_cores, unroll=8](
                EpilogueStore(C, 1, Int(N), epilogue), A, B, Int(K), Int(N)
            )
            return has_epilogue
        # The host dispatcher also routes 2..8 rows to a batched GEMV
        # (`adapter._gemv_batch_band_applies`). Deliberately not mirrored here:
        # this dispatcher's only caller is `convd_impl`, whose default bias mode
        # fuses an epilogue, which that band excludes.

    comptime HMX_M: Int = 32
    var M_i = Int(M)
    var K_i = Int(K)
    var N_i = Int(N)
    var M_pad = ceildiv(M_i, HMX_M) * HMX_M
    var N_pad = ceildiv(N_i, HMX_M) * HMX_M
    var K_pad = ceildiv(K_i, HMX_M) * HMX_M

    var nsp_id = Int(npu_core_idx())
    var thread_id = UInt32(npu_thread_idx())
    var is_hmx = thread_id == UInt32(hmx_thread_id())

    var A_u8 = A.unsafe_bitcast[UInt8]()
    var B_u8 = B.unsafe_bitcast[UInt8]()

    var store = EpilogueStore(C, M_i, N_i, epilogue)

    # b_scratch: the shared DDR B-crouton grid. Written only by
    # MATMUL_GENERIC_KIND's b_auto_prepack variant, which croutonizes B once into
    # it for large-M shapes (see the generic dispatch below). The fresh generic
    # path and the caller-packed path never dereference it. matmul_scratch_sizes
    # sizes it to cover the generic auto-prepack (generic_b_scratch_elems)
    # layout.
    var b_scratch_u8 = b_scratch.unsafe_bitcast[UInt8]()

    # Generic dispatch (the only non-GEMV path): disjoint per-NSP output-tile
    # blocks, batched (k-outer, tile-inner) k-loop. Mirrors adapter.mojo's host
    # generic dispatch (three mutually-exclusive B modes), minus the host-only
    # enqueue/allocate/synchronize (this runs device-side and cannot allocate DDR
    # or launch a kernel — b_scratch is supplied by the host caller, sized by
    # matmul_scratch_sizes to cover the auto-prepack grid):
    #
    #   b_packed=True (caller-packed): B_dev is ALREADY a tile-major crouton grid
    #     — read it directly, no in-kernel prepack, b_scratch untouched.
    #   b_auto_prepack=True (raw B, large M or very wide N): croutonize B ONCE into
    #     the shared b_scratch grid (all NSPs round-robin + one cross-NSP barrier),
    #     then read it back — enabled by `generic_use_prepack` (enough m-rows, or a
    #     wide-enough B panel that the redundant croutonize dominates).
    #   both False (raw B, small M): fresh per-tile croutonize of both A and B, no
    #     DDR scratch, no cross-NSP sync.
    #
    # The three are comptime-distinct DragonflyMatmulUniversal specializations; the
    # b_auto_prepack-vs-fresh choice is a runtime `if` (both compile), matching
    # how adapter.mojo picks kern_packed vs kern_m at run time.
    var p = get_matmul_params_generic[dtype](M_pad, N_pad, K_pad)

    comptime if b_packed:
        DragonflyMatmulUniversal[
            dtype,
            b_transposed,
            True,  # b_packed: caller already packed B; read B_dev directly
            False,  # b_auto_prepack
        ].run(
            A_u8,
            B_u8,
            b_scratch_u8,
            M_i,
            K_i,
            N_i,
            M_pad,
            K_pad,
            N_pad,
            p.MC,
            p.KC,
            p.NC,
            num_cores,
            0,
            nsp_id,
            thread_id,
            is_hmx,
            store,
        )
        return True

    var num_m_tiles = ceildiv(M_pad, p.MC)
    var num_n_tiles = ceildiv(N_pad, p.NC)
    if generic_use_prepack(num_m_tiles, num_n_tiles):
        # In-kernel cross-NSP prepack of raw B_dev into the host-supplied
        # b_scratch grid (matmul_scratch_sizes covers generic_b_scratch_elems for
        # this shape). The in-kernel all-NSP barrier fences the shared-grid
        # writes; no host synchronize is needed (unlike adapter.mojo, whose sync
        # only exists to free its per-call allocation).
        DragonflyMatmulUniversal[
            dtype,
            b_transposed,
            False,  # b_packed
            True,  # b_auto_prepack: in-kernel cross-NSP prepack of raw B_dev
        ].run(
            A_u8,
            B_u8,
            b_scratch_u8,
            M_i,
            K_i,
            N_i,
            M_pad,
            K_pad,
            N_pad,
            p.MC,
            p.KC,
            p.NC,
            num_cores,
            0,
            nsp_id,
            thread_id,
            is_hmx,
            store,
        )
        return True

    DragonflyMatmulUniversal[
        dtype,
        b_transposed,
        False,  # b_packed: fresh per-tile croutonize of raw B_dev
    ].run(
        A_u8,
        B_u8,
        b_scratch_u8,
        M_i,
        K_i,
        N_i,
        M_pad,
        K_pad,
        N_pad,
        p.MC,
        p.KC,
        p.NC,
        num_cores,
        0,
        nsp_id,
        thread_id,
        is_hmx,
        store,
    )
    return True


# =====================================================================
# matmul_kernel — @inline(.never) alias of matmul_impl. Use this when you
# want the matmul as a separate device-callable function (not inlined).
# =====================================================================


@inline(.never)
def matmul_kernel[
    dtype: DType,
    //,
    num_cores: Int,
    tile_mode: Int = 1,
    b_transposed: Bool = False,
    b_packed: Bool = False,
](
    C: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    A: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    B: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    M: Int32,
    K: Int32,
    N: Int32,
    a_scratch: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    b_scratch: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    c_packed: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
):
    _ = matmul_impl[
        dtype=dtype,
        num_cores,
        has_epilogue=False,
        tile_mode=tile_mode,
        b_transposed=b_transposed,
        b_packed=b_packed,
    ](C, A, B, M, K, N, a_scratch, b_scratch, c_packed, matmul_no_epilogue)


# =====================================================================
# matmul_hmx_body — the tiled HMX matmul as a stage a larger kernel calls.
# =====================================================================


@fieldwise_init
struct HmxMatmulGeometry(TrivialRegisterPassable):
    """Padded shape, tile sizes and B prepack decision of one HMX matmul.

    The host launcher computes these once per call and captures them in its
    launch closure; a kernel that calls `matmul_hmx_body` from the device gets
    the same values from `matmul_hmx_geometry`.
    """

    var M_pad: Int32
    var K_pad: Int32
    var N_pad: Int32
    var MC: Int32
    var KC: Int32
    var NC: Int32
    var prepack: Bool
    """Whether `generic_use_prepack` fires, i.e. whether the raw fp16 `B` is
    croutonized once into the shared scratch (`b_auto_prepack=True`)."""


def matmul_hmx_geometry[
    dtype: DType, b_mxfp8: Bool = False
](M: Int, K: Int, N: Int, num_cores: Int = 1) -> HmxMatmulGeometry:
    """Computes the tile geometry the host launcher (`adapter.matmul`) derives
    for an `M x K x N` matmul, for a device caller that has no host to do it.

    Must stay value-identical to the launcher's own computation
    (`get_matmul_params_generic` on the 32-padded shape, and the
    `generic_use_prepack` gate); `test_matmul_hmx_geometry` compares the two
    on the device at the GLM prefill shapes. A caller that passes the
    `num_cores` it runs on also gets the narrower tiles of `spread_tiling`
    when the launcher's would leave cores idle (not for a prepacked B, whose
    grid fixes NC); the output is the same.
    """
    comptime HMX_M: Int = 32
    var M_pad = ceildiv(M, HMX_M) * HMX_M
    var N_pad = ceildiv(N, HMX_M) * HMX_M
    var K_pad = ceildiv(K, HMX_M) * HMX_M
    var p = get_matmul_params_generic[dtype, mxfp6_fixed_grid=b_mxfp8](
        M_pad, N_pad, K_pad
    )
    var prepack = generic_use_prepack(
        ceildiv(M_pad, p.MC), ceildiv(N_pad, p.NC)
    )
    var MC = p.MC
    var NC = p.NC
    if num_cores > 1 and not prepack:
        var tiling = spread_tiling[True, b_mxfp8](
            M, K, N, M_pad, N_pad, p.MC, p.KC, p.NC, num_cores
        )
        MC = tiling[0]
        NC = tiling[1]
    return HmxMatmulGeometry(
        Int32(M_pad),
        Int32(K_pad),
        Int32(N_pad),
        Int32(MC),
        Int32(p.KC),
        Int32(NC),
        prepack,
    )


@inline(.never)
def matmul_hmx_body[
    dtype: DType,
    num_cores: Int,
    b_transposed: Bool,
    EpiType: RegisterPassable
    & ImplicitlyCopyable
    & def[w: SIMDLength, ot: DType](Int, Int, SIMD[ot, w]) -> SIMD[ot, w],
    b_auto_prepack: Bool = False,
    b_mxfp8: Bool = False,
](
    C: Pointer[UInt8, MutUnsafeAnyOrigin],
    A: Pointer[UInt8, MutUnsafeAnyOrigin],
    B: Pointer[UInt8, MutUnsafeAnyOrigin],
    M: Int32,
    K: Int32,
    N: Int32,
    M_pad: Int32,
    K_pad: Int32,
    N_pad: Int32,
    MC: Int32,
    KC: Int32,
    NC: Int32,
    epilogue: EpiType,
    b_scratch: Pointer[UInt8, MutUnsafeAnyOrigin] = Pointer[
        UInt8, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
):
    """`C[M, N] = epilogue(sum_K A[M, K] * B[K, N])` (or B^T if b_transposed)
    on the HMX tile backend, for any `M` (the token count of a prefill GEMM).

    The tile geometry (`M_pad`..`NC`) is an argument: the host launcher
    (`adapter.matmul`) computes it on the host and captures it in its launch
    closure, so the device does no shape arithmetic; a kernel with no host
    gets it from `matmul_hmx_geometry`. `b_auto_prepack` is the launcher's
    choice between the two raw-B variants and must equal the geometry's
    `prepack`; it is comptime so that each launch compiles only its own
    variant.

    Runs on the threads of the launch it is called from, which must be an
    NPU launch of at least `min(num_cores, npu_num_cores())` cores and all
    `NPU_ALL_THREADS` threads. `b_mxfp8=True` reads `B` as the fixed MXFP8
    grid (`matmul.mxfp8`'s operand); otherwise `B` is raw fp16 and, with
    `b_auto_prepack`, is croutonized once into `b_scratch` (sized by
    `matmul_scratch_sizes`) behind an all-NSP barrier. `b_scratch` is never
    read without it. Two calls that both prepack must be separated by a
    cross-NSP barrier, since they share `b_scratch`. The GEMV decode bands
    (`M == 1` and few rows) are not part of this body; callers that need them
    dispatch before calling it.

    `@inline(.never)` is load-bearing for the same reason as
    `matmul_universal_combined_kernel`'s (fusing the chain into the enqueued
    closure hangs the Dragonfly JIT); the driver clamps a launch to the NSPs that
    exist, so the tile partition uses `min(num_cores, npu_num_cores())`.
    """
    var cores = min(num_cores, Int(npu_num_cores()))
    var nsp_id = Int(npu_core_idx())
    var thread_id = UInt32(npu_thread_idx())
    var is_hmx = thread_id == UInt32(hmx_thread_id())
    var store = EpilogueStore(
        C.unsafe_bitcast[Scalar[dtype]](), Int(M), Int(N), epilogue
    )

    DragonflyMatmulUniversal[
        dtype,
        b_transposed,
        False,  # b_packed
        b_auto_prepack,
        False,  # b_mxfp6
        b_mxfp8,  # b_mxfp6_fixed_grid: the checkpoint's fixed grid
        False,  # b_mxfp4
        b_mxfp8,  # caller-supplied MXFP8-compressed grid
    ].run(
        A,
        B,
        b_scratch,
        Int(M),
        Int(K),
        Int(N),
        Int(M_pad),
        Int(K_pad),
        Int(N_pad),
        Int(MC),
        Int(KC),
        Int(NC),
        cores,
        0,
        nsp_id,
        thread_id,
        is_hmx,
        store,
    )


@inline(.never)
def matmul_hmx_batched_body[
    dtype: DType,
    num_cores: Int,
    b_transposed: Bool,
](
    C: Pointer[UInt8, MutUnsafeAnyOrigin],
    A: Pointer[UInt8, MutUnsafeAnyOrigin],
    B: Pointer[UInt8, MutUnsafeAnyOrigin],
    batches: Int,
    M: Int,
    K: Int,
    N: Int,
    a_stride: Int,
    b_stride: Int,
    c_stride: Int,
    b_scratch: Pointer[UInt8, MutUnsafeAnyOrigin],
):
    """`C[i] = A[i] @ B[i]` (or `B[i]^T`) for `i` in `[0, batches)`, each a
    `matmul_hmx_body` over the whole machine, in order.

    The strides are in elements and may skip data between batches (the
    absorbed MLA products read one head's `W_UK` / `W_UV` rows out of
    `kv_b_proj`, whose per-head stride is `qk + v` rows, not `qk`). Only
    fp16 without an epilogue. `b_scratch` is shared by the batches, so when
    the shape prepacks B a cross-NSP barrier separates one batch's reads of it
    from the next batch's writes.
    """
    var cores = min(num_cores, Int(npu_num_cores()))
    var g = matmul_hmx_geometry[dtype](M, K, N, cores)
    var thread_id = UInt32(npu_thread_idx())
    var elem_bytes = size_of[dtype]()
    for i in range(batches):
        var c = C.unsafe_offset(i * c_stride * elem_bytes)
        var a = A.unsafe_offset(i * a_stride * elem_bytes)
        var b = B.unsafe_offset(i * b_stride * elem_bytes)
        if g.prepack:
            matmul_hmx_body[
                dtype=dtype,
                num_cores=num_cores,
                b_transposed=b_transposed,
                b_auto_prepack=True,
            ](
                c,
                a,
                b,
                Int32(M),
                Int32(K),
                Int32(N),
                g.M_pad,
                g.K_pad,
                g.N_pad,
                g.MC,
                g.KC,
                g.NC,
                matmul_no_epilogue,
                b_scratch,
            )
            if i + 1 < batches:
                if cores > 1:
                    sync_threads_nsp_group(
                        thread_id, (UInt32(1) << UInt32(cores)) - 1
                    )
                else:
                    sync_threads(thread_id)
        else:
            matmul_hmx_body[
                dtype=dtype,
                num_cores=num_cores,
                b_transposed=b_transposed,
            ](
                c,
                a,
                b,
                Int32(M),
                Int32(K),
                Int32(N),
                g.M_pad,
                g.K_pad,
                g.N_pad,
                g.MC,
                g.KC,
                g.NC,
                matmul_no_epilogue,
            )
