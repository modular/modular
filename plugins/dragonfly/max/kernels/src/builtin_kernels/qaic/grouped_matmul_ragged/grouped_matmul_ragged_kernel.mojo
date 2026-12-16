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
"""QAIC grouped matmul: per-tile compute and persistent kernel dispatch."""

from std.math import ceildiv
from std.sys import size_of
from max.gpu.host import DeviceContext, Dim
from qaic_std.target import hmx_thread_id, npu_core_idx, npu_thread_idx
from qaic_max.target import NPU_ALL_THREADS

from ..matmul.epilogue import EpilogueStore
from ..matmul.matmul_hmx import get_matmul_params_generic
from ..matmul.matmul_universal import DragonflyMatmulUniversal
from ..matmul.matmul_smem_alloc import generic_max_mc
from ..mxfp4 import (
    MXFP4_BLOCK_SIZE,
    MXFP4_NUM_BYTES_PER_CHUNK,
    MXFP4_NUM_ELEMENTS_PER_CHUNK,
)
from ..mxfp6 import (
    MXFP6_BLOCK_SIZE,
    MXFP6_NUM_BYTES_PER_CHUNK,
    MXFP6_NUM_ELEMENTS_PER_CHUNK,
)
from ..utils import DRAGONFLY_NUM_CORES
from .tile_scheduler import QAICGroupedMatmulRaggedScheduler


comptime _GROUPED_NUM_CORES: Int = DRAGONFLY_NUM_CORES
comptime _GROUPED_SCHED_MC: Int = 512

# When b_form="packed" (default), B must be pre-packed by the caller in
# K-tile-major crouton layout [num_k_tiles][num_n_tiles][KC × NC crouton].
# When b_form="transposed"/"row_major", B is raw [N,K]/[K,N] per expert and
# the BLIS backend packs it on-the-fly via double-buffered VTCM DMA.
# When b_form="mxfp6", B is each expert's real Gemma4-31B-checkpoint-style
# fixed, M-independent MXFP6 grid -- the SAME format and decode path
# `matmul.mxfp6` (`matmul/registrations.mojo`, `matmul_universal_impl.
# _dma_b`'s `b_mxfp6_fixed_grid=True` branch) already uses for the point-wise
# matmul; only the per-expert addressing wrapper around it is new here (see
# `compute_worktile_output` / `grouped_matmul_ragged_dispatch`'s docs).
# When b_form="mxfp4", B is the same fixed grid at MXFP4's width
# (`qaic/mxfp4.mojo`'s layout contract, the MiniMax-M3.1-Flash experts'
# format): identical chunk geometry, 2176-byte chunks, `_dma_b`'s `b_mxfp4`
# branch and `_decompress_mxfp6_b_tile_generic[b_mxfp4=True]` decode.
comptime _NC: Int = 256
# Packed-B crouton K-tile budget. Also fixes the generic backend's gm_KC for the
# packed path, which then feeds `generic_max_mc` to derive MC at fixed (KC, NC).
# Lowered from 3456 to 2048 so `kc_for(2816)` (Gemma4 gate/up K) picks KC=1408
# (num_k=2) instead of 2816 (num_k=1): at KC=2816 the depth-4 B ring alone forces
# generic_max_mc down to MC=64, so a 512-row scheduler tile is walked as 8 serial
# internal m-sub-tiles; KC=1408 lets MC reach 512 (num_m_tiles=1). On hardware
# (test_grouped_matmul_ragged) that speeds up gate/up at larger M (prefill
# multi-tile / ragged / hot-expert) and is neutral at decode/small-batch. Down
# (K=704) is unaffected: kc_for(704)=704 either way.
comptime _KC_BUDGET: Int = 2048  # 64 × HMX_K=32

# ===----------------------------------------------------------------------=== #
# kc_for
# ===----------------------------------------------------------------------=== #


def kc_for(K: Int) -> Int:
    """Largest multiple of 32 that divides K and is ≤ _KC_BUDGET."""
    var kc = (min(_KC_BUDGET, K) // 32) * 32
    while kc > 32 and K % kc != 0:
        kc -= 32
    return kc


# ===----------------------------------------------------------------------=== #
# compute_worktile_output
# ===----------------------------------------------------------------------=== #


@inline(.always)
def compute_worktile_output[
    dtype: DType,
    FuncType: RegisterPassable
    & ImplicitlyCopyable
    & def[w: SIMDLength, ot: DType](Int, Int, SIMD[ot, w]) -> SIMD[ot, w],
    b_form: StaticString = "packed",  # "packed" | "transposed" | "row_major" | "mxfp6" | "mxfp4"
    mc: Int = _GROUPED_SCHED_MC,
](
    A: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    B: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    C: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    M: Int,
    K: Int,
    N: Int,
    thread_id: UInt32,
    is_hmx: Bool,
    epilogue: FuncType,
    row_offset: Int,
):
    """Computes C[M, N] = A[M, K] @ B[N, K]^T for one scheduler work tile.

    B layout is selected by b_form:
    - "packed"     : K-tile-major crouton [num_k][num_n][KC×NC] — zero packing overhead.
    - "transposed" : raw [N, K] per expert, croutonized into VTCM per tile.
    - "row_major"  : raw [K, N] per expert, croutonized into VTCM per tile.
    - "mxfp6"      : each expert's real Gemma4-31B-checkpoint-style fixed,
                     M-independent MXFP6 grid (`_dma_b`'s `b_mxfp6_fixed_grid=
                     True` branch — the SAME format `matmul.mxfp6` already
                     decodes for the point-wise matmul; see the geometry note
                     below for why this dispatch's own (KC, NC) tile choice
                     never needs to match a fixed pre-pack shape here). Zero
                     packing overhead; HVX-decompressed into `Bc_crouton` per
                     tile before HMX.
    - "mxfp4"      : the same fixed grid at MXFP4's width (`qaic/mxfp4.mojo`,
                     the MiniMax-M3.1-Flash experts' format) — identical chunk
                     geometry with 2176-byte chunks, decoded by the same DMA
                     and decompress helpers via their `b_mxfp4` flag.

    Each work-tile is solved standalone on one NSP (num_cores=1 / nsp_id=0):
    all M rows of the tile belong to this NSP and there is no cross-NSP sync.

    `epilogue` is applied to each HVX vector as it is stored; pass an
    identity closure for a plain matmul. `row_offset` is added to the row
    coordinate the epilogue observes, so it sees the true global row in the
    caller's ragged tensor rather than this tile's local row range.
    """
    comptime HMX_M: Int = 32
    var M_pad = ceildiv(M, HMX_M) * HMX_M
    var N_pad = ceildiv(N, HMX_M) * HMX_M
    var K_pad = ceildiv(K, HMX_M) * HMX_M

    # Solve this work-tile with DragonflyMatmulUniversal (the generic backend) at
    # num_cores=1 (standalone single-NSP solve — the backend runs each NSP's
    # tile block independently with no cross-NSP sync, so num_cores=1 never
    # touches the cross-NSP barrier). b_form maps to (b_transposed, b_packed,
    # b_mxfp6):
    #   "packed"     -> b_transposed=True,  b_packed=True   (read the caller's
    #                   K-tile-major crouton grid in B directly; no packing)
    #   "transposed" -> b_transposed=True,  b_packed=False  (fresh croutonize
    #                   raw [N, K] in VTCM per tile)
    #   "row_major"  -> b_transposed=False, b_packed=False  (fresh croutonize
    #                   raw [K, N] in VTCM per tile)
    #   "mxfp6"      -> b_transposed=True,  b_mxfp6=True    (read the caller's
    #                   fixed MXFP6 grid; HVX-decompress per tile — same
    #                   decode path `matmul.mxfp6` uses point-wise)
    #   "mxfp4"      -> b_transposed=True,  b_mxfp4=True    (read the caller's
    #                   fixed MXFP4 grid; HVX-decompress per tile — the same
    #                   helpers at 4-bit width)
    # No DDR B scratch is needed: packed/mxfp6/mxfp4 read B directly and the
    # raw layouts croutonize into VTCM. The generic matmul API still takes a
    # dangling scratch pointer while b_auto_prepack is false.
    comptime b_transposed = b_form != "row_major"
    comptime b_caller_packed = b_form == "packed"
    comptime b_mxfp6 = b_form == "mxfp6"
    comptime b_mxfp4 = b_form == "mxfp4"
    # b_mxfp6_fixed_grid=True unconditionally below (mirrors adapter.mojo's
    # `_matmul_impl_inner`'s F2b branch, whose only caller — `matmul.mxfp6`
    # — likewise always sets it True): the fixed grid is keyed on the
    # tensor's real (N, K), never on this call's own (KC, NC) tile choice, so
    # it needs no MoE-specific converter or addressing scheme beyond the
    # per-expert byte stride `grouped_matmul_ragged_dispatch` computes below.
    # The flag's CHUNK_K-alignment constraint is width-independent, so
    # "mxfp4" sets it too.
    # There is no per-tile mini-tensor mode wired here (unlike
    # `test_matmul_mxfp6.mojo`'s own direct-dispatch fixture, which exercises
    # `b_mxfp6_fixed_grid=False`) — grouped matmul's only production MXFP6
    # producer would be an MoE-aware checkpoint converter writing this same
    # fixed grid per expert (not yet built; see the module docstring).

    # DragonflyMatmulUniversal has no row_offset parameter, so the caller's
    # epilogue sees the true global row while the store writes the tile's own
    # row of C.
    def offset_epilogue[
        w: SIMDLength, ot: DType
    ](r: Int, c: Int, v: SIMD[ot, w]) {var epilogue, var row_offset} -> SIMD[
        ot, w
    ]:
        return epilogue[w, ot](r + row_offset, c, v)

    var offset_store = EpilogueStore(C, M, N, offset_epilogue)

    # Tile geometry. For "packed" the crouton grid's KC/NC are fixed by the
    # external pre-pack format (kc_for(K) / _NC) and CANNOT be renegotiated,
    # so MC is the only free knob: shrink it via `generic_max_mc` so
    # MatmulGenericVtcm's footprint fits VTCM (a large single-K-tile KC — e.g.
    # gate/up's KC=2816 — makes the depth-4 B ring dominate the budget,
    # forcing MC well below the 512-row scheduler tile; the generic backend
    # then walks that one scheduler tile as ceildiv(M_pad, MC) serial
    # internal m-sub-tiles). "transposed"/"row_major"/"mxfp6"/"mxfp4" have no
    # such constraint, so get_matmul_params_generic picks MC/KC/NC normally.
    #
    # "mxfp6"/"mxfp4" specifically: unlike a caller-packed crouton grid, the
    # fixed MXFP grid's on-disk bytes are NOT reshaped by whatever (KC, NC) a
    # given call picks (see `_dma_b`'s b_mxfp6_fixed_grid docs) — so, in
    # general, get_matmul_params_generic being a function of M_pad (its
    # MC-pinning step re-caps KC once M_pad >= 2*MC_TARGET) would be fine even
    # if two work-tiles against the same expert resolved to different (KC,
    # NC). For THIS dispatch specifically it never even varies: every
    # work-tile's M here is <= sched_mc (_GROUPED_SCHED_MC=512), so M_pad
    # <= 512 always, structurally below the MC-pinning threshold
    # (2*MC_TARGET=1024) that is the only M-dependent branch in
    # get_matmul_params_generic — so (KC, NC) is the SAME for every work-tile
    # against a given (K, N) expert shape regardless of M_e. Verified for the
    # Gemma4 MoE shapes (gate/up K=2816 -> KC=1408, a multiple of 128, so
    # `_dma_b`'s pc*kc chunk-alignment debug_assert holds for every K-tile;
    # down K=704 -> single K-tile, pc always 0) and for MiniMax-M3.1's
    # (gate/up K=6144 -> KC=2048, chunk-aligned; down K=384 -> single
    # chunk-aligned K-tile).
    var gm_MC: Int
    var gm_KC: Int
    var gm_NC: Int
    comptime if b_form == "packed":
        gm_KC = kc_for(K_pad)
        gm_NC = _NC
        gm_MC = generic_max_mc(gm_KC, gm_NC, mc)
    else:
        var p = get_matmul_params_generic[
            dtype, mxfp6_fixed_grid=b_mxfp6 or b_mxfp4
        ](M_pad, N_pad, K_pad)
        gm_MC = p.MC
        gm_KC = p.KC
        gm_NC = p.NC

    var dangling_bscr = Pointer[UInt8, MutUnsafeAnyOrigin].unsafe_dangling()
    DragonflyMatmulUniversal[
        dtype,
        b_transposed,
        b_caller_packed,  # b_packed: caller-packed crouton grid (packed only)
        False,  # b_auto_prepack: fresh path croutonizes in VTCM
        b_mxfp6,  # b_mxfp6: caller-supplied MXFP6-compressed grid (mxfp6 only)
        b_mxfp6 or b_mxfp4,  # b_mxfp6_fixed_grid: real-checkpoint fixed grid,
        # same as `matmul.mxfp6`'s point-wise dispatch (True whenever either
        # compressed-B form runs; meaningless — and False — otherwise, per
        # DragonflyMatmulUniversal's docs).
        b_mxfp4,  # b_mxfp4: caller-supplied MXFP4-compressed grid (mxfp4 only)
    ].run(
        A.unsafe_bitcast[UInt8](),
        B.unsafe_bitcast[UInt8](),
        dangling_bscr,
        M,
        K,
        N,
        M_pad,
        K_pad,
        N_pad,
        gm_MC,
        gm_KC,
        gm_NC,
        1,  # num_cores (standalone single-NSP solve)
        0,  # NC_per_nsp (unused by generic)
        0,  # nsp_id
        thread_id,
        is_hmx,
        offset_store,
    )


# ===----------------------------------------------------------------------=== #
# grouped_matmul_ragged_dispatch
# ===----------------------------------------------------------------------=== #


def grouped_matmul_ragged_dispatch[
    dtype: DType,
    sched_mc: Int,
    num_cores: Int,
    FuncType: RegisterPassable
    & ImplicitlyCopyable
    & def[w: SIMDLength, ot: DType](Int, Int, SIMD[ot, w]) -> SIMD[ot, w],
    b_form: StaticString = "packed",  # "packed" | "transposed" | "row_major" | "mxfp6" | "mxfp4"
](
    ctx: DeviceContext,
    A: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    B: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    C: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    num_total_experts: Int,
    K: Int,
    N: Int,
    epilogue: FuncType,
) raises:
    """Builds and enqueues the persistent grouped matmul kernel closure.

    b_form selects the B layout:
    - "packed"     : B is K-tile-major crouton; per-expert stride = K * ceildiv(N, _NC) * _NC.
    - "transposed" : B is raw [E, N, K]; per-expert stride = N * K.
    - "row_major"  : B is raw [E, K, N]; per-expert stride = K * N.
    - "mxfp6"      : B is each expert's real Gemma4-31B-checkpoint-style fixed
                     MXFP6 grid (`ceildiv(N, 32)` row-tiles x `ceildiv(K, 128)`
                     chunks/tile x `MXFP6_NUM_BYTES_PER_CHUNK` bytes/chunk --
                     `matmul.mxfp6`'s exact format, see `_dma_b`'s
                     `b_mxfp6_fixed_grid` docs); per-expert stride =
                     ceildiv(N, 32) * ceildiv(K, 128) * MXFP6_NUM_BYTES_
                     PER_CHUNK / 2 (element units -- MXFP6_NUM_BYTES_PER_CHUNK
                     is always even).
    - "mxfp4"      : the same fixed grid at MXFP4's width (`qaic/mxfp4.mojo`'s
                     layout contract, the byte contract
                     `matmul.grouped.ragged.mxfp4` checks): per-expert
                     stride = ceildiv(N, 32) * ceildiv(K, 128) *
                     MXFP4_NUM_BYTES_PER_CHUNK / 2 (element units;
                     MXFP4_NUM_BYTES_PER_CHUNK = 2176 is even).

    `epilogue` is applied to each HVX vector as it is stored, for every
    scheduled tile, with the true global row in the caller's ragged C tensor
    and column in [0, N); pass an identity closure for a plain grouped
    matmul. `epilogue` is opaque here — this function never inspects what it
    computes.
    """
    var K_ = K
    var N_ = N
    var num_exp = num_total_experts

    @__allow_legacy_any_origin_fields
    def kernel() {
        var A,
        var B,
        var C,
        var expert_start_indices,
        var expert_ids,
        var num_exp,
        var K_,
        var N_,
        var epilogue,
    }:
        var nsp_id = Int(npu_core_idx())
        var thread_id = UInt32(npu_thread_idx())
        var is_hmx = thread_id == UInt32(hmx_thread_id())

        var scheduler = QAICGroupedMatmulRaggedScheduler[sched_mc](
            expert_start_indices, expert_ids, num_exp
        )

        # Per-expert B stride: comptime-chosen based on layout.
        var b_expert_stride: Int
        comptime if b_form == "packed":
            b_expert_stride = K_ * ceildiv(N_, _NC) * _NC
        elif b_form == "mxfp6":
            # Fixed-grid byte size is keyed on the tensor's real (N, K) alone
            # (never on this dispatch's own (KC, NC) tile choice) -- the SAME
            # formula `matmul/registrations.mojo`'s `MatmulMxfp6.execute` and
            # `_dma_b`'s b_mxfp6_fixed_grid branch use for the point-wise op.
            comptime CHUNK_K: Int = MXFP6_NUM_ELEMENTS_PER_CHUNK // MXFP6_BLOCK_SIZE
            var num_row_tiles_mx = ceildiv(N_, MXFP6_BLOCK_SIZE)
            var num_chunks_per_tile_mx = ceildiv(K_, CHUNK_K)
            b_expert_stride = (
                num_row_tiles_mx
                * num_chunks_per_tile_mx
                * MXFP6_NUM_BYTES_PER_CHUNK
                // size_of[Scalar[dtype]]()
            )
        elif b_form == "mxfp4":
            # The same fixed-grid formula at MXFP4's 2176-byte chunk stride
            # (`qaic/mxfp4.mojo`'s layout contract — the byte contract
            # `matmul.grouped.ragged.mxfp4` checks on `b`).
            comptime CHUNK_K: Int = MXFP4_NUM_ELEMENTS_PER_CHUNK // MXFP4_BLOCK_SIZE
            var num_row_tiles_mx = ceildiv(N_, MXFP4_BLOCK_SIZE)
            var num_chunks_per_tile_mx = ceildiv(K_, CHUNK_K)
            b_expert_stride = (
                num_row_tiles_mx
                * num_chunks_per_tile_mx
                * MXFP4_NUM_BYTES_PER_CHUNK
                // size_of[Scalar[dtype]]()
            )
        else:
            b_expert_stride = (
                N_ * K_
            )  # same element count for both "transposed" and "row_major"

        while True:
            var work = scheduler.fetch_next_work(nsp_id, num_cores)
            if work.is_done():
                break
            if not work.is_valid():
                continue

            compute_worktile_output[
                dtype,
                b_form=b_form,
                mc=sched_mc,
            ](
                A.unsafe_offset(work.a_row_start * K_),
                B.unsafe_offset(work.expert_id * b_expert_stride),
                C.unsafe_offset(work.a_row_start * N_),
                work.m_count,
                K_,
                N_,
                thread_id,
                is_hmx,
                epilogue,
                work.a_row_start,
            )

    var func = ctx.compile_closure[type_of(kernel)]()
    ctx.enqueue_closure(
        func,
        kernel,
        grid_dim=Dim(num_cores),
        block_dim=Dim(NPU_ALL_THREADS),
    )
