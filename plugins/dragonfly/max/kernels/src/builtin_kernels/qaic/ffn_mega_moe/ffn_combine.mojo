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
"""Phase B of the fused `moe.combine` on dragonfly: the token-partitioned
weighted sum, shared by `ffn_mega_kernel` (inline after the phase seam) and
by `ffn_combine_kernel`, the same loop as its own launch so it can be proven
against `moe.combine` on its own.

`out[t, h] = sum_k router_weight[t, k] * partial[t, k, h]`, fp32
accumulation in `k` order, output-dtype store: the same arithmetic as
`moe_combine.mojo`.

Partials layout, row-major `[num_tokens * TOP_K, hidden]` in EXPERT-SORTED
row order: row `p` is the `p`-th row of the grouped matmul's output, the
order phase A's stage-3 tail stores it in with its ordinary contiguous 2D
chunk store (spec 7.5.7, option B'). The permute lives on this side: token
`t`'s `k`-th partial is row `restore_token_order[t * TOP_K + k]`, the
inverse map `moe.create.indices` already produces. Once decroutonized a
row is one contiguous `hidden * 2`-byte run, so the gather is one linear
descriptor per row, `TB * TOP_K` per tile, and the tile lands in the
staging slot in token-major order: exactly the `expert_out[t, k, :]`
`moe.combine` reads.

When phase A split each expert into `NUM_SPLIT` slices of `moe_dim`, every
slice stored a partial of the expert's row in its own `[num_tokens * TOP_K,
hidden]` plane of `partials`, and `partial[t, k, h]` is their sum: the fp32
accumulation runs over `k` within each slice, slice after slice. The tile
then holds the `TOP_K` rows of every plane per token, plane-major within the
token.

Schedule, per core over its contiguous token range (spec 4.5): TB-token
tiles, a two-slot partials ring fed by the per-row gather of one tile (its
`TB * TOP_K` restore indices first staged into VTCM by one small DMA the
DMA thread waits before it reads them), the lanes summing straight into a
two-slot row-major staging ring, and one linear store per tile. Both rings
are depth 2: a deeper ring on a store path fails at launch 255. The
DMA thread issues and waits, the vector
lanes compute, and every barrier is the whole core, so no masked barrier
is involved.
"""

from std.math import ceildiv, gcd
from std.sys import size_of
from max.gpu.host import DeviceContext, Dim
from qaic_max.qshim import (
    qshim_get_base_vtcm_addr,
    qshim_udma_wait,
)
from qaic_max.sync import sync_threads
from qaic_max.target import (
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
    NPU_ALL_THREADS,
)

from .ffn_io import FFN_DMA_TID
from .ffn_vector import (
    FFN_NUM_LANES,
    _ffn_combine_rm,
    _ffn_combine_rm_sliced,
)

from ..utils import DRAGONFLY_NUM_CORES
from qaic_max.dma import DMAOps
from .ffn_vtcm import FFN_OFFSET0_PAD, FFN_VTCM_BUDGET


@inline(.always)
def ffn_combine_tile_align[TOP_K: Int]() -> Int:
    """Token granule of the per-core ranges and of the tile height (spec 13
    item 11): a multiple of `32 / gcd(TOP_K, 32)` partial rows per range so
    the ranges stay row-block aligned, and an even token count. With
    row-major partials neither is a correctness requirement any more; the
    granule is kept so the partition is the one the spec describes.
    """
    return max(32 // gcd(TOP_K, 32), 2)


@inline(.always)
def ffn_combine_partials_bytes[TOP_K: Int](num_tokens: Int, hidden: Int) -> Int:
    """Bytes of the row-major partials buffer for `num_tokens` tokens."""
    return num_tokens * TOP_K * hidden * 2


@inline(.always)
def ffn_combine_idx_bytes[TOP_K: Int](tb: Int) -> Int:
    """Bytes of the staged restore-index window of one `tb`-token tile,
    padded to a whole 128-byte line so the partials slot after it stays
    vector aligned."""
    return (tb * TOP_K * 4 + 127) // 128 * 128


@inline(.always)
def ffn_combine_working_set[
    TOP_K: Int
](tb: Int, hidden: Int, slices: Int = 1) -> Int:
    """Bytes of the phase-B arena at tile height `tb` over `slices` partials
    planes, in layout order: the restore-index window, two partials slots,
    two row-major staging slots. `_ffn_combine_phase_b` carves its slots from
    the arena base in this order; the two must agree."""
    return (
        ffn_combine_idx_bytes[TOP_K](tb)
        + 2 * (TOP_K * slices + 1) * tb * hidden * 2
    )


@inline(.always)
def ffn_combine_plan_dims[
    TOP_K: Int
](
    num_tokens: Int,
    hidden: Int,
    num_cores: Int,
    arena_bytes: Int,
    slices: Int = 1,
) -> Tuple[Int, Int]:
    """`(per_core, tb)` of `ffn_combine_plan` without the error: `tb` is 0 when
    one granule of tokens does not fit `arena_bytes`. Pure integer
    arithmetic."""
    var align = ffn_combine_tile_align[TOP_K]()
    var per_core = ceildiv(ceildiv(num_tokens, num_cores), align) * align
    var per_token = 2 * (TOP_K * slices + 1) * hidden * 2 + TOP_K * 4
    var tb = (arena_bytes // per_token) // align * align
    while tb >= align and ffn_combine_working_set[TOP_K](tb, hidden, slices) > (
        arena_bytes
    ):
        tb -= align
    if tb < align:
        return (per_core, 0)
    return (per_core, min(tb, per_core))


def ffn_combine_plan[
    TOP_K: Int
](
    num_tokens: Int,
    hidden: Int,
    num_cores: Int,
    arena_bytes: Int,
    mut per_core: Int,
    mut tb: Int,
    slices: Int = 1,
) raises:
    """Host side of the schedule: the per-core token range (`ceildiv` over
    the cores, rounded up to the tile granule) and the tile height, the
    largest granule multiple whose working set (`ffn_combine_working_set`:
    the index window plus the double-buffered partials and staging, over
    `slices` partials planes) fits `arena_bytes`, capped at the per-core
    range (`ffn_combine_plan_dims` is the same arithmetic without the
    error)."""
    var plan = ffn_combine_plan_dims[TOP_K](
        num_tokens, hidden, num_cores, arena_bytes, slices
    )
    per_core = plan[0]
    tb = plan[1]
    if tb < 1:
        raise Error(
            "ffn_combine_plan: one tile of ",
            ffn_combine_tile_align[TOP_K](),
            " tokens at TOP_K ",
            TOP_K,
            ", hidden ",
            hidden,
            " does not fit the VTCM arena",
        )


@inline(.always)
def _ffn_combine_issue_gather[
    TOP_K: Int, NUM_SPLIT: Int = 1
](
    thread_id: UInt32,
    partials: Pointer[UInt8, MutUnsafeAnyOrigin],
    restore: Pointer[UInt32, MutUnsafeAnyOrigin],
    idx: Pointer[UInt8, MutUnsafeAnyOrigin],
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
    tok0: Int,
    n: Int,
    hidden: Int,
    plane_bytes: Int = 0,
) -> UInt32:
    """Gathers the partial rows of tokens `[tok0, tok0 + n)` into `dst` in
    token-major order: slot `i` of the tile (`i = (t - tok0) * TOP_K + k`)
    receives partials row `restore[tok0 * TOP_K + i]`. The `n * TOP_K`
    indices are first DMAed to `idx` and waited (the only wait here; the
    descriptors are built from them), then one linear descriptor per row,
    the last an ordering point so its handle, the one returned, covers every
    row. DMA thread only. Under a split, slot `((t - tok0) * NUM_SPLIT + s) *
    TOP_K + k` receives that row of plane `s`, the planes `plane_bytes`
    apart."""
    var rows = n * TOP_K
    var h_idx = DMAOps.submit_linear(
        thread_id,
        restore.unsafe_offset(tok0 * TOP_K).unsafe_bitcast[UInt8](),
        UInt32(rows * 4),
        idx,
        True,
        0,
    )
    _ = qshim_udma_wait(h_idx)
    var ridx = idx.unsafe_bitcast[UInt32]()
    var row_bytes = hidden * 2
    var h: UInt32 = 0
    comptime if NUM_SPLIT > 1:
        var last = rows * NUM_SPLIT - 1
        for t in range(n):
            for s in range(NUM_SPLIT):
                for k in range(TOP_K):
                    var r = t * TOP_K + k
                    var slot = (t * NUM_SPLIT + s) * TOP_K + k
                    var is_last = slot == last
                    h = DMAOps.submit_linear(
                        thread_id,
                        partials.unsafe_offset(
                            s * plane_bytes
                            + Int(ridx.unsafe_offset(r)[]) * row_bytes
                        ),
                        UInt32(row_bytes),
                        dst.unsafe_offset(slot * row_bytes),
                        is_last,
                        DMAOps._descriptor_order(0, is_last, last > 0),
                    )
    else:
        for r in range(rows):
            var last = r == rows - 1
            h = DMAOps.submit_linear(
                thread_id,
                partials.unsafe_offset(
                    Int(ridx.unsafe_offset(r)[]) * row_bytes
                ),
                UInt32(row_bytes),
                dst.unsafe_offset(r * row_bytes),
                last,
                DMAOps._descriptor_order(0, last, rows > 1),
            )
    return h


@inline(.always)
def _ffn_combine_phase_b[
    dtype: DType,
    TOP_K: Int,
    out_dtype: DType,
    NUM_LANES: Int,
    NUM_SPLIT: Int = 1,
](
    thread_id: UInt32,
    is_dma: Bool,
    is_lane: Bool,
    lane: UInt32,
    partials: Pointer[UInt8, MutUnsafeAnyOrigin],
    restore: Pointer[UInt32, MutUnsafeAnyOrigin],
    router_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    C_dev: Pointer[UInt8, MutUnsafeAnyOrigin],
    tok_lo: Int,
    tok_hi: Int,
    hidden: Int,
    tb: Int,
    arena: Pointer[UInt8, MutUnsafeAnyOrigin],
    plane_bytes: Int = 0,
):
    """The per-core phase-B loop over tokens `[tok_lo, tok_hi)` in `tb`-token
    tiles; see the module docstring for the schedule. `arena` is the base of
    `ffn_combine_working_set[TOP_K](tb, hidden)` bytes of VTCM, carved in
    that helper's order: the restore-index window, the two partials slots
    (`tb * TOP_K * hidden * 2` bytes each), the two row-major staging slots
    (`tb * hidden * 2`). Every thread of the core calls this, an empty range
    included (it then only reaches the final barrier). `C_dev` is the
    row-major `[num_tokens, hidden]` output. Under a split, `partials` holds
    `NUM_SPLIT` planes `plane_bytes` apart and each partials slot all of
    them, `NUM_SPLIT` times as large.
    """
    var pb_bytes = tb * TOP_K * NUM_SPLIT * hidden * 2
    var out_bytes = tb * hidden * 2
    var idx = arena
    var pb0 = idx.unsafe_offset(ffn_combine_idx_bytes[TOP_K](tb))
    var pb1 = pb0.unsafe_offset(pb_bytes)
    var out0 = pb1.unsafe_offset(pb_bytes)
    var out1 = out0.unsafe_offset(out_bytes)
    var n_tiles = ceildiv(max(tok_hi - tok_lo, 0), tb)
    var h_pb = Array[UInt32, 2](fill=UInt32(0))
    var h_out = Array[UInt32, 2](fill=UInt32(0))
    var out_pending = Array[Bool, 2](fill=False)

    if is_dma and n_tiles > 0:
        h_pb[0] = _ffn_combine_issue_gather[TOP_K, NUM_SPLIT](
            thread_id,
            partials,
            restore,
            idx,
            pb0,
            tok_lo,
            min(tb, tok_hi - tok_lo),
            hidden,
            plane_bytes,
        )
    for i in range(n_tiles):
        var slot = i % 2
        var pb = pb0 if slot == 0 else pb1
        var out = out0 if slot == 0 else out1
        var t0 = tok_lo + i * tb
        var n = min(tb, tok_hi - t0)
        if is_dma:
            # The other slot was consumed by tile i-1, fenced by its Bb; the
            # index window was consumed when tile i's gather was built.
            if i + 1 < n_tiles:
                var t1 = t0 + tb
                h_pb[1 - slot] = _ffn_combine_issue_gather[TOP_K, NUM_SPLIT](
                    thread_id,
                    partials,
                    restore,
                    idx,
                    pb1 if slot == 0 else pb0,
                    t1,
                    min(tb, tok_hi - t1),
                    hidden,
                    plane_bytes,
                )
            _ = qshim_udma_wait(h_pb[slot])
            # Tile i-2's store read this staging slot.
            if out_pending[slot]:
                _ = qshim_udma_wait(h_out[slot])
                out_pending[slot] = False
        sync_threads(thread_id)  # Ba: partials landed, staging slot free
        if is_lane:
            comptime if NUM_SPLIT > 1:
                _ffn_combine_rm_sliced[dtype, TOP_K, out_dtype, NUM_LANES](
                    pb,
                    router_w.unsafe_offset(t0 * TOP_K),
                    out,
                    n,
                    hidden,
                    lane,
                    NUM_SPLIT,
                )
            else:
                _ffn_combine_rm[dtype, TOP_K, out_dtype, NUM_LANES](
                    pb, router_w.unsafe_offset(t0 * TOP_K), out, n, hidden, lane
                )
        sync_threads(thread_id)  # Bb: staging slot complete
        if is_dma:
            # Whole rows, so the tile's output is one contiguous run.
            h_out[slot] = DMAOps.submit_linear(
                thread_id,
                out,
                UInt32(n * hidden * size_of[out_dtype]()),
                C_dev.unsafe_offset(t0 * hidden * size_of[out_dtype]()),
                True,
                0,
            )
            out_pending[slot] = True
    if is_dma:
        for s in range(2):
            if out_pending[s]:
                _ = qshim_udma_wait(h_out[s])
    sync_threads(thread_id)


@inline(.never)
def ffn_combine_kernel[
    dtype: DType,
    TOP_K: Int,
    out_dtype: DType,
    ARENA_OFF: Int = FFN_OFFSET0_PAD,
    ARENA_END: Int = FFN_VTCM_BUDGET,
](
    partials: Pointer[UInt8, MutUnsafeAnyOrigin],
    restore: Pointer[UInt32, MutUnsafeAnyOrigin],
    router_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    C_dev: Pointer[UInt8, MutUnsafeAnyOrigin],
    num_tokens: Int,
    hidden: Int,
    per_core: Int,
    tb: Int,
    num_cores: Int,
):
    """Device entry point of the standalone launch; see the module docstring
    for the layout and the schedule. `per_core` and `tb` come from
    `ffn_combine_plan`. The VTCM working set is `[ARENA_OFF, ARENA_END)` in
    `ffn_combine_working_set`'s order.

    `@inline(.never)` is load-bearing: fusing the chain into the enqueued
    closure hangs the dragonfly JIT.
    """
    comptime assert dtype == .float16, "ffn_combine_kernel: fp16 partials only"
    comptime assert (
        size_of[out_dtype]() == size_of[dtype]()
    ), "ffn_combine_kernel: the output must be as wide as the partials"
    # The FFN kernel's thread model (`ffn_mega.mojo`), spelled from the
    # dense kernel's constants here because that module imports this one.
    comptime NUM_LANES: Int = FFN_NUM_LANES
    comptime VEC_4LANE: Bool = NUM_LANES == 4

    var core = Int(npu_core_idx())
    var thread_id = UInt32(npu_thread_idx())
    var is_dma = thread_id == UInt32(FFN_DMA_TID)
    var is_lane = (thread_id >= 1) if VEC_4LANE else (
        thread_id < UInt32(NUM_LANES)
    )
    var lane = UInt32(Int(thread_id) - 1) if VEC_4LANE else thread_id

    var tok_lo = min(core * per_core, num_tokens)
    var tok_hi = min((core + 1) * per_core, num_tokens)
    if core >= min(num_cores, npu_num_cores()) or tok_lo >= tok_hi:
        return

    debug_assert[assert_mode="safe"](
        ARENA_OFF + ffn_combine_working_set[TOP_K](tb, hidden) <= ARENA_END,
        "ffn_combine_kernel: the phase-B working set overflows the arena",
    )
    _ffn_combine_phase_b[dtype, TOP_K, out_dtype, NUM_LANES](
        thread_id,
        is_dma,
        is_lane,
        lane,
        partials,
        restore,
        router_w,
        C_dev,
        tok_lo,
        tok_hi,
        hidden,
        tb,
        qshim_get_base_vtcm_addr().unsafe_offset(ARENA_OFF),
    )


def ffn_combine_dispatch[
    dtype: DType,
    //,
    TOP_K: Int,
    out_dtype: DType = DType.float16,
    num_cores: Int = DRAGONFLY_NUM_CORES,
](
    ctx: DeviceContext,
    partials: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    router_weight: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    C: Pointer[Scalar[out_dtype], MutUnsafeAnyOrigin],
    num_tokens: Int,
    hidden: Int,
) raises:
    """Builds and enqueues `ffn_combine_kernel`.

    `partials` is the expert-sorted row-major `[num_tokens * TOP_K, hidden]`
    buffer described in the module docstring, `restore_token_order` its
    `[num_tokens * TOP_K]` token-major-slot -> row map, `router_weight` is
    `[num_tokens, TOP_K]`, `C` is `[num_tokens, hidden]` row-major.
    """
    if num_tokens < 1:
        raise Error("ffn_combine_dispatch: num_tokens must be positive")
    if hidden < 1:
        raise Error("ffn_combine_dispatch: hidden must be positive")
    var per_core = 0
    var tb = 0
    ffn_combine_plan[TOP_K](
        num_tokens,
        hidden,
        num_cores,
        FFN_VTCM_BUDGET - FFN_OFFSET0_PAD,
        per_core,
        tb,
    )

    var partials_p = partials.unsafe_bitcast[UInt8]()
    var restore_p = restore_token_order
    var w_p = router_weight
    var C_p = C.unsafe_bitcast[UInt8]()
    var num_tokens_ = num_tokens
    var hidden_ = hidden
    var per_core_ = per_core
    var tb_ = tb
    var ncm = num_cores

    @__allow_legacy_any_origin_fields
    def kernel() {
        var partials_p,
        var restore_p,
        var w_p,
        var C_p,
        var num_tokens_,
        var hidden_,
        var per_core_,
        var tb_,
        var ncm,
    }:
        ffn_combine_kernel[dtype, TOP_K, out_dtype](
            partials_p,
            restore_p,
            w_p,
            C_p,
            num_tokens_,
            hidden_,
            per_core_,
            tb_,
            ncm,
        )

    var func = ctx.compile_closure[type_of(kernel)]()
    ctx.enqueue_closure(
        func, kernel, grid_dim=Dim(num_cores), block_dim=Dim(NPU_ALL_THREADS)
    )
