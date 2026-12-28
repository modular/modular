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
"""Multi-token device bodies of a single device's share of a GLM-5.3-Flash MoE
layer, for prefill.

Target: AI100 (aic100) and AI200 (aic200). Cores come from `num_cores`, HVX
threads and the VTCM budget from the target; every body takes its token count
at run time and a layer kernel calls it as a stage.

`moe.glm53.decode` runs the layer's GEMVs on HVX and holds only a few dozen
rows per pass (`FUSED_MOE_MAX_TOKENS`); a prefill chunk holds a thousand. These
bodies compute the same partial `[T, hidden]` (the decoder all-reduces it) with
the experts' and the shared expert's GEMMs on HMX:

```text
moe_router_body       router logits as one HMX GEMM, then their sigmoid
moe_route_rows_body   `noaux_tc` top-k of every row, the rows split over the
                      cores (the decode op routes every row on every core)
moe_sort_gather_body  counting sort of the routed slots by expert, the routing
                      tables, and the expert-order rows of the activation
moe_ffn_body          the work tiles of the shared expert (MXFP8) and of every
                      routed expert (MXFP4): gate and up with the clamped
                      SwiGLU fused into the up product's store, then down
moe_combine_body      `output = combine(partials) + shared` in fp16
glm53_moe_prefill_body  the five, a barrier over every core between them
```

A work tile is a run of at most `MOE_TILE_M` rows of one expert (or of the
shared expert), solved by one NSP with `DragonflyMatmulUniversal` as the grouped
matmul solves its scheduler tiles: three GEMMs back to back, so the gate
product (kept in VTCM by the first store epilogue) meets the up product in the
second store epilogue, which writes `silu(min(gate, limit)) * clamp(up)` in
fp32 rounded once to fp16 (`ffn_clamped_silu`, the decode op's activation).
The expert tiles are the grouped op's work (one expert's B tile decoded once
per tile), so a tile's cost is the decode of three weight grids plus HMX time
that grows with its rows. At the model's shapes `_ffn_tiles_pipelined` runs
the tiles with the same arithmetic: each core's tiles form one stream of
weight tiles, transferred ahead and decoded while HMX multiplies the previous
one, and the tiles go to the cores by their cost.

Every phase moves DDR data by transfer and computes on VTCM; the GEMM tiles
use the matmul's own VTCM layout, and the pieces that must outlive one GEMM
(the gate tile and the routing tables) sit in the `GENERIC_VTCM_SLACK` bytes
above the matmul's budget.

Caller contract, for every body: it allocates VTCM from the base (no VTCM held
across a call), takes an explicit scratch (`MoePrefillScratch`), and meets
barriers every thread of every core passes. Cross-core ordering between two
bodies is the layer's global barrier; `glm53_moe_prefill_body` places its own.
"""

import extensibility
from extensibility import Input, Output, Tensor

from std.math import align_up, ceildiv, iota
from std.memory import bitcast
from std.utils import StaticTuple

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.hmx import (
    HMX_ALIGNMENT,
    HMXMatmulDims,
    hmx_crouton_dims_from_flat,
    hmx_crouton_matmul_16b,
    hmx_flat_dims_yd,
    hmx_matmul_bias_init_16b,
)
from ..tile.hmx_crouton import (
    hmx_matmul_crouton_to_rm_16b,
)
from qaic_max.qshim import qshim_udma_wait
from qaic_max.sync import (
    _syncht,
    sync_hvx_threads,
    sync_threads,
)
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    hmx_thread_id,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator

from ..ffn_mega_moe.ffn_activation import ffn_clamped_silu
from ..ffn_mega_moe.ffn_layer_gemv import FFN_W_MXFP4, _w_chunk_bytes
from ..gemv_mxfp6 import _CHUNK_K, _TILE_ROWS
from ..matmul.device_adapter import matmul_scratch_sizes
from ..matmul.epilogue import EpilogueStore, matmul_no_epilogue
from ..matmul.matmul_hmx import get_matmul_params_generic
from ..matmul.matmul_smem_alloc import GENERIC_VTCM_SLACK, GENERIC_VTCM_TOTAL
from ..matmul.matmul_universal import DragonflyMatmulUniversal
from ..matmul.matmul_universal_impl import (
    CONVERT_REPLICATION,
    NUM_HVX,
    NUM_CROUTON_HVX,
    _croutonize_a_tile_generic,
    _decompress_mxfp6_b_tile_generic,
    _dma_a_tile_generic,
    _dma_b,
)
from ..mxfp8 import MXFP8_NUM_BYTES_PER_CHUNK
from ..softmax.exp import exp_approx_fp32_accurate, rcp_approx_fp32
from ..utils import DRAGONFLY_NUM_CORES, DRAGONFLY_VTCM_BYTES, global_barrier
from qaic_max.dma import DMAOps
from .common import NUM_COMPUTE_THREADS, split_range
from .layer_common import Scratch, gemm_fp16_stage
from .._device import DRAGONFLY
from .moe_decode import (
    _bias_keys,
    _ptr,
    _route_row,
    _vtcm,
    glm53_moe_decode,
    moe_op_shapes,
    sqrt_softplus_fp32,
)

comptime F16Ptr = Pointer[Float16, MutUnsafeAnyOrigin]
comptime F32Ptr = Pointer[Float32, MutUnsafeAnyOrigin]
comptime I32Ptr = Pointer[Int32, MutUnsafeAnyOrigin]
comptime U32Ptr = Pointer[UInt32, MutUnsafeAnyOrigin]
comptime U8Ptr = Pointer[UInt8, MutUnsafeAnyOrigin]

comptime _SUM_LANES: Int = 32
"""fp16 lanes per vector of the combine (`moe_decode._SUM_LANES`)."""

comptime MOE_TILE_M: Int = 128
"""Most rows of one expert (or of the shared expert) in a work tile. The
matmul's footprint at 128 rows of the 2048-deep K tile leaves the slack bytes
above its budget free (`matmul_smem_alloc`); a hot expert takes several tiles,
each decoding the expert's weights once."""

comptime _SIGMOID_CHUNK: Int = 16384
"""Most logits a core stages per transfer of the router's sigmoid."""

comptime _ROUTE_CHUNK_ROWS: Int = 256
"""Most rows one core routes between two transfers of its scores."""

comptime _ROW_GROUP: Int = 4
"""Rows in the unit the cores split rows by: a core's slice of the routing
tables starts on a 64-byte boundary, so no two cores' transfers share a line."""

comptime _GATHER_WRITES: Int = 16
"""Transfers a sort worker keeps in flight while it writes rows to their
expert-order positions: one read of `x` rows and the newest row writes. At
64 in flight a thread's waits stopped covering its transfers and rows landed
corrupted."""

comptime _GATHER_READ_BYTES: Int = 65535
"""Most bytes of one read of `x` rows, one transfer descriptor."""

comptime _GATHER_BUFFERS: Int = 3
"""Read buffers per sort worker: the rows being written, the rows before them
(their last writes still in flight) and the next rows (in transfer)."""

comptime _COUNT_LANES: Int = HVX_VECTOR_SIZE // 4
"""32-bit lanes per vector of the sort's per-expert counts."""

comptime _TABLE_BYTES_ALIGN: Int = 128


struct MoePrefillScratch:
    """Byte offsets of the regions of the MoE prefill body's DDR scratch, for
    `rows` tokens. The host sizes the arena with `total` and the body's
    caller indexes it with the same offsets (`layer_common.region`).

    `act` holds the activated gate and up products of the work tiles, the
    routed experts' rows first (`rows * top_k` of `moe_dim`) and the shared
    expert's after them (`rows` of `inter`); a tile writes only its own rows."""

    var total: Int
    var shared: Int
    var partials: Int
    var scores: Int
    var router_idx: Int
    var router_weight: Int
    var expert_start: Int
    var expert_ids: Int
    var restore: Int
    var counts: Int
    var expert_in: Int
    var act: Int

    def __init__(
        out self,
        rows: Int,
        E: Int,
        top_k: Int,
        hidden: Int,
        inter: Int,
        moe_dim: Int,
    ):
        var s = Scratch()
        var slots = rows * top_k
        self.shared = s.take(rows * hidden, 2)
        self.partials = s.take(slots * hidden, 2)
        self.scores = s.take(rows * E, 4)
        self.router_idx = s.take(slots, 4)
        self.router_weight = s.take(slots, 2)
        self.expert_start = s.take(E + 1, 4)
        self.expert_ids = s.take(E, 4)
        self.restore = s.take(slots, 4)
        self.counts = s.take(_sort_counts_bytes(E), 1)
        self.expert_in = s.take(slots * hidden, 2)
        self.act = s.take(slots * moe_dim + rows * inter, 2)
        self.total = s.bytes


def _sort_counts_stride(E: Int) -> Int:
    """32-bit entries per worker in the sort's counts: the experts and their
    total, rounded up to whole vectors."""
    return align_up(E + 1, _COUNT_LANES)


def _sort_counts_bytes(E: Int) -> Int:
    """Bytes of the sort's per-expert counts of every HVX thread of every
    core."""
    return (
        DRAGONFLY_NUM_CORES * NUM_COMPUTE_THREADS * _sort_counts_stride(E) * 4
    )


def glm53_moe_prefill_max_rows(top_k: Int) -> Int:
    """The most rows one call takes: a transfer's height is a 16-bit field and
    the combine moves `rows * top_k` rows of partial sums at once."""
    return 65535 // top_k


comptime DRAGONFLY_LAUNCH_MAP_BYTES: Int = 3584 * 1024 * 1024
"""DDR one launch may map into a core's address window: the HAL's
`kMaxMappedBytesPerCore` (`Target/lib/Dragonfly/Queue.cpp`), the same on every
target. A pointer argument maps from its address to the end of its buffer."""

comptime _LAUNCH_MAP_RESERVE: Int = 256 * 1024 * 1024
"""Window left for what a launch maps beside its arguments, as its kernel
image."""


def glm53_moe_prefill_scratch_map_bytes(
    rows: Int,
    alloc_rows: Int,
    E: Int,
    top_k: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
) -> Int:
    """Bytes `glm53_moe_prefill`'s scratch pointers map for `rows` rows in an
    arena sized for `alloc_rows`: each of its region pointers maps from its
    region to the end of the arena."""
    var s = MoePrefillScratch(rows, E, top_k, hidden, inter, moe_dim)
    var total = MoePrefillScratch(
        alloc_rows, E, top_k, hidden, inter, moe_dim
    ).total
    var offsets: List[Int] = [
        s.shared,
        s.partials,
        s.act,
        s.scores,
        s.router_idx,
        s.router_weight,
        s.expert_start,
        s.expert_ids,
        s.restore,
        s.counts,
        s.expert_in,
    ]
    var mapped = 0
    for off in offsets:
        mapped += total - off
    return mapped


def glm53_moe_prefill_rows_cap(
    E: Int,
    top_k: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
    other_map_bytes: Int,
) -> Int:
    """The most rows a `glm53_moe_prefill` launch takes so that its scratch
    (in an arena of that many rows) and `other_map_bytes` (the other pointer
    arguments as they map: weights, input and output rows) fit a core's
    window; at most `glm53_moe_prefill_max_rows`, 0 when none fit."""
    var budget = (
        DRAGONFLY_LAUNCH_MAP_BYTES - _LAUNCH_MAP_RESERVE - other_map_bytes
    )
    var lo = 0
    var hi = glm53_moe_prefill_max_rows(top_k)
    while lo < hi:
        var mid = (lo + hi + 1) // 2
        if (
            glm53_moe_prefill_scratch_map_bytes(
                mid, mid, E, top_k, hidden, inter, moe_dim
            )
            <= budget
        ):
            lo = mid
        else:
            hi = mid - 1
    return lo


# ===----------------------------------------------------------------------=== #
# Router.
# ===----------------------------------------------------------------------=== #


@inline(.never)
def _router_sigmoid[
    num_cores: Int, sqrt_softplus: Bool = False, softmax: Bool = False
](scores: F32Ptr, logits: F16Ptr, n: Int):
    """`scores[i] = sigmoid(logits[i])` in fp32 for `i < n` (with
    `sqrt_softplus`, `moe_decode.sqrt_softplus_fp32` of it; with `softmax`,
    the logit itself, see `moe_decode._route_row`), each core a
    slice of whole score vectors. The exponential and the reciprocal are the
    prefill activation's vector forms (`ffn_clamped_silu`): the library ones
    lower to a call per lane on this target. HVX threads only."""
    comptime LINE = HVX_VECTOR_SIZE // 4
    comptime F = SIMD[DType.float32, LINE]
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var cores = min(num_cores, Int(npu_num_cores()))
    var lines = split_range(Int(npu_core_idx()), ceildiv(n, LINE), cores)
    var first = lines[0] * LINE
    var last = min(lines[1] * LINE, n)
    if last <= first:
        return

    var vtcm = VTCMAllocator()
    var l_v = vtcm.alloc(_vtcm(_SIGMOID_CHUNK * 2)).unsafe_bitcast[Float16]()
    var s_v = vtcm.alloc(_vtcm(_SIGMOID_CHUNK * 4)).unsafe_bitcast[Float32]()
    var i0 = first
    while i0 < last:
        var count = min(_SIGMOID_CHUNK, last - i0)
        if tid == 0:
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    UInt32(0),
                    logits.unsafe_offset(i0).unsafe_bitcast[UInt8](),
                    count * 2,
                    l_v.unsafe_bitcast[UInt8](),
                    0,
                )
            )
        sync_hvx_threads(UInt32(tid))
        var mine = split_range(tid, ceildiv(count, LINE), NUM_COMPUTE_THREADS)
        for i in range(mine[0] * LINE, mine[1] * LINE, LINE):
            var l = l_v.unsafe_load[width=LINE](i).cast[.float32]()
            comptime if sqrt_softplus:
                s_v.unsafe_store[width=LINE](i, sqrt_softplus_fp32(l))
            elif softmax:
                s_v.unsafe_store[width=LINE](i, l)
            else:
                # The polynomial holds on [-80, 0]; past it the score is 0
                # or 1.
                var e = exp_approx_fp32_accurate(max(-abs(l), F(-80.0)))
                var r = rcp_approx_fp32(F(1.0) + e)
                s_v.unsafe_store[width=LINE](i, l.ge(0).select(r, e * r))
        sync_hvx_threads(UInt32(tid))
        if tid == 0:
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    UInt32(0),
                    s_v.unsafe_bitcast[UInt8](),
                    count * 4,
                    scores.unsafe_offset(i0).unsafe_bitcast[UInt8](),
                    0,
                )
            )
        sync_hvx_threads(UInt32(tid))
        i0 += count


@inline(.never)
def moe_router_body[
    num_cores: Int, sqrt_softplus: Bool = False, softmax: Bool = False
](
    scores: F32Ptr,
    logits: F16Ptr,
    b_scratch: U8Ptr,
    x: F16Ptr,
    router_w: F16Ptr,
    rows: Int,
    hidden: Int,
    E: Int,
):
    """`scores[t, e] = sigmoid(x[t] . router_w[e])` for every row: the logits
    `[rows, E]` as one HMX GEMM over every core (`gemm_fp16_stage`, its
    prepacked B in `b_scratch`), then their sigmoid in fp32.

    The decode op's router (`moe_decode._router_phase`) sums the products in
    fp32 on HVX; the GEMM keeps its sum over each K tile in fp16, so a score
    can differ from the decode op's by about 1e-3 and a row whose k-th and
    (k+1)-th biased scores nearly tie can select another expert. Every
    thread of every core."""
    gemm_fp16_stage[num_cores](logits, x, router_w, b_scratch, rows, hidden, E)
    global_barrier[num_cores]()
    _router_sigmoid[num_cores, sqrt_softplus, softmax](scores, logits, rows * E)


# ===----------------------------------------------------------------------=== #
# Route: top-k of every row, then the sort by expert.
# ===----------------------------------------------------------------------=== #


@always_inline
def _bias_keys_wide(keys: I32Ptr, scores: F32Ptr, bias: F32Ptr, E: Int):
    """`moe_decode._bias_keys` of a whole row a vector at a time: the fp32
    adds lower to the same per-lane scalar adds, but the operands move as
    vectors instead of a scalar VTCM access per element."""
    var aligned = E - E % _COUNT_LANES
    for e in range(0, aligned, _COUNT_LANES):
        var bits = bitcast[DType.int32, _COUNT_LANES](
            scores.unsafe_load[width=_COUNT_LANES](e)
            + bias.unsafe_load[width=_COUNT_LANES](e)
        )
        keys.unsafe_store[width=_COUNT_LANES](
            e, bits ^ ((bits >> 31) & 0x7FFFFFFF)
        )
    _bias_keys(keys, scores, bias, aligned, E)
    # The picks read and clear keys with scalar accesses, which are not
    # ordered after vector stores.
    _syncht()


@inline(.never)
def moe_route_rows_body[
    num_cores: Int,
    TOP_K: Int,
    scaling: Float32,
    sqrt_softplus: Bool = False,
    softmax: Bool = False,
](
    router_idx: I32Ptr,
    router_weight: F16Ptr,
    scores: F32Ptr,
    bias: F32Ptr,
    rows: Int,
    E: Int,
):
    """`noaux_tc` routing of every row (`moe_decode._route_row`), each core a
    slice of the rows in units of `_ROW_GROUP`, its HVX threads dealing the
    rows; the selected experts and weights go to `router_idx` and
    `router_weight` in slot order. With `softmax` the scores are logits
    (`moe_decode._route_row`). HVX threads only."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var cores = min(num_cores, Int(npu_num_cores()))
    var groups = split_range(
        Int(npu_core_idx()), ceildiv(rows, _ROW_GROUP), cores
    )
    var first = groups[0] * _ROW_GROUP
    var last = min(groups[1] * _ROW_GROUP, rows)
    if last <= first:
        return
    var chunk = min(_ROUTE_CHUNK_ROWS, last - first)

    var vtcm = VTCMAllocator()
    var sc = vtcm.alloc(_vtcm(chunk * E * 4)).unsafe_bitcast[Float32]()
    var b = vtcm.alloc(_vtcm(E * 4)).unsafe_bitcast[Float32]()
    var biased = vtcm.alloc(NUM_COMPUTE_THREADS * _vtcm(E * 4))
    var idx = vtcm.alloc(_vtcm(chunk * TOP_K * 4)).unsafe_bitcast[Int32]()
    var w = vtcm.alloc(_vtcm(chunk * TOP_K * 2)).unsafe_bitcast[Float16]()
    var my_biased = biased.unsafe_offset(tid * _vtcm(E * 4)).unsafe_bitcast[
        Float32
    ]()

    if tid == 0:
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                UInt32(0),
                bias.unsafe_bitcast[UInt8](),
                E * 4,
                b.unsafe_bitcast[UInt8](),
                0,
            )
        )
    var r0 = first
    while r0 < last:
        var n = min(chunk, last - r0)
        if tid == 0:
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    UInt32(0),
                    scores.unsafe_offset(r0 * E).unsafe_bitcast[UInt8](),
                    n * E * 4,
                    sc.unsafe_bitcast[UInt8](),
                    0,
                )
            )
        sync_hvx_threads(UInt32(tid))
        for r in range(tid, n, NUM_COMPUTE_THREADS):
            _bias_keys_wide(
                my_biased.unsafe_bitcast[Int32](), sc.unsafe_offset(r * E), b, E
            )
            _route_row[TOP_K, scaling, True, sqrt_softplus, softmax](
                idx.unsafe_offset(r * TOP_K),
                w.unsafe_offset(r * TOP_K),
                sc.unsafe_offset(r * E),
                b,
                my_biased,
                E,
            )
        sync_hvx_threads(UInt32(tid))
        if tid == 0:
            var h_idx = DMAOps.submit_linear_copy(
                UInt32(0),
                idx.unsafe_bitcast[UInt8](),
                n * TOP_K * 4,
                router_idx.unsafe_offset(r0 * TOP_K).unsafe_bitcast[UInt8](),
                0,
            )
            var h_w = DMAOps.submit_linear_copy(
                UInt32(0),
                w.unsafe_bitcast[UInt8](),
                n * TOP_K * 2,
                router_weight.unsafe_offset(r0 * TOP_K).unsafe_bitcast[UInt8](),
                0,
            )
            _ = DMAOps.wait(h_idx)
            _ = DMAOps.wait(h_w)
        sync_hvx_threads(UInt32(tid))
        r0 += n


@inline(.never)
def moe_sort_gather_body[
    num_cores: Int, TOP_K: Int
](
    expert_start_indices: U32Ptr,
    expert_ids: I32Ptr,
    restore_token_order: U32Ptr,
    counts: U32Ptr,
    expert_in: F16Ptr,
    router_idx: I32Ptr,
    x: F16Ptr,
    rows: Int,
    hidden: Int,
    E: Int,
):
    """`moe.create.indices`'s stable counting sort of the `rows * TOP_K` slots
    by expert, split over every HVX thread of every core, and the
    expert-order rows `expert_in[restore[i]] = x[i // TOP_K]`.

    Each thread (a worker) owns a run of whole rows in row order. It counts
    its slots per expert into `counts` (`_sort_counts_bytes`); after a
    barrier over every core, each core sums the counts into the expert
    starts, and a worker's next slot of expert `e` lands after the expert's
    slots of the workers before it, so the positions are the serial sort's.
    The worker then reads its rows of `x` by transfer, a few at a time, and
    writes each row to its `TOP_K` positions. Every thread of the launch must
    call this body (its barrier is over every thread)."""
    var tid = Int(npu_thread_idx())
    var is_worker = tid < NUM_COMPUTE_THREADS
    var nsp_id = Int(npu_core_idx())
    var cores = min(num_cores, Int(npu_num_cores()))
    var workers = cores * NUM_COMPUTE_THREADS
    var worker = nsp_id * NUM_COMPUTE_THREADS + tid
    var e_pad = _sort_counts_stride(E)
    var groups = ceildiv(rows, _ROW_GROUP)
    var mine = split_range(worker, groups, workers)
    var t0 = min(mine[0] * _ROW_GROUP, rows)
    var t1 = min(mine[1] * _ROW_GROUP, rows)
    var n = (t1 - t0) * TOP_K
    var most = ceildiv(groups, workers) * _ROW_GROUP * TOP_K
    var read_rows = max(1, _GATHER_READ_BYTES // (hidden * 2))
    var stage_bytes = _vtcm(read_rows * hidden * 2)

    var vtcm = VTCMAllocator()
    var all_counts = vtcm.alloc(_vtcm(workers * e_pad * 4)).unsafe_bitcast[
        UInt32
    ]()
    var esi = vtcm.alloc(_vtcm(e_pad * 4)).unsafe_bitcast[UInt32]()
    var eid = vtcm.alloc(_vtcm(e_pad * 4)).unsafe_bitcast[Int32]()
    var cursors = vtcm.alloc(NUM_COMPUTE_THREADS * _vtcm(e_pad * 4))
    var idxs = vtcm.alloc(NUM_COMPUTE_THREADS * _vtcm(most * 4))
    var poss = vtcm.alloc(NUM_COMPUTE_THREADS * _vtcm(most * 4))
    var stages = vtcm.alloc(NUM_COMPUTE_THREADS * _GATHER_BUFFERS * stage_bytes)
    var cursor = cursors.unsafe_offset(tid * _vtcm(e_pad * 4)).unsafe_bitcast[
        UInt32
    ]()
    var idx = idxs.unsafe_offset(tid * _vtcm(most * 4)).unsafe_bitcast[Int32]()
    var pos = poss.unsafe_offset(tid * _vtcm(most * 4)).unsafe_bitcast[UInt32]()
    var stage = stages.unsafe_offset(tid * _GATHER_BUFFERS * stage_bytes)

    if is_worker:
        if n > 0:
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    UInt32(tid),
                    router_idx.unsafe_offset(t0 * TOP_K).unsafe_bitcast[
                        UInt8
                    ](),
                    n * 4,
                    idx.unsafe_bitcast[UInt8](),
                    0,
                )
            )
        for j in range(0, e_pad, _COUNT_LANES):
            cursor.unsafe_store[width=_COUNT_LANES](
                j, SIMD[DType.uint32, _COUNT_LANES](0)
            )
        # Vector stores and the scalar accesses after them are not ordered.
        _syncht()
        for i in range(n):
            var e = Int(idx.unsafe_offset(i)[])
            cursor.unsafe_offset(e)[] = cursor.unsafe_offset(e)[] + 1
        # The transfers read VTCM the scalar stores above may not have
        # reached yet.
        _syncht()
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                UInt32(tid),
                cursor.unsafe_bitcast[UInt8](),
                e_pad * 4,
                counts.unsafe_offset(worker * e_pad).unsafe_bitcast[UInt8](),
                0,
            )
        )
    global_barrier[num_cores]()
    if not is_worker:
        return

    if tid == 0:
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                UInt32(0),
                counts.unsafe_bitcast[UInt8](),
                workers * e_pad * 4,
                all_counts.unsafe_bitcast[UInt8](),
                0,
            )
        )
        for j in range(0, e_pad, _COUNT_LANES):
            var sum = SIMD[DType.uint32, _COUNT_LANES](0)
            for w in range(workers):
                sum += all_counts.unsafe_load[width=_COUNT_LANES](w * e_pad + j)
            esi.unsafe_store[width=_COUNT_LANES](j, sum)
            eid.unsafe_store[width=_COUNT_LANES](
                j, iota[DType.int32, _COUNT_LANES]() + Int32(j)
            )
        _syncht()
        var start: UInt32 = 0
        for e in range(E):
            var c = esi.unsafe_offset(e)[]
            esi.unsafe_offset(e)[] = start
            start += c
        esi.unsafe_offset(E)[] = start
        _syncht()
    sync_hvx_threads(UInt32(tid))

    if nsp_id == 0 and tid == 0:
        var h_esi = DMAOps.submit_linear_copy(
            UInt32(0),
            esi.unsafe_bitcast[UInt8](),
            (E + 1) * 4,
            expert_start_indices.unsafe_bitcast[UInt8](),
            0,
        )
        var h_eid = DMAOps.submit_linear_copy(
            UInt32(0),
            eid.unsafe_bitcast[UInt8](),
            E * 4,
            expert_ids.unsafe_bitcast[UInt8](),
            0,
        )
        _ = DMAOps.wait(h_esi)
        _ = DMAOps.wait(h_eid)
    if n == 0:
        return

    for j in range(0, e_pad, _COUNT_LANES):
        var before = esi.unsafe_load[width=_COUNT_LANES](j)
        for w in range(worker):
            before += all_counts.unsafe_load[width=_COUNT_LANES](w * e_pad + j)
        cursor.unsafe_store[width=_COUNT_LANES](j, before)
    _syncht()
    for i in range(n):
        var e = Int(idx.unsafe_offset(i)[])
        var p = cursor.unsafe_offset(e)[]
        cursor.unsafe_offset(e)[] = p + 1
        pos.unsafe_offset(i)[] = p
    _syncht()
    var h_restore = DMAOps.submit_linear_copy(
        UInt32(tid),
        pos.unsafe_bitcast[UInt8](),
        n * 4,
        restore_token_order.unsafe_offset(t0 * TOP_K).unsafe_bitcast[UInt8](),
        0,
    )

    comptime depth = _GATHER_WRITES - 1
    var writes = StaticTuple[UInt32, depth]()
    var issued = 0
    var waited = 0
    var end_prev = 0
    var end_prev2 = 0
    var buf = 0
    var h_read = DMAOps.submit_linear(
        UInt32(tid),
        x.unsafe_offset(t0 * hidden).unsafe_bitcast[UInt8](),
        UInt32(min(read_rows, t1 - t0) * hidden * 2),
        stage,
        True,
        0,
    )
    var t = t0
    while t < t1:
        var m = min(read_rows, t1 - t)
        _ = DMAOps.wait(h_read)
        if t + m < t1:
            # The next rows land in the buffer of the rows before the
            # previous ones, whose writes the rolling waits have covered.
            while waited < end_prev2:
                _ = DMAOps.wait(writes[waited % depth])
                waited += 1
            h_read = DMAOps.submit_linear(
                UInt32(tid),
                x.unsafe_offset((t + m) * hidden).unsafe_bitcast[UInt8](),
                UInt32(min(read_rows, t1 - t - m) * hidden * 2),
                stage.unsafe_offset(
                    ((buf + 1) % _GATHER_BUFFERS) * stage_bytes
                ),
                True,
                0,
            )
        var src = stage.unsafe_offset(buf * stage_bytes)
        for r in range(m):
            comptime for k in range(TOP_K):
                if issued - waited == depth:
                    _ = DMAOps.wait(writes[waited % depth])
                    waited += 1
                writes[issued % depth] = DMAOps.submit_linear(
                    UInt32(tid),
                    src.unsafe_offset(r * hidden * 2),
                    UInt32(hidden * 2),
                    expert_in.unsafe_offset(
                        Int(pos.unsafe_offset((t - t0 + r) * TOP_K + k)[])
                        * hidden
                    ).unsafe_bitcast[UInt8](),
                    True,
                    0,
                )
                issued += 1
        end_prev2 = end_prev
        end_prev = issued
        buf = (buf + 1) % _GATHER_BUFFERS
        t += m
    while waited < issued:
        _ = DMAOps.wait(writes[waited % depth])
        waited += 1
    _ = DMAOps.wait(h_restore)


# ===----------------------------------------------------------------------=== #
# Experts: gate and up with the SwiGLU fused, then down.
# ===----------------------------------------------------------------------=== #


@always_inline
def _clamped_silu[
    limit: Float32, w: SIMDLength
](gate: SIMD[.float16, w], up: SIMD[.float16, w]) -> SIMD[.float16, w]:
    """`ffn_clamped_silu` with the scale 1."""
    return ffn_clamped_silu[limit, w](gate, up, SIMD[.float16, w](1))


@inline(.never)
def _gemm_gate_up[
    b_mxfp8: Bool, limit: Float32
](
    C: U8Ptr,
    A: U8Ptr,
    B: U8Ptr,
    M: Int,
    K: Int,
    N: Int,
    gate_tile: U8Ptr,
    up_pass: Bool,
):
    """One of a tile's two GEMMs over the same `A`: with `up_pass` False the
    store keeps the gate product in `gate_tile` (VTCM, `[M, N]` fp16
    row-major) and writes nothing to `C`, with `up_pass` True it writes
    `clamped_swiglu(gate, up)` to `C` in place of each up product. Solved by
    this NSP alone."""
    var thread_id = UInt32(npu_thread_idx())
    var is_hmx = thread_id == UInt32(hmx_thread_id())
    comptime HMX_M: Int = 32
    var M_pad = ceildiv(M, HMX_M) * HMX_M
    var N_pad = ceildiv(N, HMX_M) * HMX_M
    var K_pad = ceildiv(K, HMX_M) * HMX_M
    var p = get_matmul_params_generic[.float16, mxfp6_fixed_grid=True](
        M_pad, N_pad, K_pad
    )

    @__allow_legacy_any_origin_fields
    def gate_up_epilogue[
        w: SIMDLength, ot: DType
    ](row: Int, col: Int, val: SIMD[ot, w]) {
        var gate_tile, var up_pass, var N
    } -> SIMD[ot, w]:
        if not up_pass:
            return val
        var gate = gate_tile.unsafe_bitcast[Scalar[ot]]().unsafe_load[width=w](
            row * N + col
        )
        return rebind[SIMD[ot, w]](
            _clamped_silu[limit, w](
                rebind[SIMD[.float16, w]](gate),
                rebind[SIMD[.float16, w]](val),
            )
        )

    # Both passes share one store, so the body compiles once.
    var dst = C if up_pass else gate_tile
    var store = EpilogueStore(
        dst.unsafe_bitcast[Float16](), M, N, gate_up_epilogue
    )

    DragonflyMatmulUniversal[
        .float16,
        True,
        False,
        False,
        False,
        True,  # b_mxfp6_fixed_grid
        not b_mxfp8,  # b_mxfp4
        b_mxfp8,
    ].run(
        A,
        B,
        U8Ptr.unsafe_dangling(),
        M,
        K,
        N,
        M_pad,
        K_pad,
        N_pad,
        p.MC,
        p.KC,
        p.NC,
        1,
        0,
        0,
        thread_id,
        is_hmx,
        store,
    )


@inline(.never)
def _gemm_plain[
    b_mxfp8: Bool,
    EpiType: RegisterPassable
    & ImplicitlyCopyable
    & def[w: SIMDLength, ot: DType](Int, Int, SIMD[ot, w]) -> SIMD[ot, w],
](C: U8Ptr, A: U8Ptr, B: U8Ptr, M: Int, K: Int, N: Int, epilogue: EpiType):
    """`C[M, N] = A[M, K] @ B^T` over a fixed MXFP grid, solved by this NSP
    alone."""
    var thread_id = UInt32(npu_thread_idx())
    var is_hmx = thread_id == UInt32(hmx_thread_id())
    comptime HMX_M: Int = 32
    var M_pad = ceildiv(M, HMX_M) * HMX_M
    var N_pad = ceildiv(N, HMX_M) * HMX_M
    var K_pad = ceildiv(K, HMX_M) * HMX_M
    var p = get_matmul_params_generic[.float16, mxfp6_fixed_grid=True](
        M_pad, N_pad, K_pad
    )

    var store = EpilogueStore(C.unsafe_bitcast[Float16](), M, N, epilogue)

    DragonflyMatmulUniversal[
        .float16,
        True,
        False,
        False,
        False,
        True,  # b_mxfp6_fixed_grid
        not b_mxfp8,  # b_mxfp4
        b_mxfp8,
    ].run(
        A,
        B,
        U8Ptr.unsafe_dangling(),
        M,
        K,
        N,
        M_pad,
        K_pad,
        N_pad,
        p.MC,
        p.KC,
        p.NC,
        1,
        0,
        0,
        thread_id,
        is_hmx,
        store,
    )


@inline(.never)
def _ffn_tile[
    b_mxfp8: Bool, limit: Float32
](
    result: U8Ptr,
    act: U8Ptr,
    a: U8Ptr,
    w_gate: U8Ptr,
    w_up: U8Ptr,
    w_down: U8Ptr,
    gate_tile: U8Ptr,
    m: Int,
    hidden: Int,
    mid: Int,
):
    """One work tile: `result[m, hidden] = down(clamped_swiglu(a @ gate^T,
    a @ up^T))` over `m` rows of `a`, the activated rows going through the
    DDR rows `act` (written and read back by transfer)."""
    _gemm_gate_up[b_mxfp8, limit](
        act, a, w_gate, m, hidden, mid, gate_tile, False
    )
    _gemm_gate_up[b_mxfp8, limit](act, a, w_up, m, hidden, mid, gate_tile, True)
    _gemm_plain[b_mxfp8](
        result, act, w_down, m, mid, hidden, matmul_no_epilogue
    )


# ===----------------------------------------------------------------------=== #
# Experts, pipelined: the work tiles of one core as one stream of weight tiles.
# ===----------------------------------------------------------------------=== #

comptime _HMX_TILE: Int = 32
"""The HMX tile edge, the matmul's `_HMX_TILE`."""

comptime _VEC: Int = 64
"""fp16 lanes per vector of the fold and the activation: the matmul's
`SIMD_W` and store-epilogue width, so the activation sees the same vectors."""

comptime _B_RING: Int = 3
"""Compressed weight tiles in flight per core: the tile being decoded, the
next one (landed) and the one after it (in transfer)."""

comptime _MAX_K_SLICES: Int = 4
"""Most K tiles of a gate or up product (`hidden / KC`) the pipeline keeps
croutonized for both products."""


@fieldwise_init
struct _Work(ImplicitlyCopyable, RegisterPassable):
    """One work tile: `m` rows from row `r0` of the shared expert (`x` rows)
    or of routed expert `expert` (`expert_in` rows)."""

    var shared: Bool
    var r0: Int
    var m: Int
    var expert: Int


@fieldwise_init
struct _Geo(ImplicitlyCopyable, RegisterPassable):
    """`DragonflyMatmulUniversal`'s tiling of one `[M, K] x [N, K]^T` product.
    """

    var MC: Int
    var KC: Int
    var NC: Int
    var M_pad: Int
    var N_pad: Int
    var num_k: Int
    var num_n: Int


def _geo[one_n_tile: Bool = False](M: Int, K: Int, N: Int) -> _Geo:
    """The tiling `_gemm_gate_up` and `_gemm_plain` run at this shape. With
    `one_n_tile` the whole of `N` is one N tile (`NC = N_pad`), for an
    intermediate width the matmul's power-of-two `NC` would split in two."""
    var M_pad = ceildiv(M, _HMX_TILE) * _HMX_TILE
    var N_pad = ceildiv(N, _HMX_TILE) * _HMX_TILE
    var K_pad = ceildiv(K, _HMX_TILE) * _HMX_TILE
    var p = get_matmul_params_generic[.float16, mxfp6_fixed_grid=True](
        M_pad, N_pad, K_pad
    )
    comptime if one_n_tile:
        return _Geo(p.MC, p.KC, N_pad, M_pad, N_pad, ceildiv(K_pad, p.KC), 1)
    return _Geo(
        p.MC,
        p.KC,
        p.NC,
        M_pad,
        N_pad,
        ceildiv(K_pad, p.KC),
        ceildiv(N_pad, p.NC),
    )


@fieldwise_init
struct _Step(ImplicitlyCopyable, RegisterPassable):
    """One weight tile of a work tile's stream: `kind` 0, 1, 2 for the gate,
    up and down products, at K tile `pc` and N tile `jc` of that product."""

    var kind: Int
    var pc: Int
    var jc: Int
    var kc: Int
    var nc: Int
    var nc_curr: Int
    var K_real: Int
    var N_real: Int


def _num_steps[
    one_n_tile: Bool = False, multi_n: Bool = False
](w: _Work, hidden: Int, inter: Int, moe_dim: Int) -> Int:
    var mid = inter if w.shared else moe_dim
    comptime if multi_n:
        var gu = _geo(w.m, hidden, mid)
        return 2 * gu.num_k * gu.num_n + _geo(w.m, mid, hidden).num_n
    return (
        2 * _geo[one_n_tile](w.m, hidden, mid).num_k
        + _geo(w.m, mid, hidden).num_n
    )


def _step[
    one_n_tile: Bool = False, multi_n: Bool = False
](w: _Work, s: Int, hidden: Int, inter: Int, moe_dim: Int) -> _Step:
    """Step `s` of work tile `w`: the K tiles of the gate product, then of the
    up product, then the N tiles of the down product. With `multi_n` the gate
    and up products take each of their N tiles in turn (gate K tiles, up K
    tiles), then the down product."""
    var mid = inter if w.shared else moe_dim
    var gu = _geo[one_n_tile](w.m, hidden, mid)
    comptime if multi_n:
        var per_n = 2 * gu.num_k
        if s < per_n * gu.num_n:
            var jg = s // per_n
            var r = s % per_n
            return _Step(
                r // gu.num_k,
                r % gu.num_k,
                jg,
                gu.KC,
                gu.NC,
                min(gu.N_pad - jg * gu.NC, gu.NC),
                hidden,
                mid,
            )
        var dm = _geo(w.m, mid, hidden)
        var jd = s - per_n * gu.num_n
        return _Step(
            2,
            0,
            jd,
            dm.KC,
            dm.NC,
            min(dm.N_pad - jd * dm.NC, dm.NC),
            mid,
            hidden,
        )
    if s < 2 * gu.num_k:
        return _Step(
            s // gu.num_k,
            s % gu.num_k,
            0,
            gu.KC,
            gu.NC,
            min(gu.N_pad, gu.NC),
            hidden,
            mid,
        )
    var d = _geo(w.m, mid, hidden)
    var jc = s - 2 * gu.num_k
    return _Step(
        2, 0, jc, d.KC, d.NC, min(d.N_pad - jc * d.NC, d.NC), mid, hidden
    )


def _work_at(
    tile: Int,
    shared_tiles: Int,
    rows: Int,
    esi: U32Ptr,
    eid: I32Ptr,
    mut e: Int,
    mut before: Int,
) -> _Work:
    """Work tile `tile`: the shared expert's row blocks, then each active
    expert's runs of `MOE_TILE_M` rows in expert order. `e` and `before` (the
    routed tiles of the experts before `e`) only move forward, so `tile` must
    not decrease between calls."""
    if tile < shared_tiles:
        var r0 = tile * MOE_TILE_M
        return _Work(True, r0, min(MOE_TILE_M, rows - r0), 0)
    var routed = tile - shared_tiles
    var m_e = Int(esi.unsafe_offset(e + 1)[] - esi.unsafe_offset(e)[])
    while routed >= before + ceildiv(m_e, MOE_TILE_M):
        before += ceildiv(m_e, MOE_TILE_M)
        e += 1
        m_e = Int(esi.unsafe_offset(e + 1)[] - esi.unsafe_offset(e)[])
    var local = (routed - before) * MOE_TILE_M
    return _Work(
        False,
        Int(esi.unsafe_offset(e)[]) + local,
        min(MOE_TILE_M, m_e - local),
        Int(eid.unsafe_offset(e)[]),
    )


@fieldwise_init
struct _Next(ImplicitlyCopyable, RegisterPassable):
    """A step of the stream, if `valid`: its work tile and weight tile."""

    var valid: Bool
    var work: _Work
    var step: _Step


def _ahead[
    one_n_tile: Bool = False, multi_n: Bool = False
](
    w: _Work,
    wn: _Work,
    has_n: Bool,
    steps: Int,
    s: Int,
    d: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
) -> _Next:
    """The step `d` steps after step `s` of `w` (`steps` long), in `w` or in
    the next work tile `wn`; `d` is at most the steps of `wn`."""
    if s + d < steps:
        return _Next(
            True,
            w,
            _step[one_n_tile, multi_n](w, s + d, hidden, inter, moe_dim),
        )
    if has_n:
        return _Next(
            True,
            wn,
            _step[one_n_tile, multi_n](
                wn, s + d - steps, hidden, inter, moe_dim
            ),
        )
    return _Next(
        False, w, _step[one_n_tile, multi_n](w, 0, hidden, inter, moe_dim)
    )


@always_inline
def _a_rows(w: _Work, x: F16Ptr, expert_in: F16Ptr, hidden: Int) -> U8Ptr:
    """The work tile's rows of the gate and up products' `A`."""
    var src = x if w.shared else expert_in
    return src.unsafe_offset(w.r0 * hidden).unsafe_bitcast[UInt8]()


@always_inline
def _b_weights(
    w: _Work,
    kind: Int,
    W_sg: U8Ptr,
    W_su: U8Ptr,
    W_sd: U8Ptr,
    W_eg: U8Ptr,
    W_eu: U8Ptr,
    W_ed: U8Ptr,
    gu_e_bytes: Int,
    dn_e_bytes: Int,
) -> U8Ptr:
    if w.shared:
        return W_sg if kind == 0 else W_su if kind == 1 else W_sd
    if kind == 0:
        return W_eg.unsafe_offset(w.expert * gu_e_bytes)
    if kind == 1:
        return W_eu.unsafe_offset(w.expert * gu_e_bytes)
    return W_ed.unsafe_offset(w.expert * dn_e_bytes)


@always_inline
def _issue_b(shared: Bool, B: U8Ptr, st: _Step, dst: U8Ptr) -> UInt32:
    """Starts the transfer of one compressed weight tile (MXFP8 for the
    shared expert, MXFP4 for the routed ones). DMA thread only."""
    var tid = UInt32(npu_thread_idx())
    if shared:
        return _dma_b[True, False, False, True, False, True](
            True, tid, B, st.pc, st.jc, st.kc, st.nc, st.K_real, st.N_real, dst
        )
    return _dma_b[True, False, False, True, True, False](
        True, tid, B, st.pc, st.jc, st.kc, st.nc, st.K_real, st.N_real, dst
    )


@always_inline
def _decode_b(shared: Bool, lane: U8Ptr, bc: U8Ptr, st: _Step):
    """Decodes one landed weight tile into the HMX operand `bc`. HVX threads
    only."""
    var tid = UInt32(npu_thread_idx())
    if shared:
        _decompress_mxfp6_b_tile_generic[False, True](
            tid, lane, bc, st.kc, st.nc_curr
        )
    else:
        _decompress_mxfp6_b_tile_generic[True, False](
            tid, lane, bc, st.kc, st.nc_curr
        )


@always_inline
def _to_row_major(dst: U8Ptr, src: U8Ptr, mc: Int, nc: Int):
    """`finalize_generic_tile` from `src` to `dst`, without its barrier."""
    var tid = UInt32(npu_thread_idx())
    var flat = hmx_flat_dims_yd(mc, nc)
    var cr = hmx_crouton_dims_from_flat(flat)
    if tid < UInt32(NUM_CROUTON_HVX):
        comptime for rep in range(CONVERT_REPLICATION):
            _ = hmx_matmul_crouton_to_rm_16b(
                dst,
                src,
                Pointer(to=flat).unsafe_bitcast[UInt8](),
                Pointer(to=cr).unsafe_bitcast[UInt8](),
                Int32(Int(tid) + rep * NUM_CROUTON_HVX),
            )


@always_inline
def _croutonize_a(dst: U8Ptr, src: U8Ptr, mc: Int, kc: Int):
    """`_croutonize_a_tile_generic` of an `[mc, kc]` row-major tile."""
    var flat = hmx_flat_dims_yd(_HMX_TILE, kc)
    _croutonize_a_tile_generic(
        UInt32(npu_thread_idx()),
        src,
        dst,
        hmx_crouton_dims_from_flat(flat),
        flat,
        kc,
        mc // _HMX_TILE,
    )


@fieldwise_init
struct _Pick(ImplicitlyCopyable, RegisterPassable):
    """The next work tile of a core, if `valid`."""

    var valid: Bool
    var work: _Work


@always_inline
def _tile_cost(w: _Work) -> Int:
    """A work tile's relative time: the decode of its weights (as long as
    about 48 rows of HMX work) plus its rows in HMX tiles."""
    return 3 + 2 * ceildiv(w.m, _HMX_TILE)


def _next_pick(
    mut sim_t: Int,
    mut loads: StaticTuple[Int, DRAGONFLY_NUM_CORES],
    core: Int,
    cores: Int,
    tiles: Int,
    shared_tiles: Int,
    rows: Int,
    esi: U32Ptr,
    eid: I32Ptr,
    mut e: Int,
    mut before: Int,
) -> _Pick:
    """Deals the work tiles from `sim_t` on in order, each to the core with
    the least `_tile_cost` so far (the lowest index on a tie), up to the next
    one `core` gets. Every core deals the same way, so each tile goes to
    exactly one core."""
    while sim_t < tiles:
        var w = _work_at(sim_t, shared_tiles, rows, esi, eid, e, before)
        sim_t += 1
        var best = 0
        for c in range(1, cores):
            if loads[c] < loads[best]:
                best = c
        loads[best] += _tile_cost(w)
        if best == core:
            return _Pick(True, w)
    return _Pick(False, _Work(False, 0, 0, 0))


@always_inline
def _vtcm_bytes(n: Int) -> Int:
    return align_up(n, HMX_ALIGNMENT)


def _lane_bytes(gu: _Geo, d: _Geo) -> Int:
    """The largest compressed weight tile of either product (the MXFP8 one;
    MXFP4 chunks are smaller)."""
    return (
        ceildiv(max(gu.NC, d.NC), _HMX_TILE)
        * ceildiv(max(gu.KC, d.KC), _CHUNK_K)
        * MXFP8_NUM_BYTES_PER_CHUNK
    )


def _pipeline_vtcm_bytes[
    one_n_tile: Bool = False, multi_n: Bool = False
](hidden: Int, mid: Int) -> Int:
    """VTCM of `_ffn_tiles_pipelined` for intermediate width `mid`, or -1 when
    some tile height has a tiling the pipeline does not run: more than one M
    or gate N tile (any number of gate N tiles with `multi_n`, which then
    adds the activated rows' full width), more than one down K tile, or a
    weight tile larger than the `MOE_TILE_M`-row tile's."""
    var top = MOE_TILE_M
    var gu = _geo[one_n_tile](top, hidden, mid)
    var d = _geo(top, mid, hidden)
    for m in range(_HMX_TILE, top + 1, _HMX_TILE):
        var g = _geo[one_n_tile](m, hidden, mid)
        var dm = _geo(m, mid, hidden)
        if (
            g.MC != g.M_pad
            or dm.MC != dm.M_pad
            or (g.num_n != 1 and not multi_n)
            or g.N_pad != mid
            or g.KC != gu.KC
            or g.NC != gu.NC
            or g.num_k > _MAX_K_SLICES
            or hidden != g.num_k * g.KC
            or dm.num_k != 1
            or dm.KC != mid
            or dm.NC != d.NC
            or hidden != dm.num_n * dm.NC
        ):
            return -1
    var lane = _lane_bytes(gu, d)
    return (
        HMX_ALIGNMENT
        + 2 * gu.num_k * _vtcm_bytes(top * gu.KC * 2)
        + _vtcm_bytes(top * d.KC * 2)
        + 2 * _vtcm_bytes(max(gu.KC * gu.NC, d.KC * d.NC) * 2)
        + _B_RING * _vtcm_bytes(lane)
        + 3 * _vtcm_bytes(top * max(gu.NC, d.NC) * 2)
        + 2 * _vtcm_bytes(top * d.NC * 2)
        + (_vtcm_bytes(top * mid * 2) if multi_n else 0)
    )


# The pipelined loop's vector code lives in these non-inlined helpers: inlined,
# the compiler hoists its vector constants above the loop, where the HMX and
# DMA threads run them too. A core has one vector unit per HVX thread, so a
# thread that waits for a unit while the HVX threads wait at a barrier
# deadlocks the core.
@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _fold_k_tile(acc: U8Ptr, cc: U8Ptr, total_chunks: Int, first: Bool):
    """`acc = cc` on the first K tile, else `acc += cc`. HVX threads only."""
    var tid = Int(npu_thread_idx())
    var c16 = cc.unsafe_bitcast[Float16]()
    var o16 = acc.unsafe_bitcast[Float16]()
    if first:
        for chunk in range(tid, total_chunks, NUM_HVX):
            var off = chunk * _VEC
            o16.unsafe_offset(off).unsafe_store(
                c16.unsafe_offset(off).unsafe_load[width=_VEC]()
            )
    else:
        for chunk in range(tid, total_chunks, NUM_HVX):
            var off = chunk * _VEC
            o16.unsafe_offset(off).unsafe_store(
                o16.unsafe_offset(off).unsafe_load[width=_VEC]()
                + c16.unsafe_offset(off).unsafe_load[width=_VEC]()
            )


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _activate_rows[
    limit: Float32
](act_v: U8Ptr, gate_tile: U8Ptr, m: Int, n: Int):
    """`act_v = clamped_swiglu(gate_tile, act_v)` over `m` rows of `n`. HVX
    threads only."""
    var tid = Int(npu_thread_idx())
    var n_wide = n - n % _VEC
    var g16 = gate_tile.unsafe_bitcast[Float16]()
    var a16 = act_v.unsafe_bitcast[Float16]()
    for r in range(tid, m, NUM_HVX):
        var row = a16.unsafe_offset(r * n)
        var grow = g16.unsafe_offset(r * n)
        for c in range(0, n_wide, _VEC):
            row.unsafe_offset(c).unsafe_store[width=_VEC](
                _clamped_silu[limit, _VEC](
                    grow.unsafe_offset(c).unsafe_load[width=_VEC](),
                    row.unsafe_offset(c).unsafe_load[width=_VEC](),
                )
            )
        for c in range(n_wide, n):
            row.unsafe_offset(c).unsafe_store[width=1](
                _clamped_silu[limit, 1](
                    grow.unsafe_offset(c).unsafe_load[width=1](),
                    row.unsafe_offset(c).unsafe_load[width=1](),
                )
            )


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _put_cols(dst: U8Ptr, src: U8Ptr, m: Int, n: Int, ld: Int, col: Int):
    """Rows `[m, n]` fp16 of `src` (row-major, contiguous) to columns `col ..
    col + n` of the `ld`-wide rows of `dst`. HVX threads only."""
    var tid = Int(npu_thread_idx())
    var n_wide = n - n % _VEC
    var s16 = src.unsafe_bitcast[Float16]()
    var d16 = dst.unsafe_bitcast[Float16]()
    for r in range(tid, m, NUM_HVX):
        var srow = s16.unsafe_offset(r * n)
        var drow = d16.unsafe_offset(r * ld + col)
        for c in range(0, n_wide, _VEC):
            drow.unsafe_offset(c).unsafe_store[width=_VEC](
                srow.unsafe_offset(c).unsafe_load[width=_VEC]()
            )
        for c in range(n_wide, n):
            drow.unsafe_offset(c).unsafe_store(
                srow.unsafe_offset(c).unsafe_load()
            )


def _pipeline_fits[
    one_n_tile: Bool = False, multi_n: Bool = False
](hidden: Int, inter: Int, moe_dim: Int) -> Bool:
    """Whether `_ffn_tiles_pipelined` runs this shape: one buffer layout for
    the shared and the routed experts, so their widths must match."""
    var bytes = _pipeline_vtcm_bytes[one_n_tile, multi_n](hidden, moe_dim)
    return (
        inter == moe_dim
        and bytes >= 0
        and bytes <= GENERIC_VTCM_TOTAL - GENERIC_VTCM_SLACK
    )


@inline(.never)
def _ffn_tiles_pipelined[
    limit: Float32, one_n_tile: Bool = False, multi_n: Bool = False
](
    shared: F16Ptr,
    partials: F16Ptr,
    act: F16Ptr,
    expert_in: F16Ptr,
    x: F16Ptr,
    esi: U32Ptr,
    eid: I32Ptr,
    gate_tile: U8Ptr,
    W_sg: U8Ptr,
    W_su: U8Ptr,
    W_sd: U8Ptr,
    W_eg: U8Ptr,
    W_eu: U8Ptr,
    W_ed: U8Ptr,
    gu_e_bytes: Int,
    dn_e_bytes: Int,
    shared_tiles: Int,
    tiles: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
    rows: Int,
    total: Int,
    cores: Int,
):
    """This core's work tiles (dealt by `_next_pick`) with the products, the
    fp16 sums over K and the activation of `_ffn_tile`, so every output bit
    is the same, but the weight tiles of all of them form one stream.

    The DMA thread keeps the next two compressed weight tiles in transfer
    while the HVX threads decode one tile and the HMX thread multiplies the
    one before it (two decoded operands, `_B_RING` transfer lanes), across
    the boundaries between products and between work tiles. A work tile's
    rows of `A` are transferred during the previous work tile and
    croutonized once for both the gate and the up product, the activated
    rows stay in VTCM for the down product, and the down tiles' stores run
    one step behind. Each step is two phases with a barrier after each:
    multiply step `g` while decoding step `g + 1` and starting the transfer
    of step `g + 3`, then fold or store step `g` while the DMA thread waits
    for step `g + 2`. With `multi_n` the gate and up products run one N tile
    at a time, and each tile's activated rows go to their columns of the
    full-width rows the down product reads."""
    var tid = UInt32(npu_thread_idx())
    var is_hmx = tid == UInt32(hmx_thread_id())
    var is_hvx = tid < UInt32(NUM_HVX)
    var core = Int(npu_core_idx())
    var loads = StaticTuple[Int, DRAGONFLY_NUM_CORES]()
    for c in range(DRAGONFLY_NUM_CORES):
        loads[c] = 0
    var sim_t = 0
    var e = 0
    var before = 0
    var pick = _next_pick(
        sim_t,
        loads,
        core,
        cores,
        tiles,
        shared_tiles,
        rows,
        esi,
        eid,
        e,
        before,
    )
    if not pick.valid:
        return

    var top = MOE_TILE_M
    var gu0 = _geo[one_n_tile](top, hidden, moe_dim)
    var d0 = _geo(top, moe_dim, hidden)
    var nk = gu0.num_k
    var lane_bytes = _vtcm_bytes(_lane_bytes(gu0, d0))
    var vtcm = VTCMAllocator[DefaultAlignment=HMX_ALIGNMENT]()
    # The HMX bias init writes at the VTCM base, and the next work tile's
    # rows of `A` land while HMX runs.
    _ = vtcm.alloc(HMX_ALIGNMENT)
    var a_raw = vtcm.alloc(nk * _vtcm_bytes(top * gu0.KC * 2))
    var a_cr = vtcm.alloc(nk * _vtcm_bytes(top * gu0.KC * 2))
    var ad_cr = vtcm.alloc(top * d0.KC * 2)
    var bc_bytes = _vtcm_bytes(max(gu0.KC * gu0.NC, d0.KC * d0.NC) * 2)
    var bc = vtcm.alloc(2 * bc_bytes)
    var lanes = vtcm.alloc(_B_RING * _vtcm_bytes(lane_bytes))
    var c_bytes = _vtcm_bytes(top * max(gu0.NC, d0.NC) * 2)
    var cc = vtcm.alloc(c_bytes)
    var acc = vtcm.alloc(c_bytes)
    var act_v = vtcm.alloc(c_bytes)
    var stage_bytes = _vtcm_bytes(top * d0.NC * 2)
    var stage = vtcm.alloc(2 * stage_bytes)
    var a_bytes = _vtcm_bytes(top * gu0.KC * 2)
    var act_full = stage
    comptime if multi_n:
        act_full = vtcm.alloc(top * moe_dim * 2)

    var w = pick.work
    pick = _next_pick(
        sim_t,
        loads,
        core,
        cores,
        tiles,
        shared_tiles,
        rows,
        esi,
        eid,
        e,
        before,
    )
    var has_n = pick.valid
    var wn = pick.work
    var steps = _num_steps[one_n_tile, multi_n](w, hidden, inter, moe_dim)

    var hb = StaticTuple[UInt32, _B_RING]()
    var ha = StaticTuple[UInt32, _MAX_K_SLICES]()
    var g = 0
    if is_hmx:
        for k in range(nk):
            ha[k] = _dma_a_tile_generic(
                tid,
                _a_rows(w, x, expert_in, hidden),
                a_raw.unsafe_offset(k * a_bytes),
                0,
                k,
                w.m,
                gu0.KC,
                hidden,
            )
        for d in range(_B_RING):
            var nx = _ahead[one_n_tile, multi_n](
                w, wn, has_n, steps, 0, d, hidden, inter, moe_dim
            )
            if nx.valid:
                hb[d] = _issue_b(
                    nx.work.shared,
                    _b_weights(
                        nx.work,
                        nx.step.kind,
                        W_sg,
                        W_su,
                        W_sd,
                        W_eg,
                        W_eu,
                        W_ed,
                        gu_e_bytes,
                        dn_e_bytes,
                    ),
                    nx.step,
                    lanes.unsafe_offset(d * lane_bytes),
                )
        for k in range(nk):
            _ = qshim_udma_wait(ha[k])
        _ = qshim_udma_wait(hb[0])
    sync_threads(tid)
    var gu_w = _geo[one_n_tile](w.m, hidden, inter if w.shared else moe_dim)
    for k in range(gu_w.num_k):
        _croutonize_a(
            a_cr.unsafe_offset(k * a_bytes),
            a_raw.unsafe_offset(k * a_bytes),
            gu_w.MC,
            gu_w.KC,
        )
    if is_hvx:
        _decode_b(
            w.shared,
            lanes,
            bc,
            _step[one_n_tile, multi_n](w, 0, hidden, inter, moe_dim),
        )
    if is_hmx:
        var nx = _ahead[one_n_tile, multi_n](
            w, wn, has_n, steps, 0, 1, hidden, inter, moe_dim
        )
        if nx.valid:
            _ = qshim_udma_wait(hb[1])
    sync_threads(tid)

    var pend = False
    var pend_src = stage
    var pend_dst = stage
    var pend_m = 0
    var pend_w = 0
    var pend_ld = 0
    var store_live = False
    var h_store: UInt32 = 0
    var act_live = False
    var h_act: UInt32 = 0

    while True:
        var mid = inter if w.shared else moe_dim
        var gu = _geo[one_n_tile](w.m, hidden, mid)
        var dg = _geo(w.m, mid, hidden)
        var out = (shared if w.shared else partials).unsafe_offset(
            w.r0 * hidden
        )
        if is_hmx and act_live:
            _ = qshim_udma_wait(h_act)
            act_live = False
        if is_hmx and has_n:
            var gn = _geo[one_n_tile](
                wn.m, hidden, inter if wn.shared else moe_dim
            )
            for k in range(gn.num_k):
                ha[k] = _dma_a_tile_generic(
                    tid,
                    _a_rows(wn, x, expert_in, hidden),
                    a_raw.unsafe_offset(k * a_bytes),
                    0,
                    k,
                    wn.m,
                    gn.KC,
                    hidden,
                )
        for s in range(steps):
            var st = _step[one_n_tile, multi_n](w, s, hidden, inter, moe_dim)
            var is_down = st.kind == 2
            var mc = dg.MC if is_down else gu.MC
            if is_hmx:
                # Lane `g % _B_RING` was decoded in the previous phase.
                var nx3 = _ahead[one_n_tile, multi_n](
                    w, wn, has_n, steps, s, 3, hidden, inter, moe_dim
                )
                if nx3.valid:
                    hb[(g + 3) % _B_RING] = _issue_b(
                        nx3.work.shared,
                        _b_weights(
                            nx3.work,
                            nx3.step.kind,
                            W_sg,
                            W_su,
                            W_sd,
                            W_eg,
                            W_eu,
                            W_ed,
                            gu_e_bytes,
                            dn_e_bytes,
                        ),
                        nx3.step,
                        lanes.unsafe_offset(((g + 3) % _B_RING) * lane_bytes),
                    )
                var h_new: UInt32 = 0
                if pend:
                    h_new = DMAOps.submit_2d(
                        tid,
                        pend_src,
                        pend_dst,
                        UInt32(pend_m),
                        UInt32(pend_w * 2),
                        UInt32(pend_ld * 2),
                        UInt32(pend_w * 2),
                        0,
                    )
                var a_op = (
                    ad_cr if is_down else a_cr.unsafe_offset(st.pc * a_bytes)
                ).as_imm()
                _ = hmx_matmul_bias_init_16b()
                var dims = HMXMatmulDims(mc, st.nc_curr, st.kc)
                _ = hmx_crouton_matmul_16b(
                    cc,
                    a_op,
                    bc.unsafe_offset((g % 2) * bc_bytes),
                    Pointer(to=dims),
                    clear_acc=True,
                    write_dst=True,
                )
                if store_live:
                    _ = qshim_udma_wait(h_store)
                store_live = pend
                h_store = h_new
                pend = False
            if is_hvx:
                var nx = _ahead[one_n_tile, multi_n](
                    w, wn, has_n, steps, s, 1, hidden, inter, moe_dim
                )
                if nx.valid:
                    _decode_b(
                        nx.work.shared,
                        lanes.unsafe_offset(((g + 1) % _B_RING) * lane_bytes),
                        bc.unsafe_offset(((g + 1) % 2) * bc_bytes),
                        nx.step,
                    )
            sync_threads(tid)

            if is_down:
                _to_row_major(
                    stage.unsafe_offset((st.jc % 2) * stage_bytes),
                    cc,
                    mc,
                    st.nc_curr,
                )
            elif is_hvx:
                _fold_k_tile(acc, cc, (mc * st.nc_curr) // _VEC, st.pc == 0)
            if is_hmx:
                var nx2 = _ahead[one_n_tile, multi_n](
                    w, wn, has_n, steps, s, 2, hidden, inter, moe_dim
                )
                if nx2.valid:
                    _ = qshim_udma_wait(hb[(g + 2) % _B_RING])
                if is_down:
                    pend = True
                    pend_src = stage.unsafe_offset((st.jc % 2) * stage_bytes)
                    pend_dst = out.unsafe_offset(st.jc * st.nc).unsafe_bitcast[
                        UInt8
                    ]()
                    pend_m = w.m
                    pend_w = st.nc_curr
                    pend_ld = hidden
            sync_threads(tid)

            if st.kind == 0 and st.pc == gu.num_k - 1:
                _to_row_major(gate_tile, acc, mc, st.nc_curr)
                sync_threads(tid)
            comptime if multi_n:
                if st.kind == 1 and st.pc == gu.num_k - 1:
                    _to_row_major(act_v, acc, mc, st.nc_curr)
                    sync_threads(tid)
                    if is_hvx:
                        _activate_rows[limit](act_v, gate_tile, w.m, st.nc_curr)
                    sync_threads(tid)
                    if is_hvx:
                        _put_cols(
                            act_full, act_v, w.m, st.nc_curr, mid, st.jc * gu.NC
                        )
                    sync_threads(tid)
                    if st.jc == gu.num_n - 1:
                        if is_hmx:
                            var act_rows = act.unsafe_offset(
                                total * moe_dim + w.r0 * inter
                            ) if w.shared else act.unsafe_offset(w.r0 * moe_dim)
                            h_act = DMAOps.submit_2d(
                                tid,
                                act_full,
                                act_rows.unsafe_bitcast[UInt8](),
                                UInt32(w.m),
                                UInt32(mid * 2),
                                UInt32(mid * 2),
                                UInt32(mid * 2),
                                0,
                            )
                            act_live = True
                        _croutonize_a(ad_cr, act_full, dg.MC, dg.KC)
                        sync_threads(tid)
            else:
                if st.kind == 1 and st.pc == gu.num_k - 1:
                    _to_row_major(act_v, acc, mc, st.nc_curr)
                    sync_threads(tid)
                    if is_hvx:
                        _activate_rows[limit](act_v, gate_tile, w.m, st.nc_curr)
                    sync_threads(tid)
                    if is_hmx:
                        var act_rows = act.unsafe_offset(
                            total * moe_dim + w.r0 * inter
                        ) if w.shared else act.unsafe_offset(w.r0 * moe_dim)
                        h_act = DMAOps.submit_2d(
                            tid,
                            act_v,
                            act_rows.unsafe_bitcast[UInt8](),
                            UInt32(w.m),
                            UInt32(st.nc_curr * 2),
                            UInt32(st.nc_curr * 2),
                            UInt32(st.nc_curr * 2),
                            0,
                        )
                        act_live = True
                    _croutonize_a(ad_cr, act_v, dg.MC, dg.KC)
                    sync_threads(tid)
            if s == steps - 1 and has_n:
                var gn = _geo[one_n_tile](
                    wn.m, hidden, inter if wn.shared else moe_dim
                )
                if is_hmx:
                    for k in range(gn.num_k):
                        _ = qshim_udma_wait(ha[k])
                sync_threads(tid)
                for k in range(gn.num_k):
                    _croutonize_a(
                        a_cr.unsafe_offset(k * a_bytes),
                        a_raw.unsafe_offset(k * a_bytes),
                        gn.MC,
                        gn.KC,
                    )
                sync_threads(tid)
            g += 1

        if not has_n:
            break
        w = wn
        steps = _num_steps[one_n_tile, multi_n](w, hidden, inter, moe_dim)
        pick = _next_pick(
            sim_t,
            loads,
            core,
            cores,
            tiles,
            shared_tiles,
            rows,
            esi,
            eid,
            e,
            before,
        )
        has_n = pick.valid
        wn = pick.work

    if is_hmx:
        if act_live:
            _ = qshim_udma_wait(h_act)
        if pend:
            var h_last = DMAOps.submit_2d(
                tid,
                pend_src,
                pend_dst,
                UInt32(pend_m),
                UInt32(pend_w * 2),
                UInt32(pend_ld * 2),
                UInt32(pend_w * 2),
                0,
            )
            if store_live:
                _ = qshim_udma_wait(h_store)
            _ = qshim_udma_wait(h_last)
        elif store_live:
            _ = qshim_udma_wait(h_store)


@inline(.never)
def moe_ffn_body[
    num_cores: Int,
    limit: Float32,
    one_n_tile: Bool = False,
    multi_n: Bool = False,
](
    shared: F16Ptr,
    partials: F16Ptr,
    act: F16Ptr,
    expert_in: F16Ptr,
    x: F16Ptr,
    expert_start_indices: U32Ptr,
    expert_ids: I32Ptr,
    W_sg: U8Ptr,
    W_su: U8Ptr,
    W_sd: U8Ptr,
    W_eg: U8Ptr,
    W_eu: U8Ptr,
    W_ed: U8Ptr,
    E: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
    rows: Int,
    top_k: Int,
):
    """The shared expert's `shared[t] = down(swiglu(gate, up))` and, for every
    routed slot in expert order, `partials[p] = down_e(swiglu(gate_e, up_e))`
    of the slot's expert `e`, in work tiles (see the module docstring).

    The tiles are numbered shared row blocks first, then each active expert's
    row runs in expert order. At the shapes `_pipeline_fits` takes they run
    in `_ffn_tiles_pipelined`; otherwise tile `i` goes to core `i % cores`.
    Every thread of a core walks the same tiles, as the matmul's barriers
    need.
    The routing tables are read by transfer into the VTCM slack above the
    matmul's budget, where the gate tile also lives. `act` holds the routed
    slots' activated rows, then the shared expert's."""
    var tid = UInt32(npu_thread_idx())
    var cores = min(num_cores, Int(npu_num_cores()))
    var core = Int(npu_core_idx())
    var total = rows * top_k

    var slack = (
        VTCMAllocator()
        .base.unsafe_offset(GENERIC_VTCM_TOTAL - GENERIC_VTCM_SLACK)
        .unsafe_origin_cast[MutUnsafeAnyOrigin]()
    )
    var gate_tile = slack
    var esi = slack.unsafe_offset(
        align_up(MOE_TILE_M * max(inter, moe_dim) * 2, _TABLE_BYTES_ALIGN)
    ).unsafe_bitcast[UInt32]()
    var eid = esi.unsafe_offset(align_up(E + 1, 32)).unsafe_bitcast[Int32]()
    if tid == 0:
        var h_esi = DMAOps.submit_linear_copy(
            UInt32(0),
            expert_start_indices.unsafe_bitcast[UInt8](),
            (E + 1) * 4,
            esi.unsafe_bitcast[UInt8](),
            0,
        )
        var h_eid = DMAOps.submit_linear_copy(
            UInt32(0),
            expert_ids.unsafe_bitcast[UInt8](),
            E * 4,
            eid.unsafe_bitcast[UInt8](),
            0,
        )
        _ = DMAOps.wait(h_esi)
        _ = DMAOps.wait(h_eid)
    sync_threads(tid)

    var shared_tiles = ceildiv(rows, MOE_TILE_M)
    var tiles = shared_tiles
    for e in range(E):
        tiles += ceildiv(
            Int(esi.unsafe_offset(e + 1)[] - esi.unsafe_offset(e)[]), MOE_TILE_M
        )

    var gu_e_bytes = (
        ceildiv(moe_dim, _TILE_ROWS)
        * ceildiv(hidden, _CHUNK_K)
        * _w_chunk_bytes[FFN_W_MXFP4]
    )
    var dn_e_bytes = (
        ceildiv(hidden, _TILE_ROWS)
        * ceildiv(moe_dim, _CHUNK_K)
        * _w_chunk_bytes[FFN_W_MXFP4]
    )
    if _pipeline_fits[one_n_tile, multi_n](hidden, inter, moe_dim):
        _ffn_tiles_pipelined[limit, one_n_tile, multi_n](
            shared,
            partials,
            act,
            expert_in,
            x,
            esi,
            eid,
            gate_tile,
            W_sg,
            W_su,
            W_sd,
            W_eg,
            W_eu,
            W_ed,
            gu_e_bytes,
            dn_e_bytes,
            shared_tiles,
            tiles,
            hidden,
            inter,
            moe_dim,
            rows,
            total,
            cores,
        )
        return
    var act_shared = act.unsafe_offset(total * moe_dim)

    var e = 0
    var before = 0
    var tile = core
    while tile < tiles:
        if tile < shared_tiles:
            var r0 = tile * MOE_TILE_M
            var m = min(MOE_TILE_M, rows - r0)
            _ffn_tile[True, limit](
                shared.unsafe_offset(r0 * hidden).unsafe_bitcast[UInt8](),
                act_shared.unsafe_offset(r0 * inter).unsafe_bitcast[UInt8](),
                x.unsafe_offset(r0 * hidden).unsafe_bitcast[UInt8](),
                W_sg,
                W_su,
                W_sd,
                gate_tile,
                m,
                hidden,
                inter,
            )
        else:
            var routed = tile - shared_tiles
            var m_e = Int(esi.unsafe_offset(e + 1)[] - esi.unsafe_offset(e)[])
            while routed >= before + ceildiv(m_e, MOE_TILE_M):
                before += ceildiv(m_e, MOE_TILE_M)
                e += 1
                m_e = Int(esi.unsafe_offset(e + 1)[] - esi.unsafe_offset(e)[])
            var local = (routed - before) * MOE_TILE_M
            var r0 = Int(esi.unsafe_offset(e)[]) + local
            var expert = Int(eid.unsafe_offset(e)[])
            _ffn_tile[False, limit](
                partials.unsafe_offset(r0 * hidden).unsafe_bitcast[UInt8](),
                act.unsafe_offset(r0 * moe_dim).unsafe_bitcast[UInt8](),
                expert_in.unsafe_offset(r0 * hidden).unsafe_bitcast[UInt8](),
                W_eg.unsafe_offset(expert * gu_e_bytes),
                W_eu.unsafe_offset(expert * gu_e_bytes),
                W_ed.unsafe_offset(expert * dn_e_bytes),
                gate_tile,
                min(MOE_TILE_M, m_e - local),
                hidden,
                moe_dim,
            )
        tile += cores


@inline(.never)
def dense_ffn_body[
    num_cores: Int, limit: Float32, swiglu_clamp: Bool = True
](
    result: F16Ptr,
    act: F16Ptr,
    x: F16Ptr,
    W_g: U8Ptr,
    W_u: U8Ptr,
    W_d: U8Ptr,
    rows: Int,
    hidden: Int,
    inter: Int,
):
    """`result[rows, hidden] = down(clamped_swiglu(x @ gate^T, x @ up^T))` for
    the dense feed-forward of the first layers, over MXFP8 grids: the shared
    expert's work tiles (`_ffn_tile`) over row blocks as large as the gate
    tile's slack holds (`act` is the `[rows, inter]` activated rows). Tile `i`
    goes to core `i % cores`; every thread walks the same tiles. With
    `swiglu_clamp` False the SwiGLU clamps nothing (`ffn_clamped_silu` at
    `limit` 0)."""
    var cores = min(num_cores, Int(npu_num_cores()))
    var core = Int(npu_core_idx())
    var tile_m = min(MOE_TILE_M, (GENERIC_VTCM_SLACK // (inter * 2)) // 32 * 32)
    var gate_tile = (
        VTCMAllocator()
        .base.unsafe_offset(GENERIC_VTCM_TOTAL - GENERIC_VTCM_SLACK)
        .unsafe_origin_cast[MutUnsafeAnyOrigin]()
    )
    var tile = core
    while tile * tile_m < rows:
        var r0 = tile * tile_m
        _ffn_tile[True, limit if swiglu_clamp else Float32(0.0)](
            result.unsafe_offset(r0 * hidden).unsafe_bitcast[UInt8](),
            act.unsafe_offset(r0 * inter).unsafe_bitcast[UInt8](),
            x.unsafe_offset(r0 * hidden).unsafe_bitcast[UInt8](),
            W_g,
            W_u,
            W_d,
            gate_tile,
            min(tile_m, rows - r0),
            hidden,
            inter,
        )
        tile += cores


def dense_ffn_check(hidden: Int, inter: Int) raises:
    """Raises when `dense_ffn_body` cannot take the shape: its row blocks are
    whole HMX tiles of activated rows in the gate tile's slack, so at least 32
    rows of `inter` must fit it."""
    if hidden % _CHUNK_K != 0 or inter % 64 != 0:
        raise Error(
            "dense_ffn: hidden must be a multiple of 128 and the intermediate"
            " width of 64"
        )
    if GENERIC_VTCM_SLACK // (inter * 2) < 32:
        raise Error(
            "dense_ffn: 32 rows of the intermediate width exceed the gate"
            " tile's slack"
        )


# ===----------------------------------------------------------------------=== #
# Combine.
# ===----------------------------------------------------------------------=== #


def _combine_run_cols(cols: Int, rows: Int, top_k: Int, budget: Int) -> Int:
    """The widest run of columns (a multiple of `_SUM_LANES`, at most `cols`)
    whose combine tiles fit `budget` bytes of VTCM."""
    var total = rows * top_k
    var fixed = _vtcm(total * 2) + _vtcm(total * 4)
    var per_col = total * 2 + 2 * rows * 2
    var fit = (budget - fixed - 4 * 128) // per_col // _SUM_LANES * _SUM_LANES
    return min(cols, fit)


@inline(.never)
def moe_combine_body[
    num_cores: Int, TOP_K: Int
](
    output: F16Ptr,
    shared: F16Ptr,
    partials: F16Ptr,
    router_weight: F16Ptr,
    restore_token_order: U32Ptr,
    rows: Int,
    hidden: Int,
):
    """`output[t] = combine(t) + shared[t]` in fp16: `moe_decode._combine_phase`
    with the columns in runs that fit VTCM. `combine(t)` is `sum_k w[t, k] *
    partials[restore[t * TOP_K + k]]` in slot order in fp32, rounded to fp16.
    Each core takes a contiguous run of column groups; thread 0 moves its
    columns in and out by transfer and the HVX threads split the rows. HVX
    threads only."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var cores = min(num_cores, Int(npu_num_cores()))
    var groups = split_range(Int(npu_core_idx()), hidden // _SUM_LANES, cores)
    var first = groups[0] * _SUM_LANES
    var last = groups[1] * _SUM_LANES
    if last <= first:
        return
    var total = rows * TOP_K
    var run = _combine_run_cols(
        last - first, rows, TOP_K, DRAGONFLY_VTCM_BYTES - GENERIC_VTCM_SLACK
    )

    var col0 = first
    while col0 < last:
        var cols = min(run, last - col0)
        var vtcm = VTCMAllocator()
        var p_v = vtcm.alloc(_vtcm(total * cols * 2)).unsafe_bitcast[Float16]()
        var s_v = vtcm.alloc(_vtcm(rows * cols * 2)).unsafe_bitcast[Float16]()
        var o_v = vtcm.alloc(_vtcm(rows * cols * 2)).unsafe_bitcast[Float16]()
        var w_v = vtcm.alloc(_vtcm(total * 2)).unsafe_bitcast[Float16]()
        var r_v = vtcm.alloc(_vtcm(total * 4)).unsafe_bitcast[UInt32]()
        if tid == 0:
            var h_p = DMAOps.submit_2d_unsafe(
                UInt32(0),
                partials.unsafe_offset(col0).unsafe_bitcast[UInt8](),
                p_v.unsafe_bitcast[UInt8](),
                UInt32(total),
                UInt32(cols * 2),
                UInt32(cols * 2),
                UInt32(hidden * 2),
                True,
                0,
            )
            var h_s = DMAOps.submit_2d_unsafe(
                UInt32(0),
                shared.unsafe_offset(col0).unsafe_bitcast[UInt8](),
                s_v.unsafe_bitcast[UInt8](),
                UInt32(rows),
                UInt32(cols * 2),
                UInt32(cols * 2),
                UInt32(hidden * 2),
                True,
                0,
            )
            var h_w = DMAOps.submit_linear_copy(
                UInt32(0),
                router_weight.unsafe_bitcast[UInt8](),
                total * 2,
                w_v.unsafe_bitcast[UInt8](),
                0,
            )
            var h_r = DMAOps.submit_linear_copy(
                UInt32(0),
                restore_token_order.unsafe_bitcast[UInt8](),
                total * 4,
                r_v.unsafe_bitcast[UInt8](),
                0,
            )
            _ = DMAOps.wait(h_p)
            _ = DMAOps.wait(h_s)
            _ = DMAOps.wait(h_w)
            _ = DMAOps.wait(h_r)
        sync_hvx_threads(UInt32(tid))
        for t in range(tid, rows, NUM_COMPUTE_THREADS):
            # The slot's weight splat and partial row do not depend on the
            # column: converting and splatting them per vector step costs
            # more than the whole multiply-add.
            var w_row = StaticTuple[SIMD[DType.float32, _SUM_LANES], TOP_K]()
            var p_row = StaticTuple[F16Ptr, TOP_K]()
            comptime for k in range(TOP_K):
                var slot = t * TOP_K + k
                w_row[k] = SIMD[DType.float32, _SUM_LANES](
                    Float32(w_v.unsafe_offset(slot)[])
                )
                p_row[k] = p_v.unsafe_offset(
                    Int(r_v.unsafe_offset(slot)[]) * cols
                )
            for c in range(0, cols, _SUM_LANES):
                var routed = SIMD[DType.float32, _SUM_LANES](0)
                comptime for k in range(TOP_K):
                    routed = (
                        routed
                        + w_row[k]
                        * p_row[k]
                        .unsafe_load[width=_SUM_LANES](c)
                        .cast[DType.float32]()
                    )
                o_v.unsafe_offset(t * cols).unsafe_store[width=_SUM_LANES](
                    c,
                    routed.cast[DType.float16]()
                    + s_v.unsafe_offset(t * cols).unsafe_load[width=_SUM_LANES](
                        c
                    ),
                )
        sync_hvx_threads(UInt32(tid))
        if tid == 0:
            _ = DMAOps.wait(
                DMAOps.submit_2d_unsafe(
                    UInt32(0),
                    o_v.unsafe_bitcast[UInt8](),
                    output.unsafe_offset(col0).unsafe_bitcast[UInt8](),
                    UInt32(rows),
                    UInt32(cols * 2),
                    UInt32(hidden * 2),
                    UInt32(cols * 2),
                    True,
                    0,
                )
            )
        sync_hvx_threads(UInt32(tid))
        col0 += cols


# ===----------------------------------------------------------------------=== #
# The whole feed-forward.
# ===----------------------------------------------------------------------=== #


@inline(.never)
def glm53_moe_prefill_body[
    num_cores: Int,
    TOP_K: Int,
    limit: Float32,
    scaling: Float32,
    sqrt_softplus: Bool = False,
    one_n_tile: Bool = False,
    softmax: Bool = False,
    multi_n: Bool = False,
    swiglu_clamp: Bool = True,
](
    output: F16Ptr,
    shared: F16Ptr,
    partials: F16Ptr,
    act: F16Ptr,
    scores: F32Ptr,
    router_idx: I32Ptr,
    router_weight: F16Ptr,
    expert_start_indices: U32Ptr,
    expert_ids: I32Ptr,
    restore_token_order: U32Ptr,
    counts: U32Ptr,
    expert_in: F16Ptr,
    x: F16Ptr,
    router_w: F16Ptr,
    bias: F32Ptr,
    W_sg: U8Ptr,
    W_su: U8Ptr,
    W_sd: U8Ptr,
    W_eg: U8Ptr,
    W_eu: U8Ptr,
    W_ed: U8Ptr,
    rows: Int,
    E: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
):
    """One device's MoE partial `output [rows, hidden]` for any `rows` up to
    `glm53_moe_prefill_max_rows`, before the decoder's all-reduce: what
    `moe.glm53.decode` computes for a decode step and what `Glm53MoE`'s
    separate ops compute for a longer one. The scratch regions are
    `MoePrefillScratch`'s. The five stages' barriers are over every core, so
    the launch must be an NPU launch of all `NPU_ALL_THREADS` threads.
    The router's logits and prepacked weights use `partials` and
    `expert_in`, which no stage reads before the FFN and the gather write
    them."""
    moe_router_body[num_cores, sqrt_softplus, softmax](
        scores,
        partials,
        expert_in.unsafe_bitcast[UInt8](),
        x,
        router_w,
        rows,
        hidden,
        E,
    )
    global_barrier[num_cores]()
    moe_route_rows_body[num_cores, TOP_K, scaling, sqrt_softplus, softmax](
        router_idx, router_weight, scores, bias, rows, E
    )
    global_barrier[num_cores]()
    moe_sort_gather_body[num_cores, TOP_K](
        expert_start_indices,
        expert_ids,
        restore_token_order,
        counts,
        expert_in,
        router_idx,
        x,
        rows,
        hidden,
        E,
    )
    global_barrier[num_cores]()
    moe_ffn_body[
        num_cores,
        limit if swiglu_clamp else Float32(0.0),
        one_n_tile,
        multi_n,
    ](
        shared,
        partials,
        act,
        expert_in,
        x,
        expert_start_indices,
        expert_ids,
        W_sg,
        W_su,
        W_sd,
        W_eg,
        W_eu,
        W_ed,
        E,
        hidden,
        inter,
        moe_dim,
        rows,
        TOP_K,
    )
    global_barrier[num_cores]()
    moe_combine_body[num_cores, TOP_K](
        output,
        shared,
        partials,
        router_weight,
        restore_token_order,
        rows,
        hidden,
    )


def glm53_moe_prefill_kernel[
    num_cores: Int,
    TOP_K: Int,
    limit: Float32,
    scaling: Float32,
    sqrt_softplus: Bool = False,
    one_n_tile: Bool = False,
    softmax: Bool = False,
    multi_n: Bool = False,
](
    output: F16Ptr,
    shared: F16Ptr,
    partials: F16Ptr,
    act: F16Ptr,
    scores: F32Ptr,
    router_idx: I32Ptr,
    router_weight: F16Ptr,
    expert_start_indices: U32Ptr,
    expert_ids: I32Ptr,
    restore_token_order: U32Ptr,
    counts: U32Ptr,
    expert_in: F16Ptr,
    x: F16Ptr,
    router_w: F16Ptr,
    bias: F32Ptr,
    W_sg: U8Ptr,
    W_su: U8Ptr,
    W_sd: U8Ptr,
    W_eg: U8Ptr,
    W_eu: U8Ptr,
    W_ed: U8Ptr,
    rows: Int,
    E: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
):
    """Launches `glm53_moe_prefill_body`."""
    glm53_moe_prefill_body[
        num_cores,
        TOP_K,
        limit,
        scaling,
        sqrt_softplus,
        one_n_tile,
        softmax,
        multi_n,
    ](
        output,
        shared,
        partials,
        act,
        scores,
        router_idx,
        router_weight,
        expert_start_indices,
        expert_ids,
        restore_token_order,
        counts,
        expert_in,
        x,
        router_w,
        bias,
        W_sg,
        W_su,
        W_sd,
        W_eg,
        W_eu,
        W_ed,
        rows,
        E,
        hidden,
        inter,
        moe_dim,
    )


def glm53_moe_prefill_check[
    one_n_tile: Bool = False
](rows: Int, E: Int, top_k: Int, hidden: Int, inter: Int, moe_dim: Int) raises:
    """Raises when the shape is outside what the bodies take. With
    `one_n_tile` the intermediate widths need only be multiples of 32, and
    the pipelined experts must take the shape (the unpipelined tiles store
    the SwiGLU 64 columns at a time)."""
    if rows < 1:
        raise Error("glm53_moe_prefill: rows must be positive")
    if rows > glm53_moe_prefill_max_rows(top_k):
        raise Error(
            "glm53_moe_prefill: at most ",
            glm53_moe_prefill_max_rows(top_k),
            " rows",
        )
    if hidden % _CHUNK_K != 0 or hidden % (2 * _SUM_LANES) != 0:
        raise Error("glm53_moe_prefill: hidden must be a multiple of 128")
    comptime if one_n_tile:
        if (
            inter % _HMX_TILE != 0
            or moe_dim % _HMX_TILE != 0
            or not _pipeline_fits[True](hidden, inter, moe_dim)
        ):
            raise Error(
                "glm53_moe_prefill: one N tile needs intermediate widths that"
                " are multiples of 32 and a shape the pipelined experts take"
            )
    else:
        if inter % 64 != 0 or moe_dim % 64 != 0:
            raise Error(
                "glm53_moe_prefill: the intermediate widths must be multiples"
                " of 64 (a vector of the SwiGLU epilogue)"
            )
    if hidden * 4 > 65535 or E * 4 > 65535 or hidden * 2 > 65535:
        raise Error("glm53_moe_prefill: a row exceeds one transfer descriptor")
    var slack = GENERIC_VTCM_SLACK
    if (
        align_up(MOE_TILE_M * max(inter, moe_dim) * 2, _TABLE_BYTES_ALIGN)
        + 2 * align_up((E + 1) * 4, _TABLE_BYTES_ALIGN)
        > slack
    ):
        raise Error("glm53_moe_prefill: the gate tile and tables exceed slack")
    if (
        E > top_k * hidden
        or matmul_scratch_sizes[.float16](rows, hidden, E, 1)[1]
        > rows * top_k * hidden
    ):
        raise Error(
            "glm53_moe_prefill: the router's logits or prepacked weights"
            " exceed the expert rows' scratch"
        )
    if (
        _combine_run_cols(
            _SUM_LANES, rows, top_k, DRAGONFLY_VTCM_BYTES - GENERIC_VTCM_SLACK
        )
        < _SUM_LANES
    ):
        raise Error("glm53_moe_prefill: the combine does not fit VTCM")


def glm53_moe_prefill[
    TOP_K: Int,
    limit: Float32,
    scaling: Float32,
    num_cores: Int = DRAGONFLY_NUM_CORES,
    sqrt_softplus: Bool = False,
    one_n_tile: Bool = False,
    softmax: Bool = False,
    multi_n: Bool = False,
](
    ctx: DeviceContext,
    output: F16Ptr,
    scratch: U8Ptr,
    x: F16Ptr,
    router_w: F16Ptr,
    bias: F32Ptr,
    W_sg: U8Ptr,
    W_su: U8Ptr,
    W_sd: U8Ptr,
    W_eg: U8Ptr,
    W_eu: U8Ptr,
    W_ed: U8Ptr,
    rows: Int,
    E: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
) raises:
    """Launches `glm53_moe_prefill_kernel` over `num_cores` NSPs, with `scratch`
    laid out as `MoePrefillScratch(rows, E, TOP_K, hidden, inter, moe_dim)`.
    The weights are the decode op's: `W_sg`/`W_su`/`W_sd` the shared expert's
    packed MXFP8 grids, `W_eg`/`W_eu`/`W_ed` the experts' packed MXFP4 stacks.
    `sqrt_softplus` selects the `sqrtsoftplus` router score, `softmax` the
    softmax one, `one_n_tile` the single N tile of `_geo` for the gate and up
    products, `multi_n` the pipelined experts over several gate and up N
    tiles (`_ffn_tiles_pipelined`).
    """
    comptime assert not (
        sqrt_softplus and softmax
    ), "moe.glm53.prefill: one router score"
    glm53_moe_prefill_check[one_n_tile](rows, E, TOP_K, hidden, inter, moe_dim)
    var s = MoePrefillScratch(rows, E, TOP_K, hidden, inter, moe_dim)
    comptime kernel = glm53_moe_prefill_kernel[
        num_cores,
        TOP_K,
        limit,
        scaling,
        sqrt_softplus,
        one_n_tile,
        softmax,
        multi_n,
    ]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        output,
        scratch.unsafe_offset(s.shared).unsafe_bitcast[Float16](),
        scratch.unsafe_offset(s.partials).unsafe_bitcast[Float16](),
        scratch.unsafe_offset(s.act).unsafe_bitcast[Float16](),
        scratch.unsafe_offset(s.scores).unsafe_bitcast[Float32](),
        scratch.unsafe_offset(s.router_idx).unsafe_bitcast[Int32](),
        scratch.unsafe_offset(s.router_weight).unsafe_bitcast[Float16](),
        scratch.unsafe_offset(s.expert_start).unsafe_bitcast[UInt32](),
        scratch.unsafe_offset(s.expert_ids).unsafe_bitcast[Int32](),
        scratch.unsafe_offset(s.restore).unsafe_bitcast[UInt32](),
        scratch.unsafe_offset(s.counts).unsafe_bitcast[UInt32](),
        scratch.unsafe_offset(s.expert_in).unsafe_bitcast[Float16](),
        x,
        router_w,
        bias,
        W_sg,
        W_su,
        W_sd,
        W_eg,
        W_eu,
        W_ed,
        rows,
        E,
        hidden,
        inter,
        moe_dim,
    )


def glm53_moe_prefill_min_rows(E: Int, top_k: Int, hidden: Int) -> Int:
    """The fewest rows the prefill bodies take: the router's prepacked
    weights live in the expert rows' scratch (`glm53_moe_prefill_check`)."""
    var rows = 1
    while matmul_scratch_sizes[.float16](rows, hidden, E, 1)[1] > (
        rows * top_k * hidden
    ):
        rows += 1
    return rows


def glm53_moe_prefill_chunked[
    TOP_K: Int,
    limit: Float32,
    scaling: Float32,
    sqrt_softplus: Bool = False,
    one_n_tile: Bool = False,
    softmax: Bool = False,
    multi_n: Bool = False,
](
    ctx: DeviceContext,
    output: F16Ptr,
    xp: F16Ptr,
    gw: F16Ptr,
    bp: F32Ptr,
    sg: U8Ptr,
    su: U8Ptr,
    sd: U8Ptr,
    eg: U8Ptr,
    eu: U8Ptr,
    ed: U8Ptr,
    rows: Int,
    E: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
    weight_bytes: Int,
) raises:
    """`moe.glm53.prefill`'s launches over `rows` rows: `glm53_moe_prefill` in
    even chunks, each at most `glm53_moe_prefill_rows_cap` rows for the
    mapping window (`weight_bytes` is every weight's bytes, router included),
    a chunk below `glm53_moe_prefill_min_rows` on the decode kernel."""
    var min_rows = glm53_moe_prefill_min_rows(E, TOP_K, hidden)
    # Every launch maps the whole of each weight, of the input and output
    # rows past its first, and of its scratch past each region: the rows a
    # launch takes are capped so that they fit a core's window, and the
    # chunks are evened out.
    var other_map_bytes = 2 * rows * hidden * 2 + weight_bytes
    var cap = glm53_moe_prefill_rows_cap(
        E, TOP_K, hidden, inter, moe_dim, other_map_bytes
    )
    if cap < 1:
        raise Error(
            "moe.glm53.prefill",
            ": the weights and rows map more than a core's window",
        )
    var chunks = ceildiv(rows, cap)
    var max_rows = ceildiv(rows, chunks)
    var budget = (
        DRAGONFLY_LAUNCH_MAP_BYTES - _LAUNCH_MAP_RESERVE - other_map_bytes
    )
    var scratch = ctx.enqueue_create_buffer[DType.uint8](
        MoePrefillScratch(max_rows, E, TOP_K, hidden, inter, moe_dim).total
    )
    var r0 = 0
    while r0 < rows:
        var n = min(max_rows, rows - r0)
        if (
            n >= min_rows
            and glm53_moe_prefill_scratch_map_bytes(
                n, max_rows, E, TOP_K, hidden, inter, moe_dim
            )
            > budget
        ):
            raise Error(
                "moe.glm53.prefill: a chunk of ", n, " rows maps too much"
            )
        if n < min_rows:
            glm53_moe_decode[
                TOP_K,
                limit,
                scaling,
                sqrt_softplus=sqrt_softplus,
                softmax=softmax,
            ](
                ctx,
                output.unsafe_offset(r0 * hidden),
                xp.unsafe_offset(r0 * hidden),
                gw,
                bp,
                sg,
                su,
                sd,
                eg,
                eu,
                ed,
                n,
                E,
                hidden,
                inter,
                moe_dim,
            )
        else:
            glm53_moe_prefill[
                TOP_K,
                limit,
                scaling,
                sqrt_softplus=sqrt_softplus,
                one_n_tile=one_n_tile,
                softmax=softmax,
                multi_n=multi_n,
            ](
                ctx,
                output.unsafe_offset(r0 * hidden),
                scratch.unsafe_ptr().as_unsafe_any_origin(),
                xp.unsafe_offset(r0 * hidden),
                gw,
                bp,
                sg,
                su,
                sd,
                eg,
                eu,
                ed,
                n,
                E,
                hidden,
                inter,
                moe_dim,
            )
        r0 += n
    _ = scratch^


@extensibility.register("moe.glm53.prefill", DRAGONFLY)
struct Glm53MoePrefill:
    """One device's MoE partial for a prefill chunk: `moe.glm53.decode`'s
    values, parameters and output, computed by the HMX bodies of this module
    (`glm53_moe_prefill`) in even chunks that fit a core's mapping window
    (`glm53_moe_prefill_chunked`).

    A chunk with fewer rows than `glm53_moe_prefill_min_rows` runs the decode
    op's kernel instead. An intermediate width that is not a multiple of 64
    (DeepSeek-V4.1-Flash's 288 per device under TP8) takes the gate and up
    products as one N tile (`_geo`'s `one_n_tile`). `softmax` is the decode
    op's (Mistral Large 4's router).
    """

    @staticmethod
    def execute[
        top_k: Int,
        shared_dim: Int,
        moe_dim: Int,
        swiglu_limit: Float32,
        routed_scaling_factor: Float32,
        sqrt_softplus: Bool = False,
        softmax: Bool = False,
    ](
        output: Some[Output & Tensor],
        x: Some[Input & Tensor],
        gate_weight: Some[Input & Tensor],
        bias: Some[Input & Tensor],
        shared_gate: Some[Input & Tensor],
        shared_up: Some[Input & Tensor],
        shared_down: Some[Input & Tensor],
        experts_gate: Some[Input & Tensor],
        experts_up: Some[Input & Tensor],
        experts_down: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "moe.glm53.prefill"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        comptime assert (
            top_k > 0 and shared_dim > 0 and moe_dim > 0
        ), "moe.glm53.prefill: top_k, shared_dim and moe_dim must be positive"
        comptime assert (
            swiglu_limit > 0
        ), "moe.glm53.prefill: swiglu_limit must be positive"
        comptime one_n_tile = shared_dim % 64 != 0 or moe_dim % 64 != 0
        # Past one 256-wide N tile (Mistral Large 4's 768 at TP8) the
        # pipelined experts walk the gate and up N tiles in turn.
        comptime multi_n = not one_n_tile and moe_dim > 256
        var shapes = moe_op_shapes(
            name,
            shared_dim,
            moe_dim,
            output,
            x,
            gate_weight,
            bias,
            shared_gate,
            shared_up,
            shared_down,
            experts_gate,
            experts_up,
            experts_down,
        )
        var rows = shapes[0]
        var hidden = shapes[1]
        var E = shapes[2]
        var weight_bytes = (
            E * hidden * 2
            + E * 4
            + Int(shared_gate.shape()[0].value())
            * Int(shared_gate.shape()[1].value())
            + Int(shared_up.shape()[0].value())
            * Int(shared_up.shape()[1].value())
            + Int(shared_down.shape()[0].value())
            * Int(shared_down.shape()[1].value())
            + E
            * Int(experts_gate.shape()[1].value())
            * Int(experts_gate.shape()[2].value())
            + E
            * Int(experts_up.shape()[1].value())
            * Int(experts_up.shape()[2].value())
            + E
            * Int(experts_down.shape()[1].value())
            * Int(experts_down.shape()[2].value())
        )
        glm53_moe_prefill_chunked[
            top_k,
            swiglu_limit,
            routed_scaling_factor,
            sqrt_softplus=sqrt_softplus,
            one_n_tile=one_n_tile,
            softmax=softmax,
            multi_n=multi_n,
        ](
            ctx,
            _ptr[.float16, 2](output),
            _ptr[.float16, 2](x),
            _ptr[.float16, 2](gate_weight),
            _ptr[.float32, 1](bias),
            _ptr[.uint8, 2](shared_gate),
            _ptr[.uint8, 2](shared_up),
            _ptr[.uint8, 2](shared_down),
            _ptr[.uint8, 3](experts_gate),
            _ptr[.uint8, 3](experts_up),
            _ptr[.uint8, 3](experts_down),
            rows,
            E,
            hidden,
            shared_dim,
            moe_dim,
            weight_bytes,
        )
