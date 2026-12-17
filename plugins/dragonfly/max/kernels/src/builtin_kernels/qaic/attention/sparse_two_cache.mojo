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
"""Sparse MQA over two paged record caches: a sliding window and a compressed
cache, each record 512 fp16 wide and both K and V.

Target: dragonfly (AI100 aic100 and AI200 aic200); core and thread counts come from
the target.

Three ops, the Dragonfly side of the GPU compressed sparse attention
(`deepseekV41/layers/csa2.py`):

- `attention.sparse.index_list`: each query row's 640 absolute record slots,
  the 128 window slots of positions `p, p - 1, ..., p - 127`, then the
  compressed slots of the selected groups, `-1` padded. Bit for bit the list
  `csa2.index_list_ops` builds.
- `attention.sparse.window_store`: RMS-normalizes each new token's 512-wide
  latent, rotates its last 64 channels at the token's position by interleaved
  RoPE and stores it at the token's window slot.
- `attention.sparse.two_cache`: each query row's heads attend over the records
  its list names, with a per-head sink logit in the softmax denominator.

A slot names cache row `(block * layers + layer) * 128 + offset` of the
`[blocks, 1, layers, 128, 1, 512]` cache, so the attention reads every record
with no page table, and one list addresses two caches: the attention kernel is
the HMX key-split decode kernel (`flash_attention_ragged_paged`) with its
physical-row key gather over two bases.
"""

import extensibility
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable

from std.bit import log2_floor
from std.math import ceildiv

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.sync import sync_threads
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator

from .._device import DRAGONFLY
from ..glm53.common import DMA_THREAD, NUM_COMPUTE_THREADS, split_range
from ..glm53.mla import _normalize_latent_rows
from ..rope_tail import (
    ROPE_TAIL_DIM,
    load_row_tables,
    load_rope_rows,
    rope_tail_rows,
    row_position,
)
from ..utils import DRAGONFLY_NUM_CORES
from qaic_max.dma import DMAOps
from .mha_ragged_paged import (
    _FA_PAGED_MAX_BATCH,
    fa_ragged_paged_thread_mask,
    flash_attention_ragged_paged,
    sparse_decode_cores_per_unit,
)

comptime SPARSE_RECORD_DIM: Int = 512
"""Channels of a record, a query head and an output head."""

comptime SPARSE_PAGE: Int = 128
"""Records per cache page."""

comptime SPARSE_WINDOW: Int = 128
"""Window slots leading each index list."""

comptime SPARSE_MAX_COMPRESSED: Int = 512
"""Compressed slots following them."""

comptime SPARSE_INDEX_WIDTH: Int = SPARSE_WINDOW + SPARSE_MAX_COMPRESSED
"""Entries of a row's index list."""

comptime _MAX_TILE_ROWS: Int = 256
comptime _F16_BYTES: Int = 2


# ===----------------------------------------------------------------------=== #
# Index list.
# ===----------------------------------------------------------------------=== #


@inline(.never)
def _index_list_rows[
    has_comp: Bool, ratio: Int
](
    selected_v: Pointer[Int32, MutUnsafeAnyOrigin],
    out_v: Pointer[Int32, MutUnsafeAnyOrigin],
    meta_v: Pointer[UInt32, MutUnsafeAnyOrigin],
    window_lut_v: Pointer[UInt32, MutUnsafeAnyOrigin],
    comp_lut_v: Pointer[UInt32, MutUnsafeAnyOrigin],
    t0: Int,
    first: Int,
    last: Int,
    batch: Int,
    k: Int,
    window_pages: Int,
    window_layers: Int,
    window_layer: Int,
    comp_pages: Int,
    comp_layers: Int,
    comp_layer: Int,
):
    """Index-list rows `[first, last)` of the tile at row `t0`, on VTCM.

    `meta_v` holds `row_offsets [batch + 1]` then `cache_lengths [batch]`.
    Scalar: a few integer operations per entry, no vector unit."""
    var row_offsets = meta_v
    var cache_lengths = meta_v.unsafe_offset(batch + 1)
    for r in range(first, last):
        var seq_pos = row_position(row_offsets, cache_lengths, batch, t0 + r)
        var b = seq_pos[0]
        var pos = seq_pos[1]
        var out = out_v.unsafe_offset(r * SPARSE_INDEX_WIDTH)
        var wlut = window_lut_v.unsafe_offset(b * window_pages)
        for j in range(SPARSE_WINDOW):
            var e = pos - j
            var slot = Int32(-1)
            if e >= 0:
                slot = Int32(
                    (
                        Int(wlut.unsafe_offset(e // SPARSE_PAGE)[])
                        * window_layers
                        + window_layer
                    )
                    * SPARSE_PAGE
                    + e % SPARSE_PAGE
                )
            out.unsafe_offset(j)[] = slot
        var j = 0
        comptime if has_comp:
            var sel = selected_v.unsafe_offset(r * k)
            var clut = comp_lut_v.unsafe_offset(b * comp_pages)
            while j < k:
                var s = Int(sel.unsafe_offset(j)[])
                var slot = Int32(-1)
                if s >= 0:
                    var g = s // ratio
                    slot = Int32(
                        (
                            Int(clut.unsafe_offset(g // SPARSE_PAGE)[])
                            * comp_layers
                            + comp_layer
                        )
                        * SPARSE_PAGE
                        + g % SPARSE_PAGE
                    )
                out.unsafe_offset(SPARSE_WINDOW + j)[] = slot
                j += 1
        while j < SPARSE_MAX_COMPRESSED:
            out.unsafe_offset(SPARSE_WINDOW + j)[] = Int32(-1)
            j += 1


@inline(.never)
def sparse_index_list_body[
    num_cores: Int, has_comp: Bool, ratio: Int
](
    selected: Pointer[Int32, MutUnsafeAnyOrigin],
    window_lut: Pointer[UInt32, MutUnsafeAnyOrigin],
    comp_lut: Pointer[UInt32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    output: Pointer[Int32, MutUnsafeAnyOrigin],
    batch: Int,
    total_rows: Int,
    k: Int,
    window_pages: Int,
    window_layers: Int,
    window_layer: Int,
    comp_pages: Int,
    comp_layers: Int,
    comp_layer: Int,
):
    """Writes `output [total_rows, 640]` (see the module docstring).

    Rows split over `num_cores` cores, then over the compute threads. The DMA
    thread moves every operand: the tables once, then per tile of rows the
    selection in and the lists out."""
    var core = Int(npu_core_idx())
    var tid = UInt32(npu_thread_idx())
    var is_compute = Int(tid) < NUM_COMPUTE_THREADS
    var rows = split_range(core, total_rows, num_cores)
    if rows[1] <= rows[0]:
        return

    var vtcm = VTCMAllocator()
    var meta_v = vtcm.alloc[UInt32](2 * batch + 1)
    var window_lut_v = vtcm.alloc[UInt32](batch * window_pages)
    var comp_lut_v = window_lut_v
    comptime if has_comp:
        comp_lut_v = vtcm.alloc[UInt32](batch * comp_pages)
    var row_bytes = SPARSE_INDEX_WIDTH * 4
    comptime if has_comp:
        row_bytes += k * 4
    var budget = vtcm.remaining() - 2 * HVX_VECTOR_SIZE
    var tile = min(_MAX_TILE_ROWS, budget // row_bytes)
    var out_v = vtcm.alloc[Int32](tile * SPARSE_INDEX_WIDTH)
    var selected_v = out_v
    comptime if has_comp:
        selected_v = vtcm.alloc[Int32](tile * k)

    if tid == DMA_THREAD:
        load_row_tables(tid, row_offsets, cache_lengths, meta_v, batch)
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                tid,
                window_lut.unsafe_bitcast[UInt8](),
                batch * window_pages * 4,
                window_lut_v.unsafe_bitcast[UInt8](),
                0,
            )
        )
        comptime if has_comp:
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    tid,
                    comp_lut.unsafe_bitcast[UInt8](),
                    batch * comp_pages * 4,
                    comp_lut_v.unsafe_bitcast[UInt8](),
                    0,
                )
            )

    var t0 = rows[0]
    while t0 < rows[1]:
        var n = min(tile, rows[1] - t0)
        comptime if has_comp:
            if tid == DMA_THREAD:
                _ = DMAOps.wait(
                    DMAOps.submit_linear_copy(
                        tid,
                        selected.unsafe_offset(t0 * k).unsafe_bitcast[UInt8](),
                        n * k * 4,
                        selected_v.unsafe_bitcast[UInt8](),
                        0,
                    )
                )
        sync_threads(tid)

        if is_compute:
            var mine = split_range(Int(tid), n, NUM_COMPUTE_THREADS)
            _index_list_rows[has_comp, ratio](
                selected_v,
                out_v,
                meta_v,
                window_lut_v,
                comp_lut_v,
                t0,
                mine[0],
                mine[1],
                batch,
                k,
                window_pages,
                window_layers,
                window_layer,
                comp_pages,
                comp_layers,
                comp_layer,
            )
        sync_threads(tid)

        if tid == DMA_THREAD:
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    tid,
                    out_v.unsafe_bitcast[UInt8](),
                    n * SPARSE_INDEX_WIDTH * 4,
                    output.unsafe_offset(
                        t0 * SPARSE_INDEX_WIDTH
                    ).unsafe_bitcast[UInt8](),
                    0,
                )
            )
        sync_threads(tid)
        t0 += n


def _sparse_index_list_kernel[
    num_cores: Int, has_comp: Bool, ratio: Int
](
    selected: Pointer[Int32, MutUnsafeAnyOrigin],
    window_lut: Pointer[UInt32, MutUnsafeAnyOrigin],
    comp_lut: Pointer[UInt32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    output: Pointer[Int32, MutUnsafeAnyOrigin],
    batch: Int,
    total_rows: Int,
    k: Int,
    window_pages: Int,
    window_layers: Int,
    window_layer: Int,
    comp_pages: Int,
    comp_layers: Int,
    comp_layer: Int,
):
    """Monomorphic entry for `compile_function`: `sparse_index_list_body`."""
    sparse_index_list_body[num_cores, has_comp, ratio](
        selected,
        window_lut,
        comp_lut,
        row_offsets,
        cache_lengths,
        output,
        batch,
        total_rows,
        k,
        window_pages,
        window_layers,
        window_layer,
        comp_pages,
        comp_layers,
        comp_layer,
    )


def sparse_index_list[
    has_comp: Bool, ratio: Int, num_cores: Int = DRAGONFLY_NUM_CORES
](
    ctx: DeviceContext,
    selected: Pointer[Int32, MutUnsafeAnyOrigin],
    window_lut: Pointer[UInt32, MutUnsafeAnyOrigin],
    comp_lut: Pointer[UInt32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    output: Pointer[Int32, MutUnsafeAnyOrigin],
    batch: Int,
    total_rows: Int,
    k: Int,
    window_pages: Int,
    window_layers: Int,
    window_layer: Int,
    comp_pages: Int,
    comp_layers: Int,
    comp_layer: Int,
) raises:
    """Launches `sparse_index_list_body` over `num_cores` NSPs.

    `selected` is `[total_rows, k]` int32 raw positions of the selected
    groups' closing tokens (`-1` none), read only with `has_comp`; group
    `g = selected // ratio` names compressed entry `g`. The tables are
    `[batch, pages]` block ids of each cache."""
    comptime assert ratio == 1 or ratio == 2, "ratio is 1 or 2"
    if total_rows == 0:
        return
    if k > SPARSE_MAX_COMPRESSED:
        raise Error(
            "attention.sparse.index_list: more than ",
            SPARSE_MAX_COMPRESSED,
            " selected groups a row",
        )
    comptime kernel = _sparse_index_list_kernel[num_cores, has_comp, ratio]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        selected,
        window_lut,
        comp_lut,
        row_offsets,
        cache_lengths,
        output,
        batch,
        total_rows,
        k,
        window_pages,
        window_layers,
        window_layer,
        comp_pages,
        comp_layers,
        comp_layer,
    )


# ===----------------------------------------------------------------------=== #
# Window store.
# ===----------------------------------------------------------------------=== #


@inline(.never)
def sparse_window_store_body[
    num_cores: Int
](
    kv: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    freqs: Pointer[Float32, MutUnsafeAnyOrigin],
    window_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    window_lut: Pointer[UInt32, MutUnsafeAnyOrigin],
    window_pages: Int,
    window_layers: Int,
    window_layer: Int,
    batch: Int,
    total_rows: Int,
    epsilon: Float32,
):
    """Stores each row's window record (see the module docstring).

    Rows split over `num_cores` cores and the compute threads; the DMA thread
    moves every operand, one store per run of one sequence's tokens within a
    page."""
    comptime D = SPARSE_RECORD_DIM
    comptime row_bytes = D * _F16_BYTES
    var core = Int(npu_core_idx())
    var tid = UInt32(npu_thread_idx())
    var is_compute = Int(tid) < NUM_COMPUTE_THREADS
    var rows = split_range(core, total_rows, num_cores)
    if rows[1] <= rows[0]:
        return

    var vtcm = VTCMAllocator()
    var gamma_v = vtcm.alloc[Float16](D)
    var meta_v = vtcm.alloc[UInt32](2 * batch + 1)
    var lut_v = vtcm.alloc[UInt32](batch * window_pages)
    var budget = vtcm.remaining() - 4 * HVX_VECTOR_SIZE
    var tile = min(
        _MAX_TILE_ROWS, budget // (2 * row_bytes + ROPE_TAIL_DIM * 4)
    )
    var in_v = vtcm.alloc[Float16](tile * D)
    var out_v = vtcm.alloc[Float16](tile * D)
    var freqs_v = vtcm.alloc[Float32](tile * ROPE_TAIL_DIM)
    var offsets_v = meta_v
    var lengths_v = meta_v.unsafe_offset(batch + 1)

    if tid == DMA_THREAD:
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                tid,
                gamma.unsafe_bitcast[UInt8](),
                row_bytes,
                gamma_v.unsafe_bitcast[UInt8](),
                0,
            )
        )
        load_row_tables(tid, row_offsets, cache_lengths, meta_v, batch)
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                tid,
                window_lut.unsafe_bitcast[UInt8](),
                batch * window_pages * 4,
                lut_v.unsafe_bitcast[UInt8](),
                0,
            )
        )

    var t0 = rows[0]
    while t0 < rows[1]:
        var n = min(tile, rows[1] - t0)
        if tid == DMA_THREAD:
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    tid,
                    kv.unsafe_offset(t0 * D).unsafe_bitcast[UInt8](),
                    n * row_bytes,
                    in_v.unsafe_bitcast[UInt8](),
                    0,
                )
            )
            load_rope_rows(
                tid, freqs, freqs_v, offsets_v, lengths_v, batch, t0, n
            )
        sync_threads(tid)

        if is_compute:
            var mine = split_range(Int(tid), n, NUM_COMPUTE_THREADS)
            _normalize_latent_rows(
                in_v, gamma_v, out_v, mine[0], mine[1], D, epsilon
            )
            rope_tail_rows[False](
                out_v, freqs_v, mine[0], mine[1], 1, D, D - ROPE_TAIL_DIM
            )
        sync_threads(tid)

        if tid == DMA_THREAD:
            var t = 0
            while t < n:
                var seq_pos = row_position(offsets_v, lengths_v, batch, t0 + t)
                var b = seq_pos[0]
                var pos = seq_pos[1]
                var seq_end = Int(offsets_v.unsafe_offset(b + 1)[])
                var run = min(
                    min(n - t, seq_end - (t0 + t)),
                    SPARSE_PAGE - pos % SPARSE_PAGE,
                )
                var block = Int(
                    lut_v.unsafe_offset(b * window_pages + pos // SPARSE_PAGE)[]
                )
                var slot = (
                    block * window_layers + window_layer
                ) * SPARSE_PAGE + pos % SPARSE_PAGE
                _ = DMAOps.wait(
                    DMAOps.submit_linear_copy(
                        tid,
                        out_v.unsafe_offset(t * D).unsafe_bitcast[UInt8](),
                        run * row_bytes,
                        window_blocks.unsafe_offset(slot * D).unsafe_bitcast[
                            UInt8
                        ](),
                        0,
                    )
                )
                t += run
        sync_threads(tid)
        t0 += n


def _sparse_window_store_kernel[
    num_cores: Int
](
    kv: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    freqs: Pointer[Float32, MutUnsafeAnyOrigin],
    window_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    window_lut: Pointer[UInt32, MutUnsafeAnyOrigin],
    window_pages: Int,
    window_layers: Int,
    window_layer: Int,
    batch: Int,
    total_rows: Int,
    epsilon: Float32,
):
    """Monomorphic entry for `compile_function`: `sparse_window_store_body`."""
    sparse_window_store_body[num_cores](
        kv,
        gamma,
        freqs,
        window_blocks,
        row_offsets,
        cache_lengths,
        window_lut,
        window_pages,
        window_layers,
        window_layer,
        batch,
        total_rows,
        epsilon,
    )


def sparse_window_store[
    num_cores: Int = DRAGONFLY_NUM_CORES
](
    ctx: DeviceContext,
    kv: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    freqs: Pointer[Float32, MutUnsafeAnyOrigin],
    window_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    window_lut: Pointer[UInt32, MutUnsafeAnyOrigin],
    window_pages: Int,
    window_layers: Int,
    window_layer: Int,
    batch: Int,
    total_rows: Int,
    epsilon: Float32,
) raises:
    """Launches `sparse_window_store_body` over `num_cores` NSPs. `freqs` is
    the `[positions, 64]` fp32 RoPE table, `(cos, sin)` pairs a row."""
    if total_rows == 0:
        return
    comptime kernel = _sparse_window_store_kernel[num_cores]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        kv,
        gamma,
        freqs,
        window_blocks,
        row_offsets,
        cache_lengths,
        window_lut,
        window_pages,
        window_layers,
        window_layer,
        batch,
        total_rows,
        epsilon,
    )


# ===----------------------------------------------------------------------=== #
# Attention.
# ===----------------------------------------------------------------------=== #


def _sparse_two_cache_entry[
    num_cores: Int,
    num_heads: Int,
    unit_cores: Int,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    window_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch: Int,
    scale: Float16,
    sinks: Pointer[Float16, MutUnsafeAnyOrigin],
    index_list: Pointer[Int32, MutUnsafeAnyOrigin],
    comp_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
):
    """The HMX key-split kernel on a two-cache physical-row list, with sinks.

    The caches are passed as one layer of `[slots / 128, 128, 512]` rows, so
    a list slot is a physical row (`max_pages_per_seq` 1: no page table is
    read)."""
    flash_attention_ragged_paged[
        num_cores=num_cores,
        n_heads=num_heads,
        head_dim=SPARSE_RECORD_DIM,
        n_kv_heads=1,
        page_size=SPARSE_PAGE,
        fa_decode_hmx_kv_split=True,
        kv_pair_dim=1,
        out_dim=SPARSE_RECORD_DIM,
        hmx_dec_head_groups=0,
        hmx_dec_unit_cores=unit_cores,
        has_sink=True,
        selected_token_count=SPARSE_INDEX_WIDTH,
        selected_tokens_physical=True,
        selected_tokens_split=SPARSE_WINDOW,
    ](
        q,
        window_blocks,
        output,
        row_offsets,
        cache_lengths,
        # No page table on physical rows; any device buffer.
        row_offsets,
        1,
        1,
        UInt32(0),
        batch,
        scale,
        sinks=sinks,
        selected_tokens=index_list,
        # The key-split kernel reads its second cache from `k_rope_cache`.
        k_rope_cache=comp_blocks,
    )


def sparse_two_cache_attention[
    num_heads: Int,
    num_cores: Int = DRAGONFLY_NUM_CORES,
](
    ctx: DeviceContext,
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    index_list: Pointer[Int32, MutUnsafeAnyOrigin],
    sinks: Pointer[Float16, MutUnsafeAnyOrigin],
    window_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    comp_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch: Int,
    total_rows: Int,
    scale: Float16,
) raises:
    """MQA of `q [T, num_heads, 512]` over the records `index_list [T, 640]`
    names (see the module docstring), each head's softmax denominator with
    its `sinks` logit; output `[T, num_heads, 512]`.

    Every query row is a unit, prefill and decode alike, and the cores per
    unit come from the block-sparse decode's fitted rule
    (`sparse_decode_cores_per_unit`), so the key split and its merge follow
    the target's core count."""
    comptime assert num_cores.is_power_of_two(), "unit sizes are powers of two"
    if total_rows == 0:
        return
    if batch <= 0 or batch > _FA_PAGED_MAX_BATCH:
        raise Error(
            "attention.sparse.two_cache: batch ",
            batch,
            " is outside 1..",
            _FA_PAGED_MAX_BATCH,
        )
    var unit = sparse_decode_cores_per_unit(
        total_rows, 1, ceildiv(SPARSE_INDEX_WIDTH, SPARSE_PAGE), num_cores, True
    )
    comptime for e in range(log2_floor(num_cores) + 1):
        comptime g = 1 << e
        if unit == g:
            comptime kernel = _sparse_two_cache_entry[
                num_cores=num_cores,
                num_heads=num_heads,
                unit_cores=0 if g == num_cores else g,
            ]
            var compiled = ctx.compile_function[kernel]()
            ctx.enqueue_function(
                NPUExecutionConfiguration(
                    num_cores=num_cores,
                    core_thread_mask=UInt32(
                        fa_ragged_paged_thread_mask[n_kv_heads=1]()
                    ),
                ),
                compiled,
                q,
                window_blocks,
                output,
                row_offsets,
                cache_lengths,
                batch,
                scale,
                sinks,
                index_list,
                comp_blocks,
            )
            return


# ===----------------------------------------------------------------------=== #
# Registrations.
# ===----------------------------------------------------------------------=== #


@always_inline
def _ptr[
    dtype: DType
](t: Some[Tensor]) -> Pointer[Scalar[dtype], MutUnsafeAnyOrigin]:
    comptime assert conforms_to(type_of(t), TileTensorable)
    return (
        t.to_tile_tensor[dtype]()
        .as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
    )


def _check_cache[name: StaticString](cache: Some[Tensor]) raises:
    if (
        Int(cache.shape()[1].value()) != 1
        or Int(cache.shape()[3].value()) != SPARSE_PAGE
        or Int(cache.shape()[4].value()) != 1
        or Int(cache.shape()[5].value()) != SPARSE_RECORD_DIM
    ):
        raise Error(name, ": a cache must be [blocks, 1, layers, 128, 1, 512]")


@extensibility.register("attention.sparse.index_list", DRAGONFLY)
struct SparseIndexList:
    """Builds each query row's `[T, 640]` int32 absolute-slot index list.

    Values: `selected [T, k]` int32 (raw positions of the selected groups'
    closing tokens, `-1` none, `k <= 512`), `window_blocks` and `comp_blocks`
    (`[blocks, 1, layers, 128, 1, 512]` fp16, read for their shapes only),
    `window_lut [B, Pw]`, `comp_lut [B, Pc]`, `input_row_offsets [B + 1]`,
    `cache_lengths [B]`, all uint32, then the `window_layer` and
    `comp_layer` scalars. Parameters: `ratio` (1 or 2) and `has_comp`
    (False: a window-only layer, `selected`, `comp_blocks` and `comp_lut`
    unread, every compressed entry `-1`)."""

    @staticmethod
    def execute[
        ratio: Int,
        has_comp: Bool,
    ](
        output: Some[Output & Tensor],
        selected: Some[Input & Tensor],
        window_blocks: Some[MutableInput & Tensor],
        comp_blocks: Some[MutableInput & Tensor],
        window_lut: Some[Input & Tensor],
        comp_lut: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        window_layer: UInt32,
        comp_layer: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime name = "attention.sparse.index_list"
        comptime assert type_of(output).dtype == .int32
        comptime assert type_of(selected).dtype == .int32
        comptime assert type_of(window_lut).dtype == .uint32
        comptime assert type_of(comp_lut).dtype == .uint32
        comptime assert type_of(input_row_offsets).dtype == .uint32
        comptime assert type_of(cache_lengths).dtype == .uint32
        comptime assert type_of(output).rank == 2
        comptime assert type_of(selected).rank == 2
        comptime assert type_of(window_blocks).rank == 6
        comptime assert type_of(comp_blocks).rank == 6
        comptime assert type_of(window_lut).rank == 2
        comptime assert type_of(comp_lut).rank == 2
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        _check_cache[name](window_blocks)
        var batch = Int(cache_lengths.shape()[0].value())
        var total_rows = Int(output.shape()[0].value())
        if Int(output.shape()[1].value()) != SPARSE_INDEX_WIDTH:
            raise Error(name, ": output must be [T, 640]")
        if Int(input_row_offsets.shape()[0].value()) != batch + 1:
            raise Error(name, ": input_row_offsets must be [batch + 1]")
        if Int(window_lut.shape()[0].value()) != batch:
            raise Error(name, ": window_lut must be [batch, pages]")
        var k = 0
        var comp_layers = 1
        comptime if has_comp:
            _check_cache[name](comp_blocks)
            if Int(selected.shape()[0].value()) != total_rows:
                raise Error(name, ": selected must be [T, k]")
            if Int(comp_lut.shape()[0].value()) != batch:
                raise Error(name, ": comp_lut must be [batch, pages]")
            k = Int(selected.shape()[1].value())
            comp_layers = Int(comp_blocks.shape()[2].value())
        sparse_index_list[has_comp, ratio](
            ctx,
            _ptr[.int32](selected),
            _ptr[.uint32](window_lut),
            _ptr[.uint32](comp_lut),
            _ptr[.uint32](input_row_offsets),
            _ptr[.uint32](cache_lengths),
            _ptr[.int32](output),
            batch,
            total_rows,
            k,
            Int(window_lut.shape()[1].value()),
            Int(window_blocks.shape()[2].value()),
            Int(window_layer),
            Int(comp_lut.shape()[1].value()),
            comp_layers,
            Int(comp_layer),
        )


@extensibility.register("attention.sparse.window_store", DRAGONFLY)
struct SparseWindowStore:
    """Stores each new token's window record (in place on the window cache).

    Values: `kv [T, 512]` fp16 (the raw KV latent), `gamma [512]` fp16 (its
    RMSNorm weight), `freqs [positions, 64]` fp32 (the layer's RoPE table,
    `(cos, sin)` pairs), `window_blocks [blocks, 1, layers, 128, 1, 512]`
    fp16 (mutated), `input_row_offsets [B + 1]`, `cache_lengths [B]`,
    `window_lut [B, pages]`, all uint32, then the `window_layer` scalar.
    Parameter `epsilon`. No output."""

    @staticmethod
    def execute[
        epsilon: Float32 = 1e-20,
    ](
        kv: Some[Input & Tensor],
        gamma: Some[Input & Tensor],
        freqs: Some[Input & Tensor],
        window_blocks: Some[MutableInput & Tensor],
        input_row_offsets: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        window_lut: Some[Input & Tensor],
        window_layer: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime name = "attention.sparse.window_store"
        comptime assert type_of(kv).dtype == .float16
        comptime assert type_of(gamma).dtype == .float16
        comptime assert type_of(freqs).dtype == .float32
        comptime assert type_of(window_blocks).dtype == .float16
        comptime assert type_of(input_row_offsets).dtype == .uint32
        comptime assert type_of(cache_lengths).dtype == .uint32
        comptime assert type_of(window_lut).dtype == .uint32
        comptime assert type_of(kv).rank == 2
        comptime assert type_of(freqs).rank == 2
        comptime assert type_of(window_blocks).rank == 6
        comptime assert type_of(window_lut).rank == 2
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        _check_cache[name](window_blocks)
        var batch = Int(cache_lengths.shape()[0].value())
        if Int(kv.shape()[1].value()) != SPARSE_RECORD_DIM:
            raise Error(name, ": kv must be [T, 512]")
        if Int(freqs.shape()[1].value()) != ROPE_TAIL_DIM:
            raise Error(name, ": freqs must be [positions, 64]")
        if Int(input_row_offsets.shape()[0].value()) != batch + 1:
            raise Error(name, ": input_row_offsets must be [batch + 1]")
        if Int(window_lut.shape()[0].value()) != batch:
            raise Error(name, ": window_lut must be [batch, pages]")
        sparse_window_store(
            ctx,
            _ptr[.float16](kv),
            _ptr[.float16](gamma),
            _ptr[.float32](freqs),
            _ptr[.float16](window_blocks),
            _ptr[.uint32](input_row_offsets),
            _ptr[.uint32](cache_lengths),
            _ptr[.uint32](window_lut),
            Int(window_lut.shape()[1].value()),
            Int(window_blocks.shape()[2].value()),
            Int(window_layer),
            batch,
            Int(kv.shape()[0].value()),
            epsilon,
        )


@extensibility.register("attention.sparse.two_cache", DRAGONFLY)
struct SparseTwoCache:
    """Sparse MQA over the window and compressed caches, with sinks.

    Output `[T, H, 512]` fp16, the heads' outputs still rotated. Values: `q
    [T, H, 512]` fp16 (tails rotated), `index_list [T, 640]` int32 (the
    `attention.sparse.index_list` output), `sinks [H]` fp16 (`attn_sink`),
    `window_blocks` and `comp_blocks` (`[blocks, 1, layers, 128, 1, 512]`
    fp16, read only; a window-only layer passes the window cache twice),
    `input_row_offsets [B + 1]` and `cache_lengths [B]` uint32. Parameter
    `num_heads`. The softmax scale is `512 ** -0.5`."""

    @staticmethod
    def execute[
        num_heads: Int,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        index_list: Some[Input & Tensor],
        sinks: Some[Input & Tensor],
        window_blocks: Some[MutableInput & Tensor],
        comp_blocks: Some[MutableInput & Tensor],
        input_row_offsets: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "attention.sparse.two_cache"
        comptime assert type_of(output).dtype == .float16
        comptime assert type_of(q).dtype == .float16
        comptime assert type_of(index_list).dtype == .int32
        comptime assert type_of(sinks).dtype == .float16
        comptime assert type_of(window_blocks).dtype == .float16
        comptime assert type_of(comp_blocks).dtype == .float16
        comptime assert type_of(input_row_offsets).dtype == .uint32
        comptime assert type_of(cache_lengths).dtype == .uint32
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime assert type_of(index_list).rank == 2
        comptime assert type_of(window_blocks).rank == 6
        comptime assert type_of(comp_blocks).rank == 6
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        _check_cache[name](window_blocks)
        _check_cache[name](comp_blocks)
        var total_rows = Int(q.shape()[0].value())
        if (
            Int(q.shape()[1].value()) != num_heads
            or Int(q.shape()[2].value()) != SPARSE_RECORD_DIM
        ):
            raise Error(name, ": q must be [T, num_heads, 512]")
        comptime for i in range(3):
            if Int(output.shape()[i].value()) != Int(q.shape()[i].value()):
                raise Error(name, ": output must match q")
        if (
            Int(index_list.shape()[0].value()) != total_rows
            or Int(index_list.shape()[1].value()) != SPARSE_INDEX_WIDTH
        ):
            raise Error(name, ": index_list must be [T, 640]")
        if Int(sinks.shape()[0].value()) != num_heads:
            raise Error(name, ": sinks must be [num_heads]")
        var batch = Int(cache_lengths.shape()[0].value())
        if Int(input_row_offsets.shape()[0].value()) != batch + 1:
            raise Error(name, ": input_row_offsets must be [batch + 1]")
        sparse_two_cache_attention[num_heads](
            ctx,
            _ptr[.float16](q),
            _ptr[.int32](index_list),
            _ptr[.float16](sinks),
            _ptr[.float16](window_blocks),
            _ptr[.float16](comp_blocks),
            _ptr[.float16](output),
            _ptr[.uint32](input_row_offsets),
            _ptr[.uint32](cache_lengths),
            batch,
            total_rows,
            Float16(0.044194173824159216),
        )
