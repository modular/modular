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
"""`attention.glm53.kda.conv1d`: KDA's depthwise causal conv1d with a state pool.

Target: AI100 (aic100); nothing here is aic100-specific beyond the thread
counts `qaic_max.target` supplies.

The oracle is `causal_conv1d` in
`max/tests/integration/architectures/glm5_next/kda/torch_reference.py`, and the
op mirrors the GPU's `gated_delta_conv1d_fwd` (`max/kernels/src/state_space/
gated_delta_conv1d.mojo`) operand for operand. Per sequence `b`, over its
tokens `[row_offsets[b], row_offsets[b+1])` and channel `c`:

```text
ext      = concat(pool[slot_idx[b], c, :], qkv[tokens, c])     oldest first
out[t,c] = sum_j weight[c, j] * ext[t + j]                     j = 0 .. K-1
pool[slot_idx[b], c, :] = last K-1 entries of ext
```

All fp32, summed in increasing `j`. No activation: the layer applies `silu`
after, as on the GPU. As on the GPU, only `K = 4` is compiled.

Each NSP takes a contiguous channel slice (3072 / 16 = 192 at GLM's TP8
width) and computes it as fp32 HVX vectors of 32 channels. The batch's
tokens, contiguous rows of `qkv`, are walked in tiles that may span several
sequences, so a decode batch is a single tile; a sequence's part of a tile is
a segment. A segment's K-1 history rows are the pool's window when its
sequence starts in the tile, or the last K-1 rows of the sequence's `ext` in
the previous tile when it continues, so a sequence shorter than the window
keeps the older state entries exactly as the oracle's concatenation does. The
window a sequence ends with goes back to its pool row.

Tiles are double buffered: while the compute threads work on tile `i`, the
DMA thread loads tile `i+1` and the stores of tile `i-1` drain. As on the
GPU, no two sequences of a batch name the same pool row: a pool row may be
read before an earlier sequence's row is written back.
"""

import extensibility
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable

from std.math import ceildiv
from std.utils import StaticTuple

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.qshim import hexagon_dm_wait
from qaic_max.sync import sync_threads
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator

from .._device import DRAGONFLY
from ..softmax.exp import exp_approx_fp32, rcp_approx_fp32
from ..utils import DRAGONFLY_NUM_CORES
from qaic_max.dma import DMAOps
from .common import (
    DMA_THREAD,
    NUM_COMPUTE_THREADS,
    split_range,
)
from .mhc import _widen_f16

comptime KERNEL_SIZE: Int = 4
"""The one compiled conv width, GLM's and the GPU op's."""

comptime _TILE_TOKENS: Int = 32
"""Tokens per tile. Smaller tiles shorten the first load and the last store,
which nothing overlaps."""

comptime _MAX_SEGMENTS: Int = 16
"""Segments per tile; sizes the history and pool staging buffers."""

comptime _F32_BYTES: Int = 4
comptime _F16_BYTES: Int = 2

comptime _LANES: Int = HVX_VECTOR_SIZE // _F32_BYTES
"""fp32 channels per HVX vector."""

comptime _HALF_LANES: Int = 64
"""fp16 channels per HVX vector, the width `_widen_f16` takes."""

comptime _DESCRIPTOR_LIMIT: Int = 65535
"""Largest height, row width or stride a UDMA descriptor field holds."""


@fieldwise_init
struct _Tile(TrivialRegisterPassable):
    """Tokens `[begin, end)` of the batch, held by sequences `first_seq` to
    `last_seq` (any empty ones among them have no segment)."""

    var begin: Int
    var end: Int
    var first_seq: Int
    var last_seq: Int


@fieldwise_init
struct _Segment(TrivialRegisterPassable):
    """Sequence `seq`'s tokens `[begin, end)` inside one tile."""

    var seq: Int
    var begin: Int
    var end: Int
    var starts: Bool
    """The sequence's first token is here: its history is its pool row."""
    var ends: Bool
    """The sequence's last token is here: its pool row is written back."""


@fieldwise_init
struct _Slice(TrivialRegisterPassable):
    """One NSP's channels `[c0, c0 + width)` and its VTCM buffers.

    VTCM rows hold `row_floats` fp32, `width` rounded up to whole vectors;
    the padding lanes are computed but never stored. Buffers indexed by a
    parity are double buffered.
    """

    var c0: Int
    var width: Int
    var channels: Int
    var vectors: Int
    var row_floats: Int
    var tile: Int
    var offsets: Pointer[UInt32, MutUnsafeUntrackedOrigin]
    var slots: Pointer[UInt32, MutUnsafeUntrackedOrigin]
    var taps: Pointer[Float32, MutUnsafeUntrackedOrigin]
    """`[K, row_floats]`: the weight, tap major."""
    var x_base: Pointer[Float32, MutUnsafeUntrackedOrigin]
    """`[2, tile, row_floats]`: input tokens."""
    var out_base: Pointer[Float32, MutUnsafeUntrackedOrigin]
    """`[2, tile, row_floats]`: output tokens."""
    var hist_base: Pointer[Float32, MutUnsafeUntrackedOrigin]
    """`[2, _MAX_SEGMENTS, window_floats]`: segment history rows, token
    major."""
    var pool_in_base: Pointer[Float32, MutUnsafeUntrackedOrigin]
    """`[2, _MAX_SEGMENTS, window_floats]`: pool rows read, channel major."""
    var pool_out_base: Pointer[Float32, MutUnsafeUntrackedOrigin]
    """`[2, _MAX_SEGMENTS, window_floats]`: pool rows written."""
    var window_floats: Int
    """`(K - 1) * row_floats`: one segment's window in either layout."""
    var stage_base: Pointer[Float16, MutUnsafeUntrackedOrigin]
    """`[2, tile, stage_row]` fp16: the raw q/k/v rows of the fused body,
    widened into `x`. Empty in the plain body."""
    var stage_row: Int
    """`row_floats` rounded up to whole fp16 vectors."""

    @inline(.always)
    def offsets_v(self) -> Pointer[UInt32, MutUnsafeAnyOrigin]:
        return self.offsets.unsafe_origin_cast[MutUnsafeAnyOrigin]()

    @inline(.always)
    def slots_v(self) -> Pointer[UInt32, MutUnsafeAnyOrigin]:
        return self.slots.unsafe_origin_cast[MutUnsafeAnyOrigin]()

    @inline(.always)
    def taps_v(self) -> Pointer[Float32, MutUnsafeAnyOrigin]:
        return self.taps.unsafe_origin_cast[MutUnsafeAnyOrigin]()

    @inline(.always)
    def x(self, parity: Int) -> Pointer[Float32, MutUnsafeAnyOrigin]:
        return self.x_base.unsafe_offset(
            parity * self.tile * self.row_floats
        ).unsafe_origin_cast[MutUnsafeAnyOrigin]()

    @inline(.always)
    def out(self, parity: Int) -> Pointer[Float32, MutUnsafeAnyOrigin]:
        return self.out_base.unsafe_offset(
            parity * self.tile * self.row_floats
        ).unsafe_origin_cast[MutUnsafeAnyOrigin]()

    @inline(.always)
    def stage(self, parity: Int) -> Pointer[Float16, MutUnsafeAnyOrigin]:
        return self.stage_base.unsafe_offset(
            parity * self.tile * self.stage_row
        ).unsafe_origin_cast[MutUnsafeAnyOrigin]()

    @inline(.always)
    def hist(
        self, parity: Int, segment: Int
    ) -> Pointer[Float32, MutUnsafeAnyOrigin]:
        return self.hist_base.unsafe_offset(
            (parity * _MAX_SEGMENTS + segment) * self.window_floats
        ).unsafe_origin_cast[MutUnsafeAnyOrigin]()

    @inline(.always)
    def pool_in(
        self, parity: Int, segment: Int
    ) -> Pointer[Float32, MutUnsafeAnyOrigin]:
        return self.pool_in_base.unsafe_offset(
            (parity * _MAX_SEGMENTS + segment) * self.window_floats
        ).unsafe_origin_cast[MutUnsafeAnyOrigin]()

    @inline(.always)
    def pool_out(
        self, parity: Int, segment: Int
    ) -> Pointer[Float32, MutUnsafeAnyOrigin]:
        return self.pool_out_base.unsafe_offset(
            (parity * _MAX_SEGMENTS + segment) * self.window_floats
        ).unsafe_origin_cast[MutUnsafeAnyOrigin]()


@fieldwise_init
struct _Sources(TrivialRegisterPassable):
    """The conv's input: `qkv` fp32 `[tokens, channels]`, or, for the fused
    body, the three fp16 projection outputs `[tokens, channels / 3]`."""

    var qkv: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var q: Pointer[Float16, MutUnsafeUntrackedOrigin]
    var k: Pointer[Float16, MutUnsafeUntrackedOrigin]
    var v: Pointer[Float16, MutUnsafeUntrackedOrigin]

    @inline(.always)
    def qkv_v(self) -> Pointer[Float32, MutUnsafeAnyOrigin]:
        return self.qkv.unsafe_origin_cast[MutUnsafeAnyOrigin]()

    @inline(.always)
    def part(self, index: Int) -> Pointer[Float16, MutUnsafeAnyOrigin]:
        var p = self.q
        if index == 1:
            p = self.k
        elif index == 2:
            p = self.v
        return p.unsafe_origin_cast[MutUnsafeAnyOrigin]()


@inline(.always)
def _sigmoid(x: SIMD[.float32, _LANES]) -> SIMD[.float32, _LANES]:
    """As the recurrence's gate and beta: the argument clamped to [-30, 30]
    keeps `exp_approx_fp32` in range and the reciprocal's argument normal."""
    return rcp_approx_fp32(exp_approx_fp32(-x.clamp(-30.0, 30.0)) + 1.0)


@inline(.always)
def _segment_at(
    offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    seq_from: Int,
    begin: Int,
    tile_end: Int,
) -> _Segment:
    """The segment holding token `begin`, searching from sequence
    `seq_from` on; empty sequences are passed over."""
    var seq = seq_from
    while Int(offsets.unsafe_load(seq + 1)) <= begin:
        seq += 1
    var seq_end = Int(offsets.unsafe_load(seq + 1))
    var end = min(seq_end, tile_end)
    return _Segment(
        seq,
        begin,
        end,
        begin == Int(offsets.unsafe_load(seq)),
        end == seq_end,
    )


@inline(.always)
def _tile_at(
    offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    seq_from: Int,
    begin: Int,
    total_end: Int,
    tile_tokens: Int,
) -> _Tile:
    """The tile starting at token `begin`: up to `tile_tokens` tokens in at
    most `_MAX_SEGMENTS` segments; empty once `begin` reaches `total_end`."""
    var limit = min(begin + tile_tokens, total_end)
    var end = begin
    var seq = seq_from
    var segments = 0
    while end < limit and segments < _MAX_SEGMENTS:
        var segment = _segment_at(offsets, seq, end, limit)
        end = segment.end
        seq = segment.seq
        segments += 1
    return _Tile(begin, end, seq_from, seq)


@inline(.always)
def _ext_row(
    hist: Pointer[Float32, MutUnsafeAnyOrigin],
    x: Pointer[Float32, MutUnsafeAnyOrigin],
    local_begin: Int,
    row: Int,
    window: Int,
    row_floats: Int,
) -> Pointer[Float32, MutUnsafeAnyOrigin]:
    """Row `row` of a segment's `ext`: `window` history rows, then the
    segment's tokens, which sit from row `local_begin` of the tile's input."""
    if row < window:
        return hist.unsafe_offset(row * row_floats)
    return x.unsafe_offset((local_begin + row - window) * row_floats)


@inline(.always)
def _submit_bytes(
    tid: UInt32,
    src: Pointer[UInt8, MutUnsafeAnyOrigin],
    size: Int,
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
):
    """Submits a linear copy with no handle; `hexagon_dm_wait` retires it."""
    comptime max_chunk = _DESCRIPTOR_LIMIT // HVX_VECTOR_SIZE * HVX_VECTOR_SIZE
    var done = 0
    while done < size:
        var chunk = min(max_chunk, size - done)
        _ = DMAOps.submit_linear(
            tid,
            src.unsafe_offset(done),
            UInt32(chunk),
            dst.unsafe_offset(done),
            False,
            0,
        )
        done += chunk


@inline(.always)
def _submit_rows(
    tid: UInt32,
    src: Pointer[UInt8, MutUnsafeAnyOrigin],
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
    rows: Int,
    row_bytes: Int,
    dst_stride: Int,
    src_stride: Int,
):
    """Submits a strided copy with no handle: one 2-D descriptor when its
    fields fit, else a linear copy per row."""
    if (
        rows <= _DESCRIPTOR_LIMIT
        and row_bytes <= _DESCRIPTOR_LIMIT
        and dst_stride <= _DESCRIPTOR_LIMIT
        and src_stride <= _DESCRIPTOR_LIMIT
    ):
        _ = DMAOps.submit_2d_unsafe(
            tid,
            src,
            dst,
            UInt32(rows),
            UInt32(row_bytes),
            UInt32(dst_stride),
            UInt32(src_stride),
            False,
            0,
        )
        return
    for r in range(rows):
        _submit_bytes(
            tid,
            src.unsafe_offset(r * src_stride),
            row_bytes,
            dst.unsafe_offset(r * dst_stride),
        )


def _submit_stage_rows(
    tid: UInt32,
    slice: _Slice,
    tile: _Tile,
    parity: Int,
    sources: _Sources,
):
    """Loads the tile's fp16 rows of this slice's channels into the staging
    buffer, one copy per projection output the slice overlaps."""
    var part_width = slice.channels // 3
    var c = slice.c0
    var end = slice.c0 + slice.width
    while c < end:
        var part = c // part_width
        var piece_end = min(end, (part + 1) * part_width)
        _submit_rows(
            tid,
            sources.part(part)
            .unsafe_offset(tile.begin * part_width + c - part * part_width)
            .unsafe_bitcast[UInt8](),
            slice.stage(parity)
            .unsafe_offset(c - slice.c0)
            .unsafe_bitcast[UInt8](),
            tile.end - tile.begin,
            (piece_end - c) * _F16_BYTES,
            slice.stage_row * _F16_BYTES,
            part_width * _F16_BYTES,
        )
        c = piece_end


def _submit_loads[
    window: Int, fused: Bool = False
](
    tid: UInt32,
    slice: _Slice,
    tile: _Tile,
    parity: Int,
    sources: _Sources,
    pool: Pointer[Float32, MutUnsafeAnyOrigin],
):
    """Loads the tile's input rows and the pool rows of the sequences that
    start in it into buffer `parity`."""
    comptime if fused:
        _submit_stage_rows(tid, slice, tile, parity, sources)
    else:
        _submit_rows(
            tid,
            sources.qkv_v()
            .unsafe_offset(tile.begin * slice.channels + slice.c0)
            .unsafe_bitcast[UInt8](),
            slice.x(parity).unsafe_bitcast[UInt8](),
            tile.end - tile.begin,
            slice.width * _F32_BYTES,
            slice.row_floats * _F32_BYTES,
            slice.channels * _F32_BYTES,
        )
    var begin = tile.begin
    var seq = tile.first_seq
    var s = 0
    while begin < tile.end:
        var segment = _segment_at(slice.offsets_v(), seq, begin, tile.end)
        if segment.starts:
            var slot = Int(slice.slots_v().unsafe_load(segment.seq))
            _submit_bytes(
                tid,
                pool.unsafe_offset(
                    (slot * slice.channels + slice.c0) * window
                ).unsafe_bitcast[UInt8](),
                slice.width * window * _F32_BYTES,
                slice.pool_in(parity, s).unsafe_bitcast[UInt8](),
            )
        begin = segment.end
        seq = segment.seq + 1
        s += 1


def _submit_stores[
    window: Int
](
    tid: UInt32,
    slice: _Slice,
    tile: _Tile,
    parity: Int,
    output: Pointer[Float32, MutUnsafeAnyOrigin],
    pool: Pointer[Float32, MutUnsafeAnyOrigin],
):
    """Stores the tile's output rows and the pool rows of the sequences that
    end in it from buffer `parity`."""
    _submit_rows(
        tid,
        slice.out(parity).unsafe_bitcast[UInt8](),
        output.unsafe_offset(
            tile.begin * slice.channels + slice.c0
        ).unsafe_bitcast[UInt8](),
        tile.end - tile.begin,
        slice.width * _F32_BYTES,
        slice.channels * _F32_BYTES,
        slice.row_floats * _F32_BYTES,
    )
    var begin = tile.begin
    var seq = tile.first_seq
    var s = 0
    while begin < tile.end:
        var segment = _segment_at(slice.offsets_v(), seq, begin, tile.end)
        if segment.ends:
            var slot = Int(slice.slots_v().unsafe_load(segment.seq))
            _submit_bytes(
                tid,
                slice.pool_out(parity, s).unsafe_bitcast[UInt8](),
                slice.width * window * _F32_BYTES,
                pool.unsafe_offset(
                    (slot * slice.channels + slice.c0) * window
                ).unsafe_bitcast[UInt8](),
            )
        begin = segment.end
        seq = segment.seq + 1
        s += 1


def _merge_mask[
    stride: Int, out_vector: Int, source: Int, deal: Bool
]() -> Array[SIMDLength, _LANES]:
    """The shuffle that merges source vector `source` (at least 1) into
    output vector `out_vector` of a stride-`stride` lane permutation.

    Dealing reads `stride` vectors of `[_LANES][stride]` elements and writes
    `stride` vectors, lane `i` of vector `r` taking element `i * stride + r`;
    interleaving is its inverse. The first merge picks from sources 0 and 1;
    later ones keep the lanes already placed and take source `source`'s.
    """
    var mask = Array[SIMDLength, _LANES](fill=0)
    for lane in range(_LANES):
        var element: Int
        var from_vector: Int
        comptime if deal:
            element = lane * stride + out_vector
            from_vector = element // _LANES
            element = element % _LANES
        else:
            var position = out_vector * _LANES + lane
            from_vector = position % stride
            element = position // stride
        if source == 1 and from_vector == 0:
            mask[lane] = element
        elif from_vector == source:
            mask[lane] = _LANES + element
        elif source == 1:
            mask[lane] = 0
        else:
            mask[lane] = lane
    return mask^


@inline(.always)
def _permute_lanes[
    stride: Int, out_vector: Int, deal: Bool
](sources: StaticTuple[SIMD[.float32, _LANES], stride]) -> SIMD[
    .float32, _LANES
]:
    """Output vector `out_vector` of `_merge_mask`'s permutation."""
    comptime if stride == 1:
        return sources[0]
    var merged = sources[0].shuffle[_merge_mask[stride, out_vector, 1, deal]()](
        sources[1]
    )
    comptime for source in range(2, stride):
        merged = merged.shuffle[
            _merge_mask[stride, out_vector, source, deal]()
        ](sources[source])
    return merged


@__llvm_metadata(`llvm.hexagon_hvx`)
def _deal_rows[
    stride: Int
](
    src: Pointer[Float32, MutUnsafeAnyOrigin],
    dst: Pointer[Float32, MutUnsafeAnyOrigin],
    row_floats: Int,
    first: Int,
    last: Int,
):
    """Transposes channel vectors `[first, last)` of the channel-major
    `[channels][stride]` block `src` to `stride` rows of `dst`."""
    for v in range(first, last):
        var sources = StaticTuple[SIMD[.float32, _LANES], stride]()
        comptime for k in range(stride):
            sources[k] = src.unsafe_load[width=_LANES, alignment=128](
                (v * stride + k) * _LANES
            )
        comptime for r in range(stride):
            dst.unsafe_store[alignment=128](
                r * row_floats + v * _LANES,
                _permute_lanes[stride, r, True](sources),
            )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _interleave_window[
    window: Int
](
    hist: Pointer[Float32, MutUnsafeAnyOrigin],
    x: Pointer[Float32, MutUnsafeAnyOrigin],
    local_begin: Int,
    tokens: Int,
    dst: Pointer[Float32, MutUnsafeAnyOrigin],
    row_floats: Int,
    first: Int,
    last: Int,
):
    """Writes channel vectors `[first, last)` of a segment's trailing
    window, rows `[tokens, tokens + window)` of its `ext`, to the
    channel-major `[channels][window]` block `dst`."""
    for v in range(first, last):
        var sources = StaticTuple[SIMD[.float32, _LANES], window]()
        comptime for j in range(window):
            sources[j] = _ext_row(
                hist, x, local_begin, tokens + j, window, row_floats
            ).unsafe_load[width=_LANES, alignment=128](v * _LANES)
        comptime for k in range(window):
            dst.unsafe_store[alignment=128](
                (v * window + k) * _LANES,
                _permute_lanes[window, k, False](sources),
            )


def _load_histories[
    window: Int
](tid: UInt32, slice: _Slice, tile: _Tile, parity: Int):
    """Transposes this thread's channel vectors of the pool rows staged for
    the tile's starting segments into their history rows."""
    var mine = split_range(Int(tid), slice.vectors, NUM_COMPUTE_THREADS)
    if mine[1] <= mine[0]:
        return
    var begin = tile.begin
    var seq = tile.first_seq
    var s = 0
    while begin < tile.end:
        var segment = _segment_at(slice.offsets_v(), seq, begin, tile.end)
        if segment.starts:
            _deal_rows[window](
                slice.pool_in(parity, s),
                slice.hist(parity, s),
                slice.row_floats,
                mine[0],
                mine[1],
            )
        begin = segment.end
        seq = segment.seq + 1
        s += 1


@__llvm_metadata(`llvm.hexagon_hvx`)
def _conv_rows[
    kernel_size: Int, silu: Bool = False
](
    taps: Pointer[Float32, MutUnsafeAnyOrigin],
    hist: Pointer[Float32, MutUnsafeAnyOrigin],
    x: Pointer[Float32, MutUnsafeAnyOrigin],
    output_rows: Pointer[Float32, MutUnsafeAnyOrigin],
    local_begin: Int,
    first: Int,
    last: Int,
    row_floats: Int,
    vectors: Int,
):
    """Writes the tile's output rows `[first, last)`, all in the segment
    whose tokens sit from tile row `local_begin`.

    Per vector of channels the taps stay in registers and the window slides
    through registers, so a token costs one load and one store. With `silu`
    the stored value is `acc * sigmoid(acc)`.
    """
    comptime window = kernel_size - 1
    for v in range(vectors):
        var col = v * _LANES
        var w = StaticTuple[SIMD[.float32, _LANES], kernel_size]()
        comptime for j in range(kernel_size):
            w[j] = taps.unsafe_load[width=_LANES, alignment=128](
                j * row_floats + col
            )
        var h = StaticTuple[SIMD[.float32, _LANES], window]()
        comptime for j in range(window):
            h[j] = _ext_row(
                hist,
                x,
                local_begin,
                first - local_begin + j,
                window,
                row_floats,
            ).unsafe_load[width=_LANES, alignment=128](col)
        for t in range(first, last):
            var x_t = x.unsafe_load[width=_LANES, alignment=128](
                t * row_floats + col
            )
            var acc = w[0] * h[0]
            comptime for j in range(1, window):
                acc = acc + w[j] * h[j]
            acc = acc + w[window] * x_t
            comptime if silu:
                output_rows.unsafe_store[alignment=128](
                    t * row_floats + col, acc * _sigmoid(acc)
                )
            else:
                output_rows.unsafe_store[alignment=128](
                    t * row_floats + col, acc
                )
            comptime for j in range(window - 1):
                h[j] = h[j + 1]
            h[window - 1] = x_t


@__llvm_metadata(`llvm.hexagon_hvx`)
def _copy_row(
    src: Pointer[Float32, MutUnsafeAnyOrigin],
    dst: Pointer[Float32, MutUnsafeAnyOrigin],
    row_floats: Int,
):
    for i in range(0, row_floats, _LANES):
        dst.unsafe_store[alignment=128](
            i, src.unsafe_load[width=_LANES, alignment=128](i)
        )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _widen_rows(
    src: Pointer[Float16, MutUnsafeAnyOrigin],
    dst: Pointer[Float32, MutUnsafeAnyOrigin],
    stage_row: Int,
    row_floats: Int,
    first: Int,
    last: Int,
):
    """Widens rows `[first, last)` of the fp16 staging buffer into the fp32
    rows of `dst`, exactly. A row of an odd number of vectors ends in half a
    conversion; the other half would land in the next row."""
    for r in range(first, last):
        for c in range(0, row_floats, _HALF_LANES):
            var wide = _widen_f16(
                src.unsafe_load[width=_HALF_LANES, alignment=HVX_VECTOR_SIZE](
                    r * stage_row + c
                )
            )
            dst.unsafe_store[alignment=HVX_VECTOR_SIZE](
                r * row_floats + c, wide.slice[_LANES]()
            )
            if c + _LANES < row_floats:
                dst.unsafe_store[alignment=HVX_VECTOR_SIZE](
                    r * row_floats + c + _LANES,
                    wide.slice[_LANES, offset=_LANES](),
                )


def _widen_tile(tid: UInt32, slice: _Slice, tile: _Tile, parity: Int):
    """This thread's rows of the staged fp16 tile, widened into `x`."""
    var mine = split_range(Int(tid), tile.end - tile.begin, NUM_COMPUTE_THREADS)
    if mine[1] > mine[0]:
        _widen_rows(
            slice.stage(parity),
            slice.x(parity),
            slice.stage_row,
            slice.row_floats,
            mine[0],
            mine[1],
        )


def _compute_tile[
    kernel_size: Int, silu: Bool = False
](tid: UInt32, slice: _Slice, tile: _Tile, parity: Int):
    """This thread's share of tile `tile` in buffer `parity`.

    The thread convolves its run of the tile's tokens, transposes its
    channel vectors of each ending sequence's final window for the pool, and
    when the last sequence continues, copies its share of that sequence's
    trailing window into the other buffer's first history slot.
    """
    comptime window = kernel_size - 1
    var x = slice.x(parity)
    var mine = split_range(Int(tid), tile.end - tile.begin, NUM_COMPUTE_THREADS)
    var my_vectors = split_range(Int(tid), slice.vectors, NUM_COMPUTE_THREADS)
    var begin = tile.begin
    var seq = tile.first_seq
    var s = 0
    while begin < tile.end:
        var segment = _segment_at(slice.offsets_v(), seq, begin, tile.end)
        var local_begin = segment.begin - tile.begin
        var local_end = segment.end - tile.begin
        var hist = slice.hist(parity, s)
        var first = max(mine[0], local_begin)
        var last = min(mine[1], local_end)
        if first < last:
            _conv_rows[kernel_size, silu](
                slice.taps_v(),
                hist,
                x,
                slice.out(parity),
                local_begin,
                first,
                last,
                slice.row_floats,
                slice.vectors,
            )
        # The trailing window is rows `[m, m + window)` of the segment's
        # `ext`, which for a short segment reaches into its history.
        var m = local_end - local_begin
        if segment.ends:
            if my_vectors[1] > my_vectors[0]:
                _interleave_window[window](
                    hist,
                    x,
                    local_begin,
                    m,
                    slice.pool_out(parity, s),
                    slice.row_floats,
                    my_vectors[0],
                    my_vectors[1],
                )
        elif segment.end == tile.end:
            var carry = slice.hist(1 - parity, 0)
            for j in range(Int(tid), window, NUM_COMPUTE_THREADS):
                _copy_row(
                    _ext_row(
                        hist, x, local_begin, m + j, window, slice.row_floats
                    ),
                    carry.unsafe_offset(j * slice.row_floats),
                    slice.row_floats,
                )
        begin = segment.end
        seq = segment.seq + 1
        s += 1


@inline(.always)
def _conv_stage[
    num_cores: Int, kernel_size: Int, tile_tokens: Int, fused: Bool
](
    sources: _Sources,
    weight: Pointer[Float32, MutUnsafeAnyOrigin],
    pool: Pointer[Float32, MutUnsafeAnyOrigin],
    slot_idx: Pointer[UInt32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
    channels: Int,
    batch: Int,
):
    """The body of `kda_conv1d_body` and `kda_conv1d_fused_body`."""
    comptime assert kernel_size >= 2, "the conv needs a history row"
    comptime window = kernel_size - 1
    var core = Int(npu_core_idx())
    var tid = UInt32(npu_thread_idx())
    var is_compute = Int(tid) < NUM_COMPUTE_THREADS

    var channel_range = split_range(core, channels, num_cores)
    var c0 = channel_range[0]
    var width = channel_range[1] - c0
    if width <= 0:
        return
    var vectors = ceildiv(width, _LANES)
    var row_floats = vectors * _LANES
    var window_floats = window * row_floats

    var vtcm = VTCMAllocator()
    var offsets_v = vtcm.alloc[UInt32](batch + 1)
    var slots_v = vtcm.alloc[UInt32](batch)
    var weight_v = vtcm.alloc[Float32](kernel_size * row_floats)
    var taps_v = vtcm.alloc[Float32](kernel_size * row_floats)
    var hist_v = vtcm.alloc[Float32](2 * _MAX_SEGMENTS * window_floats)
    var pool_in_v = vtcm.alloc[Float32](2 * _MAX_SEGMENTS * window_floats)
    var pool_out_v = vtcm.alloc[Float32](2 * _MAX_SEGMENTS * window_floats)
    var stage_row = ceildiv(row_floats, _HALF_LANES) * _HALF_LANES
    var stage_bytes = 2 * stage_row * _F16_BYTES if fused else 0
    var budget = vtcm.remaining() - 2 * HVX_VECTOR_SIZE
    var tile = min(
        tile_tokens, budget // (4 * row_floats * _F32_BYTES + stage_bytes)
    )
    var x_v = vtcm.alloc[Float32](2 * tile * row_floats)
    var out_v = vtcm.alloc[Float32](2 * tile * row_floats)
    var stage_v = vtcm.alloc[Float16](tile * stage_bytes // _F16_BYTES)
    var slice = _Slice(
        c0,
        width,
        channels,
        vectors,
        row_floats,
        tile,
        offsets_v.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        slots_v.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        taps_v.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        x_v.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        out_v.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        hist_v.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        pool_in_v.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        pool_out_v.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        window_floats,
        stage_v.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        stage_row,
    )

    if tid == DMA_THREAD:
        _submit_bytes(
            tid,
            row_offsets.unsafe_bitcast[UInt8](),
            (batch + 1) * 4,
            offsets_v.unsafe_bitcast[UInt8](),
        )
        _submit_bytes(
            tid,
            slot_idx.unsafe_bitcast[UInt8](),
            batch * 4,
            slots_v.unsafe_bitcast[UInt8](),
        )
        _submit_bytes(
            tid,
            weight.unsafe_offset(c0 * kernel_size).unsafe_bitcast[UInt8](),
            width * kernel_size * _F32_BYTES,
            weight_v.unsafe_bitcast[UInt8](),
        )
        _ = hexagon_dm_wait()
    sync_threads(tid)

    var total_end = Int(offsets_v.unsafe_load(batch))
    var current = _tile_at(
        offsets_v, 0, Int(offsets_v.unsafe_load(0)), total_end, tile
    )
    if current.end <= current.begin:
        return

    if tid == DMA_THREAD:
        _submit_loads[window, fused](tid, slice, current, 0, sources, pool)
        _ = hexagon_dm_wait()
    elif is_compute:
        var my_vectors = split_range(Int(tid), vectors, NUM_COMPUTE_THREADS)
        if my_vectors[1] > my_vectors[0]:
            _deal_rows[kernel_size](
                weight_v, taps_v, row_floats, my_vectors[0], my_vectors[1]
            )
    sync_threads(tid)
    if is_compute:
        _load_histories[window](tid, slice, current, 0)
        comptime if fused:
            _widen_tile(tid, slice, current, 0)
    sync_threads(tid)

    # Per tile: compute `current` while `following` loads and the stores
    # of the tile before drain; then stage `following`'s histories while
    # `current`'s stores start.
    var parity = 0
    while True:
        var following = _tile_at(
            offsets_v, current.last_seq, current.end, total_end, tile
        )
        var has_following = following.end > following.begin
        if is_compute:
            _compute_tile[kernel_size, fused](tid, slice, current, parity)
        elif tid == DMA_THREAD:
            if has_following:
                _submit_loads[window, fused](
                    tid, slice, following, 1 - parity, sources, pool
                )
            _ = hexagon_dm_wait()
        sync_threads(tid)
        if is_compute:
            if has_following:
                _load_histories[window](tid, slice, following, 1 - parity)
                comptime if fused:
                    _widen_tile(tid, slice, following, 1 - parity)
        elif tid == DMA_THREAD:
            _submit_stores[window](tid, slice, current, parity, output, pool)
        if not has_following:
            break
        sync_threads(tid)
        current = following
        parity = 1 - parity

    if tid == DMA_THREAD:
        _ = hexagon_dm_wait()


@inline(.never)
def kda_conv1d_body[
    num_cores: Int,
    kernel_size: Int = KERNEL_SIZE,
    tile_tokens: Int = _TILE_TOKENS,
](
    qkv: Pointer[Float32, MutUnsafeAnyOrigin],
    weight: Pointer[Float32, MutUnsafeAnyOrigin],
    pool: Pointer[Float32, MutUnsafeAnyOrigin],
    slot_idx: Pointer[UInt32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
    channels: Int,
    batch: Int,
):
    """One NSP's channel slice of every sequence; see the module docstring.

    A device body: it runs on the threads of the launch it is called from, so
    a layer kernel can call it as a stage. The token count is not an argument;
    it is `row_offsets[batch]`, read on the device. Cores come from
    `num_cores`, the threads and the VTCM budget from the target, and the
    stage allocates its VTCM from the base, so a caller must not hold VTCM
    across it.
    """
    var half_view = qkv.unsafe_bitcast[Float16]()
    _conv_stage[num_cores, kernel_size, tile_tokens, False](
        _Sources(
            qkv.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            half_view.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            half_view.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            half_view.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        ),
        weight,
        pool,
        slot_idx,
        row_offsets,
        output,
        channels,
        batch,
    )


@inline(.never)
def kda_conv1d_fused_body[
    num_cores: Int,
    kernel_size: Int = KERNEL_SIZE,
    tile_tokens: Int = _TILE_TOKENS,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    k: Pointer[Float16, MutUnsafeAnyOrigin],
    v: Pointer[Float16, MutUnsafeAnyOrigin],
    weight: Pointer[Float32, MutUnsafeAnyOrigin],
    pool: Pointer[Float32, MutUnsafeAnyOrigin],
    slot_idx: Pointer[UInt32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
    channels: Int,
    batch: Int,
):
    """`kda_conv1d_body` over the three fp16 projection outputs `q`, `k` and
    `v` (each `[tokens, channels / 3]`) in place of the fp32 concatenation,
    storing `silu(conv)`: the prefill layer's concat, cast and `silu` ops
    without their DDR round trips.

    The conv state in `pool` stays fp32 and holds the widened inputs, which
    the fp16 to fp32 conversion makes exactly. The widening runs on the
    compute threads between a tile's arrival and its use, so the DMA thread's
    prefetch of the next tile still hides behind the conv. Same caller
    contract as `kda_conv1d_body`; `channels` must be a multiple of 3.
    """
    _conv_stage[num_cores, kernel_size, tile_tokens, True](
        _Sources(
            output.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            q.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            k.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            v.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        ),
        weight,
        pool,
        slot_idx,
        row_offsets,
        output,
        channels,
        batch,
    )


def kda_conv1d_kernel[
    num_cores: Int,
    kernel_size: Int = KERNEL_SIZE,
    tile_tokens: Int = _TILE_TOKENS,
](
    qkv: Pointer[Float32, MutUnsafeAnyOrigin],
    weight: Pointer[Float32, MutUnsafeAnyOrigin],
    pool: Pointer[Float32, MutUnsafeAnyOrigin],
    slot_idx: Pointer[UInt32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
    channels: Int,
    batch: Int,
):
    """Launches `kda_conv1d_body`."""
    kda_conv1d_body[num_cores, kernel_size, tile_tokens](
        qkv,
        weight,
        pool,
        slot_idx,
        row_offsets,
        output,
        channels,
        batch,
    )


def kda_conv1d[
    num_cores: Int = DRAGONFLY_NUM_CORES
](
    qkv: Pointer[Float32, MutUnsafeAnyOrigin],
    weight: Pointer[Float32, MutUnsafeAnyOrigin],
    pool: Pointer[Float32, MutUnsafeAnyOrigin],
    slot_idx: Pointer[UInt32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
    channels: Int,
    kernel_size: Int,
    batch: Int,
    ctx: DeviceContext,
) raises:
    """Launches `kda_conv1d_kernel` over `num_cores` NSPs."""
    if kernel_size != KERNEL_SIZE:
        raise Error(
            "attention.glm53.kda.conv1d: only kernel size ",
            KERNEL_SIZE,
            " is compiled, got ",
            kernel_size,
        )
    comptime func = kda_conv1d_kernel[num_cores]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        qkv,
        weight,
        pool,
        slot_idx,
        row_offsets,
        output,
        channels,
        batch,
    )


def kda_conv1d_fused_kernel[
    num_cores: Int,
    kernel_size: Int = KERNEL_SIZE,
    tile_tokens: Int = _TILE_TOKENS,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    k: Pointer[Float16, MutUnsafeAnyOrigin],
    v: Pointer[Float16, MutUnsafeAnyOrigin],
    weight: Pointer[Float32, MutUnsafeAnyOrigin],
    pool: Pointer[Float32, MutUnsafeAnyOrigin],
    slot_idx: Pointer[UInt32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
    channels: Int,
    batch: Int,
):
    """Launches `kda_conv1d_fused_body`."""
    kda_conv1d_fused_body[num_cores, kernel_size, tile_tokens](
        q, k, v, weight, pool, slot_idx, row_offsets, output, channels, batch
    )


def kda_conv1d_fused[
    num_cores: Int = DRAGONFLY_NUM_CORES
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    k: Pointer[Float16, MutUnsafeAnyOrigin],
    v: Pointer[Float16, MutUnsafeAnyOrigin],
    weight: Pointer[Float32, MutUnsafeAnyOrigin],
    pool: Pointer[Float32, MutUnsafeAnyOrigin],
    slot_idx: Pointer[UInt32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
    channels: Int,
    batch: Int,
    ctx: DeviceContext,
) raises:
    """Launches `kda_conv1d_fused_kernel` over `num_cores` NSPs."""
    if channels % 3 != 0:
        raise Error(
            "kda_conv1d_fused: channels must be a multiple of 3, got ",
            channels,
        )
    comptime func = kda_conv1d_fused_kernel[num_cores]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        q,
        k,
        v,
        weight,
        pool,
        slot_idx,
        row_offsets,
        output,
        channels,
        batch,
    )


@extensibility.register("attention.glm53.kda.conv1d", DRAGONFLY)
struct Glm53KdaConv1d:
    """KDA's causal conv1d over a ragged batch, mutating the conv pool.

    Operands mirror `gated_delta_conv1d_fwd`: `conv_out [total_tokens,
    conv_dim]`, `qkv [total_tokens, conv_dim]`, `conv_weight [conv_dim,
    kernel]`, `conv_state [num_rows, conv_dim, kernel - 1]` (mutated at the
    named rows), `slot_idx [batch]`, `input_row_offsets [batch + 1]`.
    """

    @staticmethod
    def execute(
        conv_out: Some[Output & Tensor],
        qkv: Some[Input & Tensor],
        conv_weight: Some[Input & Tensor],
        conv_state: Some[MutableInput & Tensor],
        slot_idx: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(qkv), TileTensorable)
        comptime assert conforms_to(type_of(conv_weight), TileTensorable)
        comptime assert conforms_to(type_of(conv_state), TileTensorable)
        comptime assert conforms_to(type_of(slot_idx), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(conv_out), TileTensorable)
        comptime assert type_of(conv_out).dtype == .float32
        comptime assert type_of(qkv).dtype == .float32
        comptime assert type_of(conv_weight).dtype == .float32
        comptime assert type_of(conv_state).dtype == .float32
        comptime assert type_of(slot_idx).dtype == .uint32
        comptime assert type_of(input_row_offsets).dtype == .uint32
        comptime assert type_of(conv_out).rank == 2
        comptime assert type_of(qkv).rank == 2
        comptime assert type_of(conv_weight).rank == 2
        comptime assert type_of(conv_state).rank == 3
        comptime assert type_of(slot_idx).rank == 1
        comptime assert type_of(input_row_offsets).rank == 1
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "attention.glm53.kda.conv1d: unsupported target ",
                ctx.target.device_kind_label(),
            )
        var channels = Int(qkv.shape()[1].value())
        var kernel_size = Int(conv_weight.shape()[1].value())
        var batch = Int(slot_idx.shape()[0].value())
        if kernel_size < 2:
            raise Error(
                "attention.glm53.kda.conv1d: kernel size must be at least 2"
            )
        if (
            Int(conv_out.shape()[0].value()) != Int(qkv.shape()[0].value())
            or Int(conv_out.shape()[1].value()) != channels
        ):
            raise Error("attention.glm53.kda.conv1d: conv_out must match qkv")
        if Int(conv_weight.shape()[0].value()) != channels:
            raise Error(
                "attention.glm53.kda.conv1d: conv_weight must be [C, K]"
            )
        if (
            Int(conv_state.shape()[1].value()) != channels
            or Int(conv_state.shape()[2].value()) != kernel_size - 1
        ):
            raise Error(
                "attention.glm53.kda.conv1d: conv_state must be [rows, C, K"
                " - 1]"
            )
        if Int(input_row_offsets.shape()[0].value()) != batch + 1:
            raise Error(
                "attention.glm53.kda.conv1d: input_row_offsets must be [batch"
                " + 1]"
            )
        var qkv_ptr = (
            qkv.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var conv_weight_ptr = (
            conv_weight.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var conv_state_ptr = (
            conv_state.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var slot_idx_ptr = (
            slot_idx.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var input_row_offsets_ptr = (
            input_row_offsets.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var conv_out_ptr = (
            conv_out.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        kda_conv1d(
            qkv_ptr,
            conv_weight_ptr,
            conv_state_ptr,
            slot_idx_ptr,
            input_row_offsets_ptr,
            conv_out_ptr,
            channels,
            kernel_size,
            batch,
            ctx,
        )
