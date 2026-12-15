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
"""Gated KV compression into a paged compressed-KV cache on Dragonfly.

Target: AI100 and AI200 (all work splits come from the target). The math is
the CSA compressor's (`attention.csa.compress` and `.paged` on GPU, plus its
`attention.csa.compressed_kv_store`), with fp16 activations and records:

- Ratio 2 pools the pair `(2j, 2j + 1)` per channel as `kv_0 * w_0 + kv_1 *
  w_1`, `w = softmax(score_0, score_1)`, in fp32. Ratio 1 takes `kv` as is.
- An fp32 RMSNorm over the 512 channels (`x * rsqrt(mean(x^2) + eps) * w`)
  rounds once to fp16: the latent, written on the row closing the group
  (`(p + 1) % ratio == 0`), zero on every other row.
- The record is the latent with interleaved RoPE on channels 448..511 at the
  group's first position `g * ratio`, stored as entry `g` of the request's
  paged compressed cache.
- At ratio 2 a request whose rows start at an odd position pools its first
  row with the raw row its previous forward saved for position `p - 1` in
  the carry ring (`[blocks, 1, layers, ring_rows, 1, 1024]`, block
  `state_lut[b, 0]`, row `p % ring_rows`). A forward saves the raw row of
  each request's last position when that position is even, the only row a
  later forward reads.

Work split: the rows of each request are cut at position multiples of
`CS_BLOCK_ROWS` into blocks; cores take contiguous runs of blocks, and a
core's HVX lanes take one block each per wave (`HVX_BESIDE_HMX` lanes: 4 on
AI100, 7 on AI200). The DMA thread moves every operand through a ring of
`CS_STAGES` waves in VTCM, so each block's rows, rope rows, latents and
records each move in one transfer. Every transfer is an ordering point and
only a wave's last one returns a handle, so the DMA thread waits once a wave
and keeps one handle outstanding. The carry of a request is read and
written by the core that owns the request's first block, in that order.
"""

from std.math import ceildiv, min, max, sqrt
from std.memory import bitcast
from std.sys.intrinsics import llvm_intrinsic

import extensibility
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_std.sync import _syncht
from qaic_max.sync import sync_threads
from qaic_std.target import (
    HVX_VECTOR_SIZE,
    dma_thread_id,
    is_aic200,
    npu_core_idx,
    npu_thread_idx,
)
from qaic_std.vtcm import VTCMAllocator

from ..._device import DRAGONFLY
from ...glm53.common import split_range
from ...rope_split_store import _rope_one_head
from ...softmax.exp import exp_approx_fp32_accurate, rcp_approx_fp32
from ...utils import DRAGONFLY_NUM_CORES, DRAGONFLY_VTCM_BYTES, HVX_BESIDE_HMX
from qaic_std.dma import DMAOps

comptime CS_DIM: Int = 512
"""Latent and record width."""
comptime CS_ROPE: Int = 64
"""Trailing channels the record rotates, as interleaved pairs."""
comptime CS_ROPE_OFFSET: Int = CS_DIM - CS_ROPE
comptime CS_LANES: Int = HVX_BESIDE_HMX
"""Blocks a wave computes: one per HVX lane, 4 on AI100, 7 on AI200."""
comptime CS_DMA_THREAD: Int = dma_thread_id()
comptime CS_THREAD_MASK: Int = ((1 << CS_LANES) - 1) | (1 << CS_DMA_THREAD)
"""The launch's threads, which every barrier counts: the lanes and the DMA
thread."""
comptime CS_STAGES: Int = 2
"""Waves in VTCM: one computing while the other drains and refills."""

comptime _F16_LANES: Int = HVX_VECTOR_SIZE // 2
comptime _F32_LANES: Int = HVX_VECTOR_SIZE // 4
comptime _CHUNKS: Int = CS_DIM // _F16_LANES
comptime _ORDERED: UInt32 = 1
"""Descriptor order bit: the transfer starts after every earlier one on the
thread's queue, so a later handle covers it."""
comptime _ROW_F16: Int = CS_DIM * 2
"""Bytes of one fp16 latent or record row."""
comptime _FREQ_ROW: Int = CS_ROPE * 4
"""Bytes of one fp32 rope row: 32 `(cos, sin)` pairs."""


def _stage_bytes_per_row[ratio: Int]() -> Int:
    """VTCM one block row takes in one stage: its raw row, its latent, and
    its share of the group's rope row and record."""
    return ratio * _ROW_F16 + _ROW_F16 + (_FREQ_ROW + _ROW_F16) // ratio


def cs_block_rows[ratio: Int]() -> Int:
    """Rows of a block: the largest power of two up to 32 whose stages for
    every lane fit a quarter of the target's VTCM. A power of two up to 32
    divides a 128-entry cache page, so a block's records lie on one page."""
    var budget = DRAGONFLY_VTCM_BYTES // 4 // (CS_STAGES * CS_LANES)
    var rows = 32
    while rows > 2 and rows * _stage_bytes_per_row[ratio]() > budget:
        rows //= 2
    return rows


comptime F16Ptr = Pointer[Float16, MutUnsafeAnyOrigin]
comptime F32Ptr = Pointer[Float32, MutUnsafeAnyOrigin]
comptime U32Ptr = Pointer[UInt32, MutUnsafeAnyOrigin]
comptime U8Ptr = Pointer[UInt8, MutUnsafeAnyOrigin]


@always_inline
def _p(addr: Int) -> U8Ptr:
    return U8Ptr(unsafe_from_address=addr)


struct _Layout[ratio: Int]:
    """Byte offsets of one lane's slot in one stage, and the stage sizes."""

    comptime ROWS = cs_block_rows[Self.ratio]()
    comptime GROUPS = Self.ROWS // Self.ratio
    comptime RAW_ROW = Self.ratio * _ROW_F16
    comptime IN = 0
    comptime FREQ = Self.IN + Self.ROWS * Self.RAW_ROW
    comptime LAT = Self.FREQ + Self.GROUPS * _FREQ_ROW
    comptime REC = Self.LAT + Self.ROWS * _ROW_F16
    comptime SAVE = Self.REC + Self.GROUPS * _ROW_F16
    comptime SLOT = Self.SAVE + Self.RAW_ROW
    comptime STAGE = CS_LANES * Self.SLOT


@fieldwise_init
struct _Args(TrivialRegisterPassable):
    """The launch's operands, as addresses (DDR unless named VTCM)."""

    var latent: Int
    var raw: Int
    var offsets: Int
    """VTCM copy of `input_row_offsets`, `[batch + 1]` uint32."""
    var cache_lengths: Int
    """VTCM copy of `cache_lengths`, `[batch]` uint32."""
    var weight: Int
    """VTCM copy of the RMSNorm weight."""
    var freqs: Int
    var comp: Int
    var comp_lut: Int
    var comp_lut_stride: Int
    var comp_page: Int
    var comp_layers: Int
    var state: Int
    var state_lut: Int
    var state_lut_stride: Int
    var state_layers: Int
    var ring_rows: Int
    var layer: Int
    var batch: Int


@fieldwise_init
struct _Block(TrivialRegisterPassable):
    """One block: rows `p_first..p_last` of request `b`, in the position
    window starting at `wstart`."""

    var b: Int
    var p0: Int
    var n: Int
    var wstart: Int
    var p_first: Int
    var p_last: Int
    var t_first: Int
    var first: Bool
    """Whether this is the request's first block, which owns its carry."""


@always_inline
def _u32(addr: Int, i: Int) -> Int:
    return Int(U32Ptr(unsafe_from_address=addr).unsafe_load(i))


@always_inline
def _request_blocks[rows: Int](p0: Int, n: Int) -> Int:
    if n <= 0:
        return 0
    return (p0 + n - 1) // rows - p0 // rows + 1


@fieldwise_init
struct _Cursor[rows: Int](TrivialRegisterPassable):
    """Block `j` of request `b`, in the order requests and positions run."""

    var b: Int
    var j: Int

    @always_inline
    def advance(mut self, count: Int, a: _Args):
        var left = count
        while self.b < a.batch:
            var p0 = _u32(a.cache_lengths, self.b)
            var n = _u32(a.offsets, self.b + 1) - _u32(a.offsets, self.b)
            var blocks = _request_blocks[Self.rows](p0, n)
            if self.j + left < blocks:
                self.j += left
                return
            left -= blocks - self.j
            self.b += 1
            self.j = 0

    @always_inline
    def block(self, a: _Args) -> _Block:
        var p0 = _u32(a.cache_lengths, self.b)
        var row0 = _u32(a.offsets, self.b)
        var n = _u32(a.offsets, self.b + 1) - row0
        var wstart = (p0 // Self.rows + self.j) * Self.rows
        var p_first = max(p0, wstart)
        var p_last = min(p0 + n - 1, wstart + Self.rows - 1)
        return _Block(
            self.b,
            p0,
            n,
            wstart,
            p_first,
            p_last,
            row0 + p_first - p0,
            self.j == 0,
        )


@always_inline
def _groups[ratio: Int](blk: _Block) -> Tuple[Int, Int]:
    """The first group closing in the block and the number that close."""
    var g_first = (blk.p_first + ratio) // ratio - 1
    var g_end = (blk.p_last + 1) // ratio
    return (g_first, g_end - g_first)


@always_inline
def _saves[ratio: Int](blk: _Block) -> Bool:
    """Whether the request's last position is an open pair's first row."""
    return ratio == 2 and blk.first and (blk.p0 + blk.n - 1) % 2 == 0


@always_inline
def _state_row(a: _Args, b: Int, position: Int) -> Int:
    """DDR address of the carry ring row of request `b` at `position`."""
    var block = _u32(a.state_lut, b * a.state_lut_stride)
    var row = (block * a.state_layers + a.layer) * a.ring_rows + (
        position % a.ring_rows
    )
    return a.state + row * 2 * _ROW_F16


def _submit_inputs[
    ratio: Int
](a: _Args, blk: _Block, slot: Int, tid: UInt32, last: Bool) -> UInt32:
    """Moves a block's raw rows, its carried mate and its groups' rope rows
    into `slot`. Every transfer is ordered; with `last`, the final one
    returns the handle that covers the wave."""
    comptime L = _Layout[ratio]
    var rows = blk.p_last - blk.p_first + 1
    var mate = ratio == 2 and blk.first and blk.p0 % 2 == 1
    var g_first, groups = _groups[ratio](blk)
    var handle = DMAOps.submit_2d_region(
        tid,
        _p(a.raw + blk.t_first * L.RAW_ROW),
        _p(slot + L.IN + (blk.p_first - blk.wstart) * L.RAW_ROW),
        UInt32(rows),
        UInt32(L.RAW_ROW),
        UInt32(L.RAW_ROW),
        UInt32(L.RAW_ROW),
        last and not mate and groups == 0,
        False,
        _ORDERED,
    )
    if mate:
        handle = DMAOps.submit_linear(
            tid,
            _p(_state_row(a, blk.b, blk.p0 - 1)),
            UInt32(L.RAW_ROW),
            _p(slot + L.IN + (blk.p0 - 1 - blk.wstart) * L.RAW_ROW),
            last and groups == 0,
            _ORDERED,
        )
    if groups > 0:
        handle = DMAOps.submit_2d_region(
            tid,
            _p(a.freqs + g_first * ratio * _FREQ_ROW),
            _p(slot + L.FREQ + (g_first - blk.wstart // ratio) * _FREQ_ROW),
            UInt32(groups),
            UInt32(_FREQ_ROW),
            UInt32(_FREQ_ROW),
            UInt32(ratio * _FREQ_ROW),
            last,
            False,
            _ORDERED,
        )
    return handle


def _submit_outputs[
    ratio: Int
](
    a: _Args, blk: _Block, slot: Int, tid: UInt32, save_buf: Int, last: Bool
) -> UInt32:
    """Moves a computed block's latents and records out of `slot`, and the
    request's carry row when this block owns it. Every transfer is ordered;
    with `last`, the final one returns the handle that covers the wave."""
    comptime L = _Layout[ratio]
    var rows = blk.p_last - blk.p_first + 1
    var g_first, groups = _groups[ratio](blk)
    var p_end = blk.p0 + blk.n - 1
    var save = _saves[ratio](blk)
    # A request that runs past this block saves its last row from DDR, after
    # this block's carried mate was read (it came in with this block).
    if save and p_end > blk.p_last:
        var t_end = blk.t_first + p_end - blk.p_first
        _ = DMAOps.wait(
            DMAOps.submit_linear(
                tid,
                _p(a.raw + t_end * L.RAW_ROW),
                UInt32(L.RAW_ROW),
                _p(save_buf),
                True,
                _ORDERED,
            )
        )
        _ = DMAOps.wait(
            DMAOps.submit_linear(
                tid,
                _p(save_buf),
                UInt32(L.RAW_ROW),
                _p(_state_row(a, blk.b, p_end)),
                True,
                _ORDERED,
            )
        )
        save = False
    var handle = DMAOps.submit_2d_region(
        tid,
        _p(slot + L.LAT + (blk.p_first - blk.wstart) * _ROW_F16),
        _p(a.latent + blk.t_first * _ROW_F16),
        UInt32(rows),
        UInt32(_ROW_F16),
        UInt32(_ROW_F16),
        UInt32(_ROW_F16),
        last and groups == 0 and not save,
        False,
        _ORDERED,
    )
    if groups > 0:
        var block = _u32(
            a.comp_lut, blk.b * a.comp_lut_stride + g_first // a.comp_page
        )
        var row = (block * a.comp_layers + a.layer) * a.comp_page + (
            g_first % a.comp_page
        )
        handle = DMAOps.submit_2d_region(
            tid,
            _p(slot + L.REC + (g_first - blk.wstart // ratio) * _ROW_F16),
            _p(a.comp + row * _ROW_F16),
            UInt32(groups),
            UInt32(_ROW_F16),
            UInt32(_ROW_F16),
            UInt32(_ROW_F16),
            last and not save,
            False,
            _ORDERED,
        )
    if save:
        handle = DMAOps.submit_linear(
            tid,
            _p(slot + L.SAVE),
            UInt32(L.RAW_ROW),
            _p(_state_row(a, blk.b, p_end)),
            last,
            _ORDERED,
        )
    return handle


def _submit_wave[
    ratio: Int, inputs: Bool
](
    a: _Args,
    mut cur: _Cursor[_Layout[ratio].ROWS],
    blocks: Int,
    stage: Int,
    tid: UInt32,
    save_buf: Int,
) -> UInt32:
    """Submits one wave's transfers, `blocks` blocks from `cur` on, and
    advances `cur` past them; returns the handle covering the wave."""
    comptime L = _Layout[ratio]
    var handle = UInt32(0)
    for lane in range(blocks):
        var slot = stage + lane * L.SLOT
        var last = lane == blocks - 1
        comptime if inputs:
            handle = _submit_inputs[ratio](a, cur.block(a), slot, tid, last)
        else:
            handle = _submit_outputs[ratio](
                a, cur.block(a), slot, tid, save_buf, last
            )
        cur.advance(1, a)
    return handle


@always_inline
def _narrow(
    x: SIMD[DType.float32, _F16_LANES]
) -> SIMD[DType.float16, _F16_LANES]:
    """Rounds to fp16 to nearest even, keeping subnormals: on AI200 the
    generic cast runs in qfloat and flushes them, so it uses the IEEE
    convert, which takes even and odd lanes as two vectors."""
    comptime if is_aic200():
        var even, odd = x.deinterleave()
        return bitcast[DType.float16, _F16_LANES](
            llvm_intrinsic[
                "llvm.hexagon.V6.vcvt.hf.sf.128B",
                SIMD[DType.int32, _F32_LANES],
                has_side_effect=False,
            ](
                bitcast[DType.int32, _F32_LANES](even),
                bitcast[DType.int32, _F32_LANES](odd),
            )
        )
    else:
        return x.cast[DType.float16]()


@always_inline
def _pair_weights(
    s0: SIMD[DType.float16, _F16_LANES], s1: SIMD[DType.float16, _F16_LANES]
) -> Tuple[SIMD[DType.float32, _F16_LANES], SIMD[DType.float32, _F16_LANES]]:
    """`softmax(s0, s1)` per lane in fp32, as `1 / (1 + e)` and `e / (1 +
    e)` with `e = exp(-|s1 - s0|)`: the vector exp and reciprocal, as the
    library ones lower to a call per lane here."""
    comptime F = SIMD[DType.float32, _F16_LANES]
    comptime I = SIMD[DType.int32, _F16_LANES]
    var d = s1.cast[DType.float32]() - s0.cast[DType.float32]()
    var bits = bitcast[DType.int32, _F16_LANES](d)
    var mag = bitcast[DType.float32, _F16_LANES](bits & I(0x7FFFFFFF))
    var e = exp_approx_fp32_accurate(-mag)
    var big = rcp_approx_fp32(F(1.0) + e)
    var small = e * big
    var second_wins = bits.ge(I(0))
    return (second_wins.select(small, big), second_wins.select(big, small))


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _compress_row[
    ratio: Int
](
    raw: Int,
    weight: Int,
    scratch: Int,
    latent: Int,
    record: Int,
    freq: Int,
    epsilon: Float32,
):
    """One group: pools the raw rows at `raw` (the mate, then the closing
    row, `ratio * 1024` bytes each), normalizes into the fp16 `latent`, and
    writes the rotated `record`. All addresses are VTCM; `scratch` holds the
    512 fp32 pooled channels."""
    comptime F = SIMD[DType.float32, _F16_LANES]
    comptime RAW = ratio * CS_DIM
    var src = F16Ptr(unsafe_from_address=raw)
    var pooled = F32Ptr(unsafe_from_address=scratch)
    var sq = F(0)
    for c in range(_CHUNKS):
        var off = c * _F16_LANES
        var x: F
        comptime if ratio == 2:
            var k0 = src.unsafe_load[width=_F16_LANES, alignment=128](off)
            var s0 = src.unsafe_load[width=_F16_LANES, alignment=128](
                CS_DIM + off
            )
            var k1 = src.unsafe_load[width=_F16_LANES, alignment=128](RAW + off)
            var s1 = src.unsafe_load[width=_F16_LANES, alignment=128](
                RAW + CS_DIM + off
            )
            var w0, w1 = _pair_weights(s0, s1)
            x = k0.cast[DType.float32]() * w0 + k1.cast[DType.float32]() * w1
        else:
            x = src.unsafe_load[width=_F16_LANES, alignment=128](off).cast[
                DType.float32
            ]()
        sq += x * x
        pooled.unsafe_store[alignment=128](off, x)
    var inv = Float32(1.0) / sqrt(sq.reduce_add() / Float32(CS_DIM) + epsilon)
    var w = F16Ptr(unsafe_from_address=weight)
    var lat = F16Ptr(unsafe_from_address=latent)
    var rec = F16Ptr(unsafe_from_address=record)
    for c in range(_CHUNKS):
        var off = c * _F16_LANES
        var y = _narrow(
            pooled.unsafe_load[width=_F16_LANES, alignment=128](off)
            * F(inv)
            * w.unsafe_load[width=_F16_LANES, alignment=128](off).cast[
                DType.float32
            ]()
        )
        lat.unsafe_store[alignment=128](off, y)
        rec.unsafe_store[alignment=128](off, y)
    _rope_one_head[interleaved=True, W=_F16_LANES](
        lat,
        CS_ROPE_OFFSET,
        rec,
        CS_ROPE_OFFSET,
        F32Ptr(unsafe_from_address=freq),
        0,
        CS_ROPE,
        CS_ROPE,
    )


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _zero_row(addr: Int):
    # The zero comes from the vector unit: stores of a constant zero become
    # a libc `memset` call, whose behavior on VTCM is not known.
    var zero = bitcast[DType.float16, _F16_LANES](
        llvm_intrinsic[
            "llvm.hexagon.V6.vd0.128B",
            SIMD[DType.int32, _F32_LANES],
            has_side_effect=False,
        ]()
    )
    var dst = F16Ptr(unsafe_from_address=addr)
    for c in range(_CHUNKS):
        dst.unsafe_store[alignment=128](c * _F16_LANES, zero)


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _copy_raw_row[ratio: Int](src: Int, dst: Int):
    var s = F16Ptr(unsafe_from_address=src)
    var d = F16Ptr(unsafe_from_address=dst)
    for c in range(ratio * _CHUNKS):
        d.unsafe_store[alignment=128](
            c * _F16_LANES,
            s.unsafe_load[width=_F16_LANES, alignment=128](c * _F16_LANES),
        )


def _compute_block[
    ratio: Int
](a: _Args, blk: _Block, slot: Int, scratch: Int, epsilon: Float32):
    """A lane's block: every closing row's latent and record, zero latents
    on the other rows, and the request's carry row when the block holds it.
    """
    comptime L = _Layout[ratio]
    for p in range(blk.p_first, blk.p_last + 1):
        var q = p - blk.wstart
        var lat = slot + L.LAT + q * _ROW_F16
        if (p + 1) % ratio != 0:
            _zero_row(lat)
            continue
        var gi = p // ratio - blk.wstart // ratio
        _compress_row[ratio](
            slot + L.IN + (q - (ratio - 1)) * L.RAW_ROW,
            a.weight,
            scratch,
            lat,
            slot + L.REC + gi * _ROW_F16,
            slot + L.FREQ + gi * _FREQ_ROW,
            epsilon,
        )
    if _saves[ratio](blk):
        var p_end = blk.p0 + blk.n - 1
        if p_end <= blk.p_last:
            _copy_raw_row[ratio](
                slot + L.IN + (p_end - blk.wstart) * L.RAW_ROW, slot + L.SAVE
            )
    # The vector stores land before the DMA thread reads them.
    _syncht()


def compress_store_kernel[
    ratio: Int,
](
    latent: F16Ptr,
    raw: F16Ptr,
    input_row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    weight: F16Ptr,
    freqs: F32Ptr,
    comp: F16Ptr,
    comp_lut: U32Ptr,
    comp_lut_stride: Int,
    comp_page: Int,
    comp_layers: Int,
    state: F16Ptr,
    state_lut: U32Ptr,
    state_lut_stride: Int,
    state_layers: Int,
    ring_rows: Int,
    layer: Int,
    batch: Int,
    epsilon: Float32,
    num_cores: Int,
):
    """The compressor launch; see the module docstring."""
    comptime L = _Layout[ratio]
    var tid = Int(npu_thread_idx())
    var core = Int(npu_core_idx())
    if (CS_THREAD_MASK >> tid) & 1 == 0 or core >= num_cores:
        return
    var dma = tid == CS_DMA_THREAD
    var utid = UInt32(tid)

    var vtcm = VTCMAllocator()
    var offsets_v = Int(vtcm.alloc((batch + 1) * 4))
    var lengths_v = Int(vtcm.alloc(batch * 4))
    var weight_v = Int(vtcm.alloc(_ROW_F16))
    var save_buf = Int(vtcm.alloc(L.RAW_ROW))
    var scratch = Int(vtcm.alloc(CS_LANES * CS_DIM * 4))
    var ring = Int(vtcm.alloc(CS_STAGES * L.STAGE))

    if dma:
        _ = DMAOps.submit_linear(
            utid,
            _p(Int(input_row_offsets)),
            UInt32((batch + 1) * 4),
            _p(offsets_v),
            False,
            _ORDERED,
        )
        _ = DMAOps.submit_linear(
            utid,
            _p(Int(cache_lengths)),
            UInt32(batch * 4),
            _p(lengths_v),
            False,
            _ORDERED,
        )
        _ = DMAOps.wait(
            DMAOps.submit_linear(
                utid,
                _p(Int(weight)),
                UInt32(_ROW_F16),
                _p(weight_v),
                True,
                _ORDERED,
            )
        )
    sync_threads[CS_THREAD_MASK](utid)

    var a = _Args(
        Int(latent),
        Int(raw),
        offsets_v,
        lengths_v,
        weight_v,
        Int(freqs),
        Int(comp),
        Int(comp_lut),
        comp_lut_stride,
        comp_page,
        comp_layers,
        Int(state),
        Int(state_lut),
        state_lut_stride,
        state_layers,
        ring_rows,
        layer,
        batch,
    )
    var total = 0
    for b in range(batch):
        total += _request_blocks[L.ROWS](
            _u32(lengths_v, b), _u32(offsets_v, b + 1) - _u32(offsets_v, b)
        )
    var begin, end = split_range(core, total, num_cores)
    var count = end - begin
    var waves = ceildiv(count, CS_LANES)

    var start = _Cursor[L.ROWS](0, 0)
    start.advance(begin, a)

    var in_cur = start
    var out_cur = start
    var cur = start
    var h_in = UInt32(0)
    if dma:
        if waves > 0:
            h_in = _submit_wave[ratio, True](
                a, in_cur, min(CS_LANES, count), ring, utid, save_buf
            )
    else:
        cur.advance(tid, a)
    var lane_scratch = scratch + tid * CS_DIM * 4
    # One barrier call site for both roles: each call site of a barrier owns
    # its own counter, so threads meet only at the same site.
    for w in range(waves + 1):
        if dma and w < waves:
            _ = DMAOps.wait(h_in)
        sync_threads[CS_THREAD_MASK](utid)
        if dma:
            # The lanes compute wave `w` meanwhile. Wave `w - 1` drains from
            # the other stage, which then takes wave `w + 1`.
            if w >= 1:
                _ = DMAOps.wait(
                    _submit_wave[ratio, False](
                        a,
                        out_cur,
                        min(CS_LANES, count - (w - 1) * CS_LANES),
                        ring + ((w - 1) % CS_STAGES) * L.STAGE,
                        utid,
                        save_buf,
                    )
                )
            if w + 1 < waves:
                h_in = _submit_wave[ratio, True](
                    a,
                    in_cur,
                    min(CS_LANES, count - (w + 1) * CS_LANES),
                    ring + ((w + 1) % CS_STAGES) * L.STAGE,
                    utid,
                    save_buf,
                )
        else:
            if w < waves and tid < count - w * CS_LANES:
                _compute_block[ratio](
                    a,
                    cur.block(a),
                    ring + (w % CS_STAGES) * L.STAGE + tid * L.SLOT,
                    lane_scratch,
                    epsilon,
                )
            cur.advance(CS_LANES, a)


def compress_store[
    ratio: Int
](
    ctx: DeviceContext,
    latent: F16Ptr,
    raw: F16Ptr,
    input_row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    weight: F16Ptr,
    freqs: F32Ptr,
    comp: F16Ptr,
    comp_lut: U32Ptr,
    comp_lut_stride: Int,
    comp_page: Int,
    comp_layers: Int,
    state: F16Ptr,
    state_lut: U32Ptr,
    state_lut_stride: Int,
    state_layers: Int,
    ring_rows: Int,
    layer: Int,
    batch: Int,
    epsilon: Float32,
    num_cores: Int = DRAGONFLY_NUM_CORES,
) raises:
    """Launches the compressor over `batch` requests.

    `comp` is the compressed cache, `[blocks, 1, comp_layers, comp_page, 1,
    512]` fp16; `state` the ratio-2 carry ring, `[blocks, 1, state_layers,
    ring_rows, 1, 1024]` fp16 (unread at ratio 1). Lookup-table strides are
    in entries.
    """
    comptime assert ratio == 1 or ratio == 2, "compression ratio 1 or 2"
    if batch == 0:
        return
    if comp_page % (cs_block_rows[ratio]() // ratio) != 0:
        raise Error("compress_store: cache page must hold whole blocks")
    if ratio == 2 and (ring_rows < 2 or ring_rows % 2 != 0):
        raise Error("compress_store: the carry ring needs an even row count")
    var f = ctx.compile_function[compress_store_kernel[ratio]]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=num_cores, core_thread_mask=UInt32(CS_THREAD_MASK)
        ),
        f,
        latent,
        raw,
        input_row_offsets,
        cache_lengths,
        weight,
        freqs,
        comp,
        comp_lut,
        comp_lut_stride,
        comp_page,
        comp_layers,
        state,
        state_lut,
        state_lut_stride,
        state_layers,
        ring_rows,
        layer,
        batch,
        epsilon,
        num_cores,
    )


@always_inline
def _dim[axis: Int](t: Some[Tensor]) -> Int:
    return Int(t.shape()[axis].value())


def _check[
    ratio: Int
](
    latent: Some[Tensor],
    raw: Some[Tensor],
    input_row_offsets: Some[Tensor],
    cache_lengths: Some[Tensor],
    weight: Some[Tensor],
    freqs: Some[Tensor],
    comp_blocks: Some[Tensor],
    comp_lut: Some[Tensor],
    layer_idx: UInt32,
) raises:
    """Raises unless the operands every compressor op takes fit together."""
    comptime name = "attention.csa.compress_store"
    var tokens = _dim[0](raw)
    var batch = _dim[0](cache_lengths)
    if (
        _dim[1](raw) != ratio * CS_DIM
        or _dim[0](latent) != tokens
        or _dim[1](latent) != CS_DIM
        or _dim[0](weight) != CS_DIM
        or _dim[1](freqs) != CS_ROPE
        or _dim[0](input_row_offsets) != batch + 1
    ):
        raise Error(
            name,
            ": expects raw [T, 512 * ratio], latent [T, 512], weight [512],",
            " freqs [positions, 64] and offsets [batch + 1]",
        )
    if (
        _dim[1](comp_blocks) != 1
        or _dim[4](comp_blocks) != 1
        or _dim[5](comp_blocks) != CS_DIM
        or _dim[0](comp_lut) < batch
        or Int(layer_idx) >= _dim[2](comp_blocks)
    ):
        raise Error(
            name,
            ": compressed cache must be [blocks, 1, layers, page, 1, 512]",
            " with layer_idx below layers",
        )


@extensibility.register("attention.csa.compress_store", DRAGONFLY)
struct CsaCompressStore:
    """Ratio 1: normalizes each row's KV into its latent and stores the
    rotated record as compressed entry `p`.

    Output `latent [T, 512]` fp16. Values: `raw [T, 512]` fp16,
    `input_row_offsets [B + 1]` and `cache_lengths [B]` uint32, `norm_weight
    [512]` fp16, `rope_table [positions, 64]` fp32 (`(cos, sin)` pairs),
    `comp_blocks [blocks, 1, layers, page, 1, 512]` fp16 (written), `comp_lut
    [B, pages]` uint32, then `layer_idx`. Parameter `epsilon`."""

    @staticmethod
    def execute[
        epsilon: Float32
    ](
        latent: Some[Output & Tensor],
        raw: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        norm_weight: Some[Input & Tensor],
        rope_table: Some[Input & Tensor],
        comp_blocks: Some[MutableInput & Tensor],
        comp_lut: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(latent), TileTensorable)
        comptime assert conforms_to(type_of(raw), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(norm_weight), TileTensorable)
        comptime assert conforms_to(type_of(rope_table), TileTensorable)
        comptime assert conforms_to(type_of(comp_blocks), TileTensorable)
        comptime assert conforms_to(type_of(comp_lut), TileTensorable)
        comptime assert type_of(comp_blocks).rank == 6
        comptime assert type_of(comp_lut).rank == 2
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "attention.csa.compress_store: unsupported target ",
                ctx.target.device_kind_label(),
            )
        if _dim[0](raw) == 0 or _dim[0](cache_lengths) == 0:
            return
        _check[1](
            latent,
            raw,
            input_row_offsets,
            cache_lengths,
            norm_weight,
            rope_table,
            comp_blocks,
            comp_lut,
            layer_idx,
        )
        var comp = comp_blocks.to_tile_tensor[DType.float16]()
        var lut = comp_lut.to_tile_tensor[DType.uint32]()
        # Ratio 1 reads no carry ring.
        compress_store[1](
            ctx,
            latent.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            raw.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            input_row_offsets.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            cache_lengths.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            norm_weight.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            rope_table.to_tile_tensor[DType.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            comp.as_unsafe_any_origin().unsafe_ptr(),
            lut.as_unsafe_any_origin().unsafe_ptr().unsafe_mut_cast[True](),
            _dim[1](comp_lut),
            _dim[3](comp_blocks),
            _dim[2](comp_blocks),
            comp.as_unsafe_any_origin().unsafe_ptr(),
            lut.as_unsafe_any_origin().unsafe_ptr().unsafe_mut_cast[True](),
            _dim[1](comp_lut),
            _dim[2](comp_blocks),
            2,
            Int(layer_idx),
            _dim[0](cache_lengths),
            epsilon,
        )


@extensibility.register("attention.csa.compress_store.carry", DRAGONFLY)
struct CsaCompressStoreCarry:
    """Ratio 2: pools each closed pair with the gated softmax, normalizes it
    into its latent and stores the rotated record as compressed entry `p //
    2`, carrying an open pair across forwards in the ring.

    Output `latent [T, 512]` fp16 (zero on rows closing no pair). Values:
    `raw [T, 1024]` fp16 (`kv` then `score`), `input_row_offsets`,
    `cache_lengths`, `norm_weight`, `rope_table`, `comp_blocks`, `comp_lut`
    as `attention.csa.compress_store`, then `state_blocks [blocks, 1, layers,
    rows, 1, 1024]` fp16 (written) and `state_lut [B, pages]` uint32 (column
    0 is the request's ring block), then `layer_idx` (both caches).
    Parameter `epsilon`."""

    @staticmethod
    def execute[
        epsilon: Float32
    ](
        latent: Some[Output & Tensor],
        raw: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        norm_weight: Some[Input & Tensor],
        rope_table: Some[Input & Tensor],
        comp_blocks: Some[MutableInput & Tensor],
        comp_lut: Some[Input & Tensor],
        state_blocks: Some[MutableInput & Tensor],
        state_lut: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(latent), TileTensorable)
        comptime assert conforms_to(type_of(raw), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(norm_weight), TileTensorable)
        comptime assert conforms_to(type_of(rope_table), TileTensorable)
        comptime assert conforms_to(type_of(comp_blocks), TileTensorable)
        comptime assert conforms_to(type_of(comp_lut), TileTensorable)
        comptime assert conforms_to(type_of(state_blocks), TileTensorable)
        comptime assert conforms_to(type_of(state_lut), TileTensorable)
        comptime assert type_of(comp_blocks).rank == 6
        comptime assert type_of(comp_lut).rank == 2
        comptime assert type_of(state_blocks).rank == 6
        comptime assert type_of(state_lut).rank == 2
        comptime name = "attention.csa.compress_store.carry"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        var batch = _dim[0](cache_lengths)
        if _dim[0](raw) == 0 or batch == 0:
            return
        _check[2](
            latent,
            raw,
            input_row_offsets,
            cache_lengths,
            norm_weight,
            rope_table,
            comp_blocks,
            comp_lut,
            layer_idx,
        )
        if (
            _dim[1](state_blocks) != 1
            or _dim[4](state_blocks) != 1
            or _dim[5](state_blocks) != 2 * CS_DIM
            or Int(layer_idx) >= _dim[2](state_blocks)
            or _dim[0](state_lut) < batch
        ):
            raise Error(
                name,
                ": carry ring must be [blocks, 1, layers, rows, 1, 1024]",
                " with layer_idx below layers",
            )
        compress_store[2](
            ctx,
            latent.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            raw.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            input_row_offsets.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            cache_lengths.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            norm_weight.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            rope_table.to_tile_tensor[DType.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            comp_blocks.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            comp_lut.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            _dim[1](comp_lut),
            _dim[3](comp_blocks),
            _dim[2](comp_blocks),
            state_blocks.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            state_lut.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            _dim[1](state_lut),
            _dim[2](state_blocks),
            _dim[3](state_blocks),
            Int(layer_idx),
            batch,
            epsilon,
        )
