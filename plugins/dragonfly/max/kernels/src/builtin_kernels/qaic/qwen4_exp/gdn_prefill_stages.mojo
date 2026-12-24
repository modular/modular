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
"""Two prefill stage bodies of the qwen4_exp GDN layer (T6 stage 1)."""

from std.math import align_up, ceildiv
from std.os import abort

from qaic_max.sync import sync_hvx_threads
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator

from ..glm53.common import NUM_COMPUTE_THREADS, split_range
from ..glm53.kda_decode_core import _gated_rms_norm
from ..glm53.mhc import _widen_f16
from ..state_space.decode_core import _gates_lanes
from ..state_space.hvx import F32_LANES
from qaic_max.dma import DMAOps, UINT16_MAX_U32
from .hc_site import _hc_silu_stage

comptime F16Ptr = Pointer[Float16, MutUnsafeAnyOrigin]
comptime F32Ptr = Pointer[Float32, MutUnsafeAnyOrigin]

comptime _GATE_BLOCK_ROWS: Int = 64
"""Tokens a gates-stage worker stages per transfer: `_GATE_BLOCK_ROWS * nv`
fp16 values is a small, DMA-friendly block (`nv` is 6 for Qwen3.8)."""

comptime _NORM_HALF_LANES: Int = 64
"""The fp16 lanes one `_widen_f16` call widens (`glm53/kda_decode_core.mojo`'s
`_HALF_LANES`)."""


@always_inline
def _vtcm(nbytes: Int) -> Int:
    return align_up(nbytes, HVX_VECTOR_SIZE)


# ===----------------------------------------------------------------------=== #
# Gates: conv silu, decay, beta.
# ===----------------------------------------------------------------------=== #


@__llvm_metadata(`llvm.hexagon_hvx`)
def _gates_block(
    a_in: ImmPointer[Float16, _],
    b_in: ImmPointer[Float16, _],
    d_out: MutPointer[Float16, _],
    g_out: MutPointer[Float16, _],
    count: Int,
    bias: ImmPointer[Float32, _],
    alog: ImmPointer[Float32, _],
    nv: Int,
):
    """Writes decay and beta for the first `count` flat `[token, head]` slots,
    one fp16 vector at a time. The last vector also runs on the unwritten
    lanes past `count` in the block buffers; those are never stored to DDR."""
    comptime assert (
        2 * F32_LANES == _NORM_HALF_LANES
    ), "one fp16 vector widens to two fp32 vectors"
    for s in range(0, count, _NORM_HALF_LANES):
        var at = (s % nv) * _NORM_HALF_LANES
        var av = _widen_f16(
            a_in.unsafe_load[width=_NORM_HALF_LANES, alignment=HVX_VECTOR_SIZE](
                s
            )
        )
        var bv = _widen_f16(
            b_in.unsafe_load[width=_NORM_HALF_LANES, alignment=HVX_VECTOR_SIZE](
                s
            )
        )
        var bias_v = bias.unsafe_load[
            width=_NORM_HALF_LANES, alignment=HVX_VECTOR_SIZE
        ](at)
        var alog_v = alog.unsafe_load[
            width=_NORM_HALF_LANES, alignment=HVX_VECTOR_SIZE
        ](at)
        var lo = _gates_lanes(
            av.slice[F32_LANES](),
            bias_v.slice[F32_LANES](),
            alog_v.slice[F32_LANES](),
            bv.slice[F32_LANES](),
        )
        var hi = _gates_lanes(
            av.slice[F32_LANES, offset=F32_LANES](),
            bias_v.slice[F32_LANES, offset=F32_LANES](),
            alog_v.slice[F32_LANES, offset=F32_LANES](),
            bv.slice[F32_LANES, offset=F32_LANES](),
        )
        d_out.unsafe_store[alignment=HVX_VECTOR_SIZE](
            s, lo[0].join(hi[0]).cast[DType.float16]()
        )
        g_out.unsafe_store[alignment=HVX_VECTOR_SIZE](
            s, lo[1].join(hi[1]).cast[DType.float16]()
        )


@inline(.never)
def _gdn_prefill_gates_stage[
    num_cores: Int
](
    conv_out: F16Ptr,
    decay: F16Ptr,
    beta: F16Ptr,
    a: F16Ptr,
    b: F16Ptr,
    dt_bias: F16Ptr,
    a_log: F16Ptr,
    rows: Int,
    conv_dim: Int,
    nv: Int,
    pipe: Bool = False,
):
    """`conv_out[t] = silu(conv_out[t])` over the whole `[rows, conv_dim]` conv
    output (`conv_dim` a multiple of 64), then, per token and value head,
    `decay[t, h]` and `beta[t, h]` from `a`, `b`."""
    _hc_silu_stage[num_cores](conv_out, rows * conv_dim, Float16(1.0), pipe)

    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var cores = min(num_cores, Int(npu_num_cores()))
    var workers = cores * NUM_COMPUTE_THREADS
    if _GATE_BLOCK_ROWS * nv * 2 > Int(UINT16_MAX_U32):
        abort("gdn gates: a block exceeds a DMA descriptor")

    var vtcm = VTCMAllocator()
    # `nv` patterns of one fp16 vector's lanes: the per-head constants for
    # a run of lanes whose first slot `s` has head `s % nv`.
    var bias_v = vtcm.alloc(_vtcm(nv * _NORM_HALF_LANES * 4)).unsafe_bitcast[
        Float32
    ]()
    var alog_v = vtcm.alloc(_vtcm(nv * _NORM_HALF_LANES * 4)).unsafe_bitcast[
        Float32
    ]()
    var blk_bytes = _vtcm(_GATE_BLOCK_ROWS * nv * 2)
    # `nbuf` sets of the four block buffers (a, b, decay, beta).
    var nbuf = 2 if pipe else 1
    var set_bytes = 4 * blk_bytes
    var per_thread = nbuf * set_bytes
    var mine = vtcm.alloc(NUM_COMPUTE_THREADS * per_thread).unsafe_offset(
        tid * per_thread
    )
    var a_v = mine.unsafe_bitcast[Float16]()
    var b_v = mine.unsafe_offset(blk_bytes).unsafe_bitcast[Float16]()
    var d_v = mine.unsafe_offset(2 * blk_bytes).unsafe_bitcast[Float16]()
    var g_v = mine.unsafe_offset(3 * blk_bytes).unsafe_bitcast[Float16]()

    if tid == 0:
        for p in range(nv):
            for e in range(_NORM_HALF_LANES):
                bias_v.unsafe_offset(p * _NORM_HALF_LANES + e)[] = Float32(
                    dt_bias.unsafe_offset((p + e) % nv)[]
                )
                alog_v.unsafe_offset(p * _NORM_HALF_LANES + e)[] = Float32(
                    a_log.unsafe_offset((p + e) % nv)[]
                )
    sync_hvx_threads(UInt32(tid))

    var first = Int(npu_core_idx()) + cores * tid
    var nblocks = ceildiv(rows, _GATE_BLOCK_ROWS)
    var blk = first
    if pipe:
        if blk >= nblocks:
            return
        var par = 0
        # The first block's loads go out before anything else.
        var nr_cur = min(_GATE_BLOCK_ROWS, rows - blk * _GATE_BLOCK_ROWS)
        var h_a = DMAOps.submit_linear(
            UInt32(tid),
            a.unsafe_offset(blk * _GATE_BLOCK_ROWS * nv).unsafe_bitcast[
                UInt8
            ](),
            UInt32(nr_cur * nv * 2),
            a_v.unsafe_bitcast[UInt8](),
            True,
            0,
        )
        var h_b = DMAOps.submit_linear(
            UInt32(tid),
            b.unsafe_offset(blk * _GATE_BLOCK_ROWS * nv).unsafe_bitcast[
                UInt8
            ](),
            UInt32(nr_cur * nv * 2),
            b_v.unsafe_bitcast[UInt8](),
            True,
            0,
        )
        var st0 = False
        var st1 = False
        var h_d0: UInt32 = 0
        var h_g0: UInt32 = 0
        var h_d1: UInt32 = 0
        var h_g1: UInt32 = 0
        while blk < nblocks:
            var r0 = blk * _GATE_BLOCK_ROWS
            var blk_next = blk + workers
            var h_a2: UInt32 = 0
            var h_b2: UInt32 = 0
            var nr_next = 0
            if blk_next < nblocks:
                var rn = blk_next * _GATE_BLOCK_ROWS
                nr_next = min(_GATE_BLOCK_ROWS, rows - rn)
                # The other set held the previous block: its stores first.
                if par == 0 and st1:
                    _ = DMAOps.wait(h_d1)
                    _ = DMAOps.wait(h_g1)
                    st1 = False
                elif par == 1 and st0:
                    _ = DMAOps.wait(h_d0)
                    _ = DMAOps.wait(h_g0)
                    st0 = False
                var nset = a_v.unsafe_offset((1 - par) * set_bytes // 2)
                h_a2 = DMAOps.submit_linear(
                    UInt32(tid),
                    a.unsafe_offset(rn * nv).unsafe_bitcast[UInt8](),
                    UInt32(nr_next * nv * 2),
                    nset.unsafe_bitcast[UInt8](),
                    True,
                    0,
                )
                h_b2 = DMAOps.submit_linear(
                    UInt32(tid),
                    b.unsafe_offset(rn * nv).unsafe_bitcast[UInt8](),
                    UInt32(nr_next * nv * 2),
                    nset.unsafe_offset(blk_bytes // 2).unsafe_bitcast[UInt8](),
                    True,
                    0,
                )
            _ = DMAOps.wait(h_a)
            _ = DMAOps.wait(h_b)
            var cur = a_v.unsafe_offset(par * set_bytes // 2)
            var ca = cur
            var cb = cur.unsafe_offset(blk_bytes // 2)
            var cd = cur.unsafe_offset(2 * blk_bytes // 2)
            var cg = cur.unsafe_offset(3 * blk_bytes // 2)
            _gates_block(ca, cb, cd, cg, nr_cur * nv, bias_v, alog_v, nv)
            var h_d = DMAOps.submit_linear(
                UInt32(tid),
                cd.unsafe_bitcast[UInt8](),
                UInt32(nr_cur * nv * 2),
                decay.unsafe_offset(r0 * nv).unsafe_bitcast[UInt8](),
                True,
                0,
            )
            var h_g = DMAOps.submit_linear(
                UInt32(tid),
                cg.unsafe_bitcast[UInt8](),
                UInt32(nr_cur * nv * 2),
                beta.unsafe_offset(r0 * nv).unsafe_bitcast[UInt8](),
                True,
                0,
            )
            if par == 0:
                h_d0 = h_d
                h_g0 = h_g
                st0 = True
            else:
                h_d1 = h_d
                h_g1 = h_g
                st1 = True
            h_a = h_a2
            h_b = h_b2
            nr_cur = nr_next
            par = 1 - par
            blk = blk_next
        if st0:
            _ = DMAOps.wait(h_d0)
            _ = DMAOps.wait(h_g0)
        if st1:
            _ = DMAOps.wait(h_d1)
            _ = DMAOps.wait(h_g1)
        return
    while blk < nblocks:
        var r0 = blk * _GATE_BLOCK_ROWS
        var nr = min(_GATE_BLOCK_ROWS, rows - r0)
        var h_a = DMAOps.submit_linear(
            UInt32(tid),
            a.unsafe_offset(r0 * nv).unsafe_bitcast[UInt8](),
            UInt32(nr * nv * 2),
            a_v.unsafe_bitcast[UInt8](),
            True,
            0,
        )
        var h_b = DMAOps.submit_linear(
            UInt32(tid),
            b.unsafe_offset(r0 * nv).unsafe_bitcast[UInt8](),
            UInt32(nr * nv * 2),
            b_v.unsafe_bitcast[UInt8](),
            True,
            0,
        )
        _ = DMAOps.wait(h_a)
        _ = DMAOps.wait(h_b)
        _gates_block(a_v, b_v, d_v, g_v, nr * nv, bias_v, alog_v, nv)
        var h_d = DMAOps.submit_linear(
            UInt32(tid),
            d_v.unsafe_bitcast[UInt8](),
            UInt32(nr * nv * 2),
            decay.unsafe_offset(r0 * nv).unsafe_bitcast[UInt8](),
            True,
            0,
        )
        var h_g = DMAOps.submit_linear(
            UInt32(tid),
            g_v.unsafe_bitcast[UInt8](),
            UInt32(nr * nv * 2),
            beta.unsafe_offset(r0 * nv).unsafe_bitcast[UInt8](),
            True,
            0,
        )
        _ = DMAOps.wait(h_d)
        _ = DMAOps.wait(h_g)
        blk += workers


# ===----------------------------------------------------------------------=== #
# Gated norm: rms(y per head) * norm.weight * sigmoid(z).
# ===----------------------------------------------------------------------=== #


comptime _NORM_BLOCK_ROWS: Int = 8
"""Tokens one `gdn_gated_norm_body` worker moves per transfer: `values` and
`gate` rows of a token are contiguous, so a block is one copy each way."""


@inline(.never)
def gdn_gated_norm_body[
    num_cores: Int
](
    values: F16Ptr,
    gate: F16Ptr,
    weight: F16Ptr,
    output: F16Ptr,
    tokens: Int,
    num_heads: Int,
    head_dim: Int,
    epsilon: Float32,
):
    """`output[t, h] = gated_rms_norm(values[t, h])` for every (token, value
    head) unit, `values`, `gate` ( = `z`) and `output` all `[tokens,
    num_heads * head_dim]`, `weight` ( = `norm.weight`) `[head_dim]`."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var cores = min(num_cores, Int(npu_num_cores()))
    var width = num_heads * head_dim
    # One descriptor moves at most `UINT16_MAX_U32` bytes: size blocks from it.
    var block_rows = min(_NORM_BLOCK_ROWS, Int(UINT16_MAX_U32) // (width * 2))
    if block_rows < 1:
        abort("gdn gated norm: one token row exceeds a DMA descriptor")

    var vtcm = VTCMAllocator()
    var weight_v = vtcm.alloc(_vtcm(head_dim * 4)).unsafe_bitcast[Float32]()
    # `weight` is tiny (<= 128 fp16 values): one plain transfer, widened in
    # VTCM once this core has it.
    if tid == 0:
        var h_w = DMAOps.submit_linear(
            UInt32(0),
            weight.unsafe_bitcast[UInt8](),
            UInt32(head_dim * 2),
            weight_v.unsafe_bitcast[UInt8](),
            True,
            0,
        )
        _ = DMAOps.wait(h_w)
    sync_hvx_threads(UInt32(tid))
    if tid == 0:
        var w16 = weight_v.unsafe_bitcast[Float16]()
        for c in range(head_dim - _NORM_HALF_LANES, -1, -_NORM_HALF_LANES):
            var wide = _widen_f16(
                w16.unsafe_load[
                    width=_NORM_HALF_LANES, alignment=HVX_VECTOR_SIZE
                ](c)
            )
            weight_v.unsafe_store[
                width=_NORM_HALF_LANES, alignment=HVX_VECTOR_SIZE
            ](c, wide)
    sync_hvx_threads(UInt32(tid))

    var block_bytes = _vtcm(block_rows * width * 2)
    var row_f32 = _vtcm(head_dim * 4)
    var per_thread = 5 * block_bytes + row_f32
    var mine = vtcm.alloc(NUM_COMPUTE_THREADS * per_thread).unsafe_offset(
        tid * per_thread
    )
    # Three value (also output) buffers, then two gate buffers: a store gets
    # two iterations before its value buffer is reloaded.
    var v32 = mine.unsafe_offset(5 * block_bytes).unsafe_bitcast[Float32]()

    var run = split_range(
        Int(npu_core_idx()) + cores * tid, tokens, cores * NUM_COMPUTE_THREADS
    )
    var at = run[0]
    var end = run[1]
    if at >= end:
        return

    var vi = 0
    var gi = 0
    var n_cur = min(block_rows, end - at)
    _ = DMAOps.submit_linear(
        UInt32(tid),
        values.unsafe_offset(at * width).unsafe_bitcast[UInt8](),
        UInt32(n_cur * width * 2),
        mine.unsafe_bitcast[UInt8](),
        False,
        UInt32(0),
    )
    var h_load = DMAOps.submit_linear(
        UInt32(tid),
        gate.unsafe_offset(at * width).unsafe_bitcast[UInt8](),
        UInt32(n_cur * width * 2),
        mine.unsafe_offset(3 * block_bytes).unsafe_bitcast[UInt8](),
        True,
        UInt32(1),
    )
    var store_pending = Array[Bool, 3](fill=False)
    var h_store = Array[UInt32, 3](fill=UInt32(0))
    while at < end:
        var at_next = at + n_cur
        var n_next = 0
        var h_next: UInt32 = 0
        var vn = (vi + 1) % 3
        var gn = 1 - gi
        if at_next < end:
            n_next = min(block_rows, end - at_next)
            # Its value buffer held block i-2: that store is long done.
            if store_pending[vn]:
                _ = DMAOps.wait(h_store[vn])
                store_pending[vn] = False
            _ = DMAOps.submit_linear(
                UInt32(tid),
                values.unsafe_offset(at_next * width).unsafe_bitcast[UInt8](),
                UInt32(n_next * width * 2),
                mine.unsafe_offset(vn * block_bytes).unsafe_bitcast[UInt8](),
                False,
                UInt32(0),
            )
            h_next = DMAOps.submit_linear(
                UInt32(tid),
                gate.unsafe_offset(at_next * width).unsafe_bitcast[UInt8](),
                UInt32(n_next * width * 2),
                mine.unsafe_offset((3 + gn) * block_bytes).unsafe_bitcast[
                    UInt8
                ](),
                True,
                UInt32(1),
            )
        _ = DMAOps.wait(h_load)
        var vb = mine.unsafe_offset(vi * block_bytes).unsafe_bitcast[Float16]()
        var gb = mine.unsafe_offset((3 + gi) * block_bytes).unsafe_bitcast[
            Float16
        ]()
        for k in range(n_cur * num_heads):
            var vk = vb.unsafe_offset(k * head_dim)
            for c in range(0, head_dim, _NORM_HALF_LANES):
                var wide = _widen_f16(
                    vk.unsafe_load[
                        width=_NORM_HALF_LANES, alignment=HVX_VECTOR_SIZE
                    ](c)
                )
                v32.unsafe_store[
                    width=_NORM_HALF_LANES, alignment=HVX_VECTOR_SIZE
                ](c, wide)
            _gated_rms_norm(
                v32,
                gb.unsafe_offset(k * head_dim),
                weight_v,
                vk,
                head_dim,
                epsilon,
            )
        h_store[vi] = DMAOps.submit_linear(
            UInt32(tid),
            vb.unsafe_bitcast[UInt8](),
            UInt32(n_cur * width * 2),
            output.unsafe_offset(at * width).unsafe_bitcast[UInt8](),
            True,
            UInt32(0),
        )
        store_pending[vi] = True
        h_load = h_next
        at = at_next
        n_cur = n_next
        vi = vn
        gi = gn
    for s in range(3):
        if store_pending[s]:
            _ = DMAOps.wait(h_store[s])
