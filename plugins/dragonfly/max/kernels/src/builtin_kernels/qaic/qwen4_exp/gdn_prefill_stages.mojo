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

from std.math import align_up, ceildiv, sqrt

from qaic_std.sync import sync_hvx_threads
from qaic_std.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)
from qaic_std.vtcm import VTCMAllocator

from ..glm53.common import NUM_COMPUTE_THREADS, split_range
from ..glm53.kda_decode_core import _gated_rms_norm
from ..glm53.mhc import _widen_f16
from ..state_space.decode_core import _gates
from ..state_space.hvx import F32_LANES
from qaic_std.dma import DMAOps
from .hc_site import _hc_silu_stage

comptime F16Ptr = Pointer[Float16, MutUnsafeAnyOrigin]
comptime F32Ptr = Pointer[Float32, MutUnsafeAnyOrigin]

comptime _GATE_BLOCK_ROWS: Int = 64
"""Tokens a gates-stage worker stages per transfer: `_GATE_BLOCK_ROWS * nv`
fp16 values is a small, DMA-friendly block (`nv` is 6 for Qwen3.8)."""

comptime _NORM_HALF_LANES: Int = 64
"""fp16 lanes one `_widen_f16` call widens (`glm53/kda_decode_core.mojo`'s
`_HALF_LANES`)."""


@always_inline
def _vtcm(nbytes: Int) -> Int:
    return align_up(nbytes, HVX_VECTOR_SIZE)


# ===----------------------------------------------------------------------=== #
# Gates: conv silu, decay, beta.
# ===----------------------------------------------------------------------=== #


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

    var vtcm = VTCMAllocator()
    var bias_v = vtcm.alloc(_vtcm(nv * 4)).unsafe_bitcast[Float32]()
    var alog_v = vtcm.alloc(_vtcm(nv * 4)).unsafe_bitcast[Float32]()
    var blk_bytes = _vtcm(_GATE_BLOCK_ROWS * nv * 2)
    var gates_bytes = _vtcm(2 * F32_LANES * 4)
    # `nbuf` sets of the four block buffers (a, b, decay, beta).
    var nbuf = 2 if pipe else 1
    var set_bytes = 4 * blk_bytes
    var per_thread = nbuf * set_bytes + gates_bytes
    var mine = vtcm.alloc(NUM_COMPUTE_THREADS * per_thread).unsafe_offset(
        tid * per_thread
    )
    var a_v = mine.unsafe_bitcast[Float16]()
    var b_v = mine.unsafe_offset(blk_bytes).unsafe_bitcast[Float16]()
    var d_v = mine.unsafe_offset(2 * blk_bytes).unsafe_bitcast[Float16]()
    var g_v = mine.unsafe_offset(3 * blk_bytes).unsafe_bitcast[Float16]()
    var gates = mine.unsafe_offset(nbuf * set_bytes).unsafe_bitcast[Float32]()

    if tid == 0:
        for h in range(nv):
            bias_v[h] = Float32(dt_bias[h])
            alog_v[h] = Float32(a_log[h])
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
            for i in range(nr_cur):
                for h in range(nv):
                    var slot = i * nv + h
                    _gates(
                        gates,
                        Float32(ca[slot]),
                        bias_v[h],
                        alog_v[h],
                        Float32(cb[slot]),
                    )
                    cd[slot] = gates[0].cast[DType.float16]()
                    cg[slot] = gates[F32_LANES].cast[DType.float16]()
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
        for i in range(nr):
            for h in range(nv):
                var slot = i * nv + h
                _gates(
                    gates,
                    Float32(a_v[slot]),
                    bias_v[h],
                    alog_v[h],
                    Float32(b_v[slot]),
                )
                d_v[slot] = gates[0].cast[DType.float16]()
                g_v[slot] = gates[F32_LANES].cast[DType.float16]()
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


comptime _NORM_TILE: Int = 8
"""Units of `gdn_gated_norm_body` one worker loads, normalises and stores per
tile: the tile's 256-B row loads are submitted back to back and waited once on
the last handle, and its stores likewise."""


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
    var units = tokens * num_heads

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
            var wide = _widen_f16(w16.unsafe_load[width=_NORM_HALF_LANES](c))
            weight_v.unsafe_store[width=_NORM_HALF_LANES](c, wide)
    sync_hvx_threads(UInt32(tid))

    var row_f16 = _vtcm(head_dim * 2)
    var row_f32 = _vtcm(head_dim * 4)
    var per_thread = 2 * _NORM_TILE * row_f16 + row_f32
    var mine = vtcm.alloc(NUM_COMPUTE_THREADS * per_thread).unsafe_offset(
        tid * per_thread
    )
    var v16 = mine.unsafe_bitcast[Float16]()
    var g16 = mine.unsafe_offset(_NORM_TILE * row_f16).unsafe_bitcast[Float16]()
    var v32 = mine.unsafe_offset(2 * _NORM_TILE * row_f16).unsafe_bitcast[
        Float32
    ]()
    var rstride = row_f16 // 2

    var first = Int(npu_core_idx()) + cores * tid
    var workers = cores * NUM_COMPUTE_THREADS
    var u0 = first
    while u0 < units:
        # One tile of up to `_NORM_TILE` of this worker's units: every load
        # is submitted, then the tile waits once on the last handle (rule 6).
        var n = min(_NORM_TILE, ceildiv(units - u0, workers))
        var h_last: UInt32 = 0
        for k in range(n):
            var u = u0 + k * workers
            var at = (u // num_heads) * width + (u % num_heads) * head_dim
            _ = DMAOps.submit_linear(
                UInt32(tid),
                values.unsafe_offset(at).unsafe_bitcast[UInt8](),
                UInt32(head_dim * 2),
                v16.unsafe_offset(k * rstride).unsafe_bitcast[UInt8](),
                False,
                UInt32(0),
            )
            h_last = DMAOps.submit_linear(
                UInt32(tid),
                gate.unsafe_offset(at).unsafe_bitcast[UInt8](),
                UInt32(head_dim * 2),
                g16.unsafe_offset(k * rstride).unsafe_bitcast[UInt8](),
                k == n - 1,
                UInt32(1) if k == n - 1 else UInt32(0),
            )
        _ = DMAOps.wait(h_last)
        for k in range(n):
            var u = u0 + k * workers
            var at = (u // num_heads) * width + (u % num_heads) * head_dim
            var vk = v16.unsafe_offset(k * rstride)
            for c in range(0, head_dim, _NORM_HALF_LANES):
                var wide = _widen_f16(vk.unsafe_load[width=_NORM_HALF_LANES](c))
                v32.unsafe_store[width=_NORM_HALF_LANES](c, wide)
            _gated_rms_norm(
                v32,
                g16.unsafe_offset(k * rstride),
                weight_v,
                vk,
                head_dim,
                epsilon,
            )
            h_last = DMAOps.submit_linear(
                UInt32(tid),
                vk.unsafe_bitcast[UInt8](),
                UInt32(head_dim * 2),
                output.unsafe_offset(at).unsafe_bitcast[UInt8](),
                k == n - 1,
                UInt32(1) if k == n - 1 else UInt32(0),
            )
        _ = DMAOps.wait(h_last)
        u0 += n * workers
