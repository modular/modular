# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Fused identity hyper-connection (iHC) pre site, one launch.

`nn.ihc` runs a site as two kernels that read the streams twice. This kernel
does the same math in one launch, and can fold the previous site's write-back
into it: `streams' = bf16(post_prev * y + streams)`, then the projection, the
gates, the collapse and the RMSNorm of `streams'`, with `streams'` written once
for the next site.

A cluster of `cluster` CTAs owns a tile of 16 tokens, and CTA `c` owns hidden
columns `[c * hidden / cluster, (c + 1) * hidden / cluster)` of all `hc_mult`
streams. The projection's `K = hc_mult * hidden` is a reduction axis, so each
CTA projects its own columns (`fn` is addressed by the same permutation) and
the collapse reads the same columns from shared memory: the streams are read
from HBM once and never again. The CTAs exchange their `[16, num_mix + 1]`
partials over distributed shared memory (`st.async` into every peer's
mailbox, one cluster-scope mbarrier), and every CTA sums them and derives the
same gates. A second exchange of the 16 per-row sums of squares finishes the
RMSNorm.

A CTA sends one partial for each 256-column slice it owns, and the mailbox
holds `hidden / 256` slots added in slice order. So the float32 sums do not
depend on `cluster`, and a token's results do not depend on the batch size
that chooses it (`ihc_fused_pre`).

The arithmetic is `nn.ihc`'s (a bfloat16 pair of `fn`, float32 accumulation,
the same gate, collapse and norm expressions), except for the order of the
float32 additions of the projection, so the gates agree to float32 rounding
rather than bit for bit.

Target: NVIDIA SM100 (B200); the cluster, `st.async` and `griddepcontrol` need
SM90 or newer.
"""

from std.math import ceildiv, fma, rsqrt
from std.memory import bitcast
from std.sys import inlined_assembly
from std.utils import StaticTuple

import max.gpu.primitives.warp as warp
from layout import TileTensor
from layout.tma_async import SharedMemBarrier
from max.gpu import (
    MAX_THREADS_PER_BLOCK_METADATA,
    WARP_SIZE,
    block_idx,
    thread_idx,
)
from max.gpu.compute.mma import mma
from max.gpu.host import DeviceContext, Dim, FuncAttribute
from max.gpu.intrinsics import Scope
from max.gpu.memory import external_memory, fence_mbarrier_init
from max.gpu.primitives.cluster import block_rank_in_cluster, cluster_sync
from max.gpu.primitives.grid_controls import (
    PDLLevel,
    launch_dependent_grids,
    pdl_launch_attributes,
    wait_on_dependent_grids,
)
from max.gpu.sync import barrier
from max.runtime.tracing import Trace, TraceLevel

from nn.activations import sigmoid

comptime IHC_FUSED_HC = 4
"""Residual streams the kernel takes."""
comptime IHC_FUSED_TILE = 16
"""Tokens of one cluster's tile: the rows of an `m16n8k16` MMA."""
comptime IHC_FUSED_THREADS = 256
comptime _WARPS = IHC_FUSED_THREADS // WARP_SIZE
comptime _WARP_K = 128
"""Columns of one stream a warp projects in one trip."""
comptime _TRIP_COLS = (_WARPS // IHC_FUSED_HC) * _WARP_K
"""Columns of every stream the block projects in one trip: one slice, the unit
of the cluster's exchange."""

comptime In[T: DType] = Pointer[Scalar[T], ImmUnsafeUntrackedOrigin]
comptime Out[T: DType] = Pointer[Scalar[T], MutUnsafeUntrackedOrigin]


def _align(n: Int) -> Int:
    return (n + 127) // 128 * 128


@always_inline
def ihc_fused_slices[hidden: Int, cluster: Int]() -> Int:
    """The 256-column slices a CTA owns; with `cluster` 1, the slots of the
    mailbox."""
    return hidden // cluster // _TRIP_COLS


@always_inline
def ihc_fused_smem_offsets[
    hidden: Int, num_mix: Int, cluster: Int
]() -> StaticTuple[Int, 7]:
    """Byte offsets in the dynamic shared memory: the new streams' tile
    `[16, hc_mult, hidden / cluster]` bfloat16, the warps' sums, the two
    mailboxes, the gates, the two barriers, and the total."""
    comptime w = hidden // cluster
    comptime num_out = num_mix + 1
    comptime slots = ihc_fused_slices[hidden, 1]()
    comptime sn = IHC_FUSED_TILE * IHC_FUSED_HC * w * 2
    comptime sums = (
        ihc_fused_slices[hidden, cluster]()
        * _WARPS
        * IHC_FUSED_TILE
        * num_out
        * 4
    )
    comptime mail_a = slots * IHC_FUSED_TILE * num_out * 4
    comptime mail_b = slots * IHC_FUSED_TILE * 4
    comptime gates = IHC_FUSED_TILE * num_mix * 4
    var o = StaticTuple[Int, 7]()
    o[0] = 0
    o[1] = _align(o[0] + sn)
    o[2] = _align(o[1] + sums)
    o[3] = _align(o[2] + mail_a)
    o[4] = _align(o[3] + mail_b)
    o[5] = _align(o[4] + gates)
    o[6] = _align(o[5] + 16)
    return o


@always_inline
def _to_f32(v: SIMD[DType.bfloat16, 8]) -> SIMD[DType.float32, 8]:
    """Widens eight bfloat16 values with one integer instruction each: a
    plain cast extracts the high half of a pair with a permute first."""
    var u = bitcast[DType.uint32, 4](v)
    var out = SIMD[DType.uint32, 8]()
    comptime for i in range(4):
        out[2 * i] = u[i] << 16
        out[2 * i + 1] = u[i] & 0xFFFF0000
    return bitcast[DType.float32, 8](out)


@always_inline
def _to_bf16(v: SIMD[DType.float32, 8]) -> SIMD[DType.bfloat16, 8]:
    """Rounds eight float32 values to bfloat16 two at a time with
    `cvt.rn.bf16x2.f32`: a plain cast takes one XU conversion per value."""
    var out = SIMD[DType.uint32, 4]()
    comptime for i in range(4):
        out[i] = inlined_assembly[
            "cvt.rn.bf16x2.f32 $0, $1, $2;",
            UInt32,
            constraints="=r,f,f",
            has_side_effect=False,
        ](v[2 * i + 1], v[2 * i])
    return bitcast[DType.bfloat16, 8](out)


@always_inline
def _st_async(
    buf: Pointer[mut=True, Float32, _, address_space=.shared],
    i: Int,
    peer: Int,
    v: Float32,
    bar: Pointer[mut=True, SharedMemBarrier, _, address_space=.shared],
):
    """Stores `v` at `buf[i]` in cluster CTA `peer`, completing 4 bytes on
    that CTA's copy of `bar`."""
    inlined_assembly[
        """{
        .reg .b32 ra, rb;
        mapa.shared::cluster.u32 ra, $0, $2;
        mapa.shared::cluster.u32 rb, $3, $2;
        st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [ra], $1, [rb];
    }""",
        NoneType,
        constraints="r,f,r,r",
        has_side_effect=True,
    ](
        UInt32(Int(buf)) + UInt32(4 * i),
        v,
        UInt32(peer),
        UInt32(Int(bar)),
    )


@always_inline
def ihc_fused_project[
    hidden: Int,
    num_mix: Int,
    cluster: Int,
    write_back: Bool,
](
    tile: Pointer[mut=True, BFloat16, _, address_space=.shared],
    sums: Pointer[mut=True, Float32, _, address_space=.shared],
    new_streams: Out[.bfloat16],
    streams: In[.bfloat16],
    y: In[.bfloat16],
    post: In[.float32],
    post_stride: Int,
    weight: In[.float32],
    num_rows: Int,
    row0: Int,
    rank: Int,
    tid: Int,
):
    """One CTA's share of the projection: its columns of the 16-row tile.

    Warp `w` takes stream `w % hc_mult` and 128 of its columns a trip. With
    `write_back` it first forms `bf16(post * y + streams)`, stores it to
    `new_streams`, and projects that; the tile of new streams stays in `tile`
    for the collapse. Each warp leaves its `m16n8` accumulators and its row
    sums of squares in `sums`, one set for each trip (a slice), so that a
    slice's sums do not depend on the other slices of the CTA.

    Parameters:
        hidden: Width of one stream.
        num_mix: Number of `weight` rows.
        cluster: CTAs that share a tile.
        write_back: Whether the previous site's write-back is folded in.

    Args:
        tile: The CTA's new streams, `[16, hc_mult, hidden / cluster]`.
        sums: The warps' sums, `[slices, warps, 16, num_mix + 1]`.
        new_streams: Written when `write_back`, `[rows, hc_mult, hidden]`.
        streams: `[rows, hc_mult, hidden]`.
        y: The sublayer output, `[rows, hidden]`, read when `write_back`.
        post: The previous site's `post` gate, `hc_mult` floats a row.
        post_stride: Floats between the rows of `post`.
        weight: The projection weight, `[num_mix, hc_mult * hidden]`.
        num_rows: Number of rows.
        row0: The tile's first row.
        rank: The CTA's rank in the cluster.
        tid: The thread in the block.
    """
    comptime hc = IHC_FUSED_HC
    comptime w_cols = hidden // cluster
    comptime trips = w_cols // _TRIP_COLS
    comptime chunks = _WARP_K // 32
    comptime num_out = num_mix + 1
    comptime k = hc * hidden
    comptime assert w_cols % _TRIP_COLS == 0, "a CTA's columns fill whole trips"
    comptime assert hidden % cluster == 0
    comptime assert num_mix <= 8 and num_mix % 2 == 0
    comptime assert WARP_SIZE == 32, "needs 32-lane warps"

    var warp_idx = tid // WARP_SIZE
    var lane = tid % WARP_SIZE
    var g = lane // 4
    var t = lane % 4
    var j = warp_idx % hc
    var half = warp_idx // hc
    var row_t = row0 + g
    var row_b = row0 + g + 8
    var live_t = row_t < num_rows
    var live_b = row_b < num_rows
    # Rows past the end read the last row, so the loads need no predicate;
    # their results are never stored and no other row depends on them.
    var ld_t = min(row_t, num_rows - 1)
    var ld_b = min(row_b, num_rows - 1)

    comptime for trip in range(trips):
        var acc = SIMD[DType.float32, 4](0)
        var sq = SIMD[DType.float32, 2](0)
        var d0 = rank * w_cols + trip * _TRIP_COLS + half * _WARP_K + 8 * t
        var k0 = j * hidden + d0

        # The weight does not depend on the previous kernel: read it before
        # the programmatic wait. It is only converted after the streams' loads
        # are issued, so the loads overlap.
        var w_raw = StaticTuple[SIMD[DType.float32, 8], chunks]()
        comptime for c in range(chunks):
            w_raw[c] = 0
            if g < num_mix:
                w_raw[c] = weight.unsafe_load[width=8, alignment=16](
                    g * k + k0 + 32 * c
                )
        comptime if trip == 0:
            wait_on_dependent_grids()

        var top = StaticTuple[SIMD[DType.bfloat16, 8], chunks]()
        var bottom = StaticTuple[SIMD[DType.bfloat16, 8], chunks]()
        var y_top = StaticTuple[SIMD[DType.bfloat16, 8], chunks]()
        var y_bottom = StaticTuple[SIMD[DType.bfloat16, 8], chunks]()
        comptime for c in range(chunks):
            top[c] = streams.unsafe_load[width=8, alignment=16](
                (ld_t * hc + j) * hidden + d0 + 32 * c
            )
            bottom[c] = streams.unsafe_load[width=8, alignment=16](
                (ld_b * hc + j) * hidden + d0 + 32 * c
            )
            comptime if write_back:
                y_top[c] = y.unsafe_load[width=8, alignment=16](
                    ld_t * hidden + d0 + 32 * c
                )
                y_bottom[c] = y.unsafe_load[width=8, alignment=16](
                    ld_b * hidden + d0 + 32 * c
                )

        var w_hi = StaticTuple[SIMD[DType.bfloat16, 8], chunks]()
        var w_lo = StaticTuple[SIMD[DType.bfloat16, 8], chunks]()
        comptime for c in range(chunks):
            w_hi[c] = _to_bf16(w_raw[c])
            w_lo[c] = _to_bf16(w_raw[c] - _to_f32(w_hi[c]))

        comptime if write_back:
            var p_top = post.unsafe_load(ld_t * post_stride + j)
            var p_bottom = post.unsafe_load(ld_b * post_stride + j)
            comptime for c in range(chunks):
                # One fused multiply-add, then one rounding, as the graph's
                # write-back compiles to.
                top[c] = _to_bf16(
                    fma(
                        SIMD[DType.float32, 8](p_top),
                        _to_f32(y_top[c]),
                        _to_f32(top[c]),
                    )
                )
                bottom[c] = _to_bf16(
                    fma(
                        SIMD[DType.float32, 8](p_bottom),
                        _to_f32(y_bottom[c]),
                        _to_f32(bottom[c]),
                    )
                )
                if live_t:
                    new_streams.unsafe_store[alignment=16](
                        (row_t * hc + j) * hidden + d0 + 32 * c, top[c]
                    )
                if live_b:
                    new_streams.unsafe_store[alignment=16](
                        (row_b * hc + j) * hidden + d0 + 32 * c, bottom[c]
                    )

        # The collapse reads the new streams of its own columns from here.
        comptime for c in range(chunks):
            var col = trip * _TRIP_COLS + half * _WARP_K + 32 * c + 8 * t
            tile.unsafe_offset(((g * hc + j) * w_cols) + col).unsafe_store[
                alignment=16
            ](top[c])
            tile.unsafe_offset(
                (((g + 8) * hc + j) * w_cols) + col
            ).unsafe_store[alignment=16](bottom[c])

        comptime for c in range(chunks):
            comptime for h in range(2):
                comptime o = 4 * h
                # A fragment order: (g, k), (g + 8, k), (g, k + 8), (g + 8,
                # k + 8), two values each.
                var a = (
                    top[c]
                    .slice[2, offset=o]()
                    .join(bottom[c].slice[2, offset=o]())
                    .join(
                        top[c]
                        .slice[2, offset=o + 2]()
                        .join(bottom[c].slice[2, offset=o + 2]())
                    )
                )
                mma(acc, a, w_hi[c].slice[4, offset=o](), acc)
                mma(acc, a, w_lo[c].slice[4, offset=o](), acc)
            var ft = _to_f32(top[c])
            var fb = _to_f32(bottom[c])
            sq[0] += (ft * ft).reduce_add()
            sq[1] += (fb * fb).reduce_add()

        # The four lanes of a group hold one row pair's columns between them.
        comptime for step in range(2):
            sq += SIMD[DType.float32, 2](
                warp.shuffle_xor(sq[0], UInt32(1 << step)),
                warp.shuffle_xor(sq[1], UInt32(1 << step)),
            )
        # The C fragment: rows g and g + 8, columns 2t and 2t + 1.
        var base = (trip * _WARPS + warp_idx) * IHC_FUSED_TILE * num_out
        if 2 * t < num_mix:
            sums.unsafe_offset(base + g * num_out + 2 * t)[] = acc[0]
            sums.unsafe_offset(base + g * num_out + 2 * t + 1)[] = acc[1]
            sums.unsafe_offset(base + (g + 8) * num_out + 2 * t)[] = acc[2]
            sums.unsafe_offset(base + (g + 8) * num_out + 2 * t + 1)[] = acc[3]
        if t == 0:
            sums.unsafe_offset(base + g * num_out + num_mix)[] = sq[0]
            sums.unsafe_offset(base + (g + 8) * num_out + num_mix)[] = sq[1]


@always_inline
def ihc_fused_partial[
    num_mix: Int
](
    sums: Pointer[mut=True, Float32, _, address_space=.shared], tid: Int
) -> Float32:
    """Thread `tid`'s entry of the CTA's `[16, num_mix + 1]` partial: the warps'
    sums added in warp order (0 past the partial)."""
    comptime n = IHC_FUSED_TILE * (num_mix + 1)
    var total = Float32(0)
    if tid < n:
        comptime for w in range(_WARPS):
            total += sums.unsafe_offset(w * n + tid)[]
    return total


@always_inline
def ihc_fused_push_partials[
    hidden: Int, num_mix: Int, cluster: Int
](
    sums: Pointer[mut=True, Float32, _, address_space=.shared],
    mail: Pointer[mut=True, Float32, _, address_space=.shared],
    full: Pointer[mut=True, SharedMemBarrier, _, address_space=.shared],
    rank: Int,
    tid: Int,
):
    """Sends the partial of each of the CTA's slices (`ihc_fused_partial`) to
    every CTA's mailbox, in the slot of the slice; `full` completes when all
    `hidden / 256` partials have landed."""
    comptime n = IHC_FUSED_TILE * (num_mix + 1)
    comptime slices = ihc_fused_slices[hidden, cluster]()
    if tid == 0:
        full[].arrive_and_expect_bytes(
            Int32(ihc_fused_slices[hidden, 1]() * n * 4),
            UInt32(rank),
            UInt32(1),
        )
    comptime for s in range(slices):
        var total = ihc_fused_partial[num_mix](
            sums.unsafe_offset(s * _WARPS * n), tid
        )
        if tid < n:
            comptime for peer in range(cluster):
                _st_async(
                    mail, (rank * slices + s) * n + tid, peer, total, full
                )


@always_inline
def ihc_fused_gates[
    hidden: Int, num_mix: Int
](
    gate_tile: Pointer[mut=True, Float32, _, address_space=.shared],
    mail: Pointer[mut=True, Float32, _, address_space=.shared],
    gates: Out[.float32],
    base: In[.float32],
    scale: In[.float32],
    hc_magnitude: Float32,
    hc_eps: Float32,
    rms_eps: Float32,
    num_rows: Int,
    row0: Int,
    rank: Int,
    tid: Int,
):
    """Every CTA turns the cluster's partials into the tile's gates, in slice
    order, so all of them hold the same bits; rank 0 stores them."""
    comptime n = IHC_FUSED_TILE * (num_mix + 1)
    comptime hc = IHC_FUSED_HC
    if tid < IHC_FUSED_TILE * num_mix:
        var r = tid // num_mix
        var m = tid % num_mix
        var dot = Float32(0)
        var squares = Float32(0)
        comptime for c in range(ihc_fused_slices[hidden, 1]()):
            dot += mail.unsafe_offset(c * n + r * (num_mix + 1) + m)[]
            squares += mail.unsafe_offset(c * n + r * (num_mix + 1) + num_mix)[]
        var inv_rms = rsqrt(squares / Float32(hc * hidden) + rms_eps)
        var band = m // hc
        var g = sigmoid(
            dot * inv_rms * scale.unsafe_load(band) + base.unsafe_load(m)
        )
        var gate = (hc_magnitude * g if m >= hc else g) + hc_eps
        gate_tile.unsafe_offset(r * num_mix + m)[] = gate
        if rank == 0 and row0 + r < num_rows:
            gates.unsafe_store((row0 + r) * num_mix + m, gate)


@always_inline
def ihc_fused_vecs[hidden: Int, cluster: Int]() -> Int:
    """Eight-column vectors of the collapse a thread of the CTA holds: 16
    threads share a row of the CTA's `hidden / cluster` columns."""
    return hidden // cluster // 128


@always_inline
def ihc_fused_collapse[
    hidden: Int, num_mix: Int, cluster: Int
](
    tile: Pointer[mut=True, BFloat16, _, address_space=.shared],
    gate_tile: Pointer[mut=True, Float32, _, address_space=.shared],
    mut collapsed: StaticTuple[
        SIMD[DType.bfloat16, 8], ihc_fused_vecs[hidden, cluster]()
    ],
    tid: Int,
) -> StaticTuple[Float32, ihc_fused_slices[hidden, cluster]()]:
    """The CTA's columns of the collapse, rounded to bfloat16: 16 threads a
    row, 16 columns each. Returns the row's sum of squares over each of the
    CTA's slices (the 16 threads' sum, in every one of them)."""
    comptime hc = IHC_FUSED_HC
    comptime w_cols = hidden // cluster
    comptime slices = ihc_fused_slices[hidden, cluster]()
    comptime per_slice = ihc_fused_vecs[hidden, cluster]() // slices
    comptime assert w_cols % _TRIP_COLS == 0
    var r = tid // 16
    var q = tid % 16
    var pre = SIMD[DType.float32, hc]()
    comptime for j in range(hc):
        pre[j] = gate_tile.unsafe_offset(r * num_mix + j)[]
    var sum_sq = StaticTuple[Float32, slices](fill=0)
    comptime for s in range(slices):
        comptime for i in range(per_slice):
            comptime v = s * per_slice + i
            var col = q * 8 + v * 128
            var acc = SIMD[DType.float32, 8](0)
            comptime for j in range(hc):
                acc = fma(
                    SIMD[DType.float32, 8](pre[j]),
                    _to_f32(
                        tile.unsafe_offset(
                            (r * hc + j) * w_cols + col
                        ).unsafe_load[width=8, alignment=16]()
                    ),
                    acc,
                )
            collapsed[v] = _to_bf16(acc)
            var f = _to_f32(collapsed[v])
            sum_sq[s] += (f * f).reduce_add()
        comptime for step in range(4):
            sum_sq[s] += warp.shuffle_xor(sum_sq[s], UInt32(1 << step))
    return sum_sq


@always_inline
def ihc_fused_push_sums[
    hidden: Int, cluster: Int
](
    sum_sq: StaticTuple[Float32, ihc_fused_slices[hidden, cluster]()],
    mail: Pointer[mut=True, Float32, _, address_space=.shared],
    full: Pointer[mut=True, SharedMemBarrier, _, address_space=.shared],
    rank: Int,
    tid: Int,
):
    """Sends the row's sums of squares (`ihc_fused_collapse`) to every CTA's
    mailbox, in the slots of the CTA's slices."""
    comptime slices = ihc_fused_slices[hidden, cluster]()
    if tid == 0:
        full[].arrive_and_expect_bytes(
            Int32(ihc_fused_slices[hidden, 1]() * IHC_FUSED_TILE * 4),
            UInt32(rank),
            UInt32(1),
        )
    if tid % 16 == 0:
        comptime for s in range(slices):
            comptime for peer in range(cluster):
                _st_async(
                    mail,
                    (rank * slices + s) * IHC_FUSED_TILE + tid // 16,
                    peer,
                    sum_sq[s],
                    full,
                )


@always_inline
def ihc_fused_norm[
    hidden: Int, cluster: Int
](
    collapsed: StaticTuple[
        SIMD[DType.bfloat16, 8], ihc_fused_vecs[hidden, cluster]()
    ],
    mail: Pointer[mut=True, Float32, _, address_space=.shared],
    normed: Out[.bfloat16],
    gamma: In[.bfloat16],
    norm_eps: Float32,
    num_rows: Int,
    row0: Int,
    rank: Int,
    tid: Int,
):
    """The RMSNorm of the CTA's columns: the rows' sums of squares in `mail`
    added in slice order, as the partials were."""
    comptime w_cols = hidden // cluster
    comptime vecs = ihc_fused_vecs[hidden, cluster]()
    var r = tid // 16
    var q = tid % 16
    var total = Float32(0)
    comptime for c in range(ihc_fused_slices[hidden, 1]()):
        total += mail.unsafe_offset(c * IHC_FUSED_TILE + r)[]
    var factor = rsqrt(total / Float32(hidden) + norm_eps)
    if row0 + r < num_rows:
        comptime for v in range(vecs):
            var col = rank * w_cols + q * 8 + v * 128
            # Llama-style, as `mo.reduce.rms_norm`: round, then scale by gamma.
            normed.unsafe_store[alignment=16](
                (row0 + r) * hidden + col,
                _to_bf16(_to_f32(collapsed[v]) * factor)
                * gamma.unsafe_load[width=8, alignment=16](col),
            )


@always_inline
def ihc_fused_collapse_norm[
    hidden: Int, num_mix: Int, cluster: Int
](
    tile: Pointer[mut=True, BFloat16, _, address_space=.shared],
    gate_tile: Pointer[mut=True, Float32, _, address_space=.shared],
    mail: Pointer[mut=True, Float32, _, address_space=.shared],
    full: Pointer[mut=True, SharedMemBarrier, _, address_space=.shared],
    normed: Out[.bfloat16],
    gamma: In[.bfloat16],
    norm_eps: Float32,
    num_rows: Int,
    row0: Int,
    rank: Int,
    tid: Int,
):
    """The CTA's columns of the collapse and of the RMSNorm, with the exchange
    of the rows' sums of squares between them."""
    var collapsed = StaticTuple[
        SIMD[DType.bfloat16, 8], ihc_fused_vecs[hidden, cluster]()
    ]()
    var sum_sq = ihc_fused_collapse[hidden, num_mix, cluster](
        tile, gate_tile, collapsed, tid
    )
    ihc_fused_push_sums[hidden, cluster](sum_sq, mail, full, rank, tid)
    full[].wait_acquire[Scope.CLUSTER](0)
    ihc_fused_norm[hidden, cluster](
        collapsed, mail, normed, gamma, norm_eps, num_rows, row0, rank, tid
    )


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](
        Int32(IHC_FUSED_THREADS)
    )
)
@__llvm_metadata(`nvvm.minctasm`=SIMDLength(min_ctas))
@__name(
    t"ihc_fused_pre_h{hidden}_m{num_mix}_c{cluster}_wb{write_back}_o{min_ctas}"
)
def ihc_fused_kernel[
    hidden: Int,
    num_mix: Int,
    cluster: Int,
    write_back: Bool,
    min_ctas: Int,
](
    new_streams: Out[.bfloat16],
    normed: Out[.bfloat16],
    gates: Out[.float32],
    streams: In[.bfloat16],
    y: In[.bfloat16],
    post: In[.float32],
    post_stride: Int32,
    weight: In[.float32],
    base: In[.float32],
    scale: In[.float32],
    gamma: In[.bfloat16],
    num_rows: Int32,
    hc_magnitude: Float32,
    hc_eps: Float32,
    rms_eps: Float32,
    norm_eps: Float32,
):
    """One 16-token tile of one site, across `cluster` CTAs; see the module."""
    comptime o = ihc_fused_smem_offsets[hidden, num_mix, cluster]()
    var smem = external_memory[UInt8, address_space=.shared, alignment=128]()
    var tile = smem.unsafe_offset(o[0]).unsafe_bitcast[BFloat16]()
    var sums = smem.unsafe_offset(o[1]).unsafe_bitcast[Float32]()
    var mail_a = smem.unsafe_offset(o[2]).unsafe_bitcast[Float32]()
    var mail_b = smem.unsafe_offset(o[3]).unsafe_bitcast[Float32]()
    var gate_tile = smem.unsafe_offset(o[4]).unsafe_bitcast[Float32]()
    var bars = smem.unsafe_offset(o[5]).unsafe_bitcast[SharedMemBarrier]()

    var rank = Int(block_rank_in_cluster())
    var row0 = (block_idx.x // cluster) * IHC_FUSED_TILE
    var tid = thread_idx.x
    var rows = Int(num_rows)

    if tid == 0:
        bars.unsafe_offset(0)[].init(1)
        bars.unsafe_offset(1)[].init(1)
        fence_mbarrier_init()
    # Every CTA's barriers are initialized before any CTA stores into a peer's.
    cluster_sync()

    ihc_fused_project[hidden, num_mix, cluster, write_back](
        tile,
        sums,
        new_streams,
        streams,
        y,
        post,
        Int(post_stride),
        weight,
        rows,
        row0,
        rank,
        tid,
    )
    barrier()
    ihc_fused_push_partials[hidden, num_mix, cluster](
        sums, mail_a, bars.unsafe_offset(0), rank, tid
    )
    bars.unsafe_offset(0)[].wait_acquire[Scope.CLUSTER](0)
    ihc_fused_gates[hidden, num_mix](
        gate_tile,
        mail_a,
        gates,
        base,
        scale,
        hc_magnitude,
        hc_eps,
        rms_eps,
        rows,
        row0,
        rank,
        tid,
    )
    barrier()
    ihc_fused_collapse_norm[hidden, num_mix, cluster](
        tile,
        gate_tile,
        mail_b,
        bars.unsafe_offset(1),
        normed,
        gamma,
        norm_eps,
        rows,
        row0,
        rank,
        tid,
    )
    launch_dependent_grids()


def ihc_fused_supports[hidden: Int, num_mix: Int, cluster: Int]() -> Bool:
    """Whether the kernel takes these widths: a cluster is at most 16 CTAs,
    `hidden / cluster` fills whole trips of the block (256 columns of every
    stream) and a 16-row tile of the new streams fits in shared memory."""
    comptime w = hidden // cluster
    return (
        cluster <= 16
        and hidden % cluster == 0
        and w % _TRIP_COLS == 0
        and w % 16 == 0
        and (num_mix == IHC_FUSED_HC or num_mix == 2 * IHC_FUSED_HC)
        and ihc_fused_smem_offsets[hidden, num_mix, cluster]()[6] <= 227 * 1024
    )


def ihc_fused[
    hidden: Int,
    num_mix: Int,
    cluster: Int,
    write_back: Bool,
    min_ctas: Int = 1,
](
    new_streams: TileTensor[mut=True, ...],
    normed: TileTensor[mut=True, ...],
    gates: TileTensor[mut=True, .float32, ...],
    streams: TileTensor[mut=False, ...],
    y: TileTensor[mut=False, ...],
    prev_gates: TileTensor[mut=False, .float32, ...],
    weight: TileTensor[mut=False, .float32, ...],
    base: TileTensor[mut=False, .float32, ...],
    scale: TileTensor[mut=False, .float32, ...],
    gamma: TileTensor[mut=False, ...],
    hc_magnitude: Float32,
    hc_eps: Float32,
    rms_eps: Float32,
    norm_eps: Float32,
    context: DeviceContext,
) raises:
    """Launches the fused iHC pre site, one cluster of `cluster` CTAs a 16-row
    tile.

    With `write_back`, `streams` holds the streams before the previous site's
    write-back, and `y` and `prev_gates` that site's sublayer output and gates;
    `new_streams` receives the written-back streams, and `prev_gates` is that
    site's `gates`, of which the kernel reads only `post`. Without it, `y`,
    `prev_gates` and `new_streams` are not touched.

    Parameters:
        hidden: Width of one stream.
        num_mix: Gate logits per token, `hc_mult` or `2 * hc_mult`.
        cluster: CTAs per tile; see `ihc_fused_supports`.
        write_back: Whether the previous site's write-back is folded in.
        min_ctas: CTAs per SM the registers are budgeted for.

    Args:
        new_streams: `[rows, hc_mult, hidden]` bfloat16.
        normed: `[rows, hidden]` bfloat16, the normalized collapse.
        gates: `[rows, num_mix]` float32, `pre` then `post`.
        streams: `[rows, hc_mult, hidden]` bfloat16.
        y: `[rows, hidden]` bfloat16.
        prev_gates: The previous site's `gates`, `[rows, previous num_mix]`
            float32, whose columns from `hc_mult` on are `post`.
        weight: `[num_mix, hc_mult * hidden]` float32.
        base: `[num_mix]` float32.
        scale: `[num_mix // hc_mult]` float32.
        gamma: `[hidden]` bfloat16, the RMSNorm weight.
        hc_magnitude: Upper bound of `post`.
        hc_eps: Added to every gate.
        rms_eps: Epsilon of the streams' RMS.
        norm_eps: Epsilon of the output RMSNorm.
        context: The device context.

    Raises:
        If a shape disagrees with the parameters.
    """
    comptime assert ihc_fused_supports[
        hidden, num_mix, cluster
    ](), "ihc_fused: unsupported hidden, num_mix or cluster"
    comptime assert streams.flat_rank == 3 and normed.flat_rank == 2
    var rows = Int(streams.dim(0))
    if (
        Int(streams.dim(1)) != IHC_FUSED_HC
        or Int(streams.dim(2)) != hidden
        or Int(normed.dim(0)) != rows
        or Int(normed.dim(1)) != hidden
        or Int(gates.dim(0)) != rows
        or Int(gates.dim(1)) != num_mix
        or Int(weight.dim(0)) != num_mix
        or Int(weight.dim(1)) != IHC_FUSED_HC * hidden
        or Int(base.dim(0)) != num_mix
        or Int(scale.dim(0)) != num_mix // IHC_FUSED_HC
        or Int(gamma.dim(0)) != hidden
    ):
        raise Error("ihc_fused: a shape disagrees with its op")
    comptime if write_back:
        if (
            Int(y.dim(0)) != rows
            or Int(y.dim(1)) != hidden
            or Int(prev_gates.dim(0)) != rows
            or Int(prev_gates.dim(1)) < 2 * IHC_FUSED_HC
            or Int(new_streams.dim(0)) != rows
            or Int(new_streams.dim(1)) != IHC_FUSED_HC
            or Int(new_streams.dim(2)) != hidden
        ):
            raise Error("ihc_fused: a write-back shape disagrees with its op")
    if rows == 0:
        return

    comptime smem = ihc_fused_smem_offsets[hidden, num_mix, cluster]()[6]
    comptime kernel = ihc_fused_kernel[
        hidden, num_mix, cluster, write_back, min_ctas
    ]
    with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
        "hyper_connection.ihc.pre_fused", task_id=Int(context.device().id)
    ):
        context.enqueue_function[kernel](
            new_streams.unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            normed.unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            gates.unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            streams.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            y.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            prev_gates.unsafe_ptr()
            .unsafe_offset(IHC_FUSED_HC)
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            Int32(prev_gates.dim(1)),
            weight.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            base.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            scale.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            gamma.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            Int32(rows),
            hc_magnitude,
            hc_eps,
            rms_eps,
            norm_eps,
            grid_dim=ceildiv(rows, IHC_FUSED_TILE) * cluster,
            block_dim=IHC_FUSED_THREADS,
            # A cluster past 8 CTAs (12 at hidden 3072) is non-portable. It
            # needs no attribute here: the driver sets
            # NON_PORTABLE_CLUSTER_SIZE_ALLOWED on every function it loads.
            cluster_dim=Optional(Dim(cluster, 1, 1)),
            shared_mem_bytes=smem,
            func_attribute=FuncAttribute.MAX_DYNAMIC_SHARED_SIZE_BYTES(
                UInt32(smem)
            ),
            attributes=pdl_launch_attributes(PDLLevel.ON),
        )


comptime IHC_FUSED_DECODE_ROWS = 512
"""Rows up to which `ihc_fused_pre` takes the narrowest slices per CTA."""


def ihc_fused_pre[
    hidden: Int,
    num_mix: Int,
    write_back: Bool,
](
    new_streams: TileTensor[mut=True, ...],
    normed: TileTensor[mut=True, ...],
    gates: TileTensor[mut=True, .float32, ...],
    streams: TileTensor[mut=False, ...],
    y: TileTensor[mut=False, ...],
    prev_gates: TileTensor[mut=False, .float32, ...],
    weight: TileTensor[mut=False, .float32, ...],
    base: TileTensor[mut=False, .float32, ...],
    scale: TileTensor[mut=False, .float32, ...],
    gamma: TileTensor[mut=False, ...],
    hc_magnitude: Float32,
    hc_eps: Float32,
    rms_eps: Float32,
    norm_eps: Float32,
    context: DeviceContext,
) raises:
    """Runs `ihc_fused` with the cluster width that suits the row count.

    Up to `IHC_FUSED_DECODE_ROWS` rows (a decode step, a verify step) a
    cluster takes `hidden / 256` CTAs, so each CTA has 1,024 columns of the
    projection and the latency chain is the shortest. Past that the launch is
    bandwidth-bound and a cluster takes `hidden / 512` CTAs (when it divides),
    which leaves room for two CTAs an SM. Both add the float32 partials in
    the same order (see the module), so a token's results do not depend on
    the row count.

    Parameters:
        hidden: Width of one stream.
        num_mix: Gate logits per token, `hc_mult` or `2 * hc_mult`.
        write_back: Whether the previous site's write-back is folded in.

    Args:
        new_streams: See `ihc_fused`.
        normed: See `ihc_fused`.
        gates: See `ihc_fused`.
        streams: See `ihc_fused`.
        y: See `ihc_fused`.
        prev_gates: See `ihc_fused`.
        weight: See `ihc_fused`.
        base: See `ihc_fused`.
        scale: See `ihc_fused`.
        gamma: See `ihc_fused`.
        hc_magnitude: Upper bound of `post`.
        hc_eps: Added to every gate.
        rms_eps: Epsilon of the streams' RMS.
        norm_eps: Epsilon of the output RMSNorm.
        context: The device context.

    Raises:
        If a shape disagrees with the parameters.
    """
    comptime narrow = hidden // _TRIP_COLS
    comptime wide = hidden // (2 * _TRIP_COLS)
    comptime assert ihc_fused_supports[
        hidden, num_mix, narrow
    ](), "ihc_fused_pre: unsupported hidden or num_mix"
    comptime if hidden % (2 * _TRIP_COLS) == 0:
        if Int(streams.dim(0)) > IHC_FUSED_DECODE_ROWS:
            ihc_fused[hidden, num_mix, wide, write_back, 2](
                new_streams,
                normed,
                gates,
                streams,
                y,
                prev_gates,
                weight,
                base,
                scale,
                gamma,
                hc_magnitude,
                hc_eps,
                rms_eps,
                norm_eps,
                context,
            )
            return
    ihc_fused[hidden, num_mix, narrow, write_back, 2](
        new_streams,
        normed,
        gates,
        streams,
        y,
        prev_gates,
        weight,
        base,
        scale,
        gamma,
        hc_magnitude,
        hc_eps,
        rms_eps,
        norm_eps,
        context,
    )
