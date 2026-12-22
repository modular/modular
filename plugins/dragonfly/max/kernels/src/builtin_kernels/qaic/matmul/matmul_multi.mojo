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
"""One-A multi-B HMX matmul: up to four GEMMs sharing `A[M, K]` run as one tile sweep, so `A` is
croutonized once per (row tile, K slice) and no barrier separates them. Caller's restrictions: `K % 32 == 0`,
geometry from `matmul_hmx_geometry[.float16, True]`, equal arguments on every thread of every core."""

from std.math import ceildiv
from qaic_max.hmx import (
    HMX_ALIGNMENT,
    QAicHMXDims,
    hmx_crouton_dims_from_flat,
    hmx_flat_dims_yd,
    HMXMatmulDims,
    hmx_crouton_matmul_16b,
    hmx_matmul_bias_init_16b,
)
from qaic_max.qshim import qshim_udma_wait
from qaic_max.sync import sync_threads
from qaic_max.target import (
    hmx_thread_id,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator

from ..tile.hmx_crouton import hmx_matmul_crouton_to_rm_16b
from .device_adapter import matmul_hmx_geometry
from .matmul_smem_alloc import (
    GENERIC_VTCM_SLACK,
    GENERIC_VTCM_TOTAL,
    HmxTileDescriptors,
    _A_CHUNK_ROWS,
)
from qaic_max.dma import DMAOps
from .matmul_universal_impl import (
    CONVERT_REPLICATION,
    NUM_HVX,
    NUM_CROUTON_HVX,
    _croutonize_a_tile_generic,
    _croutonize_b_tile_generic,
    _dma_a_tile_generic,
    _dma_b,
    _decompress_mxfp6_b_tile_generic,
    _raw_lane,
)

comptime MULTI_MAX_SEGS: Int = 4
"""Segments one multi sweep takes."""

comptime _RING: Int = 4
comptime _SIMD_W: Int = 64
comptime _BIAS_RESERVE: Int = HMX_ALIGNMENT

comptime _U8P = Pointer[UInt8, MutUnsafeAnyOrigin]


struct MultiSegs:
    """The segments of a multi sweep: weight, output, columns and format of
    each, and (set by `with_geometry`) the n-tile count of each."""

    @__allow_legacy_any_origin_fields
    var b0: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var b1: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var b2: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var b3: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var c0: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var c1: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var c2: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var c3: Pointer[UInt8, MutUnsafeAnyOrigin]
    var n0: Int
    var n1: Int
    var n2: Int
    var n3: Int
    var mx0: Int
    var mx1: Int
    var mx2: Int
    var mx3: Int
    var nt0: Int
    var nt1: Int
    var nt2: Int
    var nt3: Int

    def __init__(
        out self,
        b0: Pointer[UInt8, MutUnsafeAnyOrigin],
        c0: Pointer[UInt8, MutUnsafeAnyOrigin],
        n0: Int,
        mx0: Int,
        b1: Pointer[UInt8, MutUnsafeAnyOrigin],
        c1: Pointer[UInt8, MutUnsafeAnyOrigin],
        n1: Int,
        mx1: Int,
        b2: Pointer[UInt8, MutUnsafeAnyOrigin],
        c2: Pointer[UInt8, MutUnsafeAnyOrigin],
        n2: Int,
        mx2: Int,
        b3: Pointer[UInt8, MutUnsafeAnyOrigin],
        c3: Pointer[UInt8, MutUnsafeAnyOrigin],
        n3: Int,
        mx3: Int,
        nt0: Int = 0,
        nt1: Int = 0,
        nt2: Int = 0,
        nt3: Int = 0,
    ):
        """Builds the segments; an unused one has `n == 0`, `mx` is 1 for an MXFP8 fixed grid and 0 for
        raw fp16 `[N, K]` rows, and `nt` are the n-tile counts filled by `with_geometry`.
        """
        self.b0 = b0
        self.b1 = b1
        self.b2 = b2
        self.b3 = b3
        self.c0 = c0
        self.c1 = c1
        self.c2 = c2
        self.c3 = c3
        self.n0 = n0
        self.n1 = n1
        self.n2 = n2
        self.n3 = n3
        self.mx0 = mx0
        self.mx1 = mx1
        self.mx2 = mx2
        self.mx3 = mx3
        self.nt0 = nt0
        self.nt1 = nt1
        self.nt2 = nt2
        self.nt3 = nt3

    @always_inline
    def total_n_pad(self) -> Int:
        """The summed columns, each segment padded to 32."""
        return (
            ceildiv(self.n0, 32) * 32
            + ceildiv(self.n1, 32) * 32
            + ceildiv(self.n2, 32) * 32
            + ceildiv(self.n3, 32) * 32
        )

    @always_inline
    def with_geometry(self, nc: Int) -> Self:
        """The same segments with their n-tile counts for tile width `nc`."""
        return Self(
            self.b0,
            self.c0,
            self.n0,
            self.mx0,
            self.b1,
            self.c1,
            self.n1,
            self.mx1,
            self.b2,
            self.c2,
            self.n2,
            self.mx2,
            self.b3,
            self.c3,
            self.n3,
            self.mx3,
            ceildiv(ceildiv(self.n0, 32) * 32, nc),
            ceildiv(ceildiv(self.n1, 32) * 32, nc),
            ceildiv(ceildiv(self.n2, 32) * 32, nc),
            ceildiv(ceildiv(self.n3, 32) * 32, nc),
        )

    @always_inline
    def total_tiles(self) -> Int:
        """The summed n-tile counts."""
        return self.nt0 + self.nt1 + self.nt2 + self.nt3

    @always_inline
    def locate(self, v: Int) -> Tuple[Int, Int]:
        """Segment and segment-local n-tile of virtual n-tile `v`."""
        var r = v
        if r < self.nt0:
            return (0, r)
        r -= self.nt0
        if r < self.nt1:
            return (1, r)
        r -= self.nt1
        if r < self.nt2:
            return (2, r)
        r -= self.nt2
        return (3, r)

    @always_inline
    def b(self, s: Int) -> Pointer[UInt8, MutUnsafeAnyOrigin]:
        """Segment `s` weight."""
        if s == 0:
            return self.b0
        if s == 1:
            return self.b1
        if s == 2:
            return self.b2
        return self.b3

    @always_inline
    def c(self, s: Int) -> Pointer[UInt8, MutUnsafeAnyOrigin]:
        """Segment `s` output."""
        if s == 0:
            return self.c0
        if s == 1:
            return self.c1
        if s == 2:
            return self.c2
        return self.c3

    @always_inline
    def n(self, s: Int) -> Int:
        """Segment `s` columns."""
        if s == 0:
            return self.n0
        if s == 1:
            return self.n1
        if s == 2:
            return self.n2
        return self.n3

    @always_inline
    def is_mx(self, s: Int) -> Bool:
        """Whether segment `s` is a MXFP8 grid."""
        if s == 0:
            return self.mx0 != 0
        if s == 1:
            return self.mx1 != 0
        if s == 2:
            return self.mx2 != 0
        return self.mx3 != 0


struct MultiVtcm:
    """Per-core VTCM of the multi sweep: `MatmulGenericVtcm` with a second B crouton and a second HMX
    landing pad, laid out as bias reserve, A raw+crouton, four raw B lanes, two B croutons, two pads and
    `batch` accumulators."""

    @__allow_legacy_any_origin_fields
    var Ac_raw: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var Ac_crouton: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var Bc_raw0: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var Bc_raw1: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var Bc_raw2: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var Bc_raw3: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var Bc_cr0: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var Bc_cr1: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var Cc0: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var Cc1: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var Cc_out: Pointer[UInt8, MutUnsafeAnyOrigin]
    var cc_stride: Int
    var ac_chunk_flat: QAicHMXDims
    var ac_chunk_cr: QAicHMXDims

    def __init__(out self, mc: Int, kc: Int, nc: Int, batch_size: Int):
        """Allocates the regions in the order of the layout above: `mc` x `kc` A tiles, `kc` x `nc` B
        tiles, `batch_size` accumulator slots."""
        var vtcm = VTCMAllocator[DefaultAlignment=HMX_ALIGNMENT]()
        var ac_bytes = mc * kc * 2
        var bc_bytes = kc * nc * 2
        var cc_bytes = mc * nc * 2
        _ = vtcm.alloc(_BIAS_RESERVE)
        self.Ac_raw = vtcm.alloc(ac_bytes)
        self.Ac_crouton = vtcm.alloc(ac_bytes)
        self.Bc_raw0 = vtcm.alloc(bc_bytes)
        self.Bc_raw1 = vtcm.alloc(bc_bytes)
        self.Bc_raw2 = vtcm.alloc(bc_bytes)
        self.Bc_raw3 = vtcm.alloc(bc_bytes)
        self.Bc_cr0 = vtcm.alloc(bc_bytes)
        self.Bc_cr1 = vtcm.alloc(bc_bytes)
        self.Cc0 = vtcm.alloc(cc_bytes)
        self.Cc1 = vtcm.alloc(cc_bytes)
        var bs = batch_size
        if bs < 1:
            bs = 1
        self.Cc_out = vtcm.alloc(cc_bytes * bs)
        self.cc_stride = cc_bytes
        var desc = HmxTileDescriptors(mc, kc, nc)
        self.ac_chunk_flat = desc.ac_chunk_flat
        self.ac_chunk_cr = desc.ac_chunk_cr

    @always_inline
    def cc_out(self, i: Int) -> Pointer[UInt8, MutUnsafeAnyOrigin]:
        """Accumulator slot `i`."""
        return self.Cc_out.unsafe_offset(i * self.cc_stride)

    @always_inline
    def bc(self, parity: Int) -> Pointer[UInt8, MutUnsafeAnyOrigin]:
        """B crouton `parity`."""
        if parity == 0:
            return self.Bc_cr0
        return self.Bc_cr1

    @always_inline
    def cc(self, parity: Int) -> Pointer[UInt8, MutUnsafeAnyOrigin]:
        """HMX landing pad `parity`."""
        if parity == 0:
            return self.Cc0
        return self.Cc1


@always_inline
def _multi_batch_size(mc: Int, kc: Int, nc: Int) -> Int:
    """Accumulator slots that fit beside the fixed buffers of `MultiVtcm`
    (may be below 1: the caller then narrows `mc`)."""
    var budget = GENERIC_VTCM_TOTAL - GENERIC_VTCM_SLACK
    var fixed = _BIAS_RESERVE + 4 * mc * kc + 12 * kc * nc + 4 * mc * nc
    return (budget - fixed) // (2 * mc * nc)


@always_inline
def _multi_dma_b(
    is_hmx: Bool,
    thread_id: UInt32,
    segs: MultiSegs,
    vtcm: MultiVtcm,
    seq: Int,
    count: Int,
    v_start: Int,
    kc: Int,
    nc: Int,
    k_real: Int,
    num_k_tiles: Int,
    k_rot: Int,
) -> UInt32:
    """Submits tile `seq` of the batch's (k, tile) sequence into ring lane
    `seq % 4`, from its segment's weight (MXFP8 grid or raw rows)."""
    var k, gi = divmod(seq, count)
    k += k_rot
    if k >= num_k_tiles:
        k -= num_k_tiles
    var s, nloc = segs.locate(v_start + gi)
    var dst = _raw_lane(
        vtcm.Bc_raw0, vtcm.Bc_raw1, vtcm.Bc_raw2, vtcm.Bc_raw3, seq % _RING
    )
    if segs.is_mx(s):
        return _dma_b[True, False, False, True, False, True](
            is_hmx,
            thread_id,
            segs.b(s),
            k,
            nloc,
            kc,
            nc,
            k_real,
            segs.n(s),
            dst,
            0,
        )
    return _dma_b[True, False](
        is_hmx,
        thread_id,
        segs.b(s),
        k,
        nloc,
        kc,
        nc,
        k_real,
        segs.n(s),
        dst,
        0,
    )


@inline(.never)
def _multi_decode(
    is_hmx: Bool,
    thread_id: UInt32,
    segs: MultiSegs,
    vtcm: MultiVtcm,
    seq: Int,
    count: Int,
    v_start: Int,
    kc: Int,
    nc: Int,
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
):
    """HVX: expands ring lane `seq % 4` (tile `seq` of the batch) into the B
    crouton `dst`: MXFP8 decode or the fp16 croutonize shuffle. No barrier
    inside (K has no tail)."""
    var gi = seq % count
    var s, nloc = segs.locate(v_start + gi)
    var n_pad = ceildiv(segs.n(s), 32) * 32
    var nc_curr = min(n_pad - nloc * nc, nc)
    var lane = _raw_lane(
        vtcm.Bc_raw0, vtcm.Bc_raw1, vtcm.Bc_raw2, vtcm.Bc_raw3, seq % _RING
    )
    if segs.is_mx(s):
        _decompress_mxfp6_b_tile_generic[False, True](
            thread_id, lane, dst, kc, nc_curr
        )
    else:
        var bc_wt = QAicHMXDims(
            n_dim=Int32(1),
            x_dim=Int32(kc),
            y_dim=Int32(nc_curr),
            d_dim=Int32(0),
            elem_size=Int32(0),
        )
        _croutonize_b_tile_generic[True](
            is_hmx, thread_id, lane, dst, bc_wt, kc, nc_curr
        )


@inline(.never)
def _multi_fold(
    thread_id: UInt32,
    src: Pointer[UInt8, MutUnsafeAnyOrigin],
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
    total_chunks: Int,
    first: Bool,
):
    """HVX: `dst = src` (first K slice) or `dst += src`, fp16, 64 elements a
    vector, the chunks dealt round-robin over the HVX threads."""
    if thread_id >= UInt32(NUM_HVX):
        return
    var s = src.unsafe_bitcast[Float16]()
    var d = dst.unsafe_bitcast[Float16]()
    if first:
        for chunk in range(Int(thread_id), total_chunks, NUM_HVX):
            var off = chunk * _SIMD_W
            (d.unsafe_offset(off)).unsafe_store(
                s.unsafe_offset(off).unsafe_load[width=_SIMD_W]()
            )
    else:
        for chunk in range(Int(thread_id), total_chunks, NUM_HVX):
            var off = chunk * _SIMD_W
            (d.unsafe_offset(off)).unsafe_store(
                d.unsafe_offset(off).unsafe_load[width=_SIMD_W]()
                + s.unsafe_offset(off).unsafe_load[width=_SIMD_W]()
            )


@inline(.never)
def _multi_finalize(
    vtcm: MultiVtcm,
    slot: Int,
    mc_curr: Int,
    nc_curr: Int,
    thread_id: UInt32,
):
    """Unpacks accumulator `slot` to row-major in landing pad 0."""
    var cc_flat_tile = hmx_flat_dims_yd(mc_curr, nc_curr)
    var cc_cr_tile = hmx_crouton_dims_from_flat(cc_flat_tile)
    if thread_id < UInt32(NUM_CROUTON_HVX):
        comptime for rep in range(CONVERT_REPLICATION):
            var eff_tid = Int32(Int(thread_id) + rep * NUM_CROUTON_HVX)
            _ = hmx_matmul_crouton_to_rm_16b(
                vtcm.Cc0,
                vtcm.cc_out(slot),
                Pointer(to=cc_flat_tile).unsafe_bitcast[UInt8](),
                Pointer(to=cc_cr_tile).unsafe_bitcast[UInt8](),
                eff_tid,
            )
    sync_threads(thread_id)


@inline(.never)
def _multi_store(
    cc: Pointer[UInt8, MutUnsafeAnyOrigin],
    c_dev: Pointer[UInt8, MutUnsafeAnyOrigin],
    row_base: Int,
    col_start: Int,
    mc_write: Int,
    nc_real: Int,
    nc_curr: Int,
    n_real: Int,
    thread_id: UInt32,
    is_hmx: Bool,
):
    """DMAs the row-major tile in `cc` to its segment's `C` and waits."""
    if mc_write > 0 and nc_real > 0:
        if is_hmx:
            var h_c = DMAOps.submit_2d(
                thread_id,
                cc,
                c_dev.unsafe_offset((row_base * n_real + col_start) * 2),
                UInt32(mc_write),
                UInt32(nc_real * 2),
                UInt32(n_real * 2),
                UInt32(nc_curr * 2),
                0,
            )
            _ = qshim_udma_wait(h_c)
    sync_threads(thread_id)


@inline(.always)
def _multi_batch(
    vtcm: MultiVtcm,
    segs: MultiSegs,
    a_dev: Pointer[UInt8, MutUnsafeAnyOrigin],
    m_idx: Int,
    v_start: Int,
    count: Int,
    mc: Int,
    kc: Int,
    nc: Int,
    num_k_tiles: Int,
    m_real: Int,
    k_real: Int,
    m_pad: Int,
    thread_id: UInt32,
    is_hmx: Bool,
    k_rot: Int,
    nk_slots: Int,
):
    """The k-loop over `count` virtual n-tiles of row tile `m_idx`: A is
    croutonized once per K slice; tile `j` multiplies while HVX decodes `j +
    1` and folds `j - 1`."""
    var row_base = m_idx * mc
    var mc_curr = min(m_pad - row_base, mc)
    var mc_rows = min(m_real - row_base, mc_curr)
    if mc_rows < 0:
        mc_rows = 0
    var n_chunks = mc_curr // _A_CHUNK_ROWS
    var total_tiles = num_k_tiles * count
    var rotated = nk_slots > 1

    var h_a: UInt32 = 0
    var h_b1: UInt32 = 0
    var h_b2: UInt32 = 0
    if is_hmx:
        h_a = _dma_a_tile_generic(
            thread_id, a_dev, vtcm.Ac_raw, row_base, k_rot, mc_rows, kc, k_real
        )
        var h_b0 = _multi_dma_b(
            is_hmx,
            thread_id,
            segs,
            vtcm,
            0,
            count,
            v_start,
            kc,
            nc,
            k_real,
            num_k_tiles,
            k_rot,
        )
        if total_tiles > 1:
            h_b1 = _multi_dma_b(
                is_hmx,
                thread_id,
                segs,
                vtcm,
                1,
                count,
                v_start,
                kc,
                nc,
                k_real,
                num_k_tiles,
                k_rot,
            )
        _ = qshim_udma_wait(h_b0)
    sync_threads(thread_id)
    # Tile 0's B crouton, then tile 1's raw lane landed for step 0's decode.
    _multi_decode(
        is_hmx, thread_id, segs, vtcm, 0, count, v_start, kc, nc, vtcm.bc(0)
    )
    if is_hmx and total_tiles > 1:
        _ = qshim_udma_wait(h_b1)
    sync_threads(thread_id)

    for ks in range(num_k_tiles):
        var k = ks + k_rot
        if k >= num_k_tiles:
            k -= num_k_tiles
        if is_hmx:
            _ = qshim_udma_wait(h_a)
        sync_threads(thread_id)
        _croutonize_a_tile_generic(
            thread_id,
            vtcm.Ac_raw,
            vtcm.Ac_crouton,
            vtcm.ac_chunk_cr,
            vtcm.ac_chunk_flat,
            kc,
            n_chunks,
        )
        sync_threads(thread_id)

        for gi in range(count):
            var j = ks * count + gi
            var has_b2 = j + 2 < total_tiles
            if is_hmx:
                if has_b2:
                    h_b2 = _multi_dma_b(
                        is_hmx,
                        thread_id,
                        segs,
                        vtcm,
                        j + 2,
                        count,
                        v_start,
                        kc,
                        nc,
                        k_real,
                        num_k_tiles,
                        k_rot,
                    )
                if ks + 1 < num_k_tiles and gi == max(count - 2, 0):
                    var k_next = k + 1
                    if k_next == num_k_tiles:
                        k_next = 0
                    h_a = _dma_a_tile_generic(
                        thread_id,
                        a_dev,
                        vtcm.Ac_raw,
                        row_base,
                        k_next,
                        mc_rows,
                        kc,
                        k_real,
                    )
            # HVX: next tile's B crouton, and the previous tile's fold (the
            # last tile of a K slice is folded after the sweep).
            if j + 1 < total_tiles:
                _multi_decode(
                    is_hmx,
                    thread_id,
                    segs,
                    vtcm,
                    j + 1,
                    count,
                    v_start,
                    kc,
                    nc,
                    vtcm.bc((j + 1) % 2),
                )
            if not rotated and gi >= 1:
                var s_prev, nloc_prev = segs.locate(v_start + gi - 1)
                var n_pad_prev = ceildiv(segs.n(s_prev), 32) * 32
                var nc_prev = min(n_pad_prev - nloc_prev * nc, nc)
                _multi_fold(
                    thread_id,
                    vtcm.cc((j - 1) % 2),
                    vtcm.cc_out(gi - 1),
                    (mc_curr * nc_prev) // _SIMD_W,
                    ks == 0,
                )

            # HMX: tile j.
            if is_hmx:
                var s_cur, nloc_cur = segs.locate(v_start + gi)
                var n_pad_cur = ceildiv(segs.n(s_cur), 32) * 32
                var nc_curr = min(n_pad_cur - nloc_cur * nc, nc)
                var c_dst = vtcm.cc(j % 2)
                if rotated:
                    c_dst = vtcm.cc_out(gi * nk_slots + k)
                _ = hmx_matmul_bias_init_16b()
                var dims = HMXMatmulDims(mc_curr, nc_curr, kc)
                _ = hmx_crouton_matmul_16b(
                    c_dst,
                    vtcm.Ac_crouton,
                    vtcm.bc(j % 2),
                    Pointer(to=dims),
                    clear_acc=True,
                    write_dst=True,
                )
                if has_b2:
                    _ = qshim_udma_wait(h_b2)
            sync_threads(thread_id)

        # The K slice's last tile.
        if not rotated:
            var jl = ks * count + count - 1
            var s_l, nloc_l = segs.locate(v_start + count - 1)
            var n_pad_l = ceildiv(segs.n(s_l), 32) * 32
            var nc_l = min(n_pad_l - nloc_l * nc, nc)
            _multi_fold(
                thread_id,
                vtcm.cc(jl % 2),
                vtcm.cc_out(count - 1),
                (mc_curr * nc_l) // _SIMD_W,
                ks == 0,
            )
            sync_threads(thread_id)

    # Rotated K slices: sum each tile's per-slice products in k order.
    if rotated:
        if thread_id < UInt32(NUM_HVX):
            for gi in range(count):
                var s_r, nloc_r = segs.locate(v_start + gi)
                var n_pad_r = ceildiv(segs.n(s_r), 32) * 32
                var nc_r = min(n_pad_r - nloc_r * nc, nc)
                var total_chunks = (mc_curr * nc_r) // _SIMD_W
                var out_ptr = vtcm.cc_out(gi * nk_slots).unsafe_bitcast[
                    Float16
                ]()
                for kk in range(1, num_k_tiles):
                    var part = vtcm.cc_out(gi * nk_slots + kk).unsafe_bitcast[
                        Float16
                    ]()
                    for chunk in range(Int(thread_id), total_chunks, NUM_HVX):
                        var off = chunk * _SIMD_W
                        (out_ptr.unsafe_offset(off)).unsafe_store(
                            out_ptr.unsafe_offset(off).unsafe_load[
                                width=_SIMD_W
                            ]()
                            + part.unsafe_offset(off).unsafe_load[
                                width=_SIMD_W
                            ]()
                        )
        sync_threads(thread_id)


@inline(.never)
def matmul_hmx_multi_stage[
    num_cores: Int, spread: Bool = False
](
    segs_in: MultiSegs,
    a_dev: Pointer[UInt8, MutUnsafeAnyOrigin],
    m_real: Int,
    k_real: Int,
):
    """`C_s[M, N_s] = A[M, K] @ B_s^T` for every segment `s` of `segs_in`, as
    one tile sweep over the cores; `spread` narrows tiles to use idle cores."""
    var cores = min(num_cores, Int(npu_num_cores()))
    var nsp_id = Int(npu_core_idx())
    var thread_id = UInt32(npu_thread_idx())
    var is_hmx = thread_id == UInt32(hmx_thread_id())

    var g = matmul_hmx_geometry[.float16, True](
        m_real, k_real, segs_in.total_n_pad(), cores if spread else 1
    )
    var m_pad = Int(g.M_pad)
    var mc = Int(g.MC)
    var kc = Int(g.KC)
    var nc = Int(g.NC)
    var segs = segs_in.with_geometry(nc)
    var t_cols = segs.total_tiles()
    var num_k_tiles = ceildiv(Int(g.K_pad), kc)

    # Narrow the row tile until one accumulator fits beside the double
    # buffers.
    while mc > 32 and _multi_batch_size(mc, kc, nc) < 1:
        mc -= 32
    debug_assert[assert_mode="safe"](
        _multi_batch_size(mc, kc, nc) >= 1,
        "matmul_hmx_multi_stage: one tile does not fit the VTCM",
    )
    var num_m_tiles = ceildiv(m_pad, mc)
    var slots = _multi_batch_size(mc, kc, nc)
    if slots < 1:
        slots = 1
    var batch_cap = min(slots, t_cols)
    if batch_cap < 1:
        batch_cap = 1
    var total_output_tiles = num_m_tiles * t_cols
    var tiles_per_nsp = ceildiv(total_output_tiles, cores)

    var nk_slots = 1
    var k_rot = 0
    if (
        cores > 1
        and num_k_tiles > 1
        and slots // num_k_tiles >= min(batch_cap, tiles_per_nsp)
    ):
        nk_slots = num_k_tiles
        k_rot = nsp_id % num_k_tiles
        batch_cap = min(slots // num_k_tiles, t_cols)
    var vtcm = MultiVtcm(mc, kc, nc, batch_cap * nk_slots)

    var block_start = nsp_id * tiles_per_nsp
    var block_end = min(block_start + tiles_per_nsp, total_output_tiles)
    var t = block_start
    while t < block_end:
        var m_idx, v_start = divmod(t, t_cols)
        var cnt = 0
        var tt = t
        while tt < block_end and cnt < batch_cap:
            if tt // t_cols != m_idx:
                break
            cnt += 1
            tt += 1
        _multi_batch(
            vtcm,
            segs,
            a_dev,
            m_idx,
            v_start,
            cnt,
            mc,
            kc,
            nc,
            num_k_tiles,
            m_real,
            k_real,
            m_pad,
            thread_id,
            is_hmx,
            k_rot,
            nk_slots,
        )
        var row_base = m_idx * mc
        var mc_curr = min(m_pad - row_base, mc)
        var mc_write = min(m_real - row_base, mc)
        for bi in range(cnt):
            var s, nloc = segs.locate(v_start + bi)
            var n_real = segs.n(s)
            var n_pad = ceildiv(n_real, 32) * 32
            var col_start = nloc * nc
            var nc_curr = min(n_pad - col_start, nc)
            var nc_real = min(n_real - col_start, nc_curr)
            _multi_finalize(vtcm, bi * nk_slots, mc_curr, nc_curr, thread_id)
            _multi_store(
                vtcm.Cc0,
                segs.c(s),
                row_base,
                col_start,
                mc_write,
                nc_real,
                nc_curr,
                n_real,
                thread_id,
                is_hmx,
            )
        t += cnt


@inline(.never)
def matmul_hmx_single_pipe_stage[
    num_cores: Int
](
    c: Pointer[UInt8, MutUnsafeAnyOrigin],
    a: Pointer[UInt8, MutUnsafeAnyOrigin],
    w: Pointer[UInt8, MutUnsafeAnyOrigin],
    m_real: Int,
    k_real: Int,
    n_real: Int,
):
    """`c[M, N] = a[M, K] @ w^T` for an MXFP8 grid `w` as one segment of the multi sweep, so its B
    decode is pipelined with the HMX matmul; `k_real` is a multiple of 32."""
    matmul_hmx_multi_stage[num_cores](
        MultiSegs(w, c, n_real, 1, w, c, 0, 1, w, c, 0, 1, w, c, 0, 1),
        a,
        m_real,
        k_real,
    )
