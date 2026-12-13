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

"""Checks and benchmarks the single-node NVIDIA P2P small EP path on 4xB200."""

from std.math import ceildiv
from std.memory.alloc import unsafe_alloc
from std.random import randn, random_si64, seed
from std.sys import size_of
from std.time import perf_counter_ns

from comm.sync import enable_p2p
from layout import Coord, Idx, TileTensor, row_major
from linalg.fp4_utils import (
    MXFP8_SF_VECTOR_SIZE,
    SF_ATOM_K,
    SF_ATOM_M,
    SF_MN_GROUP_SIZE,
)
from max.algorithm import sync_parallelize
from max.gpu.host import DeviceBuffer, DeviceContext
from shmem.ep import ep_fused_combine_kernel_api, ep_fused_dispatch_kernel_api
from shmem.ep_comm import (
    EP_P2P_SMALL_NV_DISPATCH_BYTES,
    EP_P2P_SMALL_NV_MAX_TOKENS,
    EP_P2P_SMALL_WORDS,
    EPLocalSyncCounters,
    NVBlockScaledTokenFormat,
    ep_dispatch_recv_size,
    ep_p2p_combine_header_bytes,
    ep_p2p_dispatch_header_bytes,
)
from std.testing import assert_equal, assert_true
from std.utils import StaticTuple
from structured_kernels.trace_buf import GmemTrace, NullTrace, TraceBuf

comptime WORLD = 4
comptime HIDDEN = 5120
comptime TOP_K = 6
comptime N_EXPERTS = 384
comptime N_LOCAL = N_EXPERTS // WORLD
comptime MAX_TOK = 512
comptime MAX_RECV = WORLD * TOP_K * MAX_TOK
comptime N_SF_ATOMS_K = HIDDEN // MXFP8_SF_VECTOR_SIZE // SF_ATOM_K
comptime MAX_SCALE_BLOCKS = ceildiv(MAX_RECV, SF_MN_GROUP_SIZE) + N_LOCAL
comptime SCALE_ELEMS = (
    MAX_SCALE_BLOCKS * N_SF_ATOMS_K * SF_ATOM_M[0] * SF_ATOM_M[1] * SF_ATOM_K
)

comptime D_HDR = ep_p2p_dispatch_header_bytes[
    N_EXPERTS, WORLD, MAX_TOK, TOP_K, True
]()
comptime C_HDR = ep_p2p_combine_header_bytes[
    N_EXPERTS, WORLD, MAX_TOK, TOP_K, True
]()
comptime COUNTER_WORDS = (
    EPLocalSyncCounters[N_EXPERTS].total_size() + EP_P2P_SMALL_WORDS
)
comptime OutTokensLayout = type_of(row_major((Idx[MAX_RECV], Idx[HIDDEN])))
comptime ScalesOffsetLayout = type_of(row_major[N_LOCAL]())
comptime MSG_BYTES = NVBlockScaledTokenFormat[
    quant_dtype=.float8_e4m3fn,
    scales_dtype=.float8_e8m0fnu,
    output_layout=OutTokensLayout,
    scales_offset_layout=ScalesOffsetLayout,
    HIDDEN,
    TOP_K,
].msg_size()
comptime COMBINE_MSG_BYTES = HIDDEN * size_of[BFloat16]()
comptime SCALE_POISON = 0x55
comptime WARMUP_ITERS = 20
comptime TRACE_SLOTS = 12
comptime Inputs = Tuple[
    List[DeviceBuffer[.bfloat16]],
    List[DeviceBuffer[.int32]],
    List[DeviceBuffer[.float32]],
]


struct Rank:
    var out_tokens: DeviceBuffer[.float8_e4m3fn]
    var out_scales: DeviceBuffer[.float8_e8m0fnu]
    var row_offsets: DeviceBuffer[.uint32]
    var scales_offsets: DeviceBuffer[.uint32]
    var expert_ids: DeviceBuffer[.int32]
    var src_info: DeviceBuffer[.int32]
    var expert_out: DeviceBuffer[.bfloat16]
    var combined: DeviceBuffer[.bfloat16]
    var counters: DeviceBuffer[.int32]
    var d_send: DeviceBuffer[.uint8]
    var d_recv: DeviceBuffer[.uint8]
    var d_count: DeviceBuffer[.uint64]
    var c_send: DeviceBuffer[.uint8]
    var c_recv: DeviceBuffer[.uint8]
    var c_count: DeviceBuffer[.uint64]

    def __init__(out self, ctx: DeviceContext, with_hdr: Bool) raises:
        self.out_tokens = ctx.enqueue_create_buffer[.float8_e4m3fn](
            MAX_RECV * HIDDEN
        )
        ctx.enqueue_memset(self.out_tokens, 0)
        self.out_scales = ctx.enqueue_create_buffer[.float8_e8m0fnu](
            SCALE_ELEMS
        )
        ctx.enqueue_memset(self.out_scales, SCALE_POISON)
        self.row_offsets = ctx.enqueue_create_buffer[.uint32](N_LOCAL + 1)
        ctx.enqueue_memset(self.row_offsets, UInt32(0))
        self.scales_offsets = ctx.enqueue_create_buffer[.uint32](N_LOCAL)
        ctx.enqueue_memset(self.scales_offsets, UInt32(0))
        self.expert_ids = ctx.enqueue_create_buffer[.int32](N_LOCAL)
        ctx.enqueue_memset(self.expert_ids, Int32(0))
        self.src_info = ctx.enqueue_create_buffer[.int32](MAX_RECV * 2)
        ctx.enqueue_memset(self.src_info, Int32(0))
        self.expert_out = ctx.enqueue_create_buffer[.bfloat16](
            MAX_RECV * HIDDEN
        )
        self.expert_out.enqueue_fill(0)
        self.combined = ctx.enqueue_create_buffer[.bfloat16](MAX_TOK * HIDDEN)
        self.combined.enqueue_fill(0)
        self.counters = ctx.enqueue_create_buffer[.int32](COUNTER_WORDS)
        ctx.enqueue_memset(self.counters, Int32(0))

        var d_hdr = D_HDR if with_hdr else 0
        var c_hdr = C_HDR if with_hdr else 0
        self.d_send = ctx.enqueue_create_buffer[.uint8](MAX_TOK * MSG_BYTES)
        self.d_recv = ctx.enqueue_create_buffer[.uint8](
            d_hdr
            + ep_dispatch_recv_size(
                n_experts=N_EXPERTS,
                n_ranks=WORLD,
                max_tokens_per_rank=MAX_TOK,
                msg_bytes=MSG_BYTES,
                token_recv=True,
            )
        )
        ctx.enqueue_memset(self.d_recv, UInt8(0))
        self.d_count = ctx.enqueue_create_buffer[.uint64](N_EXPERTS)
        ctx.enqueue_memset(self.d_count, UInt64.max_finite)

        self.c_send = ctx.enqueue_create_buffer[.uint8](16)
        self.c_recv = ctx.enqueue_create_buffer[.uint8](
            c_hdr + TOP_K * MAX_TOK * COMBINE_MSG_BYTES
        )
        ctx.enqueue_memset(self.c_recv, UInt8(0))
        self.c_count = ctx.enqueue_create_buffer[.uint64](N_EXPERTS)
        ctx.enqueue_memset(self.c_count, UInt64.max_finite)


def make_tables(
    ranks: List[Rank], with_hdr: Bool
) -> List[MutPointer[UInt64, MutUntrackedOrigin]]:
    var out = List[MutPointer[UInt64, MutUntrackedOrigin]]()
    var d_hdr = D_HDR if with_hdr else 0
    var c_hdr = C_HDR if with_hdr else 0
    for which in range(6):
        var t = unsafe_alloc[UInt64](WORLD)
        for r in range(WORLD):
            var p: Int
            match which:
                case 0:
                    p = Int(ranks[r].d_send.unsafe_ptr())
                case 1:
                    p = Int(ranks[r].d_recv.unsafe_ptr()) + d_hdr
                case 2:
                    p = Int(ranks[r].d_count.unsafe_ptr())
                case 3:
                    p = Int(ranks[r].c_send.unsafe_ptr())
                case 4:
                    p = Int(ranks[r].c_recv.unsafe_ptr()) + c_hdr
                case _:
                    p = Int(ranks[r].c_count.unsafe_ptr())
            t.unsafe_offset(r)[] = UInt64(p)
        out.append(t)
    return out^


def _sf_offset_host(scale_row: Int, atom: Int) -> Int:
    var block = scale_row // SF_MN_GROUP_SIZE
    var u = scale_row % SF_MN_GROUP_SIZE
    var u_hi = u // SF_ATOM_M[0]
    var u_lo = u % SF_ATOM_M[0]
    return (
        (block * N_SF_ATOMS_K + atom)
        * (SF_ATOM_M[0] * SF_ATOM_M[1] * SF_ATOM_K)
        + u_lo * (SF_ATOM_M[1] * SF_ATOM_K)
        + u_hi * SF_ATOM_K
    )


def _device_view[
    view_dtype: DType
](ctx: DeviceContext, buf: DeviceBuffer, size: Int) raises -> DeviceBuffer[
    view_dtype
]:
    return DeviceBuffer[view_dtype](
        ctx,
        buf.unsafe_ptr().unsafe_bitcast[Scalar[view_dtype]](),
        size,
        owning=False,
    )


def _worst_us_per_iter(times_ns: List[Int], iters: Int) -> Float64:
    var worst = 0
    for t in times_ns:
        worst = max(worst, t)
    return Float64(worst) / Float64(iters) / 1000.0


def run_dispatch[
    enable_trace: Bool = False, TraceBufT: TraceBuf = NullTrace
](
    ctx: DeviceContext,
    rank: Rank,
    tables: List[MutPointer[UInt64, MutUntrackedOrigin]],
    in_buf: DeviceBuffer[.bfloat16],
    topk_buf: DeviceBuffer[.int32],
    n: Int,
    use_small_nv: Bool,
    trace_buf: TraceBufT = NullTrace(),
) raises:
    comptime ptrs_layout = row_major[WORLD]()
    var out_tokens = TileTensor(
        rank.out_tokens.unsafe_ptr(), row_major((Idx[MAX_RECV], Idx[HIDDEN]))
    )
    var out_scales = TileTensor(
        rank.out_scales.unsafe_ptr(),
        row_major(
            (
                Idx[MAX_SCALE_BLOCKS],
                Idx[N_SF_ATOMS_K],
                Idx[SF_ATOM_M[0]],
                Idx[SF_ATOM_M[1]],
                Idx[SF_ATOM_K],
            )
        ),
    )
    var sc_off = TileTensor(rank.scales_offsets, row_major[N_LOCAL]())
    var fmt = NVBlockScaledTokenFormat[HIDDEN, TOP_K](
        out_tokens, out_scales, sc_off, ctx
    )

    @inline(.always)
    def one_scale[dtype: DType](expert_id: Int) -> Scalar[dtype]:
        return Scalar[dtype](1.0)

    ep_fused_dispatch_kernel_api[
        N_EXPERTS,
        MAX_TOK,
        WORLD,
        1,
        False,
        use_shmem=False,
        has_input_scales=True,
        p2p_small_max_tokens=0,
        TraceBufT=TraceBufT,
        enable_trace=enable_trace,
    ](
        fmt,
        TileTensor(rank.row_offsets, row_major[N_LOCAL + 1]()),
        TileTensor(rank.expert_ids, row_major[N_LOCAL]()),
        TileTensor(rank.src_info, row_major((Idx[MAX_RECV], Idx[2]))),
        TileTensor(rank.counters, row_major[COUNTER_WORDS]()),
        TileTensor(in_buf, row_major((n, Idx[HIDDEN]))).as_imm(),
        TileTensor(topk_buf, row_major((n, Idx[TOP_K]))).as_imm(),
        TileTensor(tables[0], ptrs_layout),
        TileTensor(tables[1], ptrs_layout),
        TileTensor(tables[2], ptrs_layout),
        ctx,
        one_scale,
        p2p_small_nv_use=use_small_nv,
        trace_buf=trace_buf,
    )


def run_combine(
    ctx: DeviceContext,
    rank: Rank,
    tables: List[MutPointer[UInt64, MutUntrackedOrigin]],
    weights_buf: DeviceBuffer[.float32],
    n: Int,
) raises:
    comptime ptrs_layout = row_major[WORLD]()
    var combined_tt = TileTensor(
        MutPointer[BFloat16, MutUntrackedOrigin](
            unsafe_from_address=Int(rank.combined.unsafe_ptr())
        ),
        row_major((n, Idx[HIDDEN])),
    )
    var weights_tt = TileTensor(weights_buf, row_major((n, Idx[TOP_K])))

    @inline(.always)
    def router_weights_fn[
        width: Int
    ](token_idx: Int, topk_id: Int) {var weights_tt} -> SIMD[.float32, width]:
        return SIMD[.float32, width](weights_tt[token_idx, topk_id])

    @inline(.always)
    def store_fn[
        dtype: DType, width: SIMDLength, *, alignment: Int = 1
    ](coords: Coord, val: SIMD[dtype, width]) {var combined_tt}:
        combined_tt.store[alignment=alignment * size_of[dtype]()](
            coords, rebind[SIMD[.bfloat16, width]](val)
        )

    ep_fused_combine_kernel_api[
        HIDDEN,
        TOP_K,
        N_EXPERTS,
        MAX_TOK,
        WORLD,
        1,
        fused_shared_expert=False,
        has_router_weights=True,
        p2p_small_max_tokens=0,
    ](
        n,
        TileTensor(rank.counters, row_major[COUNTER_WORDS]()),
        TileTensor(
            rank.expert_out, row_major((Idx[MAX_RECV], Idx[HIDDEN]))
        ).as_imm(),
        TileTensor(rank.src_info, row_major((Idx[MAX_RECV], Idx[2]))).as_imm(),
        TileTensor(tables[3], ptrs_layout),
        TileTensor(tables[4], ptrs_layout),
        TileTensor(tables[5], ptrs_layout),
        ctx,
        store_fn,
        router_weights_fn,
    )


def run_step(
    ctxs: List[DeviceContext[]],
    ranks: List[Rank],
    tables: List[MutPointer[UInt64, MutUntrackedOrigin]],
    in_toks: List[DeviceBuffer[.bfloat16]],
    topks: List[DeviceBuffer[.int32]],
    weights: List[DeviceBuffer[.float32]],
    n_toks: List[Int],
    enable_small_nv: Bool,
) raises:
    var max_t = 0
    for r in range(WORLD):
        max_t = max(max_t, n_toks[r])
    var use_small = enable_small_nv and (max_t <= EP_P2P_SMALL_NV_MAX_TOKENS)

    @__allow_legacy_any_origin_fields
    def launch_d(r: Int) raises {imm}:
        run_dispatch(
            ctxs[r],
            ranks[r],
            tables,
            in_toks[r],
            topks[r],
            n_toks[r],
            use_small,
        )

    sync_parallelize(launch_d, WORLD)
    for r in range(WORLD):
        ctxs[r].synchronize()

    # Deterministic expert transform on host so combine tests routing + weighting.
    for r in range(WORLD):
        var h_ro = unsafe_alloc[UInt32](N_LOCAL + 1)
        ctxs[r].enqueue_copy(h_ro, ranks[r].row_offsets)
        ctxs[r].synchronize()
        var total = Int(h_ro.unsafe_offset(N_LOCAL)[])
        if total > 0:
            var h_q = unsafe_alloc[UInt8](total * HIDDEN)
            ctxs[r].enqueue_copy(
                h_q,
                _device_view[.uint8](
                    ctxs[r], ranks[r].out_tokens, total * HIDDEN
                ),
            )
            ctxs[r].synchronize()
            var h_out = unsafe_alloc[BFloat16](total * HIDDEN)
            for e in range(N_LOCAL):
                var beg = Int(h_ro.unsafe_offset(e)[])
                var end = Int(h_ro.unsafe_offset(e + 1)[])
                var ebias = Float32(e + 1) * 0.0625
                for row in range(beg, end):
                    var base = row * HIDDEN
                    for c in range(HIDDEN):
                        h_out.unsafe_offset(base + c)[] = BFloat16(
                            Float32(h_q.unsafe_offset(base + c)[]) * 0.01
                            + ebias
                        )
            ctxs[r].enqueue_copy(
                _device_view[.bfloat16](
                    ctxs[r], ranks[r].expert_out, total * HIDDEN
                ),
                h_out,
            )
            ctxs[r].synchronize()

    @__allow_legacy_any_origin_fields
    def launch_c(r: Int) raises {imm}:
        run_combine(ctxs[r], ranks[r], tables, weights[r], n_toks[r])

    sync_parallelize(launch_c, WORLD)
    for r in range(WORLD):
        ctxs[r].synchronize()


def verify_step(
    ctxs: List[DeviceContext[]],
    ref_ranks: List[Rank],
    nv_ranks: List[Rank],
    n_toks: List[Int],
    label: String,
) raises:
    for r in range(WORLD):
        var h_ro_ref = unsafe_alloc[UInt32](N_LOCAL + 1)
        var h_ro_nv = unsafe_alloc[UInt32](N_LOCAL + 1)
        var h_eid_ref = unsafe_alloc[Int32](N_LOCAL)
        var h_eid_nv = unsafe_alloc[Int32](N_LOCAL)
        var h_so_ref = unsafe_alloc[UInt32](N_LOCAL)
        var h_so_nv = unsafe_alloc[UInt32](N_LOCAL)
        ctxs[r].enqueue_copy(h_ro_ref, ref_ranks[r].row_offsets)
        ctxs[r].enqueue_copy(h_ro_nv, nv_ranks[r].row_offsets)
        ctxs[r].enqueue_copy(h_eid_ref, ref_ranks[r].expert_ids)
        ctxs[r].enqueue_copy(h_eid_nv, nv_ranks[r].expert_ids)
        ctxs[r].enqueue_copy(h_so_ref, ref_ranks[r].scales_offsets)
        ctxs[r].enqueue_copy(h_so_nv, nv_ranks[r].scales_offsets)
        ctxs[r].synchronize()

        for i in range(N_LOCAL + 1):
            assert_equal(
                h_ro_nv.unsafe_offset(i)[], h_ro_ref.unsafe_offset(i)[]
            )
        for i in range(N_LOCAL):
            assert_equal(
                h_eid_nv.unsafe_offset(i)[], h_eid_ref.unsafe_offset(i)[]
            )
            assert_equal(
                h_so_nv.unsafe_offset(i)[], h_so_ref.unsafe_offset(i)[]
            )

        var total = Int(h_ro_ref.unsafe_offset(N_LOCAL)[])
        if total > 0:
            var h_tok_ref = unsafe_alloc[UInt8](total * HIDDEN)
            var h_tok_nv = unsafe_alloc[UInt8](total * HIDDEN)
            ctxs[r].enqueue_copy(
                h_tok_ref,
                _device_view[.uint8](
                    ctxs[r], ref_ranks[r].out_tokens, total * HIDDEN
                ),
            )
            ctxs[r].enqueue_copy(
                h_tok_nv,
                _device_view[.uint8](
                    ctxs[r], nv_ranks[r].out_tokens, total * HIDDEN
                ),
            )
            var h_sc_ref = unsafe_alloc[UInt8](SCALE_ELEMS)
            var h_sc_nv = unsafe_alloc[UInt8](SCALE_ELEMS)
            ctxs[r].enqueue_copy(
                h_sc_ref,
                _device_view[.uint8](
                    ctxs[r], ref_ranks[r].out_scales, SCALE_ELEMS
                ),
            )
            ctxs[r].enqueue_copy(
                h_sc_nv,
                _device_view[.uint8](
                    ctxs[r], nv_ranks[r].out_scales, SCALE_ELEMS
                ),
            )
            ctxs[r].synchronize()

            for e in range(N_LOCAL):
                var beg = Int(h_ro_ref.unsafe_offset(e)[])
                var end = Int(h_ro_ref.unsafe_offset(e + 1)[])
                var cnt = end - beg
                if cnt == 0:
                    continue
                var sb = beg // SF_MN_GROUP_SIZE + Int(
                    h_so_ref.unsafe_offset(e)[]
                )
                var srow_base = sb * SF_MN_GROUP_SIZE
                var matched = List[Int](length=cnt, fill=0)
                for i in range(cnt):
                    var found = False
                    var ref_row = beg + i
                    var ref_srow = srow_base + i
                    for j in range(cnt):
                        if matched[j] != 0:
                            continue
                        var nv_row = beg + j
                        var nv_srow = srow_base + j
                        var ok = True
                        for c in range(HIDDEN):
                            if (
                                h_tok_ref.unsafe_offset(ref_row * HIDDEN + c)[]
                                != h_tok_nv.unsafe_offset(nv_row * HIDDEN + c)[]
                            ):
                                ok = False
                                break
                        if ok:
                            for a in range(N_SF_ATOMS_K):
                                var ro = _sf_offset_host(ref_srow, a)
                                var no = _sf_offset_host(nv_srow, a)
                                for b in range(SF_ATOM_K):
                                    if (
                                        h_sc_ref.unsafe_offset(ro + b)[]
                                        != h_sc_nv.unsafe_offset(no + b)[]
                                    ):
                                        ok = False
                                        break
                                if not ok:
                                    break
                        if ok:
                            matched[j] = 1
                            found = True
                            break
                    assert_true(
                        found,
                        String("mismatch ", label, " rank=", r, " e=", e),
                    )
                var tail_end = ceildiv(cnt, SF_MN_GROUP_SIZE) * SF_MN_GROUP_SIZE
                for t_row in range(cnt, tail_end):
                    var srow = srow_base + t_row
                    for a in range(N_SF_ATOMS_K):
                        var off = _sf_offset_host(srow, a)
                        for b in range(SF_ATOM_K):
                            assert_equal(
                                h_sc_nv.unsafe_offset(off + b)[], UInt8(0)
                            )

        if n_toks[r] > 0:
            var n_elems = n_toks[r] * HIDDEN
            var h_c_ref = unsafe_alloc[UInt16](n_elems)
            var h_c_nv = unsafe_alloc[UInt16](n_elems)
            ctxs[r].enqueue_copy(
                h_c_ref,
                _device_view[.uint16](ctxs[r], ref_ranks[r].combined, n_elems),
            )
            ctxs[r].enqueue_copy(
                h_c_nv,
                _device_view[.uint16](ctxs[r], nv_ranks[r].combined, n_elems),
            )
            ctxs[r].synchronize()
            for i in range(n_elems):
                assert_equal(
                    h_c_nv.unsafe_offset(i)[], h_c_ref.unsafe_offset(i)[]
                )

    print("PASS:", label)


def make_inputs(
    ctxs: List[DeviceContext[]],
    n_toks: List[Int],
    step_seed: Int,
    hot_experts: Int = 0,
    hot_pct: Int = 0,
) raises -> Inputs:
    seed(step_seed)
    var toks = List[DeviceBuffer[.bfloat16]]()
    var topks = List[DeviceBuffer[.int32]]()
    var wts = List[DeviceBuffer[.float32]]()
    for r in range(WORLD):
        var n = max(n_toks[r], 1)
        var h_x = unsafe_alloc[BFloat16](n * HIDDEN)
        var h_k = unsafe_alloc[Int32](n * TOP_K)
        var h_w = unsafe_alloc[Float32](n * TOP_K)
        randn(h_x, n * HIDDEN)
        for t in range(n):
            var used = List[Int32](length=TOP_K, fill=-1)
            var wsum = Float32(0)
            for k in range(TOP_K):
                var e = Int32(random_si64(0, N_EXPERTS - 1))
                if hot_experts > 0:
                    if random_si64(0, 99) < Int64(hot_pct):
                        # Hot slots go to rank 0's first `hot_experts`
                        # experts, as in a hot DeepSeek-V4.1 layer.
                        e = Int32(random_si64(0, Int64(hot_experts - 1)))
                while True:
                    var dup = False
                    for prev in range(k):
                        if used[prev] == e:
                            dup = True
                            break
                    if not dup:
                        break
                    e = (e + 1) % Int32(N_EXPERTS)
                used[k] = e
                h_k.unsafe_offset(t * TOP_K + k)[] = e
                var w = Float32(k + 1) * 0.1
                h_w.unsafe_offset(t * TOP_K + k)[] = w
                wsum += w
            for k in range(TOP_K):
                h_w.unsafe_offset(t * TOP_K + k)[] /= wsum
        var d_x = ctxs[r].enqueue_create_buffer[.bfloat16](n * HIDDEN)
        var d_k = ctxs[r].enqueue_create_buffer[.int32](n * TOP_K)
        var d_w = ctxs[r].enqueue_create_buffer[.float32](n * TOP_K)
        ctxs[r].enqueue_copy(d_x, h_x)
        ctxs[r].enqueue_copy(d_k, h_k)
        ctxs[r].enqueue_copy(d_w, h_w)
        ctxs[r].synchronize()
        toks.append(d_x^)
        topks.append(d_k^)
        wts.append(d_w^)
    return (toks^, topks^, wts^)


def skew_row_profile(
    ctxs: List[DeviceContext[]],
    topks: List[DeviceBuffer[.int32]],
    n: Int,
) raises -> Tuple[Int, Int, Int]:
    """`(rows the hottest local expert of rank 0 owns, rows an average one
    does, that expert)`: how unbalanced this routing is for rank 0's scatter."""
    var counts = List[Int](length=N_LOCAL, fill=0)
    var h_k = unsafe_alloc[Int32](n * TOP_K)
    for r in range(WORLD):
        ctxs[r].enqueue_copy(h_k, topks[r])
        ctxs[r].synchronize()
        for i in range(n * TOP_K):
            var e = Int(h_k.unsafe_offset(i)[])
            if e < N_LOCAL:
                counts[e] += 1
    var peak = 0
    var peak_e = 0
    var total = 0
    for e in range(N_LOCAL):
        if counts[e] > peak:
            peak = counts[e]
            peak_e = e
        total += counts[e]
    return (peak, total // N_LOCAL, peak_e)


def time_dispatch(
    ctxs: List[DeviceContext[]],
    ranks: List[Rank],
    tables: List[MutPointer[UInt64, MutUntrackedOrigin]],
    in_toks: List[DeviceBuffer[.bfloat16]],
    topks: List[DeviceBuffer[.int32]],
    n: Int,
    use_small_nv: Bool,
    iters: Int,
) raises -> Float64:
    """Wall-clock microseconds per dispatch-only step, worst rank."""
    var times = List[Int](length=WORLD, fill=0)

    @__allow_legacy_any_origin_fields
    def per_rank(r: Int) raises {mut times, imm}:
        var ctx = ctxs[r]
        for _ in range(WARMUP_ITERS):
            run_dispatch(
                ctx, ranks[r], tables, in_toks[r], topks[r], n, use_small_nv
            )
        ctx.synchronize()
        var t0 = perf_counter_ns()
        for _ in range(iters):
            run_dispatch(
                ctx, ranks[r], tables, in_toks[r], topks[r], n, use_small_nv
            )
        ctx.synchronize()
        times[r] = Int(perf_counter_ns() - t0)

    sync_parallelize(per_rank, WORLD)
    return _worst_us_per_iter(times, iters)


def time_host_enqueue(
    ctxs: List[DeviceContext[]],
    ranks: List[Rank],
    tables: List[MutPointer[UInt64, MutUntrackedOrigin]],
    in_toks: List[DeviceBuffer[.bfloat16]],
    topks: List[DeviceBuffer[.int32]],
    n: Int,
    use_small_nv: Bool,
    iters: Int,
) raises -> Tuple[Float64, Float64]:
    """Separates the host's launch cost from the device's: microseconds per
    launch spent inside `run_dispatch` (no wait) and per step until the queue
    drains (the wall `time_dispatch` reports)."""
    var enq = List[Int](length=WORLD, fill=0)
    var wall = List[Int](length=WORLD, fill=0)

    @__allow_legacy_any_origin_fields
    def per_rank(r: Int) raises {mut enq, mut wall, imm}:
        var ctx = ctxs[r]
        for _ in range(WARMUP_ITERS):
            run_dispatch(
                ctx, ranks[r], tables, in_toks[r], topks[r], n, use_small_nv
            )
        ctx.synchronize()
        var t0 = perf_counter_ns()
        for _ in range(iters):
            run_dispatch(
                ctx, ranks[r], tables, in_toks[r], topks[r], n, use_small_nv
            )
        var t1 = perf_counter_ns()
        ctx.synchronize()
        var t2 = perf_counter_ns()
        enq[r] = Int(t1 - t0)
        wall[r] = Int(t2 - t0)

    sync_parallelize(per_rank, WORLD)
    return (_worst_us_per_iter(enq, iters), _worst_us_per_iter(wall, iters))


def time_combine(
    ctxs: List[DeviceContext[]],
    ranks: List[Rank],
    tables: List[MutPointer[UInt64, MutUntrackedOrigin]],
    weights: List[DeviceBuffer[.float32]],
    n: Int,
    iters: Int,
) raises -> Float64:
    """Wall-clock microseconds per combine-only step, worst rank.

    The stock combine clears its per-(expert, rank) counters as it sends, so
    after the first call the repeats send no rows and measure the reduce only.
    The pair minus dispatch-only numbers are the meaningful combine cost.
    """
    var times = List[Int](length=WORLD, fill=0)

    @__allow_legacy_any_origin_fields
    def per_rank(r: Int) raises {mut times, imm}:
        var ctx = ctxs[r]
        for _ in range(WARMUP_ITERS):
            run_combine(ctx, ranks[r], tables, weights[r], n)
        ctx.synchronize()
        var t0 = perf_counter_ns()
        for _ in range(iters):
            run_combine(ctx, ranks[r], tables, weights[r], n)
        ctx.synchronize()
        times[r] = Int(perf_counter_ns() - t0)

    sync_parallelize(per_rank, WORLD)
    return _worst_us_per_iter(times, iters)


def time_pair(
    ctxs: List[DeviceContext[]],
    ranks: List[Rank],
    tables: List[MutPointer[UInt64, MutUntrackedOrigin]],
    in_toks: List[DeviceBuffer[.bfloat16]],
    topks: List[DeviceBuffer[.int32]],
    weights: List[DeviceBuffer[.float32]],
    n: Int,
    use_small_nv: Bool,
    iters: Int,
) raises -> Float64:
    var times = List[Int](length=WORLD, fill=0)

    @__allow_legacy_any_origin_fields
    def per_rank(r: Int) raises {mut times, imm}:
        var ctx = ctxs[r]
        for _ in range(WARMUP_ITERS):
            run_dispatch(
                ctx, ranks[r], tables, in_toks[r], topks[r], n, use_small_nv
            )
            run_combine(ctx, ranks[r], tables, weights[r], n)
        ctx.synchronize()
        var t0 = perf_counter_ns()
        for _ in range(iters):
            run_dispatch(
                ctx, ranks[r], tables, in_toks[r], topks[r], n, use_small_nv
            )
            run_combine(ctx, ranks[r], tables, weights[r], n)
        ctx.synchronize()
        times[r] = Int(perf_counter_ns() - t0)

    sync_parallelize(per_rank, WORLD)
    return _worst_us_per_iter(times, iters)


def run_pipeline_segment(
    ctxs: List[DeviceContext[]],
    ranks: List[Rank],
    tables: List[MutPointer[UInt64, MutUntrackedOrigin]],
    in_toks: List[DeviceBuffer[.bfloat16]],
    topks: List[DeviceBuffer[.int32]],
    weights: List[DeviceBuffer[.float32]],
    steps: Int,
    first_step: Int,
    fixed_n: Int = 0,
) raises:
    """Enqueues `steps` (dispatch, combine) pairs per rank with no host
    synchronization between them, alternating stock (`T=200`) and small
    (`T=66`, `T=144`) steps, so every epoch and path transition is exercised
    without a host round trip. A positive `fixed_n` keeps one shape."""
    comptime shapes = StaticTuple[Int, 3](200, 66, 144)

    @__allow_legacy_any_origin_fields
    def per_rank(r: Int) raises {imm}:
        for s in range(steps):
            var n = shapes[(first_step + s) % 3] if fixed_n == 0 else fixed_n
            var use_small = n <= EP_P2P_SMALL_NV_MAX_TOKENS
            run_dispatch(
                ctxs[r], ranks[r], tables, in_toks[r], topks[r], n, use_small
            )
            run_combine(ctxs[r], ranks[r], tables, weights[r], n)
        ctxs[r].synchronize()

    sync_parallelize(per_rank, WORLD)


def _print_timeline(label: String, h: ImmPointer[UInt64, _], cta: Int):
    var base = cta * TRACE_SLOTS
    if h.unsafe_offset(base)[] == UInt64(0):
        print(label, " CTA=", cta, ": (no trace)")
        return
    var rel = List[Int](length=TRACE_SLOTS, fill=0)
    for s in range(TRACE_SLOTS):
        rel[s] = Int(h.unsafe_offset(base + s)[]) - Int(h.unsafe_offset(base)[])
    print(
        label,
        " CTA=",
        cta,
        " span_us=",
        Float64(rel[8]) / 1000.0,
        " s1 send=",
        Float64(rel[1]) / 1000.0,
        " s2 counts=",
        Float64(rel[2]) / 1000.0,
        " s3 hdrs=",
        Float64(rel[3]) / 1000.0,
        " s4 plan=",
        Float64(rel[4]) / 1000.0,
        " s5 rows_begin=",
        Float64(rel[5]) / 1000.0,
        " s6 rows_done=",
        Float64(rel[6]) / 1000.0,
        " s7 meta=",
        Float64(rel[7]) / 1000.0,
        " s8 exit=",
        Float64(rel[8]) / 1000.0,
        " | s9 tma_wait=",
        Float64(rel[9]) / 1000.0,
        " s10 fence=",
        Float64(rel[10]) / 1000.0,
        " s11 publish=",
        Float64(rel[11]) / 1000.0,
        " us",
    )


def profile_dispatch_shape(
    ctxs: List[DeviceContext[]],
    ranks: List[Rank],
    tables: List[MutPointer[UInt64, MutUntrackedOrigin]],
    in_toks: List[DeviceBuffer[.bfloat16]],
    topks: List[DeviceBuffer[.int32]],
    n: Int,
    iters: Int,
    watch_cta: Int = -1,
) raises:
    """Runs the small dispatch with per-CTA `%globaltimer` stamps. Prints the
    grid, entry skew and worst CTA span of the slowest rank, then rank 0's
    slowest CTA timeline. A non-negative `watch_cta` also prints that CTA's
    timeline on rank 0."""
    comptime BLOCKS = 304
    comptime exit_slot = 8
    comptime trace_elems = BLOCKS * TRACE_SLOTS
    var traces = List[DeviceBuffer[.uint64]]()
    for r in range(WORLD):
        var tb = ctxs[r].enqueue_create_buffer[.uint64](trace_elems)
        ctxs[r].enqueue_memset(tb, UInt64(0))
        traces.append(tb^)

    @__allow_legacy_any_origin_fields
    def per_rank(r: Int) raises {imm}:
        var trace = GmemTrace(
            MutPointer[UInt64, MutUntrackedOrigin](
                unsafe_from_address=Int(traces[r].unsafe_ptr())
            )
        )
        for _ in range(10):
            run_dispatch[enable_trace=True, TraceBufT=GmemTrace](
                ctxs[r],
                ranks[r],
                tables,
                in_toks[r],
                topks[r],
                n,
                True,
                trace_buf=trace,
            )
        ctxs[r].synchronize()
        for _ in range(iters):
            run_dispatch[enable_trace=True, TraceBufT=GmemTrace](
                ctxs[r],
                ranks[r],
                tables,
                in_toks[r],
                topks[r],
                n,
                True,
                trace_buf=trace,
            )
        ctxs[r].synchronize()

    sync_parallelize(per_rank, WORLD)

    var best_span = -1
    var best_skew = 0
    var best_grid = 0
    var h0 = unsafe_alloc[UInt64](trace_elems)
    var wc0 = 0
    for r in range(WORLD):
        var h = unsafe_alloc[UInt64](trace_elems)
        ctxs[r].enqueue_copy(h, traces[r])
        ctxs[r].synchronize()
        var t0 = UInt64.max_finite
        var tlast = UInt64(0)
        var grid = 0
        for c in range(BLOCKS):
            var v = h.unsafe_offset(c * TRACE_SLOTS)[]
            if v != UInt64(0):
                grid += 1
                t0 = min(t0, v)
                tlast = max(
                    tlast, h.unsafe_offset(c * TRACE_SLOTS + exit_slot)[]
                )
        if grid == 0:
            continue
        var wc = 0
        var wspan = -1
        for c in range(BLOCKS):
            if h.unsafe_offset(c * TRACE_SLOTS)[] != UInt64(0):
                var span = Int(
                    h.unsafe_offset(c * TRACE_SLOTS + exit_slot)[]
                ) - Int(h.unsafe_offset(c * TRACE_SLOTS)[])
                if span > wspan:
                    wspan = span
                    wc = c
        if r == 0:
            wc0 = wc
            for i in range(trace_elems):
                h0.unsafe_offset(i)[] = h.unsafe_offset(i)[]
        if wspan > best_span:
            best_span = wspan
            best_skew = Int(tlast - t0)
            best_grid = grid
    print(
        "PROFILE T=",
        n,
        ": grid=",
        best_grid,
        " entry_skew_us=",
        Float64(best_skew) / 1000.0,
        " worst_span_us=",
        Float64(best_span) / 1000.0,
    )
    _print_timeline("  worst", h0, wc0)
    if watch_cta >= 0:
        _print_timeline("  watch", h0, watch_cta)


def check_against_stock(
    ctxs: List[DeviceContext[]],
    ref_ranks: List[Rank],
    ref_tables: List[MutPointer[UInt64, MutUntrackedOrigin]],
    nv_ranks: List[Rank],
    nv_tables: List[MutPointer[UInt64, MutUntrackedOrigin]],
    inputs: Inputs,
    n_toks: List[Int],
    label: String,
) raises:
    """Poisons both scale buffers, runs one stock step then one small step on
    the same inputs, and checks that the two agree."""
    for r in range(WORLD):
        ctxs[r].enqueue_memset(ref_ranks[r].out_scales, SCALE_POISON)
        ctxs[r].enqueue_memset(nv_ranks[r].out_scales, SCALE_POISON)
        ctxs[r].synchronize()
    run_step(
        ctxs,
        ref_ranks,
        ref_tables,
        inputs[0],
        inputs[1],
        inputs[2],
        n_toks,
        False,
    )
    run_step(
        ctxs,
        nv_ranks,
        nv_tables,
        inputs[0],
        inputs[1],
        inputs[2],
        n_toks,
        True,
    )
    verify_step(ctxs, ref_ranks, nv_ranks, n_toks, label)


def check_tail_step(
    ctxs: List[DeviceContext[]],
    ref_ranks: List[Rank],
    ref_tables: List[MutPointer[UInt64, MutUntrackedOrigin]],
    nv_ranks: List[Rank],
    nv_tables: List[MutPointer[UInt64, MutUntrackedOrigin]],
    inputs: Inputs,
    n_toks: List[Int],
    label: String,
) raises:
    """Runs one small step after a pipelined segment, then one stock step,
    and checks that the two agree."""
    run_step(
        ctxs, nv_ranks, nv_tables, inputs[0], inputs[1], inputs[2], n_toks, True
    )
    run_step(
        ctxs,
        ref_ranks,
        ref_tables,
        inputs[0],
        inputs[1],
        inputs[2],
        n_toks,
        False,
    )
    verify_step(ctxs, ref_ranks, nv_ranks, n_toks, label)


def bench_shape(
    ctxs: List[DeviceContext[]],
    ref_ranks: List[Rank],
    ref_tables: List[MutPointer[UInt64, MutUntrackedOrigin]],
    nv_ranks: List[Rank],
    nv_tables: List[MutPointer[UInt64, MutUntrackedOrigin]],
    inputs: Inputs,
    n: Int,
    tag: String,
) raises:
    """Times dispatch-only and the (dispatch, combine) pair at `n` tokens per
    rank on the stock and hybrid paths, and prints one row prefixed by `tag`.
    """
    comptime bench_iters = 100
    comptime n_layers = 43.0
    var d_ref = time_dispatch(
        ctxs, ref_ranks, ref_tables, inputs[0], inputs[1], n, False, bench_iters
    )
    var d_nv = time_dispatch(
        ctxs, nv_ranks, nv_tables, inputs[0], inputs[1], n, True, bench_iters
    )
    var p_ref = time_pair(
        ctxs,
        ref_ranks,
        ref_tables,
        inputs[0],
        inputs[1],
        inputs[2],
        n,
        False,
        bench_iters,
    )
    var p_nv = time_pair(
        ctxs,
        nv_ranks,
        nv_tables,
        inputs[0],
        inputs[1],
        inputs[2],
        n,
        True,
        bench_iters,
    )
    print(
        tag,
        n,
        ": dispatch stock=",
        d_ref,
        " hybrid=",
        d_nv,
        " us/L | pair stock=",
        p_ref,
        " hybrid=",
        p_nv,
        " us/L (",
        p_nv * n_layers / 1000.0,
        " ms/43L) | combine(derived) stock=",
        p_ref - d_ref,
        " hybrid=",
        p_nv - d_nv,
        " us/L",
    )


def main() raises:
    assert_true(enable_p2p(), "P2P must be enabled on 4xB200")
    var ctxs = List[DeviceContext[]]()
    for r in range(WORLD):
        ctxs.append(DeviceContext(device_id=r))

    var ref_ranks = List[Rank]()
    var nv_ranks = List[Rank]()
    for r in range(WORLD):
        ref_ranks.append(Rank(ctxs[r], False))
        nv_ranks.append(Rank(ctxs[r], True))
        ctxs[r].synchronize()

    var ref_tables = make_tables(ref_ranks, False)
    var nv_tables = make_tables(nv_ranks, True)

    var cases = List[List[Int]]()
    cases.append([0, 0, 0, 0])
    cases.append([0, 12, 48, 66])
    cases.append([66, 66, 66, 66])
    cases.append([144, 144, 144, 144])
    cases.append([60, 60, 60, 200])
    cases.append([66, 66, 66, 66])
    cases.append([0, 66, 0, 66])
    # Small -> stock -> small -> empty -> small back-to-back: every
    # transition the serving gate can produce within one stream.
    cases.append([144, 144, 144, 144])
    cases.append([200, 200, 200, 200])
    cases.append([144, 144, 144, 144])
    cases.append([0, 0, 0, 0])
    cases.append([66, 66, 66, 66])

    for idx in range(len(cases)):
        var n_toks = cases[idx].copy()
        var inputs = make_inputs(ctxs, n_toks, 100 + idx)
        check_against_stock(
            ctxs,
            ref_ranks,
            ref_tables,
            nv_ranks,
            nv_tables,
            inputs,
            n_toks,
            String(
                "case",
                idx,
                "=[",
                n_toks[0],
                ",",
                n_toks[1],
                ",",
                n_toks[2],
                ",",
                n_toks[3],
                "]",
            ),
        )

    # Hot-expert skew: half of every rank's routed pairs land on rank 0's
    # first six experts.
    var k_in = make_inputs(ctxs, List[Int](length=WORLD, fill=144), 4000, 6, 50)
    var skew_shapes: List[Int] = [96, 144]
    for n in skew_shapes:
        check_against_stock(
            ctxs,
            ref_ranks,
            ref_tables,
            nv_ranks,
            nv_tables,
            k_in,
            List[Int](length=WORLD, fill=n),
            String("skew case T=", n),
        )

    # Pipelined epoch-reuse stress on the same buffers. Row order within a
    # pair comes from atomic reservation and differs between steps, so the
    # check reruns a fresh tail step rather than comparing pipelined output;
    # the tail step also proves every epoch and counter is still reusable.
    var s_in = make_inputs(ctxs, [200, 200, 200, 200], 3000)
    var b_in144 = make_inputs(ctxs, [144, 144, 144, 144], 2000)
    var s144 = List[Int](length=WORLD, fill=144)
    run_step(
        ctxs, ref_ranks, ref_tables, s_in[0], s_in[1], s_in[2], s144, False
    )
    run_step(ctxs, nv_ranks, nv_tables, s_in[0], s_in[1], s_in[2], s144, True)

    run_pipeline_segment(
        ctxs,
        nv_ranks,
        nv_tables,
        s_in[0],
        s_in[1],
        s_in[2],
        120,
        0,
        fixed_n=144,
    )
    check_tail_step(
        ctxs,
        ref_ranks,
        ref_tables,
        nv_ranks,
        nv_tables,
        s_in,
        s144,
        "pipelined-120x144",
    )

    # 121 steps cycling stock T=200, small T=66 and small T=144.
    run_pipeline_segment(
        ctxs, nv_ranks, nv_tables, s_in[0], s_in[1], s_in[2], 121, 2
    )
    check_tail_step(
        ctxs,
        ref_ranks,
        ref_tables,
        nv_ranks,
        nv_tables,
        s_in,
        s144,
        "pipelined-mixed",
    )

    run_pipeline_segment(
        ctxs, nv_ranks, nv_tables, k_in[0], k_in[1], k_in[2], 60, 0, fixed_n=96
    )
    check_tail_step(
        ctxs,
        ref_ranks,
        ref_tables,
        nv_ranks,
        nv_tables,
        k_in,
        s144,
        "pipelined-skew-60x96",
    )

    # Hybrid: p2p_small_nv dispatch with the stock combine.
    comptime profile_iters = 20
    var shapes: List[Int] = [66, 96, 144]
    for n in shapes:
        bench_shape(
            ctxs,
            ref_ranks,
            ref_tables,
            nv_ranks,
            nv_tables,
            b_in144,
            n,
            "BENCH T=",
        )

    for n in shapes:
        profile_dispatch_shape(
            ctxs, nv_ranks, nv_tables, b_in144[0], b_in144[1], n, profile_iters
        )

    for n in skew_shapes:
        var sk = skew_row_profile(ctxs, k_in[1], n)
        print(
            "BENCH-SKEW T=",
            n,
            " routing: hottest local expert e=",
            sk[2],
            " rows=",
            sk[0],
            " average=",
            sk[1],
        )
        bench_shape(
            ctxs,
            ref_ranks,
            ref_tables,
            nv_ranks,
            nv_tables,
            k_in,
            n,
            "BENCH-SKEW T=",
        )
        profile_dispatch_shape(
            ctxs,
            nv_ranks,
            nv_tables,
            k_in[0],
            k_in[1],
            n,
            profile_iters,
            watch_cta=sk[2],
        )
