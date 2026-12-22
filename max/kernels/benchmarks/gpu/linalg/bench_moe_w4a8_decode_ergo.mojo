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
"""Times the SM100 W4A8 grouped matmul at Ergo's routed-expert decode shapes.

Two shapes, as one TP8 device sees them with 32 whole experts of 256: up
(N = 4096, K = 8192; the experts have no gate) and down (N = 8192,
K = 4096). Activations are MXFP8 and weights nibble-packed MXFP4.

The call is the one Ergo's routed experts make, except that the active groups
sit spread over the slots, where Ergo lists them first below T = 4. There are
32 groups, one per local expert, most of them empty at decode. A holds all 8T
routed slots of T tokens, and the groups cover only the local ones.
`estimated_total_m` is 8T, so the dispatcher takes its decode row up to T = 32
and its warp-scan instantiation below T = 4. Every override arm picks the scan
the same way.
This bench stays apart from `bench_moe_w4a8_decode` because the public
override path cannot take that scan, so its arms call the private
`_launch_grouped_block_scaled`; it can fold into that bench once the override
path takes the scan as the decode row does.

Each call reads the next of 16 expert sets from a pool of 256 experts (fewer
sets above 16 active groups), so the weights stream from DRAM as they do
across a decode step's layers. Without that, one up expert (16.8 MB) would
stay in L2 and the arms would time L2.

usage: `--counts=1,1` gives the rows of each active group (spread over the
32 groups), `--tokens=T` the decode batch, `--shapes=up|down|both`.

Each arm's output is checked against the production arm bit for bit on every
set before it is timed, and the production output's FNV-1a hash is
printed, so two builds of the dispatcher can be compared.

At one or two rows the launch runs 32 to 128 CTAs, one weight tile each, so it
lasts one CTA's k-loop, and staging four k-tiles at a time shortens that loop.
Two tiles a stage, depths below the stage budget's 12, two CTAs an SM, a
16-token tile and the 2-CTA 64-token tile all lose to the four-tile stage at
one row.
"""

from std.math import ceildiv
from std.memory import bitcast

from max.gpu import block_dim, global_idx, grid_dim
from max.gpu.compute.arch.mma_nvidia_sm100 import UMMAKind
from max.gpu.host import (
    DeviceBuffer,
    DeviceContext,
    DeviceGraph,
    DeviceGraphBuilder,
    HostBuffer,
)
from max.gpu.primitives.grid_controls import PDLLevel
from internal_utils import arg_parse
from internal_utils._utils import _init_block_scaled_scales_launch
from layout import Idx, TensorLayout, TileTensor, row_major

from linalg.fp4_utils import (
    MXFP8_SF_DTYPE,
    MXFP8_SF_VECTOR_SIZE,
    SF_ATOM_K,
    SF_ATOM_M,
    SF_MN_GROUP_SIZE,
)
from linalg.matmul.gpu.sm100_structured.grouped_block_scaled_1d1d import (
    grouped_matmul_block_scaled_sm100_dispatch,
)
from linalg.matmul.gpu.sm100_structured.grouped_block_scaled_1d1d.dispatch import (
    _launch_grouped_block_scaled,
)
from linalg.matmul.gpu.sm100_structured.grouped_block_scaled_1d1d.grouped_1d1d_matmul_kernel import (
    NullSwiGLUOutput,
)

comptime NUM_EXPERTS = 256
comptime GROUPS = 32
comptime TOP_K = 8
comptime SETS = 16
comptime REPLAYS = 10
comptime ROUNDS = 5

comptime SF_DTYPE = MXFP8_SF_DTYPE
comptime SF_VECTOR_SIZE = MXFP8_SF_VECTOR_SIZE
comptime NullMX = NullSwiGLUOutput[MXFP8_SF_DTYPE, MXFP8_SF_VECTOR_SIZE]

# (mma_bn, cta_group, stages, k-tiles a stage, CTAs an SM). The first row is
# the production dispatcher's own pick; stages 0 is the stage budget's pick.
comptime ARMS = [
    (0, 0, 0, 0, 0),
    (8, 1, 0, 1, 1),
    (8, 1, 6, 1, 1),
    (8, 1, 8, 1, 1),
    (8, 1, 10, 1, 1),
    (8, 1, 0, 2, 1),
    (8, 1, 6, 2, 1),
    (8, 1, 8, 2, 1),
    (8, 1, 10, 2, 1),
    (8, 1, 0, 4, 1),
    (8, 1, 8, 4, 1),
    (8, 1, 12, 4, 1),
    (8, 1, 6, 1, 2),
    (8, 1, 6, 2, 2),
    (16, 1, 0, 4, 1),
    (64, 2, 0, 1, 1),
    (64, 2, 0, 2, 1),
    (64, 2, 0, 4, 1),
]
comptime NARMS = len(ARMS)


def _hash(i: Int, stream: UInt32) -> UInt32:
    """A position-dependent 32-bit hash, so a permuted read cannot agree."""
    var x = UInt32(i & 0xFFFFFFFF) * 0x9E3779B9 + stream * 0x85EBCA6B
    x ^= UInt32((i >> 32) & 0xFFFFFFFF) * 0xC2B2AE35
    x ^= x >> 16
    x *= 0x7FEB352D
    x ^= x >> 15
    return x


def fill_bytes_kernel[
    dtype: DType, LayoutT: TensorLayout
](dst: TileTensor[dtype, LayoutT, MutUnsafeUntrackedOrigin], stream: UInt32):
    """Fills with a pattern, so an arm that reads the wrong row cannot agree.

    E4M3 bytes keep the exponent in `4..7`, so every value is finite; a packed
    E2M1 byte needs no such care.
    """
    comptime assert dst.flat_rank == 1
    var i = global_idx.x
    var stride = grid_dim.x * block_dim.x
    while i < dst.num_elements():
        var x = _hash(i, stream)
        var byte: UInt8
        comptime if dtype == .float8_e4m3fn:
            byte = (
                UInt8((x >> 31) & 1) << 7
                | UInt8(4 + ((x >> 8) % 4)) << 3
                | UInt8((x >> 16) & 7)
            )
        else:
            byte = UInt8(x >> 24)
        dst[i] = bitcast[dtype](byte)
        i += stride


def fill_bytes[
    dtype: DType
](buf: DeviceBuffer[dtype], stream: UInt32, ctx: DeviceContext) raises:
    """Fills a whole device buffer with `fill_bytes_kernel`'s pattern."""
    var flat = TileTensor(buf, row_major(len(buf)))
    ctx.enqueue_function[fill_bytes_kernel[dtype, type_of(flat).LayoutType]](
        flat, stream, grid_dim=4096, block_dim=256
    )


def check_args(counts: Span[Int, _], tokens: Int) raises:
    """Rejects routing the call cannot hold before it is built.

    A zero or negative count would wrap the unsigned offsets past the
    allocation, and a zero count would also inflate the bandwidth figure,
    which counts every listed group as one expert read. The router picks an
    expert at most once a token, so no group holds more rows than tokens.
    """
    if tokens < 1:
        raise Error("--tokens must be at least 1")
    if len(counts) > GROUPS:
        raise Error("--counts lists more groups than the call has")
    var rows = 0
    for n in counts:
        if n < 1:
            raise Error("--counts entries must be at least 1")
        if n > tokens:
            raise Error("--counts entries must be at most --tokens")
        rows += n
    if rows > TOP_K * tokens:
        raise Error("--counts holds more rows than the call routes")


def parse_list(s: StringSpan) raises -> List[Int]:
    """Parses a comma-separated list of integers."""
    var out = List[Int]()
    for part in s.split(","):
        out.append(Int(part))
    return out^


def fnv1a(buf: HostBuffer[.bfloat16], n: Int) -> UInt64:
    """Hashes the first `n` outputs' bits, so two builds compare exactly."""
    var h = UInt64(0xCBF29CE484222325)
    for i in range(n):
        h = (h ^ UInt64(bitcast[.uint16](buf[i]))) * UInt64(0x100000001B3)
    return h


def graph_us[
    F: def(DeviceContext, Int) raises -> None
](ctx: DeviceContext, f: F) raises -> Float64:
    """Microseconds a call of `f`, one call per expert set, replayed."""

    def build(mut builder: DeviceGraphBuilder) raises {imm}:
        var rec = builder.recording_context()
        for s in range(SETS):
            f(rec, s)

    var graph = DeviceGraph.create(ctx, build)

    def replay() raises {imm}:
        graph.replay()

    for _ in range(3):
        replay()
    ctx.synchronize()
    return (
        Float64(ctx.execution_time(replay, REPLAYS))
        / Float64(REPLAYS * SETS)
        / 1e3
    )


def bench_shape[
    N: Int, K: Int
](
    ctx: DeviceContext,
    name: StaticString,
    counts: Span[Int, _],
    counts_arg: StringSpan,
    tokens: Int,
) raises:
    """Times every arm at one (N, K), each checked against production."""
    comptime packed_K = K // 2
    comptime k_groups = ceildiv(K, SF_VECTOR_SIZE * SF_ATOM_K)
    comptime n_groups = ceildiv(N, SF_MN_GROUP_SIZE)
    comptime sf_atom = SF_ATOM_M[0] * SF_ATOM_M[1] * SF_ATOM_K
    comptime EXPERT_BYTES = N * packed_K + n_groups * k_groups * sf_atom

    var active = len(counts)
    var M = TOP_K * tokens

    # Active groups sit spread over the 32; set s gives its j-th active group
    # expert s * active + j, so no expert repeats across the sets. Above 16
    # active groups the pool holds fewer than 16 sets, and a graph's 16 calls
    # cycle through them. Each set then holds more than 16 experts, over twice
    # L2, so a set has left L2 before the graph reads it again.
    var n_sets = min(SETS, NUM_EXPERTS // active)
    var group_rows = List[Int](length=GROUPS, fill=0)
    var group_of = List[Int](length=active, fill=0)
    for j in range(active):
        group_of[j] = (2 * j + 1) * GROUPS // (2 * active)
        group_rows[group_of[j]] = counts[j]

    var a_offsets_u32 = List[UInt32](length=GROUPS + 1, fill=0)
    var a_scale_offsets_u32 = List[UInt32](length=GROUPS, fill=0)
    var ids_i32 = List[Int32](length=SETS * GROUPS, fill=0)
    var a_scale_dim0 = 0
    for g in range(GROUPS):
        a_scale_offsets_u32[g] = UInt32(
            a_scale_dim0 - Int(a_offsets_u32[g]) // SF_MN_GROUP_SIZE
        )
        a_offsets_u32[g + 1] = a_offsets_u32[g] + UInt32(group_rows[g])
        a_scale_dim0 += ceildiv(group_rows[g], SF_MN_GROUP_SIZE)
    for s in range(n_sets):
        for g in range(GROUPS):
            ids_i32[s * GROUPS + g] = Int32(g)
        for j in range(active):
            ids_i32[s * GROUPS + group_of[j]] = Int32(s * active + j)
    var expert_scales_f32 = List[Float32](length=NUM_EXPERTS, fill=0)
    for e in range(NUM_EXPERTS):
        expert_scales_f32[e] = 1.0 + Float32(e + 1) / Float32(NUM_EXPERTS)

    var a = ctx.enqueue_create_buffer[.float8_e4m3fn](M * K)
    var b = ctx.enqueue_create_buffer[.uint8](NUM_EXPERTS * N * packed_K)
    var c = ctx.enqueue_create_buffer[.bfloat16](M * N)
    var a_scales = ctx.enqueue_create_buffer[SF_DTYPE](
        max(a_scale_dim0, 1) * k_groups * sf_atom
    )
    var b_scales = ctx.enqueue_create_buffer[SF_DTYPE](
        NUM_EXPERTS * n_groups * k_groups * sf_atom
    )
    var a_offsets = ctx.enqueue_create_buffer[.uint32](GROUPS + 1)
    var a_scale_offsets = ctx.enqueue_create_buffer[.uint32](GROUPS)
    var ids = ctx.enqueue_create_buffer[.int32](SETS * GROUPS)
    var expert_scales = ctx.enqueue_create_buffer[.float32](NUM_EXPERTS)

    fill_bytes(a, UInt32(1), ctx)
    fill_bytes(b, UInt32(2), ctx)
    ctx.enqueue_copy(a_offsets, a_offsets_u32)
    ctx.enqueue_copy(a_scale_offsets, a_scale_offsets_u32)
    ctx.enqueue_copy(ids, ids_i32)
    ctx.enqueue_copy(expert_scales, expert_scales_f32)
    _init_block_scaled_scales_launch[SF_DTYPE](a_scales, len(a_scales), ctx)
    _init_block_scaled_scales_launch[SF_DTYPE](b_scales, len(b_scales), ctx)

    var a_dev = TileTensor(a, row_major(M, Idx[K]))
    var b_dev = TileTensor(
        b, row_major(Idx[NUM_EXPERTS], Idx[N], Idx[packed_K])
    )
    var c_dev = TileTensor(c, row_major(M, Idx[N]))
    var a_scales_tt = TileTensor(
        a_scales,
        row_major(
            Int64(max(a_scale_dim0, 1)),
            Idx[k_groups],
            Idx[SF_ATOM_M[0]],
            Idx[SF_ATOM_M[1]],
            Idx[SF_ATOM_K],
        ),
    )
    var b_scales_tt = TileTensor(
        b_scales,
        row_major(
            Idx[NUM_EXPERTS],
            Idx[n_groups],
            Idx[k_groups],
            Idx[SF_ATOM_M[0]],
            Idx[SF_ATOM_M[1]],
            Idx[SF_ATOM_K],
        ),
    )
    var a_offsets_dev = TileTensor(a_offsets, row_major(Int64(GROUPS) + 1))
    var a_scale_offsets_dev = TileTensor(
        a_scale_offsets, row_major(Int64(GROUPS))
    )
    var expert_scales_dev = TileTensor(
        expert_scales, row_major(Idx[NUM_EXPERTS])
    )

    @inline(.always)
    def launch[
        mma_bn: Int, cta_group: Int, stages: Int, k_group: Int, grid: Int
    ](cx: DeviceContext, s: Int) raises {imm}:
        var ids_dev = TileTensor(
            ids.create_sub_buffer[.int32]((s % n_sets) * GROUPS, GROUPS),
            row_major(Int64(GROUPS)),
        )
        comptime if mma_bn == 0:
            grouped_matmul_block_scaled_sm100_dispatch[transpose_b=True](
                c_dev,
                a_dev,
                b_dev,
                a_scales_tt,
                b_scales_tt,
                a_offsets_dev,
                a_scale_offsets_dev,
                ids_dev,
                expert_scales_dev,
                GROUPS,
                M,
                cx,
            )
        else:
            comptime _stages = Optional[Int](
                stages
            ) if stages > 0 else Optional[Int](None)

            @inline(.always)
            def go[scan: Bool]() raises {imm}:
                _launch_grouped_block_scaled[
                    transpose_b=True,
                    AB_swapped=True,
                    mma_bn=mma_bn,
                    cta_group=cta_group,
                    num_pipeline_stages=_stages,
                    k_group_size=k_group,
                    scaling_kind=UMMAKind.KIND_MXF8F6F4,
                    pdl_level=PDLLevel.ON,
                    SwiGLUOutputT=NullMX,
                    first_tile_scan=scan,
                    grid_scale=grid,
                ](
                    c_dev,
                    a_dev,
                    b_dev,
                    a_scales_tt,
                    b_scales_tt,
                    a_offsets_dev,
                    a_scale_offsets_dev,
                    ids_dev,
                    expert_scales_dev,
                    GROUPS,
                    cx,
                    NullMX(),
                )

            # The production decode row picks between these two the same way.
            if M < GROUPS:
                go[True]()
            else:
                go[False]()

    @inline(.always)
    def arm[v: Int](cx: DeviceContext, s: Int) raises {imm}:
        comptime cfg = ARMS[v]
        launch[cfg[0], cfg[1], cfg[2], cfg[3], cfg[4]](cx, s)

    # One FNV-1a hash of the whole output per expert set; the uncovered rows
    # must stay at the memset's zero too.
    def run_hashes[v: Int]() raises {imm} -> List[UInt64]:
        var out = ctx.enqueue_create_host_buffer[.bfloat16](M * N)
        var hashes = List[UInt64]()
        for s in range(n_sets):
            ctx.enqueue_memset(c, 0.0)
            arm[v](ctx, s)
            ctx.enqueue_copy(out, c)
            ctx.synchronize()
            hashes.append(fnv1a(out, M * N))
        var nonzero = 0
        for i in range(M * N):
            if out[i] != 0:
                nonzero += 1
        if nonzero == 0:
            raise Error("the output is all zero")
        return hashes^

    var base = run_hashes[0]()
    var total_hash = UInt64(0xCBF29CE484222325)
    for h in base:
        total_hash = (total_hash ^ h) * UInt64(0x100000001B3)
    print(
        t"HASH shape={name} N={N} K={K} T={tokens} counts={counts_arg}"
        t" hash={hex(total_hash)}"
    )
    comptime for v in range(1, NARMS):
        var got = run_hashes[v]()
        var differ = 0
        for s in range(n_sets):
            if got[s] != base[s]:
                differ += 1
        print(t"CHECK shape={name} T={tokens} arm={v} sets_differ={differ}")
        if differ != 0:
            raise Error("arm is not bit-identical to production")

    var times = List[List[Float64]]()
    for _ in range(NARMS):
        times.append(List[Float64]())
    for r in range(ROUNDS):
        for j in range(NARMS):
            var a_idx = j if r % 2 == 0 else NARMS - 1 - j
            comptime for v in range(NARMS):
                if a_idx == v:

                    def timed(cx: DeviceContext, s: Int) raises {imm}:
                        arm[v](cx, s)

                    times[v].append(graph_us(ctx, timed))

    comptime for v in range(NARMS):
        comptime cfg = ARMS[v]
        var xs = times[v].copy()
        sort(xs)
        var med = xs[len(xs) // 2]
        print(
            t"TIME shape={name} N={N} K={K} T={tokens} counts={counts_arg}"
            t" arm={v} bn={cfg[0]} cg={cfg[1]} stages={cfg[2]}"
            t" kg={cfg[3]} grid={cfg[4]} med_us={med} min_us={xs[0]}"
            t" max_us={xs[len(xs) - 1]}"
            t" TBps={Float64(active * EXPERT_BYTES) / med / 1e6}"
        )

    # The TileTensors and the async copies read these after their last
    # visible use, so keep them alive to the end.
    _ = a^
    _ = b^
    _ = c^
    _ = a_scales^
    _ = b_scales^
    _ = a_offsets^
    _ = a_scale_offsets^
    _ = ids^
    _ = expert_scales^
    _ = a_offsets_u32^
    _ = a_scale_offsets_u32^
    _ = ids_i32^
    _ = expert_scales_f32^


def main() raises:
    var counts_arg = arg_parse("counts", "1")
    var counts = parse_list(counts_arg)
    var tokens = arg_parse("tokens", 1)
    var which = arg_parse("shapes", "both")
    check_args(counts, tokens)
    if which != "both" and which != "up" and which != "down":
        raise Error(t"--shapes must be up, down or both, not {which}")
    with DeviceContext() as ctx:
        if which == "both" or which == "up":
            bench_shape[4096, 8192](ctx, "up", counts, counts_arg, tokens)
        if which == "both" or which == "down":
            bench_shape[8192, 4096](ctx, "down", counts, counts_arg, tokens)
