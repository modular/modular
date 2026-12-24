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
"""Tests `nn.moe_routed_experts_tp` on B200 against a GPU reference.

The reference runs each routed slot on the same checkpoint-layout weights:
fp32 dots, rounded to bf16 where the HF expert rounds (gate_up out,
`silu(gate)`, `silu(gate) * up`, down out). Token counts are 1, 13
and 64, routing is uniform, skewed, or every
token on the same experts (the most rows an expert can take). Before each
call the outputs and the whole workspace are filled with 0xFF (NaN as bf16,
and counters far from zero), so a call that leaned on an earlier one's
state, or read a row it never wrote, fails; each case runs three
back-to-back calls before its check.
"""

from std.math import ceildiv, exp, sqrt
from std.random import random_ui64, seed

from max.gpu import WARP_SIZE, block_dim, block_idx, global_idx, grid_dim
from max.gpu import lane_id, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.primitives import warp
from max.gpu.sync import barrier
from std.memory import bitcast, stack_allocation
from nn.moe_routed_experts_tp import RoutedTpWorkspace, routed_experts_tp

comptime E = 512
comptime TOPK = 16
comptime H = 1536
comptime I = 384
comptime N1 = 2 * I
comptime MAX_TOKENS = 64
comptime LIMIT: Float32 = 10.0
comptime bf16 = DType.bfloat16
comptime WS = RoutedTpWorkspace[E, TOPK, I]


def hash_fill_kernel(
    ptr: MutPointer[BFloat16, MutUnsafeUntrackedOrigin],
    n64: Int64,
    key: UInt32,
    scale: Float32,
):
    var n = Int(n64)
    var i = global_idx.x
    while i < n:
        var h = UInt32(i) ^ key
        h ^= h >> 16
        h *= 0x7FEB352D
        h ^= h >> 15
        h *= 0x846CA68B
        h ^= h >> 16
        var u = Float32(h >> 8) * Float32(1.0 / 16777216.0)
        ptr.unsafe_offset(i)[] = ((u - 0.5) * scale).cast[bf16]()
        i += grid_dim.x * block_dim.x


def hash_fill(
    ctx: DeviceContext, buf: DeviceBuffer[bf16], key: UInt32, scale: Float32
) raises:
    ctx.enqueue_function[hash_fill_kernel](
        buf.unsafe_ptr(),
        Int64(len(buf)),
        key,
        scale,
        grid_dim=4096,
        block_dim=256,
    )


def ref_kernel(
    y: MutPointer[BFloat16, MutUnsafeUntrackedOrigin],
    x: ImmPointer[BFloat16, ImmUnsafeUntrackedOrigin],
    w1: ImmPointer[BFloat16, ImmUnsafeUntrackedOrigin],
    w2: ImmPointer[BFloat16, ImmUnsafeUntrackedOrigin],
    ids: ImmPointer[Int32, ImmUnsafeUntrackedOrigin],
):
    """One block a slot, on the checkpoint layout (gate rows, then up)."""
    var s = block_idx.x
    var t = s // TOPK
    var e = Int(ids.unsafe_offset(s)[])
    var h = stack_allocation[N1, Float32, address_space=AddressSpace.shared]()
    var a = stack_allocation[I, Float32, address_space=AddressSpace.shared]()
    var wid = thread_idx.x // WARP_SIZE
    var nw = block_dim.x // WARP_SIZE
    var xr = x.unsafe_offset(t * H)
    for j in range(wid, N1, nw):
        var wr = w1.unsafe_offset((e * N1 + j) * H)
        var acc: Float32 = 0
        for k in range(lane_id() * 8, H, WARP_SIZE * 8):
            acc += (
                xr.unsafe_offset(k).unsafe_load[width=8]().cast[DType.float32]()
                * wr.unsafe_offset(k)
                .unsafe_load[width=8]()
                .cast[DType.float32]()
            ).reduce_add()
        acc = warp.sum(acc)
        if lane_id() == 0:
            h.unsafe_offset(j)[] = acc.cast[bf16]().cast[DType.float32]()
    barrier()
    for c in range(thread_idx.x, I, block_dim.x):
        var g = min(h.unsafe_offset(c)[], LIMIT)
        var u = max(min(h.unsafe_offset(I + c)[], LIMIT), -LIMIT)
        var sg = (g / (1.0 + exp(-g))).cast[bf16]().cast[DType.float32]()
        a.unsafe_offset(c)[] = (sg * u).cast[bf16]().cast[DType.float32]()
    barrier()
    for j in range(wid, H, nw):
        var wr = w2.unsafe_offset((e * H + j) * I)
        var acc: Float32 = 0
        for k in range(lane_id(), I, WARP_SIZE):
            acc += (
                a.unsafe_offset(k)[]
                * wr.unsafe_offset(k)[].cast[DType.float32]()
            )
        acc = warp.sum(acc)
        if lane_id() == 0:
            y.unsafe_offset(s * H + j)[] = acc.cast[bf16]()


def route(tokens: Int, mode: Int) -> List[Int32]:
    """Distinct experts a token. Mode 0: uniform; 1: skewed onto a hot set
    of 24 experts; 2: every token on experts 0 to 15."""
    var ids = List[Int32]()
    for _ in range(tokens):
        var used = List[Bool](length=E, fill=False)
        var k = 0
        while k < TOPK:
            var e: Int
            if mode == 2:
                e = k
            elif mode == 1 and random_ui64(0, 3) != 0:
                e = Int(random_ui64(0, 23)) * 7
            else:
                e = Int(random_ui64(0, E - 1))
            if used[e]:
                continue
            used[e] = True
            ids.append(Int32(e))
            k += 1
    return ids^


def check_case(
    ctx: DeviceContext,
    tokens: Int,
    mode: Int,
    x: DeviceBuffer[bf16],
    w1: DeviceBuffer[bf16],
    w2: DeviceBuffer[bf16],
    ws: DeviceBuffer[DType.uint8],
) raises -> Bool:
    var slots = tokens * TOPK
    var ids_h = route(tokens, mode)
    var ids = ctx.enqueue_create_buffer[DType.int32](slots)
    with ids.map_to_host() as h:
        for s in range(slots):
            h[s] = ids_h[s]
    var y = ctx.enqueue_create_buffer[bf16](slots * H)
    var y_ref = ctx.enqueue_create_buffer[bf16](slots * H)
    ctx.enqueue_function[ref_kernel](
        y_ref.unsafe_ptr(),
        x.unsafe_ptr(),
        w1.unsafe_ptr(),
        w2.unsafe_ptr(),
        ids.unsafe_ptr(),
        grid_dim=slots,
        block_dim=512,
    )
    for _ in range(3):
        ctx.enqueue_memset(y, bitcast[bf16, 1](UInt16(0xFFFF)))
        ctx.enqueue_memset(ws, UInt8(0xFF))
        routed_experts_tp[E, TOPK, H, I](
            ctx,
            Int(y.unsafe_ptr()),
            Int(x.unsafe_ptr()),
            Int(ids.unsafe_ptr()),
            tokens,
            Int(w1.unsafe_ptr()),
            Int(w2.unsafe_ptr()),
            Int(ws.unsafe_ptr()),
            MAX_TOKENS,
            LIMIT,
        )
    var ss: Float64 = 0
    var bad = 0
    var exact = 0
    with y_ref.map_to_host() as r:
        for i in range(slots * H):
            var v = Float64(r[i].cast[DType.float32]())
            ss += v * v
        var rms = sqrt(ss / Float64(slots * H))
        with y.map_to_host() as g:
            for i in range(slots * H):
                var gv = Float64(g[i].cast[DType.float32]())
                var rv = Float64(r[i].cast[DType.float32]())
                if g[i] == r[i]:
                    exact += 1
                # gate_up's accumulation order moves its bf16 rounding,
                # which the down GEMM spreads over the row.
                if not (abs(gv - rv) <= 0.02 * abs(rv) + 0.02 * rms):
                    bad += 1
    var ok = bad == 0
    print(
        t"tokens={tokens} mode={mode} bad={bad}"
        t" exact={Float64(exact) / Float64(slots * H)}"
        t" {'PASS' if ok else 'FAIL'}"
    )
    return ok


def main() raises:
    seed(7)
    var ctx = DeviceContext()
    var x = ctx.enqueue_create_buffer[bf16](MAX_TOKENS * H)
    var w1 = ctx.enqueue_create_buffer[bf16](E * N1 * H)
    var w2 = ctx.enqueue_create_buffer[bf16](E * H * I)
    hash_fill(ctx, x, 11, 2.0)
    hash_fill(ctx, w1, 12, 0.625)
    hash_fill(ctx, w2, 13, 0.046875)
    var ws = ctx.enqueue_create_buffer[DType.uint8](WS.bytes(MAX_TOKENS))
    var failed = 0
    for tokens in [1, 13, 64]:
        for mode in [0, 1, 2]:
            if not check_case(ctx, tokens, mode, x, w1, w2, ws):
                failed += 1
    if failed != 0:
        raise Error(failed, " cases failed")
