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

# Paired, interleaved A/B for the MXINT8 DECODE path
# (`fa_decode_hvx_ragged_paged_fp8`, `kv_is_mxint8=True`, `mx_block=128`) over a
# cache-depth and batch sweep.
#
# The lever under test is `mx_scale_group`: how many KV rows share ONE
# `width=64` load of the MXINT8 per-block scale table. The per-block multiply
# is already one `vmpy` per 64 lanes -- the minimum for a per-element apply --
# so what is left to hoist is the scale LOAD, which at one load per row sits in
# a packet of its own inside a 12-packet row body (D=256).
#
# The arms are a DOSE-RESPONSE, and it is not monotone in the obvious
# direction: the group loop has a fixed cost per group (loop setup + the
# hoisted load + the peeled row), so a small group pays that too often. Arm 0
# is the shipped default (capped at the rows one load spans = 32 at D=256, so
# one load per widen call at the production shard). `po_seed_variant` stays at
# the shipped default (3) on every arm. All arms are bit-identical by
# construction, so the numeric gate below must print `ndiff=0` for every arm at
# every depth, including the ragged D=512 tail tile.
#
# Same discipline as `bench_fa_prefill_int8_ab_sweep`: frozen comptime arms in
# ONE binary, arm order rotating per rep, and a final arm that is an
# identical-binary null control carried through the same interleave. Depths
# include lengths that are not multiples of the BN=128 tile. Emits `DSAMPLE`
# lines; aggregate offline (median + IQR + paired sign test over reps).

from max.gpu.host import Dim
from std.math import ceildiv, sqrt as std_sqrt
from std.time import perf_counter_ns

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.attention.fa_decode_hvx_ragged_paged_quantised import (
    fa_decode_hvx_ragged_paged_fp8,
    DEQ_TABLE_HWORDS,
)
from builtin_kernels.qaic.rope_split_store import mxint8_block
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES


comptime N_ARMS = 5
comptime REPS = 15  # a multiple of N_ARMS, so every arm sees every slot equally
comptime OUTER = 10
comptime N_DEPTHS = 7
comptime MAX_KV = 32800


def depth_at(i: Int) -> Int:
    """Two below the `num_cores`-tile gate, then the deep rows. 136, 1000 and
    32800 are not multiples of BN=128, so the ragged tail tile is measured."""
    if i == 0:
        return 136
    if i == 1:
        return 1000
    if i == 2:
        return 2048
    if i == 3:
        return 4096
    if i == 4:
        return 8192
    if i == 5:
        return 16384
    return 32800


@fieldwise_init
struct Rng(Copyable, Movable):
    var s: UInt32

    def next_u32(mut self) -> UInt32:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return self.s

    def next_unit(mut self) -> Float32:
        return Float32(Int(self.next_u32() & 0xFFFF)) / Float32(65536.0)


def abs_f32(x: Float32) -> Float32:
    return x if x >= Float32(0.0) else -x


def quant_int8_scaled(v: Float32, s: Float32) -> UInt8:
    var q = v / s
    var r = Int(q + Float32(0.5)) if q >= Float32(0.0) else Int(
        q - Float32(0.5)
    )
    if r > 127:
        r = 127
    if r < -127:
        r = -127
    return UInt8(r & 0xFF)


def _gen_mxint8_kv[
    D: Int, mx_block: Int
](
    kv16_h: ImmPointer[Float16, _],
    kv_elems: Int,
    base: Int,
    num_blocks: Int,
    Hkv: Int,
    page_size: Int,
    num_layers: Int,
    kv8_out: MutPointer[UInt8, _],
    scale_paged_out: MutPointer[Float16, _],
):
    """Per-block-absmax MXINT8 quantization, matching `bench_fa_decode_fp8_kv`.

    `scale_paged_out` must be sized
    `num_blocks*2*num_layers*page_size*Hkv*(D//mx_block)` -- the kernel's paged
    scale stride is `D // mx_block`.
    """
    comptime nblk = D // mx_block
    var mxmax = List(length=nblk, fill=Float32(1.0e-12))
    for i in range(base):
        var v = Float32(kv16_h.unsafe_offset(i)[])
        var db = (i % D) // mx_block
        var av = abs_f32(v)
        if av > mxmax[db]:
            mxmax[db] = av
    var mx_scale_h = List(
        length=nblk,
        fill_with=lambda (j: Int) {imm} -> Float16: Float16(
            mxmax[j] / Float32(127.0)
        ),
    )
    var scale_elems = num_blocks * 2 * num_layers * page_size * Hkv * nblk
    for i in range(scale_elems):
        scale_paged_out.unsafe_offset(i)[] = mx_scale_h[i % nblk]
    for i in range(base):
        var v = Float32(kv16_h.unsafe_offset(i)[])
        var db = (i % D) // mx_block
        kv8_out.unsafe_offset(i)[] = quant_int8_scaled(
            v, Float32(mx_scale_h[db])
        )
    for i in range(base, kv_elems):
        kv8_out.unsafe_offset(i)[] = kv8_out.unsafe_offset(i - base)[]


def arm_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    mx_block: Int,
    local_window: Int,
    po_seed_variant: Int,
    mx_scale_group: Int,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[UInt8, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    deq_table: Pointer[Float16, MutUnsafeAnyOrigin],
    mx_scale: Pointer[Float16, MutUnsafeAnyOrigin],
):
    """Production MXINT8 decode with only the A/B arm parameters varying.

    No instrumentation: the cycle-counter stores the instrumented wrapper adds
    sit inside the tile loop, which is exactly where these arms differ.
    """
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    fa_decode_hvx_ragged_paged_fp8[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        kv_is_mxint8=True,
        mx_block=mx_block,
        po_seed_variant=po_seed_variant,
        mx_scale_group=mx_scale_group,
    ](
        q,
        kv_blocks,
        output,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
        deq_table,
        mx_scale=mx_scale,
    )


def sweep_ab[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    batch_size: Int,
    mx_block: Int = mxint8_block[head_dim](),
    local_window: Int = 0,
    a0_sg: Int = 64,
    a1_sg: Int = 1,
    a2_sg: Int = 2,
    a3_sg: Int = 4,
](ctx: DeviceContext, seed: UInt32, label: String) raises:
    """Five frozen arms in one binary over a cache-depth sweep.

    Arms 0..3 are `mx_scale_group` values: arm 0 is the shipped default (capped
    inside the widen at the rows one load spans, so 64 means "as many as fit"
    = 32 at D=256, 16 at D=512), arm 1 the pre-change one-load-per-row code,
    arms 2 and 3 the small groups that expose the per-group overhead. Arm 4
    always reuses arm 0's compiled function and is the NULL CONTROL; arm 0 is
    also the reference the numeric gate is taken against, so a NEGATIVE delta
    here means an arm is faster than the shipped default.
    """
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime D = head_dim
    comptime nblk = D // mx_block
    var num_layers = 1
    var max_pages_per_seq = ceildiv(MAX_KV, page_size)
    var num_blocks = max_pages_per_seq * batch_size

    var q_elems = batch_size * H * D
    var kv_elems = num_blocks * 2 * num_layers * page_size * Hkv * D
    var scale_elems = num_blocks * 2 * num_layers * page_size * Hkv * nblk
    var o_elems = batch_size * H * D

    # Only the first `base` elements are drawn; the quantized bytes are tiled
    # over the rest, which keeps every physical page distinct (what matters for
    # transfer cost) without a per-element RNG over hundreds of millions.
    var base = page_size * Hkv * D * 2
    if base > kv_elems:
        base = kv_elems

    var q_h = List(length=q_elems, fill=Float16(0))
    var kv16_h = List(length=base, fill=Float16(0))
    var kv8_h = List(length=kv_elems, fill=UInt8(0))
    var mxs_h = List(length=scale_elems, fill=Float16(0))
    var rng = Rng(s=seed)
    for i in range(q_elems):
        q_h[i] = Float16((rng.next_unit() - 0.5))
    for i in range(base):
        kv16_h[i] = Float16((rng.next_unit() - 0.5))
    _gen_mxint8_kv[D=D, mx_block=mx_block](
        kv16_h.unsafe_ptr(),
        kv_elems,
        base,
        num_blocks,
        Hkv,
        page_size,
        num_layers,
        kv8_h.unsafe_ptr(),
        mxs_h.unsafe_ptr(),
    )

    var qoff_h = List(
        length=batch_size + 1, fill_with=lambda (b: Int) -> UInt32: UInt32(b)
    )
    var clen_h = List(length=batch_size, fill=UInt32(0))
    var lut_h = List(
        length=batch_size * max_pages_per_seq,
        fill_with=lambda (i: Int) -> UInt32: UInt32(i),
    )
    var o_h = List(length=o_elems, fill=Float16(0))
    var oref_h = List(length=o_elems, fill=Float16(0))

    var q_d = ctx.enqueue_create_buffer[.float16](q_elems)
    var kv_d = ctx.enqueue_create_buffer[.uint8](kv_elems)
    var mxs_d = ctx.enqueue_create_buffer[.float16](scale_elems)
    var o_d = ctx.enqueue_create_buffer[.float16](o_elems)
    var deq_d = ctx.enqueue_create_buffer[.float16](DEQ_TABLE_HWORDS)
    var qoff_d = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    var clen_d = ctx.enqueue_create_buffer[.uint32](batch_size)
    var lut_d = ctx.enqueue_create_buffer[.uint32](
        batch_size * max_pages_per_seq
    )
    ctx.enqueue_copy(q_d, q_h)
    ctx.enqueue_copy(kv_d, kv8_h)
    ctx.enqueue_copy(mxs_d, mxs_h)
    ctx.enqueue_copy(qoff_d, qoff_h)
    ctx.enqueue_copy(lut_d, lut_h)
    ctx.synchronize()

    comptime fn0 = arm_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        mx_block=mx_block,
        local_window=local_window,
        po_seed_variant=3,
        mx_scale_group=a0_sg,
    ]
    comptime fn1 = arm_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        mx_block=mx_block,
        local_window=local_window,
        po_seed_variant=3,
        mx_scale_group=a1_sg,
    ]
    comptime fn2 = arm_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        mx_block=mx_block,
        local_window=local_window,
        po_seed_variant=3,
        mx_scale_group=a2_sg,
    ]
    comptime fn3 = arm_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        mx_block=mx_block,
        local_window=local_window,
        po_seed_variant=3,
        mx_scale_group=a3_sg,
    ]
    var c0 = ctx.compile_function[fn0]()
    var c1 = ctx.compile_function[fn1]()
    var c2 = ctx.compile_function[fn2]()
    var c3 = ctx.compile_function[fn3]()
    # Arm 4 reuses arm 0's compiled function: a second identical compile buys
    # nothing against a tight device-kernel offload budget, and the arm is
    # still a genuine noise floor -- identical code in a different slot of the
    # same rotating interleave.
    var c4 = c0

    print("")
    print("== ARM A/B ", label, " b=", batch_size, " D=", D, " Hkv=", Hkv)
    print(
        "   arms 0..3 = mx_scale_group, arm 4 = null(arm0)  REPS=",
        REPS,
        " OUTER=",
        OUTER,
        " mx_block=",
        mx_block,
    )

    for di in range(N_DEPTHS):
        var kv = depth_at(di)
        for b in range(batch_size):
            clen_h[b] = UInt32(kv - 1)
        ctx.enqueue_copy(clen_d, clen_h)
        ctx.synchronize()

        # ---- Numeric gate: every arm against the frozen arm-0 baseline. All
        # four variants are bit-identical by construction (same scale value in
        # the same lanes -> same `vmpy` operands), so `ndiff` must be exactly 0
        # everywhere, including the ragged tail depths where the last group is
        # short. ----
        for arm in range(N_ARMS):
            if arm == 1:
                ctx.enqueue_function(
                    c1,
                    q_d,
                    kv_d,
                    o_d,
                    qoff_d,
                    clen_d,
                    lut_d,
                    max_pages_per_seq,
                    num_layers,
                    UInt32(0),
                    batch_size,
                    deq_d,
                    mxs_d,
                    grid_dim=Dim(num_cores),
                    block_dim=Dim(0x1F),
                )
            elif arm == 2:
                ctx.enqueue_function(
                    c2,
                    q_d,
                    kv_d,
                    o_d,
                    qoff_d,
                    clen_d,
                    lut_d,
                    max_pages_per_seq,
                    num_layers,
                    UInt32(0),
                    batch_size,
                    deq_d,
                    mxs_d,
                    grid_dim=Dim(num_cores),
                    block_dim=Dim(0x1F),
                )
            elif arm == 3:
                ctx.enqueue_function(
                    c3,
                    q_d,
                    kv_d,
                    o_d,
                    qoff_d,
                    clen_d,
                    lut_d,
                    max_pages_per_seq,
                    num_layers,
                    UInt32(0),
                    batch_size,
                    deq_d,
                    mxs_d,
                    grid_dim=Dim(num_cores),
                    block_dim=Dim(0x1F),
                )
            else:
                ctx.enqueue_function(
                    c0 if arm == 0 else c4,
                    q_d,
                    kv_d,
                    o_d,
                    qoff_d,
                    clen_d,
                    lut_d,
                    max_pages_per_seq,
                    num_layers,
                    UInt32(0),
                    batch_size,
                    deq_d,
                    mxs_d,
                    grid_dim=Dim(num_cores),
                    block_dim=Dim(0x1F),
                )
            ctx.synchronize()
            if arm == 0:
                ctx.enqueue_copy(oref_h, o_d)
                ctx.synchronize()
            else:
                ctx.enqueue_copy(o_h, o_d)
                ctx.synchronize()
                var err = Float32(0.0)
                var mag = Float32(0.0)
                var ndiff = 0
                var nonzero = 0
                for i in range(o_elems):
                    var r = Float32(oref_h[i])
                    var d = abs_f32(Float32(o_h[i]) - r)
                    if d > err:
                        err = d
                    if o_h[i] != oref_h[i]:
                        ndiff += 1
                    var a = abs_f32(r)
                    if a > mag:
                        mag = a
                    if a != Float32(0.0):
                        nonzero += 1
                print(
                    "DERR ",
                    label,
                    " b=",
                    batch_size,
                    " kv=",
                    kv,
                    " arm=",
                    arm,
                    " ndiff=",
                    ndiff,
                    " max_abs_err=",
                    err,
                    " ref_max=",
                    mag,
                    " nonzero=",
                    nonzero,
                )

        for rep in range(REPS):
            for slot in range(N_ARMS):
                var arm = (slot + rep) % N_ARMS
                var t0: Int = 0
                if arm == 1:
                    ctx.enqueue_function(
                        c1,
                        q_d,
                        kv_d,
                        o_d,
                        qoff_d,
                        clen_d,
                        lut_d,
                        max_pages_per_seq,
                        num_layers,
                        UInt32(0),
                        batch_size,
                        deq_d,
                        mxs_d,
                        grid_dim=Dim(num_cores),
                        block_dim=Dim(0x1F),
                    )
                    ctx.synchronize()
                    t0 = Int(perf_counter_ns())
                    for _ in range(OUTER):
                        ctx.enqueue_function(
                            c1,
                            q_d,
                            kv_d,
                            o_d,
                            qoff_d,
                            clen_d,
                            lut_d,
                            max_pages_per_seq,
                            num_layers,
                            UInt32(0),
                            batch_size,
                            deq_d,
                            mxs_d,
                            grid_dim=Dim(num_cores),
                            block_dim=Dim(0x1F),
                        )
                elif arm == 2:
                    ctx.enqueue_function(
                        c2,
                        q_d,
                        kv_d,
                        o_d,
                        qoff_d,
                        clen_d,
                        lut_d,
                        max_pages_per_seq,
                        num_layers,
                        UInt32(0),
                        batch_size,
                        deq_d,
                        mxs_d,
                        grid_dim=Dim(num_cores),
                        block_dim=Dim(0x1F),
                    )
                    ctx.synchronize()
                    t0 = Int(perf_counter_ns())
                    for _ in range(OUTER):
                        ctx.enqueue_function(
                            c2,
                            q_d,
                            kv_d,
                            o_d,
                            qoff_d,
                            clen_d,
                            lut_d,
                            max_pages_per_seq,
                            num_layers,
                            UInt32(0),
                            batch_size,
                            deq_d,
                            mxs_d,
                            grid_dim=Dim(num_cores),
                            block_dim=Dim(0x1F),
                        )
                elif arm == 3:
                    ctx.enqueue_function(
                        c3,
                        q_d,
                        kv_d,
                        o_d,
                        qoff_d,
                        clen_d,
                        lut_d,
                        max_pages_per_seq,
                        num_layers,
                        UInt32(0),
                        batch_size,
                        deq_d,
                        mxs_d,
                        grid_dim=Dim(num_cores),
                        block_dim=Dim(0x1F),
                    )
                    ctx.synchronize()
                    t0 = Int(perf_counter_ns())
                    for _ in range(OUTER):
                        ctx.enqueue_function(
                            c3,
                            q_d,
                            kv_d,
                            o_d,
                            qoff_d,
                            clen_d,
                            lut_d,
                            max_pages_per_seq,
                            num_layers,
                            UInt32(0),
                            batch_size,
                            deq_d,
                            mxs_d,
                            grid_dim=Dim(num_cores),
                            block_dim=Dim(0x1F),
                        )
                else:
                    ctx.enqueue_function(
                        c0 if arm == 0 else c4,
                        q_d,
                        kv_d,
                        o_d,
                        qoff_d,
                        clen_d,
                        lut_d,
                        max_pages_per_seq,
                        num_layers,
                        UInt32(0),
                        batch_size,
                        deq_d,
                        mxs_d,
                        grid_dim=Dim(num_cores),
                        block_dim=Dim(0x1F),
                    )
                    ctx.synchronize()
                    t0 = Int(perf_counter_ns())
                    for _ in range(OUTER):
                        ctx.enqueue_function(
                            c0 if arm == 0 else c4,
                            q_d,
                            kv_d,
                            o_d,
                            qoff_d,
                            clen_d,
                            lut_d,
                            max_pages_per_seq,
                            num_layers,
                            UInt32(0),
                            batch_size,
                            deq_d,
                            mxs_d,
                            grid_dim=Dim(num_cores),
                            block_dim=Dim(0x1F),
                        )
                ctx.synchronize()
                var ns = (Int(perf_counter_ns()) - t0) // OUTER
                print(
                    "DSAMPLE ",
                    label,
                    " b=",
                    batch_size,
                    " kv=",
                    kv,
                    " arm=",
                    arm,
                    " rep=",
                    rep,
                    " ns=",
                    ns,
                )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = q_h^
    _ = kv8_h^
    _ = mxs_h^
    _ = qoff_h^
    _ = clen_h^
    _ = lut_h^


def main() raises:
    print("== bench_fa_decode_int8_ab_sweep: MXINT8 scale-group arms ==")
    print("   REPS=", REPS, " OUTER=", OUTER)

    with DeviceContext.qaic() as ctx:
        # GLOBAL per-device shard (H=8 Hkv=1 D=512, no window).
        sweep_ab[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            batch_size=1,
        ](ctx, UInt32(0x900E0001), String("dec_global_int8"))
        sweep_ab[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            batch_size=8,
        ](ctx, UInt32(0x900E0008), String("dec_global_int8"))

        # SLIDING per-device shard (H=8 Hkv=4 D=256, window 1024).
        sweep_ab[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            page_size=128,
            batch_size=1,
            local_window=1024,
        ](ctx, UInt32(0x900E0104), String("dec_sliding_int8"))
        sweep_ab[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            page_size=128,
            batch_size=8,
            local_window=1024,
        ](ctx, UInt32(0x900E0108), String("dec_sliding_int8"))
