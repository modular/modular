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
"""Stage trace of the fused MoE experts kernel, gather on load, AI100.

Built with `-D FFN_STAMP=True` (see `ffn_trace.mojo`; the default build records
nothing). Runs `ffn_mega_combine_dispatch` with `A_LOAD_GATHER_BATCH` at the
gemma-4 26B-A4B TP=4 shard shape (hidden 2816, moe_dim 176, 128 experts, top_k
8) with random distinct top-k routing, fp16 or MXFP6 experts. The kernel stamps
every barrier, DMA wait, cross-NSP barrier and scheduler fetch of every thread;
after the last launch this bench writes, into `TEST_UNDECLARED_OUTPUTS_DIR`,

- `ffn_moe_<format>_t<tokens>.plan.json`, the plan dump of the kernel, and
- `ffn_moe_<format>_t<tokens>.trace.bin`, the launch as a binary trace, one group
  per NSP, five threads each,

both from `ffn_moe_mtrace`, which holds the per-thread program they share. The
trace is only written if every thread's events follow the program.

Run it on a device; the two files land in the test outputs:

```
./bazelw test --config=local-ai100 --cache_test_results=no \
  --test_env=FFN_TRACE_TOKENS=128 \
  //plugins/dragonfly/max/kernels/test/qaic:bench_ffn_mega_trace_mxfp6.mojo.test
```

A run packs the two files into `test.outputs/outputs.zip`. `check` verifies
every thread's events against the plan, `account` splits each building block's
time per op and wait, `cf` ranks the ops by the span their removal would save,
`page` writes an HTML view.

The target (`..._fp16` or `..._mxfp6`) picks the expert format. Environment:
`FFN_TRACE_TOKENS` (comma list of token counts, default 128; one plan and one
trace each) and `FFN_TRACE_LAUNCHES` (launches per count, default 6; the last
is traced, the earlier ones warm the kernel). `-D FFN_TRACE_HIDDEN` and
`-D FFN_TRACE_MOE_DIM` change the shape; the `_pad_only` target builds the
Qwen3.8 TP8 shape, whose last gate|up pass is pad-only.
"""

from std.math import ceildiv
from std.sys.defines import get_defined_int
from std.os import getenv
from std.time import perf_counter_ns
from max.gpu.host import DeviceBuffer, Dim

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.ffn_mega_moe import (
    FFNArena,
    ffn_mega_combine_dispatch,
    ffn_select_tile,
)
from builtin_kernels.qaic.ffn_mega_moe.ffn_io import FFN_A_LOAD_GATHER_BATCH
from builtin_kernels.qaic.ffn_mega_moe.ffn_trace import (
    FFN_STAMP,
    FFN_TRACE_SLOT_WORDS,
    FFN_TRACE_SLOTS_PER_CORE,
)
from builtin_kernels.qaic.mxfp6 import (
    MXFP6_NUM_BYTES_PER_CHUNK,
    compress_fp16_d32_weights_tensor_to_mxfp6,
    get_compressed_tensor_size,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES
from qaic_max.target import NPU_ALL_THREADS
from ffn_moe_mtrace import (
    PlanBuffer,
    Program,
    read_slots,
    write_moe_mtrace,
)
from pre_pack_crouton_test_utils import (
    pre_pack_crouton_b_transposed_npu_kernel,
)

comptime HIDDEN: Int = get_defined_int["FFN_TRACE_HIDDEN", 2816]()
comptime MOE_DIM: Int = get_defined_int["FFN_TRACE_MOE_DIM", 176]()
comptime LEG: Int = ceildiv(MOE_DIM, 32) * 32
comptime NUM_EXPERTS: Int = 128
comptime TOP_K: Int = 8
comptime NUM_CORES: Int = DRAGONFLY_NUM_CORES
comptime TAIL_SLOTS: Int = NUM_CORES * FFN_TRACE_SLOTS_PER_CORE


def _rand(mut rng: UInt32) -> UInt32:
    rng ^= rng << 13
    rng ^= rng >> 17
    rng ^= rng << 5
    return rng


def _rand_fp16(mut rng: UInt32, scale: Float64) -> Float16:
    var r = _rand(rng)
    return Float16((Float64(r & 0xFFFF) / 65536.0 * 2.0 - 1.0) * scale)


def _pack_one_expert[
    N: Int, K: Int
](
    ctx: DeviceContext, raw_h: Pointer[Float16, MutUnsafeAnyOrigin]
) raises -> List[UInt8]:
    """One `[N, K]` fp16 weight in the checkpoint's MXFP6 fixed grid, as the
    unfused matmul tests pack it (`test_ffn_mega_moe.mojo`)."""
    comptime HMX_TILE: Int = 32
    comptime num_row_tiles = ceildiv(N, HMX_TILE)
    var tile_bytes = get_compressed_tensor_size(1, HMX_TILE, K)
    var per_unit_bytes = num_row_tiles * tile_bytes
    var raw_dev = ctx.enqueue_create_buffer[.float16](N * K)
    ctx.enqueue_copy(raw_dev, raw_h)
    ctx.synchronize()
    var crouton_stride = num_row_tiles * K * HMX_TILE
    var crouton_dev = ctx.enqueue_create_buffer[.float16](crouton_stride)
    var b_raw_ptr = raw_dev.unsafe_ptr().as_unsafe_any_origin()
    var b_crouton_ptr = crouton_dev.unsafe_ptr().as_unsafe_any_origin()
    var N_i = Int32(N)
    var K_i = Int32(K)
    var kc_i = Int32(K)
    var nc_i = Int32(HMX_TILE)
    var num_cores_i = Int32(NUM_CORES)

    @__allow_legacy_any_origin_fields
    def pack_kernel() {
        var b_raw_ptr,
        var b_crouton_ptr,
        var N_i,
        var K_i,
        var kc_i,
        var nc_i,
        var num_cores_i,
    }:
        pre_pack_crouton_b_transposed_npu_kernel[.float16](
            b_raw_ptr,
            b_crouton_ptr,
            N_i,
            K_i,
            kc_i,
            nc_i,
            num_cores_i,
        )

    ctx.enqueue_closure(
        ctx.compile_closure[type_of(pack_kernel)](),
        pack_kernel,
        grid_dim=Dim(NUM_CORES),
        block_dim=Dim(NPU_ALL_THREADS),
    )
    ctx.synchronize()
    var crouton_h = List(length=crouton_stride, fill=Float16(0))
    ctx.enqueue_copy(crouton_h, crouton_dev)
    ctx.synchronize()
    comptime num_scales_per_k_d32 = HMX_TILE * ceildiv(K, HMX_TILE)
    var packed = List[UInt8](length=per_unit_bytes, fill=UInt8(0))
    for t in range(num_row_tiles):
        compress_fp16_d32_weights_tensor_to_mxfp6[
            1, 1, K * HMX_TILE, num_scales_per_k_d32
        ](
            packed.unsafe_ptr().unsafe_offset(t * tile_bytes),
            crouton_h.unsafe_ptr().unsafe_offset(t * K * HMX_TILE),
        )
    _ = raw_dev^
    _ = crouton_dev^
    return packed^


def _expert_elems[B_MXFP6: Bool]() -> Tuple[Int, Int]:
    """Gate/up and down weight size, in fp16 elements, of every expert."""
    comptime if not B_MXFP6:
        return (
            NUM_EXPERTS * 2 * MOE_DIM * HIDDEN,
            NUM_EXPERTS * HIDDEN * MOE_DIM,
        )
    else:
        var gu = (
            ceildiv(2 * LEG, 32)
            * ceildiv(HIDDEN, 128)
            * MXFP6_NUM_BYTES_PER_CHUNK
        )
        var dn = (
            ceildiv(HIDDEN, 32)
            * ceildiv(MOE_DIM, 128)
            * MXFP6_NUM_BYTES_PER_CHUNK
        )
        return (NUM_EXPERTS * gu // 2, NUM_EXPERTS * dn // 2)


def _fill_experts[
    B_MXFP6: Bool
](
    ctx: DeviceContext,
    mut gu_dev: DeviceBuffer[.float16],
    mut dn_dev: DeviceBuffer[.float16],
    mut rng: UInt32,
) raises:
    """Random weights of all experts in the format the kernel reads. MXFP6
    packs one random expert and repeats it, which leaves the bytes read per
    expert as the real layout's."""
    comptime if not B_MXFP6:
        var gu_elems = NUM_EXPERTS * 2 * MOE_DIM * HIDDEN
        var dn_elems = NUM_EXPERTS * HIDDEN * MOE_DIM
        var gu_h = List(length=gu_elems, fill=Float16(0))
        for i in range(gu_elems):
            gu_h[i] = _rand_fp16(rng, 0.05)
        var dn_h = List(length=dn_elems, fill=Float16(0))
        for i in range(dn_elems):
            dn_h[i] = _rand_fp16(rng, 0.05)
        ctx.enqueue_copy(gu_dev, gu_h)
        ctx.enqueue_copy(dn_dev, dn_h)
        ctx.synchronize()
        # These lists' last use is an async copy; keep them alive past the sync.
        _ = gu_h^
        _ = dn_h^
    else:
        var gu_raw = List(length=2 * LEG * HIDDEN, fill=Float16(0))
        for i in range(2 * LEG * HIDDEN):
            gu_raw[i] = _rand_fp16(rng, 0.05)
        var dn_raw = List(length=HIDDEN * MOE_DIM, fill=Float16(0))
        for i in range(HIDDEN * MOE_DIM):
            dn_raw[i] = _rand_fp16(rng, 0.05)
        var gu_one = _pack_one_expert[2 * LEG, HIDDEN](ctx, gu_raw.unsafe_ptr())
        var dn_one = _pack_one_expert[HIDDEN, MOE_DIM](ctx, dn_raw.unsafe_ptr())
        var gu_all = List(length=len(gu_one) * NUM_EXPERTS, fill=UInt8(0))
        var dn_all = List(length=len(dn_one) * NUM_EXPERTS, fill=UInt8(0))
        for e in range(NUM_EXPERTS):
            for i in range(len(gu_one)):
                gu_all[e * len(gu_one) + i] = gu_one[i]
            for i in range(len(dn_one)):
                dn_all[e * len(dn_one) + i] = dn_one[i]
        ctx.enqueue_copy(gu_dev, gu_all.unsafe_ptr().unsafe_bitcast[Float16]())
        ctx.enqueue_copy(dn_dev, dn_all.unsafe_ptr().unsafe_bitcast[Float16]())
        ctx.synchronize()
        print(
            "MXFP6 bytes per expert gate_up=",
            len(gu_one),
            " down=",
            len(dn_one),
            sep="",
        )
        # These lists' last use is an async copy; keep them alive past the sync.
        _ = gu_all^
        _ = dn_all^


def run_case[
    B_MXFP6: Bool
](
    ctx: DeviceContext,
    mut gu_dev: DeviceBuffer[.float16],
    mut dn_dev: DeviceBuffer[.float16],
    num_tokens: Int,
    launches: Int,
) raises:
    var total = num_tokens * TOP_K
    var rng = UInt32(0x1234567 + num_tokens)
    var route = List[Int]()
    for _ in range(num_tokens):
        var chosen = List[Int]()
        while len(chosen) < TOP_K:
            var e = Int(_rand(rng) % UInt32(NUM_EXPERTS))
            var dup = False
            for c in chosen:
                if c == e:
                    dup = True
            if not dup:
                chosen.append(e)
        for c in chosen:
            route.append(c)
    var count = List[Int]()
    for _ in range(NUM_EXPERTS):
        count.append(0)
    for i in range(total):
        count[route[i]] += 1
    var slot_of = List[Int]()
    for _ in range(NUM_EXPERTS):
        slot_of.append(-1)
    var starts_h = List(length=NUM_EXPERTS + 1, fill=UInt32(0))
    var eids_h = List(length=NUM_EXPERTS, fill=Int32(0))
    var n_active = 0
    var max_rows = 0
    starts_h[0] = UInt32(0)
    for e in range(NUM_EXPERTS):
        if count[e] > 0:
            slot_of[e] = n_active
            eids_h[n_active] = Int32(e)
            starts_h[n_active + 1] = starts_h[n_active] + UInt32(count[e])
            n_active += 1
            max_rows = max(max_rows, count[e])
    for s in range(n_active, NUM_EXPERTS):
        eids_h[s] = Int32(-1)
        starts_h[s + 1] = starts_h[s]
    var cursor = List[Int]()
    for s in range(NUM_EXPERTS):
        cursor.append(Int(starts_h[s]))
    var teo_h = List(length=total, fill=UInt32(0))
    var restore_h = List(length=total, fill=UInt32(0))
    for i in range(total):
        var s = slot_of[route[i]]
        teo_h[cursor[s]] = UInt32(i)
        restore_h[i] = UInt32(cursor[s])
        cursor[s] += 1
    var x_h = List(length=num_tokens * HIDDEN, fill=Float16(0))
    for i in range(num_tokens * HIDDEN):
        x_h[i] = _rand_fp16(rng, 0.5)
    var w_h = List(length=total, fill=Float16(0.125))

    var tail_off_bytes = (total * HIDDEN * 2 + 63) // 64 * 64
    var tail_bytes = TAIL_SLOTS * FFN_TRACE_SLOT_WORDS * 8
    var partials_elems = (tail_off_bytes + tail_bytes) // 2 + 64
    var x_dev = ctx.enqueue_create_buffer[.float16](num_tokens * HIDDEN)
    var out_dev = ctx.enqueue_create_buffer[.float16](num_tokens * HIDDEN)
    var partials_dev = ctx.enqueue_create_buffer[.float16](partials_elems)
    var starts_dev = ctx.enqueue_create_buffer[.uint32](NUM_EXPERTS + 1)
    var eids_dev = ctx.enqueue_create_buffer[.int32](NUM_EXPERTS)
    var teo_dev = ctx.enqueue_create_buffer[.uint32](total)
    var restore_dev = ctx.enqueue_create_buffer[.uint32](total)
    var w_dev = ctx.enqueue_create_buffer[.float16](total)
    ctx.enqueue_copy(x_dev, x_h)
    ctx.enqueue_copy(starts_dev, starts_h)
    ctx.enqueue_copy(eids_dev, eids_h)
    ctx.enqueue_copy(teo_dev, teo_h)
    ctx.enqueue_copy(restore_dev, restore_h)
    ctx.enqueue_copy(w_dev, w_h)
    ctx.synchronize()

    var cfg = ffn_select_tile(HIDDEN, MOE_DIM, total, B_MXFP6)
    var ar = FFNArena(cfg, HIDDEN)
    var buffers = List[PlanBuffer]()
    buffers.append(PlanBuffer("tab", 2048, 1, ar.off_tab))
    buffers.append(PlanBuffer("act", ar.act_b, 1, ar.off_act))
    buffers.append(PlanBuffer("a_cr", ar.a_cr_tile_b, ar.k1, ar.off_a_cr))
    buffers.append(PlanBuffer("bgu_raw", ar.bgu_raw_slot_b, 2, ar.off_bgu_raw))
    buffers.append(PlanBuffer("bgu_cr", ar.bgu_cr_slot_b, 2, ar.off_bgu_cr))
    buffers.append(PlanBuffer("cc_gu", ar.cc_gu_b, 1, ar.off_cc_gu))
    buffers.append(PlanBuffer("bd_raw", ar.bd_raw_slot_b, 1, ar.off_bd_raw))
    buffers.append(PlanBuffer("bd_cr", ar.bd_cr_slot_b, 1, ar.off_bd_cr))
    buffers.append(PlanBuffer("cout", ar.cout_slot_b, 2, ar.off_cout))
    var program = Program()
    var name = String(
        "ffn_moe_", "mxfp6" if B_MXFP6 else "fp16", "_t", num_tokens
    )
    var part_h = List(length=partials_elems, fill=Float16(0))
    for launch in range(launches):
        var t0 = perf_counter_ns()
        ffn_mega_combine_dispatch[
            TOP_K=TOP_K,
            loss_scale_recip=1,
            B_MXFP6=B_MXFP6,
            A_LOAD=FFN_A_LOAD_GATHER_BATCH,
        ](
            ctx,
            x_dev.unsafe_ptr().as_unsafe_any_origin(),
            gu_dev.unsafe_ptr().as_unsafe_any_origin(),
            dn_dev.unsafe_ptr().as_unsafe_any_origin(),
            out_dev.unsafe_ptr().as_unsafe_any_origin(),
            partials_dev.unsafe_ptr().as_unsafe_any_origin(),
            starts_dev.unsafe_ptr().as_unsafe_any_origin(),
            eids_dev.unsafe_ptr().as_unsafe_any_origin(),
            restore_dev.unsafe_ptr().as_unsafe_any_origin(),
            w_dev.unsafe_ptr().as_unsafe_any_origin(),
            teo_dev.unsafe_ptr().as_unsafe_any_origin(),
            NUM_EXPERTS,
            HIDDEN,
            MOE_DIM,
            cfg.mc,
            cfg.kc1,
            cfg.nc2,
            cfg.ncg,
            cfg.ncgu,
            num_tokens,
            total,
            cfg.hmx_strips,
            cfg.nc1,
            cfg.arb,
            cfg.a_stages,
            cfg.bd_slots,
        )
        ctx.synchronize()
        var t1 = perf_counter_ns()
        print(
            "WALL nt=", num_tokens, " launch=", launch, " ns=", t1 - t0, sep=""
        )
        if launch + 1 < launches:
            continue
        ctx.enqueue_copy(part_h, partials_dev)
        ctx.synchronize()
        var tail = (
            part_h.unsafe_ptr()
            .unsafe_bitcast[UInt8]()
            .unsafe_offset(tail_off_bytes)
            .unsafe_bitcast[UInt64]()
        )
        var outputs = getenv("TEST_UNDECLARED_OUTPUTS_DIR", ".")
        var summary = write_moe_mtrace(
            program,
            read_slots(tail, NUM_CORES),
            num_tokens,
            name,
            buffers,
            ar.peak,
            String(outputs, "/", name, ".plan.json"),
            String(outputs, "/", name, ".trace.bin"),
        )
        print(
            "TRACE",
            name,
            "active_experts=",
            n_active,
            "rows=",
            total,
            "critical_core=",
            summary.critical_core,
            "kernel_us=",
            summary.span_us,
            "clock_hz=",
            summary.clock_hz,
            "events_dropped=",
            summary.events_dropped,
            sep=" ",
        )
    # These lists' last use is an async copy; keep them alive past the sync.
    _ = x_h^
    _ = w_h^
    _ = teo_h^
    _ = restore_h^
    _ = starts_h^
    _ = eids_h^


def _tokens() -> List[Int]:
    var out = List[Int]()
    var cur = 0
    var any = False
    for ch in getenv("FFN_TRACE_TOKENS", "128").codepoints():
        var d = Int(ch)
        if d == 44:
            if any:
                out.append(cur)
            cur = 0
            any = False
        else:
            cur = cur * 10 + (d - 48)
            any = True
    if any:
        out.append(cur)
    return out^


def run_all[
    B_MXFP6: Bool
](ctx: DeviceContext, tokens: List[Int], launches: Int) raises:
    var sizes = _expert_elems[B_MXFP6]()
    var gu_dev = ctx.enqueue_create_buffer[.float16](sizes[0])
    var dn_dev = ctx.enqueue_create_buffer[.float16](sizes[1])
    var rng = UInt32(0xBADC0DE)
    _fill_experts[B_MXFP6](ctx, gu_dev, dn_dev, rng)
    for nt in tokens:
        run_case[B_MXFP6](ctx, gu_dev, dn_dev, nt, launches)


def main() raises:
    comptime if not FFN_STAMP:
        raise Error("bench_ffn_mega_trace: build with -D FFN_STAMP=True")
    var format = getenv("FFN_TRACE_FORMAT", "fp16")
    var launches = Int(getenv("FFN_TRACE_LAUNCHES", "6"))
    var tokens = _tokens()
    if format != "fp16" and format != "mxfp6":
        raise Error("FFN_TRACE_FORMAT must be fp16 or mxfp6, got " + format)
    with DeviceContext.qaic() as ctx:
        if format == "mxfp6":
            run_all[True](ctx, tokens, launches)
        else:
            run_all[False](ctx, tokens, launches)
