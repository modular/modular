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

# Correctness: paged-KV FA decode vs fp32 paged SDPA reference.
#
# Covers Gemma 4 decode shapes (sliding D=256, global D=512), B=1 and B=4
# mixed kv, and sliding-window masking. Tolerance is the fp16 noise floor.

from max.gpu.host import DeviceContext
from std.math import ceildiv, exp as std_exp, sqrt as std_sqrt

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.attention.fa_decode_hvx_ragged_paged import (
    FA_DECODE_LOAD_THREAD_ID,
    FA_DECODE_NUM_HVX,
    FA_DECODE_THREAD_MASK,
    fa_decode_hvx_ragged_paged,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES, global_barrier
from qaic_max.target import NPU_ALL_THREADS

from sparse_test_utils import (
    Rng,
    SELECT_ALL,
    SELECT_EMPTY_ROWS,
    SELECT_HOLES,
    SELECT_ROW_SUBSETS,
    fill_indexer_lists,
    sparse_reference_fp32,
)


# Optional one-core, one-head, one-tile production-configuration probe. Keep it
# disabled for the full random decode suite.
comptime FA_DECODE_NATIVE_PROBE: Bool = False
comptime FA_DECODE_TEST_NUM_HVX: Int = FA_DECODE_NUM_HVX
comptime FA_DECODE_TEST_LOAD_THREAD_ID: Int = FA_DECODE_LOAD_THREAD_ID
comptime FA_DECODE_TEST_LAUNCH_MASK: UInt32 = FA_DECODE_THREAD_MASK
# `global_barrier` waits on every thread of the arch, including the DMA thread
# that the decode set leaves out on aic200, so a trailing barrier needs a launch
# of all threads. The kernel returns early on threads with no role.
comptime FA_DECODE_TEST_BARRIER_LAUNCH_MASK: UInt32 = UInt32(NPU_ALL_THREADS)


def fa_paged_decode_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    local_window: Int = 0,
    num_hvx_threads: Int = FA_DECODE_TEST_NUM_HVX,
    load_thread_id: Int = FA_DECODE_TEST_LOAD_THREAD_ID,
    has_sink: Bool = False,
    selected_block_count: Int = 0,
    hvx_unit_cores: Int = 0,
    trailing_barrier: Bool = False,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    sinks: Pointer[Float16, MutUnsafeAnyOrigin],
    selected_blocks: Pointer[Int32, MutUnsafeAnyOrigin],
    total_rows: Int,
):
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    fa_decode_hvx_ragged_paged[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        num_hvx_threads=num_hvx_threads,
        load_thread_id=load_thread_id,
        has_sink=has_sink,
        selected_block_count=selected_block_count,
        hvx_unit_cores=hvx_unit_cores,
    ](
        q,
        kv_blocks,
        output,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        max_pages_per_seq,
        num_layers,
        UInt32(layer_idx),
        batch_size,
        scale,
        sinks=sinks,
        selected_blocks=selected_blocks,
        total_rows=total_rows,
    )
    # The composed decode kernels follow attention with a cross-NSP barrier
    # announced by thread 0, not by the thread that issued the pairwise
    # exchange's last multicast.
    comptime if trailing_barrier:
        global_barrier[num_cores]()


def sdpa_paged_ref_fp32(
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    o_ref: Pointer[Float32, MutUnsafeAnyOrigin],
    lut: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    num_layers: Int,
    layer_idx: Int,
    batch_size: Int,
    max_pages_per_seq: Int,
    local_window: Int = 0,
    sinks: Pointer[Float16, MutUnsafeAnyOrigin] = Pointer[
        Float16, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    has_sink: Bool = False,
):
    """Fp32 reference: paged SDPA for q_len=1 per batch.

    When `local_window > 0`, masks kv positions older than the last
    `local_window` tokens.
    """
    var H = n_heads
    var Hkv = n_kv_heads
    var D = head_dim
    var group_size = H // Hkv
    var inv_sqrt_d = Float32(1.0) / std_sqrt(Float32(head_dim))
    var layer_stride = page_size * Hkv * D
    var dim1_stride = num_layers * layer_stride
    var block_stride = 2 * dim1_stride

    for b in range(batch_size):
        var q_seq_start = Int(q_offsets.unsafe_offset(b)[])
        var q_len_b = Int(q_offsets.unsafe_offset(b + 1)[]) - q_seq_start
        if q_len_b != 1:
            continue
        var cache_len_b = Int(cache_lengths.unsafe_offset(b)[])
        var kv_len_b = cache_len_b + q_len_b
        var scores = List(length=kv_len_b, fill=Float32(0))
        var kept_low: Int = 0
        if local_window > 0 and kv_len_b > local_window:
            kept_low = kv_len_b - local_window
        for h in range(H):
            var kv_h = h // group_size
            var max_s = Float32(-1.0e30)
            for c in range(kv_len_b):
                if c < kept_low:
                    scores[c] = Float32(-1.0e30)
                    continue
                var page_idx, row_in_page = divmod(c, page_size)
                var block_id = Int(
                    lut.unsafe_offset(b * max_pages_per_seq + page_idx)[]
                )
                var k_base = (
                    block_id * block_stride
                    + 0 * dim1_stride
                    + layer_idx * layer_stride
                    + row_in_page * (Hkv * D)
                    + kv_h * D
                )
                var acc = Float32(0.0)
                for d in range(D):
                    var qv = q.unsafe_offset(
                        q_seq_start * H * D + h * D + d
                    )[].cast[DType.float32]()
                    var kv = kv_blocks.unsafe_offset(k_base + d)[].cast[
                        .float32
                    ]()
                    acc += qv * kv
                scores[c] = acc * inv_sqrt_d
                if scores[c] > max_s:
                    max_s = scores[c]
            var ssum = Float32(0.0)
            for c in range(kv_len_b):
                scores[c] = std_exp(scores[c] - max_s)
                ssum += scores[c]
            if has_sink:
                ssum += std_exp(
                    sinks.unsafe_offset(h)[].cast[.float32]() - max_s
                )
            var inv_sum = Float32(1.0) / ssum
            for d in range(D):
                var acc2 = Float32(0.0)
                for c in range(kv_len_b):
                    var page_idx, row_in_page = divmod(c, page_size)
                    var block_id = Int(
                        lut.unsafe_offset(b * max_pages_per_seq + page_idx)[]
                    )
                    var v_base = (
                        block_id * block_stride
                        + 1 * dim1_stride
                        + layer_idx * layer_stride
                        + row_in_page * (Hkv * D)
                        + kv_h * D
                    )
                    var vv = kv_blocks.unsafe_offset(v_base + d)[].cast[
                        .float32
                    ]()
                    acc2 += scores[c] * vv * inv_sum
                o_ref.unsafe_offset(q_seq_start * H * D + h * D + d)[] = acc2


def max_abs_err(
    got: Pointer[Float16, MutUnsafeAnyOrigin],
    want: Pointer[Float32, MutUnsafeAnyOrigin],
    n: Int,
) -> Float32:
    var m = Float32(0.0)
    for i in range(n):
        var g = got.unsafe_offset(i)[].cast[.float32]()
        # `NaN > m` is false, so a NaN output (an empty row's 0/0) would pass.
        if g != g:
            return Float32(1.0e30)
        var e = abs(g - want.unsafe_offset(i)[])
        if e > m:
            m = e
    return m


def run_shape[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    batch_size: Int = 1,
    local_window: Int = 0,
    uniform_v: Bool = False,
    has_sink: Bool = False,
    # Block-sparse run: each (KV head, request) list holds this many block ids
    # (`SELECT_ALL` or `SELECT_ROW_SUBSETS`, see `fill_indexer_lists`). All
    # blocks must match the dense kernel bit for bit; a subset must match the
    # sparse reference. The page table is reversed so that logical and
    # physical block ids cannot be confused.
    selected_block_count: Int = 0,
    selection: Int = SELECT_ALL,
    # Draft tokens per request (each is a decode unit of its own; `kv_lens` is
    # the length after the step) and cores per unit (0 = the default
    # distribution).
    tokens: Int = 1,
    hvx_unit_cores: Int = 0,
    trailing_barrier: Bool = False,
](
    ctx: DeviceContext,
    kv_lens: Array[Int, batch_size],
    seed: UInt32,
    label: String,
) raises -> Bool:
    """Multi-batch paged decode test. kv_lens[b] is per-batch kv length.

    Each batch's paged cache occupies a disjoint contiguous range of
    blocks: batch 0 uses blocks [0, max_pages_per_seq), batch 1 uses
    [max_pages_per_seq, 2*max_pages_per_seq), etc. The LUT is filled
    accordingly. This exercises non-zero block_ids for B>1.
    """
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime D = head_dim
    # A unit of more cores than the chip has is a unit of all of them.
    comptime unit_cores_effective = min(hvx_unit_cores, num_cores)
    var q_len = tokens
    var num_layers = 1
    var max_kv = 0
    for b in range(batch_size):
        if kv_lens[b] > max_kv:
            max_kv = kv_lens[b]
    var max_pages_per_seq = ceildiv(max_kv, page_size)
    var num_blocks = max_pages_per_seq * batch_size

    var total_q = q_len * batch_size
    var q_elems = total_q * H * D
    var kv_blocks_elems = num_blocks * 2 * num_layers * page_size * Hkv * D
    var o_elems = total_q * H * D

    var q_host = List(length=q_elems, fill=Float16(0))
    var kv_blocks_host = List(length=kv_blocks_elems, fill=Float16(0))
    # A sentinel, not zero: an empty row's reference is 0, so a zero-filled
    # buffer cannot tell a row the kernel wrote from one it skipped.
    var o_host = List(
        length=o_elems,
        fill=Float16(-7.0) if selected_block_count > 0 else Float16(0),
    )
    var o_ref = List(length=o_elems, fill=Float32(0))

    var rng = Rng(s=seed)
    # Sink logits in [3, 9]: exp(sink) is comparable to the number of keys
    # these cases attend over, so each head's sink takes a large, varied share
    # of its weight.
    var sinks_host = List(length=H, fill=Float16(0))
    for h in range(H):
        sinks_host[h] = Float16(3.0 + rng.next_unit() * 6.0)
    for i in range(q_elems):
        comptime if uniform_v:
            q_host[i] = Float16(0)
        else:
            q_host[i] = Float16((rng.next_unit() - 0.5))
    for i in range(kv_blocks_elems):
        comptime if uniform_v:
            kv_blocks_host[i] = Float16(0)
        else:
            kv_blocks_host[i] = Float16((rng.next_unit() - 0.5))

    var q_offsets_host = List(length=batch_size + 1, fill=UInt32(0))
    for b in range(batch_size):
        q_offsets_host[b + 1] = q_offsets_host[b] + UInt32(q_len)
    var cache_lengths_host = List(
        length=batch_size,
        fill_with=lambda (b: Int) {imm kv_lens, imm q_len} -> UInt32: UInt32(
            kv_lens[b] - q_len
        ),
    )
    # Per-batch LUT: batch b's page i → block (b * max_pages_per_seq + i).
    # Disjoint block ranges per batch exercise non-trivial block_id math.
    var lut_host = List(length=batch_size * max_pages_per_seq, fill=UInt32(0))
    for b in range(batch_size):
        for i in range(max_pages_per_seq):
            lut_host[b * max_pages_per_seq + i] = UInt32(
                b * max_pages_per_seq
                + (max_pages_per_seq - 1 - i if selected_block_count > 0 else i)
            )
    var sel_host = List(
        length=Hkv * total_q * max(selected_block_count, 1), fill=Int32(0)
    )
    comptime if selected_block_count > 0:
        fill_indexer_lists(
            sel_host.unsafe_ptr(),
            Hkv,
            batch_size,
            q_offsets_host.unsafe_ptr(),
            cache_lengths_host.unsafe_ptr(),
            selected_block_count,
            page_size,
            selection,
            rng,
        )

    # Q=K=0 and V=1 makes every expected output exactly 1. This catches
    # dropped PV rows directly, without random-data or tolerance ambiguity.
    comptime if uniform_v:
        var layer_stride = page_size * Hkv * D
        var dim1_stride = num_layers * layer_stride
        var block_stride = 2 * dim1_stride
        for b in range(batch_size):
            for c in range(kv_lens[b]):
                var page_idx, row_in_page = divmod(c, page_size)
                var block_id = Int(lut_host[b * max_pages_per_seq + page_idx])
                for kh in range(Hkv):
                    var v_base = (
                        block_id * block_stride
                        + dim1_stride
                        + row_in_page * Hkv * D
                        + kh * D
                    )
                    for d in range(D):
                        kv_blocks_host[v_base + d] = Float16(1)

    comptime if selected_block_count > 0:
        sparse_reference_fp32(
            q_host.unsafe_ptr(),
            kv_blocks_host.unsafe_ptr(),
            o_ref.unsafe_ptr(),
            q_offsets_host.unsafe_ptr(),
            cache_lengths_host.unsafe_ptr(),
            lut_host.unsafe_ptr(),
            sel_host.unsafe_ptr(),
            selected_block_count,
            max_pages_per_seq,
            batch_size,
            H,
            Hkv,
            D,
            page_size,
            local_window,
        )
    else:
        sdpa_paged_ref_fp32(
            q_host.unsafe_ptr(),
            kv_blocks_host.unsafe_ptr(),
            o_ref.unsafe_ptr(),
            lut_host.unsafe_ptr(),
            cache_lengths_host.unsafe_ptr(),
            q_offsets_host.unsafe_ptr(),
            H,
            Hkv,
            D,
            page_size,
            num_layers,
            0,
            batch_size,
            max_pages_per_seq,
            local_window=local_window,
            sinks=sinks_host.unsafe_ptr(),
            has_sink=has_sink,
        )

    var q_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var sinks_dev = ctx.enqueue_create_buffer[.float16](H)
    ctx.enqueue_copy(sinks_dev, sinks_host)
    var kv_dev = ctx.enqueue_create_buffer[.float16](kv_blocks_elems)
    var o_dev = ctx.enqueue_create_buffer[.float16](o_elems)
    var qoff_dev = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    var clen_dev = ctx.enqueue_create_buffer[.uint32](batch_size)
    var lut_dev = ctx.enqueue_create_buffer[.uint32](
        batch_size * max_pages_per_seq
    )
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(kv_dev, kv_blocks_host)
    ctx.enqueue_copy(o_dev, o_host)
    ctx.enqueue_copy(qoff_dev, q_offsets_host)
    ctx.enqueue_copy(clen_dev, cache_lengths_host)
    ctx.enqueue_copy(lut_dev, lut_host)
    var sel_dev = ctx.enqueue_create_buffer[.int32](
        Hkv * total_q * max(selected_block_count, 1)
    )
    ctx.enqueue_copy(sel_dev, sel_host)
    var o_dense = List(length=o_elems, fill=Float16(0))
    var o_dev_dense = ctx.enqueue_create_buffer[.float16](o_elems)

    comptime kernel = fa_paged_decode_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        local_window=local_window,
        has_sink=has_sink,
        selected_block_count=selected_block_count,
        hvx_unit_cores=unit_cores_effective,
        trailing_barrier=trailing_barrier,
    ]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        # Launch the production decode set: T0-T7 plus T8 on aic200, where T7
        # exits before the first barrier; T0-T3 plus T4 on aic100.
        NPUExecutionConfiguration(
            num_cores=num_cores,
            core_thread_mask=UInt32(
                FA_DECODE_TEST_BARRIER_LAUNCH_MASK if trailing_barrier else FA_DECODE_TEST_LAUNCH_MASK
            ),
        ),
        compiled,
        q_dev,
        kv_dev,
        o_dev,
        qoff_dev,
        clen_dev,
        lut_dev,
        max_pages_per_seq,
        num_layers,
        UInt32(0),
        batch_size,
        sinks_dev,
        sel_dev,
        total_q,
    )
    ctx.enqueue_copy(o_host, o_dev)
    comptime if selected_block_count > 0:
        # The dense kernel over the same cache.
        comptime dense_kernel = fa_paged_decode_kernel[
            num_cores=num_cores,
            n_heads=H,
            n_kv_heads=Hkv,
            head_dim=D,
            page_size=page_size,
            local_window=local_window,
            hvx_unit_cores=unit_cores_effective,
        ]
        var dense_compiled = ctx.compile_function[dense_kernel]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(
                num_cores=num_cores,
                core_thread_mask=UInt32(FA_DECODE_TEST_LAUNCH_MASK),
            ),
            dense_compiled,
            q_dev,
            kv_dev,
            o_dev_dense,
            qoff_dev,
            clen_dev,
            lut_dev,
            max_pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            sinks_dev,
            sel_dev,
            total_q,
        )
        ctx.enqueue_copy(o_dense, o_dev_dense)
    ctx.synchronize()

    var err = max_abs_err(
        o_host.unsafe_ptr(),
        o_ref.unsafe_ptr(),
        o_elems,
    )
    var tolerance = Float32(1.0e-3) if uniform_v else Float32(1.0e-2)
    var ok = err < tolerance
    comptime if selected_block_count > 0:
        var mismatches = 0
        var vs_dense = Float32(0)
        for i in range(o_elems):
            if o_host[i].to_bits() != o_dense[i].to_bits():
                mismatches += 1
            vs_dense = max(
                vs_dense,
                abs(o_host[i].cast[.float32]() - o_dense[i].cast[.float32]()),
            )
        # All blocks: the dense walk, bit for bit (a window bounds the dense
        # walk and splits its tiles across cores differently, so only the
        # reference applies there). A subset must differ from dense by more
        # than the error, or the selection did nothing.
        if selection == SELECT_ALL and local_window == 0:
            ok = ok and mismatches == 0
        elif selection != SELECT_ALL:
            ok = ok and vs_dense > err
        print(
            "    sparse k=",
            selected_block_count,
            " bit_mismatches=",
            mismatches,
            " vs_dense=",
            vs_dense,
        )
    # Negative control: without its sinks the reference must be far from the
    # output, or the sink cases could pass with the sinks ignored.
    if has_sink:
        sdpa_paged_ref_fp32(
            q_host.unsafe_ptr(),
            kv_blocks_host.unsafe_ptr(),
            o_ref.unsafe_ptr(),
            lut_host.unsafe_ptr(),
            cache_lengths_host.unsafe_ptr(),
            q_offsets_host.unsafe_ptr(),
            H,
            Hkv,
            D,
            page_size,
            num_layers,
            0,
            batch_size,
            max_pages_per_seq,
            local_window=local_window,
        )
        var err_no_sink = max_abs_err(
            o_host.unsafe_ptr(),
            o_ref.unsafe_ptr(),
            o_elems,
        )
        print("    err vs no-sink reference =", err_no_sink)
        ok = ok and err_no_sink > 10 * err
    print(
        "  ",
        label,
        " D=",
        D,
        " B=",
        batch_size,
        " max_kv=",
        max_kv,
        " ps=",
        page_size,
        " max_abs_err=",
        err,
        " PASS" if ok else " FAIL",
    )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = sel_host^
    _ = sinks_host^
    return ok


def main() raises:
    print("== test_fa_decode_hvx_ragged_paged: paged decode correctness ==")
    var all_ok = True
    # Launch on exactly the cores the arch has: DRAGONFLY_NUM_CORES = sm_count,
    # 16 on aic100 / 4 on aic200 (matches the production dispatch
    # `FA_NUM_CORES = DRAGONFLY_NUM_CORES`). A hardcoded 16 launches grid_dim=16 on
    # aic200's 4 physical cores; the kernel's head->core partition is keyed on
    # `num_cores`, so it hands heads 8..31 to logical cores that never run and
    # leaves those output rows zero. `max_abs_err` then tracks the true output
    # magnitude (~1/sqrt(kv)) of the missing heads -- largest at shallow kv.
    comptime num_cores = DRAGONFLY_NUM_CORES
    with DeviceContext.qaic() as ctx:
        comptime if FA_DECODE_NATIVE_PROBE:
            print(
                "  decode T8-load probe HVX threads=",
                FA_DECODE_TEST_NUM_HVX,
                " load thread=",
                FA_DECODE_TEST_LOAD_THREAD_ID,
                " launch mask=",
                Int(FA_DECODE_TEST_LAUNCH_MASK),
            )
            var kv_probe = Array[Int, 1](fill=128)
            var ok_probe = run_shape[
                num_cores=1,
                n_heads=1,
                n_kv_heads=1,
                head_dim=512,
                page_size=128,
                batch_size=1,
            ](
                ctx,
                kv_probe,
                UInt32(0xBADCAF80),
                String("HVX-count one-tile"),
            )
            if not ok_probe:
                raise Error("decode HVX-count probe failed")
            return

        # Single-batch shapes.
        var kv_s1k = Array[Int, 1](fill=1024)
        var ok_s_1k = run_shape[
            num_cores=num_cores,
            n_heads=32,
            n_kv_heads=8,
            head_dim=256,
            page_size=128,
            batch_size=1,
        ](ctx, kv_s1k, UInt32(0xBADCAFE1), String("g4 sliding   B=1"))
        all_ok = all_ok and ok_s_1k
        var kv_d128 = Array[Int, 1](fill=135)
        var ok_d128 = run_shape[
            num_cores=num_cores,
            n_heads=4,
            n_kv_heads=2,
            head_dim=128,
            page_size=128,
            batch_size=1,
            uniform_v=True,
        ](ctx, kv_d128, UInt32(0xBADCAF81), String("D128 PV regression"))
        all_ok = all_ok and ok_d128
        var kv_s4k = Array[Int, 1](fill=4096)
        var ok_s_4k = run_shape[
            num_cores=num_cores,
            n_heads=32,
            n_kv_heads=8,
            head_dim=256,
            page_size=128,
            batch_size=1,
        ](ctx, kv_s4k, UInt32(0xBADCAFE2), String("g4 sliding   B=1"))
        all_ok = all_ok and ok_s_4k
        var kv_g1k = Array[Int, 1](fill=1024)
        var ok_g_1k = run_shape[
            num_cores=num_cores,
            n_heads=32,
            n_kv_heads=4,
            head_dim=512,
            page_size=128,
            batch_size=1,
        ](ctx, kv_g1k, UInt32(0xBADCAFE3), String("g4 global    B=1"))
        all_ok = all_ok and ok_g_1k
        var kv_g2k = Array[Int, 1](fill=2048)
        var ok_g_2k = run_shape[
            num_cores=num_cores,
            n_heads=32,
            n_kv_heads=4,
            head_dim=512,
            page_size=128,
            batch_size=1,
        ](ctx, kv_g2k, UInt32(0xBADCAFE4), String("g4 global    B=1"))
        all_ok = all_ok and ok_g_2k

        # One sequence past 1024 pages per row: 1100 pages of 128
        # tokens. The VTCM table copy holds 32 x 1024 entries in
        # total, so a single sequence this deep fits only under the total
        # bound. uniform_v makes every expected output exactly 1, so a row
        # the kernel skips cannot pass.
        var kv_g_deep = Array[Int, 1](fill=140800)
        var ok_g_deep = run_shape[
            num_cores=num_cores,
            n_heads=1,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            batch_size=1,
            uniform_v=True,
        ](ctx, kv_g_deep, UInt32(0xBADCAFE7), String("g4 deep 1100pg"))
        all_ok = all_ok and ok_g_deep

        # Multi-batch with mixed kv_lens.
        var kv_s_b4: Array[Int, 4] = [1024, 2048, 1536, 4096]
        var ok_s_b4 = run_shape[
            num_cores=num_cores,
            n_heads=32,
            n_kv_heads=8,
            head_dim=256,
            page_size=128,
            batch_size=4,
        ](ctx, kv_s_b4, UInt32(0xBADCAFE5), String("g4 sliding   B=4"))
        all_ok = all_ok and ok_s_b4

        var kv_g_b2: Array[Int, 2] = [1024, 2048]
        var ok_g_b2 = run_shape[
            num_cores=num_cores,
            n_heads=32,
            n_kv_heads=4,
            head_dim=512,
            page_size=128,
            batch_size=2,
        ](ctx, kv_g_b2, UInt32(0xBADCAFE6), String("g4 global    B=2"))
        all_ok = all_ok and ok_g_b2

        # Sliding-window decode at sw=1024 across three kv regimes
        # (mask no-op, mask on first tile, majority masked) plus mixed
        # batch.
        var kv_sw_below = Array[Int, 1](fill=512)
        var ok_sw_below = run_shape[
            num_cores=num_cores,
            n_heads=32,
            n_kv_heads=8,
            head_dim=256,
            page_size=128,
            batch_size=1,
            local_window=1024,
        ](
            ctx,
            kv_sw_below,
            UInt32(0xBADCAFEA),
            String("g4 sliding   B=1 sw=1024 kv=512"),
        )
        all_ok = all_ok and ok_sw_below

        var kv_sw_at = Array[Int, 1](fill=1024)
        var ok_sw_at = run_shape[
            num_cores=num_cores,
            n_heads=32,
            n_kv_heads=8,
            head_dim=256,
            page_size=128,
            batch_size=1,
            local_window=1024,
        ](
            ctx,
            kv_sw_at,
            UInt32(0xBADCAFEB),
            String("g4 sliding   B=1 sw=1024 kv=1024"),
        )
        all_ok = all_ok and ok_sw_at

        var kv_sw_above = Array[Int, 1](fill=4096)
        var ok_sw_above = run_shape[
            num_cores=num_cores,
            n_heads=32,
            n_kv_heads=8,
            head_dim=256,
            page_size=128,
            batch_size=1,
            local_window=1024,
        ](
            ctx,
            kv_sw_above,
            UInt32(0xBADCAFEC),
            String("g4 sliding   B=1 sw=1024 kv=4096"),
        )
        all_ok = all_ok and ok_sw_above

        var kv_sw_b4: Array[Int, 4] = [512, 1024, 2048, 4096]
        var ok_sw_b4 = run_shape[
            num_cores=num_cores,
            n_heads=32,
            n_kv_heads=8,
            head_dim=256,
            page_size=128,
            batch_size=4,
            local_window=1024,
        ](
            ctx,
            kv_sw_b4,
            UInt32(0xBADCAFED),
            String("g4 sliding   B=4 sw=1024 mixed"),
        )
        all_ok = all_ok and ok_sw_b4

        # cache=128 depth: exactly one full 128-key packed tile (kv=128) and a
        # full packed tile + 1-key tail (kv=129) at the Gemma-4 *real* group
        # configs (sliding Hkv=16 group_size=2, global Hkv=4 group_size=8).
        # The prior shapes only cover kv >= 512; this is the decode depth the
        # timing test hits (GEMMA4_PREFILL_LEN=128) and the first place the
        # packed QK path fires in-model.
        var kv_g4s_128 = Array[Int, 1](fill=128)
        var ok_g4s_128 = run_shape[
            num_cores=num_cores,
            n_heads=32,
            n_kv_heads=16,
            head_dim=256,
            page_size=128,
            batch_size=1,
            local_window=1024,
        ](ctx, kv_g4s_128, UInt32(0xBADCAF80), String("g4 sliding real kv=128"))
        all_ok = all_ok and ok_g4s_128

        var kv_g4s_129 = Array[Int, 1](fill=129)
        var ok_g4s_129 = run_shape[
            num_cores=num_cores,
            n_heads=32,
            n_kv_heads=16,
            head_dim=256,
            page_size=128,
            batch_size=1,
            local_window=1024,
        ](ctx, kv_g4s_129, UInt32(0xBADCAF81), String("g4 sliding real kv=129"))
        all_ok = all_ok and ok_g4s_129

        var kv_g4g_128 = Array[Int, 1](fill=128)
        var ok_g4g_128 = run_shape[
            num_cores=num_cores,
            n_heads=32,
            n_kv_heads=4,
            head_dim=512,
            page_size=128,
            batch_size=1,
        ](ctx, kv_g4g_128, UInt32(0xBADCAF82), String("g4 global real kv=128"))
        all_ok = all_ok and ok_g4g_128

        var kv_g4g_129 = Array[Int, 1](fill=129)
        var ok_g4g_129 = run_shape[
            num_cores=num_cores,
            n_heads=32,
            n_kv_heads=4,
            head_dim=512,
            page_size=128,
            batch_size=1,
        ](ctx, kv_g4g_129, UInt32(0xBADCAF83), String("g4 global real kv=129"))
        all_ok = all_ok and ok_g4g_129

        # TP=4 per-device SHARD configs: heads are column-sharded across the 4
        # devices, so each device's decode kernel sees n_heads=32/4=8 (sliding
        # n_kv_heads=16/4=4, global n_kv_heads=4/4=1). With num_cores arch-derived
        # (DRAGONFLY_NUM_CORES): on aic100 (16) n_heads < num_cores, so heads_per_core=0,
        # cores 0..7 take one head each and 8..15 early-return; on aic200 (4)
        # n_heads > num_cores, so cores 0..3 take 2 heads each. The prior shapes
        # all used n_heads=32 (>= num_cores on both archs); this exercises the
        # sharded regime the TP=4 model actually runs at cache=128.
        var kv_shs_128 = Array[Int, 1](fill=128)
        var ok_shs_128 = run_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            page_size=128,
            batch_size=1,
            local_window=1024,
        ](
            ctx,
            kv_shs_128,
            UInt32(0xBADCAF90),
            String("g4 sliding shard kv=128"),
        )
        all_ok = all_ok and ok_shs_128

        var kv_shs_129 = Array[Int, 1](fill=129)
        var ok_shs_129 = run_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            page_size=128,
            batch_size=1,
            local_window=1024,
        ](
            ctx,
            kv_shs_129,
            UInt32(0xBADCAF91),
            String("g4 sliding shard kv=129"),
        )
        all_ok = all_ok and ok_shs_129

        var kv_shg_128 = Array[Int, 1](fill=128)
        var ok_shg_128 = run_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            batch_size=1,
        ](ctx, kv_shg_128, UInt32(0xBADCAF92), String("g4 global shard kv=128"))
        all_ok = all_ok and ok_shg_128

        var kv_shg_129 = Array[Int, 1](fill=129)
        var ok_shg_129 = run_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            batch_size=1,
        ](ctx, kv_shg_129, UInt32(0xBADCAF93), String("g4 global shard kv=129"))
        all_ok = all_ok and ok_shg_129

        # Deep TP=4 shard depths. The shard rows above stop at kv=129, so they
        # only reach the degenerate tile counts (1 and 2). These walk many
        # tiles per core, cross a non-multiple-of-BN depth (2040 = 15 full
        # tiles + a 120-row tail), run a mixed multi-batch shard (the same
        # (b, head) exchange repeated, which is where a cross-core handshake
        # would leak state between batches), and put a deep SLIDING shard
        # window where the low half of the tile range is entirely masked out.
        var kv_shg_1k = Array[Int, 1](fill=1024)
        var ok_shg_1k = run_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            batch_size=1,
        ](
            ctx,
            kv_shg_1k,
            UInt32(0xBADCAF94),
            String("g4 global shard kv=1024"),
        )
        all_ok = all_ok and ok_shg_1k

        var kv_shg_2040 = Array[Int, 1](fill=2040)
        var ok_shg_2040 = run_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            batch_size=1,
        ](
            ctx,
            kv_shg_2040,
            UInt32(0xBADCAF95),
            String("g4 global shard kv=2040"),
        )
        all_ok = all_ok and ok_shg_2040

        var kv_shg_b2: Array[Int, 2] = [1024, 2040]
        var ok_shg_b2 = run_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            batch_size=2,
        ](
            ctx,
            kv_shg_b2,
            UInt32(0xBADCAF96),
            String("g4 global shard B=2 mixed"),
        )
        all_ok = all_ok and ok_shg_b2

        var kv_shs_4k = Array[Int, 1](fill=4096)
        var ok_shs_4k = run_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            page_size=128,
            batch_size=1,
            local_window=1024,
        ](
            ctx,
            kv_shs_4k,
            UInt32(0xBADCAF97),
            String("g4 sliding shard kv=4096 sw=1024"),
        )
        all_ok = all_ok and ok_shs_4k

        # GLOBAL shard depths that give the across-heads kv slice more than one
        # tile per core (it needs `num_cores` tiles to engage at all), plus a
        # non-multiple-of-BN depth so the ragged last tile lands inside one
        # core's slice, and a mixed batch where one sequence takes the slice
        # and the other falls back.
        var kv_shg_4k = Array[Int, 1](fill=4096)
        var ok_shg_4k = run_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            batch_size=1,
        ](
            ctx,
            kv_shg_4k,
            UInt32(0xBADCAF98),
            String("g4 global shard kv=4096"),
        )
        all_ok = all_ok and ok_shg_4k

        var kv_shg_8200 = Array[Int, 1](fill=8200)
        var ok_shg_8200 = run_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            batch_size=1,
        ](
            ctx,
            kv_shg_8200,
            UInt32(0xBADCAF99),
            String("g4 global shard kv=8200"),
        )
        all_ok = all_ok and ok_shg_8200

        var kv_shg_b3: Array[Int, 3] = [4100, 512, 2048]
        var ok_shg_b3 = run_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            batch_size=3,
        ](
            ctx,
            kv_shg_b3,
            UInt32(0xBADCAF9A),
            String("g4 global shard B=3 slice+fallback"),
        )
        all_ok = all_ok and ok_shg_b3

        # Deep SLIDING shard, non-multiple of BN. The window bound starts the
        # walk at tile 120 of 129 and the pairwise split then divides those
        # nine live tiles, so the ragged 16-row last tile lands inside a
        # bounded range on role 1 -- the composition the shallow sliding rows
        # and the aligned kv=4096 row both miss.
        var kv_shs_16400 = Array[Int, 1](fill=16400)
        var ok_shs_16400 = run_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            page_size=128,
            batch_size=1,
            local_window=1024,
        ](
            ctx,
            kv_shs_16400,
            UInt32(0xBADCAF9B),
            String("g4 sliding shard kv=16400 sw=1024"),
        )
        all_ok = all_ok and ok_shs_16400

        # Mixed SLIDING shard batch: one sequence deep enough for the bound to
        # skip most of its cache, one shallower than the window (bound is a
        # no-op), one exactly at the window. A per-batch bound that leaked
        # state across batches would show up here.
        var kv_shs_b3: Array[Int, 3] = [8192, 520, 1024]
        var ok_shs_b3 = run_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            page_size=128,
            batch_size=3,
            local_window=1024,
        ](
            ctx,
            kv_shs_b3,
            UInt32(0xBADCAF9C),
            String("g4 sliding shard B=3 mixed sw=1024"),
        )
        all_ok = all_ok and ok_shs_b3

        # Attention sinks at gpt-oss's per-device shape (TP=4): the unpaired
        # epilogue (short kv), the pairwise split (deep kv), sliding windows,
        # and a mixed batch.
        var kv_sink_short = Array[Int, 1](fill=200)
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=2,
            head_dim=64,
            page_size=128,
            has_sink=True,
        ](
            ctx,
            kv_sink_short,
            UInt32(0xBADCAFA0),
            String("sinks gpt-oss kv=200"),
        )
        var kv_sink_deep = Array[Int, 1](fill=4100)
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=2,
            head_dim=64,
            page_size=128,
            has_sink=True,
        ](
            ctx,
            kv_sink_deep,
            UInt32(0xBADCAFA1),
            String("sinks gpt-oss kv=4100"),
        )
        var kv_sink_sw: Array[Int, 3] = [5, 300, 1030]
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=2,
            head_dim=64,
            page_size=128,
            batch_size=3,
            local_window=128,
            has_sink=True,
        ](
            ctx,
            kv_sink_sw,
            UInt32(0xBADCAFA2),
            String("sinks gpt-oss B=3 sw=128"),
        )
        # One kv-head engages the across-heads kv slice and its tree root.
        var kv_sink_slice = Array[Int, 1](fill=4100)
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=64,
            page_size=128,
            has_sink=True,
        ](
            ctx,
            kv_sink_slice,
            UInt32(0xBADCAFA3),
            String("sinks Hkv=1 slice kv=4100"),
        )

        # Block-sparse decode. Gemma-4 shard shapes, then MiniMax M3 (top-16
        # blocks of 128 keys; TP=4 shard H=16 Hkv=1, full H=64 Hkv=4, D=128).
        # `SELECT_ALL` must equal the dense kernel bit for bit.
        var kv_sp1 = Array[Int, 1](fill=8200)
        var kv_sp3: Array[Int, 3] = [4100, 512, 2048]
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            selected_block_count=65,
        ](
            ctx,
            kv_sp1,
            UInt32(0xC0FFEE02),
            String("sparse all  g4 shard kv=8200"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            batch_size=3,
            selected_block_count=33,
        ](ctx, kv_sp3, UInt32(0xC0FFEE04), String("sparse all  g4 shard B=3"))
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            selected_block_count=24,
            selection=SELECT_ROW_SUBSETS,
        ](
            ctx,
            kv_sp1,
            UInt32(0xC0FFEE11),
            String("sparse top  g4 shard kv=8200"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            page_size=128,
            local_window=1024,
            selected_block_count=65,
        ](
            ctx,
            kv_sp1,
            UInt32(0xC0FFEE41),
            String("sparse all  sliding kv=8200"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            page_size=128,
            local_window=1024,
            selected_block_count=24,
            selection=SELECT_ROW_SUBSETS,
        ](
            ctx,
            kv_sp1,
            UInt32(0xC0FFEE42),
            String("sparse top  sliding kv=8200"),
        )
        var kv_m3_2k = Array[Int, 1](fill=2048)
        var kv_m3_32k = Array[Int, 1](fill=32768)
        var kv_m3_b8: Array[Int, 8] = [
            2048,
            4100,
            8200,
            3000,
            130,
            6000,
            2048,
            9000,
        ]
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            selected_block_count=16,
        ](
            ctx,
            kv_m3_2k,
            UInt32(0x3A000001),
            String("sparse all  M3 shard kv=2048"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            selected_block_count=16,
            selection=SELECT_ROW_SUBSETS,
        ](
            ctx,
            kv_m3_32k,
            UInt32(0x3A000002),
            String("sparse top  M3 shard kv=32768"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            batch_size=8,
            selected_block_count=16,
            selection=SELECT_ROW_SUBSETS,
        ](
            ctx,
            kv_m3_b8,
            UInt32(0x3A000003),
            String("sparse top  M3 shard B=8 mixed"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=64,
            n_kv_heads=4,
            head_dim=128,
            page_size=128,
            selected_block_count=16,
        ](
            ctx,
            kv_m3_2k,
            UInt32(0x3A000004),
            String("sparse all  M3 full kv=2048"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=64,
            n_kv_heads=4,
            head_dim=128,
            page_size=128,
            selected_block_count=16,
            selection=SELECT_ROW_SUBSETS,
        ](
            ctx,
            kv_m3_32k,
            UInt32(0x3A000005),
            String("sparse top  M3 full kv=32768"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=64,
            n_kv_heads=4,
            head_dim=128,
            page_size=128,
            batch_size=8,
            selected_block_count=16,
            selection=SELECT_ROW_SUBSETS,
        ](
            ctx,
            kv_m3_b8,
            UInt32(0x3A000006),
            String("sparse top  M3 full B=8 mixed"),
        )

        # Unit slots (`hvx_unit_cores` cores per (token, KV head) unit); draft
        # tokens are units of their own; HOLES puts -1 inside the lists.
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            batch_size=8,
            selected_block_count=16,
            selection=SELECT_ROW_SUBSETS,
            hvx_unit_cores=1,
        ](ctx, kv_m3_b8, UInt32(989855745), String("unit top M3 shard B=8 g=1"))
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            batch_size=8,
            selected_block_count=16,
            selection=SELECT_ROW_SUBSETS,
            hvx_unit_cores=2,
        ](ctx, kv_m3_b8, UInt32(989855746), String("unit top M3 shard B=8 g=2"))
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            batch_size=8,
            selected_block_count=16,
            selection=SELECT_ROW_SUBSETS,
            hvx_unit_cores=4,
        ](ctx, kv_m3_b8, UInt32(989855747), String("unit top M3 shard B=8 g=4"))
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            batch_size=8,
            selected_block_count=16,
            selection=SELECT_ROW_SUBSETS,
            hvx_unit_cores=8,
        ](ctx, kv_m3_b8, UInt32(989855748), String("unit top M3 shard B=8 g=8"))
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            batch_size=8,
            selected_block_count=16,
            selection=SELECT_ROW_SUBSETS,
            hvx_unit_cores=16,
        ](
            ctx,
            kv_m3_b8,
            UInt32(989855749),
            String("unit top M3 shard B=8 g=16"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            batch_size=8,
            selected_block_count=16,
            selection=SELECT_HOLES,
            hvx_unit_cores=1,
        ](
            ctx,
            kv_m3_b8,
            UInt32(989855750),
            String("unit holes M3 shard B=8 g=1"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            batch_size=8,
            selected_block_count=16,
            selection=SELECT_HOLES,
            hvx_unit_cores=4,
        ](
            ctx,
            kv_m3_b8,
            UInt32(989855751),
            String("unit holes M3 shard B=8 g=4"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            batch_size=8,
            selected_block_count=16,
            selection=SELECT_HOLES,
            hvx_unit_cores=16,
        ](
            ctx,
            kv_m3_b8,
            UInt32(989855752),
            String("unit holes M3 shard B=8 g=16"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=64,
            n_kv_heads=4,
            head_dim=128,
            page_size=128,
            batch_size=8,
            selected_block_count=16,
            selection=SELECT_ROW_SUBSETS,
            hvx_unit_cores=1,
        ](ctx, kv_m3_b8, UInt32(989855753), String("unit top M3 full B=8 g=1"))
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=64,
            n_kv_heads=4,
            head_dim=128,
            page_size=128,
            selected_block_count=16,
            selection=SELECT_HOLES,
            hvx_unit_cores=1,
        ](
            ctx,
            kv_m3_32k,
            UInt32(989855754),
            String("unit holes M3 full kv=32768 g=1"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=64,
            n_kv_heads=4,
            head_dim=128,
            page_size=128,
            batch_size=8,
            selected_block_count=16,
            selection=SELECT_ROW_SUBSETS,
            hvx_unit_cores=4,
        ](ctx, kv_m3_b8, UInt32(989855755), String("unit top M3 full B=8 g=4"))
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=64,
            n_kv_heads=4,
            head_dim=128,
            page_size=128,
            selected_block_count=16,
            selection=SELECT_HOLES,
            hvx_unit_cores=4,
        ](
            ctx,
            kv_m3_32k,
            UInt32(989855756),
            String("unit holes M3 full kv=32768 g=4"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            selected_block_count=16,
            selection=SELECT_ROW_SUBSETS,
            tokens=2,
            hvx_unit_cores=4,
        ](
            ctx,
            kv_m3_32k,
            UInt32(989855757),
            String("unit spec T=2 M3 shard g=4"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            selected_block_count=16,
            selection=SELECT_ROW_SUBSETS,
            tokens=2,
            hvx_unit_cores=16,
        ](
            ctx,
            kv_m3_32k,
            UInt32(989855758),
            String("unit spec T=2 M3 shard g=16"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            selected_block_count=16,
            selection=SELECT_ROW_SUBSETS,
            tokens=3,
            hvx_unit_cores=4,
        ](
            ctx,
            kv_m3_32k,
            UInt32(989855759),
            String("unit spec T=3 M3 shard g=4"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            selected_block_count=16,
            selection=SELECT_ROW_SUBSETS,
            tokens=3,
            hvx_unit_cores=16,
        ](
            ctx,
            kv_m3_32k,
            UInt32(989855760),
            String("unit spec T=3 M3 shard g=16"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            selected_block_count=16,
            selection=SELECT_ROW_SUBSETS,
            tokens=5,
            hvx_unit_cores=4,
        ](
            ctx,
            kv_m3_32k,
            UInt32(989855761),
            String("unit spec T=5 M3 shard g=4"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            selected_block_count=16,
            selection=SELECT_ROW_SUBSETS,
            tokens=5,
            hvx_unit_cores=16,
        ](
            ctx,
            kv_m3_32k,
            UInt32(989855762),
            String("unit spec T=5 M3 shard g=16"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            batch_size=8,
            selected_block_count=16,
            selection=SELECT_ROW_SUBSETS,
            tokens=3,
            hvx_unit_cores=1,
        ](
            ctx,
            kv_m3_b8,
            UInt32(989855763),
            String("unit spec T=3 M3 shard B=8 g=1"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=64,
            n_kv_heads=4,
            head_dim=128,
            page_size=128,
            batch_size=8,
            selected_block_count=16,
            selection=SELECT_ROW_SUBSETS,
            tokens=5,
            hvx_unit_cores=1,
        ](
            ctx,
            kv_m3_b8,
            UInt32(989855764),
            String("unit spec T=5 M3 full B=8 g=1"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=64,
            n_kv_heads=4,
            head_dim=128,
            page_size=128,
            selected_block_count=16,
            selection=SELECT_ALL,
            tokens=4,
            hvx_unit_cores=4,
        ](
            ctx,
            kv_m3_2k,
            UInt32(989855765),
            String("unit all  spec T=4 M3 full g=4"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=32,
            n_kv_heads=4,
            head_dim=128,
            page_size=128,
            batch_size=8,
            hvx_unit_cores=1,
        ](
            ctx,
            kv_m3_b8,
            UInt32(989855766),
            String("unit dense gemma proxy B=8 g=1"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=32,
            n_kv_heads=4,
            head_dim=128,
            page_size=128,
            batch_size=8,
            hvx_unit_cores=4,
        ](
            ctx,
            kv_m3_b8,
            UInt32(989855767),
            String("unit dense gemma proxy B=8 g=4"),
        )

        # Draft tokens on the default distribution, rows past the old 32-row
        # limit, -1 at every core count, and rows with nothing selected.
        var kv_m3_b32 = Array[Int, 32](fill=1024)
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            batch_size=8,
            selected_block_count=16,
            selection=SELECT_ROW_SUBSETS,
            tokens=3,
            hvx_unit_cores=0,
        ](
            ctx,
            kv_m3_b8,
            UInt32(1230001),
            String("default spec T=3 M3 shard B=8 g=0"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=64,
            n_kv_heads=4,
            head_dim=128,
            page_size=128,
            batch_size=8,
            selected_block_count=16,
            selection=SELECT_ROW_SUBSETS,
            tokens=5,
            hvx_unit_cores=0,
        ](
            ctx,
            kv_m3_b8,
            UInt32(1230002),
            String("default spec T=5 M3 full B=8 g=0"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            batch_size=32,
            selected_block_count=16,
            selection=SELECT_ROW_SUBSETS,
            tokens=5,
            hvx_unit_cores=2,
        ](
            ctx,
            kv_m3_b32,
            UInt32(1230003),
            String("unit spec T=5 M3 shard B=32 g=2 (160 rows)"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            batch_size=8,
            selected_block_count=16,
            selection=SELECT_HOLES,
            hvx_unit_cores=2,
        ](
            ctx,
            kv_m3_b8,
            UInt32(1230004),
            String("unit holes M3 shard B=8 g=2"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            batch_size=8,
            selected_block_count=16,
            selection=SELECT_HOLES,
            hvx_unit_cores=8,
        ](
            ctx,
            kv_m3_b8,
            UInt32(1230005),
            String("unit holes M3 shard B=8 g=8"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            batch_size=8,
            selected_block_count=16,
            selection=SELECT_HOLES,
            tokens=3,
            hvx_unit_cores=4,
        ](
            ctx,
            kv_m3_b8,
            UInt32(1230006),
            String("unit holes spec T=3 M3 shard B=8 g=4"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            batch_size=8,
            selected_block_count=16,
            selection=SELECT_HOLES,
            tokens=3,
            hvx_unit_cores=0,
        ](
            ctx,
            kv_m3_b8,
            UInt32(1230007),
            String("default holes spec T=3 M3 shard B=8 g=0"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            batch_size=8,
            selected_block_count=16,
            selection=SELECT_EMPTY_ROWS,
            hvx_unit_cores=0,
        ](
            ctx,
            kv_m3_b8,
            UInt32(1230008),
            String("default empty rows M3 shard B=8 g=0"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            batch_size=8,
            selected_block_count=16,
            selection=SELECT_EMPTY_ROWS,
            hvx_unit_cores=1,
        ](
            ctx,
            kv_m3_b8,
            UInt32(1230009),
            String("unit empty rows M3 shard B=8 g=1"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            batch_size=8,
            selected_block_count=16,
            selection=SELECT_EMPTY_ROWS,
            hvx_unit_cores=2,
        ](
            ctx,
            kv_m3_b8,
            UInt32(1230010),
            String("unit empty rows M3 shard B=8 g=2"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            batch_size=8,
            selected_block_count=16,
            selection=SELECT_EMPTY_ROWS,
            hvx_unit_cores=4,
        ](
            ctx,
            kv_m3_b8,
            UInt32(1230011),
            String("unit empty rows M3 shard B=8 g=4"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            batch_size=8,
            selected_block_count=16,
            selection=SELECT_EMPTY_ROWS,
            hvx_unit_cores=16,
        ](
            ctx,
            kv_m3_b8,
            UInt32(1230012),
            String("unit empty rows M3 shard B=8 g=16"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            batch_size=8,
            selected_block_count=16,
            selection=SELECT_EMPTY_ROWS,
            tokens=3,
            hvx_unit_cores=4,
        ](
            ctx,
            kv_m3_b8,
            UInt32(1230013),
            String("unit empty rows spec T=3 M3 shard B=8 g=4"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=64,
            n_kv_heads=4,
            head_dim=128,
            page_size=128,
            batch_size=8,
            selected_block_count=16,
            selection=SELECT_EMPTY_ROWS,
            hvx_unit_cores=4,
        ](
            ctx,
            kv_m3_b8,
            UInt32(1230014),
            String("unit empty rows M3 full B=8 g=4"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=64,
            n_kv_heads=4,
            head_dim=128,
            page_size=128,
            batch_size=8,
            selected_block_count=16,
            selection=SELECT_EMPTY_ROWS,
            hvx_unit_cores=0,
        ](
            ctx,
            kv_m3_b8,
            UInt32(1230015),
            String("default empty rows M3 full B=8 g=0"),
        )

        # Pairwise split followed by a cross-NSP barrier in the same launch,
        # the shape every composed decode kernel has. Role 1's ack is the last
        # multicast of the launch; without role 1's ack flush it was never
        # posted and the barrier deadlocked. Both per-device TP=4 sliding
        # shards, at a kv length that engages the split (9 live tiles).
        var kv_pair_barrier = Array[Int, 1](fill=1025)
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=4,
            n_kv_heads=2,
            head_dim=256,
            page_size=128,
            batch_size=1,
            local_window=1024,
            trailing_barrier=True,
        ](
            ctx,
            kv_pair_barrier,
            UInt32(0xBADCAFA1),
            String("pairwise + trailing barrier H4 sliding kv=1025"),
        )
        all_ok = all_ok and run_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            page_size=128,
            batch_size=1,
            local_window=1024,
            trailing_barrier=True,
        ](
            ctx,
            kv_pair_barrier,
            UInt32(0xBADCAFA2),
            String("pairwise + trailing barrier H8 sliding kv=1025"),
        )

    if not all_ok:
        raise Error("paged decode correctness failed")
