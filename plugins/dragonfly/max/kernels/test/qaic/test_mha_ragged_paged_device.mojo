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
# `mha_ragged_paged_device`, launched on every thread, must give the same bits
# as `flash_attention_ragged_paged_dispatch`, the production launch of
# `attention.mha.ragged.paged` and `attention.mha.ragged.paged.mxint8`, on decode
# and prefill steps over an fp16 and an MXINT8 cache: it runs the same bodies
# with the same parameters, so any difference is a bug. It runs each step twice:
# with the query and sequence counts known only at run time, which chooses the
# body on the device, and with them known at compile time, which chooses it
# there.

from layout import TileTensor, row_major
from max.gpu.host import DeviceContext
from std.math import ceildiv, sqrt
from std.sys import exit

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.attention._mha_per_tile import FA_NUM_CORES
from builtin_kernels.qaic.attention.mha_ragged_paged import (
    _MC_PREFILL_ENABLED,
    flash_attention_ragged_paged_dispatch,
)
from builtin_kernels.qaic.attention.mha_ragged_paged_device import (
    mha_ragged_paged_device,
)
from builtin_kernels.qaic.rope_split_store import mxint8_block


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


def run_case[
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    local_window: Int,
    batch_size: Int,
    q_len: Int,
    prior_len: Int,
    cache_is_int8: Bool = False,
](ctx: DeviceContext, seed: UInt32, label: String) raises -> Bool:
    """Runs one step of `batch_size` sequences, each with `q_len` new queries
    after `prior_len` cached tokens, through the dispatcher and through the
    device form with dynamic and then static counts, and counts the output
    elements whose bits differ."""
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime D = head_dim
    comptime PS = page_size
    # Two layers, attending over the second, so a wrong layer offset shows.
    comptime num_layers = 2
    comptime layer_idx = 1
    comptime total_q = batch_size * q_len
    comptime pages_per_seq = ceildiv(prior_len + q_len, PS)
    comptime total_blocks = batch_size * pages_per_seq
    comptime q_elems = total_q * H * D
    comptime kv_elems = total_blocks * 2 * num_layers * PS * Hkv * D
    comptime lut_elems = batch_size * pages_per_seq
    comptime cache_dtype = DType.int8 if cache_is_int8 else DType.float16
    # An fp16 cache has no scales, but the launches still take a live buffer.
    comptime scales_per_row = D // mxint8_block[D]() if cache_is_int8 else 1
    comptime sc_elems = total_blocks * 2 * num_layers * PS * Hkv * scales_per_row

    var q_host = List(length=q_elems, fill=Float16(0))
    var kv_host = List(length=kv_elems, fill=Scalar[cache_dtype](0))
    # Distinct scales, so a read of the wrong block's scale shows.
    var sc_host = List(
        length=sc_elems,
        fill_with=lambda (i: Int) -> Float16: Float16(
            Float32(0.002) + Float32(i % 7) * Float32(0.0005)
        ),
    )
    # Not zero, so an element neither launch writes still matches.
    var o_init = List(length=q_elems, fill=Float16(-7.0))
    var offsets_host = List(
        length=batch_size + 1,
        fill_with=lambda (b: Int) -> UInt32: UInt32(b * q_len),
    )
    var lengths_host = List(length=batch_size, fill=UInt32(prior_len))
    var lut_host = List(
        length=lut_elems, fill_with=lambda (i: Int) -> UInt32: UInt32(i)
    )

    var rng = Rng(s=seed)
    for i in range(q_elems):
        q_host[i] = Float16(rng.next_unit() - 0.5)
    for i in range(kv_elems):
        comptime if cache_is_int8:
            kv_host[i] = Scalar[cache_dtype](Int(rng.next_u32() & 0xFF) - 128)
        else:
            kv_host[i] = Scalar[cache_dtype](rng.next_unit() - 0.5)

    var q_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var kv_dev = ctx.enqueue_create_buffer[cache_dtype](kv_elems)
    var sc_dev = ctx.enqueue_create_buffer[.float16](sc_elems)
    var o_prod_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var o_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var o_def_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var offsets_dev = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    var lengths_dev = ctx.enqueue_create_buffer[.uint32](batch_size)
    var lut_dev = ctx.enqueue_create_buffer[.uint32](lut_elems)
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(kv_dev, kv_host)
    ctx.enqueue_copy(sc_dev, sc_host)
    ctx.enqueue_copy(o_prod_dev, o_init)
    ctx.enqueue_copy(o_dev, o_init)
    ctx.enqueue_copy(o_def_dev, o_init)
    ctx.enqueue_copy(offsets_dev, offsets_host)
    ctx.enqueue_copy(lengths_dev, lengths_host)
    ctx.enqueue_copy(lut_dev, lut_host)
    ctx.synchronize()

    var scale = Float16(1.0) / Float16(sqrt(Float32(D)))

    flash_attention_ragged_paged_dispatch[
        num_cores=FA_NUM_CORES,
        local_window=local_window,
        multicast_kv=_MC_PREFILL_ENABLED,
    ](
        TileTensor(
            o_prod_dev.unsafe_ptr().as_unsafe_any_origin(),
            row_major[total_q, H, D](),
        ),
        TileTensor(
            q_dev.unsafe_ptr().as_unsafe_any_origin(),
            row_major[total_q, H, D](),
        ),
        TileTensor(
            kv_dev.unsafe_ptr().as_unsafe_any_origin(),
            row_major[total_blocks, 2, num_layers, PS, Hkv, D](),
        ),
        TileTensor(
            offsets_dev.unsafe_ptr().as_unsafe_any_origin(),
            row_major[batch_size + 1](),
        ),
        TileTensor(
            lengths_dev.unsafe_ptr().as_unsafe_any_origin(),
            row_major[batch_size](),
        ),
        TileTensor(
            lut_dev.unsafe_ptr().as_unsafe_any_origin(),
            row_major[batch_size, pages_per_seq](),
        ),
        UInt32(layer_idx),
        scale,
        ctx,
        kv_scales=sc_dev.unsafe_ptr().as_unsafe_any_origin(),
    )

    comptime if not cache_is_int8:
        # The deferred-KV dispatch: the same launch the deferred op runs,
        # with the cache passed unmapped and the kernels mapping the runs
        # they read.
        flash_attention_ragged_paged_dispatch[
            num_cores=FA_NUM_CORES,
            local_window=local_window,
            deferred_kv=True,
        ](
            TileTensor(
                o_def_dev.unsafe_ptr().as_unsafe_any_origin(),
                row_major[total_q, H, D](),
            ),
            TileTensor(
                q_dev.unsafe_ptr().as_unsafe_any_origin(),
                row_major[total_q, H, D](),
            ),
            TileTensor(
                kv_dev.unsafe_ptr().as_unsafe_any_origin(),
                row_major[total_blocks, 2, num_layers, PS, Hkv, D](),
            ),
            TileTensor(
                offsets_dev.unsafe_ptr().as_unsafe_any_origin(),
                row_major[batch_size + 1](),
            ),
            TileTensor(
                lengths_dev.unsafe_ptr().as_unsafe_any_origin(),
                row_major[batch_size](),
            ),
            TileTensor(
                lut_dev.unsafe_ptr().as_unsafe_any_origin(),
                row_major[batch_size, pages_per_seq](),
            ),
            UInt32(layer_idx),
            scale,
            ctx,
            kv_scales=sc_dev.unsafe_ptr().as_unsafe_any_origin(),
        )

    var o_prod = List(length=q_elems, fill=Float16(0))
    var o = List(length=q_elems, fill=Float16(0))
    var o_def = List(length=q_elems, fill=Float16(0))
    ctx.enqueue_copy(o_prod, o_prod_dev)
    ctx.enqueue_copy(o_def, o_def_dev)
    ctx.synchronize()
    var prod_bits = o_prod.unsafe_ptr().unsafe_bitcast[UInt16]()
    var def_bits = o_def.unsafe_ptr().unsafe_bitcast[UInt16]()
    var unwritten_bits = Float16(-7.0).to_bits().cast[.uint16]()

    var passed = True
    comptime if not cache_is_int8:
        var def_mismatches = 0
        for i in range(q_elems):
            if def_bits.unsafe_offset(i)[] != prod_bits.unsafe_offset(i)[]:
                def_mismatches += 1
        var def_passed = def_mismatches == 0
        print(
            "  ",
            label,
            " deferred dispatch mismatches=",
            def_mismatches,
            " ->",
            "PASS" if def_passed else "FAIL",
        )
        passed = passed and def_passed
    comptime for variant in range(2):
        comptime static_counts = variant == 1
        comptime kernel = mha_ragged_paged_device[
            num_cores=FA_NUM_CORES,
            n_heads=H,
            head_dim=D,
            n_kv_heads=Hkv,
            page_size=PS,
            local_window=local_window,
            static_total_q_len=total_q if static_counts else -1,
            static_batch_size=batch_size if static_counts else -1,
            cache_is_int8=cache_is_int8,
        ]
        ctx.enqueue_copy(o_dev, o_init)
        var compiled = ctx.compile_function[kernel]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=FA_NUM_CORES),
            compiled,
            q_dev,
            kv_dev.unsafe_ptr()
            .as_unsafe_any_origin()
            .unsafe_bitcast[Float16](),
            o_dev,
            offsets_dev,
            lengths_dev,
            lut_dev,
            total_q,
            pages_per_seq,
            num_layers,
            UInt32(layer_idx),
            batch_size,
            scale,
            sc_dev,
        )
        ctx.enqueue_copy(o, o_dev)
        ctx.synchronize()
        var bits = o.unsafe_ptr().unsafe_bitcast[UInt16]()

        var mismatches = 0
        var unwritten = 0
        for i in range(q_elems):
            if bits.unsafe_offset(i)[] != prod_bits.unsafe_offset(i)[]:
                mismatches += 1
            if prod_bits.unsafe_offset(i)[] == unwritten_bits:
                unwritten += 1
        var case_passed = mismatches == 0 and unwritten == 0
        print(
            "  ",
            label,
            " static" if static_counts else " dynamic",
            " mismatches=",
            mismatches,
            " unwritten=",
            unwritten,
            " ->",
            "PASS" if case_passed else "FAIL",
        )
        passed = passed and case_passed

    # These buffers' last use is async work; keep them alive past the sync.
    _ = q_host^
    _ = kv_host^
    _ = sc_host^
    _ = o_init^
    _ = o_def^
    _ = offsets_host^
    _ = lengths_host^
    _ = lut_host^
    _ = q_dev^
    _ = kv_dev^
    _ = sc_dev^
    _ = o_prod_dev^
    _ = o_dev^
    _ = o_def_dev^
    _ = offsets_dev^
    _ = lengths_dev^
    _ = lut_dev^
    return passed


def main() raises:
    print("== test_mha_ragged_paged_device ==")
    var all_passed = True
    with DeviceContext.qaic() as ctx:
        # GPT-2 small: 12 heads of 64, full causal attention.
        all_passed &= run_case[
            n_heads=12,
            n_kv_heads=12,
            head_dim=64,
            page_size=128,
            local_window=0,
            batch_size=4,
            q_len=1,
            prior_len=200,
        ](ctx, UInt32(0x1A2B3C4D), String("gpt2 decode B=4 prior=200"))
        all_passed &= run_case[
            n_heads=12,
            n_kv_heads=12,
            head_dim=64,
            page_size=128,
            local_window=0,
            batch_size=2,
            q_len=37,
            prior_len=100,
        ](ctx, UInt32(0x5E6F7081), String("gpt2 prefill B=2 q=37 prior=100"))
        all_passed &= run_case[
            n_heads=12,
            n_kv_heads=12,
            head_dim=64,
            page_size=128,
            local_window=0,
            batch_size=1,
            q_len=130,
            prior_len=0,
        ](ctx, UInt32(0x92A3B4C5), String("gpt2 prefill B=1 q=130 prior=0"))
        # Gemma 4 31B's sliding-window layers at TP=4: 8 query heads and 4 KV
        # heads of 256, a 1024-token window, and caches past the window.
        all_passed &= run_case[
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            page_size=128,
            local_window=1024,
            batch_size=2,
            q_len=1,
            prior_len=1100,
        ](ctx, UInt32(0xD6E7F809), String("gemma4 local decode B=2 prior=1100"))
        all_passed &= run_case[
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            page_size=128,
            local_window=1024,
            batch_size=2,
            q_len=20,
            prior_len=1050,
        ](
            ctx,
            UInt32(0x1B2C3D4E),
            String("gemma4 local prefill B=2 q=20 prior=1050"),
        )
        # Gemma 4 26B-A4B at TP=4 over an MXINT8 cache: sliding-window layers
        # with 4 query heads and 2 KV heads of 256, and global layers with 4
        # query heads over one replicated KV head of 512.
        all_passed &= run_case[
            n_heads=4,
            n_kv_heads=2,
            head_dim=256,
            page_size=128,
            local_window=1024,
            batch_size=2,
            q_len=1,
            prior_len=1100,
            cache_is_int8=True,
        ](
            ctx,
            UInt32(0x2C3D4E5F),
            String("gemma4 int8 local decode B=2 prior=1100"),
        )
        all_passed &= run_case[
            n_heads=4,
            n_kv_heads=2,
            head_dim=256,
            page_size=128,
            local_window=1024,
            batch_size=2,
            q_len=20,
            prior_len=1050,
            cache_is_int8=True,
        ](
            ctx,
            UInt32(0x3D4E5F60),
            String("gemma4 int8 local prefill B=2 q=20 prior=1050"),
        )
        all_passed &= run_case[
            n_heads=4,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            local_window=0,
            batch_size=2,
            q_len=1,
            prior_len=300,
            cache_is_int8=True,
        ](
            ctx,
            UInt32(0x4E5F6071),
            String("gemma4 int8 global decode B=2 prior=300"),
        )
        all_passed &= run_case[
            n_heads=4,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            local_window=0,
            batch_size=2,
            q_len=37,
            prior_len=100,
            cache_is_int8=True,
        ](
            ctx,
            UInt32(0x5F607182),
            String("gemma4 int8 global prefill B=2 q=37 prior=100"),
        )
        all_passed &= run_case[
            n_heads=4,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            local_window=0,
            batch_size=1,
            q_len=130,
            prior_len=0,
            cache_is_int8=True,
        ](
            ctx,
            UInt32(0x60718293),
            String("gemma4 int8 global prefill B=1 q=130 prior=0"),
        )

    print("== ", "PASS" if all_passed else "FAIL", " ==")
    if not all_passed:
        exit(1)
