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

# Bit-exactness gate for MXINT8 scale-DMA prefetching on the prefill path
# (`flash_attention_ragged_paged`, `kv_scale_prefetch`).
#
# The per-block scale tiles used to be submitted AND waited inline on the load
# thread's serial path, one descriptor pair per KV tile. Prefetching them with
# the K/V ring changes only WHEN the descriptors are issued, never what is
# transferred or computed, so the output must reproduce BIT for BIT.
#
# The cases cover the edges a prefetch change can break: fewer tiles than the
# prefetch depth (the ring is primed but the hoist never fires), exactly the
# prefetch depth, a ragged last tile (short row count on the final descriptor),
# a multi-Q-tile pack, a mixed batch, and a deep walk that wraps the 4-slot
# scale ring many times on both production shards.

from max.gpu.host import DeviceContext
from std.math import sqrt as std_sqrt
from std.sys import exit

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.attention.mha_ragged_paged import (
    flash_attention_ragged_paged,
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


def fa_mxint8_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    local_window: Int,
    mx_block: Int,
    kv_scale_prefetch: Bool,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[UInt8, MutUnsafeAnyOrigin],
    o: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
):
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    var kvf16 = kv_blocks.unsafe_bitcast[Float16]()
    flash_attention_ragged_paged[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        kv_is_int8=True,
        mx_block=mx_block,
        kv_scale_prefetch=kv_scale_prefetch,
    ](
        q,
        kvf16,
        o,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
        kv_scales,
    )


def run_scale_prefetch_bitident[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    local_window: Int,
](
    ctx: DeviceContext,
    q_lens: List[Int],
    cache_lens_prior: List[Int],
    seed: UInt32,
    label: String,
) raises -> Bool:
    """Runs the prefetch OFF and ON arms over identical inputs and compares."""
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime D = head_dim
    comptime PS = page_size
    comptime MXB = mxint8_block[D]()
    comptime SB = D // MXB
    comptime num_layers = 1
    comptime layer_idx = 0
    comptime BN = 64

    var batch_size = len(q_lens)
    var total_q = 0
    var max_pages_per_seq = 0
    for b in range(batch_size):
        total_q += q_lens[b]
        var pages_b = (cache_lens_prior[b] + q_lens[b] + PS - 1) // PS
        if pages_b > max_pages_per_seq:
            max_pages_per_seq = pages_b
    if max_pages_per_seq == 0:
        max_pages_per_seq = 1
    var total_blocks = batch_size * max_pages_per_seq

    var q_elems = total_q * H * D
    var kv_elems = total_blocks * 2 * num_layers * PS * Hkv * D
    var sc_elems = total_blocks * 2 * num_layers * PS * Hkv * SB
    var o_elems = total_q * H * D

    var q_host = List(length=q_elems, fill=Float16(0))
    var kv_host = List(length=kv_elems, fill=UInt8(0))
    var sc_host = List(
        length=sc_elems,
        fill_with=lambda (i: Int) -> Float16: Float16(
            Float32(0.002) + Float32(i % 7) * Float32(0.0005)
        ),
    )
    var o_zero = List(length=o_elems, fill=Float16(0))
    var q_offsets_host = List(length=batch_size + 1, fill=UInt32(0))
    var cache_lengths_host = List(length=batch_size, fill=UInt32(0))
    var kv_lookup_host = List(
        length=batch_size * max_pages_per_seq,
        fill_with=lambda (i: Int) -> UInt32: UInt32(i),
    )

    for b in range(batch_size):
        q_offsets_host[b + 1] = q_offsets_host[b] + UInt32(q_lens[b])
        cache_lengths_host[b] = UInt32(cache_lens_prior[b])

    var rng = Rng(s=seed)
    for i in range(q_elems):
        q_host[i] = Float16((rng.next_unit() - 0.5))
    # int8 KV bytes and DISTINCT per-(token, block) scales: a uniform scale
    # table would still exercise the DMA but would hide a wrong-slot read, so
    # the scale varies with the flat index.
    for i in range(kv_elems):
        kv_host[i] = UInt8(Int(rng.next_u32() & 0xFF))

    var q_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var kv_dev = ctx.enqueue_create_buffer[.uint8](kv_elems)
    var sc_dev = ctx.enqueue_create_buffer[.float16](sc_elems)
    var o_off_dev = ctx.enqueue_create_buffer[.float16](o_elems)
    var o_on_dev = ctx.enqueue_create_buffer[.float16](o_elems)
    var qoffs_dev = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    var clens_dev = ctx.enqueue_create_buffer[.uint32](batch_size)
    var lut_dev = ctx.enqueue_create_buffer[.uint32](
        batch_size * max_pages_per_seq
    )
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(kv_dev, kv_host)
    ctx.enqueue_copy(sc_dev, sc_host)
    ctx.enqueue_copy(o_off_dev, o_zero)
    ctx.enqueue_copy(o_on_dev, o_zero)
    ctx.enqueue_copy(qoffs_dev, q_offsets_host)
    ctx.enqueue_copy(clens_dev, cache_lengths_host)
    ctx.enqueue_copy(lut_dev, kv_lookup_host)
    ctx.synchronize()

    comptime k_off = fa_mxint8_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=PS,
        local_window=local_window,
        mx_block=MXB,
        kv_scale_prefetch=False,
    ]
    comptime k_on = fa_mxint8_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=PS,
        local_window=local_window,
        mx_block=MXB,
        kv_scale_prefetch=True,
    ]
    var c_off = ctx.compile_function[k_off]()
    var c_on = ctx.compile_function[k_on]()

    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        c_off,
        q_dev,
        kv_dev,
        o_off_dev,
        qoffs_dev,
        clens_dev,
        lut_dev,
        max_pages_per_seq,
        num_layers,
        UInt32(layer_idx),
        batch_size,
        sc_dev,
    )
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        c_on,
        q_dev,
        kv_dev,
        o_on_dev,
        qoffs_dev,
        clens_dev,
        lut_dev,
        max_pages_per_seq,
        num_layers,
        UInt32(layer_idx),
        batch_size,
        sc_dev,
    )
    ctx.synchronize()

    var o_off = List(length=o_elems, fill=Float16(0))
    var o_on = List(length=o_elems, fill=Float16(0))
    ctx.enqueue_copy(o_off, o_off_dev)
    ctx.enqueue_copy(o_on, o_on_dev)
    ctx.synchronize()

    var ndiff = 0
    var max_abs_diff = Float32(0)
    var nonzero = 0
    for i in range(o_elems):
        var a = o_off[i].cast[.float32]()
        var b = o_on[i].cast[.float32]()
        if a != Float32(0):
            nonzero += 1
        if a != b:
            ndiff += 1
            var d = a - b if a > b else b - a
            if d > max_abs_diff:
                max_abs_diff = d

    # An all-zero output would compare equal vacuously, so report the live
    # element count alongside the diff count.
    var nkv_b0 = (cache_lens_prior[0] + q_lens[0] + BN - 1) // BN
    var passed = ndiff == 0 and nonzero > 0
    print(
        "  ",
        label,
        " H=",
        H,
        " Hkv=",
        Hkv,
        " D=",
        D,
        " W=",
        local_window,
        " B=",
        batch_size,
        " q0=",
        q_lens[0],
        " c0=",
        cache_lens_prior[0],
        " tiles=",
        nkv_b0,
        " nonzero=",
        nonzero,
        " ndiff=",
        ndiff,
        "/",
        o_elems,
        " maxdiff=",
        max_abs_diff,
        " ->",
        "PASS" if passed else "FAIL",
    )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = q_host^
    _ = kv_host^
    _ = sc_host^
    _ = o_zero^
    _ = q_offsets_host^
    _ = cache_lengths_host^
    _ = kv_lookup_host^
    return passed


def main() raises:
    print(
        "== test_fa_int8_scale_prefetch_bitident: MXINT8 scale prefetch"
        " exactness =="
    )
    comptime num_cores = 16
    with DeviceContext.qaic() as ctx:
        var all_pass = True

        # --- production SLIDING shard: H=8 Hkv=4 D=256, window 1024 ---
        # One tile: the ring is primed and the hoist never fires.
        var ql_1 = List[Int]()
        ql_1.append(32)
        var cl_1 = List[Int]()
        cl_1.append(0)
        all_pass &= run_scale_prefetch_bitident[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            page_size=128,
            local_window=1024,
        ](ctx, ql_1, cl_1, UInt32(0x5CA1E001), String("sc 1 tile   "))

        # Exactly the prefetch depth (2 tiles): primed, hoist still never fires.
        var ql_2 = List[Int]()
        ql_2.append(32)
        var cl_2 = List[Int]()
        cl_2.append(96)
        all_pass &= run_scale_prefetch_bitident[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            page_size=128,
            local_window=1024,
        ](ctx, ql_2, cl_2, UInt32(0x5CA1E002), String("sc 2 tiles  "))

        # Ragged last tile: kv_len = 2005, final descriptor carries 21 rows.
        var ql_r = List[Int]()
        ql_r.append(5)
        var cl_r = List[Int]()
        cl_r.append(2000)
        all_pass &= run_scale_prefetch_bitident[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            page_size=128,
            local_window=1024,
        ](ctx, ql_r, cl_r, UInt32(0x5CA1E003), String("sc ragged   "))

        # Multi-Q-tile pack over a deep cache: the scale ring wraps many times.
        var ql_m = List[Int]()
        ql_m.append(128)
        var cl_m = List[Int]()
        cl_m.append(4096)
        all_pass &= run_scale_prefetch_bitident[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            page_size=128,
            local_window=1024,
        ](ctx, ql_m, cl_m, UInt32(0x5CA1E004), String("sc multiQ   "))

        # Mixed batch: deep, shallow and single-tile in one launch.
        var ql_b = List[Int]()
        ql_b.append(32)
        ql_b.append(32)
        ql_b.append(32)
        var cl_b = List[Int]()
        cl_b.append(1500)
        cl_b.append(96)
        cl_b.append(0)
        all_pass &= run_scale_prefetch_bitident[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            page_size=128,
            local_window=1024,
        ](ctx, ql_b, cl_b, UInt32(0x5CA1E005), String("sc mixed B=3"))

        # --- production GLOBAL shard: H=8 Hkv=1 D=512, no window, so the walk
        # is the full causal range and every tile pays the scale descriptors. ---
        var ql_g = List[Int]()
        ql_g.append(32)
        var cl_g = List[Int]()
        cl_g.append(4064)
        all_pass &= run_scale_prefetch_bitident[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            local_window=0,
        ](ctx, ql_g, cl_g, UInt32(0x5CA1E006), String("sc glob D512"))

        var ql_gr = List[Int]()
        ql_gr.append(5)
        var cl_gr = List[Int]()
        cl_gr.append(2001)
        all_pass &= run_scale_prefetch_bitident[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            local_window=0,
        ](ctx, ql_gr, cl_gr, UInt32(0x5CA1E007), String("sc glob q5  "))

        print()
        print("==== summary ====")
        print(
            "  MXINT8 scale-prefetch bit-exactness: ",
            "PASS" if all_pass else "FAIL",
        )
        if not all_pass:
            exit(1)
