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

# Bit-exactness gate for the sliding-window tile-range bound on the prefill
# path (`flash_attention_ragged_paged`, `sliding_window_tile_bound`).
#
# The bound starts the KV tile walk at the first tile the window can reach
# instead of at tile 0. Tiles below that are entirely masked, and on this
# kernel an entirely masked tile is already a numerical no-op: `FAOnlineSoftmax`
# leaves the running (m, l) untouched, writes P = 0 and sets corr = 1 for an
# all-masked row, so skipping them must reproduce the output BIT for BIT, not
# merely within a tolerance. This test runs both arms in ONE binary over the
# same inputs and asserts element-wise equality.
#
# Shapes are chosen so the bound actually engages and so its edges are covered:
# a deep cache where most tiles are skipped, a cache length that is NOT a
# multiple of BN=64 (ragged last tile inside the bounded range), a multi-Q-tile
# prefill (the bound is a per-Q-tile BAND, so the first live tile comes from the
# LOWEST Q row in the packed work item, not from `kv_len`), a below-window cache
# where the bound folds away (a free null control), and the production sliding
# shard D=256 / window 1024.

from max.gpu.host import DeviceContext
from std.math import sqrt as std_sqrt
from std.sys import exit

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.attention.mha_ragged_paged import (
    flash_attention_ragged_paged,
)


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


def fa_sw_bound_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    local_window: Int,
    sliding_window_tile_bound: Bool,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    o: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
):
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    flash_attention_ragged_paged[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        sliding_window_tile_bound=sliding_window_tile_bound,
    ](
        q,
        kv_blocks,
        o,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
    )


def run_bound_bitident[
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
    """Runs the bound OFF and ON arms over identical inputs and compares.

    `cache_lens_prior` is the pre-step cache length (the kernel's
    `_is_cache_length_accurate=False` convention); attended kv is
    `cache_lens_prior[b] + q_lens[b]`.
    """
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime D = head_dim
    comptime PS = page_size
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
    var kv_blocks_elems = total_blocks * 2 * num_layers * PS * Hkv * D
    var o_elems = total_q * H * D

    var q_host = List(length=q_elems, fill=Float16(0))
    var kv_blocks_host = List(length=kv_blocks_elems, fill=Float16(0))
    var o_zero = List(length=o_elems, fill=Float16(0))
    var q_offsets_host = List(length=batch_size + 1, fill=UInt32(0))
    var cache_lengths_host = List(length=batch_size, fill=UInt32(0))
    var kv_lookup_host = List(
        length=batch_size * max_pages_per_seq,
        fill_with=lambda (i: Int) -> UInt32: UInt32(i),
    )

    q_offsets_host[0] = UInt32(0)
    for b in range(batch_size):
        q_offsets_host[b + 1] = q_offsets_host[b] + UInt32(q_lens[b])
        cache_lengths_host[b] = UInt32(cache_lens_prior[b])

    var rng = Rng(s=seed)
    for i in range(q_elems):
        q_host[i] = Float16((rng.next_unit() - 0.5))

    var row_stride = Hkv * D
    var layer_stride = PS * row_stride
    var dim1_stride = num_layers * layer_stride
    var block_stride_elems = 2 * dim1_stride
    var k_layer_off = 0 * dim1_stride + layer_idx * layer_stride
    var v_layer_off = 1 * dim1_stride + layer_idx * layer_stride
    for b in range(batch_size):
        var kv_len_b = cache_lens_prior[b] + q_lens[b]
        for c in range(kv_len_b):
            var page_idx, row_in_page = divmod(c, PS)
            var block_id = Int(kv_lookup_host[b * max_pages_per_seq + page_idx])
            for kh in range(Hkv):
                for d in range(D):
                    var base = (
                        block_id * block_stride_elems
                        + row_in_page * row_stride
                        + kh * D
                        + d
                    )
                    kv_blocks_host[k_layer_off + base] = Float16(
                        (rng.next_unit() - 0.5)
                    )
                    kv_blocks_host[v_layer_off + base] = Float16(
                        (rng.next_unit() - 0.5)
                    )

    var q_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var kv_dev = ctx.enqueue_create_buffer[.float16](kv_blocks_elems)
    var o_off_dev = ctx.enqueue_create_buffer[.float16](o_elems)
    var o_on_dev = ctx.enqueue_create_buffer[.float16](o_elems)
    var qoffs_dev = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    var clens_dev = ctx.enqueue_create_buffer[.uint32](batch_size)
    var lut_dev = ctx.enqueue_create_buffer[.uint32](
        batch_size * max_pages_per_seq
    )
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(kv_dev, kv_blocks_host)
    ctx.enqueue_copy(o_off_dev, o_zero)
    ctx.enqueue_copy(o_on_dev, o_zero)
    ctx.enqueue_copy(qoffs_dev, q_offsets_host)
    ctx.enqueue_copy(clens_dev, cache_lengths_host)
    ctx.enqueue_copy(lut_dev, kv_lookup_host)
    ctx.synchronize()

    comptime k_off = fa_sw_bound_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=PS,
        local_window=local_window,
        sliding_window_tile_bound=False,
    ]
    comptime k_on = fa_sw_bound_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=PS,
        local_window=local_window,
        sliding_window_tile_bound=True,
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
    )
    ctx.synchronize()

    var o_off = List(length=o_elems, fill=Float16(0))
    var o_on = List(length=o_elems, fill=Float16(0))
    ctx.enqueue_copy(o_off, o_off_dev)
    ctx.enqueue_copy(o_on, o_on_dev)
    ctx.synchronize()

    var ndiff = 0
    var max_abs_diff = Float32(0)
    for i in range(o_elems):
        var a = o_off[i].cast[.float32]()
        var b = o_on[i].cast[.float32]()
        if a != b:
            ndiff += 1
            var d = a - b if a > b else b - a
            if d > max_abs_diff:
                max_abs_diff = d

    # Report the tile range the bound actually removed for batch 0, so a case
    # that silently stops engaging (a shape change, a packing change) is
    # visible as `skipped=0` rather than passing vacuously.
    var q_global_min_b0 = cache_lens_prior[0]
    var win_start_b0 = q_global_min_b0 - local_window + 1
    var base_b0 = 0
    if win_start_b0 > 0:
        base_b0 = win_start_b0 // BN
    var nkv_b0 = (cache_lens_prior[0] + q_lens[0] + BN - 1) // BN

    var passed = ndiff == 0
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
        " skipped<=",
        base_b0,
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
    _ = kv_blocks_host^
    _ = o_zero^
    _ = q_offsets_host^
    _ = cache_lengths_host^
    _ = kv_lookup_host^
    return passed


def main() raises:
    print("== test_fa_sw_tile_bound_bitident: window tile-bound exactness ==")
    comptime num_cores = 16
    with DeviceContext.qaic() as ctx:
        var all_pass = True

        # --- small-D combo, window 256 ---
        # Deep: base = (2048-256+1)//64 = 28 of 33 tiles skipped.
        var ql = List[Int]()
        ql.append(32)
        var cl = List[Int]()
        cl.append(2048)
        all_pass &= run_bound_bitident[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=8,
            head_dim=64,
            page_size=128,
            local_window=256,
        ](ctx, ql, cl, UInt32(0x5117D001), String("sw deep     "))

        # Ragged: kv_len = 2032, last tile has 48 rows and lands INSIDE the
        # bounded range.
        var ql_r = List[Int]()
        ql_r.append(32)
        var cl_r = List[Int]()
        cl_r.append(2000)
        all_pass &= run_bound_bitident[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=8,
            head_dim=64,
            page_size=128,
            local_window=256,
        ](ctx, ql_r, cl_r, UInt32(0x5117D002), String("sw ragged   "))

        # Multi-Q-tile: q_len=128 is 4 Q tiles, so the packed work item spans a
        # Q BAND and the first live tile comes from the LOWEST Q row.
        var ql_m = List[Int]()
        ql_m.append(128)
        var cl_m = List[Int]()
        cl_m.append(1024)
        all_pass &= run_bound_bitident[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=8,
            head_dim=64,
            page_size=128,
            local_window=256,
        ](ctx, ql_m, cl_m, UInt32(0x5117D003), String("sw multiQ   "))

        # Mixed batch: deep, below-window and exactly-window in one launch.
        var ql_b = List[Int]()
        ql_b.append(32)
        ql_b.append(32)
        ql_b.append(32)
        var cl_b = List[Int]()
        cl_b.append(1500)
        cl_b.append(96)
        cl_b.append(256)
        all_pass &= run_bound_bitident[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=8,
            head_dim=64,
            page_size=128,
            local_window=256,
        ](ctx, ql_b, cl_b, UInt32(0x5117D004), String("sw mixed B=3"))

        # Below the window: the bound folds away, so this is a null control
        # that must also be bit-identical.
        var ql_n = List[Int]()
        ql_n.append(32)
        var cl_n = List[Int]()
        cl_n.append(64)
        all_pass &= run_bound_bitident[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=8,
            head_dim=64,
            page_size=128,
            local_window=256,
        ](ctx, ql_n, cl_n, UInt32(0x5117D005), String("sw below-win"))

        # --- production sliding shard: D=256, window 1024, TP=4 per-device
        # head counts (H=8, Hkv=4). ---
        var ql_p = List[Int]()
        ql_p.append(32)
        var cl_p = List[Int]()
        cl_p.append(4064)
        all_pass &= run_bound_bitident[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            page_size=128,
            local_window=1024,
        ](ctx, ql_p, cl_p, UInt32(0x5117D006), String("sw prod D256"))

        var ql_pr = List[Int]()
        ql_pr.append(5)
        var cl_pr = List[Int]()
        cl_pr.append(4001)
        all_pass &= run_bound_bitident[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            page_size=128,
            local_window=1024,
        ](ctx, ql_pr, cl_pr, UInt32(0x5117D007), String("sw verify q5"))

        print()
        print("==== summary ====")
        print(
            "  window tile-bound bit-exactness: ",
            "PASS" if all_pass else "FAIL",
        )
        if not all_pass:
            exit(1)
