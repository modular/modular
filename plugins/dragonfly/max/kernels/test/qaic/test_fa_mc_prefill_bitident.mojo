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

# Anti-rot regression for the cross-core multicast-KV crouton dedup on the
# GLOBAL fp16 prefill path (`flash_attention_ragged_paged`, engaged via
# `multicast_kv=True`). The production default `_MC_PREFILL_ENABLED` is False,
# so the `comptime if engage_mc:` block is elided from every production build
# and would silently bitrot on unrelated changes. This test passes
# `multicast_kv=True` DIRECTLY (never touching the global default), forcing the
# multicast block to COMPILE + RUN, and asserts the engaged mc-ON (leader
# broadcast) and mc-OFF (self-convert) outputs are BIT-IDENTICAL to the
# production `multicast_kv=False` path -- the dedup is a pure VTCM->VTCM copy of
# the same crouton, so the result is bit-exact. Kept in its own module (rather
# than appended to test_fa_ragged_paged.mojo) so the extra D=512 kernel
# instantiations don't overflow that module's device-kernel offload budget.

from max.gpu.host import DeviceContext
from std.math import ceildiv, sqrt as std_sqrt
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


def fa_ragged_paged_mc_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    max_batch: Int = 32,
    max_lut_pages_per_seq: Int = 1024,
    local_window: Int = 0,
    multicast_kv: Bool = False,
    mc_self_convert: Bool = False,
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
        max_batch=max_batch,
        max_lut_pages_per_seq=max_lut_pages_per_seq,
        local_window=local_window,
        multicast_kv=multicast_kv,
        mc_self_convert=mc_self_convert,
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


def run_mc_bitident[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    q_len: Int,
](ctx: DeviceContext, seed: UInt32, label: String) raises -> Bool:
    """Runs prod (`multicast_kv=False`), mc-OFF (`True`, self-convert) and mc-ON
    (`True`, broadcast) on the GLOBAL engaging shape and asserts the two engaged
    outputs are bit-identical to prod. Requires `local_window == 0` and
    `n_kv_heads == 1` (else `engage_mc` is comptime-False and all three collapse
    to the same production path -- still passes, but exercises nothing).
    """
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime D = head_dim
    comptime PS = page_size
    comptime num_layers = 1
    comptime layer_idx = 0
    comptime batch_size = 1
    comptime local_window = 0

    var kv_len = q_len
    var pages_per_seq = ceildiv(kv_len, PS)
    if pages_per_seq == 0:
        pages_per_seq = 1
    var total_blocks = pages_per_seq

    var q_elems = q_len * H * D
    var kv_blocks_elems = total_blocks * 2 * num_layers * PS * Hkv * D
    var o_elems = q_len * H * D

    var q_host = List(length=q_elems, fill=Float16(0))
    var kv_blocks_host = List(length=kv_blocks_elems, fill=Float16(0))
    var o_zero = List(length=o_elems, fill=Float16(0))
    var q_offsets_host: List[UInt32] = [0, UInt32(q_len)]
    var cache_lengths_host: List[UInt32] = [0]
    var kv_lookup_host = List(
        length=batch_size * pages_per_seq,
        fill_with=lambda (p: Int) -> UInt32: UInt32(p),
    )

    var rng = Rng(s=seed)
    for i in range(q_elems):
        q_host[i] = Float16((rng.next_unit() - 0.5))
    var row_stride = Hkv * D
    var layer_stride = PS * row_stride
    var dim1_stride = num_layers * layer_stride
    var block_stride_elems = 2 * dim1_stride
    var k_layer_off = 0 * dim1_stride + layer_idx * layer_stride
    var v_layer_off = 1 * dim1_stride + layer_idx * layer_stride
    for c in range(kv_len):
        var page_idx, row_in_page = divmod(c, PS)
        var block_id = Int(kv_lookup_host[page_idx])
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
    var o_prod_dev = ctx.enqueue_create_buffer[.float16](o_elems)
    var o_off_dev = ctx.enqueue_create_buffer[.float16](o_elems)
    var o_on_dev = ctx.enqueue_create_buffer[.float16](o_elems)
    var qoffs_dev = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    var clens_dev = ctx.enqueue_create_buffer[.uint32](batch_size)
    var lut_dev = ctx.enqueue_create_buffer[.uint32](batch_size * pages_per_seq)
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(kv_dev, kv_blocks_host)
    ctx.enqueue_copy(o_prod_dev, o_zero)
    ctx.enqueue_copy(o_off_dev, o_zero)
    ctx.enqueue_copy(o_on_dev, o_zero)
    ctx.enqueue_copy(qoffs_dev, q_offsets_host)
    ctx.enqueue_copy(clens_dev, cache_lengths_host)
    ctx.enqueue_copy(lut_dev, kv_lookup_host)
    ctx.synchronize()

    comptime k_prod = fa_ragged_paged_mc_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=PS,
        local_window=local_window,
        multicast_kv=False,
        mc_self_convert=False,
    ]
    comptime k_off = fa_ragged_paged_mc_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=PS,
        local_window=local_window,
        multicast_kv=True,
        mc_self_convert=True,
    ]
    comptime k_on = fa_ragged_paged_mc_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=PS,
        local_window=local_window,
        multicast_kv=True,
        mc_self_convert=False,
    ]
    var c_prod = ctx.compile_function[k_prod]()
    var c_off = ctx.compile_function[k_off]()
    var c_on = ctx.compile_function[k_on]()

    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        c_prod,
        q_dev,
        kv_dev,
        o_prod_dev,
        qoffs_dev,
        clens_dev,
        lut_dev,
        pages_per_seq,
        num_layers,
        UInt32(layer_idx),
        batch_size,
    )
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        c_off,
        q_dev,
        kv_dev,
        o_off_dev,
        qoffs_dev,
        clens_dev,
        lut_dev,
        pages_per_seq,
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
        pages_per_seq,
        num_layers,
        UInt32(layer_idx),
        batch_size,
    )
    ctx.synchronize()

    var o_prod = List(length=o_elems, fill=Float16(0))
    var o_off = List(length=o_elems, fill=Float16(0))
    var o_on = List(length=o_elems, fill=Float16(0))
    ctx.enqueue_copy(o_prod, o_prod_dev)
    ctx.enqueue_copy(o_off, o_off_dev)
    ctx.enqueue_copy(o_on, o_on_dev)
    ctx.synchronize()

    var on_vs_prod = 0
    var off_vs_prod = 0
    for i in range(o_elems):
        if o_on[i].cast[.float32]() != o_prod[i].cast[.float32]():
            on_vs_prod += 1
        if o_off[i].cast[.float32]() != o_prod[i].cast[.float32]():
            off_vs_prod += 1
    var passed = (on_vs_prod == 0) and (off_vs_prod == 0)

    print(
        "  ",
        label,
        " H=",
        H,
        " Hkv=",
        Hkv,
        " D=",
        D,
        " L=",
        q_len,
        " mc_on!=prod=",
        on_vs_prod,
        " mc_off!=prod=",
        off_vs_prod,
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
    print("== test_fa_mc_prefill_bitident: multicast-KV dedup anti-rot ==")
    comptime num_cores = 16
    with DeviceContext.qaic() as ctx:
        # GLOBAL D=512 TP=4 per-device engaging shape (Hkv==1, local_window==0).
        var t_mc = run_mc_bitident[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            q_len=128,
        ](ctx, UInt32(0xB17C0DE), String("mc bitident L=128"))

        print()
        print("==== summary ====")
        print("  mc bitident L=128: ", "PASS" if t_mc else "FAIL")
        if not t_mc:
            exit(1)
