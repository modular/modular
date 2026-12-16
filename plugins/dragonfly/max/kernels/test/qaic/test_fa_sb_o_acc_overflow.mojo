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

# Regression test for the multi-row FA bodies' O_acc precision
# (`FA_O_ACC_DTYPE`).
#
# Builds the shape where an fp16 O_acc overflows: the per-device shard of a
# global layer (H=8, Hkv=1, D=512, scale 1.0) with a few speculative-verify
# rows at a long cache depth. The first 64-key tile scores LOW and every later
# key HIGH = LOW + 5, under the 5.5 lazy-rescale threshold, so the running max
# stays at LOW and each later key weighs e^5 ~ 148 until the final divide.
# With every V = 1 the exact output is 1.0, but the unnormalized numerator
# reaches ~148 * cache_len, past fp16's 65504 from about 450 keys on. One
# 64-key P.V tile stays near 9.5K, so the HMX tile output itself is in range;
# only the running accumulator is not.

from max.gpu.host import DeviceContext
from std.sys import exit

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.attention.mha_ragged_paged import (
    fa_ragged_paged_thread_mask,
    flash_attention_ragged_paged,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES


comptime H = 8
comptime HKV = 1
comptime D = 512
comptime PS = 128
comptime Q_LEN = 4
comptime LOW_SCORE = Float16(10.0)
comptime HIGH_SCORE = Float16(15.0)
# The first KV tile (BN = 64 keys) holds the low scores.
comptime LOW_KEYS = 64
comptime TOL = Float32(2.0e-3)


def overflow_kernel(
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    o: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
):
    flash_attention_ragged_paged[
        num_cores=DRAGONFLY_NUM_CORES,
        n_heads=H,
        head_dim=D,
        n_kv_heads=HKV,
        page_size=PS,
        max_lut_pages_per_seq=1024,
    ](
        q,
        kv_blocks,
        o,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        max_pages_per_seq,
        1,
        UInt32(0),
        1,
        Float16(1.0),
    )


def run_depth(ctx: DeviceContext, cache_len: Int) raises -> Float32:
    """Runs `Q_LEN` rows at `cache_len` and returns max |O - 1| (1e30 on NaN).
    """
    comptime FA_MASK = fa_ragged_paged_thread_mask[
        local_window=0, n_kv_heads=HKV
    ]()
    var kv_len = cache_len + Q_LEN
    var pages = (kv_len + PS - 1) // PS
    var q_elems = Q_LEN * H * D
    var kv_elems = pages * 2 * PS * HKV * D
    var o_elems = q_elems

    # Every query row and head is e0, so a key's score is its d == 0 entry.
    var q_host = List(
        length=q_elems,
        fill_with=lambda (i: Int) -> Float16: (
            Float16(1.0) if i % D == 0 else Float16(0.0)
        ),
    )
    var kv_host = List(length=kv_elems, fill=Float16(0))
    var o_host = List(length=o_elems, fill=Float16(0))
    var qoffs_host: List[UInt32] = [0, UInt32(Q_LEN)]
    var clens_host: List[UInt32] = [UInt32(cache_len)]
    var lut_host = List(
        length=pages, fill_with=lambda (p: Int) -> UInt32: UInt32(p)
    )

    # Rank-6 `[block, K|V, layer, row, kv_head, d]`, one layer and kv head.
    var block_stride = 2 * PS * D
    for c in range(kv_len):
        var block, row = divmod(c, PS)
        var k_off = block * block_stride + row * D
        var v_off = k_off + PS * D
        kv_host[k_off] = LOW_SCORE if c < LOW_KEYS else HIGH_SCORE
        for d in range(D):
            kv_host[v_off + d] = Float16(1.0)

    var q_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var kv_dev = ctx.enqueue_create_buffer[.float16](kv_elems)
    var o_dev = ctx.enqueue_create_buffer[.float16](o_elems)
    var qoffs_dev = ctx.enqueue_create_buffer[.uint32](2)
    var clens_dev = ctx.enqueue_create_buffer[.uint32](1)
    var lut_dev = ctx.enqueue_create_buffer[.uint32](pages)
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(kv_dev, kv_host)
    ctx.enqueue_copy(o_dev, o_host)
    ctx.enqueue_copy(qoffs_dev, qoffs_host)
    ctx.enqueue_copy(clens_dev, clens_host)
    ctx.enqueue_copy(lut_dev, lut_host)
    ctx.synchronize()

    var compiled = ctx.compile_function[overflow_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=DRAGONFLY_NUM_CORES, core_thread_mask=UInt32(FA_MASK)
        ),
        compiled,
        q_dev,
        kv_dev,
        o_dev,
        qoffs_dev,
        clens_dev,
        lut_dev,
        pages,
    )
    ctx.synchronize()
    ctx.enqueue_copy(o_host, o_dev)
    ctx.synchronize()

    var max_err = Float32(0.0)
    for i in range(o_elems):
        var g = o_host[i].cast[.float32]()
        # `e > max_err` is false for NaN, so test for it explicitly.
        if g != g:
            max_err = Float32(1.0e30)
            break
        var e = abs(g - Float32(1.0))
        if e > max_err:
            max_err = e

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = q_host^
    _ = kv_host^
    _ = qoffs_host^
    _ = clens_host^
    _ = lut_host^
    return max_err


def main() raises:
    print("== test_fa_sb_o_acc_overflow: O_acc range at depth ==")
    var depths: List[Int] = [4096, 16384, 32768]
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        for depth in depths:
            var err = run_depth(ctx, depth)
            var ok = err <= TOL
            all_ok = all_ok and ok
            print(
                "  cache_len=",
                depth,
                " max_err=",
                err,
                " ->",
                "PASS" if ok else "FAIL",
            )
    if not all_ok:
        exit(1)
