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

# A paged decode over a KV pool larger than one launch can map: about 5 GiB of
# fp16, with the live pages in the LAST blocks, past the first 4 GiB. Only the
# deferred-KV mode can run this (a pointer-mode launch cannot map the pool), so
# the check is against an fp32 host reference, not against pointer mode.
#
# 4-5 GiB of live device allocations: like `test_qaic_deferred_buffer.mojo` in
# the plugin tests, this needs an idle device and is excluded from `//...`
# (see `_MANUAL_TESTS` in this directory's BUILD file). Run it by hand:
#   bazel test --config=remote-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_fa_deferred_kv_large.mojo.test

from max.gpu.host import DeviceContext
from std.math import exp as std_exp, sqrt as std_sqrt

from qaic_max import NPUExecutionConfiguration
from qaic_max.host.qaic import qaic_deferred
from qaic_max.mapping import DeferredBuffer

from builtin_kernels.qaic.attention.fa_decode_hvx_ragged_paged import (
    FA_DECODE_LOAD_THREAD_ID,
    FA_DECODE_NUM_HVX,
    FA_DECODE_THREAD_MASK,
    fa_decode_hvx_ragged_paged_deferred,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES


# Geometry: a full Gemma 4 sliding layer's per-device shard. One block is
# 2 * 60 * 128 * 4 * 256 fp16 = 30 MiB, so 160 blocks are 4.69 GiB and the
# last blocks start past the first 4 GiB (element 2^31).
comptime _NUM_LAYERS = 60
comptime _LAYER_IDX = 59
comptime _PAGE_SIZE = 128
comptime _HKV = 4
comptime _D = 256
comptime _H = 8
comptime _NUM_BLOCKS = 160
comptime _BLOCK_ELEMS = 2 * _NUM_LAYERS * _PAGE_SIZE * _HKV * _D
comptime _LAYER_STRIDE = _PAGE_SIZE * _HKV * _D
comptime _KV_ELEMS = _NUM_BLOCKS * _BLOCK_ELEMS
comptime _LIVE_PAGES = 4
comptime _KV_LEN = _LIVE_PAGES * _PAGE_SIZE
# The live blocks: the last ones, whose element offsets pass 2^31.
comptime _FIRST_LIVE_BLOCK = _NUM_BLOCKS - _LIVE_PAGES


struct Rng:
    var s: UInt32

    def __init__(out self, seed: UInt32):
        self.s = seed

    def next_unit(mut self) -> Float32:
        self.s = self.s * 1103515245 + UInt32(12345)
        return Float32((self.s >> 8) & UInt32(0xFFFF)) / Float32(65535.0)


def fa_paged_decode_deferred_kernel(
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_deferred: DeferredBuffer[DType.float16],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
):
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(_D)))
    fa_decode_hvx_ragged_paged_deferred[
        num_cores=DRAGONFLY_NUM_CORES,
        n_heads=_H,
        head_dim=_D,
        n_kv_heads=_HKV,
        page_size=_PAGE_SIZE,
        num_hvx_threads=FA_DECODE_NUM_HVX,
        load_thread_id=FA_DECODE_LOAD_THREAD_ID,
    ](
        q,
        kv_deferred,
        output,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
    )


def main() raises:
    print("== test_fa_deferred_kv_large: pool past one launch's map ==")
    print(
        "   pool: ",
        _KV_ELEMS * 2 // (1024 * 1024),
        " MiB; first live block at element ",
        _FIRST_LIVE_BLOCK * _BLOCK_ELEMS,
        " (2^31 = ",
        1 << 31,
        ")",
    )
    with DeviceContext.qaic() as ctx:
        var rng = Rng(UInt32(0x5EEDF00D))

        # Q: one token, H heads.
        var q_host = List(length=_H * _D, fill=Float16(0))
        for i in range(_H * _D):
            q_host[i] = Float16(rng.next_unit() - 0.5)

        # Only the live blocks' layer slices ever hold data; the rest of the
        # 5 GiB pool stays unmapped and unread. Keep host copies for the
        # reference.
        var k_host = List(length=_KV_LEN * _HKV * _D, fill=Float16(0))
        var v_host = List(length=_KV_LEN * _HKV * _D, fill=Float16(0))
        for i in range(_KV_LEN * _HKV * _D):
            k_host[i] = Float16(rng.next_unit() - 0.5)
            v_host[i] = Float16(rng.next_unit() - 0.5)

        var q_offsets_host = List(length=2, fill=UInt32(0))
        q_offsets_host[1] = UInt32(1)
        var cache_lengths_host = List(length=1, fill=UInt32(_KV_LEN - 1))
        var lut_host = List(length=_LIVE_PAGES, fill=UInt32(0))
        for p in range(_LIVE_PAGES):
            lut_host[p] = UInt32(_FIRST_LIVE_BLOCK + p)

        var q_dev = ctx.enqueue_create_buffer[.float16](_H * _D)
        var kv_dev = ctx.enqueue_create_buffer[.float16](_KV_ELEMS)
        var o_dev = ctx.enqueue_create_buffer[.float16](_H * _D)
        var qoff_dev = ctx.enqueue_create_buffer[.uint32](2)
        var clen_dev = ctx.enqueue_create_buffer[.uint32](1)
        var lut_dev = ctx.enqueue_create_buffer[.uint32](_LIVE_PAGES)
        ctx.enqueue_copy(q_dev, q_host)
        ctx.enqueue_copy(qoff_dev, q_offsets_host)
        ctx.enqueue_copy(clen_dev, cache_lengths_host)
        ctx.enqueue_copy(lut_dev, lut_host)

        # Fill the live blocks' K and V layer slices through sub-buffer views:
        # eight copies of _LAYER_STRIDE elements, none of them near the start
        # of the pool.
        for p in range(_LIVE_PAGES):
            var block = _FIRST_LIVE_BLOCK + p
            var k_off = block * _BLOCK_ELEMS + _LAYER_IDX * _LAYER_STRIDE
            var v_off = (
                block * _BLOCK_ELEMS
                + _NUM_LAYERS * _LAYER_STRIDE
                + _LAYER_IDX * _LAYER_STRIDE
            )
            var k_view = kv_dev.create_sub_buffer[DType.float16](
                k_off, _LAYER_STRIDE
            )
            var v_view = kv_dev.create_sub_buffer[DType.float16](
                v_off, _LAYER_STRIDE
            )
            var k_slice = List(length=_LAYER_STRIDE, fill=Float16(0))
            var v_slice = List(length=_LAYER_STRIDE, fill=Float16(0))
            for r in range(_PAGE_SIZE):
                for e in range(_HKV * _D):
                    k_slice[r * _HKV * _D + e] = k_host[
                        p * _PAGE_SIZE * _HKV * _D + r * _HKV * _D + e
                    ]
                    v_slice[r * _HKV * _D + e] = v_host[
                        p * _PAGE_SIZE * _HKV * _D + r * _HKV * _D + e
                    ]
            ctx.enqueue_copy(k_view, k_slice)
            ctx.enqueue_copy(v_view, v_slice)
            # The slices' last use is an async copy; keep them alive.
            _ = k_slice^
            _ = v_slice^
        ctx.synchronize()

        var compiled = ctx.compile_function[fa_paged_decode_deferred_kernel]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(
                num_cores=DRAGONFLY_NUM_CORES,
                core_thread_mask=UInt32(FA_DECODE_THREAD_MASK),
            ),
            compiled,
            q_dev,
            qaic_deferred(kv_dev),
            o_dev,
            qoff_dev,
            clen_dev,
            lut_dev,
            _LIVE_PAGES,
            _NUM_LAYERS,
            UInt32(_LAYER_IDX),
            1,
        )
        ctx.synchronize()

        var o_host = List(length=_H * _D, fill=Float16(0))
        ctx.enqueue_copy(o_host, o_dev)
        ctx.synchronize()

        # Fp32 paged SDPA reference over the same live rows.
        var inv_sqrt_d = Float32(1.0) / std_sqrt(Float32(_D))
        var max_err = Float32(0.0)
        for h in range(_H):
            var kv_h = h // (_H // _HKV)
            var scores = List(length=_KV_LEN, fill=Float32(0))
            var max_s = Float32(-1.0e30)
            for c in range(_KV_LEN):
                var acc = Float32(0.0)
                for d in range(_D):
                    var qv = q_host[h * _D + d].cast[.float32]()
                    var kv = k_host[c * _HKV * _D + kv_h * _D + d].cast[
                        .float32
                    ]()
                    acc += qv * kv
                scores[c] = acc * inv_sqrt_d
                if scores[c] > max_s:
                    max_s = scores[c]
            var ssum = Float32(0.0)
            for c in range(_KV_LEN):
                scores[c] = std_exp(scores[c] - max_s)
                ssum += scores[c]
            var inv_sum = Float32(1.0) / ssum
            for d in range(_D):
                var acc2 = Float32(0.0)
                for c in range(_KV_LEN):
                    var vv = v_host[c * _HKV * _D + kv_h * _D + d].cast[
                        .float32
                    ]()
                    acc2 += scores[c] * vv * inv_sum
                var err = abs(o_host[h * _D + d].cast[.float32]() - acc2)
                if o_host[h * _D + d] != o_host[h * _D + d]:
                    err = Float32(1.0e30)
                if err > max_err:
                    max_err = err
        var ok = max_err < Float32(1.0e-2)
        print(
            "   max_abs_err vs fp32 reference =",
            max_err,
            " PASS" if ok else " FAIL",
        )
        # These lists' last use is an async copy; keep them alive past the sync.
        _ = q_host^
        _ = k_host^
        _ = v_host^
        _ = o_host^
        if not ok:
            raise Error("test_fa_deferred_kv_large failed")
    print("== test_fa_deferred_kv_large: PASS ==")
