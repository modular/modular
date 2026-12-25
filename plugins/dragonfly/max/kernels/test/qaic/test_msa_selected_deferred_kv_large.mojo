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
# A deferred-KV QSA selected-token attention over a main KV pool larger
# than one launch can map: 4.27 GiB of fp16 (2^31 * 1.065 elements). The
# selected pages sit 128 blocks apart, each in its own 16 MiB granule, the
# last past the first 2^31 elements, so each tile's 32 windows evict the
# previous tile's from the 33-slot page map. The deferred run must match,
# bit for bit, the pointer-mode run over a small pool of the same pages.
#
# 4-5 GiB of live device allocations: like `test_fa_deferred_kv_large.mojo`,
# run it by hand on an idle device, not under `//...`:
#   RUN_LARGE_SELECTED=1 ./bazelw test --config=local-skye100 \
#     //plugins/dragonfly/max/kernels/test/qaic\
#     :test_msa_selected_deferred_kv_large.mojo.test

from std.collections import List
from std.math import ceildiv, sqrt
from std.os import getenv
from std.sys import exit

from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max.mapping import DeferredBuffer

from builtin_kernels.qaic.attention.msa_prefill import (
    msa_selected_attention_dispatch,
)


comptime DTYPE = DType.float16

# One page: 2 planes * 2 layers * 128 tokens * 2 KV heads * 256 head dim
# fp16 = 262144 elements (512 KiB), so 8704 pages are 2^31 * 1.065 elements
# (4.27 GiB) and the last pages start past the first 2^31 elements, where a
# 32-bit element offset cannot name a page start.
comptime _NUM_LAYERS = 2
comptime _LAYER_IDX = 1
comptime _PAGE_SIZE = 128
comptime _HKV = 2
comptime _D = 256
comptime _H = 8
comptime _PAGE_ELEMS = 2 * _NUM_LAYERS * _PAGE_SIZE * _HKV * _D
comptime _NUM_PAGES = 8704
comptime _KV_ELEMS = _NUM_PAGES * _PAGE_ELEMS

# One decode query over 8192 cached keys, selecting one key on each of its
# 64 logical pages, at a varying offset. The table names the pages
# `_PAGE_STRIDE` blocks apart, ending at the pool's last block.
comptime _CACHE_LEN = 8192
comptime _SEL_WIDTH = 64
comptime _PAGE_STRIDE = 128
comptime _LIVE_PAGES = ceildiv(_CACHE_LEN, _PAGE_SIZE)
comptime _Q_ELEMS = _H * _D


def _big_page(p: Int) -> Int:
    return _NUM_PAGES - 1 - (_LIVE_PAGES - 1 - p) * _PAGE_STRIDE


def main() raises:
    if getenv("RUN_LARGE_SELECTED", "0") != "1":
        print("set RUN_LARGE_SELECTED=1 to run the 4.27 GiB pool test")
        return
    print(
        "== test_msa_selected_deferred_kv_large: pool past one launch's map =="
    )
    var live_host = List(
        length=_LIVE_PAGES * _PAGE_ELEMS, fill=Scalar[DTYPE](0)
    )
    var s = UInt32(0x5EED5001)
    for i in range(len(live_host)):
        s = s * UInt32(1103515245) + UInt32(12345)
        live_host[i] = Scalar[DTYPE](
            Float32((s >> 8) & UInt32(0xFFFF)) / Float32(65535.0) - 0.5
        )
    var q_host = List(length=_Q_ELEMS, fill=Scalar[DTYPE](0))
    for i in range(_Q_ELEMS):
        s = s * UInt32(1103515245) + UInt32(12345)
        q_host[i] = Scalar[DTYPE](
            Float32((s >> 8) & UInt32(0xFFFF)) / Float32(65535.0) - 0.5
        )

    var qoffs_host = List(length=2, fill=UInt32(0))
    qoffs_host[1] = UInt32(1)
    var lut_big_host = List(length=_LIVE_PAGES, fill=UInt32(0))
    var lut_small_host = List(length=_LIVE_PAGES, fill=UInt32(0))
    for p in range(_LIVE_PAGES):
        lut_big_host[p] = UInt32(_big_page(p))
        lut_small_host[p] = UInt32(p)
    var sel_host = List(length=_SEL_WIDTH, fill=Int32(-1))
    var counts_host = List(length=1, fill=Int32(_SEL_WIDTH))
    for c in range(_SEL_WIDTH):
        sel_host[c] = Int32(c * _PAGE_SIZE + (c * 37) % _PAGE_SIZE)

    with DeviceContext.qaic() as ctx:
        var big_d = ctx.enqueue_create_buffer[DTYPE](_KV_ELEMS)
        var small_d = ctx.enqueue_create_buffer[DTYPE](
            _LIVE_PAGES * _PAGE_ELEMS
        )
        var q_d = ctx.enqueue_create_buffer[DTYPE](_Q_ELEMS)
        var o_small_d = ctx.enqueue_create_buffer[DTYPE](_Q_ELEMS)
        var o_big_d = ctx.enqueue_create_buffer[DTYPE](_Q_ELEMS)
        var qoffs_d = ctx.enqueue_create_buffer[.uint32](2)
        var lut_big_d = ctx.enqueue_create_buffer[.uint32](_LIVE_PAGES)
        var lut_small_d = ctx.enqueue_create_buffer[.uint32](_LIVE_PAGES)
        var sel_d = ctx.enqueue_create_buffer[.int32](_SEL_WIDTH)
        var counts_d = ctx.enqueue_create_buffer[.int32](1)
        ctx.enqueue_copy(q_d, q_host)
        ctx.enqueue_copy(qoffs_d, qoffs_host)
        ctx.enqueue_copy(lut_big_d, lut_big_host)
        ctx.enqueue_copy(lut_small_d, lut_small_host)
        ctx.enqueue_copy(sel_d, sel_host)
        ctx.enqueue_copy(counts_d, counts_host)

        # The live pages: the small pool holds them at its start, the big
        # pool `_PAGE_STRIDE` blocks apart up to its last block.
        for p in range(_LIVE_PAGES):
            var big_page = _big_page(p)
            var big_view = big_d.create_sub_buffer[DTYPE](
                big_page * _PAGE_ELEMS, _PAGE_ELEMS
            )
            var small_view = small_d.create_sub_buffer[DTYPE](
                p * _PAGE_ELEMS, _PAGE_ELEMS
            )
            var page = List(length=_PAGE_ELEMS, fill=Scalar[DTYPE](0))
            for i in range(_PAGE_ELEMS):
                page[i] = live_host[p * _PAGE_ELEMS + i]
            ctx.enqueue_copy(big_view, page)
            ctx.enqueue_copy(small_view, page)
            # The page's last use is an async copy; keep it alive.
            _ = page^
        ctx.synchronize()

        var scale = Float32(1) / sqrt(Float32(_D))
        msa_selected_attention_dispatch[
            num_q_heads=_H,
            num_kv_heads=_HKV,
            head_dim=_D,
            group=_H // _HKV,
            max_selection_width=_SEL_WIDTH,
        ](
            o_small_d.unsafe_ptr().as_unsafe_any_origin(),
            q_d.unsafe_ptr().as_unsafe_any_origin(),
            qoffs_d.unsafe_ptr().as_unsafe_any_origin(),
            sel_d.unsafe_ptr().as_unsafe_any_origin(),
            counts_d.unsafe_ptr().as_unsafe_any_origin(),
            small_d.unsafe_ptr().as_unsafe_any_origin(),
            lut_small_d.unsafe_ptr().as_unsafe_any_origin(),
            1,
            1,
            _SEL_WIDTH,
            _PAGE_SIZE,
            _LIVE_PAGES,
            _NUM_LAYERS,
            _LAYER_IDX,
            scale,
            ctx,
        )
        msa_selected_attention_dispatch[
            num_q_heads=_H,
            num_kv_heads=_HKV,
            head_dim=_D,
            group=_H // _HKV,
            max_selection_width=_SEL_WIDTH,
            deferred_kv=True,
        ](
            o_big_d.unsafe_ptr().as_unsafe_any_origin(),
            q_d.unsafe_ptr().as_unsafe_any_origin(),
            qoffs_d.unsafe_ptr().as_unsafe_any_origin(),
            sel_d.unsafe_ptr().as_unsafe_any_origin(),
            counts_d.unsafe_ptr().as_unsafe_any_origin(),
            # The pool pointer is a never-read dangling stand-in, exactly
            # as the fixed registration passes it: the launch maps every
            # live allocation it is handed, and a body that read through the
            # pointer would fault. The pool itself arrives as a
            # `DeferredBuffer` the launch maps none of.
            Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
            lut_big_d.unsafe_ptr().as_unsafe_any_origin(),
            1,
            1,
            _SEL_WIDTH,
            _PAGE_SIZE,
            _LIVE_PAGES,
            _NUM_LAYERS,
            _LAYER_IDX,
            scale,
            ctx,
            DeferredBuffer[DTYPE](
                unsafe_device_ptr=big_d.unsafe_ptr().as_unsafe_any_origin(),
                count=_KV_ELEMS,
            ),
        )
        ctx.synchronize()

        var o_small_host = List(length=_Q_ELEMS, fill=Scalar[DTYPE](0))
        var o_big_host = List(length=_Q_ELEMS, fill=Scalar[DTYPE](0))
        ctx.enqueue_copy(o_small_host, o_small_d)
        ctx.enqueue_copy(o_big_host, o_big_d)
        ctx.synchronize()

        var mismatches = 0
        for i in range(_Q_ELEMS):
            if o_small_host[i].to_bits() != o_big_host[i].to_bits():
                mismatches += 1
        print(
            "    pool: ",
            _KV_ELEMS * 2 // (1024 * 1024),
            " MiB; selected keys=",
            _SEL_WIDTH,
            "; bit_mismatches=",
            mismatches,
            " PASS" if mismatches == 0 else " FAIL",
        )
        # These lists' last use is an async copy; keep them alive past the
        # sync.
        _ = live_host^
        _ = q_host^
        _ = o_small_host^
        _ = o_big_host^
        if mismatches != 0:
            print("FAIL")
            exit(1)
    print("PASS")
