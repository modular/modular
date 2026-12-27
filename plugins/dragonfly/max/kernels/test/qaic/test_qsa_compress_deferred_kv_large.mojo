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
# A deferred-KV QSA index-key compression over an index pool larger than
# one launch can map: 5.5 GiB of fp16, with the 24 live pages scattered
# past the first 2^31 elements, about 64 MiB apart. Each live page is its own
# granule window, and one core's 24 windows pass the codes map's 17 slots, so
# the LRU evicts at 64-bit offsets. The incremental window must match, bit
# for bit, the pointer-mode kernel over a small pool of the same live pages.
#
# 5.5 GiB of live device allocations: like `test_fa_deferred_kv_large.mojo`,
# run it by hand on an idle device, not under `//...`:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic\
#     :test_qsa_compress_deferred_kv_large.mojo.test

from std.collections import List
from std.math import ceildiv, cos, sin
from std.sys import exit

from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max import NPUExecutionConfiguration
from qaic_max.mapping import DeferredBuffer

from builtin_kernels.qaic.attention.qsa.compress_keys import (
    QSA_CODES_MAP_SLOTS,
    QSA_DEFERRED_KV_FITS,
    qsa_compress_keys_pool_npu,
)


comptime DTYPE = DType.float16
comptime EPS = Float32(1e-6)
comptime NUM_LAYERS = 2
comptime LAYER_IDX = 1
comptime HEAD_DIM = 128
comptime ROTARY_DIM = 64
comptime RATIO = 4
comptime PAGE_SIZE = 128

# One page: 2 planes * 2 layers * 128 tokens * 128 head dim fp16
# = 65536 elements (128 KiB). Page 32768 starts at element 2^31, where a
# 32-bit element offset can no longer name a page start; 45056 pages hold
# 5.5 GiB.
comptime _PAGE_ELEMS = 2 * NUM_LAYERS * PAGE_SIZE * HEAD_DIM
comptime _NUM_PAGES = 45056
comptime _KV_ELEMS = _NUM_PAGES * _PAGE_ELEMS
# Live page k sits at physical page _FIRST_LIVE + k * _LIVE_STRIDE: page ids
# 517 apart are never consecutive, so the map extends no run, and each live
# page falls in its own 16 MiB granule, so each gets its own window.
comptime _FIRST_LIVE = 32769
comptime _LIVE_STRIDE = 517

# One sequence holding 8192 keys that this forward extends by 3072: the
# incremental window is blocks [2048, 2816), logical pages 64..87.
comptime _CACHE_LEN = 8192
comptime _KEY_COUNTS = 11264
comptime _LIVE_PAGES = 24
# One core, so one page map sees every live page.
comptime _CORES = 1
comptime _PAGES_PER_SEQ = ceildiv(_KEY_COUNTS, PAGE_SIZE)
comptime _MAX_BLOCKS = ceildiv(_KEY_COUNTS, RATIO)
comptime _FIRST_BLOCK = _CACHE_LEN // RATIO
comptime _OUT_ROWS = _MAX_BLOCKS - _FIRST_BLOCK


def _big_page(logical: Int) -> Int:
    """The big pool's physical page for a logical page: scattered for the
    live window, the identity for the cached prefix it never reads."""
    var first_live = _CACHE_LEN // PAGE_SIZE
    if logical < first_live:
        return logical
    return _FIRST_LIVE + (logical - first_live) * _LIVE_STRIDE


def _fill_freqs(mut dst: List[Float32]):
    for pos in range(_KEY_COUNTS):
        for i in range(ROTARY_DIM // 2):
            var angle = Float32(pos) / Float32(1 << (i % 7 + 3))
            dst[pos * ROTARY_DIM + 2 * i] = cos(angle)
            dst[pos * ROTARY_DIM + 2 * i + 1] = sin(angle)


def _fill_live(mut dst: List[Scalar[DTYPE]], first_page: Int, seed: UInt32):
    """Fills `dst`'s live pages with deterministic raw keys."""
    var s = seed
    for p in range(_LIVE_PAGES):
        for i in range(_PAGE_ELEMS):
            s = s * UInt32(1103515245) + UInt32(12345)
            dst[(first_page + p) * _PAGE_ELEMS + i] = Scalar[DTYPE](
                Float32((s >> 8) & UInt32(0xFFFF)) / Float32(65535.0) - 0.5
            )


def _compress_kernel(
    pool: Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin],
    rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    gamma: Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin],
    freqs: Pointer[Float32, MutUnsafeAnyOrigin],
    key_counts: Pointer[Int32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin],
    lut: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch: Int,
    max_blocks: Int,
    pool_stride: Int,
    page_size: Int,
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
    eps: Float32,
    rope_base: Pointer[Int32, MutUnsafeAnyOrigin],
    idx_scales: Pointer[Float16, MutUnsafeAnyOrigin],
) -> None:
    """The pooled fp16 compress, pointer mode, from one host launch."""
    qsa_compress_keys_pool_npu[
        DTYPE,
        DType.float32,
        HEAD_DIM,
        ROTARY_DIM,
        RATIO,
        _CORES,
        True,
    ](
        pool,
        rows,
        gamma,
        freqs,
        key_counts,
        cache_lengths,
        kv_blocks,
        lut,
        batch,
        max_blocks,
        pool_stride,
        page_size,
        lut_stride,
        num_layers,
        layer_idx,
        eps,
        rope_base,
        idx_scales,
        False,
    )


def _compress_deferred_kernel(
    pool: Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin],
    rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    gamma: Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin],
    freqs: Pointer[Float32, MutUnsafeAnyOrigin],
    key_counts: Pointer[Int32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_deferred: DeferredBuffer[DTYPE],
    lut: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch: Int,
    max_blocks: Int,
    pool_stride: Int,
    page_size: Int,
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
    eps: Float32,
    rope_base: Pointer[Int32, MutUnsafeAnyOrigin],
    idx_scales: Pointer[Float16, MutUnsafeAnyOrigin],
) -> None:
    """The pooled fp16 compress over a pool the launch maps none of.

    The fp16 cache has no scales pool: the launch argument is a real
    pointer the kernel never reads.
    """
    qsa_compress_keys_pool_npu[
        DTYPE,
        DType.float32,
        HEAD_DIM,
        ROTARY_DIM,
        RATIO,
        _CORES,
        True,
        True,
    ](
        pool,
        rows,
        gamma,
        freqs,
        key_counts,
        cache_lengths,
        kv_deferred,
        lut,
        batch,
        max_blocks,
        pool_stride,
        page_size,
        lut_stride,
        num_layers,
        layer_idx,
        eps,
        rope_base,
        # The fp16 cache has no scales pool: a zero-count stand-in the
        # kernel never reads.
        DeferredBuffer[DTYPE](
            unsafe_device_ptr=idx_scales.as_unsafe_any_origin(),
            count=0,
        ),
        False,
    )


def main() raises:
    comptime if not QSA_DEFERRED_KV_FITS:
        print("SKIP: the deferred compressor doesn't fit this target")
    else:
        comptime assert _LIVE_PAGES > QSA_CODES_MAP_SLOTS, "the case must evict"
        comptime assert (
            _FIRST_LIVE + (_LIVE_PAGES - 1) * _LIVE_STRIDE < _NUM_PAGES
        ), "the live pages must fit the pool"
        print(
            "== test_qsa_compress_deferred_kv_large: pool past one launch's"
            " map =="
        )
        var out_elems = _MAX_BLOCKS * HEAD_DIM
        var live_host = List(
            length=_LIVE_PAGES * _PAGE_ELEMS, fill=Scalar[DTYPE](0)
        )
        _fill_live(live_host, 0, UInt32(0x5EED3001))

        var gamma_host = List(length=HEAD_DIM, fill=Scalar[DTYPE](1.0))
        var freqs_host = List(length=_KEY_COUNTS * ROTARY_DIM, fill=Float32(0))
        _fill_freqs(freqs_host)
        var counts_host = List(length=1, fill=Int32(_KEY_COUNTS))
        var clen_host = List(length=1, fill=UInt32(_CACHE_LEN))
        var rows_host = List(length=1, fill=UInt32(0))
        # The big pool's table scatters the live pages; the small pool's is the
        # identity, and both hold the same live page contents.
        var lut_big_host = List(length=_PAGES_PER_SEQ, fill=UInt32(0))
        var lut_small_host = List(length=_PAGES_PER_SEQ, fill=UInt32(0))
        for p in range(_PAGES_PER_SEQ):
            lut_big_host[p] = UInt32(_big_page(p))
            lut_small_host[p] = UInt32(p)

        with DeviceContext.qaic() as ctx:
            var big_d = ctx.enqueue_create_buffer[DTYPE](_KV_ELEMS)
            var small_d = ctx.enqueue_create_buffer[DTYPE](
                _PAGES_PER_SEQ * _PAGE_ELEMS
            )
            var lut_big_d = ctx.enqueue_create_buffer[.uint32](_PAGES_PER_SEQ)
            var lut_small_d = ctx.enqueue_create_buffer[.uint32](_PAGES_PER_SEQ)
            var gamma_d = ctx.enqueue_create_buffer[DTYPE](HEAD_DIM)
            var freqs_d = ctx.enqueue_create_buffer[.float32](
                _KEY_COUNTS * ROTARY_DIM
            )
            var counts_d = ctx.enqueue_create_buffer[.int32](1)
            var clen_d = ctx.enqueue_create_buffer[.uint32](1)
            var rows_d = ctx.enqueue_create_buffer[.uint32](1)
            var rope_base_d = ctx.enqueue_create_buffer[.int32](1)
            var out_small_d = ctx.enqueue_create_buffer[DTYPE](out_elems)
            var out_big_d = ctx.enqueue_create_buffer[DTYPE](out_elems)
            ctx.enqueue_copy(lut_big_d, lut_big_host)
            ctx.enqueue_copy(lut_small_d, lut_small_host)
            ctx.enqueue_copy(gamma_d, gamma_host)
            ctx.enqueue_copy(freqs_d, freqs_host)
            ctx.enqueue_copy(counts_d, counts_host)
            ctx.enqueue_copy(clen_d, clen_host)
            ctx.enqueue_copy(rows_d, rows_host)
            rope_base_d.enqueue_fill(Int32(0))
            out_small_d.enqueue_fill(Scalar[DTYPE](0))
            out_big_d.enqueue_fill(Scalar[DTYPE](0))

            # The live pages: the small pool holds them at their logical pages,
            # the big pool at the scattered pages past element 2^31.
            comptime first_live = _CACHE_LEN // PAGE_SIZE
            for p in range(_LIVE_PAGES):
                var big_view = big_d.create_sub_buffer[DTYPE](
                    _big_page(first_live + p) * _PAGE_ELEMS, _PAGE_ELEMS
                )
                var small_view = small_d.create_sub_buffer[DTYPE](
                    (first_live + p) * _PAGE_ELEMS, _PAGE_ELEMS
                )
                var page = List(length=_PAGE_ELEMS, fill=Scalar[DTYPE](0))
                for i in range(_PAGE_ELEMS):
                    page[i] = live_host[p * _PAGE_ELEMS + i]
                ctx.enqueue_copy(big_view, page)
                ctx.enqueue_copy(small_view, page)
                # The page's last use is an async copy; keep it alive.
                _ = page^
            ctx.synchronize()

            # The pointer-mode run over the small pool.
            comptime ptr_kernel = _compress_kernel
            var ptr_compiled = ctx.compile_function[ptr_kernel]()
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=_CORES),
                ptr_compiled,
                out_small_d.unsafe_ptr().as_unsafe_any_origin(),
                rows_d.unsafe_ptr().as_unsafe_any_origin(),
                gamma_d.unsafe_ptr().as_unsafe_any_origin(),
                freqs_d.unsafe_ptr().as_unsafe_any_origin(),
                counts_d.unsafe_ptr().as_unsafe_any_origin(),
                clen_d.unsafe_ptr().as_unsafe_any_origin(),
                small_d.unsafe_ptr().as_unsafe_any_origin(),
                lut_small_d.unsafe_ptr().as_unsafe_any_origin(),
                1,
                _MAX_BLOCKS,
                _MAX_BLOCKS,
                PAGE_SIZE,
                _PAGES_PER_SEQ,
                NUM_LAYERS,
                LAYER_IDX,
                EPS,
                rope_base_d.unsafe_ptr().as_unsafe_any_origin(),
                lut_small_d.unsafe_ptr()
                .unsafe_bitcast[Float16]()
                .as_unsafe_any_origin(),
            )

            # The deferred run over the big pool, whose live pages sit past the
            # 3.5 GiB window a pointer-mode launch could never map.
            comptime def_kernel = _compress_deferred_kernel
            var def_compiled = ctx.compile_function[def_kernel]()
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=_CORES),
                def_compiled,
                out_big_d.unsafe_ptr().as_unsafe_any_origin(),
                rows_d.unsafe_ptr().as_unsafe_any_origin(),
                gamma_d.unsafe_ptr().as_unsafe_any_origin(),
                freqs_d.unsafe_ptr().as_unsafe_any_origin(),
                counts_d.unsafe_ptr().as_unsafe_any_origin(),
                clen_d.unsafe_ptr().as_unsafe_any_origin(),
                DeferredBuffer[DTYPE](
                    unsafe_device_ptr=big_d.unsafe_ptr().as_unsafe_any_origin(),
                    count=_KV_ELEMS,
                ),
                lut_big_d.unsafe_ptr().as_unsafe_any_origin(),
                1,
                _MAX_BLOCKS,
                _MAX_BLOCKS,
                PAGE_SIZE,
                _PAGES_PER_SEQ,
                NUM_LAYERS,
                LAYER_IDX,
                EPS,
                rope_base_d.unsafe_ptr().as_unsafe_any_origin(),
                lut_big_d.unsafe_ptr()
                .unsafe_bitcast[Float16]()
                .as_unsafe_any_origin(),
            )
            ctx.synchronize()

            var out_small_host = List(length=out_elems, fill=Scalar[DTYPE](0))
            var out_big_host = List(length=out_elems, fill=Scalar[DTYPE](0))
            ctx.enqueue_copy(out_small_host, out_small_d)
            ctx.enqueue_copy(out_big_host, out_big_d)
            ctx.synchronize()

            var mismatches = 0
            var nonzero = 0
            for row in range(_OUT_ROWS):
                for d in range(HEAD_DIM):
                    var i = (_FIRST_BLOCK + row) * HEAD_DIM + d
                    if out_small_host[i].to_bits() != out_big_host[i].to_bits():
                        mismatches += 1
                    if out_small_host[i] != Scalar[DTYPE](0):
                        nonzero += 1
            # Both runs must have written real pooled keys: two all-zero outputs
            # would compare equal without the kernel having done any work.
            var wrote = nonzero > 0
            print(
                "    pool: ",
                _KV_ELEMS * 2 // (1024 * 1024),
                " MiB; window rows=",
                _OUT_ROWS,
                "; nonzero elements=",
                nonzero,
                "; bit_mismatches=",
                mismatches,
                " PASS" if mismatches == 0 and wrote else " FAIL",
            )
            # These lists' last use is an async copy; keep them alive past the
            # sync.
            _ = live_host^
            _ = gamma_host^
            _ = freqs_host^
            _ = out_small_host^
            _ = out_big_host^
            if mismatches != 0 or not wrote:
                print("FAIL")
                exit(1)
        print("PASS")
