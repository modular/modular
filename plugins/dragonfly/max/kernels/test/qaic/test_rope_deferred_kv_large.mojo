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

# A deferred-KV RoPE norm split-store over a KV pool larger than one launch
# can map: about 4.3 GiB of fp16, with the live pages in the LAST blocks, past
# the first 4 GiB (element 2^31). The store runs through the production
# `rope_norm_split_store_paged_ragged_npu[deferred_kv=True]` launch and the
# deferred device function, and both match a host reference. The plain
# `rope_split_store_paged_ragged_npu[deferred_kv=True]` launch (the
# `kv_cache.rope_split_store.ragged.paged` op's kernel) runs over the same
# pool against its own reference.
#
# 4-5 GiB of live device allocations and about 9 GiB of host lists (the
# pool and its reference): like `test_fa_deferred_kv_large.mojo`, run it by
# hand on an idle device, not under `//...`.

from std.collections import List
from std.os import getenv

from max.gpu.host import DeviceContext
from std.math import ceildiv, sqrt
from std.sys import exit

from builtin_kernels.qaic.rope_split_store import (
    rope_norm_split_store_paged_ragged_device,
    rope_norm_split_store_paged_ragged_npu,
    rope_split_store_paged_ragged_npu,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES
from qaic_max import NPUExecutionConfiguration
from qaic_max.mapping import DeferredBuffer
from qaic_max.target import hvx_mask
from qaic_max.target import NPU_ALL_THREADS


comptime DTYPE = DType.float16
comptime EPS = Float32(1e-6)

# The pass bound against the scalar host reference: the kernel fuses its
# RoPE multiply-adds and estimates rsqrt, so a few fp16 ulps of the ~1.5-wide
# outputs is the expected worst case, not bit equality.
comptime _TOL = Float32(0.01)

# One block: 2 planes * 2 layers * 128 tokens * 1 KV head * 256 head dim
# fp16 = 131072 elements (256 KiB), so 17408 blocks are 2^31 * 1.065
# elements (4.27 GiB) and the last blocks start past the first 2^31
# elements, where a 32-bit element offset cannot name a block start.
comptime _NUM_LAYERS = 2
comptime _LAYER_IDX = 1
comptime _PAGE_SIZE = 128
comptime _HKV = 1
comptime _D = 256
comptime _NUM_Q_HEADS = 8
comptime _BLOCK_ELEMS = 2 * _NUM_LAYERS * _PAGE_SIZE * _HKV * _D
comptime _NUM_BLOCKS = 17408
comptime _KV_ELEMS = _NUM_BLOCKS * _BLOCK_ELEMS

comptime _Q_DIM = _NUM_Q_HEADS * _D
comptime _KV_ROW = _HKV * _D
comptime _COMBINED = _Q_DIM + 2 * _KV_ROW
comptime _Q_LEN = 37
comptime _BATCH = 1
comptime _PRIOR = 1920
comptime _PAGES_PER_SEQ = ceildiv(_PRIOR + _Q_LEN, _PAGE_SIZE)
comptime _LUT_ELEMS = _BATCH * _PAGES_PER_SEQ
comptime _Q_ELEMS = _Q_LEN * _Q_DIM


def _norm_rope_store(
    qkv: List[Scalar[DTYPE]],
    freqs: List[Scalar[DTYPE]],
    mut dst: List[Scalar[DTYPE]],
    dst_off: Int,
    src_off: Int,
    freq_row: Int,
    gamma: List[Scalar[DTYPE]],
):
    """The reference for one head: RMS-norm with `gamma`, RoPE, store.

    RoPE is HF `rotate_half` (the launch's `interleaved=False`): the pair
    `(p, p + D/2)` takes its cos/sin from `freqs[freq_row + 2p]` and
    `freqs[freq_row + 2p + 1]`.
    """
    var sq = Float32(0)
    for i in range(_D):
        sq += Float32(qkv[src_off + i]) * Float32(qkv[src_off + i])
    var inv = Float32(1) / sqrt(sq / Float32(_D) + EPS)
    var half = _D // 2
    for p in range(half):
        var c = Float32(freqs[freq_row + 2 * p])
        var s = Float32(freqs[freq_row + 2 * p + 1])
        var x0 = Float32(qkv[src_off + p]) * inv * Float32(gamma[p])
        var x1 = (
            Float32(qkv[src_off + p + half]) * inv * Float32(gamma[p + half])
        )
        dst[dst_off + p] = Scalar[DTYPE](x0 * c - x1 * s)
        dst[dst_off + p + half] = Scalar[DTYPE](x0 * s + x1 * c)


def _norm_store(
    qkv: List[Scalar[DTYPE]],
    mut dst: List[Scalar[DTYPE]],
    dst_off: Int,
    src_off: Int,
    gamma: List[Scalar[DTYPE]],
):
    """The reference for V: bare norm, store."""
    var sq = Float32(0)
    for i in range(_D):
        sq += Float32(qkv[src_off + i]) * Float32(qkv[src_off + i])
    var inv = Float32(1) / sqrt(sq / Float32(_D) + EPS)
    for i in range(_D):
        dst[dst_off + i] = Scalar[DTYPE](
            Float32(qkv[src_off + i]) * inv * Float32(gamma[i])
        )


def _store_reference(
    qkv: List[Scalar[DTYPE]],
    freqs: List[Scalar[DTYPE]],
    mut q_out: List[Scalar[DTYPE]],
    mut kv_ref: List[Scalar[DTYPE]],
    lut: List[UInt32],
):
    """The host reference: every (token, head) item of the launch."""
    var gamma = List(length=_D, fill=Scalar[DTYPE](1.0))
    for token in range(_Q_LEN):
        var pos = _PRIOR + token
        var freq_row = pos * _D
        for head in range(_NUM_Q_HEADS):
            _norm_rope_store(
                qkv,
                freqs,
                q_out,
                token * _Q_DIM + head * _D,
                token * _COMBINED + head * _D,
                freq_row,
                gamma,
            )
        for kv_head in range(_HKV):
            var lut_block, tok_in_block = divmod(pos, _PAGE_SIZE)
            var block_idx = Int(lut[lut_block])
            var row_off = (
                block_idx * 2 * _NUM_LAYERS * _PAGE_SIZE * _KV_ROW
                + tok_in_block * _KV_ROW
                + kv_head * _D
            )
            var k_off = _LAYER_IDX * _PAGE_SIZE * _KV_ROW + row_off
            var v_off = (
                _NUM_LAYERS * _PAGE_SIZE * _KV_ROW
                + _LAYER_IDX * _PAGE_SIZE * _KV_ROW
                + row_off
            )
            _norm_rope_store(
                qkv,
                freqs,
                kv_ref,
                k_off,
                token * _COMBINED + _Q_DIM + kv_head * _D,
                freq_row,
                gamma,
            )
            _norm_store(
                qkv,
                kv_ref,
                v_off,
                token * _COMBINED + _Q_DIM + _KV_ROW + kv_head * _D,
                gamma,
            )


def _rope_head(
    qkv: List[Scalar[DTYPE]],
    freqs: List[Scalar[DTYPE]],
    mut dst: List[Scalar[DTYPE]],
    dst_off: Int,
    src_off: Int,
    freq_row: Int,
):
    """The plain op's reference for one head: RoPE (`rotate_half`), store."""
    var half = _D // 2
    for p in range(half):
        var c = Float32(freqs[freq_row + 2 * p])
        var s = Float32(freqs[freq_row + 2 * p + 1])
        var x0 = Float32(qkv[src_off + p])
        var x1 = Float32(qkv[src_off + p + half])
        dst[dst_off + p] = Scalar[DTYPE](x0 * c - x1 * s)
        dst[dst_off + p + half] = Scalar[DTYPE](x0 * s + x1 * c)


def _plain_store_reference(
    qkv: List[Scalar[DTYPE]],
    freqs: List[Scalar[DTYPE]],
    mut q_out: List[Scalar[DTYPE]],
    mut kv_ref: List[Scalar[DTYPE]],
    lut: List[UInt32],
):
    """The host reference for the plain op: every (token, head) item."""
    for token in range(_Q_LEN):
        var pos = _PRIOR + token
        var freq_row = pos * _D
        for head in range(_NUM_Q_HEADS):
            _rope_head(
                qkv,
                freqs,
                q_out,
                token * _Q_DIM + head * _D,
                token * _COMBINED + head * _D,
                freq_row,
            )
        for kv_head in range(_HKV):
            var lut_block, tok_in_block = divmod(pos, _PAGE_SIZE)
            var block_idx = Int(lut[lut_block])
            var row_off = (
                block_idx * 2 * _NUM_LAYERS * _PAGE_SIZE * _KV_ROW
                + tok_in_block * _KV_ROW
                + kv_head * _D
            )
            var k_off = _LAYER_IDX * _PAGE_SIZE * _KV_ROW + row_off
            var v_off = (
                _NUM_LAYERS * _PAGE_SIZE * _KV_ROW
                + _LAYER_IDX * _PAGE_SIZE * _KV_ROW
                + row_off
            )
            _rope_head(
                qkv,
                freqs,
                kv_ref,
                k_off,
                token * _COMBINED + _Q_DIM + kv_head * _D,
                freq_row,
            )
            for i in range(_D):
                kv_ref[v_off + i] = qkv[
                    token * _COMBINED + _Q_DIM + _KV_ROW + kv_head * _D + i
                ]


def _max_abs_err(
    got: List[Scalar[DTYPE]], want: List[Scalar[DTYPE]], n: Int
) -> Float32:
    """The largest absolute difference of two fp16 lists, as fp32."""
    var worst = Float32(0)
    for i in range(n):
        var d = abs(Float32(got[i]) - Float32(want[i]))
        if d > worst:
            worst = d
    return worst


def main() raises:
    if getenv("RUN_LARGE_STORE", "0") != "1":
        print("set RUN_LARGE_STORE=1 to run the 4.3 GiB pool test")
        return
    print("== test_rope_deferred_kv_large: 4.3 GiB pool, last blocks ==")
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        var qkv_h = List(length=_Q_LEN * _COMBINED, fill=Scalar[DTYPE](0))
        var freqs_h = List(length=(_PRIOR + _Q_LEN) * _D, fill=Scalar[DTYPE](0))
        var q_out_h = List(length=_Q_ELEMS, fill=Scalar[DTYPE](0))
        var kv_h = List(length=_KV_ELEMS, fill=Scalar[DTYPE](0))
        var lut_h = List(length=_LUT_ELEMS, fill=UInt32(0))
        var roff_h = List(length=_BATCH + 1, fill=UInt32(0))
        var clen_h = List(length=_BATCH, fill=UInt32(_PRIOR))

        var seed = UInt32(0x5EED0001)
        for i in range(len(qkv_h)):
            seed = seed * UInt32(1103515245) + UInt32(12345)
            qkv_h[i] = Scalar[DTYPE]((Float32(seed >> 16) / 65536.0) - 0.5)
        for i in range(len(freqs_h)):
            freqs_h[i] = Scalar[DTYPE](Float32(i % 1000) / 1000.0)
        # The table names the LAST blocks, past the first 4 GiB.
        for p in range(_PAGES_PER_SEQ):
            lut_h[p] = UInt32(_NUM_BLOCKS - _PAGES_PER_SEQ + p)
        roff_h[_BATCH] = UInt32(_Q_LEN)

        var q_ref = List(length=_Q_ELEMS, fill=Scalar[DTYPE](0))
        var kv_ref = List(length=_KV_ELEMS, fill=Scalar[DTYPE](0))
        _store_reference(qkv_h, freqs_h, q_ref, kv_ref, lut_h)

        var qkv_d = ctx.enqueue_create_buffer[DTYPE](len(qkv_h))
        var freqs_d = ctx.enqueue_create_buffer[DTYPE](len(freqs_h))
        var q_out_d = ctx.enqueue_create_buffer[DTYPE](_Q_ELEMS)
        var kv_d = ctx.enqueue_create_buffer[DTYPE](_KV_ELEMS)
        var lut_d = ctx.enqueue_create_buffer[DType.uint32](_LUT_ELEMS)
        var roff_d = ctx.enqueue_create_buffer[DType.uint32](_BATCH + 1)
        var clen_d = ctx.enqueue_create_buffer[DType.uint32](_BATCH)
        ctx.enqueue_copy(qkv_d, qkv_h.unsafe_ptr())
        ctx.enqueue_copy(freqs_d, freqs_h.unsafe_ptr())
        ctx.enqueue_copy(lut_d, lut_h.unsafe_ptr())
        ctx.enqueue_copy(roff_d, roff_h.unsafe_ptr())
        ctx.enqueue_copy(clen_d, clen_h.unsafe_ptr())
        ctx.synchronize()

        # The norm weights and the int8 stand-ins live on the device: a
        # launch resolves every buffer argument, even one the fp16 path
        # never reads, and a host pointer is not a live allocation.
        var gamma_h = List(length=_D, fill=Scalar[DTYPE](1.0))
        var k_gamma_h = List(length=_D, fill=Scalar[DTYPE](1.0))
        var scales_h = List(length=_D, fill=Scalar[DTYPE](1.0))
        var perhead_h = List(length=_D, fill=Scalar[DTYPE](1.0))
        var gamma_d = ctx.enqueue_create_buffer[DTYPE](_D)
        var k_gamma_d = ctx.enqueue_create_buffer[DTYPE](_D)
        var scales_d = ctx.enqueue_create_buffer[DTYPE](_D)
        var perhead_d = ctx.enqueue_create_buffer[DTYPE](_D)
        ctx.enqueue_copy(gamma_d, gamma_h.unsafe_ptr())
        ctx.enqueue_copy(k_gamma_d, k_gamma_h.unsafe_ptr())
        ctx.enqueue_copy(scales_d, scales_h.unsafe_ptr())
        ctx.enqueue_copy(perhead_d, perhead_h.unsafe_ptr())
        ctx.synchronize()

        # The production launch, deferred: the pool reaches the kernel as
        # a `DeferredBuffer` the launch maps none of.
        ctx.enqueue_copy(q_out_d, q_out_h.unsafe_ptr())
        ctx.enqueue_copy(kv_d, kv_h.unsafe_ptr())
        rope_norm_split_store_paged_ragged_npu[
            interleaved=False, k_eq_v=False, deferred_kv=True
        ](
            qkv_d.unsafe_ptr().as_unsafe_any_origin(),
            freqs_d.unsafe_ptr().as_unsafe_any_origin(),
            q_out_d.unsafe_ptr().as_unsafe_any_origin(),
            roff_d.unsafe_ptr().as_unsafe_any_origin(),
            clen_d.unsafe_ptr().as_unsafe_any_origin(),
            DeferredBuffer[DTYPE](
                unsafe_device_ptr=kv_d.unsafe_ptr().as_unsafe_any_origin(),
                count=_KV_ELEMS,
            ),
            lut_d.unsafe_ptr().as_unsafe_any_origin(),
            gamma_d.unsafe_ptr().as_unsafe_any_origin(),
            k_gamma_d.unsafe_ptr().as_unsafe_any_origin(),
            # The int8 scale operands: never read on the fp16 path.
            scales_d.unsafe_ptr().as_unsafe_any_origin(),
            lut_d.unsafe_ptr().as_unsafe_any_origin(),
            perhead_d.unsafe_ptr().as_unsafe_any_origin(),
            _Q_LEN,
            _BATCH,
            _Q_DIM,
            _COMBINED,
            _D,
            _HKV,
            _NUM_LAYERS,
            _PAGE_SIZE,
            _PAGES_PER_SEQ,
            _LAYER_IDX,
            EPS,
            ctx,
        )
        ctx.synchronize()
        ctx.enqueue_copy(q_out_h, q_out_d)
        ctx.enqueue_copy(kv_h, kv_d)
        ctx.synchronize()
        # The kernel fuses its RoPE math and estimates rsqrt, so the check
        # is a tolerance against the scalar host reference, as the FA large
        # test's is.
        var q_err = _max_abs_err(q_out_h, q_ref, _Q_ELEMS)
        var kv_err = _max_abs_err(kv_h, kv_ref, _KV_ELEMS)
        print("    production deferred: q_out max_abs_err=", q_err)
        print("    production deferred: kv max_abs_err=", kv_err)
        all_ok = all_ok and q_err < _TOL and kv_err < _TOL

        # The deferred device function: the same items, one launch, no
        # closure.
        q_out_d.enqueue_fill(Scalar[DTYPE](0))
        kv_d.enqueue_fill(Scalar[DTYPE](0))
        comptime kernel = rope_norm_split_store_paged_ragged_device[
            dtype=DTYPE,
            freq_dtype=DTYPE,
            num_cores=DRAGONFLY_NUM_CORES,
            interleaved=False,
            k_eq_v=False,
        ]
        var compiled = ctx.compile_function[kernel]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(
                num_cores=DRAGONFLY_NUM_CORES,
                core_thread_mask=UInt32(hvx_mask()),
            ),
            compiled,
            qkv_d.unsafe_ptr().as_unsafe_any_origin(),
            freqs_d.unsafe_ptr().as_unsafe_any_origin(),
            q_out_d.unsafe_ptr().as_unsafe_any_origin(),
            roff_d.unsafe_ptr().as_unsafe_any_origin(),
            clen_d.unsafe_ptr().as_unsafe_any_origin(),
            DeferredBuffer[DTYPE](
                unsafe_device_ptr=kv_d.unsafe_ptr().as_unsafe_any_origin(),
                count=_KV_ELEMS,
            ),
            lut_d.unsafe_ptr().as_unsafe_any_origin(),
            gamma_d.unsafe_ptr().as_unsafe_any_origin(),
            k_gamma_d.unsafe_ptr().as_unsafe_any_origin(),
            _Q_LEN,
            _BATCH,
            _Q_DIM,
            _COMBINED,
            _D,
            _HKV,
            _NUM_LAYERS,
            _PAGE_SIZE,
            _PAGES_PER_SEQ,
            _LAYER_IDX,
            EPS,
        )
        ctx.synchronize()
        ctx.enqueue_copy(q_out_h, q_out_d)
        ctx.enqueue_copy(kv_h, kv_d)
        ctx.synchronize()
        q_err = _max_abs_err(q_out_h, q_ref, _Q_ELEMS)
        kv_err = _max_abs_err(kv_h, kv_ref, _KV_ELEMS)
        print("    device function: q_out max_abs_err=", q_err)
        print("    device function: kv max_abs_err=", kv_err)
        all_ok = all_ok and q_err < _TOL and kv_err < _TOL

        # The plain op (`kv_cache.rope_split_store.ragged.paged`), deferred
        # over the same pool: no norms, so its own host reference, written
        # into the zeroed norm references to keep host memory to one pool copy.
        for i in range(_Q_ELEMS):
            q_ref[i] = 0
        for i in range(_KV_ELEMS):
            kv_ref[i] = 0
        _plain_store_reference(qkv_h, freqs_h, q_ref, kv_ref, lut_h)
        ctx.enqueue_copy(q_out_d, q_out_h.unsafe_ptr())
        ctx.enqueue_copy(kv_d, kv_h.unsafe_ptr())
        rope_split_store_paged_ragged_npu[interleaved=False, deferred_kv=True](
            qkv_d.unsafe_ptr().as_unsafe_any_origin(),
            freqs_d.unsafe_ptr().as_unsafe_any_origin(),
            q_out_d.unsafe_ptr().as_unsafe_any_origin(),
            roff_d.unsafe_ptr().as_unsafe_any_origin(),
            clen_d.unsafe_ptr().as_unsafe_any_origin(),
            DeferredBuffer[DTYPE](
                unsafe_device_ptr=kv_d.unsafe_ptr().as_unsafe_any_origin(),
                count=_KV_ELEMS,
            ),
            lut_d.unsafe_ptr().as_unsafe_any_origin(),
            _Q_LEN,
            _BATCH,
            _Q_DIM,
            _COMBINED,
            _D,
            _HKV,
            _NUM_LAYERS,
            _PAGE_SIZE,
            _PAGES_PER_SEQ,
            _LAYER_IDX,
            ctx,
        )
        ctx.synchronize()
        ctx.enqueue_copy(q_out_h, q_out_d)
        ctx.enqueue_copy(kv_h, kv_d)
        ctx.synchronize()
        q_err = _max_abs_err(q_out_h, q_ref, _Q_ELEMS)
        kv_err = _max_abs_err(kv_h, kv_ref, _KV_ELEMS)
        print("    plain op deferred: q_out max_abs_err=", q_err)
        print("    plain op deferred: kv max_abs_err=", kv_err)
        all_ok = all_ok and q_err < _TOL and kv_err < _TOL

        # The host lists' last use is an async copy; keep them alive past the
        # sync.
        _ = qkv_h^
        _ = freqs_h^
        _ = q_out_h^
        _ = kv_h^
        _ = lut_h^
        _ = roff_h^
        _ = clen_h^
        _ = q_ref^
        _ = gamma_h^
        _ = k_gamma_h^
        _ = scales_h^
        _ = perhead_h^
        _ = kv_ref^

    if not all_ok:
        print("FAIL")
        exit(1)
    print("PASS")
