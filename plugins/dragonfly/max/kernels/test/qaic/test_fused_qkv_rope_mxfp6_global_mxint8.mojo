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

"""Isolates the global Gemma4 MXFP6 + MXINT8 fused decode prefix."""

from max.gpu.host import DeviceContext
from std.memory import unsafe_memcpy

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.fused_attn_mxfp6 import (
    fused_qkv_rope_mxfp6_decode_kernel,
)
from builtin_kernels.qaic.mxfp6 import (
    MXFP6_NUM_BYTES_PER_CHUNK,
    MXFP6_NUM_ELEMENTS_PER_CHUNK,
    pack_mxfp6_elements,
)
from builtin_kernels.qaic.rope_split_store import mxint8_block
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES


comptime E = 5376
comptime N_HEADS = 32
comptime HEAD_DIM = 512
comptime N_KV_HEADS = 4
comptime Q_DIM = N_HEADS * HEAD_DIM
comptime COMBINED = Q_DIM + N_KV_HEADS * HEAD_DIM
comptime PAGE_SIZE = 128
comptime NUM_LAYERS = 10
comptime CACHE_LEN = 20
comptime QKV_BYTES = (COMBINED // 32) * (E // 128) * Int(
    MXFP6_NUM_BYTES_PER_CHUNK
)
comptime SCALE_BLOCKS = HEAD_DIM // mxint8_block[HEAD_DIM]()
comptime CACHE_ELEMS = 2 * NUM_LAYERS * PAGE_SIZE * N_KV_HEADS * HEAD_DIM
comptime SCALE_ELEMS = (2 * NUM_LAYERS * PAGE_SIZE * N_KV_HEADS * SCALE_BLOCKS)
comptime EPS = Float32(1.0e-6)


def _fill_nonzero_mxfp6_grid(grid: MutPointer[UInt8, _], nbytes: Int):
    comptime SCALE_BYTES = 128
    var chunk = List(length=Int(MXFP6_NUM_BYTES_PER_CHUNK), fill=UInt8(0))
    var elements = List(
        length=Int(MXFP6_NUM_ELEMENTS_PER_CHUNK),
        fill_with=lambda (idx: Int) -> UInt8: UInt8(((idx % 13) + 1) << 2),
    )
    for idx in range(SCALE_BYTES):
        chunk[idx] = UInt8(120)
    pack_mxfp6_elements[Int(MXFP6_NUM_ELEMENTS_PER_CHUNK)](
        elements.unsafe_ptr(), chunk.unsafe_ptr().unsafe_offset(SCALE_BYTES)
    )
    var offset = 0
    while offset < nbytes:
        unsafe_memcpy(
            dest=grid.unsafe_offset(offset),
            src=chunk.unsafe_ptr(),
            count=Int(MXFP6_NUM_BYTES_PER_CHUNK),
        )
        offset += Int(MXFP6_NUM_BYTES_PER_CHUNK)


def main() raises:
    var normed_host = List(length=E, fill=Float16(0.01))
    var qkv_w_host = List(length=QKV_BYTES, fill=UInt8(0))
    var freqs_host = List(length=(CACHE_LEN + 1) * HEAD_DIM, fill=Float16(0))
    var q_gamma_host = List(length=HEAD_DIM, fill=Float16(1))
    var k_gamma_host = List(length=HEAD_DIM, fill=Float16(1))
    var cache_host = List(length=CACHE_ELEMS, fill=Float16(0))
    var scales_host = List(length=SCALE_ELEMS, fill=Float16(0))
    var row_offsets_host: List[UInt32] = [UInt32(0), UInt32(1)]
    var cache_lengths_host: List[UInt32] = [UInt32(CACHE_LEN)]
    var lookup_host: List[UInt32] = [UInt32(0)]

    _fill_nonzero_mxfp6_grid(qkv_w_host.unsafe_ptr(), QKV_BYTES)

    with DeviceContext.qaic() as ctx:
        var normed = ctx.enqueue_create_buffer[.float16](E)
        var qkv_w = ctx.enqueue_create_buffer[.uint8](QKV_BYTES)
        var freqs = ctx.enqueue_create_buffer[.float16](
            (CACHE_LEN + 1) * HEAD_DIM
        )
        var q_gamma = ctx.enqueue_create_buffer[.float16](HEAD_DIM)
        var k_gamma = ctx.enqueue_create_buffer[.float16](HEAD_DIM)
        var kv_blocks = ctx.enqueue_create_buffer[.float16](CACHE_ELEMS)
        var kv_scales = ctx.enqueue_create_buffer[.float16](SCALE_ELEMS)
        var row_offsets = ctx.enqueue_create_buffer[.uint32](2)
        var cache_lengths = ctx.enqueue_create_buffer[.uint32](1)
        var lookup_table = ctx.enqueue_create_buffer[.uint32](1)
        var qkv = ctx.enqueue_create_buffer[.float16](COMBINED)
        var xq = ctx.enqueue_create_buffer[.float16](Q_DIM)

        ctx.enqueue_copy(normed, normed_host)
        ctx.enqueue_copy(qkv_w, qkv_w_host)
        ctx.enqueue_copy(freqs, freqs_host)
        ctx.enqueue_copy(q_gamma, q_gamma_host)
        ctx.enqueue_copy(k_gamma, k_gamma_host)
        ctx.enqueue_copy(kv_blocks, cache_host)
        ctx.enqueue_copy(kv_scales, scales_host)
        ctx.enqueue_copy(row_offsets, row_offsets_host)
        ctx.enqueue_copy(cache_lengths, cache_lengths_host)
        ctx.enqueue_copy(lookup_table, lookup_host)
        ctx.synchronize()

        @inline(.always)
        def run_stage[store_k: Bool, store_v: Bool](name: String) raises {imm}:
            comptime prefix = fused_qkv_rope_mxfp6_decode_kernel[
                num_cores=DRAGONFLY_NUM_CORES,
                interleaved=False,
                k_eq_v=True,
                cache_is_int8=True,
                mx_block=mxint8_block[HEAD_DIM](),
                store_k=store_k,
                store_v=store_v,
            ]
            print("START", name)
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
                ctx.compile_function[prefix](),
                normed.unsafe_ptr().as_unsafe_any_origin(),
                qkv_w.unsafe_ptr().as_unsafe_any_origin(),
                freqs.unsafe_ptr().as_unsafe_any_origin(),
                row_offsets.unsafe_ptr().as_unsafe_any_origin(),
                cache_lengths.unsafe_ptr().as_unsafe_any_origin(),
                kv_blocks.unsafe_ptr().as_unsafe_any_origin(),
                lookup_table.unsafe_ptr().as_unsafe_any_origin(),
                q_gamma.unsafe_ptr().as_unsafe_any_origin(),
                k_gamma.unsafe_ptr().as_unsafe_any_origin(),
                kv_scales.unsafe_ptr().as_unsafe_any_origin(),
                qkv.unsafe_ptr().as_unsafe_any_origin(),
                xq.unsafe_ptr().as_unsafe_any_origin(),
                E,
                Q_DIM,
                COMBINED,
                HEAD_DIM,
                N_KV_HEADS,
                1,
                NUM_LAYERS,
                PAGE_SIZE,
                1,
                0,
                EPS,
            )
            ctx.synchronize()
            print("PASS", name)

        run_stage[False, False]("q_only")
        run_stage[False, True]("v_only")
        run_stage[True, False]("k_only")
        run_stage[True, True]("k_and_v")

        _ = normed^
        _ = qkv_w^
        _ = freqs^
        _ = q_gamma^
        _ = k_gamma^
        _ = kv_blocks^
        _ = kv_scales^
        _ = row_offsets^
        _ = cache_lengths^
        _ = lookup_table^
        _ = qkv^
        _ = xq^

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = normed_host^
    _ = qkv_w_host^
    _ = freqs_host^
    _ = q_gamma_host^
    _ = k_gamma_host^
    _ = cache_host^
    _ = scales_host^
    _ = row_offsets_host^
    _ = cache_lengths_host^
    _ = lookup_host^
