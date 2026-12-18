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
#
# Correctness gate for `qaic.utils.memcopy`.
#
# The comparison is BITWISE, over the unsigned integer reinterpretation: fp16
# `!=` would call every NaN pair a mismatch and every signed-zero pair a match,
# neither of which is what a copy guarantees. The source pattern is built from
# raw bit patterns including NaN, both infinities and both zeros, so a float
# comparison would visibly disagree with this one.
#
# `_memcopy_scalar_kernel` is the reference arm: the scalar `unsafe_memcpy`
# body the production kernel used before it moved to DMA.
#
# Sizes cover the real all-gather preload, fewer elements than cores (idle
# cores, ragged first core), a prime (ragged final core), and a per-core slice
# past the DMA descriptor's 16-bit byte limit -- the only case that runs the
# chunking loop inside a slice more than once.
from std.math import ceildiv
from std.memory import bitcast, unsafe_memcpy
from std.sys import exit, size_of
from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.target import (
    npu_core_idx,
    npu_thread_idx,
)

from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES, memcopy


def _memcopy_scalar_kernel[
    dtype: DType, num_cores: Int
](
    src: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    dst: type_of(src),
    size: Int,
):
    """The pre-DMA production body, kept here as the comparison arm."""
    var core = Int(npu_core_idx())
    if Int(npu_thread_idx()) != 0:
        return
    var chunk = ceildiv(size, num_cores)
    var start = core * chunk
    if start >= size:
        return
    var n = min(chunk, size - start)
    unsafe_memcpy(
        dest=dst.unsafe_offset(start), src=src.unsafe_offset(start), count=n
    )


def _pattern(i: Int) -> Float16:
    """Source bytes, including the fp16 values a float comparison mishandles."""
    var bits: UInt16
    var k = i % 7
    if k == 0:
        bits = 0x0000  # +0.0
    elif k == 1:
        bits = 0x8000  # -0.0
    elif k == 2:
        bits = 0x7E00  # quiet NaN
    elif k == 3:
        bits = 0x7C00  # +inf
    elif k == 4:
        bits = 0xFC00  # -inf
    else:
        bits = UInt16((i * 2654435761) & 0xFFFF)
    return bitcast[.float16](UInt16(bits))


def run_case(size: Int) raises -> Bool:
    comptime dtype = DType.float16
    var fill = bitcast[.float16](UInt16(0xDEAD))
    var host_src = List(length=size, fill_with=_pattern)
    var host_dma = List(length=size, fill=fill)
    var host_ref = List(length=size, fill=fill)

    var bad_vs_src = 0
    var bad_vs_ref = 0

    with DeviceContext.qaic() as ctx:
        var src_dev = ctx.enqueue_create_buffer[dtype](size)
        var dma_dev = ctx.enqueue_create_buffer[dtype](size)
        var ref_dev = ctx.enqueue_create_buffer[dtype](size)
        ctx.enqueue_copy(src_dev, host_src)
        ctx.enqueue_copy(dma_dev, host_dma)
        ctx.enqueue_copy(ref_dev, host_ref)
        ctx.synchronize()

        memcopy(
            src_dev.unsafe_ptr().as_unsafe_any_origin(),
            dma_dev.unsafe_ptr().as_unsafe_any_origin(),
            size,
            ctx,
        )
        ctx.synchronize()

        comptime ref_fn = _memcopy_scalar_kernel[dtype, DRAGONFLY_NUM_CORES]
        var ref_compiled = ctx.compile_function[ref_fn]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
            ref_compiled,
            src_dev.unsafe_ptr().as_unsafe_any_origin(),
            ref_dev.unsafe_ptr().as_unsafe_any_origin(),
            size,
        )
        ctx.synchronize()

        ctx.enqueue_copy(host_dma, dma_dev)
        ctx.enqueue_copy(host_ref, ref_dev)
        ctx.synchronize()

    # Bitwise, over the unsigned integer reinterpretation -- see the header.
    for i in range(size):
        var got = bitcast[.uint16](host_dma[i])
        if got != bitcast[.uint16](host_src[i]):
            bad_vs_src += 1
        if got != bitcast[.uint16](host_ref[i]):
            bad_vs_ref += 1

    print(
        "  size=",
        size,
        " bytes=",
        size * size_of[Scalar[dtype]](),
        " mismatched_vs_source=",
        bad_vs_src,
        " mismatched_vs_scalar_reference=",
        bad_vs_ref,
    )

    return bad_vs_src == 0 and bad_vs_ref == 0


def main() raises:
    print("==== memcopy DMA bitwise identity ====")
    # 65536 fp16 is the real all-gather preload: one lm_head vocab shard.
    var t1 = run_case(65536)
    var t2 = run_case(DRAGONFLY_NUM_CORES - 1)
    var t3 = run_case(9973)
    # 40000 fp16 per core is 80000 bytes, past the descriptor's 16-bit limit,
    # so a single core's slice needs more than one submit.
    var t4 = run_case(40000 * DRAGONFLY_NUM_CORES)

    var all_ok = t1 and t2 and t3 and t4
    print("")
    print("==== summary ====")
    print("  allgather_preload_65536    : ", "PASS" if t1 else "FAIL")
    print("  fewer_elements_than_cores  : ", "PASS" if t2 else "FAIL")
    print("  ragged_prime_9973          : ", "PASS" if t3 else "FAIL")
    print("  past_16bit_descriptor_limit: ", "PASS" if t4 else "FAIL")

    if not all_ok:
        exit(1)
