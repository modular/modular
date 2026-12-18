# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Tests the async LDS DMA intrinsics with `async_mark` and `wait_async_mark`."""

from max.gpu import WARP_SIZE, lane_id
from max.gpu.host import DeviceContext, get_gpu_target
from max.gpu.host.compile import _compile_code
from max.gpu.intrinsics import AMDBufferResourceAsync, global_load_to_lds_async
from max.gpu.sync import async_mark, wait_async_mark
from std.memory import unsafe_stack_allocation
from std.testing import assert_equal, assert_true

comptime WIDTH = 4  # 16 bytes per lane: the gfx950 dwordx4 DMA.
comptime CHUNK = WARP_SIZE * WIDTH


def _copy_two_groups[
    use_global: Bool
](
    src: MutPointer[Float32, MutUnsafeUntrackedOrigin],
    dst: MutPointer[Float32, MutUnsafeUntrackedOrigin],
):
    """Copies two chunks through LDS as two async groups, reading the first
    while the second is still in flight."""
    var smem = unsafe_stack_allocation[
        2 * CHUNK, Float32, alignment=16, address_space=.shared
    ]()
    var lane = Int(lane_id())
    comptime for g in range(2):
        var off = g * CHUNK + lane * WIDTH
        comptime if use_global:
            global_load_to_lds_async[width=WIDTH](
                src.unsafe_address_space_cast[.global]().unsafe_offset(off),
                smem.unsafe_offset(g * CHUNK),
            )
        else:
            AMDBufferResourceAsync(src).load_to_lds[width=WIDTH](
                Int32(off), smem.unsafe_offset(g * CHUNK)
            )
        async_mark()
    comptime for g in range(2):
        wait_async_mark[1 - g]()
        comptime for j in range(WIDTH):
            var i = g * CHUNK + lane * WIDTH + j
            dst.unsafe_offset(i)[] = smem.unsafe_offset(i)[]


def _check[use_global: Bool](ctx: DeviceContext) raises:
    var asm = _compile_code[
        _copy_two_groups[use_global], target=get_gpu_target["gfx950"]()
    ]().asm
    # Waiting on the first group leaves the second group's DMA in flight.
    assert_true("vmcnt(1)" in asm, "first wait drained the second group")
    # Only the DMAs write LDS. A `ds_write` means the descriptor took a stack
    # round trip that LLVM promoted to per-thread LDS stores.
    assert_true("ds_write" not in asm, "unexpected LDS store")

    comptime count = 2 * CHUNK
    var host = ctx.enqueue_create_host_buffer[.float32](count)
    for i in range(count):
        host[i] = Float32(i)
    var dev_src = ctx.enqueue_create_buffer[.float32](count)
    var dev_dst = ctx.enqueue_create_buffer[.float32](count)
    ctx.enqueue_copy(dev_src, host)
    dev_dst.enqueue_fill(-1)
    ctx.enqueue_function[_copy_two_groups[use_global]](
        dev_src, dev_dst, grid_dim=1, block_dim=WARP_SIZE
    )
    ctx.enqueue_copy(host, dev_dst)
    ctx.synchronize()
    for i in range(count):
        assert_equal(host[i], Float32(i))


def main() raises:
    with DeviceContext() as ctx:
        _check[False](ctx)
        _check[True](ctx)
