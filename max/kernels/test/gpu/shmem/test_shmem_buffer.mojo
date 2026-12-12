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
# RUN: %mojo %s
from std.math import iota

from shmem import SHMEMContext, shmem_launch
from std.memory import alloc
from std.testing import assert_equal, assert_raises


def test_buffer_copy(ctx: SHMEMContext) raises:
    comptime length = 1024

    var host_buffer = List(length=length, fill=Float32(0))
    var host_buffer_2 = List(length=length, fill=Float32(0))
    var shmem_buffer = ctx.enqueue_create_buffer[.float32](length)

    iota(host_buffer)

    shmem_buffer.enqueue_copy_from(host_buffer.unsafe_ptr())
    shmem_buffer.enqueue_copy_to(host_buffer_2.unsafe_ptr())

    ctx.synchronize()

    for i in range(length):
        assert_equal(host_buffer[i], host_buffer_2[i])


def test_host_buffer_copy(ctx: SHMEMContext) raises:
    comptime length = 1024

    var dev_ctx = ctx.get_device_context()
    var host_buffer = dev_ctx.enqueue_create_host_buffer[.float32](length)
    var host_buffer_2 = dev_ctx.enqueue_create_host_buffer[.float32](length)
    var shmem_buffer = ctx.enqueue_create_buffer[.float32](length)
    dev_ctx.synchronize()

    iota(host_buffer.unsafe_ptr(), length)

    shmem_buffer.enqueue_copy_from(host_buffer)
    shmem_buffer.enqueue_copy_to(host_buffer_2)

    ctx.synchronize()

    for i in range(length):
        assert_equal(host_buffer[i], host_buffer_2[i])


def test_host_buffer_copy_size_mismatch(ctx: SHMEMContext) raises:
    comptime length = 1024

    var dev_ctx = ctx.get_device_context()
    var small = dev_ctx.enqueue_create_host_buffer[.float32](length // 2)
    var large = dev_ctx.enqueue_create_host_buffer[.float32](length * 2)
    var shmem_buffer = ctx.enqueue_create_buffer[.float32](length)
    dev_ctx.synchronize()

    with assert_raises():
        shmem_buffer.enqueue_copy_from(small)
    with assert_raises():
        shmem_buffer.enqueue_copy_to(large)


def run_tests(ctx: SHMEMContext) raises:
    test_buffer_copy(ctx)
    test_host_buffer_copy(ctx)
    test_host_buffer_copy_size_mismatch(ctx)


def main() raises:
    shmem_launch[run_tests]()
