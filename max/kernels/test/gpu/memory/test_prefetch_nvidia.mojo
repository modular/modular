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

# `test_prefetch.mojo` checks which instruction each address space lowers to.
# This runs them on the GPU, so `ptxas` and the hardware accept every form.

from std.sys import prefetch
from std.testing import assert_equal

from max.gpu.host import DeviceContext

comptime _N = 4


def _kernel[
    data_origin: MutOrigin, output_origin: MutOrigin
](
    data: MutPointer[Float32, data_origin],
    output: MutPointer[Float32, output_origin],
):
    @__address_space(.shared)
    var shared_storage = Array[Float32, _N](uninitialized=True)
    var shared = shared_storage.unsafe_ptr()
    @__address_space(.local)
    var local_storage = Array[Float32, _N](uninitialized=True)
    var local = local_storage.unsafe_ptr()
    for i in range(_N):
        shared.unsafe_offset(i)[] = data.unsafe_offset(i)[]
        local.unsafe_offset(i)[] = data.unsafe_offset(i)[] * 2

    prefetch(data)
    prefetch(data.unsafe_address_space_cast[.global]())
    prefetch(shared)
    prefetch(local)

    for i in range(_N):
        output.unsafe_offset(i)[] = (
            shared.unsafe_offset(i)[] + local.unsafe_offset(i)[]
        )


def main() raises:
    with DeviceContext() as ctx:
        var data = ctx.enqueue_create_buffer[DType.float32](_N)
        with data.map_to_host() as host:
            for i in range(_N):
                host[i] = Float32(i + 1)
        var output = ctx.enqueue_create_buffer[DType.float32](_N)
        ctx.enqueue_function[_kernel[origin_of(data), origin_of(output)]](
            data, output, grid_dim=1, block_dim=1
        )
        with output.map_to_host() as host:
            for i in range(_N):
                assert_equal(host[i], Float32(3 * (i + 1)))
