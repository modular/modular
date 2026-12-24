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

from max.gpu import global_idx
from max.gpu.host import DeviceContext
from std.testing import *


def add_constant_fn[
    output_origin: MutOrigin, input_origin: ImmOrigin
](
    output: MutPointer[Float32, output_origin],
    input: ImmPointer[Float32, input_origin],
    constant: Float32,
    len_dev: Int32,
):
    var len = Int(len_dev)
    var tid = global_idx.x
    if tid >= len:
        return
    output.unsafe_offset(tid)[] = input.unsafe_offset(tid)[] + constant


def run_add_constant(ctx: DeviceContext) raises:
    comptime length = 1024

    var in_device = ctx.enqueue_create_buffer[.float32](length)
    var out_device = ctx.enqueue_create_buffer[.float32](length)

    with in_device.map_to_host() as in_host:
        for i in range(length):
            in_host[i] = Float32(i)

    var block_dim = 32
    comptime constant = Float32(33)

    comptime kernel = add_constant_fn[
        origin_of(out_device), ImmOrigin(origin_of(in_device))
    ]
    ctx.enqueue_function[kernel](
        out_device,
        in_device,
        constant,
        Int32(length),
        grid_dim=(length // block_dim),
        block_dim=(block_dim),
    )

    with out_device.map_to_host() as out_host:
        for i in range(10):
            assert_equal(out_host[i], Float32(i) + constant)


def main() raises:
    with DeviceContext() as ctx:
        run_add_constant(ctx)
