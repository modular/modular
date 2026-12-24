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
"""Test passing structs by value to a typed `enqueue_function` kernel.

`Affine` has an `Int` field (8 bytes on host, 4 on device) ahead of the
others; `InOut` nests device `Pointer`s, which need their own FAM slots.
"""

from std.testing import TestSuite, assert_equal

from max.gpu.host import Dim

from qaic_max import DeviceContext  # extend DeviceContext

from qaic_max.host.qaic import _enqueue_function_non_device_passable

comptime N: Int = 16


@fieldwise_init
struct Affine(TrivialRegisterPassable):
    var count: Int
    var bias: UInt32
    var scale: Float32


@fieldwise_init
struct InOut(TrivialRegisterPassable):
    var input: Pointer[Float32, MutUnsafeUntrackedOrigin]
    var output: Pointer[Float32, MutUnsafeUntrackedOrigin]


def affine_kernel(io: InOut, params: Affine):
    var bias = Float32(params.bias)
    for i in range(params.count):
        var x = io.input.unsafe_offset(i)[]
        io.output.unsafe_offset(i)[] = x * params.scale + bias


def test_struct_args() raises:
    var ctx = DeviceContext.qaic()
    var input_dev = ctx.enqueue_create_buffer[.float32](N)
    var output_dev = ctx.enqueue_create_buffer[.float32](N)
    var host = List(
        length=N, fill_with=lambda (i: Int) -> Float32: Float32(i + 1)
    )
    ctx.enqueue_copy(input_dev, host)

    var kernel = ctx.compile_function[affine_kernel]()
    _enqueue_function_non_device_passable(
        ctx,
        kernel,
        InOut(
            input_dev.unsafe_ptr().unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ](),
            output_dev.unsafe_ptr().unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ](),
        ),
        Affine(N, 7, 2.5),
        grid_dim=Dim(1),
        block_dim=Dim(1),
    )
    ctx.enqueue_copy(host, output_dev)
    ctx.synchronize()
    _ = input_dev
    for i in range(N):
        assert_equal(host[i], Float32(i + 1) * 2.5 + 7.0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
