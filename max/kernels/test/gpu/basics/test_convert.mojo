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

from max.gpu.host import DeviceContext
from std.testing import *


def convert_kernel[
    src_type: DType, dst_type: DType, size: Int, dst_origin: MutOrigin
](dst_ptr: MutPointer[Scalar[dst_type], dst_origin]):
    for i in range(0, size, 2):
        var src_vec = SIMD[src_type, 2](
            Scalar[src_type](i), Scalar[src_type](i + 1)
        )
        var dst_vec = src_vec.cast[dst_type]()
        dst_ptr.unsafe_store(i, dst_vec)


def test_convert[src_type: DType, dst_type: DType](ctx: DeviceContext) raises:
    """Test the conversion ptx instruction.

    We can't verify this just by compilation. The instruction converts two values
     and swaps their reorder, which should be verified by checking runtime results.
    """

    comptime size = 4
    var device_buf = ctx.enqueue_create_buffer[dst_type](size)
    device_buf.enqueue_fill(0)

    comptime kernel = convert_kernel[
        src_type, dst_type, size, origin_of(device_buf)
    ]
    ctx.enqueue_function[kernel](device_buf, grid_dim=(1), block_dim=(1))
    with device_buf.map_to_host() as host_buf:
        for i in range(size):
            assert_equal(host_buf[i], Scalar[dst_type](i))


def main() raises:
    with DeviceContext() as ctx:
        # Only support 2xFP32 -> 2xBF16 conversion via ptx.
        test_convert[.float32, .bfloat16](ctx)
