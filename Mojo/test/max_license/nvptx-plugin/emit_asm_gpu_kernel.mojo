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

# RUN: mkdir -p %t
# RUN: %mojo-build --emit asm \
# RUN:   --target-triple x86_64-unknown-linux-gnu \
# RUN:   --target-accelerator nvidia:sm_90a \
# RUN:   -o %t/out.s %s
# RUN: ls %t/out_add_one_kernel_*.ptx | count 1
# RUN: ls %t/out_add_one_kernel_*.ptx | xargs -n1 FileCheck %s --input-file

from max.gpu import global_idx
from max.gpu.host import DeviceContext


@__name("add_one_kernel")
def add_one_kernel(data: Pointer[Float32, MutAnyOrigin], n: Int32):
    var idx = global_idx.x
    if idx < Int(n):
        data.unsafe_offset(idx)[] = data.unsafe_offset(idx)[] + 1


def main() raises:
    with DeviceContext() as ctx:
        comptime n = 64
        var buf = ctx.enqueue_create_buffer[.float32](n)
        ctx.enqueue_function[add_one_kernel](
            buf, Int32(n), grid_dim=1, block_dim=n
        )
        ctx.synchronize()


# CHECK: .target sm_90a
# CHECK: .visible .entry
# CHECK: add.f32
