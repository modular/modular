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

# Test compilation of barriers visible by multiple kernels.
#
# The barriers create sync point variables that are mutable global variables.
#
# When two separate kernels access the same mutable global variable, the module
# splitter will keep them in the same module instead of splitting them.
#
# This causes an issue resulting in a crash with something like:
#
#     error: compile offload result missing kernelId 1

from qaic_max import DeviceContext  # extend DeviceContext

from qaic_max.target import npu_thread_idx
from qaic_max.sync import sync_hvx_threads


@inline(.never)
def shared_helper(out_buf: Pointer[Int32, MutUnsafeAnyOrigin], bias: Int):
    var tid = UInt32(npu_thread_idx())
    sync_hvx_threads(tid)
    out_buf.unsafe_offset(0)[] = Int32(Int(tid) + bias)


def kernel_a(out_buf: Pointer[Int32, MutUnsafeAnyOrigin]):
    shared_helper(out_buf, 10)


def kernel_b(out_buf: Pointer[Int32, MutUnsafeAnyOrigin]):
    shared_helper(out_buf, 20)


def main() raises:
    with DeviceContext.qaic() as ctx:
        _ = ctx.compile_function[kernel_a]()
        _ = ctx.compile_function[kernel_b]()
    print("PASS both entry points compiled")
