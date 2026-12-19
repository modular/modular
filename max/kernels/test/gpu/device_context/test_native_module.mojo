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
"""`CUDA_MODULE(func)` and `HIP_MODULE(func)` return the module a compiled
function lives in."""

from max.gpu.host import CUDA_MODULE, HIP_MODULE, DeviceContext
from std.testing import assert_raises, assert_true


def _kernel_a():
    pass


def _kernel_b():
    pass


def test_cuda_module(ctx: DeviceContext) raises:
    var a = ctx.compile_function[_kernel_a]()
    var b = ctx.compile_function[_kernel_b]()
    var module_a = CUDA_MODULE(a)
    assert_true(Bool(module_a), "a loaded function has a module")
    assert_true(CUDA_MODULE(a) == module_a)
    # Each compiled function is loaded from its own image.
    assert_true(CUDA_MODULE(b) != module_a)


def test_hip_module_rejects_a_cuda_function(ctx: DeviceContext) raises:
    var a = ctx.compile_function[_kernel_a]()
    with assert_raises():
        _ = HIP_MODULE(a)


def test_hip_module(ctx: DeviceContext) raises:
    var a = ctx.compile_function[_kernel_a]()
    var b = ctx.compile_function[_kernel_b]()
    var module_a = HIP_MODULE(a)
    assert_true(Bool(module_a), "a loaded function has a module")
    assert_true(HIP_MODULE(a) == module_a)
    assert_true(HIP_MODULE(b) != module_a)


def test_cuda_module_rejects_a_hip_function(ctx: DeviceContext) raises:
    var a = ctx.compile_function[_kernel_a]()
    with assert_raises():
        _ = CUDA_MODULE(a)


def main() raises:
    with DeviceContext() as ctx:
        if ctx.api() == "cuda":
            test_cuda_module(ctx)
            test_hip_module_rejects_a_cuda_function(ctx)
        else:
            test_hip_module(ctx)
            test_cuda_module_rejects_a_hip_function(ctx)
