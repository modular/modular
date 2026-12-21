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

from std.testing import assert_true
from std.sys import CompilationTarget

from max.gpu.host.compile import _compile_code, get_gpu_target


def kernel[
    src_origin: ImmOrigin, dst_origin: MutOrigin
](src: ImmPointer[Float32, src_origin], dst: MutPointer[Float32, dst_origin],):
    var v = src.unsafe_load[width=8, alignment=32]()
    dst.unsafe_store[width=8, alignment=32](v)


def test_kernel_load_32B_width[target: CompilationTarget]() raises:
    var asm = _compile_code[
        kernel[ImmUnsafeUntrackedOrigin, MutUnsafeUntrackedOrigin],
        target=target,
    ]().asm
    assert_true(("v4.b64" in asm) or ("v8.b32" in asm))


def test_kernel_load_16B_width[target: CompilationTarget]() raises:
    var asm = _compile_code[
        kernel[ImmUnsafeUntrackedOrigin, MutUnsafeUntrackedOrigin],
        target=target,
    ]().asm
    assert_true(("v2.b64" in asm) or ("v4.b32" in asm))


def main() raises:
    test_kernel_load_16B_width[get_gpu_target["sm_80"]()]()
    test_kernel_load_16B_width[get_gpu_target["sm_90a"]()]()
    test_kernel_load_32B_width[get_gpu_target["sm_100a"]()]()
