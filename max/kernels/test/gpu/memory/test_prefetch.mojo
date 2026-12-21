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

from std.sys.intrinsics import prefetch

from max.gpu.host import get_gpu_target
from max.gpu.host.compile import _compile_code
from std.testing import assert_false, assert_true

comptime _SM100A = get_gpu_target["sm_100a"]()


def do_prefetch[
    dtype: DType, origin: ImmOrigin, *, offset: Int = 0
](addr: ImmPointer[Scalar[dtype], origin]):
    prefetch(addr.unsafe_offset(offset))


def do_prefetch_global[
    origin: ImmOrigin
](addr: Pointer[Float32, origin, address_space=.global]):
    prefetch(addr)


def do_prefetch_constant[
    origin: ImmOrigin
](addr: Pointer[Float32, origin, address_space=.constant]):
    prefetch(addr)


def do_prefetch_stack[
    address_space: AddressSpace, origin: MutOrigin
](output: MutPointer[Float32, origin]):
    @__address_space(address_space)
    var buffer_storage = Array[Float32, 4](uninitialized=True)
    var buffer = buffer_storage.unsafe_ptr()
    buffer[0] = output[0]
    prefetch(buffer)
    output[1] = buffer[0]


def test_prefetch_nvidia_generic() raises:
    assert_true(
        "prefetch.L2 ["
        in _compile_code[
            do_prefetch[.float16, ImmUnsafeUntrackedOrigin], target=_SM100A
        ]()
    )
    assert_true(
        "prefetch.L2 ["
        in _compile_code[
            do_prefetch[.float32, ImmUnsafeUntrackedOrigin], target=_SM100A
        ]()
    )
    assert_true(
        "prefetch.L2 ["
        in _compile_code[
            do_prefetch[.int32, ImmUnsafeUntrackedOrigin], target=_SM100A
        ]()
    )
    assert_true(
        "prefetch.L2 ["
        in _compile_code[
            do_prefetch[.int64, ImmUnsafeUntrackedOrigin, offset=42],
            target=_SM100A,
        ]()
    )


def test_prefetch_nvidia_address_spaces() raises:
    assert_true(
        "prefetch.global.L2 ["
        in _compile_code[
            do_prefetch_global[ImmUnsafeUntrackedOrigin], target=_SM100A
        ]()
    )
    assert_true(
        "prefetch.local.L2 ["
        in _compile_code[
            do_prefetch_stack[.local, MutUnsafeUntrackedOrigin], target=_SM100A
        ]()
    )
    # PTX has no `prefetch` for shared or constant memory, so the hint is
    # dropped. Match `.L2 [` rather than `prefetch.`, which debug-info builds
    # also emit in the `.file` directive naming this test.
    assert_false(
        ".L2 ["
        in _compile_code[
            do_prefetch_stack[.shared, MutUnsafeUntrackedOrigin], target=_SM100A
        ]()
    )
    assert_false(
        ".L2 ["
        in _compile_code[
            do_prefetch_constant[ImmUnsafeUntrackedOrigin], target=_SM100A
        ]()
    )


def main() raises:
    test_prefetch_nvidia_generic()
    test_prefetch_nvidia_address_spaces()
