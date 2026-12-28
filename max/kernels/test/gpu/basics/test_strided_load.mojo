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

from std.sys.intrinsics import strided_load

from max.gpu.host.compile import _compile_code
from std.testing import assert_true


def strided_load_kernel[
    *,
    dtype: DType = .uint32,
    width: SIMDLength = 1,
    output_origin: MutOrigin,
    ptr_origin: ImmOrigin,
](
    output: MutPointer[SIMD[dtype, width], output_origin],
    ptr: ImmPointer[Scalar[dtype], ptr_origin, address_space=.generic],
    stride: Int,
):
    output[] = strided_load[width](ptr, stride)


def test_strided_load() raises:
    assert_true(
        "@llvm.masked.gather"
        in _compile_code[
            strided_load_kernel[
                width=4,
                output_origin=MutUnsafeUntrackedOrigin,
                ptr_origin=ImmUnsafeUntrackedOrigin,
            ],
            emission_kind=.llvm,
        ]()
    )


def main() raises:
    test_strided_load()
