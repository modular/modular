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

from max.gpu.host.compile import _compile_code
from max.gpu.host.info import A100, MI355X
from std.testing import *


def test_convert_asm() raises:
    def my_cast[
        frm: DType, to: DType, output_origin: MutOrigin
    ](output: MutPointer[Scalar[to], output_origin], x: Scalar[frm]):
        output[] = x.cast[to]()

    assert_true(
        "cvt.rn.f16.f32"
        in _compile_code[
            my_cast[.float32, .float16, MutUnsafeUntrackedOrigin],
            emission_kind=.asm,
            target=A100,
        ]()
    )

    assert_true(
        "v_cvt_f16_f32_e32"
        in _compile_code[
            my_cast[.float32, .float16, MutUnsafeUntrackedOrigin],
            emission_kind=.asm,
            target=MI355X,
        ]()
    )

    assert_true(
        "cvt.f32.f16"
        in _compile_code[
            my_cast[.float16, .float32, MutUnsafeUntrackedOrigin],
            emission_kind=.asm,
            target=A100,
        ]()
    )

    assert_true(
        "v_cvt_f32_f16_e32"
        in _compile_code[
            my_cast[.float16, .float32, MutUnsafeUntrackedOrigin],
            emission_kind=.asm,
            target=MI355X,
        ]()
    )


def main() raises:
    test_convert_asm()
