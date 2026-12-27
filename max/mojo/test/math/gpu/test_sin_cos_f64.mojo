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
#
# This file tests that `sin` and `cos` on float64 compile cleanly for NVIDIA
# GPU using the native stdlib implementation instead of `llvm.sin`/`llvm.cos`.
#
# ===----------------------------------------------------------------------=== #
# RUN: %bare-mojo %s 2>&1 | FileCheck %s

from std.compile import compile_info
from std.math.math import sin, cos
from max.gpu.host.info import H100


def sin_func(x: Float64) raises -> Float64:
    return sin(x)


def cos_func(x: Float64) raises -> Float64:
    return cos(x)


def main() raises:
    print(
        compile_info[
            sin_func,
            emission_kind=.llvm,
            target=H100,
        ]()
    )
    print(
        compile_info[
            cos_func,
            emission_kind=.llvm,
            target=H100,
        ]()
    )


# CHECK: define
# CHECK-NOT: call {{.*}}@llvm.sin
# CHECK-NOT: call {{.*}}@llvm.cos
