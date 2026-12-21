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

# Unknown/unrecognized accelerator: none of the vendor predicates fire.
# "wombat42" contains none of the vendor-relevant substrings, so it also guards
# against loose-substring false positives.

# RUN: not %mojo-build-no-debug-no-assert --emit object --target-accelerator wombat42 -D EXPECT=error_has_functions %s -o %t 2>&1 | FileCheck %s --check-prefix=CHECK-INVALID-has_functions
# RUN: not %mojo-build-no-debug-no-assert --emit object --target-accelerator wombat42 -D EXPECT=error_gpu_info_from_name %s -o %t 2>&1 | FileCheck %s --check-prefix=CHECK-INVALID-GPUInfo_from_name
# RUN: not %mojo-build-no-debug-no-assert --emit object --target-accelerator wombat42 -D EXPECT=error_default_accelerator %s -o %t 2>&1 | FileCheck %s --check-prefix=CHECK-INVALID-default_accelerator

from std.sys import get_defined_string

from max.gpu.host import default_accelerator
from max.gpu.host.info import TargetAccelerator, get_gpu_target

from max._plugin._overlay import TARGETS


def main() raises:
    comptime expect = get_defined_string["EXPECT"]()

    comptime if expect == "error_has_functions":
        # CHECK-INVALID-has_functions: GPU architecture 'wombat42' is not supported.
        comptime assert not default_accelerator().is_amd_gpu()
        comptime assert not default_accelerator().is_nvidia_gpu()
        comptime assert not default_accelerator().is_apple_gpu()
    elif expect == "error_gpu_info_from_name":
        # CHECK-INVALID-GPUInfo_from_name: GPU architecture 'wombat42' is not supported.
        comptime info = get_gpu_target["wombat42"]().gpu_info()
        comptime assert info.name == "wombat42"
    elif expect == "error_default_accelerator":
        # CHECK-INVALID-default_accelerator: GPU architecture 'wombat42' is not supported.
        # CHECK-INVALID-default_accelerator: Supported GPU architectures:
        # CHECK-INVALID-default_accelerator: NVIDIA: sm_52 (Maxwell)
        # CHECK-INVALID-default_accelerator: Apple: apple-m1 (M1), apple-m1-metal4 (M1 Metal4)
        # Force resolution of `.default_accelerator` to trigger error.
        comptime assert (
            TargetAccelerator.DefaultAccelerator[TARGETS]().gpu_info.name != ""
        )
    else:
        comptime assert False, "unknown EXPECT value"
