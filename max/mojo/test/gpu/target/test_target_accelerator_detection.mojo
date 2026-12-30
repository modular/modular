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

# Verifies that AMD `--target-accelerator` values (canonical archs, model
# aliases, and vendor prefixes) all resolve as AMD on the host.
#
# Compile-only checks: `main()` contains no device code, so every
# `comptime assert` is evaluated on the host and `--emit object` stops before
# linking.

# RUN: %mojo-build-no-debug-no-assert --emit object --target-accelerator gfx950        -D EXPECT=amd_default_accelerator %s -o %t
# RUN: %mojo-build-no-debug-no-assert --emit object --target-accelerator mi250x        -D EXPECT=amd %s -o %t
# RUN: %mojo-build-no-debug-no-assert --emit object --target-accelerator mi300x        -D EXPECT=amd %s -o %t
# RUN: %mojo-build-no-debug-no-assert --emit object --target-accelerator mi355x        -D EXPECT=amd %s -o %t
# RUN: %mojo-build-no-debug-no-assert --emit object --target-accelerator amdgpu:gfx950 -D EXPECT=amd %s -o %t
# RUN: %mojo-build-no-debug-no-assert --emit object --target-accelerator amd:gfx950    -D EXPECT=amd %s -o %t
# RUN: %mojo-build-no-debug-no-assert --emit object --target-accelerator amdgpu:mi300x -D EXPECT=amd %s -o %t
# RUN: %mojo-build-no-debug-no-assert --emit object --target-accelerator amd:mi355x    -D EXPECT=amd %s -o %t

from std.sys import get_defined_string

from max.gpu.host import default_accelerator
from max.gpu.host.info import TargetAccelerator

from max._plugin._overlay import TARGETS


def main() raises:
    comptime expect = get_defined_string["EXPECT"]()

    comptime if expect == "amd" or expect == "amd_default_accelerator":
        comptime assert default_accelerator().is_amd_gpu()
        comptime assert not default_accelerator().is_nvidia_gpu()
        comptime assert not default_accelerator().is_apple_gpu()
        comptime if expect == "amd_default_accelerator":
            comptime target = TargetAccelerator.DefaultAccelerator[TARGETS]
            comptime assert target.gpu_info == default_accelerator().gpu_info()
    else:
        comptime assert False, "unknown EXPECT value"
