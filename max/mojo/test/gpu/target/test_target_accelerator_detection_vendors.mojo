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

# Verifies that NVIDIA and Apple `--target-accelerator` values (bare archs and
# vendor prefixes) resolve to the expected vendor on the host.

# NVIDIA: bare arch and vendor prefix, must all be NVIDIA.
# RUN: %mojo-build-no-debug-no-assert --emit object --target-accelerator sm_90        -D EXPECT=nvidia %s -o %t
# RUN: %mojo-build-no-debug-no-assert --emit object --target-accelerator nvidia:sm_90 -D EXPECT=nvidia %s -o %t

# Apple: bare arch and "metal:" prefix must both be Apple.
# RUN: %mojo-build-no-debug-no-assert --emit object --target-triple arm64-apple-darwin \
# RUN:   --target-accelerator apple-m4 -D EXPECT=apple %s -o %t
# RUN: %mojo-build-no-debug-no-assert --emit object --target-triple arm64-apple-darwin \
# RUN:   --target-accelerator metal:4  -D EXPECT=apple %s -o %t
# RUN: %mojo-build-no-debug-no-assert --emit object --target-triple arm64-apple-darwin \
# RUN:   --target-accelerator apple-m6 -D EXPECT=apple %s -o %t
# RUN: %mojo-build-no-debug-no-assert --emit object --target-triple arm64-apple-darwin \
# RUN:   --target-accelerator metal:6  -D EXPECT=apple %s -o %t

from std.sys import get_defined_string

from max.gpu.host import default_accelerator


def main() raises:
    comptime expect = get_defined_string["EXPECT"]()

    comptime if expect == "nvidia":
        comptime assert default_accelerator().is_nvidia_gpu()
        comptime assert not default_accelerator().is_amd_gpu()
        comptime assert not default_accelerator().is_apple_gpu()
    elif expect == "apple":
        comptime assert default_accelerator().is_apple_gpu()
        comptime assert not default_accelerator().is_amd_gpu()
        comptime assert not default_accelerator().is_nvidia_gpu()
    else:
        comptime assert False, "unknown EXPECT value"
