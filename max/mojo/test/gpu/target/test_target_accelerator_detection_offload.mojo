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

# `current_accelerator()` is only valid when the current compilation target is
# an accelerator. Calling it from host code must fail with a message that names
# the actual target and points at `default_accelerator()`, while the same call
# inside an offload compilation must succeed.
# RUN: not %mojo-build-no-debug-no-assert --emit object -D EXPECT=error_current_accelerator_on_host %s -o %t 2>&1 | FileCheck %s --check-prefix=CHECK-NON-ACCELERATOR
# RUN:     %mojo-build-no-debug-no-assert --emit object -D EXPECT=current_accelerator_in_offload --target-accelerator sm_90 %s -o %t

# `default_accelerator()` must agree with `--target-accelerator` even when
# called from an offload compilation. Offloading to an explicit target that
# matches the default succeeds, but offloading to a different explicit target
# must fail instead of silently resolving host and device code against
# different accelerators.
# RUN:     %mojo-build-no-debug-no-assert --emit object -D EXPECT=default_accelerator_in_offload_match --target-accelerator sm_90 %s -o %t
# RUN: not %mojo-build-no-debug-no-assert --emit object -D EXPECT=error_default_accelerator_in_offload_mismatch --target-accelerator sm_90 %s -o %t 2>&1 | FileCheck %s --check-prefix=CHECK-MISMATCH

from std.compile import compile_info
from std.sys import get_defined_string
from std.sys.info import current_accelerator

from max.gpu.host import default_accelerator
from max.gpu.host.info import get_gpu_target


def main() raises:
    comptime expect = get_defined_string["EXPECT"]()

    comptime if expect == "error_current_accelerator_on_host":
        # CHECK-NON-ACCELERATOR: current_accelerator() requires an accelerator compilation target, but the current compilation target is '
        # CHECK-NON-ACCELERATOR-SAME: This function is only valid in code compiled for an accelerator
        # CHECK-NON-ACCELERATOR-SAME: use `default_accelerator()` instead.
        comptime value = current_accelerator().is_nvidia_gpu()
        print(value)  # keep
    elif expect == "current_accelerator_in_offload":

        def _is_nvidia_in_offload() -> Bool:
            return current_accelerator().is_nvidia_gpu()

        _ = compile_info[
            _is_nvidia_in_offload,
            emission_kind="llvm",
            target=default_accelerator(),
        ]()
    elif expect == "default_accelerator_in_offload_match":
        _ = compile_info[
            lambda () -> Bool: default_accelerator().is_nvidia_gpu(),
            emission_kind="llvm",
            target=get_gpu_target["sm_90"](),
        ]()
    elif expect == "error_default_accelerator_in_offload_mismatch":
        # CHECK-MISMATCH: default_accelerator() called while compiling for accelerator target '
        # CHECK-MISMATCH-SAME: (arch: 'gfx950')
        # CHECK-MISMATCH-SAME: which is not the default accelerator
        # CHECK-MISMATCH-SAME: (arch: 'sm_90a')

        # The explicit AMD target differs from `--target-accelerator sm_90`.
        _ = compile_info[
            lambda () -> Bool: default_accelerator().is_nvidia_gpu(),
            emission_kind="llvm",
            target=get_gpu_target["gfx950"](),
        ]()
    else:
        comptime assert False, "unknown EXPECT value"
