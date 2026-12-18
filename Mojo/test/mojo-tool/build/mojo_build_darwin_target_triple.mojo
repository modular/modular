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

# The OS version in `--target-triple` sets the minimum macOS version of the
# linked binary, not only of the objects.
# REQUIRES: system-darwin

# Stand in for the linker driver with a command that prints its arguments. Debug
# info is off because it runs dsymutil on the output, which echo never writes.
# The requested target comes last, so it wins over any configured `--target=`.
# RUN: env MODULAR_MOJO_MAX_LINKER_DRIVER=/bin/echo %mojo-build-no-debug \
# RUN:   --target-triple arm64-apple-macosx13.0 %s -o %t.args \
# RUN:   | FileCheck %s --check-prefix=TRIPLE
# TRIPLE: -Wl,-dead_strip
# TRIPLE-SAME: {{ }}-target arm64-apple-macosx13.0
# TRIPLE-NOT: -target

# The default triple is not passed, so `MACOSX_DEPLOYMENT_TARGET` still applies.
# RUN: env MODULAR_MOJO_MAX_LINKER_DRIVER=/bin/echo %mojo-build-no-debug \
# RUN:   %s -o %t.args | FileCheck %s --check-prefix=DEFAULT
# DEFAULT: -Wl,-dead_strip
# DEFAULT-NOT: {{ }}-target{{ }}

# RUN: %mojo-build --target-triple arm64-apple-macosx13.0 %s -o %t
# RUN: otool -l %t | FileCheck %s --check-prefix=MINOS
# MINOS: cmd LC_BUILD_VERSION
# MINOS: minos 13.0{{$}}
# RUN: %t | FileCheck %s


def main():
    # CHECK: built for macOS 13
    print("built for macOS 13")
