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

# RUN: %mojo-no-debug -D DUMP_ACCEL=ALL -D DUMP_ACCEL_FORMS=llvm %s | FileCheck %s --check-prefix=PRINT
# RUN: rm -rf %t.file && touch %t.file
# RUN: %mojo-no-debug -D DUMP_ACCEL=ALL -D DUMP_ACCEL_FORMS=llvm -D DUMP_ACCEL_PATH=%t.file/%% %s 2>&1 | FileCheck %s --check-prefix=FAIL
# RUN: %mojo-no-debug -D DUMP_ACCEL=ALL -D DUMP_ACCEL_FORMS=vendor_ir %s 2>&1 | FileCheck %s --check-prefix=NONE

from std.sys import stderr

from max.gpu import thread_idx
from max.gpu.host._dump import _dump_launch
from max.gpu.host._launch_args import _IdentityWrapper
from max.gpu.host.info import get_gpu_target

comptime _AMD = get_gpu_target["gfx942"]()


def print_kernel(x: Pointer[Int, MutUnsafeUntrackedOrigin]):
    x.unsafe_offset(0)[] = thread_idx.x


def launch():
    _dump_launch[
        print_kernel,
        _IdentityWrapper,
        target=_AMD,
        compile_options=_AMD.default_compile_options(),
        link_options="",
    ]()


# With no path, a launched kernel prints once, after a line that names it.
# PRINT: DUMP_ACCEL: print_kernel.{{[0-9a-f]+}}
# PRINT: define
# PRINT-NOT: DUMP_ACCEL:
# PRINT: launched twice


# A dump that can't be written, here under a regular file, is reported once,
# and the launch goes on.
# FAIL: DUMP_ACCEL: can't dump llvm of print_kernel.{{[0-9a-f]+}}:
# FAIL-NOT: DUMP_ACCEL:
# FAIL: launched twice


# A target with none of the forms says so once, and dumps nothing.
# NONE: DUMP_ACCEL: the hip plugin has none of the forms in DUMP_ACCEL_FORMS (vendor_ir), so nothing is dumped; it has: asm,llvm
# NONE-NOT: DUMP_ACCEL:
# NONE: launched twice
def main():
    launch()
    launch()
    # The first run checks stdout alone; the others check stderr too.
    print("launched twice")
    print("launched twice", file=stderr)
