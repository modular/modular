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

# Crashpad reports crashes of `mojo`. A crash while the program runs under
# `mojo run` is the program's, so it must leave no dump. Once the program has
# returned, a crash is `mojo`'s again and must leave one.

# `not --crash` sets LLVM_DISABLE_CRASH_REPORT, which makes LLVM's signal setup
# on macOS remove the port that Crashpad receives crashes on. Crashpad's handler
# can write a dump after `mojo` is gone, so wait for it to exit before listing.
# The `[.]` keeps `pgrep` from matching the `bash` command that holds the path.
# TODO(llvm/llvm-project#249895): drop bash once lit's internal shell supports loops.
# DEFINE: %{case} =
# DEFINE: %{dumps} = rm -rf %t && env TEST_TMPDIR=%t not --crash \
# DEFINE:   env -u LLVM_DISABLE_CRASH_REPORT %mojo %s %{case} 2>&1 \
# DEFINE:   | FileCheck %s --check-prefix=%{case} \
# DEFINE:     --implicit-check-not="Failed to initialize Crashpad" && \
# DEFINE:   bash -c 'for i in $(seq 100); do \
# DEFINE:     pgrep -f %t/[.]modular/crashdb > /dev/null || break; sleep 0.1; done' && \
# DEFINE:   find %t/.modular/crashdb -name '*.dmp'

# REDEFINE: %{case} = FORK
# RUN: %{dumps} | count 0
# REDEFINE: %{case} = THREAD
# RUN: %{dumps} | count 0
# REDEFINE: %{case} = ATEXIT
# RUN: %{dumps} | count 1

from std.ffi import external_call
from std.memory import Pointer
from std.sys import argv

comptime RTLD_NOW = Int32(2)
comptime SIGSEGV = Int32(11)
comptime SIG_DFL = Int(0)


def main():
    var libc = external_call["dlopen", Int](Int(0), RTLD_NOW)
    var abort = external_call["dlsym", Int](libc, "abort".ptr())
    var which = argv()[1]
    if which == "FORK":
        # The child dies without passing through `mojo`; the parent's crash
        # does pass through it.
        var pid = external_call["fork", Int32]()
        if pid == 0:
            _ = external_call["signal", Int](SIGSEGV, SIG_DFL)
            _ = external_call["raise", Int32](SIGSEGV)
        var status = Int32(0)
        _ = external_call["waitpid", Int32](pid, Pointer(to=status), Int32(0))
        # FORK-DAG: child died by signal 11
        print("child died by signal", status & 0x7F)
        # FORK-DAG: error: execution crashed
        external_call["abort", NoneType]()
    elif which == "THREAD":
        # THREAD-NOT: execution crashed
        var thread = Int(0)
        _ = external_call["pthread_create", Int32](
            Pointer(to=thread), Int(0), abort, Int(0)
        )
        _ = external_call["pthread_join", Int32](thread, Int(0))
    else:
        # `abort` runs as an exit handler, after `main` has returned.
        _ = external_call["__cxa_atexit", Int32](abort, Int(0), Int(0))
        # ATEXIT: main returns
        # ATEXIT-NOT: execution crashed
        print("main returns")
