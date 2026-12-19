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

# Sanitizers install their own fault handlers before the Mojo runtime starts.
# UNSUPPORTED: asan, ubsan
# RUN: %mojo-build-no-debug-no-assert %s -o %t
# RUN: rm -rf %t.home && mkdir %t.home
# RUN: export MODULAR_HOME=%t.home
# RUN: %t | FileCheck %s --check-prefixes=ON,BOTH

# A shell running the tests in the background can start with SIGQUIT ignored.
# Set the disposition before exec. Merge the program's stderr into stdout
# here so FileCheck doesn't see the signal diagnostic from `not --crash`.
# DEFINE: %{run} = python3 -c 'import os, signal, sys; \
# DEFINE:   exe, sig, action = sys.argv[1:]; \
# DEFINE:   signal.signal(getattr(signal, sig), getattr(signal, action)); \
# DEFINE:   os.dup2(1, 2); \
# DEFINE:   os.execv(exe, [exe, sig])' %t
# Reject any extra output. A symbolized trace has no "Stack dump" header.
# DEFINE: %{check} = FileCheck %s --implicit-check-not='{{.}}'
# RUN: not --crash %{run} SIGQUIT SIG_DFL | %{check} --check-prefix=QUIT
# RUN: not --crash %{run} SIGUSR1 SIG_DFL | %{check} --check-prefix=USR1
# RUN: %{run} SIGQUIT SIG_IGN | %{check} --check-prefixes=QUIT,IGNORED

# Locking a writable config can install handlers even with tracing disabled.
# RUN: printf '[max-debug]\nstack-trace-on-crash = true\n' > %t.home/modular.cfg
# RUN: %t | FileCheck %s --check-prefixes=ON,BOTH
# RUN: printf '[max-debug]\nstack-trace-on-crash = false\n' > %t.home/modular.cfg
# RUN: %t | FileCheck %s --check-prefixes=OFF,BOTH

from std.ffi import external_call
from std.sys import CompilationTarget, argv
from std.sys._libc import SignalCodes

comptime SIGUSR1: Int32 = 30 if CompilationTarget.is_macos() else 10
comptime SIGUSR2: Int32 = 31 if CompilationTarget.is_macos() else 12


def disposition(name: StaticString, sig: Int32):
    # The test runner can pass either SIG_DFL (0) or SIG_IGN (1) through exec.
    var old = external_call["signal", Int](sig, Int(0))
    _ = external_call["signal", Int](sig, old)
    print(name, "inherited" if old == 0 or old == 1 else "handled")


def main():
    if len(argv()) > 1:
        var sig = Int32(SignalCodes.quit) if argv()[1] == "SIGQUIT" else SIGUSR1
        # QUIT: raising SIGQUIT
        # USR1: raising SIGUSR1
        print("raising", argv()[1], flush=True)
        _ = external_call["raise", Int32](sig)
        # IGNORED-NEXT: survived
        print("survived")
        return

    # ON: SIGSEGV handled
    # OFF: SIGSEGV inherited
    disposition("SIGSEGV", 11)
    # BOTH-NEXT: SIGHUP inherited
    disposition("SIGHUP", SignalCodes.hup)
    # BOTH-NEXT: SIGINT inherited
    disposition("SIGINT", SignalCodes.int)
    # BOTH-NEXT: SIGQUIT inherited
    disposition("SIGQUIT", SignalCodes.quit)
    # BOTH-NEXT: SIGTERM inherited
    disposition("SIGTERM", SignalCodes.term)
    # BOTH-NEXT: SIGUSR1 inherited
    disposition("SIGUSR1", SIGUSR1)
    # BOTH-NEXT: SIGUSR2 inherited
    disposition("SIGUSR2", SIGUSR2)
