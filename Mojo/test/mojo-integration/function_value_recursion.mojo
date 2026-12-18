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

# A function used as a value needs only the callee's name, so recursion that
# runs through the callee is ordinary recursion, as it is through a call.

# RUN: %mojo %s | FileCheck %s

from std.memory import MutOpaquePointer, OwnedPointer

comptime Callback = def(MutOpaquePointer[MutUnsafeUntrackedOrigin]) thin -> None


@no_inline
def invoke(
    callback: Callback, state: MutOpaquePointer[MutUnsafeUntrackedOrigin]
):
    callback(state)


def thunk[
    F: ImplicitlyCopyable & def() -> None
](state: MutOpaquePointer[MutUnsafeUntrackedOrigin],):
    state.unsafe_bitcast[F]()[]()


def run[F: ImplicitlyCopyable & def() -> None](f: F):
    var copy = f
    var state = OwnedPointer(copy^).unsafe_take_allocation().unsafe_leak()
    invoke(thunk[F], state.unsafe_bitcast[NoneType]())
    _ = OwnedPointer(unsafe_from_raw_pointer=state)


def countdown(n: Int, mut visited: List[Int]):
    def body() {mut visited, imm}:
        visited.append(n)
        if n > 0:
            countdown(n - 1, visited)

    run(body)


def main():
    var visited = List[Int]()
    countdown(2, visited)
    # CHECK: [2, 1, 0]
    print(visited)
