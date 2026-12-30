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
# RUN: %parse-mojo-isolated -verify-diagnostics %s

# The signature comparison that decides a closure rebind strips `self`, so it
# cannot see the receiver convention. These cases check that the convention is
# compared on its own: a closure that may mutate its captures must not be
# accepted where an immutable receiver is promised.
#
# NOTE: these are compile-time diagnostics only. The hierarchy that lets a
# `mut` closure be called through an `imm` binding once it is known not to
# mutate is a follow-up; until then the conventions do not interconvert.


# expected-note @+1 {{function declared here}}
def takes_imm[F: def() imm -> Int](f: F) -> Int:
    return f()


def mut_closure_does_not_rebind_to_imm() -> Int:
    var x = 0
    def mutating() {mut x} -> Int:
        x += 1
        return x

    # The closure's signature does not mention `self`, so without the explicit
    # convention check this call would be accepted.
    # expected-error @+1 {{value passed to 'f' cannot be converted from 'def() -> Int' to 'F', argument type 'def() -> Int' does not conform to trait 'def() imm -> Int'}}
    return takes_imm(mutating)
