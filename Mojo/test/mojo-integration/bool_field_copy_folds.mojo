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

# A `Bool` field copied through a union payload folds to a constant, because a
# `Bool` is a whole byte (`i8`) in memory (MOCO-5698).

# RUN: kgen --emit=llvm-opt %s | FileCheck %s


@fieldwise_init
struct WithBool(ImplicitlyCopyable):
    var value: Int
    var flag: Bool


union EitherBool(ImplicitlyCopyable):
    case number(Int)
    case flagged(WithBool)


def payload(e: EitherBool) -> WithBool:
    if case .flagged(f) = e:
        return f
    return WithBool(0, False)


# CHECK-LABEL: define {{.*}} @via_bool()
# CHECK-NEXT: ret i64 1
@export
def via_bool() -> Int:
    var e: EitherBool = .flagged(WithBool(7, True))
    return 1 if payload(e).flag else 2
