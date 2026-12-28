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

# RUN: %parse-mojo-isolated %s -mlir-print-debuginfo | kgen-opt -lower-semantic-cf -check-lifetimes -verify-diagnostics
# RUN: %parse-mojo-isolated %s | FileCheck %s

# Regression test for MOCO-5773: binding a generic argument to a parameter
# whose bound is a trait alias must keep the caller's type, so the caller can
# still destroy its own `Deinitable` value.

comptime E = Equatable


def read[K: E](k: K):
    pass


# CHECK-LABEL: lit.fn @"caller
# CHECK-NOT: kgen.rebind
# CHECK: lit.call @{{.*}}read{{.*}}("k": !lit.ref<:!{{[A-Za-z_]+}} U, imm
# CHECK: lit.end_fn
def caller[U: ImplicitlyCopyable & Deinitable & Equatable](x: U):
    var key = x
    read(key)
