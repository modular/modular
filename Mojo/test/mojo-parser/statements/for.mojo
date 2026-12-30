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

# RUN: %parse-mojo-isolated %s -mlir-print-debuginfo -o %t.mlir
# RUN: FileCheck %s < %t.mlir
# RUN: kgen-opt %t.mlir -lower-semantic-cf -check-lifetimes -verify-parameters


# Only __next__ errors terminate iteration. Unpacking errors propagate.
# CHECK-LABEL: lit.fn @"for_list_pattern(
# CHECK: lit.loop {
# CHECK: lit.call {{.*}}__next__
# CHECK: lit.loop.break.else
# CHECK-NOT: lit.loop.break.else
# CHECK: lit.call {{.*}}check_list_length
# CHECK-NOT: lit.loop.break.else
# CHECK: lit.raise
# CHECK-NOT: lit.loop.break.else
# CHECK: lit.loop.continue
def for_list_pattern(rows: List[List[Int]]) raises:
    for [a, b] in rows:
        _ = a
        _ = b
