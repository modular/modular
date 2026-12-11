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
# RUN: %parse-mojo-isolated %s --kgen-print-inline-type-values | FileCheck %s

# A closure type whose signature carries a `self` convention names the
# universal closure trait for that convention.

# CHECK: lit.fn @"takes_imm[##__mojo_closure_imm__##
# CHECK: lit.fn @"takes_mut[##__mojo_closure_mut__##
# CHECK: lit.fn @"takes_default[##__mojo_closure_mut__##
# CHECK: lit.fn @"takes_deinit[##__mojo_closure_deinit__##


def takes_imm[F: def(x: Int) imm -> Int](arg: F):
    pass


def takes_mut[F: def(x: Int) mut -> Int](arg: F):
    pass


def takes_default[F: def(x: Int) -> Int](arg: F):
    pass


def takes_deinit[F: def(x: Int) deinit -> Int](arg: F):
    pass
