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

# RUN: not %mojo %s 2>&1 | FileCheck %s

# `EnumLike` is not exported by the prelude: without importing it from
# `std.builtin._enum`, naming it in a conformance list is an unknown
# declaration. `enum_errors.mojo` covers the conformer with the import.


# CHECK: error: use of unknown declaration 'EnumLike'
# CHECK-NOT: did you mean to import
struct NoImport(EnumLike):
    pass
