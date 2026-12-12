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

# RUN: %parse-mojo-isolated %s | FileCheck %s

# Test that @__transparent_wrapper marks the struct declaration.


# CHECK-LABEL: lit.struct.decl @Wrapper
# CHECK: } <{{.*}}transparentWrapper
@__transparent_wrapper
struct Wrapper(TrivialRegisterPassable):
    var value: __mlir_type.index


# CHECK-LABEL: lit.struct.decl @Plain
# CHECK-NOT: transparentWrapper
# CHECK: lit.struct.decl
struct Plain(TrivialRegisterPassable):
    var value: __mlir_type.index


struct End:
    pass
