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
# RUN: %parse-mojo-isolated %s --kgen-print-inline-type-values -o %t.mlir
# RUN: FileCheck %s --enable-var-scope < %t.mlir

# A `{var}` capture of a trivial type stores the value inline rather than
# behind a pointer, and the body writes through a mutable slot.

# CHECK-LABEL: lit.struct.decl @"closure$mutate_trivial_local()::closure::__storage"
# CHECK-DAG:   lit.struct.field y : !Int
# CHECK-DAG:   lit.ref.store %{{.*}}, %{{.*}} : <!Int, mut __self_origin->y>

# CHECK-LABEL: lit.struct.decl @"closure$mutate_trivial_default()::closure::__storage"
# CHECK-DAG:   lit.struct.field w : !Int
# CHECK-DAG:   lit.ref.store %{{.*}}, %{{.*}} : <!Int, mut __self_origin->w>

# CHECK-LABEL: lit.struct.decl @"closure$mutate_trivial_param({{.*}})::closure::__storage"
# CHECK-DAG:   lit.struct.field n : !Int
# CHECK-DAG:   lit.ref.store %{{.*}}, %{{.*}} : <!Int, mut __self_origin->n>


def mutate_trivial_param(n: Int) -> Int:
    def closure() {var n} -> Int:
        n = n + 1
        return n

    return closure()


def mutate_trivial_default() -> Int:
    var w: Int = 1

    def closure() {var} -> Int:
        w = w + 1
        return w

    return closure()


def mutate_trivial_local() -> Int:
    var y: Int = 1

    def closure() {var y} -> Int:
        y = y + 1
        return y

    return closure()
