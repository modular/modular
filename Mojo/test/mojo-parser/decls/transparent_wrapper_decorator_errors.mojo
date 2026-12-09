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

# Test error cases for the @__transparent_wrapper decorator.


# expected-error @+1 {{@__transparent_wrapper is only valid on structs with a single field}}
@__transparent_wrapper
struct NoFields(TrivialRegisterPassable):
    pass


# expected-error @+1 {{@__transparent_wrapper is only valid on structs with a single field}}
@__transparent_wrapper
struct TwoFields(TrivialRegisterPassable):
    var a: __mlir_type.index
    var b: __mlir_type.index


# expected-error @+2 {{@__transparent_wrapper is not valid on a struct with @align}}
@align(16)
@__transparent_wrapper
struct Aligned(TrivialRegisterPassable):
    var value: __mlir_type.index


# expected-error @+1 {{@__transparent_wrapper is only valid on structs that unconditionally conform to 'RegisterPassable'}}
@__transparent_wrapper
struct MemoryOnly(Movable where False):
    var value: __mlir_type.index
