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


@__transparent_wrapper
struct __MLIRType[T: __mlir_type.`!kgen.non_struct_type`](
    TrivialRegisterPassable
):
    var value: Self.T
    comptime __unsafe_is_trivially_deinitable = True
    comptime __unsafe_is_trivially_movable = True
    comptime __unsafe_is_trivially_copyable = True
