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


from extensibility import *
import extensibility


@extensibility.register("reduce_buffers")
struct ReduceBuffers:
    @staticmethod
    def execute[
        Ins: TypeList[Trait=MutableInput & Tensor, ...], //
    ](output: Some[Output & Tensor], inputs: TensorTuple[*Ins]) -> None:
        comptime assert type_of(output).dtype == .float32
        comptime assert type_of(output).rank == 1
        comptime for i in range(len(Ins)):
            comptime assert Ins[i].dtype == .float32
            comptime assert Ins[i].rank == 1
        print("Success!")
