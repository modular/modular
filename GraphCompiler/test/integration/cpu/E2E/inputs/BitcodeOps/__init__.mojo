# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

import extensibility

from max.gpu.host import DeviceContext

from extensibility import Input, Output, Tensor, TileTensorable


# Defined in ../bitcode_add_one.mojo, which the test lowers to the bitcode
# library this package embeds.
@extern("bitcode_add_one")
def bitcode_add_one(
    out_ptr: MutPointer[Float32, _],
    in_ptr: ImmPointer[Float32, _],
    n: Int,
) abi(.c):
    ...


@extensibility.register("bitcode_add_one")
struct BitcodeAddOne:
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        x: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert ctx.target.is_cpu(), "the bitcode library is host-only"
        comptime assert type_of(output).dtype == .float32
        var out_tile = output.to_tile_tensor[.float32]()
        var x_tile = x.to_tile_tensor[.float32]()
        bitcode_add_one(
            out_tile.unsafe_ptr(), x_tile.unsafe_ptr(), out_tile.num_elements()
        )
