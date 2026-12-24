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

# Lowered to the bitcode library that BitcodeOps embeds. It stays outside the
# package, so the op can only resolve the symbol through that library.


@export("bitcode_add_one")
def bitcode_add_one(
    out_ptr: MutPointer[Float32, MutAnyOrigin],
    in_ptr: ImmPointer[Float32, ImmAnyOrigin],
    n: Int,
) abi(.c):
    for i in range(n):
        out_ptr.unsafe_offset(i)[] = in_ptr.unsafe_offset(i)[] + 1
