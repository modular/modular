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


# Figure 2.4: Simple CPU-only vector addition
# Compute vector sum C_h = A_h + B_h


# ========================== KERNEL CODE ==========================


def vec_add(
    a_h: ImmPointer[Float32, _],
    b_h: ImmPointer[Float32, _],
    c_h: MutPointer[Float32, _],
    n: Int,
):
    """Compute vector sum C_h = A_h + B_h on the CPU.

    Args:
        a_h: Input vector A (host).
        b_h: Input vector B (host).
        c_h: Output vector C (host).
        n: Number of elements in the vectors.
    """
    for i in range(n):
        c_h.unsafe_offset(i)[] = a_h.unsafe_offset(i)[] + b_h.unsafe_offset(i)[]


# ========================== TEST CODE ==========================


def main() raises:
    # Memory allocation for arrays A, B, and C
    comptime n = 10
    var a = List[Float32](length=n, fill_with=lambda i: Float32(i))
    var b = List[Float32](length=n, fill_with=lambda i: Float32(i))
    var c = List(length=n, fill=Float32(0))

    # Perform vector addition
    vec_add(a.unsafe_ptr(), b.unsafe_ptr(), c.unsafe_ptr(), n)
