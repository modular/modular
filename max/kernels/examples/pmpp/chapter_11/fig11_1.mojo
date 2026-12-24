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


# ========================== CPU CODE ==========================
def sequential_scan(
    input: ImmPointer[Float32, _],
    output: MutPointer[Float32, _],
    N: UInt32,
):
    """Sequential scan (inclusive scan) on CPU.

    Args:
        input: Input array.
        output: Output array for scan result.
        N: Number of elements.
    """
    output[] = input[]
    for i in range(1, Int(N)):
        output.unsafe_offset(i)[] = (
            output.unsafe_offset(i - 1)[] + input.unsafe_offset(i)[]
        )


# ========================== TEST CODE ==========================
def main() raises:
    """Example usage of sequential scan."""
    comptime N = 16

    # Allocate host memory
    var h_input = List(length=N, fill=Float32(1.0))
    var h_output = List(length=N, fill=Float32(0))

    # Initialize input with simple values
    print("Input: ", end="")
    for i in range(N):
        print(h_input[i], " ", end="")
    print()

    # Run sequential scan
    sequential_scan(h_input.unsafe_ptr(), h_output.unsafe_ptr(), N)

    # Print results
    print("Output (inclusive scan): ", end="")
    for i in range(N):
        print(h_output[i], " ", end="")
    print()

    # Verify correctness
    var passed = True
    for i in range(N):
        var expected = Float32(i + 1)
        if h_output[i] != expected:
            print(
                "Error at index",
                i,
                ": expected",
                expected,
                ", got",
                h_output[i],
            )
            passed = False

    if passed:
        print("SUCCESS: All values match!")
    else:
        print("FAILED: Found errors")
