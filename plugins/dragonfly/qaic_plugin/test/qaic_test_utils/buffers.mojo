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
"""Host buffer allocation helpers for QAIC tests."""


def alloc_sequential[
    dtype: DType
](n: Int, start: Int = 1) -> List[Scalar[dtype]]:
    """Allocates a host buffer filled with sequential values.

    Creates a buffer of `n` elements where element ``i`` has value
    ``start + i``.

    Parameters:
        dtype: The element data type.

    Args:
        n: Number of elements to allocate.
        start: First value in the sequence (default 1).

    Returns:
        The allocated buffer.
    """
    return List(
        length=n,
        fill_with=lambda (i: Int) {start} -> Scalar[dtype]: Scalar[dtype](
            start + i
        ),
    )


def alloc_constant[
    dtype: DType
](n: Int, value: Scalar[dtype]) -> List[Scalar[dtype]]:
    """Allocates a host buffer filled with a constant value.

    Parameters:
        dtype: The element data type.

    Args:
        n: Number of elements to allocate.
        value: The constant value for every element.

    Returns:
        The allocated buffer.
    """
    return List(length=n, fill=value)
