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
"""Allocates layout-backed TileTensors in shared VTCM."""

from layout import CoordLike, MutTileTensor
from layout.layout import Layout
from qaic_max.vtcm import VTCMAllocator


@inline(.always)
def alloc[
    dtype: DType,
    shape_types: TypeList[Trait=CoordLike, ...],
    stride_types: TypeList[Trait=CoordLike, ...],
    allocator_dtype: AnyType,
    allocator_alignment: Int,
    alignment: Int = allocator_alignment,
](
    mut allocator: VTCMAllocator[allocator_dtype, allocator_alignment],
    layout: Layout[shape_types, stride_types],
) -> MutTileTensor[
    dtype,
    Layout[shape_types, stride_types],
    MutUnsafeUntrackedOrigin,
    address_space=.shared,
]:
    """Allocates storage for a layout and returns its mutable shared view.

    Parameters:
        dtype: The type of each allocated element.
        shape_types: The layout's static or dynamic shape types.
        stride_types: The layout's static or dynamic stride types.
        allocator_dtype: The allocator's default element type.
        allocator_alignment: The allocator's default alignment.
        alignment: The alignment of this allocation in bytes.

    Args:
        allocator: The VTCM allocator that owns the allocated region.
        layout: The layout describing the allocated tensor.

    Returns:
        A mutable TileTensor over the allocated VTCM region.
    """
    var storage = allocator.alloc[Scalar[dtype], alignment](
        Int(layout.cosize())
    )
    var shared_storage = storage.unsafe_address_space_cast[
        .shared
    ]().unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    return MutTileTensor[
        dtype,
        Layout[shape_types, stride_types],
        MutUnsafeUntrackedOrigin,
        address_space=.shared,
    ](ptr=shared_storage, layout=layout)
