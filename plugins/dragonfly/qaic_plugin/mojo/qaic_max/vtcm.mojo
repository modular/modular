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

from std.sys import align_of, size_of

from qaic_max.qshim import (
    qshim_get_base_vtcm_addr,
    qshim_get_vtcm_size,
)
from .target import HVX_VECTOR_SIZE


@inline(.always)
def _align_up[alignment: Int](value: Int) -> Int:
    comptime assert (
        alignment != 0 and (alignment & (alignment - 1)) == 0
    ), "VTCM alignment must be a power of two"
    return (value + alignment - 1) & ~(alignment - 1)


struct VTCMAllocator[
    DefaultType: AnyType = UInt8, DefaultAlignment: Int = HVX_VECTOR_SIZE
]:
    var base: Pointer[UInt8, MutUnsafeUntrackedOrigin]
    var size: Int
    var offset: Int

    @inline(.always)
    def __init__(out self):
        self = Self(qshim_get_base_vtcm_addr(), Int(qshim_get_vtcm_size()))

    @inline(.always)
    def __init__(out self, base: Pointer[UInt8, MutUnsafeAnyOrigin], size: Int):
        assert (
            Int(base) % Self.DefaultAlignment == 0
        ), "VTCM base is not aligned to the allocator's alignment"
        self.base = base.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        self.size = size
        self.offset = 0

    @inline(.always)
    def alloc[
        T: AnyType = Self.DefaultType, alignment: Int = Self.DefaultAlignment
    ](mut self, count: Int) -> Pointer[T, MutUnsafeAnyOrigin]:
        comptime assert (
            alignment % align_of[T]() == 0
        ), "VTCM alignment must be a multiple of the type's alignment"
        var start = _align_up[alignment](self.offset)
        var end = start + count * size_of[T]()
        assert end <= self.size, "VTCM bump allocator out of memory"
        self.offset = end
        var ptr = self.base.unsafe_offset(start).unsafe_bitcast[T]()
        return ptr.unsafe_origin_cast[MutUnsafeAnyOrigin]()

    @inline(.always)
    def reset(mut self):
        self.offset = 0

    @inline(.always)
    def used(self) -> Int:
        return self.offset

    @inline(.always)
    def remaining[alignment: Int = Self.DefaultAlignment](self) -> Int:
        var start = _align_up[alignment](self.offset)
        return self.size - start if start < self.size else 0
