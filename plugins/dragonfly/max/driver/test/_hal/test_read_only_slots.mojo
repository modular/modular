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

"""Tests which FAM slots a dragonfly launch packs as `BUFFER_READ_ONLY`: the address
slot of each `Pointer` or `TileTensor` a typed kernel declares immutable."""

from std.testing import TestSuite, assert_false, assert_true

from layout import TileTensor, row_major
from qaic_max.dma import DMAPointer
from qaic_max.hal.launch import (
    NpuWrapper,
    DragonflyKernelArgs,
)
from max.gpu.host._launch_args import _IdentityWrapper
from qaic_max._qaic_target_info import QAIC_AIC100

comptime ImmF32 = ImmPointer[Float32, ImmUnsafeUntrackedOrigin]
comptime MutF32 = MutPointer[Float32, MutUnsafeUntrackedOrigin]
comptime StaticLayout = type_of(row_major[4, 8]())
comptime DynamicLayout = type_of(row_major(Int(4), Int(8)))

comptime TypedArgs[types: TypeList[Trait=AnyType, ...]] = DragonflyKernelArgs[
    QAIC_AIC100, NpuWrapper, types, types
]


def test_immutable_pointers_are_read_only() raises:
    comptime Args = TypedArgs[
        TypeList.Of[Trait=AnyType, ImmF32, MutF32, Int, ImmF32]()
    ]
    assert_true(Args.is_read_only_slot(0))
    assert_false(Args.is_read_only_slot(1))
    # `Int` packs inline, so the last pointer's address is slot 3.
    assert_false(Args.is_read_only_slot(2))
    assert_true(Args.is_read_only_slot(3))


def test_mutable_pointer_to_immutable_pointer_is_not_read_only() raises:
    comptime Args = TypedArgs[
        TypeList.Of[
            Trait=AnyType, MutPointer[ImmF32, MutUnsafeUntrackedOrigin]
        ]()
    ]
    assert_false(Args.is_read_only_slot(0))


def test_immutable_tile_tensors_are_read_only() raises:
    comptime Args = TypedArgs[
        TypeList.Of[
            Trait=AnyType,
            TileTensor[DType.float32, StaticLayout, ImmUnsafeUntrackedOrigin],
            TileTensor[DType.float32, StaticLayout, MutUnsafeUntrackedOrigin],
            TileTensor[DType.float32, DynamicLayout, ImmUnsafeUntrackedOrigin],
            MutF32,
        ]()
    ]
    assert_true(Args.is_read_only_slot(0))
    assert_false(Args.is_read_only_slot(1))
    # A dynamic TileTensor takes its data address, then its metadata inline.
    assert_true(Args.is_read_only_slot(2))
    assert_false(Args.is_read_only_slot(3))
    assert_false(Args.is_read_only_slot(4))


def test_dma_pointers_are_dma_slots() raises:
    """A `DMAPointer` takes one address slot, which the launch maps for DMA
    rather than as read-only."""
    comptime Args = TypedArgs[
        TypeList.Of[Trait=AnyType, DMAPointer[UInt8], Int, ImmF32]()
    ]
    assert_true(Args.is_dma_slot(0))
    assert_false(Args.is_read_only_slot(0))
    assert_false(Args.is_dma_slot(1))
    assert_false(Args.is_dma_slot(2))
    assert_true(Args.is_read_only_slot(2))


def test_untyped_kernel_has_no_read_only_slots() raises:
    comptime types = TypeList.Of[Trait=AnyType, ImmF32, ImmF32]()
    comptime Args = DragonflyKernelArgs[
        QAIC_AIC100, _IdentityWrapper, types, types
    ]
    assert_false(Args.is_read_only_slot(0))
    assert_false(Args.is_read_only_slot(1))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
