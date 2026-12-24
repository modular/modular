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
"""NPU closure kernel launches for the dragonfly HAL plugin.

A closure launch passes the grid config and the closure blob as inline FAM
slots, then one address slot per pointer-like capture, which the device wrapper
patches into the blob.
"""

from std.sys.info import CompilationTarget
from std.sys import size_of

from qaic_max.target import (
    NpuCaptureLeafVisitor,
    NpuGridConfig,
    _build_npu_closure_bytes,
    _NPU_FAM_BLOB_SLOT,
    _NPU_FAM_GRID_SLOT,
    _npu_capture_base_slot,
    _walk_npu_capture_leaves,
)

from .extensions import DragonflyLaunch
from max._driver.max_license.hal.plugins import FunctionHandle
from max._driver.max_license.hal.stream import Stream
from .launch import (
    PointerLeafFiller,
    Slot,
    execute_fam,
    slot_to,
)


@fieldwise_init
struct _PointerLeafCounter(NpuCaptureLeafVisitor):
    var n: Int

    def visit_leaf(mut self, field_off: Int):
        self.n += 1


def _count_capture_pointers[T: AnyType]() -> Int:
    var visitor = _PointerLeafCounter(0)
    _walk_npu_capture_leaves[T, _PointerLeafCounter](visitor, 0)
    return visitor.n


def enqueue_closure[
    target: CompilationTarget, //, ClosureType: AnyType
](
    mut stream: Stream[target],
    func: FunctionHandle,
    closure: ClosureType,
    grid_config: NpuGridConfig,
    var launch: DragonflyLaunch,
) raises:
    """Launches a zero-parameter closure kernel.

    `grid_config` holds the logical dims the body can't read; `launch` says
    which cores and threads run it.
    """
    comptime blob_sz = size_of[ClosureType, target=target]()
    var blob_bytes = _build_npu_closure_bytes[target](closure)

    comptime base_slots = _npu_capture_base_slot()
    comptime total_slots = base_slots + _count_capture_pointers[ClosureType]()
    var slots = Array[Slot, total_slots](uninitialized=True)
    var sizes = Array[UInt64, total_slots](fill=0)
    var is_inline = Array[Bool, total_slots](fill=False)

    slots[_NPU_FAM_GRID_SLOT] = slot_to(grid_config)
    sizes[_NPU_FAM_GRID_SLOT] = UInt64(size_of[NpuGridConfig]())
    is_inline[_NPU_FAM_GRID_SLOT] = True

    slots[_NPU_FAM_BLOB_SLOT] = (
        blob_bytes.unsafe_ptr()
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    sizes[_NPU_FAM_BLOB_SLOT] = UInt64(blob_sz)
    is_inline[_NPU_FAM_BLOB_SLOT] = True

    var filler = PointerLeafFiller(
        Pointer(to=closure)
        .unsafe_bitcast[UInt8]()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        slots.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        sizes.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        base_slots,
    )
    _walk_npu_capture_leaves[ClosureType, PointerLeafFiller](filler, 0)

    execute_fam(stream, func, slots, sizes, is_inline, filler.fam_idx, launch^)
    # The launch reads this list only through its address; keep it alive past
    # the launch.
    _ = blob_bytes^
