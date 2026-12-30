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

from max.gpu import global_idx
from max.gpu.host import DeviceContext
from std.ffi import external_call
from std.memory import Layout, alloc
from std.sys import size_of
from std.testing import assert_equal

# Metal registers whole pages; 16 KiB is a multiple of every macOS page size.
comptime _PAGE_BYTES = 16 * 1024
comptime _PageLayout = Layout[Float32, alignment=.of_bytes[_PAGE_BYTES]()]
comptime _COUNT = 2 * _PAGE_BYTES // size_of[Float32]()
comptime _HALF = _COUNT // 2
comptime _BLOCK = 32


def _check(status: Int32, what: StaticString) raises:
    if status != 0:
        raise Error(t"{what} failed with status {status}")


def _scale_and_add(
    data: Pointer[Float32, MutUnsafeUntrackedOrigin],
    addend: Float32,
    len_dev: Int32,
):
    var tid = global_idx.x
    if tid >= Int(len_dev):
        return
    data.unsafe_offset(tid)[] = data.unsafe_offset(tid)[] * 2 + addend


def main() raises:
    var ctx = DeviceContext()

    var pages = alloc(_PageLayout(length=_COUNT)).into_managed()
    var host = pages.unsafe_ptr()
    for i in range(_COUNT):
        host.unsafe_offset(i).unsafe_store(Float32(i))

    var device = 0
    _check(
        external_call["M_DriverAcceleratorDeviceCreate", Int32](
            Int64(0), Pointer(to=device)
        ),
        "M_DriverAcceleratorDeviceCreate",
    )
    var mapping = 0
    _check(
        external_call["M_DriverMemoryRegister", Int32](
            device,
            host,
            UInt64(_COUNT * size_of[Float32]()),
            Pointer(to=mapping),
        ),
        "M_DriverMemoryRegister",
    )
    var address = 0
    _check(
        external_call["M_DriverMappingPointer", Int32](
            mapping, Pointer(to=address)
        ),
        "M_DriverMappingPointer",
    )
    # A `Pointer` must never hold the null address.
    if address == 0:
        raise Error("M_DriverMappingPointer returned a null address")

    var whole = Pointer[Float32, MutUnsafeUntrackedOrigin](
        unsafe_from_address=address
    )
    var second_half = Pointer[Float32, MutUnsafeUntrackedOrigin](
        unsafe_from_address=address + _HALF * size_of[Float32]()
    )
    var kernel = ctx.compile_function[_scale_and_add]()
    ctx.enqueue_function(
        kernel,
        whole,
        Float32(1),
        Int32(_COUNT),
        grid_dim=_COUNT // _BLOCK,
        block_dim=_BLOCK,
    )
    ctx.enqueue_function(
        kernel,
        second_half,
        Float32(100),
        Int32(_HALF),
        grid_dim=_HALF // _BLOCK,
        block_dim=_BLOCK,
    )
    ctx.synchronize()

    for i in range(_HALF):
        assert_equal(host.unsafe_offset(i).unsafe_load(), Float32(2 * i + 1))
    for i in range(_HALF, _COUNT):
        assert_equal(
            host.unsafe_offset(i).unsafe_load(),
            Float32(2 * (2 * i + 1) + 100),
        )

    _check(
        external_call["M_DriverMappingDestroySync", Int32](mapping),
        "M_DriverMappingDestroySync",
    )
    _check(
        external_call["M_DriverDeviceDestroy", Int32](device),
        "M_DriverDeviceDestroy",
    )
    _ = pages^
