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
"""Checks that struct arguments reach an OpenCL kernel by value.

`TwoS` has the shape of the struct in `max/mojo/test/asyncrt/test_function.mojo`:
two floats with distinct values, so a kernel that swaps or drops a member
writes the wrong slot. `Holder` packs an `Int32` and a device pointer, which
the natural layout puts at offsets 0 and 8; the kernel copies the value into
a slot and stores through the pointer, which points at element 1 of its
buffer. The last output slot and the elements around the stored one are never
written; a kernel that writes past them changes them.
"""

from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.memory import MutOpaquePointer
from std.sys import has_accelerator
from std.testing import assert_equal

from max.gpu import global_idx
from max.gpu.host import DeviceContext

comptime _I32Ptr = Pointer[Int32, MutUnsafeUntrackedOrigin]
comptime _I64Ptr = Pointer[Int64, MutUnsafeUntrackedOrigin]

comptime _S0: Float32 = 1.25
comptime _S1: Float32 = -3.5
comptime _VALUE: Int32 = 0x1234567
comptime _SLOTS = 4
comptime _TARGETS = 3
comptime _GUARD: Int64 = -0x5A5A
comptime _GUARD32: Int32 = -0x5A5A


struct TwoS(DevicePassable, TrivialRegisterPassable):
    comptime device_type: AnyType = Self

    var s0: Float32
    var s1: Float32

    def __init__(out self, s0: Float32, s1: Float32):
        self.s0 = s0
        self.s1 = s1

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode(self, target)


struct Holder(DevicePassable, TrivialRegisterPassable):
    comptime device_type: AnyType = Self

    var value: Int32
    var target: _I32Ptr

    def __init__(out self, value: Int32, target: _I32Ptr):
        self.value = value
        self.target = target

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode(self, target)


def write_members(pair: TwoS, holder: Holder, dst: _I64Ptr):
    if global_idx.x != 0:
        return
    dst.unsafe_offset(0)[] = Int64(pair.s0.to_bits())
    dst.unsafe_offset(1)[] = Int64(pair.s1.to_bits())
    dst.unsafe_offset(2)[] = Int64(holder.value)
    holder.target.unsafe_offset(0)[] = holder.value


def main() raises:
    comptime if not has_accelerator():
        # The BUILD file makes this incompatible outside
        # `--config=opencl-<dev>`, which supplies the accelerator name.
        raise Error(
            "no accelerator at compile time -- the copts toolchain did not"
            " supply --target-accelerator. Build with"
            " --config=opencl-<dev>."
        )
    else:
        var num_devices = DeviceContext.number_of_devices()
        print("Total available devices:", num_devices)
        if num_devices < 1:
            raise Error("no OpenCL device visible")

        var ctx = DeviceContext()
        var out = ctx.enqueue_create_buffer[DType.int64](_SLOTS)
        var targets = ctx.enqueue_create_buffer[DType.int32](_TARGETS)
        out.enqueue_fill(_GUARD)
        targets.enqueue_fill(_GUARD32)

        var compiled = ctx.compile_function[write_members]()
        ctx.enqueue_function(
            compiled,
            TwoS(_S0, _S1),
            Holder(
                _VALUE,
                targets.unsafe_ptr()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                .unsafe_offset(1),
            ),
            out,
            grid_dim=1,
            block_dim=1,
        )

        with out.map_to_host() as out_host:
            for i in range(_SLOTS):
                print("slot", i, out_host[i])
            assert_equal(out_host[0], Int64(_S0.to_bits()), "TwoS.s0 slot")
            assert_equal(out_host[1], Int64(_S1.to_bits()), "TwoS.s1 slot")
            assert_equal(out_host[2], Int64(_VALUE), "Holder.value slot")
            assert_equal(out_host[3], _GUARD, "guard slot")
        with targets.map_to_host() as targets_host:
            for i in range(_TARGETS):
                print("target", i, targets_host[i])
            assert_equal(targets_host[0], _GUARD32, "guard before target")
            assert_equal(targets_host[1], _VALUE, "Holder.target store")
            assert_equal(targets_host[2], _GUARD32, "guard after target")
