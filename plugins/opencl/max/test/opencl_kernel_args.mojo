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
"""Checks that scalar and offset pointer arguments reach an OpenCL kernel.

The driver sizes each scalar argument from its SPIR-V type, so a 64-bit value
with a nonzero high word, a negative 32-bit value and a float each check one
width. The input pointer starts at element 3 of its buffer, so a driver that
drops the offset reads the wrong values. The last output slot is never
written; a kernel that writes past its slots changes it.
"""

from std.sys import has_accelerator
from std.testing import assert_equal

from max.gpu import global_idx
from max.gpu.host import DeviceContext, DevicePointer

comptime _I64Ptr = Pointer[Int64, MutUnsafeUntrackedOrigin]

comptime _WIDE: Int64 = 0x1_2345_6789
comptime _NARROW: Int32 = -7
comptime _FLOAT: Float32 = 2.5
comptime _OFFSET = 3
comptime _INPUTS = 8
comptime _SLOTS = 6
comptime _GUARD: Int64 = -0x5A5A


def write_args(
    wide: Int64, narrow: Int32, f: Float32, inp: _I64Ptr, dst: _I64Ptr
):
    if global_idx.x != 0:
        return
    dst.unsafe_offset(0)[] = wide
    dst.unsafe_offset(1)[] = Int64(narrow)
    dst.unsafe_offset(2)[] = Int64(f.to_bits())
    dst.unsafe_offset(3)[] = inp.unsafe_offset(0)[]
    dst.unsafe_offset(4)[] = inp.unsafe_offset(1)[]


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
        var inp = ctx.enqueue_create_buffer[DType.int64](_INPUTS)
        var out = ctx.enqueue_create_buffer[DType.int64](_SLOTS)
        with inp.map_to_host() as inp_host:
            for i in range(_INPUTS):
                inp_host[i] = Int64(100 + i)
        out.enqueue_fill(_GUARD)

        var compiled = ctx.compile_function[write_args]()
        ctx.enqueue_function(
            compiled,
            _WIDE,
            _NARROW,
            _FLOAT,
            DevicePointer(inp, _OFFSET),
            out,
            grid_dim=1,
            block_dim=1,
        )

        with out.map_to_host() as out_host:
            for i in range(_SLOTS):
                print("slot", i, out_host[i])
            assert_equal(out_host[0], _WIDE, "Int64 slot")
            assert_equal(out_host[1], Int64(_NARROW), "Int32 slot")
            assert_equal(out_host[2], Int64(_FLOAT.to_bits()), "Float32 slot")
            assert_equal(out_host[3], Int64(100 + _OFFSET), "input slot 0")
            assert_equal(out_host[4], Int64(101 + _OFFSET), "input slot 1")
            assert_equal(out_host[5], _GUARD, "guard slot")
