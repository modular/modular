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

# Standalone `mojo build --emit=object` for Hexagon v68 with 128-byte HVX, as
# documented in the plugin README. The object must be a Hexagon ELF that
# records v68 and HVX v68. `hexagon_cross_compile.mojo` covers the HVX code.

# RUN: %mojo-build --emit=object --target-triple=hexagon-unknown-elf --target-cpu=hexagonv68 --target-features=+hvxv68,+hvx-length128b %s -o %t.o
# RUN: llvm-readobj --file-headers --arch-specific %t.o | FileCheck %s

comptime WIDTH = 128


@export
def add_u8(
    dst: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
    a: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
    b: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
    n: Int,
) abi(.c):
    for i in range(0, n, WIDTH):
        var x = a.unsafe_load[width=WIDTH](i)
        var y = b.unsafe_load[width=WIDTH](i)
        dst.unsafe_store(i, x + y)


# CHECK: Class: 32-bit
# CHECK: Type: Relocatable
# CHECK: Machine: EM_HEXAGON
# CHECK: Flags [ (0x68)
# CHECK: TagName: arch
# CHECK-NEXT: Value: 68
# CHECK: TagName: hvx_arch
# CHECK-NEXT: Value: 68
