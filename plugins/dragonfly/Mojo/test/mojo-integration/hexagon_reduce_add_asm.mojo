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

# `SIMD.reduce_add` on a full HVX vector must stay in HVX registers. A reduction
# that halves the vector spills the half-register lanes and adds them with
# scalar `sfadd`, and for fp16 also converts each lane through a libcall.

# RUN: %mojo-build --emit=asm --target-triple=hexagon-unknown-elf --target-cpu=hexagonv68 --target-features="+hvx,+hvx-ieee-fp,+hvx-length128b,+hvxv68,+v68,-small-data,-long-calls" %s -o - | FileCheck %s --check-prefixes=CHECK,V68
# RUN: %mojo-build --emit=asm --target-triple=hexagon-unknown-elf --target-cpu=hexagonv81 --target-features="+hvx,+hvx-length128b,+hvx-qfloat,+hvxv81,+v81,-small-data,-long-calls" %s -o - | FileCheck %s --check-prefixes=CHECK,V81


@export
def reduce_add_f32x32(
    p: ImmPointer[Float32, ImmUnsafeUntrackedOrigin],
) abi("C") -> Float32:
    return p.unsafe_load[width=32](0).reduce_add()


@export
def reduce_add_f16x64(
    p: ImmPointer[Float16, ImmUnsafeUntrackedOrigin],
) abi("C") -> Float16:
    return p.unsafe_load[width=64](0).reduce_add()


# CHECK-LABEL: reduce_add_f32x32:
# CHECK-NOT: sfadd
# V68-COUNT-5: .sf = vadd(
# V81-COUNT-5: .qf32 = vadd(
# CHECK-NOT: sfadd

# CHECK-LABEL: reduce_add_f16x64:
# CHECK-NOT: {{sfadd|__extendhfsf2|__truncsfhf2}}
# V68-COUNT-6: .hf = vadd(
# V81-COUNT-6: .qf16 = vadd(
# CHECK-NOT: {{sfadd|__extendhfsf2|__truncsfhf2}}
