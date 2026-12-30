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

# RUN: not %mojo %s 2>&1 | FileCheck %s
#
# The deferred-KV QSA selected attention reads an fp16 pool only: an int8
# (MXINT8) cache fails to compile.

from qaic_max.mapping import DeferredBuffer

from builtin_kernels.qaic.attention.msa_prefill import (
    _msa_selected_deferred_entry,
)


def main():
    # CHECK: the deferred-KV MSA body is the selected-token and dense fp16 paths
    # Compilation fails before this runs, so nothing is read or mapped.
    comptime KV = DType.int8
    var q = ImmPointer[Float16, ImmUnsafeUntrackedOrigin].unsafe_dangling()
    var kv = ImmPointer[Scalar[KV], ImmUnsafeUntrackedOrigin].unsafe_dangling()
    var o = MutPointer[Float16, MutUnsafeUntrackedOrigin].unsafe_dangling()
    var u32 = ImmPointer[UInt32, ImmUnsafeUntrackedOrigin].unsafe_dangling()
    var i32 = ImmPointer[Int32, ImmUnsafeUntrackedOrigin].unsafe_dangling()
    _msa_selected_deferred_entry[16, 1, 2, 256, 64, key_tile=32, kv_dtype=KV](
        q,
        kv,
        o,
        u32,
        u32,
        i32,
        i32,
        1,
        1,
        2,
        UInt32(0),
        1,
        Float32(1),
        64,
        128,
        DeferredBuffer[KV](
            unsafe_device_ptr=Pointer[
                Scalar[KV], MutUnsafeAnyOrigin
            ].unsafe_dangling(),
            count=1,
        ),
    )
