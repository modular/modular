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
# The deferred-KV QSA compressor maps an fp16 or int8 codes pool only: a
# bfloat16 `codes_dtype` fails to compile.

from qaic_max.mapping import DeferredBuffer

from builtin_kernels.qaic.attention.qsa.compress_keys import (
    qsa_compress_keys_pool_npu,
)


def main():
    # CHECK: the deferred compressor takes an fp16 or int8 codes pool
    # Compilation fails before this runs, so nothing is read or mapped.
    var p16 = Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling()
    var p32 = Pointer[UInt32, MutUnsafeAnyOrigin].unsafe_dangling()
    var f32 = Pointer[Float32, MutUnsafeAnyOrigin].unsafe_dangling()
    var i32 = Pointer[Int32, MutUnsafeAnyOrigin].unsafe_dangling()
    qsa_compress_keys_pool_npu[
        DType.float16,
        DType.float32,
        128,
        64,
        4,
        1,
        True,
        deferred_kv=True,
        codes_dtype=DType.bfloat16,
    ](
        p16,
        p32,
        p16,
        f32,
        i32,
        p32,
        DeferredBuffer[DType.bfloat16](
            unsafe_device_ptr=Pointer[
                BFloat16, MutUnsafeUntrackedOrigin
            ].unsafe_dangling(),
            count=1,
        ),
        p32,
        1,
        1,
        1,
        32,
        1,
        2,
        1,
        Float32(1e-6),
        i32,
        DeferredBuffer[DType.float16](
            unsafe_device_ptr=Pointer[
                Float16, MutUnsafeUntrackedOrigin
            ].unsafe_dangling(),
            count=1,
        ),
        False,
    )
