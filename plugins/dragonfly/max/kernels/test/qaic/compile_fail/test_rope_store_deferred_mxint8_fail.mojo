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
# The deferred-KV rope store is fp16 only: the rows kernel rejects an MXINT8
# cache (`mx_block > 0`) with `deferred_kv=True`.

from qaic_max.mapping import DeferredBuffer

from builtin_kernels.qaic.rope_split_store import (
    rope_split_store_paged_ragged_rows_device,
)


def main():
    # CHECK: the deferred-KV rope store is fp16 only
    # Compilation fails before this runs, so nothing is read or mapped.
    var p16 = Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling()
    var p32 = Pointer[UInt32, MutUnsafeAnyOrigin].unsafe_dangling()
    rope_split_store_paged_ragged_rows_device[
        num_cores=1, interleaved=False, mx_block=32, deferred_kv=True
    ](
        p16,
        p16,
        p16,
        p32,
        p32,
        DeferredBuffer[DType.float16](
            unsafe_device_ptr=Pointer[
                Float16, MutUnsafeUntrackedOrigin
            ].unsafe_dangling(),
            count=1,
        ),
        p32,
        1,
        1,
        64,
        192,
        64,
        1,
        1,
        16,
        1,
        0,
        Pointer[Int32, MutUnsafeAnyOrigin].unsafe_dangling(),
    )
