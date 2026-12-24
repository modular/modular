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
# The matmul rejects the one-descriptor packed-B read on a B that isn't
# packed, at compile time.

from builtin_kernels.qaic.matmul.epilogue import plain_store
from builtin_kernels.qaic.matmul.matmul_universal import (
    DragonflyMatmulUniversal,
)


def main():
    # CHECK: b_packed_2d_dma reads the caller-packed grid (b_packed = True)
    var raw = Pointer[UInt8, MutUnsafeAnyOrigin].unsafe_dangling()
    var c = Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling()
    DragonflyMatmulUniversal[
        DType.float16, True, b_packed=False, b_packed_2d_dma=True
    ].run(
        raw,
        raw,
        raw,
        32,
        32,
        32,
        32,
        32,
        32,
        32,
        32,
        32,
        1,
        32,
        0,
        0,
        False,
        plain_store(c, 32, 32),
    )
