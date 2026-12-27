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
# The QSA layer op's prefill attention maps an fp16 pool only: deferred KV
# with an int8 cache fails to compile.

from builtin_kernels.qaic.glm53.indexer import F16Ptr, I32Ptr, U32Ptr
from builtin_kernels.qaic.qwen4_exp.qsa_layer import _attention_stage


def main():
    # CHECK: deferred KV is fp16 only
    # Compilation fails before this runs, so nothing is read or mapped.
    var f = F16Ptr.unsafe_dangling()
    var u = U32Ptr.unsafe_dangling()
    var i = I32Ptr.unsafe_dangling()
    _attention_stage[4, 2, 128, KV_I8=True, kv_deferred=True](
        f, f, f, u, u, i, i, 1, 1, 1, 0, 1, Float32(1), 16
    )
