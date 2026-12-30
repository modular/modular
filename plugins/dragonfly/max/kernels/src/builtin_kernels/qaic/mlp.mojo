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
"""MLP step1 / step2 / fused.

This version parameterizes on `e: Int` and `i: Int` as **compile-time**
template parameters, matching the hand-written `MLP[dtype, config]`
struct's use of `Self.n_embd` and `Self.n_inner` (which are comptime
from `Config`). An earlier runtime-arg version of these functions
hung when composed in `fused_post_mha`; the hand-written version with
comptime E/I works, so this variant tests whether comptime
specialization is what makes the kernel run.

The matmul a/b/c_packed scratch pointers are threaded in from the host
wrapper (the new combined-kernel matmul packs A/B into these DDR
buffers). Callers allocate them once, sized via `matmul_scratch_sizes`.
"""


from .elemwise import elemwise_multi_nsp_impl, gelu_op
from .linear import convd_impl
from .utils import global_barrier


def mlp_step1[
    dtype: DType, //, num_cores: Int, e: Int, i: Int
](
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    layer_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    layer_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    hb: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    q_len: Int,
    matmul_a_scratch: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    matmul_b_scratch: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    matmul_c_packed: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
):
    """Up projection: `hb (q_len, i) = input (q_len, e) @ W_fc + b_fc`."""
    convd_impl[num_cores, tile_mode=1, b_transposed=True](
        hb,
        input,
        layer_w,
        layer_b,
        q_len,
        e,
        i,
        matmul_a_scratch,
        matmul_b_scratch,
        matmul_c_packed,
    )


def mlp_step2[
    dtype: DType, //, num_cores: Int, e: Int, i: Int
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    hb: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    layer_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    layer_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    q_len: Int,
    matmul_a_scratch: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    matmul_b_scratch: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    matmul_c_packed: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
):
    """Activation + down projection."""
    elemwise_multi_nsp_impl[dtype=dtype, gelu_op[dtype=dtype, _], num_cores](
        hb, hb, q_len * i
    )

    comptime if num_cores > 1:
        global_barrier[num_cores]()

    convd_impl[num_cores, tile_mode=1, b_transposed=True](
        output,
        hb,
        layer_w,
        layer_b,
        q_len,
        i,
        e,
        matmul_a_scratch,
        matmul_b_scratch,
        matmul_c_packed,
    )


@inline(.never)
def mlp_fused[
    dtype: DType, //, num_cores: Int, e: Int, i: Int
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    layer1_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    layer1_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    layer2_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    layer2_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    hb: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    q_len: Int,
    matmul_a_scratch: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    matmul_b_scratch: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    matmul_c_packed: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
):
    """Fused MLP."""
    mlp_step1[num_cores, e, i](
        input,
        layer1_w,
        layer1_b,
        hb,
        q_len,
        matmul_a_scratch,
        matmul_b_scratch,
        matmul_c_packed,
    )

    comptime if num_cores > 1:
        global_barrier[num_cores]()

    mlp_step2[num_cores, e, i](
        output,
        hb,
        layer2_w,
        layer2_b,
        q_len,
        matmul_a_scratch,
        matmul_b_scratch,
        matmul_c_packed,
    )
