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
from std.math import ceildiv
from qaic_max.target import (
    npu_core_idx,
    npu_thread_idx,
    num_hvx_threads,
)
from .utils import global_barrier

from .matmul.device_adapter import matmul_impl
from .matmul.epilogue import matmul_no_epilogue
from .elemwise import bias_add_impl


@inline(.always)
def convd_impl[
    dtype: DType,
    //,
    num_cores: Int,
    tile_mode: Int = 1,
    b_transposed: Bool = False,
    # bias_mode: 0 = ORIGINAL (matmul + bias_add_impl, hand-tuned inline HVX)
    #            1 = ELEMENTWISE (matmul + scalar per-element bias add — mimics
    #                stdlib elementwise[simd_width=1])
    #            2 = FUSED (matmul with fused bias epilogue, in-VTCM)
    bias_mode: Int = 2,
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    x: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    weight: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    bias: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    M: Int,
    K: Int,
    N: Int,
    matmul_a_scratch: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    matmul_b_scratch: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    matmul_c_packed: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
):
    """Linear layer: matmul + bias add. 3-way bias_mode switch:
    0: ORIGINAL — matmul_impl + bias_add_impl (hand-tuned HVX, inlined).
    1: ELEMENTWISE — matmul_impl + scalar per-element loop (mimics
       stdlib elementwise[simd_width=1] target='gpu').
    2: FUSED — matmul_impl[has_epilogue=True] (bias closure invoked
       in-VTCM at the output store, no extra DDR pass).
    """
    comptime if bias_mode == 2:
        var bias_p = bias

        @__allow_legacy_any_origin_fields
        def bias_epilogue[
            w: SIMDLength, ot: DType
        ](row: Int, col: Int, val: SIMD[ot, w]) {var bias_p} -> SIMD[ot, w]:
            var bp = bias_p.unsafe_bitcast[Scalar[ot]]()
            return val + bp.unsafe_load[width=w](col)

        var fused_ran = matmul_impl[
            dtype=dtype,
            num_cores,
            has_epilogue=True,
            tile_mode=tile_mode,
            b_transposed=b_transposed,
        ](
            output,
            x,
            weight,
            Int32(M),
            Int32(K),
            Int32(N),
            matmul_a_scratch,
            matmul_b_scratch,
            matmul_c_packed,
            bias_epilogue,
        )
        if not fused_ran:
            # GEMV fallback path: GEMV ran unfused, add bias now.
            comptime if num_cores != 1:
                global_barrier[num_cores]()
            bias_add_impl[dtype=dtype, num_cores](output, output, bias, M, N)
    else:
        _ = matmul_impl[
            dtype=dtype,
            num_cores,
            has_epilogue=False,
            tile_mode=tile_mode,
            b_transposed=b_transposed,
        ](
            output,
            x,
            weight,
            Int32(M),
            Int32(K),
            Int32(N),
            matmul_a_scratch,
            matmul_b_scratch,
            matmul_c_packed,
            matmul_no_epilogue,
        )

        comptime if num_cores != 1:
            global_barrier[num_cores]()

        comptime if bias_mode == 0:
            # ORIGINAL: hand-tuned bias_add_impl (HVX SIMD-64 + unroll).
            bias_add_impl[dtype=dtype, num_cores](output, output, bias, M, N)
        else:
            # ELEMENTWISE (bias_mode == 1): HVX-vectorized inline loop,
            # mimicking what stdlib elementwise[simd_width=64] would do
            # on NPU. Per-row iteration, full HVX SIMD-64 lane width,
            # bias loaded fresh from DDR each row (NOT pre-staged to
            # VTCM — that's what differentiates this from mode 0).
            # Each NSP owns a contiguous row range; the HVX threads split the
            # rows between them; the HMX/DMA threads sit out.
            comptime NUM_HVX_THREADS: Int = num_hvx_threads()
            var nsp_id = Int(npu_core_idx())
            var local_thread_id = Int(npu_thread_idx())
            if local_thread_id < NUM_HVX_THREADS:
                var rows_per_nsp = ceildiv(M, num_cores)
                var row_start = nsp_id * rows_per_nsp
                var row_end = row_start + rows_per_nsp
                if row_end > M:
                    row_end = M
                comptime SIMD_W: Int = 64
                var n_vec_main = (N // SIMD_W) * SIMD_W
                for r in range(
                    row_start + local_thread_id, row_end, NUM_HVX_THREADS
                ):
                    var row_base = r * N
                    var c = 0
                    while c < n_vec_main:
                        var v = output.unsafe_load[width=SIMD_W](row_base + c)
                        var b = bias.unsafe_load[width=SIMD_W](c)
                        output.unsafe_store[width=SIMD_W](row_base + c, v + b)
                        c += SIMD_W
                    # Tail (N not multiple of 64).
                    while c < N:
                        output.unsafe_offset(row_base + c)[] = (
                            output.unsafe_offset(row_base + c)[]
                            + bias.unsafe_offset(c)[]
                        )
                        c += 1


@inline(.never)
def convd_kernel[
    dtype: DType,
    //,
    num_cores: Int,
    tile_mode: Int = 1,
    b_transposed: Bool = False,
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    x: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    weight: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    bias: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    M: Int,
    K: Int,
    N: Int,
    matmul_a_scratch: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    matmul_b_scratch: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    matmul_c_packed: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
):
    convd_impl[dtype=dtype, num_cores, tile_mode, b_transposed](
        output,
        x,
        weight,
        bias,
        M,
        K,
        N,
        matmul_a_scratch,
        matmul_b_scratch,
        matmul_c_packed,
    )
