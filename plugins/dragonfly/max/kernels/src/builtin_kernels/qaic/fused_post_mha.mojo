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
"""Dragonfly fused post-MHA kernel for GPT-2-style decoder blocks.

`fused_post_mha` runs the residual + LayerNorm + MLP (c_fc + GELU +
c_proj) + residual sequence that follows multi-head attention in a
standard transformer block, as a **single device kernel launch** that
keeps all intermediates in VTCM.

Two reasons this op exists rather than going through MAX's generic
elementwise dispatch:

1. **Correctness**: MAX's GELU lowering casts fp16 to fp32 and runs the
   tanh-based GELU math in fp32, then casts back. At SIMD width 64 the
   Hexagon HVX backend miscompiles that cast-pair pattern (see
   `gpt2_dragonfly_elementwise_hvx_slowdown.md` and
   `dragonfly_rank3_fp32_elementwise_swap_investigation.md`). The MLP step
   here uses `gelu_op` from `.elemwise`, which calls
   `tanh` directly in fp16 and avoids the buggy
   intrinsic combination.
2. **Performance**: the unfused MAX path dispatches ~6 separate kernels
   per transformer layer for residual+LN+MLP+residual; this op
   collapses them into one launch with VTCM-staged intermediates.

Registered as `fused_post_mha` via `@extensibility.register`. Called from
Python via `ops.custom(name="fused_post_mha", ...)` in the GPT-2 model.

Implementation note: the kernel composes `elemwise_multi_nsp_impl`,
`layer_norm_impl`, and `mlp_fused` as **non-inlined function calls**.
A previous attempt that inlined matmul+bias_add+GELU directly hung on
launch; keeping the MLP behind a separate function call (matching the
hand-written `MLP.fused`) avoids the issue.
"""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from ._device import DRAGONFLY
from .elemwise import elemwise_multi_nsp_impl
from .layer_norm import layer_norm_impl
from .matmul.device_adapter import matmul_scratch_sizes
from .mlp import mlp_fused
from .utils import global_barrier, DRAGONFLY_NUM_CORES

# GPT-2's `layer_norm_epsilon`. The fused GPT-2 ops take no epsilon operand.
comptime GPT2_LAYER_NORM_EPSILON: Float32 = 1e-5


# ===-----------------------------------------------------------------------===#
# Device-side kernel
# ===-----------------------------------------------------------------------===#


@inline(.never)
def fused_post_mha_kernel[
    dtype: DType, //, num_cores: Int, e: Int, i: Int
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual_in: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    mha_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    ln2_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    ln2_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    mlp_fc_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    mlp_fc_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    mlp_proj_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    mlp_proj_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    scratch_xb: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    scratch_hb: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    matmul_a_scratch: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    matmul_b_scratch: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    matmul_c_packed: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    q_len: Int,
):
    """Device-side fused post-MHA block.

    Computes: `output = (residual_in + mha_out) + MLP(LN(residual_in + mha_out))`.

    Step 1: `output = residual_in + mha_out`               (residual 1, in-place result)
    Step 2: `scratch_xb = LayerNorm(output, ln2_w, ln2_b)`
    Step 3: `scratch_xb = mlp_fused(scratch_xb)`           (uses scratch_hb internally)
    Step 4: `output += scratch_xb`                          (residual 2)

    Shape contract:
      output, residual_in, mha_out, scratch_xb:  (q_len, e)
      scratch_hb:                                (q_len, i)
      ln2_w, ln2_b:                              (e,)
      mlp_fc_w:                                  (e, i)
      mlp_fc_b:                                  (i,)
      mlp_proj_w:                                (i, e)
      mlp_proj_b:                                (e,)
    """
    # Step 1: output = residual_in + mha_out  (in-place residual 1).
    elemwise_multi_nsp_impl[dtype=dtype, SIMD[dtype, _].__add__, num_cores](
        output, residual_in, mha_out, q_len * e
    )

    comptime if num_cores != 1:
        global_barrier[num_cores]()

    # Step 2: scratch_xb = LayerNorm(output, ln2_w, ln2_b).
    layer_norm_impl[num_cores](
        output, scratch_xb, ln2_w, ln2_b, q_len, e, GPT2_LAYER_NORM_EPSILON
    )

    comptime if num_cores != 1:
        global_barrier[num_cores]()

    # Step 3: scratch_xb = mlp_fused(scratch_xb). Uses scratch_hb internally.
    mlp_fused[num_cores, e, i](
        scratch_xb,
        scratch_xb,
        mlp_fc_w,
        mlp_fc_b,
        mlp_proj_w,
        mlp_proj_b,
        scratch_hb,
        q_len,
        matmul_a_scratch,
        matmul_b_scratch,
        matmul_c_packed,
    )

    comptime if num_cores != 1:
        global_barrier[num_cores]()

    # Step 4: output += scratch_xb  (residual 2).
    elemwise_multi_nsp_impl[dtype=dtype, SIMD[dtype, _].__add__, num_cores](
        output, output, scratch_xb, q_len * e
    )


# ===-----------------------------------------------------------------------===#
# Host wrapper
# ===-----------------------------------------------------------------------===#


def fused_post_mha[
    dtype: DType, //, num_cores: Int, e: Int, i: Int
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual_in: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    mha_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    ln2_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    ln2_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    mlp_fc_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    mlp_fc_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    mlp_proj_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    mlp_proj_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    scratch_xb: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    scratch_hb: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    matmul_a_scratch: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    matmul_b_scratch: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    matmul_c_packed: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    q_len: Int,
    ctx: DeviceContext,
) raises:
    """Host wrapper: compile + enqueue the fused post-MHA kernel."""
    comptime func = fused_post_mha_kernel[dtype=dtype, num_cores, e=e, i=i]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        output,
        residual_in,
        mha_out,
        ln2_w,
        ln2_b,
        mlp_fc_w,
        mlp_fc_b,
        mlp_proj_w,
        mlp_proj_b,
        scratch_xb,
        scratch_hb,
        matmul_a_scratch,
        matmul_b_scratch,
        matmul_c_packed,
        q_len,
    )


# ===-----------------------------------------------------------------------===#
# MAX op registration
# ===-----------------------------------------------------------------------===#


@extensibility.register("fused_post_mha", DRAGONFLY)
struct FusedPostMHA:
    """Functional MAX op exposing the fused post-MHA kernel.

    Layout contract:
      residual_in, mha_out:   (B, S, E) rank-3 row-major, dtype fp16
      ln2_w, ln2_b:           (E,)      rank-1, dtype fp16
      mlp_fc_w:               (E, I)    rank-2 row-major, dtype fp16
      mlp_fc_b:               (I,)      rank-1, dtype fp16
      mlp_proj_w:             (I, E)    rank-2 row-major, dtype fp16
      mlp_proj_b:             (E,)      rank-1, dtype fp16
      output:                 (B, S, E) rank-3 row-major, dtype fp16

    Currently `B` must be 1.
    """

    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        residual_in: Some[Input & Tensor],
        mha_out: Some[Input & Tensor],
        ln2_w: Some[Input & Tensor],
        ln2_b: Some[Input & Tensor],
        mlp_fc_w: Some[Input & Tensor],
        mlp_fc_b: Some[Input & Tensor],
        mlp_proj_w: Some[Input & Tensor],
        mlp_proj_b: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime dtype = type_of(output).dtype
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(residual_in), TileTensorable)
        comptime assert conforms_to(type_of(mha_out), TileTensorable)
        comptime assert conforms_to(type_of(ln2_w), TileTensorable)
        comptime assert conforms_to(type_of(ln2_b), TileTensorable)
        comptime assert conforms_to(type_of(mlp_fc_w), TileTensorable)
        comptime assert conforms_to(type_of(mlp_fc_b), TileTensorable)
        comptime assert conforms_to(type_of(mlp_proj_w), TileTensorable)
        comptime assert conforms_to(type_of(mlp_proj_b), TileTensorable)
        comptime assert type_of(output).rank == 3
        comptime assert type_of(residual_in).rank == 3
        comptime assert type_of(residual_in).dtype == dtype
        comptime assert type_of(mha_out).rank == 3
        comptime assert type_of(mha_out).dtype == dtype
        comptime assert type_of(ln2_w).rank == 1
        comptime assert type_of(ln2_w).dtype == dtype
        comptime assert type_of(ln2_b).rank == 1
        comptime assert type_of(ln2_b).dtype == dtype
        comptime assert type_of(mlp_fc_w).rank == 2
        comptime assert type_of(mlp_fc_w).dtype == dtype
        comptime assert type_of(mlp_fc_b).rank == 1
        comptime assert type_of(mlp_fc_b).dtype == dtype
        comptime assert type_of(mlp_proj_w).rank == 2
        comptime assert type_of(mlp_proj_w).dtype == dtype
        comptime assert type_of(mlp_proj_b).rank == 1
        comptime assert type_of(mlp_proj_b).dtype == dtype
        comptime assert dtype == .float16, "fused_post_mha: fp16 only"

        var B = Int(residual_in.shape()[0].value())
        var S = Int(residual_in.shape()[1].value())

        if B != 1:
            raise Error("fused_post_mha: batch > 1 not yet supported")

        # E and I are compile-time constants matching GPT-2 small.
        comptime E_CT: Int = 768
        comptime I_CT: Int = 3072

        var scratch_xb = ctx.enqueue_create_buffer[dtype](S * E_CT)
        var scratch_hb = ctx.enqueue_create_buffer[dtype](S * I_CT)

        # Matmul a/b/c_packed scratch for the new combined-kernel matmul.
        # Sized for the worst case across both MLP matmul shapes: the up
        # projection (S, E, I) and the down projection (S, I, E). The
        # convd fused-epilogue path and its swap-AB fallback both pack
        # into these buffers, and `matmul_scratch_sizes` already accounts
        # for the swap-AB role swap.
        var s_up = matmul_scratch_sizes[dtype](
            S, E_CT, I_CT, DRAGONFLY_NUM_CORES
        )
        var s_down = matmul_scratch_sizes[dtype](
            S, I_CT, E_CT, DRAGONFLY_NUM_CORES
        )
        var a_elems = s_up[0] if s_up[0] > s_down[0] else s_down[0]
        var b_elems = s_up[1] if s_up[1] > s_down[1] else s_down[1]
        var c_elems = s_up[2] if s_up[2] > s_down[2] else s_down[2]
        var matmul_a_scratch = ctx.enqueue_create_buffer[dtype](a_elems)
        var matmul_b_scratch = ctx.enqueue_create_buffer[dtype](b_elems)
        var matmul_c_packed = ctx.enqueue_create_buffer[dtype](c_elems)

        fused_post_mha[
            dtype=dtype,
            num_cores=DRAGONFLY_NUM_CORES,
            e=E_CT,
            i=I_CT,
        ](
            output.to_tile_tensor().as_unsafe_any_origin().unsafe_ptr(),
            residual_in.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            mha_out.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            ln2_w.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            ln2_b.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            mlp_fc_w.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            mlp_fc_b.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            mlp_proj_w.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            mlp_proj_b.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            scratch_xb.unsafe_ptr().as_unsafe_any_origin(),
            scratch_hb.unsafe_ptr().as_unsafe_any_origin(),
            matmul_a_scratch.unsafe_ptr().as_unsafe_any_origin(),
            matmul_b_scratch.unsafe_ptr().as_unsafe_any_origin(),
            matmul_c_packed.unsafe_ptr().as_unsafe_any_origin(),
            S,
            ctx,
        )

        _ = scratch_xb
        _ = scratch_hb
        _ = matmul_a_scratch
        _ = matmul_b_scratch
        _ = matmul_c_packed
