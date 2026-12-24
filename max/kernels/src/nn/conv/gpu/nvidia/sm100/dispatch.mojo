# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""SM100 Conv2D dispatch for the nn conv op.

This module provides a dtype-safe dispatch function that gates SM100
conv2d kernel instantiation to supported dtypes (bf16/fp16) only.
Importing this module does NOT trigger kernel compilation -- the kernel
is only compiled when `dispatch_sm100_conv2d` is called with a supported
dtype inside a comptime if guard.
"""

from std.collections import OptionalReg
from std.math import ceildiv
from std.sys import size_of
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from max.gpu.host.nvidia import GridBlockAttributeLaunchConfig
from max.gpu.host.nvidia.tma import TensorMapSwizzle
from max.gpu.primitives.grid_controls import (
    PDL,
    PDLLevel,
    pdl_launch_attributes,
)
from layout import Coord, TensorEngine, TensorLayout, TileTensor, row_major
from linalg.utils import (
    ElementwiseComputeFn,
    ElementwiseEpilogueFn,
    no_compute_fn,
    no_epilogue_fn,
)

from .conv_config import Conv2dProblemShape


# =========================================================================
# Filter transpose kernels (no SM100 deps, safe for any dtype)
# =========================================================================


@__name(t"transpose_rscf_to_krsc_{dtype}")
def _transpose_rscf_to_krsc[
    dtype: DType,
    SrcLayoutType: TensorLayout,
    src_origin: ImmOrigin,
    SrcEngine: TensorEngine,
](
    src: TileTensor[dtype, SrcLayoutType, src_origin, Engine=SrcEngine],
    dst_ptr: MutPointer[Scalar[dtype], MutAnyOrigin],
    R: Int32,
    S: Int32,
    C: Int32,
    F: Int32,
):
    """GPU kernel: transpose filter RSCF [R,S,C,F] -> KRSC [K,R,S,C]."""
    var _R = Int(R)
    var _S = Int(S)
    var _C = Int(C)
    var _F = Int(F)
    var tid = global_idx.x

    if tid >= _R * _S * _C * _F:
        return
    var k, rem = divmod(tid, _R * _S * _C)
    var r: Int
    r, rem = divmod(rem, _S * _C)
    var s, c = divmod(rem, _C)

    with PDL():
        dst_ptr.unsafe_store(tid, src.load((r, s, c, k))[0])


@__name(t"transpose_fcrs_to_krsc_{dtype}")
def _transpose_fcrs_to_krsc[
    dtype: DType,
    SrcLayoutType: TensorLayout,
    src_origin: ImmOrigin,
    SrcEngine: TensorEngine,
](
    src: TileTensor[dtype, SrcLayoutType, src_origin, Engine=SrcEngine],
    dst_ptr: MutPointer[Scalar[dtype], MutAnyOrigin],
    F: Int32,
    C: Int32,
    R: Int32,
    S: Int32,
):
    """GPU kernel: transpose filter FCRS [F,C,R,S] -> KRSC [K,R,S,C]."""
    var _F = Int(F)
    var _C = Int(C)
    var _R = Int(R)
    var _S = Int(S)
    var tid = global_idx.x

    if tid >= _F * _C * _R * _S:
        return
    var k, rem = divmod(tid, _R * _S * _C)
    var r: Int
    r, rem = divmod(rem, _S * _C)
    var s, c = divmod(rem, _C)

    with PDL():
        dst_ptr.unsafe_store(tid, src.load((k, c, r, s))[0])


# =========================================================================
# SM100 Conv2D dispatch
# =========================================================================


@inline(.always)
def test_alignment_sm100_conv2d[
    input_type: DType, output_type: DType
](in_channels: Int, out_channels: Int) -> Bool:
    """Checks whether the input and output channel counts meet SM100 conv2d alignment requirements.

    Returns True when the input activation row is 64-byte aligned and the
    output row is 16-byte aligned, otherwise False. The output row is the
    global stride of the output (and residual) TMA descriptor, which
    `cuTensorMapEncodeTiled` rejects unless it is a multiple of 16 bytes.

    Parameters:
        input_type: Element type of the input activation tensor, used to
            compute the per-row byte width for the 64-byte alignment check.
        output_type: Element type of the output tensor, used to compute the
            per-row byte width for the 16-byte alignment check.

    Args:
        in_channels: Number of input channels per activation row.
        out_channels: Number of output channels per output row.

    Returns:
        True if both alignment constraints are satisfied, False otherwise.
    """
    return (in_channels * size_of[input_type]()) % 64 == 0 and (
        out_channels * size_of[output_type]()
    ) % 16 == 0


def use_sm100_conv2d_pair_config[
    act_type: DType
](problem: Conv2dProblemShape, ctx: DeviceContext) -> Bool:
    """Whether the general SM100 conv2d path runs `problem` on the 2-SM config.

    The 2-SM config computes a 256 x 256 tile per CTA pair and reads less
    shared memory per flop than the 1-SM 128 x 128 tile. It is faster once the
    pair tiles fill the SMs at least once (1.6-1.7x at the 128^2 to 1024^2
    VAE decoder shapes), and about 4 us slower on a launch with fewer tiles.

    Parameters:
        act_type: Element type of the activation.

    Args:
        problem: The convolution geometry.
        ctx: The device the kernel would run on.

    Returns:
        True when the 2-SM config serves `problem`.
    """
    var pair_tiles = ceildiv(problem.gemm_m(), 256) * (
        problem.out_channels // 256
    )
    return (
        problem.in_channels * size_of[act_type]() % 128 == 0
        and problem.out_channels % 256 == 0
        and 2 * pair_tiles >= ctx.default_device_info.sm_count
    )


def dispatch_sm100_conv2d[
    input_type: DType,
    filter_type: DType,
    output_type: DType,
    EpilogueFnType: ElementwiseEpilogueFn = type_of(no_epilogue_fn),
    ComputeFnType: ElementwiseComputeFn = type_of(no_compute_fn),
    //,
    filter_is_fcrs: Bool = False,
    has_residual: Bool = False,
    has_epilogue_fn: Bool = False,
    has_compute_fn: Bool = False,
](
    input: TileTensor[mut=True, input_type, address_space=.generic, ...],
    filter: TileTensor[filter_type, ...],
    output: TileTensor[mut=True, output_type, ...],
    symmetric_padding: Coord[Int, Int],
    ctx: DeviceContext,
    source_ptr: OptionalReg[
        MutPointer[Scalar[output_type], MutAnyOrigin]
    ] = None,
    beta: Float32 = 0.0,
    epilogue_fn: EpilogueFnType = no_epilogue_fn,
    compute_fn: ComputeFnType = no_compute_fn,
) raises:
    """Dispatch to SM100 structured conv2d with filter transpose.

    This function gates the SM100 kernel import behind comptime if
    on dtype, so the kernel is never compiled for unsupported dtypes.

    Parameters:
        input_type: Data type of the input activation tensor.
        filter_type: Data type of the filter weights tensor.
        output_type: Data type of the output tensor.
        EpilogueFnType: Type of `epilogue_fn` (inferred).
        ComputeFnType: Type of `compute_fn` (inferred).
        filter_is_fcrs: If True, filter is FCRS layout; otherwise RSCF.
        has_residual: If True, fuse residual add D = Conv(A,B) + beta*C.
        has_epilogue_fn: Whether `epilogue_fn` stores the output.
        has_compute_fn: Whether the kernel stores `compute_fn` of each
            output value; not supported with `has_residual`.

    Args:
        input: Input activation tensor in NHWC layout.
        filter: Filter weights tensor.
        output: Output tensor in NHWC layout.
        symmetric_padding: Symmetric padding (pad_h, pad_w) as a `Coord`.
        ctx: Device context for kernel launch.
        source_ptr: Pointer to residual source tensor C (NHWC, same shape
            as output). Only used when has_residual is True.
        beta: Residual scale factor. D = Conv(A,B) + beta*C.
        epilogue_fn: Elementwise epilogue that stores each output value,
            with coordinates in the [M, N] GEMM view of the output; ignored
            unless `has_epilogue_fn` is True.
        compute_fn: Elementwise transform of each output value, with
            coordinates in the [M, N] GEMM view of the output; ignored
            unless `has_compute_fn` is True.

    Raises:
        Error if kernel launch fails.
    """
    comptime assert input.flat_rank == 4, "input must be rank 4 (NHWC)"
    comptime assert filter.flat_rank == 4, "filter must be rank 4"
    comptime assert output.flat_rank == 4, "output must be rank 4 (NHWC)"
    comptime assert not (
        has_epilogue_fn and has_compute_fn
    ), "a store epilogue excludes the compute epilogue"
    comptime assert not (
        has_residual and has_compute_fn
    ), "the residual kernel has no compute epilogue"

    comptime if input_type == .bfloat16:
        from .conv2d import conv2d_fprop, conv2d_fprop_with_residual
        from .conv2d_column_fprop import conv2d_column_dispatch
        from .conv2d_f192_fprop import conv2d_f192_dispatch
        from .conv2d_f96_fprop import (
            conv2d_f96_fprop,
            conv2d_f96_supported,
        )
        from .conv2d_k1x5_fprop import conv2d_k1x5_dispatch
        from .conv_config import Conv2dConfig

        # Extract dimensions
        var batch = Int(input.dim[0]())
        var in_h = Int(input.dim[1]())
        var in_w = Int(input.dim[2]())
        var in_c = Int(input.dim[3]())
        var out_h = Int(output.dim[1]())
        var out_w = Int(output.dim[2]())
        var out_c = Int(output.dim[3]())

        var fh: Int
        var fw: Int

        comptime if filter_is_fcrs:
            fh = Int(filter.dim[2]())
            fw = Int(filter.dim[3]())
        else:
            fh = Int(filter.dim[0]())
            fw = Int(filter.dim[1]())

        # The 1x5 Conv1D and the 192 -> 192 channel 3x3 shapes read or pack the
        # caller's filter layout themselves, so they are tried before the
        # shared transpose below. Each fuses the residual, the storing
        # epilogue and the compute epilogue itself.
        comptime if input_type == output_type and input_type == filter_type:
            if conv2d_k1x5_dispatch[
                filter_is_fcrs,
                has_residual=has_residual,
                has_epilogue_fn=has_epilogue_fn,
                has_compute_fn=has_compute_fn,
            ](
                input,
                filter,
                output,
                symmetric_padding[0],
                symmetric_padding[1],
                ctx,
                source_ptr,
                beta,
                epilogue_fn,
                compute_fn,
            ):
                return
            if conv2d_f192_dispatch[
                filter_is_fcrs,
                has_residual=has_residual,
                has_epilogue_fn=has_epilogue_fn,
                has_compute_fn=has_compute_fn,
            ](
                input,
                filter,
                output,
                symmetric_padding[0],
                symmetric_padding[1],
                ctx,
                source_ptr,
                beta,
                epilogue_fn,
                compute_fn,
            ):
                return
            if conv2d_column_dispatch[
                filter_is_fcrs,
                has_residual=has_residual,
                has_epilogue_fn=has_epilogue_fn,
                has_compute_fn=has_compute_fn,
                nhwc_coords=False,
            ](
                input,
                filter,
                output,
                symmetric_padding[0],
                symmetric_padding[1],
                ctx,
                source_ptr,
                beta,
                epilogue_fn,
                compute_fn,
            ):
                return

        # Transpose filter to KRSC layout
        var filter_size = filter.num_elements()
        var filter_buf = ctx.enqueue_create_buffer[filter_type](filter_size)

        comptime transpose_block = 256
        var grid = ceildiv(filter_size, transpose_block)

        comptime if filter_is_fcrs:
            var F = Int(filter.dim[0]())
            var C = Int(filter.dim[1]())
            var R = Int(filter.dim[2]())
            var S = Int(filter.dim[3]())
            comptime transpose_kernel = _transpose_fcrs_to_krsc[
                filter_type,
                filter.LayoutType,
                ImmOrigin(filter.origin),
                filter.Engine,
            ]
            ctx.enqueue_function[transpose_kernel](
                filter.as_imm(),
                filter_buf.unsafe_ptr(),
                Int32(F),
                Int32(C),
                Int32(R),
                Int32(S),
                execution_config=GridBlockAttributeLaunchConfig(
                    grid_dim=grid,
                    block_dim=transpose_block,
                    attributes=pdl_launch_attributes(PDLLevel.ON),
                ),
            )
        else:
            var R = Int(filter.dim[0]())
            var S = Int(filter.dim[1]())
            var C = Int(filter.dim[2]())
            var F = Int(filter.dim[3]())
            comptime transpose_kernel = _transpose_rscf_to_krsc[
                filter_type,
                filter.LayoutType,
                ImmOrigin(filter.origin),
                filter.Engine,
            ]
            ctx.enqueue_function[transpose_kernel](
                filter.as_imm(),
                filter_buf.unsafe_ptr(),
                Int32(R),
                Int32(S),
                Int32(C),
                Int32(F),
                execution_config=GridBlockAttributeLaunchConfig(
                    grid_dim=grid,
                    block_dim=transpose_block,
                    attributes=pdl_launch_attributes(PDLLevel.ON),
                ),
            )

        # Construct problem shape and TileTensors
        var problem = Conv2dProblemShape(
            batch=batch,
            in_height=in_h,
            in_width=in_w,
            in_channels=in_c,
            out_channels=out_c,
            filter_h=fh,
            filter_w=fw,
            pad_h=symmetric_padding[0],
            pad_w=symmetric_padding[1],
        )

        var act_tt = input.reshape(row_major(batch, in_h, in_w, in_c))
        # Built from the buffer, not its address, so the scratch stays alive
        # until the convolution that reads it is enqueued.
        var filter_tt = TileTensor(
            filter_buf,
            row_major(out_c, fh, fw, in_c),
        )
        var out_tt = output.reshape(row_major(batch, out_h, out_w, out_c))

        # The 192 -> 96 channel 3x3 family has its own kernel, which fuses the
        # residual, the storing epilogue and the compute epilogue itself.
        comptime if input_type == output_type and input_type == filter_type:
            if conv2d_f96_supported[input_type](problem, ctx):
                conv2d_f96_fprop[
                    input_type,
                    has_epilogue_fn=has_epilogue_fn,
                    has_compute_fn=has_compute_fn,
                    has_residual=has_residual,
                ](
                    out_tt,
                    act_tt,
                    filter_tt,
                    problem,
                    ctx,
                    rebind[
                        OptionalReg[
                            MutPointer[Scalar[input_type], MutAnyOrigin]
                        ]
                    ](source_ptr),
                    beta,
                    epilogue_fn,
                    compute_fn,
                )
                return

        # Pick activation/filter swizzle based on C_in alignment. SWIZZLE_128B
        # requires the inner C-row to be 128B-aligned; SWIZZLE_64B relaxes that
        # to 64B (e.g. covers bf16 C_in=96 → 192 B per row). Each path
        # compiles a separately-instantiated kernel.
        var in_c_bytes = in_c * size_of[input_type]()

        @inline(.always)
        @__allow_legacy_any_origin_fields
        def _launch[
            swizzle: TensorMapSwizzle,
            num_pipeline_stages_override: Int = 0,
            pair: Bool = False,
        ]() raises {imm}:
            comptime ConfigType = Conv2dConfig[
                input_type, filter_type, output_type
            ]
            comptime config = ConfigType.default_bf16[
                swizzle=swizzle
            ]() if pair else ConfigType.default_bf16_1sm[
                swizzle=swizzle,
                num_pipeline_stages_override=num_pipeline_stages_override,
            ]()

            comptime if has_residual:
                var src_tt = TileTensor(
                    # SAFETY: set when has_residual == True
                    source_ptr.unsafe_value(),
                    row_major(batch, out_h, out_w, out_c),
                )
                conv2d_fprop_with_residual[
                    config=config,
                    has_residual=True,
                    has_epilogue_fn=has_epilogue_fn,
                ](
                    out_tt,
                    act_tt,
                    filter_tt,
                    src_tt,
                    beta,
                    problem,
                    ctx,
                    epilogue_fn,
                )
            elif has_epilogue_fn:
                conv2d_fprop[config=config](
                    out_tt, act_tt, filter_tt, problem, epilogue_fn, ctx
                )
            elif has_compute_fn:
                conv2d_fprop[config=config](
                    out_tt, act_tt, filter_tt, problem, compute_fn, ctx
                )
            else:
                conv2d_fprop[config=config](
                    out_tt, act_tt, filter_tt, problem, ctx
                )

        if use_sm100_conv2d_pair_config[input_type](problem, ctx):
            _launch[TensorMapSwizzle.SWIZZLE_128B, pair=True]()
        elif in_c_bytes % 128 == 0:
            _launch[TensorMapSwizzle.SWIZZLE_128B]()
        else:
            # Dispatch gate guarantees in_c_bytes % 64 == 0 when we reach here.
            # BK=32 (half of BK=64) makes the auto-sizer over-estimate stages
            # (e.g. bf16: predicts 13 where <=6 fit). Pin to 6 as a safe
            # override matching what the SMEM budget actually allows.
            _launch[
                TensorMapSwizzle.SWIZZLE_64B,
                num_pipeline_stages_override=6,
            ]()
