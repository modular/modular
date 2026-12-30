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

# ===-----------------------------------------------------------------------===#
# General imports
# ===-----------------------------------------------------------------------===#

"""Registers core tensor graph ops (range, copy, reshape, and related utilities)."""

from std.math import align_up, ceildiv, iota
from std.os import getenv
from std.random import seed
from std.sys.info import CompilationTarget, _accelerator_arch, size_of
import extensibility

# ===-----------------------------------------------------------------------===#
# Kernel imports
# ===-----------------------------------------------------------------------===#
from max.algorithm import elementwise
from internal_utils.fp8_utils import cast_saturating

# Re-exported, not used here: these were declared in this module before the
# registrations were split into one package per module, and the packages that
# call them must not depend on this one.
from builtin_kernels._checks import (
    _check_signal_buffer_size,
    _check_tensor_tuple,
    _partitioned_scratch_requirement,
)
from builtin_kernels._coords import _unsafe_str_to_coord
from builtin_kernels.concat_shapes import concat_shape_impl
from builtin_kernels.conv_filter_layout import (
    _layout_transform_conv_filter_from_fcrs,
    layout_transform_conv_filter_common,
    layout_transform_conv_transpose_filter_common,
)

from max.gpu.host import (
    CompletionFlag,
    DeviceBuffer,
    DeviceContext,
    DeviceContextArray,
    GridBlockLaunchConfig,
)
from layout.tile_tensor import row_major
from max.gpu.host.info import is_cpu, is_gpu
from max.gpu.primitives.grid_controls import PDLLevel, pdl_launch_config
from kv_cache.types import KVCacheStaticParams, PagedKVCacheCollection
from layout import (
    ComptimeInt,
    Coord,
    CoordLike,
    TileTensor,
    coord_to_index_list,
    flatten_leading,
    row_major,
)
from layout.coord import DynamicCoord
from nn._ragged_utils import eagle_prefill_shift_tokens
from nn.arange import arange_shape
from nn.argmaxmin import argmax
from nn.conv.conv_transpose import (
    pack_filter_shape as pack_filter_shape_conv_transpose,
)
from nn.dspine_draft_head import batched_dot_fp32
from nn.topk_per_row import topk_row_ids_gpu
from nn.fold import fold, fold_shape
from nn.gather_scatter import apply_packed_bitmask, normalize_neg_index
from nn.irfft import irfft
from nn.kv_cache import generic_get_paged_cache
from nn.chunked_qkv_rope_store import (
    chunked_qkv_rope_store_paged_ragged,
    k_rope_v_store_paged_ragged,
    rope_qkv_store_paged_ragged,
)
from nn.rope_split_store import (
    rope_split_store_paged_ragged,
    rope_split_store_paged_ragged_with_position_ids,
)
from nn.normalization import _rms_norm_impl
from nn.kv_cache_ragged import (
    generic_fused_qk_rope_bshd_paged_ragged,
    generic_fused_qkv_matmul_kv_cache_paged_ragged,
    generic_fused_qkv_matmul_kv_cache_paged_ragged_bias,
)
from nn.ihc import ihc_collapse_rms_norm, ihc_mix_gemv
from nn.ihc_fused import ihc_fused_pre
from nn.mhc import (
    hyper_connection_gates,
    mhc_post,
    mhc_post_block_size,
    mhc_post_pre,
    mhc_pre,
)
from nn.moe_indices_packed import PackedIndicesArgs, moe_indices_packed
from nn.moe_routed_experts_tp import (
    RoutedTpWorkspace,
    routed_experts_tp,
)
from linalg.swiglu_activation import get_swiglu_activation
from nn.moe_expert_ffn import moe_expert_ffn
from nn.moe import (
    eplb_remap,
    moe_create_indices,
    moe_create_indices_with_slots,
    moe_exit_act_concat,
    moe_finalize,
    moe_finalize_bounded,
    router_group_limited,
    sigmoid_gemv_group_limited_router,
    sigmoid_gemv_single_group_router,
    sink_gate_router,
    single_group_router,
    single_group_router_eplb,
    topk_router,
)
from nn.nms import non_max_suppression, non_max_suppression_shape_func
from nn.pool import max_pool, pool_shape, pool_shape_ceil
from nn.rand_normal import random_normal
from nn.rand_uniform import keyed_uniform, random_uniform
from nn.repeat_interleave import repeat_interleave, repeat_interleave_shape
from nn.roi_align import roi_align_nhwc
from nn.roi_align_gpu import roi_align_gpu
from nn.rope import rope_ragged
from nn.sampling import (
    apply_masked_penalties_to_logits,
    apply_penalties_to_logits,
    update_frequency_data,
)
from nn.split import split
from nn.topk import fused_token_sampling_cpu as _fused_token_sampling_cpu
from nn.topk import fused_token_sampling_gpu as _fused_token_sampling_gpu
from nn.argmaxmin_gpu import argmax_with_bias_gpu
from nn.topk import gumbel_sampling_fused_gpu
from nn.sampling import (
    accept_pair,
    first_rejected_index,
    topk_topp_masked_probs,
    topk_topp_sampling_from_prob,
)
from nn.toppminp import min_p_sampling as min_p_sampling_cpu
from nn.toppminp_gpu import min_p_sampling_gpu
from state_space.gated_delta_conv1d import (
    CHECKPOINTS_NONE_THREADS,
    CONV1D_TOKENS_PER_BLOCK,
    gated_delta_conv1d_checkpoints_none_gpu,
    gated_delta_conv1d_fwd_checkpoint_gpu,
    gated_delta_conv1d_fwd_gpu,
)
from state_space.gated_delta import (
    gated_delta_conv_replay_gpu,
    gated_delta_recurrence_fwd_checkpoint_gpu,
    gated_delta_recurrence_fwd_gpu,
    gated_delta_recurrence_verify_ring_gpu,
    gated_delta_recurrence_verify_ring_v2_gpu,
    gated_delta_ring_record_elements,
    gated_delta_state_fold_gpu,
)
from state_space.gated_group_rmsnorm import (
    gated_group_rmsnorm_cpu,
    gated_group_rmsnorm_gpu,
)
from state_space.mamba2_checkpoints import MAX_CHECKPOINTS, Checkpoints
from state_space.mamba2_replay_fold import mamba2_replay_fold_launch
from state_space.mamba2_ssd_chunked import (
    mamba2_ssd_chunked_fwd_inplace_gpu,
    use_chunked_ssd,
    use_mi355_ssd,
)
from state_space.mamba2_ssd_scan import (
    mamba2_ssd_chunk_scan_varlen_fwd_inplace_cpu,
    mamba2_ssd_chunk_scan_varlen_fwd_inplace_gpu_apple,
    mamba2_ssd_chunk_scan_varlen_fwd_inplace_gpu_dstate_split,
    ssd_scan_tile_channels,
    ssd_scan_tile_split,
)
from state_space.row_rule import is_mixed_launch
from state_space.varlen_causal_conv1d import (
    causal_conv1d_varlen_fwd_cpu,
    causal_conv1d_varlen_fwd_gpu,
)
from max.runtime.tracing import trace_arg
from extensibility import (
    Fused,
    Input,
    LoadAccess,
    Loadable,
    MutableInput,
    Output,
    Storable,
    StoreAccess,
    Tensor,
    TensorTuple,
    TileTensorable,
    UnsafeFusedView,
    get_kernel_simd_width,
    unsafe_fused_view,
)
from std.memory import OpaquePointer, unsafe_memcpy
from std.time import sleep
from std.logger import Logger

comptime logger = Logger()

from std.utils.static_tuple import StaticTuple
from nn.learnable_2d_interp_pos_emb import learnable_2d_interp_pos_emb
from nn.spatial_merge import spatial_merge
from nn.tpool_patch_merger import (
    tpool_patch_merger as nn_tpool_patch_merger,
)


# ===-----------------------------------------------------------------------===#
# Elementwise Kernels
# ===-----------------------------------------------------------------------===#


@extensibility.register("mo.range")
struct Range:
    """Registers the `mo.range` graph op with the graph compiler."""

    @staticmethod
    def execute[
        dtype: DType,
        _trace_name: StaticString,
    ](
        output: Some[Output & Fused & StoreAccess & Tensor],
        start: Scalar[dtype],
        stop: Scalar[dtype],
        step: Scalar[dtype],
        ctx: DeviceContext,
    ) raises:
        comptime assert type_of(output).dtype == dtype
        comptime assert type_of(output).rank == 1

        comptime assert conforms_to(type_of(output), UnsafeFusedView)
        var out_view = unsafe_fused_view(output)
        comptime assert conforms_to(type_of(out_view), Storable)

        @inline(.always)
        def body[
            width: Int, element_alignment: Int = 1
        ](index: Coord) {var start, var step, var out_view}:
            var val = start + step * iota[dtype, width](
                Scalar[dtype](coord_to_index_list(index)[0])
            )
            out_view.store[width=width, element_alignment=element_alignment](
                index, rebind[SIMD[type_of(out_view).dtype, width]](val)
            )

        elementwise[
            get_kernel_simd_width[dtype, ctx.target](),
            _trace_description=_trace_name,
        ](body, output.shape().flatten(), ctx)


@extensibility.register_shape_function("mo.range")
def range_shape[
    dtype: DType
](
    start: Scalar[dtype],
    stop: Scalar[dtype],
    step: Scalar[dtype],
) raises -> DynamicCoord[.int, 1]:
    """Computes the output shape for the `mo.range` graph op.

    Parameters:
        dtype: Element type of the range values.

    Args:
        start: First value of the range.
        stop: Exclusive upper or lower bound of the range.
        step: Spacing between consecutive values; must be non-zero.

    Returns:
        The output shape `[num_elements]` for the range tensor.
    """
    return DynamicCoord[.int, 1](arange_shape(start, stop, step))


# ===-----------------------------------------------------------------------===#
# Binary Elementwise Kernels
# ===-----------------------------------------------------------------------===#


# useful for testing --> identity op that simply copies input into output
@extensibility.register("copy")
struct Copy:
    """Registers the `copy` graph op with the graph compiler."""

    @staticmethod
    def execute(
        output: Some[Output & Fused & StoreAccess & Tensor],
        input: Some[Input & Fused & LoadAccess & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime dtype = type_of(output).dtype
        comptime assert type_of(input).dtype == dtype
        comptime assert type_of(input).rank == type_of(output).rank

        comptime assert conforms_to(type_of(input), UnsafeFusedView)
        var in_view = unsafe_fused_view(input)
        comptime assert conforms_to(type_of(in_view), Loadable)
        comptime assert conforms_to(type_of(output), UnsafeFusedView)
        var out_view = unsafe_fused_view(output)
        comptime assert conforms_to(type_of(out_view), Storable)

        @inline(.always)
        def body[
            width: Int, element_alignment: Int = 1
        ](index: Coord) {var in_view, var out_view}:
            var val = in_view.load[
                width=width, element_alignment=element_alignment
            ](index)
            out_view.store[width=width, element_alignment=element_alignment](
                index, rebind[SIMD[type_of(out_view).dtype, width]](val)
            )

        elementwise[
            get_kernel_simd_width[dtype, CompilationTarget.current()](),
            _trace_description="mogg.for_each",
        ](body, output.shape().flatten(), ctx)


@extensibility.register("nan_check_count")
struct NanCheckCountOp:
    """Counts NaN/Inf values in a floating-point tensor.

    See nn.nan_check for implementation details.
    """

    @staticmethod
    def execute[
        _trace_name: StaticString = "",
    ](
        nan_count_out: Some[Output & Tensor],
        inf_count_out: Some[Output & Tensor],
        input: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(nan_count_out), TileTensorable)
        comptime assert conforms_to(type_of(inf_count_out), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert type_of(nan_count_out).rank == 1
        comptime assert type_of(inf_count_out).rank == 1
        from builtin_kernels.nan_check import nan_check_count

        nan_check_count(
            nan_count_out.to_tile_tensor[.int32](),
            inf_count_out.to_tile_tensor[.int32](),
            input.to_tile_tensor(),
            ctx,
        )


@extensibility.register("nan_check_raise")
struct NanCheckRaiseOp:
    """Raises an error if NaN or Inf counts are non-zero.

    See nn.nan_check for implementation details.
    """

    @staticmethod
    def execute[
        _trace_name: StaticString = "",
        label: StaticString = "",
        type_str: StaticString = "",
    ](
        nan_count: Some[Input & Tensor],
        inf_count: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(nan_count), TileTensorable)
        comptime assert conforms_to(type_of(inf_count), TileTensorable)
        comptime assert type_of(nan_count).rank == 1
        comptime assert type_of(inf_count).rank == 1
        from builtin_kernels.nan_check import nan_check_raise

        nan_check_raise[label, type_str](
            nan_count.to_tile_tensor[.int32](),
            inf_count.to_tile_tensor[.int32](),
        )


# No shape function as we just directly embed the logic to check the shape
# of the 'slice' operand of the MO op directly in the kernel.


# ===-----------------------------------------------------------------------===#
# Pooling kernels
# ===-----------------------------------------------------------------------===#


@extensibility.register("mo.max_pool")
struct MaxPool:
    """Registers the `mo.max_pool` graph op with the graph compiler."""

    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        filter: Some[Input & Tensor],
        strides: Some[Input & Tensor],
        dilations: Some[Input & Tensor],
        paddings: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(filter), TileTensorable)
        comptime assert conforms_to(type_of(strides), TileTensorable)
        comptime assert conforms_to(type_of(dilations), TileTensorable)
        comptime assert conforms_to(type_of(paddings), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime int_type = type_of(filter).dtype
        comptime assert type_of(output).rank == 4
        comptime assert type_of(input).rank == 4
        max_pool(
            input.to_tile_tensor[dtype](),
            filter.to_tile_tensor[int_type](),
            strides.to_tile_tensor[int_type](),
            dilations.to_tile_tensor[int_type](),
            paddings.to_tile_tensor[int_type](),
            output.to_tile_tensor(),
            False,
            ctx,
        )


@extensibility.register_shape_function("mo.max_pool")
def max_pool_shape(
    input: Some[TileTensorable],
    filter: Some[TileTensorable],
    strides: Some[TileTensorable],
    dilations: Some[TileTensorable],
    paddings: Some[TileTensorable],
) raises -> DynamicCoord[.int, type_of(input).rank]:
    """Computes the output shape for the `mo.max_pool` graph op.

    Args:
        input: Rank-4 batched image input to the pooling operator.
        filter: One-dimensional tensor of filter sizes on the height and
            width dimensions, `(filter_h, filter_w)`.
        strides: One-dimensional tensor of strides on the height and width
            dimensions, `(stride_h, stride_w)`.
        dilations: One-dimensional tensor of dilations on the height and
            width dimensions, `(dilation_h, dilation_w)`.
        paddings: One-dimensional tensor of paddings on the height and
            width dimensions, ``(pad_h_before, pad_h_after, pad_w_before,
            pad_w_after)``.

    Returns:
        The output shape of the max pooling operation.
    """
    comptime assert type_of(input).rank == 4, "input must be rank 4"
    comptime assert type_of(filter).rank == 1, "filter must be rank 1"
    comptime assert type_of(strides).rank == 1, "strides must be rank 1"
    comptime assert type_of(dilations).rank == 1, "dilations must be rank 1"
    comptime assert type_of(paddings).rank == 1, "paddings must be rank 1"
    comptime assert (
        type_of(strides).dtype == type_of(filter).dtype
        and type_of(dilations).dtype == type_of(filter).dtype
        and type_of(paddings).dtype == type_of(filter).dtype
    ), "filter, strides, dilations, and paddings must share a dtype"
    return rebind[DynamicCoord[.int, type_of(input).rank]](
        pool_shape(
            input.to_tile_tensor(),
            filter.to_tile_tensor(),
            strides.to_tile_tensor(),
            dilations.to_tile_tensor(),
            paddings.to_tile_tensor(),
        )
    )


@extensibility.register("mo.max_pool_ceil_mode_true")
struct MaxPoolCeilModeTrue:
    """Registers the `mo.max_pool_ceil_mode_true` graph op with the graph compiler.
    """

    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        filter: Some[Input & Tensor],
        strides: Some[Input & Tensor],
        dilations: Some[Input & Tensor],
        paddings: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(filter), TileTensorable)
        comptime assert conforms_to(type_of(strides), TileTensorable)
        comptime assert conforms_to(type_of(dilations), TileTensorable)
        comptime assert conforms_to(type_of(paddings), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime int_type = type_of(filter).dtype
        comptime assert type_of(output).rank == 4
        comptime assert type_of(input).rank == 4
        max_pool(
            input.to_tile_tensor[dtype](),
            filter.to_tile_tensor[int_type](),
            strides.to_tile_tensor[int_type](),
            dilations.to_tile_tensor[int_type](),
            paddings.to_tile_tensor[int_type](),
            output.to_tile_tensor(),
            True,
            ctx,
        )


@extensibility.register_shape_function("mo.max_pool_ceil_mode_true")
def max_pool_ceil_mode_true_shape(
    input: Some[TileTensorable],
    filter: Some[TileTensorable],
    strides: Some[TileTensorable],
    dilations: Some[TileTensorable],
    paddings: Some[TileTensorable],
) raises -> DynamicCoord[.int, type_of(input).rank]:
    """Computes the output shape for the `mo.max_pool_ceil_mode_true` graph op.

    Args:
        input: Rank-4 batched image input to the pooling operator.
        filter: One-dimensional tensor of filter sizes on the height and
            width dimensions, `(filter_h, filter_w)`.
        strides: One-dimensional tensor of strides on the height and width
            dimensions, `(stride_h, stride_w)`.
        dilations: One-dimensional tensor of dilations on the height and
            width dimensions, `(dilation_h, dilation_w)`.
        paddings: One-dimensional tensor of paddings on the height and
            width dimensions, ``(pad_h_before, pad_h_after, pad_w_before,
            pad_w_after)``.

    Returns:
        The output shape of the max pooling operation with ceil mode enabled.
    """
    comptime assert type_of(input).rank == 4, "input must be rank 4"
    comptime assert type_of(filter).rank == 1, "filter must be rank 1"
    comptime assert type_of(strides).rank == 1, "strides must be rank 1"
    comptime assert type_of(dilations).rank == 1, "dilations must be rank 1"
    comptime assert type_of(paddings).rank == 1, "paddings must be rank 1"
    comptime assert (
        type_of(strides).dtype == type_of(filter).dtype
        and type_of(dilations).dtype == type_of(filter).dtype
        and type_of(paddings).dtype == type_of(filter).dtype
    ), "filter, strides, dilations, and paddings must share a dtype"
    return rebind[DynamicCoord[.int, type_of(input).rank]](
        pool_shape_ceil(
            input.to_tile_tensor(),
            filter.to_tile_tensor(),
            strides.to_tile_tensor(),
            dilations.to_tile_tensor(),
            paddings.to_tile_tensor(),
        )
    )


# ===-----------------------------------------------------------------------===#
# Non maximum suppression kernels
# ===-----------------------------------------------------------------------===#


@extensibility.register("mo.non_maximum_suppression")
struct NonMaximumSuppression:
    """Registers the `mo.non_maximum_suppression` graph op with the graph compiler.
    """

    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        boxes: Some[Input & Tensor],
        scores: Some[Input & Tensor],
        max_output_boxes_per_class: Int64,
        iou_threshold: Float32,
        score_threshold: Float32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(boxes), TileTensorable)
        comptime assert conforms_to(type_of(scores), TileTensorable)
        comptime dtype = type_of(boxes).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(boxes).rank == 3
        comptime assert type_of(scores).rank == 3
        var max_output_boxes_int = Int(max_output_boxes_per_class)
        var iou_threshold_float = iou_threshold
        var score_threshold_float = score_threshold

        non_max_suppression(
            boxes.to_tile_tensor[dtype, mut=False](),
            scores.to_tile_tensor[dtype, mut=False](),
            output.to_tile_tensor[.int64](),
            max_output_boxes_int,
            iou_threshold_float,
            score_threshold_float,
            ctx,
        )


@extensibility.register_shape_function("mo.non_maximum_suppression")
def non_maximum_suppression_shape(
    boxes: Some[TileTensorable],
    scores: Some[TileTensorable],
    max_output_boxes_per_class: Int64,
    iou_threshold: Float32,
    score_threshold: Float32,
) -> Coord[Int, Int]:
    """Computes the output shape for the `mo.non_maximum_suppression` graph op.

    Args:
        boxes: Rank-3 tensor of bounding boxes with shape
            `(batch, num_boxes, 4)` where each box is
            `[y1, x1, y2, x2]`.
        scores: Rank-3 tensor of scores with shape
            `(batch, num_classes, num_boxes)`.
        max_output_boxes_per_class: Maximum number of boxes to select per
            class.
        iou_threshold: Intersection-over-union threshold for suppression;
            boxes with IoU above this value are suppressed.
        score_threshold: Minimum score for a box to be considered; boxes
            with score below this value are filtered out.

    Returns:
        Two-element `Coord` of shape `(num_selected_boxes, 3)`.
    """
    comptime assert type_of(boxes).rank == 3, "boxes must be rank 3"
    comptime assert type_of(scores).rank == 3, "scores must be rank 3"
    comptime assert (
        type_of(scores).dtype == type_of(boxes).dtype
    ), "scores dtype must match boxes dtype"
    var max_output_boxes_int = Int(max_output_boxes_per_class)
    var iou_threshold_float = iou_threshold
    var score_threshold_float = score_threshold

    return non_max_suppression_shape_func(
        boxes.to_tile_tensor(),
        scores.to_tile_tensor().bitcast[type_of(boxes).dtype](),
        max_output_boxes_int,
        iou_threshold_float,
        score_threshold_float,
    )


# ===-----------------------------------------------------------------------===#
# ROI align kernels
# ===-----------------------------------------------------------------------===#


@extensibility.register("mo.roi_align")
struct ROIAlign:
    """Registers the `mo.roi_align` graph op with the graph compiler."""

    @staticmethod
    def execute[
        aligned: Bool,
        mode: StaticString,
    ](
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        rois: Some[Input & Tensor],
        output_height: Int64,
        output_width: Int64,
        spatial_scale: Scalar,
        sampling_ratio: Scalar,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(rois), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime assert type_of(output).rank == 4
        comptime assert type_of(input).rank == 4
        comptime assert type_of(rois).rank == 2
        comptime if ctx.target.is_cpu():
            roi_align_nhwc[aligned, mode](
                output.to_tile_tensor(),
                input.to_tile_tensor[dtype](),
                rois.to_tile_tensor[dtype](),
                Int(output_height),
                Int(output_width),
                spatial_scale,
                sampling_ratio,
            )
        elif ctx.target.is_gpu():
            roi_align_gpu[
                dtype,
                aligned,
                mode,
            ](
                output.to_tile_tensor(),
                input.to_tile_tensor[dtype](),
                rois.to_tile_tensor[dtype](),
                Int(output_height),
                Int(output_width),
                spatial_scale,
                sampling_ratio,
                ctx,
            )
        else:
            comptime assert False, "Unknown target"


@extensibility.register_shape_function("mo.roi_align")
def roi_align_shape(
    input: Some[Tensor],
    rois: Some[Tensor],
    output_height: Int64,
    output_width: Int64,
    spatial_scale: Scalar,
    sampling_ratio: Scalar,
) -> DynamicCoord[.int, 4]:
    """Computes the output shape for the `mo.roi_align` graph op.

    Args:
        input: Rank-4 batched image input in NHWC format with shape
            `(N, H, W, C)`.
        rois: Rank-2 tensor of ROI box coordinates with shape `(M, 5)`
            where each row is `(batch_idx, y0, x0, y1, x1)`.
        output_height: Pooled output height, in elements.
        output_width: Pooled output width, in elements.
        spatial_scale: Scale factor remapping ROI coordinates to input
            coordinates.
        sampling_ratio: Number of sampling points in the interpolation
            grid used to compute each pooled bin.

    Returns:
        The output shape `(num_rois, output_height, output_width, channels)`.
    """
    comptime assert type_of(input).rank == 4, "input must be rank 4"
    comptime assert type_of(rois).rank == 2, "rois must be rank 2"
    var input_shape = input.shape()
    var rois_shape = rois.shape()

    var shape = DynamicCoord[.int, 4]()
    # input shape is [N, H, W, C]
    # rois shape is [M, 5]
    # output shape is [M, output_height, output_width, C]
    shape[0] = Int(rois_shape[0])
    shape[1] = Int(output_height)
    shape[2] = Int(output_width)
    shape[3] = Int(input_shape[3])

    return shape


# ===-----------------------------------------------------------------------===#
# Repeat Interleave kernels
# ===-----------------------------------------------------------------------===#


@extensibility.register("repeat_interleave")
struct RepeatInterleave:
    """Registers the `repeat_interleave` graph op with the graph compiler."""

    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        repeats: Some[Input & Tensor],
        axis: Scalar,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(repeats), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime assert type_of(input).rank == type_of(output).rank
        comptime assert type_of(repeats).rank == 1
        comptime assert (
            axis.dtype.is_integral()
        ), "axis value must be integer type"

        repeat_interleave(
            input.to_tile_tensor[dtype](),
            repeats.to_tile_tensor(),
            Int(normalize_neg_index(axis, type_of(input).rank)),
            output.to_tile_tensor(),
            ctx,
        )


@extensibility.register_shape_function("repeat_interleave")
def repeat_interleave_kernel_shape(
    input: Some[Tensor], repeats: Some[TileTensorable], axis: Scalar
) raises -> DynamicCoord[.int, type_of(input).rank]:
    """Computes the output shape for the `repeat_interleave` graph op.

    Args:
        input: Input tensor whose `axis` dimension is expanded by the
            repeat counts.
        repeats: One-dimensional integral tensor of per-element repeat
            counts, either size 1 or equal to `input.dim(axis)`.
        axis: Axis along which elements are repeated; negative values
            index from the last dimension.

    Returns:
        The output shape with `axis` expanded by the repeat counts.
    """
    comptime assert axis.dtype.is_integral(), "axis value must be integer type"
    comptime assert type_of(repeats).rank == 1, "repeats must be rank 1"

    return rebind[DynamicCoord[.int, type_of(input).rank]](
        repeat_interleave_shape(
            input.shape(),
            repeats.to_tile_tensor(),
            Int(normalize_neg_index(axis, type_of(input).rank)),
        )
    )


# ===-----------------------------------------------------------------------===#
# Random kernels
# ===-----------------------------------------------------------------------===#


@extensibility.register("mo.random.normal")
struct RandomNormal:
    """Registers the `mo.random.normal` graph op with the graph compiler."""

    @staticmethod
    def execute(
        output: Some[Output & Fused & StoreAccess & Tensor],
        shape: Some[Input & Tensor],
        mean: Float32,
        variance: Float32,
        seed_value: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(seed_value), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime assert type_of(shape).rank == 1
        comptime assert type_of(seed_value).rank == 1

        # Project the host proxy to its access-enabled view so the closure can
        # store on the GPU lane.
        comptime assert conforms_to(type_of(output), UnsafeFusedView)
        var output_view = unsafe_fused_view(output)
        comptime assert conforms_to(type_of(output_view), Storable)

        @inline(.always)
        def output_fn[
            _width: SIMDLength
        ](coords: Coord, val: SIMD[dtype, _width]) {var output_view}:
            output_view.store[width=_width](
                coords, rebind[SIMD[type_of(output_view).dtype, _width]](val)
            )

        # The seed is read through its flat pointer; a non-pointer storage
        # policy aborts here at run time.
        random_normal(
            output.shape().flatten(),
            mean,
            variance,
            seed_value.to_tile_tensor[.uint64]()
            .as_imm()
            .unsafe_ptr()
            .unsafe_origin_cast[ImmAnyOrigin](),
            ctx,
            output_fn,
        )


@extensibility.register_shape_function("mo.random.normal")
def random_normal_shape[
    output_rank: Int,
](
    shape: Some[TileTensorable],
    mean: Scalar,
    variance: Scalar,
    seed_value: Some[Tensor],
) -> DynamicCoord[.int, output_rank]:
    """Computes the output shape for the `mo.random.normal` graph op.

    Parameters:
        output_rank: Number of dimensions of the output tensor; must equal
            the length of `shape`.

    Args:
        shape: One-dimensional tensor of output dimensions, length
            `output_rank`.
        mean: Mean of the normal distribution; does not affect the output
            shape.
        variance: Variance of the normal distribution; does not affect the
            output shape.
        seed_value: One-dimensional tensor holding the random seed; does not
            affect the output shape.

    Returns:
        The output shape specified by `shape`.
    """
    comptime assert type_of(shape).rank == 1, "shape must be rank 1"
    comptime assert type_of(seed_value).rank == 1, "seed_value must be rank 1"
    comptime assert (
        type_of(seed_value).dtype == .uint64
    ), "seed_value dtype must be uint64"
    var shape_tt = shape.to_tile_tensor()
    var unrolled_shape = DynamicCoord[.int, output_rank]()
    comptime for i in range(output_rank):
        unrolled_shape.replace_dynamic[i](Scalar[DType.int](Int(shape_tt[i])))

    return unrolled_shape


@extensibility.register("mo.random.uniform")
struct RandomUniform:
    """Registers the `mo.random.uniform` graph op with the graph compiler."""

    @staticmethod
    def execute[
        dtype: DType,
    ](
        output: Some[Output & Fused & StoreAccess & Tensor],
        shape: Some[Input & Tensor],
        lower_bound: Scalar[dtype],
        upper_bound: Scalar[dtype],
        seed_value: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(seed_value), TileTensorable)
        comptime assert type_of(output).dtype == dtype
        comptime assert type_of(shape).rank == 1
        comptime assert type_of(seed_value).rank == 1

        # Project the host proxy to its access-enabled view so the closure can
        # store on the GPU lane.
        comptime assert conforms_to(type_of(output), UnsafeFusedView)
        var output_view = unsafe_fused_view(output)
        comptime assert conforms_to(type_of(output_view), Storable)

        @inline(.always)
        def output_fn[
            _width: SIMDLength
        ](coords: Coord, val: SIMD[dtype, _width]) {var output_view}:
            output_view.store[width=_width](
                coords, rebind[SIMD[type_of(output_view).dtype, _width]](val)
            )

        # The seed is read through its flat pointer; a non-pointer storage
        # policy aborts here at run time.
        random_uniform(
            output.shape().flatten(),
            lower_bound,
            upper_bound,
            seed_value.to_tile_tensor[.uint64]()
            .as_imm()
            .unsafe_ptr()
            .unsafe_origin_cast[ImmAnyOrigin](),
            ctx,
            output_fn,
        )


@extensibility.register_shape_function("mo.random.uniform")
def random_uniform_shape[
    output_rank: Int,
](
    shape: Some[TileTensorable],
    mean: Scalar,
    variance: Scalar,
    seed_value: Some[Tensor],
) -> DynamicCoord[.int, output_rank]:
    """Computes the output shape for the `mo.random.uniform` graph op.

    Parameters:
        output_rank: Number of dimensions of the output tensor; must equal
            the length of `shape`.

    Args:
        shape: One-dimensional tensor of output dimensions, length
            `output_rank`.
        mean: Scalar parameter from the uniform op; does not affect the
            output shape.
        variance: Scalar parameter from the uniform op; does not affect the
            output shape.
        seed_value: One-dimensional tensor holding the random seed; does not
            affect the output shape.

    Returns:
        The output shape specified by `shape`.
    """
    comptime assert type_of(shape).rank == 1, "shape must be rank 1"
    comptime assert type_of(seed_value).rank == 1, "seed_value must be rank 1"
    comptime assert (
        type_of(seed_value).dtype == .uint64
    ), "seed_value dtype must be uint64"
    var shape_tt = shape.to_tile_tensor()
    assert Int(shape_tt.dim(0)) == output_rank

    var unrolled_shape = DynamicCoord[.int, output_rank]()
    comptime for i in range(output_rank):
        unrolled_shape.replace_dynamic[i](Scalar[DType.int](Int(shape_tt[i])))

    return unrolled_shape


# ===-----------------------------------------------------------------------===#
# Concat kernels
# ===-----------------------------------------------------------------------===#


# ===-----------------------------------------------------------------------===#
# Split kernels
# ===-----------------------------------------------------------------------===#


# The shape function for split is special and there is special
# handling in the graph compiler to make things work.


# In practice this is how it's done. The graph compiler has additional logic
# to properly dispatch this function.


# ===-----------------------------------------------------------------------===#
# Convolution kernels
# ===-----------------------------------------------------------------------===#


@extensibility.register("fold")
struct Fold:
    """Registers the `fold` graph op with the graph compiler."""

    @staticmethod
    def execute[
        stride_h: Int,
        stride_w: Int,
        dilation_h: Int,
        dilation_w: Int,
        padding_h: Int,
        padding_w: Int,
    ](
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        output_size: Some[Input & Tensor],
        kernel_size: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(output_size), TileTensorable)
        comptime assert conforms_to(type_of(kernel_size), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime assert type_of(output).rank == 4
        comptime assert type_of(input).rank == 3
        comptime assert (
            type_of(kernel_size).dtype.is_integral()
            and type_of(output_size).dtype.is_integral()
        ), "kernel_size and output_size must have integral type"
        # `output_size`/`kernel_size` are indexed directly as flat pointers
        # rather than as tensors; a non-pointer storage policy aborts here at
        # run time.
        var output_size_ptr = output_size.to_tile_tensor().unsafe_ptr()
        var kernel_size_ptr = kernel_size.to_tile_tensor().unsafe_ptr()
        var output_size_tuple = (
            Int(output_size_ptr[]),
            Int(output_size_ptr.unsafe_offset(1)[]),
        )
        var kernel_size_tuple = (
            Int(kernel_size_ptr[]),
            Int(kernel_size_ptr.unsafe_offset(1)[]),
        )
        var input_tensor = input.to_tile_tensor[dtype]()
        var output_tensor = output.to_tile_tensor()

        fold[
            stride=(stride_h, stride_w),
            dilation=(dilation_h, dilation_w),
            padding=(padding_h, padding_w),
        ](
            input_tensor,
            output_tensor,
            output_size_tuple,
            kernel_size_tuple,
            ctx,
        )


@extensibility.register_shape_function("fold")
def fold_kernel_shape[
    stride_h: Int,
    stride_w: Int,
    dilation_h: Int,
    dilation_w: Int,
    padding_h: Int,
    padding_w: Int,
](
    input: Some[Tensor],
    output_size: Some[TileTensorable],
    kernel_size: Some[TileTensorable],
) raises -> Coord[Int, Int, Int, Int]:
    """Computes the output shape for the `fold` graph op.

    Parameters:
        stride_h: Vertical stride of the sliding window, in elements.
        stride_w: Horizontal stride of the sliding window, in elements.
        dilation_h: Vertical dilation factor applied to the kernel.
        dilation_w: Horizontal dilation factor applied to the kernel.
        padding_h: Vertical padding applied to the output, in elements.
        padding_w: Horizontal padding applied to the output, in elements.

    Args:
        input: Three-dimensional input tensor of shape
            `(C, H * W, ...)` representing the unfolded feature map.
        output_size: One-dimensional tensor holding the output
            `(height, width)` pair.
        kernel_size: One-dimensional tensor holding the kernel
            `(height, width)` pair.

    Returns:
        The four-dimensional output shape of the folded tensor.
    """
    comptime assert type_of(input).rank == 3, "input must be rank 3"
    comptime assert type_of(output_size).rank == 1, "output_size must be rank 1"
    comptime assert type_of(kernel_size).rank == 1, "kernel_size must be rank 1"
    comptime assert (
        type_of(kernel_size).dtype.is_integral()
        and type_of(output_size).dtype.is_integral()
    ), "kernel_size and output_size must have integral type"
    var output_size_tt = output_size.to_tile_tensor()
    var kernel_size_tt = kernel_size.to_tile_tensor()
    var output_size_tuple = (Int(output_size_tt[0]), Int(output_size_tt[1]))
    var kernel_size_tuple = (Int(kernel_size_tt[0]), Int(kernel_size_tt[1]))
    return fold_shape(
        rebind[DynamicCoord[.int64, 3]](input.shape().make_dynamic[.int64]()),
        output_size_tuple,
        kernel_size_tuple,
    )


# ===-----------------------------------------------------------------------===#
# FFT kernels
# ===-----------------------------------------------------------------------===#


@extensibility.register("irfft")
struct IRFFT:
    """Registers the `irfft` graph op with the graph compiler."""

    @staticmethod
    def execute[
        n: Int,
        buffer_size_mb: Int,
    ](
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert ctx.target.is_gpu(), "only valid on GPUs"
        comptime dtype = type_of(output).dtype
        comptime assert type_of(input).rank == type_of(output).rank

        irfft(
            input.to_tile_tensor[dtype](),
            output.to_tile_tensor(),
            n,
            buffer_size_mb,
            ctx,
        )


# ===-----------------------------------------------------------------------===#


# ===-----------------------------------------------------------------------===#
# Quantization for CPU
# ===-----------------------------------------------------------------------===#

######
# Q4_0
######


######
# Q4_K
######


######
# Q6_K
######


######
# 4-bit quant GPU implementation
######


# ===----------------------------------------------------------------------===#
# KV Cache
# ===-----------------------------------------------------------------------===#


# ===-----------------------------------------------------------------------===#
# Fused QKV matmul
#
# Expected kernel name format:
# mo.fused_qkv_matmul.<padded/ragged>.paged
# ===-----------------------------------------------------------------------===#


@extensibility.register("kv_cache.chunked_qkv_rope_store.ragged.paged")
struct Struct_chunked_qkv_rope_store_ragged_paged[
    qk_head_dim: Int,
    v_head_dim: Int,
    chunk_padding: Int = 0,
    split_cache: Bool = False,
]:
    """Registers chunked QKV unpacking, partial NeoX RoPE, and paged stores.

    The execute method receives value_scale as a CPU Float32 operand and
    applies it to V before rounding to BF16.

    Parameters:
        qk_head_dim: Unpadded query and key head width.
        v_head_dim: Unpadded value head width.
        chunk_padding: Trailing projection rows to ignore in each chunk.
        split_cache: Whether each cache row packs a `qk_head_dim`-wide key
            and a `v_head_dim`-wide value, rather than K and V planes.
    """

    @inline(.always)
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        qkv: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        value_scale: Float32,
        ctx: DeviceContext,
    ) raises:
        comptime assert (
            ctx.target.is_gpu()
        ), "chunked QKV preparation requires a GPU"
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(qkv), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert type_of(output).rank == 3
        comptime assert type_of(qkv).rank == 3
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert (
            type_of(kv_blocks).dtype == DType.bfloat16
        ), "kv_blocks must be a rank-6 BF16 cache"
        var kv_collection = generic_get_paged_cache[
            v_head_size=Self.v_head_dim if Self.split_cache else -1
        ](
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        return chunked_qkv_rope_store_paged_ragged[
            qk_head_dim=Self.qk_head_dim,
            v_head_dim=Self.v_head_dim,
            chunk_padding=Self.chunk_padding,
        ](
            qkv.to_tile_tensor[.bfloat16](),
            input_row_offsets.to_tile_tensor[.uint32](),
            freqs_cis.to_tile_tensor[.bfloat16](),
            kv_collection,
            layer_idx,
            output.to_tile_tensor[.bfloat16](),
            value_scale,
            ctx,
        )


@extensibility.register("kv_cache.rope_qkv_store.ragged.paged")
struct Struct_rope_qkv_store_ragged_paged:
    """Registers head-major Q/K rotation and paged K/V stores.

    The drafter's counterpart to
    `kv_cache.chunked_qkv_rope_store.ragged.paged`: it takes the three
    projections separately, so a layer whose Q, K and V never share a buffer
    writes its cache in one launch instead of storing K raw, storing V, and
    then rotating K in place.
    """

    @inline(.always)
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        k: Some[Input & Tensor],
        v: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        value_scale: Float32,
        ctx: DeviceContext,
    ) raises:
        comptime assert ctx.target.is_gpu(), "rope QKV store requires a GPU"
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(k), TileTensorable)
        comptime assert conforms_to(type_of(v), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime assert type_of(k).rank == 3
        comptime assert type_of(v).rank == 3
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert (
            type_of(kv_blocks).dtype == DType.bfloat16
        ), "kv_blocks must be a rank-6 BF16 cache"
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        comptime freq_dtype = type_of(freqs_cis).dtype
        return rope_qkv_store_paged_ragged[freq_dtype](
            q.to_tile_tensor[.bfloat16](),
            k.to_tile_tensor[.bfloat16](),
            v.to_tile_tensor[.bfloat16](),
            input_row_offsets.to_tile_tensor[.uint32](),
            freqs_cis.to_tile_tensor(),
            kv_collection,
            layer_idx,
            output.to_tile_tensor[.bfloat16](),
            value_scale,
            ctx,
        )


@extensibility.register("kv_cache.k_rope_v_store.ragged.paged")
struct Struct_k_rope_v_store_ragged_paged:
    """Registers head-major K rotation and paged K/V stores, with no query.

    The context-writing half of `kv_cache.rope_qkv_store.ragged.paged`: a call
    that only fills a cache has no queries to rope, so this op covers a token's
    key and value heads alone. It returns nothing, the K/V planes being the
    whole of its work.
    """

    @inline(.always)
    @staticmethod
    def execute(
        k: Some[Input & Tensor],
        v: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        value_scale: Float32,
        ctx: DeviceContext,
    ) raises:
        comptime assert ctx.target.is_gpu(), "rope K/V store requires a GPU"
        comptime assert conforms_to(type_of(k), TileTensorable)
        comptime assert conforms_to(type_of(v), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert type_of(k).rank == 3
        comptime assert type_of(v).rank == 3
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert (
            type_of(kv_blocks).dtype == DType.bfloat16
        ), "kv_blocks must be a rank-6 BF16 cache"
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        comptime freq_dtype = type_of(freqs_cis).dtype
        k_rope_v_store_paged_ragged[freq_dtype](
            k.to_tile_tensor[.bfloat16](),
            v.to_tile_tensor[.bfloat16](),
            input_row_offsets.to_tile_tensor[.uint32](),
            freqs_cis.to_tile_tensor(),
            kv_collection,
            layer_idx,
            value_scale,
            ctx,
        )


@extensibility.register("kv_cache.rope_split_store.ragged.paged")
struct Struct_rope_split_store_ragged_paged[interleaved: Bool]:
    """Registers the `kv_cache.rope_split_store.ragged.paged` graph op with the graph compiler.

    Parameters:
        interleaved: Whether RoPE pairs adjacent real and imaginary
            components (real, imag, real, imag, ...) as in GGUF, rather
            than splitting them into halves (real, ..., real, imag, ...,
            imag) as in safetensors.
    """

    @inline(.always)
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        qkv: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(qkv), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime out_dtype = type_of(output).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(qkv).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        return rope_split_store_paged_ragged[
            q_out_dtype=out_dtype,
            interleaved=Self.interleaved,
        ](
            qkv.to_tile_tensor(),
            input_row_offsets.to_tile_tensor[.uint32](),
            freqs_cis.to_tile_tensor(),
            kv_collection,
            layer_idx,
            output.to_tile_tensor(),
            ctx,
        )


@extensibility.register(
    "kv_cache.rope_split_store.ragged.paged.with_position_id"
)
struct Struct_rope_split_store_ragged_paged_with_position_id[interleaved: Bool]:
    """Registers the `kv_cache.rope_split_store.ragged.paged.with_position_id` graph op with the graph compiler.

    Parameters:
        interleaved: Whether RoPE pairs adjacent real and imaginary
            components (real, imag, real, imag, ...) as in GGUF, rather
            than splitting them into halves (real, ..., real, imag, ...,
            imag) as in safetensors.
    """

    @inline(.always)
    @staticmethod
    def execute[
        mrope_section: StaticString,
    ](
        output: Some[Output & Tensor],
        qkv: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        position_ids: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(qkv), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(position_ids), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(qkv).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(position_ids).rank == 2
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )

        comptime if mrope_section == "":
            return rope_split_store_paged_ragged_with_position_ids[
                interleaved=Self.interleaved,
            ](
                qkv.to_tile_tensor(),
                input_row_offsets.to_tile_tensor[.uint32](),
                freqs_cis.to_tile_tensor(),
                kv_collection,
                position_ids.to_tile_tensor[.uint32](),
                layer_idx,
                output.to_tile_tensor(),
                ctx,
            )
        else:
            comptime mrope = _unsafe_str_to_coord[mrope_section]()
            return rope_split_store_paged_ragged_with_position_ids[
                interleaved=Self.interleaved,
                mrope_types=mrope.Ts,
                mrope_section=mrope,
            ](
                qkv.to_tile_tensor(),
                input_row_offsets.to_tile_tensor[.uint32](),
                freqs_cis.to_tile_tensor(),
                kv_collection,
                position_ids.to_tile_tensor[.uint32](),
                layer_idx,
                output.to_tile_tensor(),
                ctx,
            )


@inline(.always)
def _rms_norm_heads[
    dtype: DType,
    //,
    head_size: Int,
    epsilon: Float32,
](
    src: TileTensor[mut=False, dtype, ...],
    src_col: Int,
    dst: TileTensor[mut=True, dtype, ...],
    dst_col: Int,
    num_heads: Int,
    gamma: TileTensor[mut=False, dtype, ...],
    ctx: DeviceContext,
) raises:
    """RMS-norms `num_heads` heads starting at column `src_col` of each `src`
    row into `dst` at `dst_col`.
    """

    # FIXME: The generic tensor types lose the proof that these buffers are
    # disjoint, although every caller allocates separate source and output.
    var src_untracked = src.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
    var dst_untracked = dst.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()

    @inline(.always)
    def input_fn[
        width: Int, alignment: Int
    ](coords: Coord) {var src_untracked, var src_col} -> SIMD[dtype, width]:
        return src_untracked.load[
            width=width, alignment=alignment * size_of[dtype]()
        ](
            (
                Int(coords[0]),
                src_col + Int(coords[1]) * head_size + Int(coords[2]),
            )
        )

    @inline(.always)
    def output_fn[
        width: SIMDLength, alignment: Int
    ](coords: Coord, val: SIMD[dtype, width]) {var dst_untracked, var dst_col}:
        dst_untracked.store[alignment=alignment * size_of[dtype]()](
            (
                Int(coords[0]),
                dst_col + Int(coords[1]) * head_size + Int(coords[2]),
            ),
            val,
        )

    _rms_norm_impl[
        dtype,
        3,
        epsilon=epsilon,
        weight_offset=0.0,
        multiply_before_cast=True,
    ](
        input_fn,
        output_fn,
        Coord(Int(src.dim[0]()), num_heads, head_size),
        gamma,
        ctx,
    )


@extensibility.register("kv_cache.rope_split_store.ragged.paged.with_qk_norm")
struct Struct_rope_split_store_ragged_paged_with_qk_norm[interleaved: Bool]:
    """Registers the `kv_cache.rope_split_store.ragged.paged.with_qk_norm` graph op with the graph compiler.

    RMS-norms each Q, K and V head of `qkv` (Q and K by their gammas, V with
    no gamma), then runs `kv_cache.rope_split_store.ragged.paged` on the result.
    `qkv` is `[q|k|v]`, or `[q|k]` when `k_eq_v`, in which case V is the
    gamma-free norm of the K head.

    Parameters:
        interleaved: Whether RoPE pairs adjacent real and imaginary
            components (real, imag, real, imag, ...) as in GGUF, rather
            than splitting them into halves (real, ..., real, imag, ...,
            imag) as in safetensors.
    """

    @inline(.always)
    @staticmethod
    def execute[
        epsilon: Float32,
        k_eq_v: Bool,
    ](
        output: Some[Output & Tensor],
        qkv: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        q_gamma: Some[Input & Tensor],
        k_gamma: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(qkv), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(q_gamma), TileTensorable)
        comptime assert conforms_to(type_of(k_gamma), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime dtype = type_of(qkv).dtype
        comptime out_dtype = type_of(output).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(qkv).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(q_gamma).rank == 1
        comptime assert type_of(k_gamma).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        comptime kv_params = type_of(kv_collection).kv_params
        comptime head_size = kv_params.head_size

        var qkv_tt = qkv.to_tile_tensor()
        var output_tt = output.to_tile_tensor()
        var total_seq_len = Int(qkv_tt.dim[0]())
        if total_seq_len == 0:
            return

        var q_dim = Int(output_tt.dim[1]())
        var kv_dim = kv_params.num_heads * head_size
        var normed_dim = q_dim + 2 * kv_dim
        var normed_buf = ctx.enqueue_create_buffer[dtype](
            total_seq_len * normed_dim
        )
        var normed = TileTensor(
            normed_buf, row_major(total_seq_len, normed_dim)
        )
        var ones_buf = ctx.enqueue_create_buffer[dtype](head_size)
        # Fill through ctx, not the buffer, so a device-graph recording
        # records the fill instead of running it once on the real stream.
        ctx.enqueue_memset(ones_buf, 1)
        comptime if ctx.target.is_cpu():
            # The CPU norms below read and write host memory directly.
            ctx.synchronize()
        var ones = TileTensor(ones_buf, row_major(head_size)).as_imm()

        var src = qkv_tt.as_imm()
        _rms_norm_heads[head_size, epsilon](
            src,
            0,
            normed,
            0,
            q_dim // head_size,
            q_gamma.to_tile_tensor[dtype]().as_imm(),
            ctx,
        )
        _rms_norm_heads[head_size, epsilon](
            src,
            q_dim,
            normed,
            q_dim,
            kv_params.num_heads,
            k_gamma.to_tile_tensor[dtype]().as_imm(),
            ctx,
        )
        _rms_norm_heads[head_size, epsilon](
            src,
            q_dim if k_eq_v else q_dim + kv_dim,
            normed,
            q_dim + kv_dim,
            kv_params.num_heads,
            ones,
            ctx,
        )

        rope_split_store_paged_ragged[
            q_out_dtype=out_dtype,
            interleaved=Self.interleaved,
        ](
            normed.as_imm(),
            input_row_offsets.to_tile_tensor[.uint32](),
            freqs_cis.to_tile_tensor(),
            kv_collection,
            layer_idx,
            output_tt,
            ctx,
        )
        _ = normed_buf^
        _ = ones_buf^


# ===-----------------------------------------------------------------------===#
# Fused QK Rope Ragged
# ===-----------------------------------------------------------------------===#


# ===-----------------------------------------------------------------------===#
# RoPE Ragged
#
# Expected kernel name format:
# mo.composite.rope.ragged
# ===-----------------------------------------------------------------------===#


@extensibility.register("mo.composite.rope.ragged")
struct Struct_rope_ragged_paged[interleaved: Bool, rope_first: Bool]:
    """Registers the `mo.composite.rope.ragged` graph op with the graph compiler.

    Parameters:
        interleaved: Whether RoPE pairs adjacent real and imaginary
            components (real, imag, real, imag, ...) as in GGUF, rather
            than splitting them into halves (real, ..., real, imag, ...,
            imag) as in safetensors.
        rope_first: Whether a partial RoPE rotates the leading columns of
            each head, leaving the trailing ones to pass through, rather
            than the other way around.
    """

    @inline(.always)
    @staticmethod
    def execute(
        output: Some[Output & Fused & StoreAccess & Tensor],
        x: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        start_pos: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(start_pos), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime out_dtype = type_of(output).dtype
        comptime dtype = type_of(x).dtype
        comptime assert type_of(output).rank == 3
        comptime assert type_of(x).rank == 3
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(start_pos).rank == 1
        comptime assert type_of(freqs_cis).rank == 2

        # Project the host proxy to its access-enabled view so the closure can
        # store on the GPU lane.
        comptime assert conforms_to(type_of(output), UnsafeFusedView)
        var output_view = unsafe_fused_view(output)
        comptime assert conforms_to(type_of(output_view), Storable)

        @inline(.always)
        def description_fn() {imm} -> String:
            return String(";").join(
                Span(
                    [
                        trace_arg("output", output.shape()),
                        trace_arg("x", x.shape()),
                        trace_arg(
                            "input_row_offsets", input_row_offsets.shape()
                        ),
                        trace_arg("start_pos", start_pos.shape()),
                        trace_arg("freqs_cis", freqs_cis.shape()),
                        String(t"interleaved={Self.interleaved}"),
                        String(t"rope_first={Self.rope_first}"),
                        String(t"target={ctx.target.device_kind_label()}"),
                    ]
                )
            )

        @inline(.always)
        def output_fn[
            width: SIMDLength, alignment: Int
        ](idx: Coord, val: SIMD[dtype, width]) {var output_view} -> None:
            output_view.store[width=Int(width), element_alignment=alignment](
                idx,
                rebind[SIMD[type_of(output_view).dtype, Int(width)]](
                    cast_saturating[out_dtype](val)
                ),
            )

        var x_tensor = x.to_tile_tensor[dtype]()
        var row_offsets_tensor = input_row_offsets.to_tile_tensor[.uint32]()
        var start_tensor = start_pos.to_tile_tensor[.uint32]()
        var freqs_cis_tensor = freqs_cis.to_tile_tensor()
        comptime assert row_offsets_tensor.flat_rank == 1
        comptime assert start_tensor.flat_rank == 1
        comptime assert freqs_cis_tensor.flat_rank == 2

        rope_ragged[
            interleaved=Self.interleaved,
            rope_first=Self.rope_first,
        ](
            x_tensor,
            row_offsets_tensor,
            start_tensor,
            freqs_cis_tensor,
            ctx,
            output_fn,
        )


@extensibility.register("rope.ragged.with_position_id")
struct Struct_rope_ragged_paged_with_position_id[interleaved: Bool]:
    """Registers the `rope.ragged.with_position_id` graph op with the graph compiler.

    Parameters:
        interleaved: Whether RoPE pairs adjacent real and imaginary
            components (real, imag, real, imag, ...) as in GGUF, rather
            than splitting them into halves (real, ..., real, imag, ...,
            imag) as in safetensors.
    """

    @inline(.always)
    @staticmethod
    def execute(
        output: Some[Output & Fused & StoreAccess & Tensor],
        x: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        start_pos: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        position_ids: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(start_pos), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(position_ids), TileTensorable)
        comptime dtype = type_of(x).dtype
        comptime assert type_of(output).dtype == dtype
        comptime assert type_of(output).rank == 3
        comptime assert type_of(x).rank == 3
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(start_pos).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(position_ids).rank == 2

        # Project the host proxy to its access-enabled view so the closure can
        # store on the GPU lane.
        comptime assert conforms_to(type_of(output), UnsafeFusedView)
        var output_view = unsafe_fused_view(output)
        comptime assert conforms_to(type_of(output_view), Storable)

        @inline(.always)
        def description_fn() {imm} -> String:
            return String(";").join(
                Span(
                    [
                        trace_arg("output", output.shape()),
                        trace_arg("x", x.shape()),
                        trace_arg(
                            "input_row_offsets", input_row_offsets.shape()
                        ),
                        trace_arg("start_pos", start_pos.shape()),
                        trace_arg("freqs_cis", freqs_cis.shape()),
                        trace_arg("position_ids", position_ids.shape()),
                        String(t"interleaved={Self.interleaved}"),
                        String(t"target={ctx.target.device_kind_label()}"),
                    ]
                )
            )

        @inline(.always)
        def output_fn[
            width: SIMDLength, alignment: Int
        ](idx: Coord, val: SIMD[dtype, width]) {var output_view} -> None:
            output_view.store[width=Int(width), element_alignment=alignment](
                idx,
                rebind[SIMD[type_of(output_view).dtype, Int(width)]](val),
            )

        var x_tensor = x.to_tile_tensor[dtype]()
        var row_offsets_tensor = input_row_offsets.to_tile_tensor[.uint32]()
        var start_tensor = start_pos.to_tile_tensor[.uint32]()
        var freqs_cis_tensor = freqs_cis.to_tile_tensor()
        var position_ids_tensor = position_ids.to_tile_tensor[.uint32]()
        comptime assert row_offsets_tensor.flat_rank == 1
        comptime assert start_tensor.flat_rank == 1
        comptime assert freqs_cis_tensor.flat_rank == 2
        comptime assert position_ids_tensor.flat_rank == 2

        rope_ragged[interleaved=Self.interleaved,](
            x_tensor,
            row_offsets_tensor,
            start_tensor,
            freqs_cis_tensor,
            ctx,
            output_fn,
            position_ids=position_ids_tensor.as_unsafe_any_origin().as_imm(),
        )


# ===-----------------------------------------------------------------------===#
# MHA
#
# Expected kernel name format:
# mo.mha.<padded/ragged>.paged
# ===-----------------------------------------------------------------------===#


# ===-----------------------------------------------------------------------===#
# MLA
#
# Expected kernel name format:
# mo.mla.<prefill/decode>.ragged.paged
# ===-----------------------------------------------------------------------===#


# ===-----------------------------------------------------------------------===#
# Sparse MLA prefill (DSv3.2 absorbed shape, BF16, SM100)
#
# Wraps `mla_prefill_sparse` (the SM100 sparse prefill attention kernel). The
# kernel hardcodes the DSv3.2 absorbed/latent dims:
#   qk_depth = kv_lora_rank(512) + qk_rope_head_dim(64) = 576
#   v_depth  = kv_lora_rank(512)
#   num_q_heads = 128, num_kv_heads = 1
#
# Inputs follow the existing sparse MLA MOGG convention: the indexer emits
# logical token positions in `[0, cache_length)`; this entry point remaps them
# to physical paged-cache rows via `paged_sparse_kv_index_remap` before
# invoking the kernel.
# ===-----------------------------------------------------------------------===#


# ===-----------------------------------------------------------------------===#
# Cross attention
#
# Expected kernel name format:
# mo.cross_attention.<padded/ragged>.paged
# ===-----------------------------------------------------------------------===#


# ===-----------------------------------------------------------------------===#
# Mixture of Experts
# ===-----------------------------------------------------------------------===#


@extensibility.register("moe.create.indices")
struct Struct_moe_create_indices:
    """Registers the `moe.create.indices` graph op with the graph compiler."""

    @inline(.always)
    @staticmethod
    def execute(
        token_expert_order: Some[Output & Tensor],
        expert_start_indices: Some[Output & Tensor],
        restore_token_order: Some[Output & Tensor],
        expert_ids: Some[Output & Tensor],
        expert_usage_stats: Some[Output & Tensor],
        topk_ids: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(token_expert_order), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(
            type_of(restore_token_order), TileTensorable
        )
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime assert conforms_to(type_of(expert_usage_stats), TileTensorable)
        comptime assert conforms_to(type_of(topk_ids), TileTensorable)
        comptime assert type_of(token_expert_order).rank == 1
        comptime assert type_of(expert_start_indices).rank == 1
        comptime assert type_of(restore_token_order).rank == 1
        comptime assert type_of(expert_ids).rank == 1
        comptime assert type_of(expert_usage_stats).rank == 1
        comptime assert type_of(topk_ids).rank == 1
        moe_create_indices(
            token_expert_order.to_tile_tensor[.uint32](),
            expert_start_indices.to_tile_tensor[.uint32](),
            restore_token_order.to_tile_tensor[.uint32](),
            expert_ids.to_tile_tensor[.int32](),
            expert_usage_stats.to_tile_tensor[.uint32](),
            topk_ids.to_tile_tensor[.int32, mut=False](),
            context,
        )


@extensibility.register("moe.finalize")
struct Struct_moe_finalize:
    """Registers the `moe.finalize` graph op with the graph compiler."""

    @inline(.always)
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        down: Some[Input & Tensor],
        restore_token_order: Some[Input & Tensor],
        router_weight: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(down), TileTensorable)
        comptime assert conforms_to(
            type_of(restore_token_order), TileTensorable
        )
        comptime assert conforms_to(type_of(router_weight), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(down).rank == 2
        comptime assert type_of(restore_token_order).rank == 1
        comptime assert type_of(router_weight).rank == 2
        moe_finalize(
            output.to_tile_tensor(),
            down.to_tile_tensor[mut=False](),
            restore_token_order.to_tile_tensor[.uint32, mut=False](),
            router_weight.to_tile_tensor[mut=False](),
            context,
        )


@extensibility.register("moe.expert.ffn")
struct Struct_moe_expert_ffn:
    """Registers the `moe.expert.ffn` graph op with the graph compiler."""

    @inline(.always)
    @staticmethod
    def execute[
        activation: StaticString = "silu",
        swiglu_alpha: Float32 = 0.0,
        swiglu_limit: Float32 = 0.0,
        interleaved: Bool = False,
    ](
        output: Some[Output & Tensor],
        a: Some[Input & Tensor],
        w_gate_up: Some[Input & Tensor],
        w_down: Some[Input & Tensor],
        expert_start_indices: Some[Input & Tensor],
        expert_ids: Some[Input & Tensor],
        expert_usage_stats: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(w_gate_up), TileTensorable)
        comptime assert conforms_to(type_of(w_down), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime assert conforms_to(type_of(expert_usage_stats), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(w_gate_up).rank == 3
        comptime assert type_of(w_down).rank == 3
        comptime assert type_of(expert_start_indices).rank == 1
        comptime assert type_of(expert_ids).rank == 1
        comptime assert type_of(expert_usage_stats).rank == 1
        # The biases and the finalize operands are not read, so other operands
        # stand in for them.
        moe_expert_ffn[
            activation=get_swiglu_activation[
                activation, swiglu_alpha, swiglu_limit
            ],
            interleaved=interleaved,
            has_gate_up_bias=False,
            has_down_bias=False,
            finalize=False,
        ](
            output.to_tile_tensor(),
            a.to_tile_tensor[mut=False](),
            w_gate_up.to_tile_tensor[mut=False](),
            w_down.to_tile_tensor[mut=False](),
            w_gate_up.to_tile_tensor[mut=False](),
            w_down.to_tile_tensor[mut=False](),
            expert_start_indices.to_tile_tensor[.uint32, mut=False](),
            expert_ids.to_tile_tensor[.int32, mut=False](),
            expert_usage_stats.to_tile_tensor[.uint32, mut=False](),
            expert_start_indices.to_tile_tensor[.uint32, mut=False](),
            a.to_tile_tensor[mut=False](),
            context,
        )


@extensibility.register("moe.expert.ffn.bias")
struct Struct_moe_expert_ffn_bias:
    """Registers the `moe.expert.ffn.bias` graph op with the graph compiler."""

    @inline(.always)
    @staticmethod
    def execute[
        activation: StaticString = "silu",
        swiglu_alpha: Float32 = 0.0,
        swiglu_limit: Float32 = 0.0,
        interleaved: Bool = False,
        has_down_bias: Bool = True,
    ](
        output: Some[Output & Tensor],
        a: Some[Input & Tensor],
        w_gate_up: Some[Input & Tensor],
        w_down: Some[Input & Tensor],
        gate_up_bias: Some[Input & Tensor],
        down_bias: Some[Input & Tensor],
        expert_start_indices: Some[Input & Tensor],
        expert_ids: Some[Input & Tensor],
        expert_usage_stats: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(w_gate_up), TileTensorable)
        comptime assert conforms_to(type_of(w_down), TileTensorable)
        comptime assert conforms_to(type_of(gate_up_bias), TileTensorable)
        comptime assert conforms_to(type_of(down_bias), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime assert conforms_to(type_of(expert_usage_stats), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(w_gate_up).rank == 3
        comptime assert type_of(w_down).rank == 3
        comptime assert type_of(gate_up_bias).rank == 2
        comptime assert type_of(down_bias).rank == 2
        comptime assert type_of(expert_start_indices).rank == 1
        comptime assert type_of(expert_ids).rank == 1
        comptime assert type_of(expert_usage_stats).rank == 1
        # The finalize operands are not read, so other operands
        # stand in for them.
        # Without has_down_bias, down_bias is a stand-in that is not read.
        moe_expert_ffn[
            activation=get_swiglu_activation[
                activation, swiglu_alpha, swiglu_limit
            ],
            interleaved=interleaved,
            has_gate_up_bias=True,
            has_down_bias=has_down_bias,
            finalize=False,
        ](
            output.to_tile_tensor(),
            a.to_tile_tensor[mut=False](),
            w_gate_up.to_tile_tensor[mut=False](),
            w_down.to_tile_tensor[mut=False](),
            gate_up_bias.to_tile_tensor[mut=False](),
            down_bias.to_tile_tensor[mut=False](),
            expert_start_indices.to_tile_tensor[.uint32, mut=False](),
            expert_ids.to_tile_tensor[.int32, mut=False](),
            expert_usage_stats.to_tile_tensor[.uint32, mut=False](),
            expert_start_indices.to_tile_tensor[.uint32, mut=False](),
            a.to_tile_tensor[mut=False](),
            context,
        )


@extensibility.register("moe.expert.ffn.finalize")
struct Struct_moe_expert_ffn_finalize:
    """Registers the `moe.expert.ffn.finalize` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        activation: StaticString = "silu",
        swiglu_alpha: Float32 = 0.0,
        swiglu_limit: Float32 = 0.0,
        interleaved: Bool = False,
    ](
        output: Some[Output & Tensor],
        a: Some[Input & Tensor],
        w_gate_up: Some[Input & Tensor],
        w_down: Some[Input & Tensor],
        expert_start_indices: Some[Input & Tensor],
        expert_ids: Some[Input & Tensor],
        expert_usage_stats: Some[Input & Tensor],
        restore_token_order: Some[Input & Tensor],
        router_weight: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(w_gate_up), TileTensorable)
        comptime assert conforms_to(type_of(w_down), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime assert conforms_to(type_of(expert_usage_stats), TileTensorable)
        comptime assert conforms_to(
            type_of(restore_token_order), TileTensorable
        )
        comptime assert conforms_to(type_of(router_weight), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(w_gate_up).rank == 3
        comptime assert type_of(w_down).rank == 3
        comptime assert type_of(expert_start_indices).rank == 1
        comptime assert type_of(expert_ids).rank == 1
        comptime assert type_of(expert_usage_stats).rank == 1
        comptime assert type_of(restore_token_order).rank == 1
        comptime assert type_of(router_weight).rank == 2
        # The biases are not read, so other operands
        # stand in for them.
        moe_expert_ffn[
            activation=get_swiglu_activation[
                activation, swiglu_alpha, swiglu_limit
            ],
            interleaved=interleaved,
            has_gate_up_bias=False,
            has_down_bias=False,
            finalize=True,
        ](
            output.to_tile_tensor(),
            a.to_tile_tensor[mut=False](),
            w_gate_up.to_tile_tensor[mut=False](),
            w_down.to_tile_tensor[mut=False](),
            w_gate_up.to_tile_tensor[mut=False](),
            w_down.to_tile_tensor[mut=False](),
            expert_start_indices.to_tile_tensor[.uint32, mut=False](),
            expert_ids.to_tile_tensor[.int32, mut=False](),
            expert_usage_stats.to_tile_tensor[.uint32, mut=False](),
            restore_token_order.to_tile_tensor[.uint32, mut=False](),
            router_weight.to_tile_tensor[mut=False](),
            context,
        )


@extensibility.register("moe.expert.ffn.bias.finalize")
struct Struct_moe_expert_ffn_bias_finalize:
    """Registers the `moe.expert.ffn.bias.finalize` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        activation: StaticString = "silu",
        swiglu_alpha: Float32 = 0.0,
        swiglu_limit: Float32 = 0.0,
        interleaved: Bool = False,
        has_down_bias: Bool = True,
    ](
        output: Some[Output & Tensor],
        a: Some[Input & Tensor],
        w_gate_up: Some[Input & Tensor],
        w_down: Some[Input & Tensor],
        gate_up_bias: Some[Input & Tensor],
        down_bias: Some[Input & Tensor],
        expert_start_indices: Some[Input & Tensor],
        expert_ids: Some[Input & Tensor],
        expert_usage_stats: Some[Input & Tensor],
        restore_token_order: Some[Input & Tensor],
        router_weight: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(w_gate_up), TileTensorable)
        comptime assert conforms_to(type_of(w_down), TileTensorable)
        comptime assert conforms_to(type_of(gate_up_bias), TileTensorable)
        comptime assert conforms_to(type_of(down_bias), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime assert conforms_to(type_of(expert_usage_stats), TileTensorable)
        comptime assert conforms_to(
            type_of(restore_token_order), TileTensorable
        )
        comptime assert conforms_to(type_of(router_weight), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(w_gate_up).rank == 3
        comptime assert type_of(w_down).rank == 3
        comptime assert type_of(gate_up_bias).rank == 2
        comptime assert type_of(down_bias).rank == 2
        comptime assert type_of(expert_start_indices).rank == 1
        comptime assert type_of(expert_ids).rank == 1
        comptime assert type_of(expert_usage_stats).rank == 1
        comptime assert type_of(restore_token_order).rank == 1
        comptime assert type_of(router_weight).rank == 2
        # Without has_down_bias, down_bias is a stand-in that is not read.
        moe_expert_ffn[
            activation=get_swiglu_activation[
                activation, swiglu_alpha, swiglu_limit
            ],
            interleaved=interleaved,
            has_gate_up_bias=True,
            has_down_bias=has_down_bias,
            finalize=True,
        ](
            output.to_tile_tensor(),
            a.to_tile_tensor[mut=False](),
            w_gate_up.to_tile_tensor[mut=False](),
            w_down.to_tile_tensor[mut=False](),
            gate_up_bias.to_tile_tensor[mut=False](),
            down_bias.to_tile_tensor[mut=False](),
            expert_start_indices.to_tile_tensor[.uint32, mut=False](),
            expert_ids.to_tile_tensor[.int32, mut=False](),
            expert_usage_stats.to_tile_tensor[.uint32, mut=False](),
            restore_token_order.to_tile_tensor[.uint32, mut=False](),
            router_weight.to_tile_tensor[mut=False](),
            context,
        )


@extensibility.register("moe.exit.act.concat")
struct Struct_moe_exit_act_concat:
    """Registers the `moe.exit.act.concat` graph op with the graph compiler."""

    @inline(.always)
    @staticmethod
    def execute[
        simd_width: Int,
    ](
        output: Some[Output & Tensor],
        latent: Some[Input & Fused & LoadAccess & Tensor],
        gate_up: Some[Input & Fused & LoadAccess & Tensor],
        beta: Float32,
        linear_beta: Float32,
        context: DeviceContext,
    ) raises:
        """Writes the normed latent and the shared SiTU-and-mul beside it.

        Args:
            output: `[T, latent_cols + half_cols]`, the exit GEMM's
                activation.
            latent: `[T, latent_cols]`, the normed latent; a column slice
                of a wider tensor is read through its view.
            gate_up: `[T, 2 * half_cols]`, the shared expert's fused
                gate/up projection, gate half first.
            beta: The SiTU gate's tanh scale.
            linear_beta: The up half's soft saturation, or 0 for none.
            context: The device context.
        """
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(latent), UnsafeFusedView)
        comptime assert conforms_to(type_of(gate_up), UnsafeFusedView)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(latent).rank == 2
        comptime assert type_of(gate_up).rank == 2
        comptime assert type_of(latent).dtype == type_of(output).dtype
        comptime assert type_of(gate_up).dtype == type_of(output).dtype
        comptime dtype = type_of(output).dtype
        var latent_cols = Int(latent.shape()[1])
        var gate_cols = Int(gate_up.shape()[1])
        if gate_cols % 2 != 0:
            raise Error(
                String(
                    t"moe.exit.act.concat: the gate/up input's width must be"
                    t" even"
                )
            )
        var half_cols = gate_cols // 2
        if Int(output.shape()[1]) != latent_cols + half_cols:
            raise Error(
                String(
                    t"moe.exit.act.concat: the output is not latent_cols +"
                    t" half_cols wide"
                )
            )
        # The kernel branches on which side of `latent_cols` a vector sits,
        # so both halves must be whole vectors; a width that is not would
        # leave a vector straddling the boundary and silently overlap the
        # halves.
        if latent_cols % simd_width != 0:
            raise Error(
                String(
                    t"moe.exit.act.concat: the latent's width {latent_cols}"
                    t" is not a multiple of the SIMD width {simd_width}"
                )
            )
        if half_cols % simd_width != 0:
            raise Error(
                String(
                    t"moe.exit.act.concat: the shared half's width {half_cols}"
                    t" is not a multiple of the SIMD width {simd_width}"
                )
            )

        # Project each host proxy to its access-enabled view so the closure
        # can load on the GPU lane; a column slice of a wider tensor stays a
        # view, with no copy of its own.
        var latent_view = unsafe_fused_view(latent)
        var gate_up_view = unsafe_fused_view(gate_up)
        comptime assert conforms_to(type_of(latent_view), Loadable)
        comptime assert conforms_to(type_of(gate_up_view), Loadable)

        @inline(.always)
        def latent_fn[
            width: Int
        ](coords: Coord) {var latent_view} -> SIMD[dtype, width]:
            return rebind[SIMD[dtype, width]](
                latent_view.load[width=width](coords)
            )

        @inline(.always)
        def gate_up_fn[
            width: Int
        ](coords: Coord) {var gate_up_view} -> SIMD[dtype, width]:
            return rebind[SIMD[dtype, width]](
                gate_up_view.load[width=width](coords)
            )

        moe_exit_act_concat[dtype=dtype, simd_width=simd_width](
            output.to_tile_tensor(),
            latent_fn,
            gate_up_fn,
            latent_cols,
            half_cols,
            beta,
            linear_beta,
            context,
        )


@extensibility.register("moe.finalize.bounded")
struct Struct_moe_finalize_bounded:
    """Registers the `moe.finalize.bounded` graph op with the graph compiler."""

    @inline(.always)
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        down: Some[Input & Tensor],
        restore_token_order: Some[Input & Tensor],
        router_weight: Some[Input & Tensor],
        valid_rows: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(down), TileTensorable)
        comptime assert conforms_to(
            type_of(restore_token_order), TileTensorable
        )
        comptime assert conforms_to(type_of(router_weight), TileTensorable)
        comptime assert conforms_to(type_of(valid_rows), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(down).rank == 2
        comptime assert type_of(restore_token_order).rank == 1
        comptime assert type_of(router_weight).rank == 2
        comptime assert type_of(valid_rows).rank == 1
        moe_finalize_bounded(
            output.to_tile_tensor(),
            down.to_tile_tensor().as_imm(),
            restore_token_order.to_tile_tensor[.uint32]().as_imm(),
            router_weight.to_tile_tensor().as_imm(),
            valid_rows.to_tile_tensor[.uint32]().as_imm(),
            context,
        )


@extensibility.register("moe.router.group.limited")
struct Struct_moe_router_group_limited:
    """Registers the `moe.router.group.limited` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        n_routed_experts: Int,
        n_experts_per_tok: Int,
        n_groups: Int,
        topk_group: Int,
        norm_weights: Bool,
    ](
        expert_indices: Some[Output & Tensor],
        expert_weights: Some[Output & Tensor],
        expert_scores: Some[Input & Fused & LoadAccess & Tensor],
        expert_bias: Some[Input & Tensor],
        routed_scaling_factor: Float32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(expert_indices), TileTensorable)
        comptime assert conforms_to(type_of(expert_weights), TileTensorable)
        comptime assert conforms_to(type_of(expert_bias), TileTensorable)
        comptime scores_type = type_of(expert_scores).dtype
        comptime assert type_of(expert_indices).rank == 2
        comptime assert type_of(expert_weights).rank == 2
        comptime assert type_of(expert_scores).rank == 2
        comptime assert type_of(expert_bias).rank == 1

        # Project the host proxy to its access-enabled view so the closure can
        # load on the GPU lane.
        comptime assert conforms_to(type_of(expert_scores), UnsafeFusedView)
        var scores_view = unsafe_fused_view(expert_scores)
        comptime assert conforms_to(type_of(scores_view), Loadable)

        @inline(.always)
        def scores_input_fn[
            width: Int
        ](coords: Coord) {var scores_view} -> SIMD[scores_type, width]:
            comptime assert (
                coords.rank == 2
            ), "the expert-scores lambda contract is rank 2"
            return rebind[SIMD[scores_type, width]](
                scores_view.load[width=width](coords)
            )

        router_group_limited[
            n_routed_experts,
            n_experts_per_tok,
            n_groups,
            topk_group,
            norm_weights,
        ](
            expert_indices.to_tile_tensor[.int32](),
            expert_weights.to_tile_tensor[scores_type](),
            row_major(expert_scores.shape()),
            scores_input_fn,
            expert_bias.to_tile_tensor().as_imm(),
            routed_scaling_factor,
            context,
        )


@extensibility.register("moe.create.indices.with.scales.offset")
struct Struct_moe_create_indices_with_scales_offset:
    """Registers the `moe.create.indices.with.scales.offset` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute(
        token_expert_order: Some[Output & Tensor],
        expert_start_indices: Some[Output & Tensor],
        restore_token_order: Some[Output & Tensor],
        expert_ids: Some[Output & Tensor],
        expert_usage_stats: Some[Output & Tensor],
        scales_offset: Some[Output & Tensor],
        topk_ids: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(token_expert_order), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(
            type_of(restore_token_order), TileTensorable
        )
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime assert conforms_to(type_of(expert_usage_stats), TileTensorable)
        comptime assert conforms_to(type_of(scales_offset), TileTensorable)
        comptime assert conforms_to(type_of(topk_ids), TileTensorable)
        comptime assert type_of(token_expert_order).rank == 1
        comptime assert type_of(expert_start_indices).rank == 1
        comptime assert type_of(restore_token_order).rank == 1
        comptime assert type_of(expert_ids).rank == 1
        comptime assert type_of(expert_usage_stats).rank == 1
        comptime assert type_of(scales_offset).rank == 1
        comptime assert type_of(topk_ids).rank == 1
        # `scales_offset` is handed to the helper as a flat pointer; a
        # non-pointer storage policy aborts here at run time.
        moe_create_indices(
            token_expert_order.to_tile_tensor[.uint32](),
            expert_start_indices.to_tile_tensor[.uint32](),
            restore_token_order.to_tile_tensor[.uint32](),
            expert_ids.to_tile_tensor[.int32](),
            expert_usage_stats.to_tile_tensor[.uint32](),
            topk_ids.to_tile_tensor[.int32, mut=False](),
            context,
            scales_offset_p=scales_offset.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
        )


@extensibility.register("moe.create.indices.with.slots")
struct Struct_moe_create_indices_with_slots:
    """Registers the `moe.create.indices.with.slots` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        slot_stride: Int,
        expert_offset: Int,
        local_experts: Int,
    ](
        token_expert_order: Some[Output & Tensor],
        expert_start_indices: Some[Output & Tensor],
        restore_token_order: Some[Output & Tensor],
        expert_ids: Some[Output & Tensor],
        expert_usage_stats: Some[Output & Tensor],
        scales_offset: Some[Output & Tensor],
        slot_token: Some[Output & Tensor],
        slot_weight: Some[Output & Tensor],
        scale_slot: Some[Output & Tensor],
        topk_ids: Some[Input & Tensor],
        slot_weights: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(token_expert_order), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(
            type_of(restore_token_order), TileTensorable
        )
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime assert conforms_to(type_of(expert_usage_stats), TileTensorable)
        comptime assert conforms_to(type_of(scales_offset), TileTensorable)
        comptime assert conforms_to(type_of(slot_token), TileTensorable)
        comptime assert conforms_to(type_of(slot_weight), TileTensorable)
        comptime assert conforms_to(type_of(scale_slot), TileTensorable)
        comptime assert conforms_to(type_of(topk_ids), TileTensorable)
        comptime assert conforms_to(type_of(slot_weights), TileTensorable)
        comptime assert type_of(token_expert_order).rank == 1
        comptime assert type_of(expert_start_indices).rank == 1
        comptime assert type_of(restore_token_order).rank == 1
        comptime assert type_of(expert_ids).rank == 1
        comptime assert type_of(expert_usage_stats).rank == 1
        comptime assert type_of(scales_offset).rank == 1
        comptime assert type_of(slot_token).rank == 1
        comptime assert type_of(slot_weight).rank == 1
        comptime assert type_of(scale_slot).rank == 1
        comptime assert type_of(topk_ids).rank == 1
        comptime assert type_of(slot_weights).rank == 1
        var scale_slot_tile = scale_slot.to_tile_tensor[.int32]()
        # The slot maps are handed to the helper as flat pointers; a
        # non-pointer storage policy aborts here at run time. The helper takes
        # `slot_weights` as a mutable pointer but only reads it.
        moe_create_indices_with_slots[slot_stride](
            token_expert_order.to_tile_tensor[.uint32](),
            expert_start_indices.to_tile_tensor[.uint32](),
            restore_token_order.to_tile_tensor[.int32](),
            expert_ids.to_tile_tensor[.int32](),
            expert_usage_stats.to_tile_tensor[.uint32](),
            scales_offset.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            slot_token.to_tile_tensor[.int32]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            slot_weight.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            scale_slot_tile.as_unsafe_any_origin().unsafe_ptr(),
            Int(scale_slot_tile.dim[0]()),
            topk_ids.to_tile_tensor[.int32, mut=False](),
            slot_weights.to_tile_tensor[.float32, mut=False]()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutAnyOrigin](),
            expert_offset,
            local_experts,
            context,
        )


@extensibility.register("moe.create.indices.packed")
struct Struct_moe_create_indices_packed:
    """Registers the `moe.create.indices.packed` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        top_k: Int,
        expert_offset: Int,
        local_experts: Int,
    ](
        token_expert_order: Some[Output & Tensor],
        expert_start_indices: Some[Output & Tensor],
        restore_token_order: Some[Output & Tensor],
        expert_ids: Some[Output & Tensor],
        expert_usage_stats: Some[Output & Tensor],
        scales_offset: Some[Output & Tensor],
        weights: Some[Output & Tensor],
        routing: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(token_expert_order), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(
            type_of(restore_token_order), TileTensorable
        )
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime assert conforms_to(type_of(expert_usage_stats), TileTensorable)
        comptime assert conforms_to(type_of(scales_offset), TileTensorable)
        comptime assert conforms_to(type_of(weights), TileTensorable)
        comptime assert conforms_to(type_of(routing), TileTensorable)
        comptime assert type_of(token_expert_order).rank == 1
        comptime assert type_of(expert_start_indices).rank == 1
        comptime assert type_of(restore_token_order).rank == 1
        comptime assert type_of(expert_ids).rank == 1
        comptime assert type_of(expert_usage_stats).rank == 1
        comptime assert type_of(scales_offset).rank == 1
        comptime assert type_of(weights).rank == 2
        comptime assert type_of(routing).rank == 2
        comptime assert (
            context.target.is_gpu()
        ), "moe.create.indices.packed is GPU only"
        moe_indices_packed[top_k, local_experts](
            PackedIndicesArgs(
                tokens=Int64(routing.shape()[0].value()),
                expert_offset=Int64(expert_offset),
                routing=routing.to_tile_tensor[.float32]()
                .unsafe_ptr()
                .unsafe_mut_cast[False]()
                .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                order=token_expert_order.to_tile_tensor[.uint32]()
                .unsafe_ptr()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
                start=expert_start_indices.to_tile_tensor[.uint32]()
                .unsafe_ptr()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
                restore=restore_token_order.to_tile_tensor[.uint32]()
                .unsafe_ptr()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
                expert_ids=expert_ids.to_tile_tensor[.int32]()
                .unsafe_ptr()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
                usage=expert_usage_stats.to_tile_tensor[.uint32]()
                .unsafe_ptr()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
                scales_offset=scales_offset.to_tile_tensor[.uint32]()
                .unsafe_ptr()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
                weights=weights.to_tile_tensor[.float32]()
                .unsafe_ptr()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            ),
            context,
        )


@extensibility.register("moe.routed_experts_tp")
struct Struct_moe_routed_experts_tp:
    """Registers the `moe.routed_experts_tp` graph op with the graph compiler:
    one tensor-parallel rank's routed experts at decode,
    `nn.moe_routed_experts_tp`."""

    @inline(.always)
    @staticmethod
    def execute[
        num_experts: Int,
        top_k: Int,
        hidden: Int,
        inter: Int,
        max_tokens: Int,
    ](
        y: Some[Output & Tensor],
        x: Some[Input & Tensor],
        topk_ids: Some[Input & Tensor],
        w_gate_up: Some[Input & Tensor],
        w_down: Some[Input & Tensor],
        workspace: Some[MutableInput & Tensor],
        swiglu_limit: Float32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(y), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert conforms_to(type_of(topk_ids), TileTensorable)
        comptime assert conforms_to(type_of(w_gate_up), TileTensorable)
        comptime assert conforms_to(type_of(w_down), TileTensorable)
        comptime assert conforms_to(type_of(workspace), TileTensorable)
        comptime assert type_of(y).rank == 2
        comptime assert type_of(x).rank == 2
        comptime assert type_of(topk_ids).rank == 2
        comptime assert type_of(w_gate_up).rank == 3
        comptime assert type_of(w_down).rank == 3
        comptime assert type_of(workspace).rank == 1
        comptime assert (
            context.target.is_gpu()
        ), "moe.routed_experts_tp is GPU only"
        comptime WS = RoutedTpWorkspace[num_experts, top_k, inter]
        var tokens = Int(x.shape()[0].value())
        if Int(workspace.shape()[0].value()) < WS.bytes(max_tokens):
            raise Error(
                "moe.routed_experts_tp: the workspace holds ",
                workspace.shape()[0].value(),
                " bytes, ",
                WS.bytes(max_tokens),
                " are needed for ",
                max_tokens,
                " tokens",
            )
        routed_experts_tp[num_experts, top_k, hidden, inter](
            context,
            Int(y.to_tile_tensor[.bfloat16]().unsafe_ptr()),
            Int(x.to_tile_tensor[.bfloat16, mut=False]().unsafe_ptr()),
            Int(topk_ids.to_tile_tensor[.int32, mut=False]().unsafe_ptr()),
            tokens,
            Int(w_gate_up.to_tile_tensor[.bfloat16, mut=False]().unsafe_ptr()),
            Int(w_down.to_tile_tensor[.bfloat16, mut=False]().unsafe_ptr()),
            Int(workspace.to_tile_tensor[.uint8]().unsafe_ptr()),
            max_tokens,
            swiglu_limit,
        )


@extensibility.register("moe.single.group.router.eplb")
struct Struct_moe_single_group_router_eplb:
    """Registers the `moe.single.group.router.eplb` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        n_routed_experts: Int,
        n_experts_per_tok: Int,
        norm_weights: Bool,
        num_log: Int,
        max_replicas: Int,
        hash_decorrelate: Bool,
    ](
        expert_indices: Some[Output & Tensor],
        expert_indices_log: Some[Output & Tensor],
        expert_weights: Some[Output & Tensor],
        expert_scores: Some[Input & Fused & LoadAccess & Tensor],
        expert_bias: Some[Input & Tensor],
        logcnt: Some[Input & Tensor],
        log2phy: Some[Input & Tensor],
        layer_idx: Some[Input & Tensor],
        routed_scaling_factor: Float32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(expert_indices), TileTensorable)
        comptime assert conforms_to(type_of(expert_indices_log), TileTensorable)
        comptime assert conforms_to(type_of(expert_weights), TileTensorable)
        comptime assert conforms_to(type_of(expert_bias), TileTensorable)
        comptime assert conforms_to(type_of(logcnt), TileTensorable)
        comptime assert conforms_to(type_of(log2phy), TileTensorable)
        comptime assert conforms_to(type_of(layer_idx), TileTensorable)
        comptime scores_type = type_of(expert_scores).dtype
        comptime assert type_of(expert_indices).rank == 2
        comptime assert type_of(expert_indices_log).rank == 2
        comptime assert type_of(expert_weights).rank == 2
        comptime assert type_of(expert_scores).rank == 2
        comptime assert type_of(expert_bias).rank == 1
        comptime assert type_of(logcnt).rank == 2
        comptime assert type_of(log2phy).rank == 3
        comptime assert type_of(layer_idx).rank == 1

        # Project the host proxy to its access-enabled view so the closure can
        # load on the GPU lane.
        comptime assert conforms_to(type_of(expert_scores), UnsafeFusedView)
        var scores_view = unsafe_fused_view(expert_scores)
        comptime assert conforms_to(type_of(scores_view), Loadable)

        @inline(.always)
        def scores_input_fn[
            width: Int
        ](coords: Coord) {var scores_view} -> SIMD[scores_type, width]:
            comptime assert (
                coords.rank == 2
            ), "the expert-scores lambda contract is rank 2"
            return rebind[SIMD[scores_type, width]](
                scores_view.load[width=width](coords)
            )

        single_group_router_eplb[
            n_routed_experts,
            n_experts_per_tok,
            norm_weights=norm_weights,
            num_log=num_log,
            max_replicas=max_replicas,
            hash_decorrelate=hash_decorrelate,
        ](
            expert_indices.to_tile_tensor[.int32](),
            expert_indices_log.to_tile_tensor[.int32](),
            expert_weights.to_tile_tensor[scores_type](),
            row_major(expert_scores.shape()),
            scores_input_fn,
            expert_bias.to_tile_tensor().as_imm(),
            logcnt.to_tile_tensor[.int32]().as_imm(),
            log2phy.to_tile_tensor[.int32]().as_imm(),
            layer_idx.to_tile_tensor[.int32]().as_imm(),
            routed_scaling_factor,
            context,
        )


@extensibility.register("moe.single.group.router")
struct Struct_moe_single_group_router:
    """Registers the `moe.single.group.router` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        n_routed_experts: Int,
        n_experts_per_tok: Int,
        norm_weights: Bool,
    ](
        expert_indices: Some[Output & Tensor],
        expert_weights: Some[Output & Tensor],
        expert_scores: Some[Input & Fused & LoadAccess & Tensor],
        expert_bias: Some[Input & Tensor],
        routed_scaling_factor: Float32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(expert_indices), TileTensorable)
        comptime assert conforms_to(type_of(expert_weights), TileTensorable)
        comptime assert conforms_to(type_of(expert_bias), TileTensorable)
        comptime scores_type = type_of(expert_scores).dtype
        comptime assert type_of(expert_indices).rank == 2
        comptime assert type_of(expert_weights).rank == 2
        comptime assert type_of(expert_scores).rank == 2
        comptime assert type_of(expert_bias).rank == 1

        # Project the host proxy to its access-enabled view so the closure can
        # load on the GPU lane.
        comptime assert conforms_to(type_of(expert_scores), UnsafeFusedView)
        var scores_view = unsafe_fused_view(expert_scores)
        comptime assert conforms_to(type_of(scores_view), Loadable)

        @inline(.always)
        def scores_input_fn[
            width: Int
        ](coords: Coord) {var scores_view} -> SIMD[scores_type, width]:
            comptime assert (
                coords.rank == 2
            ), "the expert-scores lambda contract is rank 2"
            return rebind[SIMD[scores_type, width]](
                scores_view.load[width=width](coords)
            )

        single_group_router[
            n_routed_experts,
            n_experts_per_tok,
            norm_weights=norm_weights,
        ](
            expert_indices.to_tile_tensor[.int32](),
            expert_weights.to_tile_tensor[scores_type](),
            row_major(expert_scores.shape()),
            scores_input_fn,
            expert_bias.to_tile_tensor().as_imm(),
            routed_scaling_factor,
            context,
        )


@extensibility.register("moe.single.group.router.softmax")
struct Struct_moe_single_group_router_softmax:
    """Registers the `moe.single.group.router.softmax` graph op.

    The `moe.single.group.router` op on logits: each token's warp softmaxes
    its row before selecting, so no softmax launch precedes the router.
    """

    @inline(.always)
    @staticmethod
    def execute[
        n_routed_experts: Int,
        n_experts_per_tok: Int,
        norm_weights: Bool,
    ](
        expert_indices: Some[Output & Tensor],
        expert_weights: Some[Output & Tensor],
        expert_scores: Some[Input & Fused & LoadAccess & Tensor],
        expert_bias: Some[Input & Tensor],
        routed_scaling_factor: Float32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(expert_indices), TileTensorable)
        comptime assert conforms_to(type_of(expert_weights), TileTensorable)
        comptime assert conforms_to(type_of(expert_bias), TileTensorable)
        comptime scores_type = type_of(expert_scores).dtype
        comptime assert type_of(expert_indices).rank == 2
        comptime assert type_of(expert_weights).rank == 2
        comptime assert type_of(expert_scores).rank == 2
        comptime assert type_of(expert_bias).rank == 1

        # Project the host proxy to its access-enabled view so the closure can
        # load on the GPU lane.
        comptime assert conforms_to(type_of(expert_scores), UnsafeFusedView)
        var scores_view = unsafe_fused_view(expert_scores)
        comptime assert conforms_to(type_of(scores_view), Loadable)

        @inline(.always)
        def scores_input_fn[
            width: Int
        ](coords: Coord) {var scores_view} -> SIMD[scores_type, width]:
            comptime assert (
                coords.rank == 2
            ), "the expert-scores lambda contract is rank 2"
            return rebind[SIMD[scores_type, width]](
                scores_view.load[width=width](coords)
            )

        single_group_router[
            n_routed_experts,
            n_experts_per_tok,
            norm_weights=norm_weights,
            softmax_scores=True,
        ](
            expert_indices.to_tile_tensor[.int32](),
            expert_weights.to_tile_tensor[scores_type](),
            row_major(expert_scores.shape()),
            scores_input_fn,
            expert_bias.to_tile_tensor().as_imm(),
            routed_scaling_factor,
            context,
        )


@extensibility.register("moe.single.group.router.packed")
struct Struct_moe_single_group_router_packed:
    """Registers the `moe.single.group.router.packed` graph op.

    The single-group router that also writes each token's ids, as
    `scores_type`, then its weights to one `[tokens, 2 * top_k]` row of
    `packed`, the routing an allgather replicates.
    """

    @inline(.always)
    @staticmethod
    def execute[
        n_routed_experts: Int,
        n_experts_per_tok: Int,
        norm_weights: Bool,
    ](
        expert_indices: Some[Output & Tensor],
        expert_weights: Some[Output & Tensor],
        packed: Some[Output & Tensor],
        expert_scores: Some[Input & Fused & LoadAccess & Tensor],
        expert_bias: Some[Input & Tensor],
        routed_scaling_factor: Float32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(expert_indices), TileTensorable)
        comptime assert conforms_to(type_of(expert_weights), TileTensorable)
        comptime assert conforms_to(type_of(packed), TileTensorable)
        comptime assert conforms_to(type_of(expert_bias), TileTensorable)
        comptime scores_type = type_of(expert_scores).dtype
        comptime assert type_of(expert_indices).rank == 2
        comptime assert type_of(expert_weights).rank == 2
        comptime assert type_of(packed).rank == 2
        comptime assert type_of(expert_scores).rank == 2
        comptime assert type_of(expert_bias).rank == 1
        comptime assert type_of(expert_weights).dtype == scores_type
        comptime assert type_of(packed).dtype == scores_type

        # Project the host proxy to its access-enabled view so the closure can
        # load on the GPU lane.
        comptime assert conforms_to(type_of(expert_scores), UnsafeFusedView)
        var scores_view = unsafe_fused_view(expert_scores)
        comptime assert conforms_to(type_of(scores_view), Loadable)

        @inline(.always)
        def scores_input_fn[
            width: Int
        ](coords: Coord) {var scores_view} -> SIMD[scores_type, width]:
            comptime assert (
                coords.rank == 2
            ), "the expert-scores lambda contract is rank 2"
            return rebind[SIMD[scores_type, width]](
                scores_view.load[width=width](coords)
            )

        single_group_router[
            n_routed_experts,
            n_experts_per_tok,
            norm_weights=norm_weights,
            packed=True,
        ](
            expert_indices.to_tile_tensor[.int32](),
            expert_weights.to_tile_tensor[scores_type](),
            row_major(expert_scores.shape()),
            scores_input_fn,
            expert_bias.to_tile_tensor().as_imm(),
            routed_scaling_factor,
            context,
            packed.to_tile_tensor[scores_type]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
        )


@extensibility.register("moe.single.group.router.image.bias")
struct Struct_moe_single_group_router_image_bias:
    """Registers the `moe.single.group.router.image.bias` graph op.

    The single-group router selecting with `image_bias` for tokens whose id
    is `image_token_id` and with `expert_bias` for the rest.
    """

    @inline(.always)
    @staticmethod
    def execute[
        n_routed_experts: Int,
        n_experts_per_tok: Int,
        norm_weights: Bool,
        image_token_id: Int,
    ](
        expert_indices: Some[Output & Tensor],
        expert_weights: Some[Output & Tensor],
        expert_scores: Some[Input & Fused & LoadAccess & Tensor],
        expert_bias: Some[Input & Tensor],
        image_bias: Some[Input & Tensor],
        token_ids: Some[Input & Tensor],
        routed_scaling_factor: Float32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(expert_indices), TileTensorable)
        comptime assert conforms_to(type_of(expert_weights), TileTensorable)
        comptime assert conforms_to(type_of(expert_bias), TileTensorable)
        comptime assert conforms_to(type_of(image_bias), TileTensorable)
        comptime assert conforms_to(type_of(token_ids), TileTensorable)
        comptime scores_type = type_of(expert_scores).dtype
        comptime bias_type = type_of(expert_bias).dtype
        comptime assert type_of(expert_indices).rank == 2
        comptime assert type_of(expert_weights).rank == 2
        comptime assert type_of(expert_scores).rank == 2
        comptime assert type_of(expert_bias).rank == 1
        comptime assert type_of(image_bias).rank == 1
        comptime assert type_of(token_ids).rank == 1

        # Project the host proxy to its access-enabled view so the closure can
        # load on the GPU lane.
        comptime assert conforms_to(type_of(expert_scores), UnsafeFusedView)
        var scores_view = unsafe_fused_view(expert_scores)
        comptime assert conforms_to(type_of(scores_view), Loadable)

        @inline(.always)
        def scores_input_fn[
            width: Int
        ](coords: Coord) {var scores_view} -> SIMD[scores_type, width]:
            comptime assert (
                coords.rank == 2
            ), "the expert-scores lambda contract is rank 2"
            return rebind[SIMD[scores_type, width]](
                scores_view.load[width=width](coords)
            )

        single_group_router[
            n_routed_experts,
            n_experts_per_tok,
            norm_weights=norm_weights,
        ](
            expert_indices.to_tile_tensor[.int32](),
            expert_weights.to_tile_tensor[scores_type](),
            row_major(expert_scores.shape()),
            scores_input_fn,
            expert_bias.to_tile_tensor[bias_type]().as_imm(),
            image_bias.to_tile_tensor[bias_type]().as_imm(),
            token_ids.to_tile_tensor().as_imm(),
            Int64(image_token_id),
            routed_scaling_factor,
            context,
        )


@extensibility.register("moe.sigmoid.gemv.single.group.router")
struct Struct_moe_sigmoid_gemv_single_group_router:
    """Registers the `moe.sigmoid.gemv.single.group.router` graph op.

    Fuses the router GEMV and sigmoid into the single-group router.
    """

    @inline(.always)
    @staticmethod
    def execute[
        n_routed_experts: Int,
        n_experts_per_tok: Int,
        norm_weights: Bool,
    ](
        expert_indices: Some[Output & Tensor],
        expert_weights: Some[Output & Tensor],
        hidden: Some[Input & Tensor],
        gate_weight: Some[Input & Tensor],
        expert_bias: Some[Input & Tensor],
        routed_scaling_factor: Float32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(expert_indices), TileTensorable)
        comptime assert conforms_to(type_of(expert_weights), TileTensorable)
        comptime assert conforms_to(type_of(hidden), TileTensorable)
        comptime assert conforms_to(type_of(gate_weight), TileTensorable)
        comptime assert conforms_to(type_of(expert_bias), TileTensorable)
        comptime assert type_of(expert_indices).rank == 2
        comptime assert type_of(expert_weights).rank == 2
        comptime assert type_of(hidden).rank == 2
        comptime assert type_of(gate_weight).rank == 2
        comptime assert type_of(expert_bias).rank == 1
        sigmoid_gemv_single_group_router[
            n_routed_experts,
            n_experts_per_tok,
            norm_weights=norm_weights,
        ](
            expert_indices.to_tile_tensor[.int32](),
            expert_weights.to_tile_tensor(),
            hidden.to_tile_tensor[mut=False](),
            gate_weight.to_tile_tensor[mut=False](),
            expert_bias.to_tile_tensor[mut=False](),
            routed_scaling_factor,
            context,
        )


@extensibility.register("moe.sigmoid.gemv.group.limited.router.packed")
struct Struct_moe_sigmoid_gemv_group_limited_router_packed:
    """Registers the `moe.sigmoid.gemv.group.limited.router.packed` graph op.

    Fuses the router GEMV and sigmoid into the group-limited router, which
    also writes each token's ids, as the weight dtype, then its weights to
    one `[tokens, 2 * top_k]` row of `packed`.
    """

    @inline(.always)
    @staticmethod
    def execute[
        n_routed_experts: Int,
        n_experts_per_tok: Int,
        n_groups: Int,
        topk_group: Int,
        norm_weights: Bool,
    ](
        expert_indices: Some[Output & Tensor],
        expert_weights: Some[Output & Tensor],
        packed: Some[Output & Tensor],
        hidden: Some[Input & Tensor],
        gate_weight: Some[Input & Tensor],
        expert_bias: Some[Input & Tensor],
        routed_scaling_factor: Float32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(expert_indices), TileTensorable)
        comptime assert conforms_to(type_of(expert_weights), TileTensorable)
        comptime assert conforms_to(type_of(packed), TileTensorable)
        comptime assert conforms_to(type_of(hidden), TileTensorable)
        comptime assert conforms_to(type_of(gate_weight), TileTensorable)
        comptime assert conforms_to(type_of(expert_bias), TileTensorable)
        comptime weight_type = type_of(expert_weights).dtype
        comptime assert type_of(expert_indices).rank == 2
        comptime assert type_of(expert_weights).rank == 2
        comptime assert type_of(packed).rank == 2
        comptime assert type_of(hidden).rank == 2
        comptime assert type_of(gate_weight).rank == 2
        comptime assert type_of(expert_bias).rank == 1
        comptime assert type_of(packed).dtype == weight_type
        sigmoid_gemv_group_limited_router[
            n_routed_experts,
            n_experts_per_tok,
            n_groups,
            topk_group,
            norm_weights=norm_weights,
            packed=True,
        ](
            expert_indices.to_tile_tensor[.int32](),
            expert_weights.to_tile_tensor(),
            hidden.to_tile_tensor[mut=False](),
            gate_weight.to_tile_tensor[weight_type, mut=False](),
            expert_bias.to_tile_tensor[mut=False](),
            routed_scaling_factor,
            context,
            packed.to_tile_tensor[weight_type]()
            .unsafe_ptr()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        )


@extensibility.register("moe.sink.gate.router")
struct Struct_moe_sink_gate_router:
    """Registers the `moe.sink.gate.router` graph op with the graph compiler."""

    @inline(.always)
    @staticmethod
    def execute[
        n_routed_experts: Int,
        n_experts_per_tok: Int,
        n_shared_experts: Int,
    ](
        expert_indices: Some[Output & Tensor],
        expert_weights: Some[Output & Tensor],
        sink_weights: Some[Output & Tensor],
        logits: Some[Input & Tensor],
        expert_bias: Some[Input & Tensor],
        global_scale: Some[Input & Tensor],
        route_scale: Float32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(expert_indices), TileTensorable)
        comptime assert conforms_to(type_of(expert_weights), TileTensorable)
        comptime assert conforms_to(type_of(sink_weights), TileTensorable)
        comptime assert conforms_to(type_of(logits), TileTensorable)
        comptime assert conforms_to(type_of(expert_bias), TileTensorable)
        comptime assert conforms_to(type_of(global_scale), TileTensorable)
        comptime dtype = type_of(expert_weights).dtype
        comptime assert type_of(expert_indices).rank == 2
        comptime assert type_of(expert_weights).rank == 2
        comptime assert type_of(sink_weights).rank == 2
        comptime assert type_of(logits).rank == 2
        comptime assert type_of(expert_bias).rank == 1
        comptime assert type_of(global_scale).rank == 1
        sink_gate_router[
            n_routed_experts,
            n_experts_per_tok,
            n_shared_experts,
        ](
            expert_indices.to_tile_tensor[.int32](),
            expert_weights.to_tile_tensor(),
            sink_weights.to_tile_tensor[dtype](),
            logits.to_tile_tensor[dtype, mut=False](),
            expert_bias.to_tile_tensor[mut=False](),
            global_scale.to_tile_tensor[.float32, mut=False](),
            route_scale,
            context,
        )


@extensibility.register("moe.topk.router")
struct Struct_moe_topk_router:
    """Registers the `moe.topk.router` graph op with the graph compiler."""

    @inline(.always)
    @staticmethod
    def execute[
        n_routed_experts: Int,
        n_experts_per_tok: Int,
        scoring: StaticString,
        norm_weights: Bool,
    ](
        expert_indices: Some[Output & Tensor],
        expert_weights: Some[Output & Tensor],
        logits: Some[Input & Tensor],
        expert_bias: Some[Input & Tensor],
        expert_scale: Some[Input & Tensor],
        routed_scaling_factor: Float32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(expert_indices), TileTensorable)
        comptime assert conforms_to(type_of(expert_weights), TileTensorable)
        comptime assert conforms_to(type_of(logits), TileTensorable)
        comptime assert conforms_to(type_of(expert_bias), TileTensorable)
        comptime assert conforms_to(type_of(expert_scale), TileTensorable)
        comptime dtype = type_of(expert_weights).dtype
        comptime assert type_of(expert_indices).rank == 2
        comptime assert type_of(expert_weights).rank == 2
        comptime assert type_of(logits).rank == 2
        comptime assert type_of(expert_bias).rank == 1
        comptime assert type_of(expert_scale).rank == 1
        topk_router[
            n_routed_experts,
            n_experts_per_tok,
            scoring,
            norm_weights,
        ](
            expert_indices.to_tile_tensor[.int32](),
            expert_weights.to_tile_tensor(),
            logits.to_tile_tensor[dtype, mut=False](),
            expert_bias.to_tile_tensor[mut=False](),
            expert_scale.to_tile_tensor[mut=False](),
            routed_scaling_factor,
            context,
        )


@extensibility.register("moe.eplb.remap")
struct Struct_moe_eplb_remap:
    """Registers the `moe.eplb.remap` graph op with the graph compiler."""

    @inline(.always)
    @staticmethod
    def execute[
        num_log: Int,
        max_replicas: Int,
        K: Int,
        hash_decorrelate: Bool,
    ](
        phy_idx: Some[Output & Tensor],
        router_idx: Some[Input & Tensor],
        logcnt: Some[Input & Tensor],
        log2phy: Some[Input & Tensor],
        layer_idx: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(phy_idx), TileTensorable)
        comptime assert conforms_to(type_of(router_idx), TileTensorable)
        comptime assert conforms_to(type_of(logcnt), TileTensorable)
        comptime assert conforms_to(type_of(log2phy), TileTensorable)
        comptime assert conforms_to(type_of(layer_idx), TileTensorable)
        comptime assert type_of(phy_idx).rank == 2
        comptime assert type_of(router_idx).rank == 2
        comptime assert type_of(logcnt).rank == 2
        comptime assert type_of(log2phy).rank == 3
        comptime assert type_of(layer_idx).rank == 1
        eplb_remap[
            num_log=num_log,
            max_replicas=max_replicas,
            K=K,
            hash_decorrelate=hash_decorrelate,
        ](
            phy_idx.to_tile_tensor[.int32](),
            router_idx.to_tile_tensor[.int32, mut=False](),
            logcnt.to_tile_tensor[.int32, mut=False](),
            log2phy.to_tile_tensor[.int32, mut=False](),
            layer_idx.to_tile_tensor[.int32, mut=False](),
            context,
        )


# ===-----------------------------------------------------------------------===#
# Manifold-Constrained Hyper-Connections
# ===-----------------------------------------------------------------------===#


@extensibility.register("hyper_connection.gates")
struct Struct_hyper_connection_gates:
    """Registers the `hyper_connection.gates` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        hc_mult: Int,
        hc_sinkhorn_iters: Int,
    ](
        pre: Some[Output & Tensor],
        post: Some[Output & Tensor],
        comb: Some[Output & Tensor],
        hc_proj: Some[Input & Tensor],
        pre_post_comb_b: Some[Input & Tensor],
        pre_post_comb_scale: Some[Input & Tensor],
        hc_eps: Float32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(pre), TileTensorable)
        comptime assert conforms_to(type_of(post), TileTensorable)
        comptime assert conforms_to(type_of(comb), TileTensorable)
        comptime assert conforms_to(type_of(hc_proj), TileTensorable)
        comptime assert conforms_to(type_of(pre_post_comb_b), TileTensorable)
        comptime assert conforms_to(
            type_of(pre_post_comb_scale), TileTensorable
        )
        comptime assert type_of(pre).rank == 2
        comptime assert type_of(post).rank == 2
        comptime assert type_of(comb).rank == 2
        comptime assert type_of(hc_proj).rank == 2
        comptime assert type_of(pre_post_comb_b).rank == 1
        comptime assert type_of(pre_post_comb_scale).rank == 1
        hyper_connection_gates[
            hc_mult=hc_mult,
            hc_sinkhorn_iters=hc_sinkhorn_iters,
        ](
            pre.to_tile_tensor[.float32](),
            post.to_tile_tensor[.float32](),
            comb.to_tile_tensor[.float32](),
            hc_proj.to_tile_tensor[.float32, mut=False](),
            pre_post_comb_b.to_tile_tensor[.float32, mut=False](),
            pre_post_comb_scale.to_tile_tensor[.float32, mut=False](),
            hc_eps,
            context,
        )


@extensibility.register("hyper_connection.ihc.mix_gemv")
struct Struct_ihc_mix_gemv:
    """Registers the `hyper_connection.ihc.mix_gemv` graph op with the graph
    compiler."""

    @inline(.always)
    @staticmethod
    def execute[
        k: Int,
        num_mix: Int,
    ](
        partials: Some[Output & Tensor],
        streams: Some[Input & Tensor],
        weight: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(partials), TileTensorable)
        comptime assert conforms_to(type_of(streams), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime assert type_of(partials).rank == 3
        comptime assert type_of(streams).rank == 2
        comptime assert type_of(weight).rank == 2
        ihc_mix_gemv[k=k, num_mix=num_mix](
            partials.to_tile_tensor[.float32](),
            streams.to_tile_tensor[.bfloat16, mut=False](),
            weight.to_tile_tensor[.float32, mut=False](),
            context,
        )


@extensibility.register("hyper_connection.ihc.collapse_rms_norm")
struct Struct_ihc_collapse_rms_norm:
    """Registers the `hyper_connection.ihc.collapse_rms_norm` graph op with the graph
    compiler."""

    @inline(.always)
    @staticmethod
    def execute[
        hc_mult: Int,
        num_mix: Int,
        num_splits: Int,
        hidden: Int,
    ](
        output: Some[Output & Tensor],
        gates: Some[Output & Tensor],
        streams: Some[Input & Tensor],
        partials: Some[Input & Tensor],
        base: Some[Input & Tensor],
        scale: Some[Input & Tensor],
        gamma: Some[Input & Tensor],
        hc_magnitude: Float32,
        hc_eps: Float32,
        streams_eps: Float32,
        norm_eps: Float32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(gates), TileTensorable)
        comptime assert conforms_to(type_of(streams), TileTensorable)
        comptime assert conforms_to(type_of(partials), TileTensorable)
        comptime assert conforms_to(type_of(base), TileTensorable)
        comptime assert conforms_to(type_of(scale), TileTensorable)
        comptime assert conforms_to(type_of(gamma), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(gates).rank == 2
        comptime assert type_of(streams).rank == 3
        comptime assert type_of(partials).rank == 3
        comptime assert type_of(base).rank == 1
        comptime assert type_of(scale).rank == 1
        comptime assert type_of(gamma).rank == 1
        ihc_collapse_rms_norm[
            hc_mult=hc_mult,
            num_mix=num_mix,
            num_splits=num_splits,
            hidden=hidden,
        ](
            output.to_tile_tensor[dtype](),
            gates.to_tile_tensor[.float32](),
            streams.to_tile_tensor[dtype, mut=False](),
            partials.to_tile_tensor[.float32, mut=False](),
            base.to_tile_tensor[.float32, mut=False](),
            scale.to_tile_tensor[.float32, mut=False](),
            gamma.to_tile_tensor[dtype, mut=False](),
            hc_magnitude,
            hc_eps,
            streams_eps,
            norm_eps,
            context,
        )


@extensibility.register("hyper_connection.ihc.pre_fused")
struct Struct_ihc_pre_fused:
    """Registers the `hyper_connection.ihc.pre_fused` graph op with the graph
    compiler: an iHC pre site in one launch, `nn.ihc_fused`."""

    @inline(.always)
    @staticmethod
    def execute[
        hidden: Int,
        num_mix: Int,
    ](
        normed: Some[Output & Tensor],
        gates: Some[Output & Tensor],
        streams: Some[Input & Tensor],
        weight: Some[Input & Tensor],
        base: Some[Input & Tensor],
        scale: Some[Input & Tensor],
        gamma: Some[Input & Tensor],
        hc_magnitude: Float32,
        hc_eps: Float32,
        rms_eps: Float32,
        norm_eps: Float32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(normed), TileTensorable)
        comptime assert conforms_to(type_of(gates), TileTensorable)
        comptime assert conforms_to(type_of(streams), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime assert conforms_to(type_of(base), TileTensorable)
        comptime assert conforms_to(type_of(scale), TileTensorable)
        comptime assert conforms_to(type_of(gamma), TileTensorable)
        comptime assert type_of(normed).rank == 2
        comptime assert type_of(gates).rank == 2
        comptime assert type_of(streams).rank == 3
        comptime assert type_of(weight).rank == 2
        comptime assert type_of(base).rank == 1
        comptime assert type_of(scale).rank == 1
        comptime assert type_of(gamma).rank == 1
        # Without the write-back the kernel reads none of `y`, `prev_gates`
        # and `new_streams`; operands of the right types stand in.
        ihc_fused_pre[hidden, num_mix, False](
            normed.to_tile_tensor[.bfloat16](),
            normed.to_tile_tensor[.bfloat16](),
            gates.to_tile_tensor[.float32](),
            streams.to_tile_tensor[.bfloat16, mut=False](),
            streams.to_tile_tensor[.bfloat16, mut=False](),
            weight.to_tile_tensor[.float32, mut=False](),
            weight.to_tile_tensor[.float32, mut=False](),
            base.to_tile_tensor[.float32, mut=False](),
            scale.to_tile_tensor[.float32, mut=False](),
            gamma.to_tile_tensor[.bfloat16, mut=False](),
            hc_magnitude,
            hc_eps,
            rms_eps,
            norm_eps,
            context,
        )


@extensibility.register("hyper_connection.ihc.pre_write_back")
struct Struct_ihc_pre_write_back:
    """Registers the `hyper_connection.ihc.pre_write_back` graph op with the
    graph compiler: the previous site's write-back and an iHC pre site in one
    launch, `nn.ihc_fused`."""

    @inline(.always)
    @staticmethod
    def execute[
        hidden: Int,
        num_mix: Int,
    ](
        new_streams: Some[Output & Tensor],
        normed: Some[Output & Tensor],
        gates: Some[Output & Tensor],
        streams: Some[Input & Tensor],
        y: Some[Input & Tensor],
        prev_gates: Some[Input & Tensor],
        weight: Some[Input & Tensor],
        base: Some[Input & Tensor],
        scale: Some[Input & Tensor],
        gamma: Some[Input & Tensor],
        hc_magnitude: Float32,
        hc_eps: Float32,
        rms_eps: Float32,
        norm_eps: Float32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(new_streams), TileTensorable)
        comptime assert conforms_to(type_of(normed), TileTensorable)
        comptime assert conforms_to(type_of(gates), TileTensorable)
        comptime assert conforms_to(type_of(streams), TileTensorable)
        comptime assert conforms_to(type_of(y), TileTensorable)
        comptime assert conforms_to(type_of(prev_gates), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime assert conforms_to(type_of(base), TileTensorable)
        comptime assert conforms_to(type_of(scale), TileTensorable)
        comptime assert conforms_to(type_of(gamma), TileTensorable)
        comptime assert type_of(new_streams).rank == 3
        comptime assert type_of(normed).rank == 2
        comptime assert type_of(gates).rank == 2
        comptime assert type_of(streams).rank == 3
        comptime assert type_of(y).rank == 2
        comptime assert type_of(prev_gates).rank == 2
        comptime assert type_of(weight).rank == 2
        comptime assert type_of(base).rank == 1
        comptime assert type_of(scale).rank == 1
        comptime assert type_of(gamma).rank == 1
        ihc_fused_pre[hidden, num_mix, True](
            new_streams.to_tile_tensor[.bfloat16](),
            normed.to_tile_tensor[.bfloat16](),
            gates.to_tile_tensor[.float32](),
            streams.to_tile_tensor[.bfloat16, mut=False](),
            y.to_tile_tensor[.bfloat16, mut=False](),
            prev_gates.to_tile_tensor[.float32, mut=False](),
            weight.to_tile_tensor[.float32, mut=False](),
            base.to_tile_tensor[.float32, mut=False](),
            scale.to_tile_tensor[.float32, mut=False](),
            gamma.to_tile_tensor[.bfloat16, mut=False](),
            hc_magnitude,
            hc_eps,
            rms_eps,
            norm_eps,
            context,
        )


@extensibility.register("hyper_connection.mhc.pre")
struct Struct_mhc_pre:
    """Registers the `hyper_connection.mhc.pre` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        hc_mult: Int,
        hidden_size: Int,
        hc_sinkhorn_iters: Int,
        has_norm: Bool,
    ](
        post: Some[Output & Tensor],
        comb: Some[Output & Tensor],
        collapsed: Some[Output & Tensor],
        pre: Some[Output & Tensor],
        streams: Some[Input & Tensor],
        hc_fn: Some[Input & Tensor],
        base: Some[Input & Tensor],
        scale: Some[Input & Tensor],
        gamma: Some[Input & Tensor],
        rms_eps: Float32,
        hc_eps: Float32,
        norm_eps: Float32,
        context: DeviceContext,
    ) raises:
        # The projection issues CDNA4-only MFMA; callers gate on
        # `mhc_pre_supports`.
        comptime assert (
            _accelerator_arch() == "amdgpu:gfx950"
        ), "hyper_connection.mhc.pre requires gfx950"
        comptime assert conforms_to(type_of(post), TileTensorable)
        comptime assert conforms_to(type_of(comb), TileTensorable)
        comptime assert conforms_to(type_of(collapsed), TileTensorable)
        comptime assert conforms_to(type_of(pre), TileTensorable)
        comptime assert conforms_to(type_of(streams), TileTensorable)
        comptime assert conforms_to(type_of(hc_fn), TileTensorable)
        comptime assert conforms_to(type_of(base), TileTensorable)
        comptime assert conforms_to(type_of(scale), TileTensorable)
        comptime assert conforms_to(type_of(gamma), TileTensorable)
        comptime dtype = type_of(collapsed).dtype
        comptime assert type_of(post).rank == 2
        comptime assert type_of(comb).rank == 3
        comptime assert type_of(collapsed).rank == 2
        comptime assert type_of(pre).rank == 2
        comptime assert type_of(streams).rank == 3
        comptime assert type_of(hc_fn).rank == 2
        comptime assert type_of(base).rank == 1
        comptime assert type_of(scale).rank == 1
        comptime assert type_of(gamma).rank == 1
        mhc_pre[
            hc_mult=hc_mult,
            hidden_size=hidden_size,
            hc_sinkhorn_iters=hc_sinkhorn_iters,
            has_norm=has_norm,
        ](
            post.to_tile_tensor[.float32](),
            comb.to_tile_tensor[.float32](),
            collapsed.to_tile_tensor(),
            pre.to_tile_tensor[.float32](),
            streams.to_tile_tensor[dtype]().as_imm(),
            hc_fn.to_tile_tensor().as_imm(),
            base.to_tile_tensor[.float32]().as_imm(),
            scale.to_tile_tensor[.float32]().as_imm(),
            gamma.to_tile_tensor[dtype]().as_imm(),
            rms_eps,
            hc_eps,
            norm_eps,
            context,
        )


@extensibility.register("hyper_connection.mhc.post")
struct Struct_mhc_post:
    """Registers the `hyper_connection.mhc.post` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        hc_mult: Int,
        hidden_size: Int,
    ](
        output: Some[Output & Tensor],
        streams: Some[Input & Tensor],
        y: Some[Input & Tensor],
        post: Some[Input & Tensor],
        comb: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(streams), TileTensorable)
        comptime assert conforms_to(type_of(y), TileTensorable)
        comptime assert conforms_to(type_of(post), TileTensorable)
        comptime assert conforms_to(type_of(comb), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime assert type_of(output).rank == 3
        comptime assert type_of(streams).rank == 3
        comptime assert type_of(y).rank == 2
        comptime assert type_of(post).rank == 2
        comptime assert type_of(comb).rank == 3
        mhc_post[
            hc_mult=hc_mult,
            hidden_size=hidden_size,
            block_size=mhc_post_block_size[dtype, hidden_size](),
        ](
            output.to_tile_tensor(),
            streams.to_tile_tensor[dtype, mut=False](),
            y.to_tile_tensor[dtype, mut=False](),
            post.to_tile_tensor[.float32, mut=False](),
            comb.to_tile_tensor[.float32, mut=False](),
            context,
        )


@extensibility.register("hyper_connection.mhc.post_pre")
struct Struct_mhc_post_pre:
    """Registers the `hyper_connection.mhc.post_pre` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        hc_mult: Int,
        hidden_size: Int,
        hc_sinkhorn_iters: Int,
        has_norm: Bool,
    ](
        output: Some[Output & Tensor],
        post: Some[Output & Tensor],
        comb: Some[Output & Tensor],
        collapsed: Some[Output & Tensor],
        pre: Some[Output & Tensor],
        streams: Some[Input & Tensor],
        y: Some[Input & Tensor],
        post_prev: Some[Input & Tensor],
        comb_prev: Some[Input & Tensor],
        hc_fn: Some[Input & Tensor],
        base: Some[Input & Tensor],
        scale: Some[Input & Tensor],
        gamma: Some[Input & Tensor],
        rms_eps: Float32,
        hc_eps: Float32,
        norm_eps: Float32,
        context: DeviceContext,
    ) raises:
        # Callers gate on `mhc_pre_supports`: the projection issues
        # CDNA4-only MFMA.
        comptime assert (
            _accelerator_arch() == "amdgpu:gfx950"
        ), "hyper_connection.mhc.post_pre requires gfx950"
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(post), TileTensorable)
        comptime assert conforms_to(type_of(comb), TileTensorable)
        comptime assert conforms_to(type_of(collapsed), TileTensorable)
        comptime assert conforms_to(type_of(pre), TileTensorable)
        comptime assert conforms_to(type_of(streams), TileTensorable)
        comptime assert conforms_to(type_of(y), TileTensorable)
        comptime assert conforms_to(type_of(post_prev), TileTensorable)
        comptime assert conforms_to(type_of(comb_prev), TileTensorable)
        comptime assert conforms_to(type_of(hc_fn), TileTensorable)
        comptime assert conforms_to(type_of(base), TileTensorable)
        comptime assert conforms_to(type_of(scale), TileTensorable)
        comptime assert conforms_to(type_of(gamma), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime assert type_of(output).rank == 3
        comptime assert type_of(post).rank == 2
        comptime assert type_of(comb).rank == 3
        comptime assert type_of(collapsed).rank == 2
        comptime assert type_of(pre).rank == 2
        comptime assert type_of(streams).rank == 3
        comptime assert type_of(y).rank == 2
        comptime assert type_of(post_prev).rank == 2
        comptime assert type_of(comb_prev).rank == 3
        comptime assert type_of(hc_fn).rank == 2
        comptime assert type_of(base).rank == 1
        comptime assert type_of(scale).rank == 1
        comptime assert type_of(gamma).rank == 1
        mhc_post_pre[
            hc_mult=hc_mult,
            hidden_size=hidden_size,
            hc_sinkhorn_iters=hc_sinkhorn_iters,
            has_norm=has_norm,
        ](
            output.to_tile_tensor(),
            post.to_tile_tensor[.float32](),
            comb.to_tile_tensor[.float32](),
            collapsed.to_tile_tensor[dtype](),
            pre.to_tile_tensor[.float32](),
            streams.to_tile_tensor[dtype]().as_imm(),
            y.to_tile_tensor[dtype]().as_imm(),
            post_prev.to_tile_tensor[.float32]().as_imm(),
            comb_prev.to_tile_tensor[.float32]().as_imm(),
            hc_fn.to_tile_tensor().as_imm(),
            base.to_tile_tensor[.float32]().as_imm(),
            scale.to_tile_tensor[.float32]().as_imm(),
            gamma.to_tile_tensor[dtype]().as_imm(),
            rms_eps,
            hc_eps,
            norm_eps,
            context,
        )


# ===-----------------------------------------------------------------------===#
# KV Cache Store
#
# Expected kernel name format:
# mo.kv_cache.store.paged.<ragged/padded>
# ===-----------------------------------------------------------------------===#


# ===-----------------------------------------------------------------------===#
# LayoutTransforms
# ===-----------------------------------------------------------------------===#


# TODO(GEX-1492): use filter_rank+1 instead of packed_filter_rank


@extensibility.register("pack_conv_transpose_filter_shape")
struct PackConvTransposeFilterShape:
    """Registers the `pack_conv_transpose_filter_shape` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute(
        filter_buf: Some[Input & Tensor],
    ) raises:
        comptime assert conforms_to(type_of(filter_buf), TileTensorable)
        raise Error("Only meant to be used for shape function!")


@extensibility.register_shape_function("pack_conv_transpose_filter_shape")
def pack_conv_transpose_filter_shape_shape(
    filter_buf: Some[TileTensorable],
) -> DynamicCoord[.int, type_of(filter_buf).rank + 1]:
    """Computes the output shape for the `pack_conv_transpose_filter_shape` graph op.

    Args:
        filter_buf: Input transposed-convolution filter tensor whose packed
            output shape is computed.
    """
    return rebind[DynamicCoord[.int, type_of(filter_buf).rank + 1]](
        pack_filter_shape_conv_transpose(filter_buf.to_tile_tensor(), 1)
    )


# Wrapper that take `num_groups` as a parameter.
# This is required unti `mo.layout.transform` passes `num_groups` as a runtime
# value.


# Note: These FCRS/FCQRS kernels are currently unused — the compiler
# transposes FCRS to RSCF in PatternFusion before packing, so only the
# RSCF kernels above are invoked. Kept as fallback; can be removed in cleanup.


# ===-----------------------------------------------------------------------===#
# RMSNorm
#
# Expected kernel name format:
# mo.rms_norm_kv_cache.<padded/ragged>.paged
# ===-----------------------------------------------------------------------===#


# ===-----------------------------------------------------------------------===#
# Matmul KV cache
#
# Expected kernel name format:
# kv_cache.kv_matmul.ragged.paged
# ===-----------------------------------------------------------------------===#


# ===-----------------------------------------------------------------------===#
# Matmul K cache
#
# Expected kernel name format:
# kv_cache.k_matmul.ragged.paged
# ===-----------------------------------------------------------------------===#


# ===-----------------------------------------------------------------------===#
# Sampling Operations
# ===-----------------------------------------------------------------------===#


@extensibility.register("sampler.fused_token_sampling")
struct Struct_fused_token_sampling:
    """Registers the `sampler.fused_token_sampling` graph op with the graph compiler.

    Its `deterministic` parameter (defaults to `True`) selects the GPU
    sampler's deterministic path; see `topk_topp_sampling_from_prob`. The CPU
    sampler ignores it.
    """

    @inline(.always)
    @staticmethod
    def execute[
        _trace_name: StaticString,
        deterministic: Bool = True,
    ](
        out_idxs: Some[Output & Tensor],
        K: Some[Input & Tensor],
        max_k: Scalar,
        temperature: Some[Input & Tensor],
        top_p: Some[Input & Tensor],
        min_top_p: Float32,
        min_p: Some[Input & Tensor],
        seed: Some[Input & Tensor],
        input: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(out_idxs), TileTensorable)
        comptime assert conforms_to(type_of(K), TileTensorable)
        comptime assert conforms_to(type_of(temperature), TileTensorable)
        comptime assert conforms_to(type_of(top_p), TileTensorable)
        comptime assert conforms_to(type_of(min_p), TileTensorable)
        comptime assert conforms_to(type_of(seed), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime rank = type_of(out_idxs).rank
        comptime assert type_of(K).rank == 1
        comptime assert type_of(temperature).rank == 1
        comptime assert type_of(top_p).rank == 1
        comptime assert type_of(min_p).rank == 1
        comptime assert type_of(min_p).dtype == DType.float32
        comptime assert type_of(seed).rank == 1
        comptime assert type_of(input).rank == rank

        comptime if ctx.target.is_cpu():
            # When top_k == 1, argmax is equivalent to our topk_fused_sampling with k == 1
            # However, switching to just using our topk_fused_sampling leads to a -37% perf
            # drop in q4_k benchmarking for llama 3.
            if max_k == 1:
                argmax(
                    input.to_tile_tensor(),
                    rank - 1,
                    out_idxs.to_tile_tensor(),
                    Optional(ctx.assert_cpu_target()),
                )
                return
            _fused_token_sampling_cpu(
                Int(max_k),
                input.to_tile_tensor(),
                out_idxs.to_tile_tensor(),
                k=K.to_tile_tensor[.int64]().as_unsafe_any_origin().as_imm(),
                temperature=temperature.to_tile_tensor[.float32]()
                .as_unsafe_any_origin()
                .as_imm(),
                top_p=top_p.to_tile_tensor[.float32]()
                .as_unsafe_any_origin()
                .as_imm(),
                seed=seed.to_tile_tensor[.uint64]()
                .as_unsafe_any_origin()
                .as_imm(),
            )
        else:
            _fused_token_sampling_gpu(
                ctx,
                Int(max_k),
                min_top_p,
                input.to_tile_tensor(),
                out_idxs.to_tile_tensor(),
                k=K.to_tile_tensor[.int64]().as_unsafe_any_origin().as_imm(),
                temperature=temperature.to_tile_tensor[.float32]()
                .as_unsafe_any_origin()
                .as_imm(),
                top_p=top_p.to_tile_tensor[.float32]()
                .as_unsafe_any_origin()
                .as_imm(),
                min_p=min_p.to_tile_tensor[.float32]()
                .as_unsafe_any_origin()
                .as_imm(),
                seed=seed.to_tile_tensor[.uint64]()
                .as_unsafe_any_origin()
                .as_imm(),
                deterministic=deterministic,
            )


@extensibility.register("sampler.fused_token_sampling_with_dist")
struct Struct_fused_token_sampling_with_dist:
    """Registers the `sampler.fused_token_sampling_with_dist` graph op.

    Samples one token per row under joint top-k/top-p with temperature, and
    also returns the masked, renormalized distribution it drew from.
    Speculative decoding subtracts that distribution to build its rejection
    residual, and reads the sampled token's probability out of it. Op arity
    is fixed, so this is a second registration over the same kernel as
    `sampler.fused_token_sampling` rather than an optional output on it, and
    it takes the same `deterministic` parameter.
    """

    @inline(.always)
    @staticmethod
    def execute[
        _trace_name: StaticString,
        deterministic: Bool = True,
    ](
        out_tokens: Some[Output & Tensor],
        out_dist: Some[Output & Tensor],
        K: Some[Input & Tensor],
        max_k: Scalar,
        temperature: Some[Input & Tensor],
        top_p: Some[Input & Tensor],
        seed: Some[Input & Tensor],
        input: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(out_tokens), TileTensorable)
        comptime assert conforms_to(type_of(out_dist), TileTensorable)
        comptime assert conforms_to(type_of(K), TileTensorable)
        comptime assert conforms_to(type_of(temperature), TileTensorable)
        comptime assert conforms_to(type_of(top_p), TileTensorable)
        comptime assert conforms_to(type_of(seed), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime dist_dtype = type_of(out_dist).dtype
        comptime assert type_of(out_tokens).rank == 1
        comptime assert type_of(out_dist).rank == 2
        comptime assert type_of(K).rank == 1
        comptime assert type_of(temperature).rank == 1
        comptime assert type_of(top_p).rank == 1
        comptime assert type_of(seed).rank == 1
        comptime assert type_of(input).rank == 2
        comptime assert (
            ctx.target.is_gpu()
        ), "sampler.fused_token_sampling_with_dist is GPU-only"
        topk_topp_sampling_from_prob[
            from_logits=True, emit_dist=True, dist_dtype=dist_dtype
        ](
            ctx,
            input.to_tile_tensor(),
            out_tokens.to_tile_tensor[.int64](),
            Int(max_k),
            deterministic=deterministic,
            top_k_arr=K.to_tile_tensor[.int64]()
            .as_unsafe_any_origin()
            .as_imm(),
            top_p_arr=top_p.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .as_imm(),
            temperature=temperature.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .as_imm(),
            rng_seed=seed.to_tile_tensor[.uint64]()
            .as_unsafe_any_origin()
            .as_imm(),
            out_dist=out_dist.to_tile_tensor().as_unsafe_any_origin(),
        )


@extensibility.register("sampler.fused_token_sampling_into_pool")
struct Struct_fused_token_sampling_into_pool:
    """Registers the `sampler.fused_token_sampling_into_pool` graph op.

    `sampler.fused_token_sampling_with_dist`, writing each row's distribution
    to a row of a pool rather than to an output: `pool` is `[rows, K, vocab]`,
    viewed as `[rows * K, vocab]`, and `dist_rows` names each sampled row's
    row of that view. A speculative step writes the next step's proposals
    straight to the rows the requests hold, with no copy.
    """

    @inline(.always)
    @staticmethod
    def execute[
        _trace_name: StaticString,
        deterministic: Bool = True,
    ](
        out_tokens: Some[Output & Tensor],
        pool: Some[MutableInput & Tensor],
        dist_rows: Some[Input & Tensor],
        K: Some[Input & Tensor],
        max_k: Scalar,
        temperature: Some[Input & Tensor],
        top_p: Some[Input & Tensor],
        seed: Some[Input & Tensor],
        input: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(out_tokens), TileTensorable)
        comptime assert conforms_to(type_of(pool), TileTensorable)
        comptime assert conforms_to(type_of(dist_rows), TileTensorable)
        comptime assert conforms_to(type_of(K), TileTensorable)
        comptime assert conforms_to(type_of(temperature), TileTensorable)
        comptime assert conforms_to(type_of(top_p), TileTensorable)
        comptime assert conforms_to(type_of(seed), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert type_of(out_tokens).rank == 1
        comptime assert type_of(pool).rank == 3
        comptime assert type_of(dist_rows).rank == 1
        comptime assert type_of(K).rank == 1
        comptime assert type_of(temperature).rank == 1
        comptime assert type_of(top_p).rank == 1
        comptime assert type_of(seed).rank == 1
        comptime assert type_of(input).rank == 2
        comptime assert (
            ctx.target.is_gpu()
        ), "sampler.fused_token_sampling_into_pool is GPU-only"
        topk_topp_sampling_from_prob[
            from_logits=True, emit_dist=True, dist_dtype=.float32
        ](
            ctx,
            input.to_tile_tensor(),
            out_tokens.to_tile_tensor[.int64](),
            Int(max_k),
            deterministic=deterministic,
            top_k_arr=K.to_tile_tensor[.int64]()
            .as_unsafe_any_origin()
            .as_imm(),
            top_p_arr=top_p.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .as_imm(),
            temperature=temperature.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .as_imm(),
            rng_seed=seed.to_tile_tensor[.uint64]()
            .as_unsafe_any_origin()
            .as_imm(),
            out_dist=flatten_leading(
                pool.to_tile_tensor[.float32]().as_unsafe_any_origin()
            ),
            dist_rows=dist_rows.to_tile_tensor[.int64]().as_imm(),
        )


@extensibility.register("sampler.topk_topp_masked_probs")
struct Struct_topk_topp_masked_probs:
    """Registers the `sampler.topk_topp_masked_probs` graph op.

    Writes each row's top-k/top-p masked renormalized softmax, without
    sampling. Speculative decoding verification reads the target's masked
    probabilities and builds its rejection residual straight from this
    tensor, so nothing is sorted and no distribution is rebuilt in-graph.
    """

    @inline(.always)
    @staticmethod
    def execute[
        _trace_name: StaticString,
    ](
        probs: Some[Output & Tensor],
        K: Some[Input & Tensor],
        temperature: Some[Input & Tensor],
        top_p: Some[Input & Tensor],
        input: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(probs), TileTensorable)
        comptime assert conforms_to(type_of(K), TileTensorable)
        comptime assert conforms_to(type_of(temperature), TileTensorable)
        comptime assert conforms_to(type_of(top_p), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert type_of(probs).rank == 2
        comptime assert type_of(K).rank == 1
        comptime assert type_of(temperature).rank == 1
        comptime assert type_of(top_p).rank == 1
        comptime assert type_of(input).rank == 2
        comptime assert (
            ctx.target.is_gpu()
        ), "sampler.topk_topp_masked_probs is GPU-only"
        topk_topp_masked_probs(
            ctx,
            input.to_tile_tensor(),
            probs.to_tile_tensor[.float32](),
            top_k_val=-1,
            top_k_arr=K.to_tile_tensor[.int64]()
            .as_unsafe_any_origin()
            .as_imm(),
            top_p_arr=top_p.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .as_imm(),
            temperature=temperature.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .as_imm(),
        )


@extensibility.register("sampler.gumbel_argmax_from_probs")
struct Struct_gumbel_argmax_from_probs:
    """Registers the `sampler.gumbel_argmax_from_probs` graph op.

    Draws one token per row proportionally to a row of unnormalized
    probabilities, by Gumbel-max over `ln(p)`. The noise comes from the
    per-row seed inside the kernel, so the caller passes no noise tensor.
    Rows with equal seeds draw with equal noise, which is how a request's
    draft positions share one noise row.
    """

    @inline(.always)
    @staticmethod
    def execute[
        _trace_name: StaticString,
    ](
        out_tokens: Some[Output & Tensor],
        seed: Some[Input & Tensor],
        probs: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(out_tokens), TileTensorable)
        comptime assert conforms_to(type_of(seed), TileTensorable)
        comptime assert conforms_to(type_of(probs), TileTensorable)
        comptime assert type_of(out_tokens).rank == 1
        comptime assert type_of(seed).rank == 1
        comptime assert type_of(probs).rank == 2
        comptime assert (
            ctx.target.is_gpu()
        ), "sampler.gumbel_argmax_from_probs is GPU-only"
        gumbel_sampling_fused_gpu[from_probs=True](
            ctx,
            probs.to_tile_tensor[.float32](),
            out_tokens.to_tile_tensor[.int64](),
            seed=seed.to_tile_tensor[.uint64]().as_unsafe_any_origin().as_imm(),
        )


@extensibility.register("sampler.gumbel_argmax_from_residual")
struct Struct_gumbel_argmax_from_residual:
    """Registers the `sampler.gumbel_argmax_from_residual` graph op.

    Draws one token per row proportionally to `max(p - q, 0)`, the rejection
    sampler's residual, by Gumbel-max over its `ln`. Both the subtract and the
    clamp happen in registers inside the sampling pass, so the residual is
    never written to or read from HBM: the alternative materializes the
    proposal mass and the residual, two `[rows, vocab]` round-trips.

    `fallback` carries one drafted token id per row; a non-negative entry
    marks a row with no proposal distribution, and that row subtracts a
    one-hot at the token instead of `q`. The value is bit-identical to
    subtracting a materialized one-hot row, and it is what the caller
    already has on hand, so passing the flag costs nothing.

    Arity is fixed, so this is a separate registration rather than a mode on
    `sampler.gumbel_argmax_from_probs`.
    """

    @inline(.always)
    @staticmethod
    def execute[
        _trace_name: StaticString,
    ](
        out_tokens: Some[Output & Tensor],
        seed: Some[Input & Tensor],
        probs: Some[Input & Tensor],
        sub: Some[Input & Tensor],
        fallback: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(out_tokens), TileTensorable)
        comptime assert conforms_to(type_of(seed), TileTensorable)
        comptime assert conforms_to(type_of(probs), TileTensorable)
        comptime assert conforms_to(type_of(sub), TileTensorable)
        comptime assert conforms_to(type_of(fallback), TileTensorable)
        comptime assert type_of(out_tokens).rank == 1
        comptime assert type_of(seed).rank == 1
        comptime assert type_of(probs).rank == 2
        comptime assert type_of(sub).rank == 2
        comptime assert type_of(fallback).rank == 1
        comptime assert (
            ctx.target.is_gpu()
        ), "sampler.gumbel_argmax_from_residual is GPU-only"
        var sub_tt = sub.to_tile_tensor[.float32]()
        var fallback_tt = fallback.to_tile_tensor[.int64]()
        gumbel_sampling_fused_gpu[
            from_probs=False,
            subtract=True,
            SubLayoutType=sub_tt.LayoutType,
            SubEngine=sub_tt.Engine,
            FallbackLayoutType=fallback_tt.LayoutType,
            FallbackEngine=fallback_tt.Engine,
        ](
            ctx,
            probs.to_tile_tensor[.float32](),
            out_tokens.to_tile_tensor[.int64](),
            seed=seed.to_tile_tensor[.uint64]().as_unsafe_any_origin().as_imm(),
            sub=sub_tt.as_unsafe_any_origin().as_imm(),
            fallback=fallback_tt.as_unsafe_any_origin().as_imm(),
        )


@extensibility.register("sampler.gumbel_argmax_from_pool_residual")
struct Struct_gumbel_argmax_from_pool_residual:
    """Registers the `sampler.gumbel_argmax_from_pool_residual` graph op.

    `sampler.gumbel_argmax_from_residual`, with each row's proposal read from
    a row of a pool rather than from a `[rows, vocab]` input: `pool` is
    `[rows, K, vocab]`, viewed as `[rows * K, vocab]`, and `sub_rows` names
    each row's row of that view. A negative entry has no proposal, and the
    row draws from its target alone. The op takes the pool as a mutable input
    for its order, as `sampler.accept_pair_rows` does.
    """

    @inline(.always)
    @staticmethod
    def execute[
        _trace_name: StaticString,
    ](
        out_tokens: Some[Output & Tensor],
        pool: Some[MutableInput & Tensor],
        seed: Some[Input & Tensor],
        probs: Some[Input & Tensor],
        sub_rows: Some[Input & Tensor],
        fallback: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(out_tokens), TileTensorable)
        comptime assert conforms_to(type_of(pool), TileTensorable)
        comptime assert conforms_to(type_of(seed), TileTensorable)
        comptime assert conforms_to(type_of(probs), TileTensorable)
        comptime assert conforms_to(type_of(sub_rows), TileTensorable)
        comptime assert conforms_to(type_of(fallback), TileTensorable)
        comptime assert type_of(out_tokens).rank == 1
        comptime assert type_of(pool).rank == 3
        comptime assert type_of(seed).rank == 1
        comptime assert type_of(probs).rank == 2
        comptime assert type_of(sub_rows).rank == 1
        comptime assert type_of(fallback).rank == 1
        comptime assert (
            ctx.target.is_gpu()
        ), "sampler.gumbel_argmax_from_pool_residual is GPU-only"
        var sub_tt = flatten_leading(pool.to_tile_tensor[.float32]())
        var fallback_tt = fallback.to_tile_tensor[.int64]()
        var rows_tt = sub_rows.to_tile_tensor[.int64]()
        gumbel_sampling_fused_gpu[
            from_probs=False,
            subtract=True,
            SubLayoutType=sub_tt.LayoutType,
            SubEngine=sub_tt.Engine,
            FallbackLayoutType=fallback_tt.LayoutType,
            FallbackEngine=fallback_tt.Engine,
            SubRowsLayoutType=rows_tt.LayoutType,
            SubRowsEngine=rows_tt.Engine,
        ](
            ctx,
            probs.to_tile_tensor[.float32](),
            out_tokens.to_tile_tensor[.int64](),
            seed=seed.to_tile_tensor[.uint64]().as_unsafe_any_origin().as_imm(),
            sub=sub_tt.as_unsafe_any_origin().as_imm(),
            fallback=fallback_tt.as_unsafe_any_origin().as_imm(),
            sub_rows=rows_tt.as_imm(),
        )


@extensibility.register("sampler.argmax_with_bias")
struct Struct_argmax_with_bias[with_score: Bool = False]:
    """Registers the `sampler.argmax_with_bias` graph op.

    Takes, per row, the argmax of `logits[:, position, :] + bias`, with both
    inputs upcast and added in float32 in registers: the same index as an
    argmax of the materialized float32 sum. The DSpark Markov head runs it
    once per draft position and reads the draft logits in place.

    With `with_score`, also writes the row's score in the same scan: the
    score `top_token_logit` gives when the row max is finite. A row whose
    sum holds `+inf` or has no finite element scores `+inf`, a rule of this
    kernel's own, since `top_token_logit` skips `+inf` elements. Without it
    the kernel never touches `out_scores`, so it may have no rows.

    Parameters:
        with_score: Also emit the per-row score.
    """

    @inline(.always)
    @staticmethod
    def execute[
        _trace_name: StaticString,
    ](
        out_tokens: Some[Output & Tensor],
        out_scores: Some[Output & Tensor],
        position: Scalar,
        logits: Some[Input & Tensor],
        bias: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(out_tokens), TileTensorable)
        comptime assert conforms_to(type_of(out_scores), TileTensorable)
        comptime assert conforms_to(type_of(logits), TileTensorable)
        comptime assert conforms_to(type_of(bias), TileTensorable)
        comptime assert type_of(out_tokens).rank == 1
        comptime assert type_of(out_scores).rank == 1
        comptime assert type_of(logits).rank == 3
        comptime assert type_of(bias).rank == 2
        comptime assert (
            ctx.target.is_gpu()
        ), "sampler.argmax_with_bias is GPU-only"
        comptime if Self.with_score:
            argmax_with_bias_gpu[with_score=True](
                ctx,
                logits.to_tile_tensor(),
                bias.to_tile_tensor(),
                Int(position),
                out_tokens.to_tile_tensor[.int64](),
                out_scores.to_tile_tensor[.float32](),
            )
        else:
            argmax_with_bias_gpu(
                ctx,
                logits.to_tile_tensor(),
                bias.to_tile_tensor(),
                Int(position),
                out_tokens.to_tile_tensor[.int64](),
            )


@extensibility.register("sampler.keyed_uniform")
struct Struct_keyed_uniform:
    """Registers the `sampler.keyed_uniform` graph op.

    Draws one uniform value in [0, 1) per row, keyed off that row's seed.
    `mo.random.uniform` reads index 0 of its seed tensor, so a caller that
    needs a row's draw to be independent of its co-residents -- speculative
    decoding's accept coin, keyed per (request, draft position) -- has no
    per-row seed to reach for. Op arity is fixed, so this is a separate
    registration rather than an extra operand on that one.
    """

    @inline(.always)
    @staticmethod
    def execute[
        _trace_name: StaticString,
    ](
        out_values: Some[Output & Tensor],
        seed: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(out_values), TileTensorable)
        comptime assert conforms_to(type_of(seed), TileTensorable)
        comptime assert type_of(out_values).rank == 1
        comptime assert type_of(seed).rank == 1
        keyed_uniform(
            out_values.to_tile_tensor[.float32](),
            seed.to_tile_tensor[.uint64]().as_imm(),
            ctx,
        )


@extensibility.register("sampler.first_rejected")
struct Struct_first_rejected:
    """Registers the `sampler.first_rejected` graph op.

    Writes each row's first rejected draft position, or the row's draft count
    when every draft was accepted. A sentinel concat, an int32 cast, a
    descending range, a multiply and an argmax answer the same question with
    five launches over one `[batch, drafts]` mask; this answers it with one.
    """

    @inline(.always)
    @staticmethod
    def execute[
        _trace_name: StaticString,
    ](
        first: Some[Output & Tensor],
        rejected: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(first), TileTensorable)
        comptime assert conforms_to(type_of(rejected), TileTensorable)
        comptime assert type_of(first).rank == 2
        comptime assert type_of(rejected).rank == 2
        comptime assert type_of(first).dtype == DType.int64
        comptime assert type_of(rejected).dtype == DType.bool
        comptime assert (
            ctx.target.is_gpu()
        ), "sampler.first_rejected is GPU-only"
        first_rejected_index(
            rejected.to_tile_tensor[.bool]().as_imm(),
            first.to_tile_tensor[.int64](),
            ctx,
        )


@extensibility.register("sampler.accept_pair")
struct Struct_accept_pair:
    """Registers the `sampler.accept_pair` graph op.

    Writes the sampled-draft verdict's two per-position decisions: whether the
    accept coin rejects the draft, and which token the residual should remove
    (the proposal, or a one-hot at the drafted token for a row that carried no
    distribution). Reading two masses at one vocabulary index would otherwise
    need a `[rows, steps, 3]` index tensor to gather them, then a compare, a
    select, a multiply and a compare: one launch per member here becomes one.
    """

    @inline(.always)
    @staticmethod
    def execute[
        _trace_name: StaticString,
    ](
        rejected: Some[Output & Tensor],
        fallback: Some[Output & Tensor],
        probs: Some[Input & Tensor],
        dist: Some[Input & Tensor],
        tokens: Some[Input & Tensor],
        coins: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(rejected), TileTensorable)
        comptime assert conforms_to(type_of(fallback), TileTensorable)
        comptime assert conforms_to(type_of(probs), TileTensorable)
        comptime assert conforms_to(type_of(dist), TileTensorable)
        comptime assert conforms_to(type_of(tokens), TileTensorable)
        comptime assert conforms_to(type_of(coins), TileTensorable)
        comptime assert type_of(rejected).rank == 2
        comptime assert type_of(fallback).rank == 2
        comptime assert type_of(probs).rank == 3
        comptime assert type_of(dist).rank == 3
        comptime assert type_of(rejected).dtype == DType.bool
        comptime assert type_of(fallback).dtype == DType.int64
        comptime assert type_of(probs).dtype == DType.float32
        comptime assert type_of(dist).dtype == DType.float32
        comptime assert type_of(tokens).dtype == DType.int64
        comptime assert type_of(coins).dtype == DType.float32
        comptime assert ctx.target.is_gpu(), "sampler.accept_pair is GPU-only"
        accept_pair(
            probs.to_tile_tensor[.float32]().as_imm(),
            dist.to_tile_tensor[.float32]().as_imm(),
            tokens.to_tile_tensor[.int64]().as_imm(),
            coins.to_tile_tensor[.float32]().as_imm(),
            rejected.to_tile_tensor[.bool](),
            fallback.to_tile_tensor[.int64](),
            ctx,
        )


@extensibility.register("sampler.accept_pair_rows")
struct Struct_accept_pair_rows:
    """Registers the `sampler.accept_pair_rows` graph op.

    `sampler.accept_pair`, with each position's proposal read from a row of
    a pool: `pool` is `[rows, K, vocab]`, viewed as `[rows * K, vocab]`, and
    `dist_rows` names each `(request, position)`'s row of that view. A
    negative entry has no proposal. The op only reads the pool; taking it as a
    mutable input orders it before the draws that write the next proposals.
    """

    @inline(.always)
    @staticmethod
    def execute[
        _trace_name: StaticString,
    ](
        rejected: Some[Output & Tensor],
        fallback: Some[Output & Tensor],
        pool: Some[MutableInput & Tensor],
        probs: Some[Input & Tensor],
        dist_rows: Some[Input & Tensor],
        tokens: Some[Input & Tensor],
        coins: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(rejected), TileTensorable)
        comptime assert conforms_to(type_of(fallback), TileTensorable)
        comptime assert conforms_to(type_of(pool), TileTensorable)
        comptime assert conforms_to(type_of(probs), TileTensorable)
        comptime assert conforms_to(type_of(dist_rows), TileTensorable)
        comptime assert conforms_to(type_of(tokens), TileTensorable)
        comptime assert conforms_to(type_of(coins), TileTensorable)
        comptime assert type_of(rejected).rank == 2
        comptime assert type_of(fallback).rank == 2
        comptime assert type_of(pool).rank == 3
        comptime assert type_of(probs).rank == 3
        comptime assert type_of(dist_rows).rank == 2
        comptime assert type_of(rejected).dtype == DType.bool
        comptime assert type_of(fallback).dtype == DType.int64
        comptime assert type_of(pool).dtype == DType.float32
        comptime assert type_of(probs).dtype == DType.float32
        comptime assert type_of(dist_rows).dtype == DType.int64
        comptime assert type_of(tokens).dtype == DType.int64
        comptime assert type_of(coins).dtype == DType.float32
        comptime assert (
            ctx.target.is_gpu()
        ), "sampler.accept_pair_rows is GPU-only"
        accept_pair(
            probs.to_tile_tensor[.float32]().as_imm(),
            pool.to_tile_tensor[.float32]().as_imm(),
            tokens.to_tile_tensor[.int64]().as_imm(),
            coins.to_tile_tensor[.float32]().as_imm(),
            rejected.to_tile_tensor[.bool](),
            fallback.to_tile_tensor[.int64](),
            ctx,
            dist_rows=dist_rows.to_tile_tensor[.int64]().as_imm(),
        )


@extensibility.register("min_p_sampling")
struct Struct_min_p_sampling:
    """Registers the `min_p_sampling` graph op with the graph compiler."""

    @inline(.always)
    @staticmethod
    def execute[
        dtype: DType,
        _trace_name: StaticString,
    ](
        out_token_ids: Some[Output & Tensor],
        min_ps: Some[Input & Tensor],
        input: Some[Input & Tensor],
        temperature: Scalar[dtype],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(out_token_ids), TileTensorable)
        comptime assert conforms_to(type_of(min_ps), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime rank = type_of(out_token_ids).rank
        comptime assert type_of(min_ps).rank == 1
        comptime assert type_of(input).rank == rank

        comptime if ctx.target.is_cpu():
            # The CPU helper writes probabilities back into its logits, which
            # the legacy input projection allowed. Rebuild a mutable view from
            # the pointer to keep that behavior; a non-pointer storage policy
            # aborts here at run time.
            var input_tile = input.to_tile_tensor[dtype]()
            min_p_sampling_cpu(
                min_ps.to_tile_tensor[dtype](),
                TileTensor(
                    ptr=input_tile.unsafe_ptr()
                    .unsafe_mut_cast[True]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
                    layout=input_tile.layout,
                ),
                out_token_ids.to_tile_tensor(),
                temperature,
            )
        else:
            min_p_sampling_gpu(
                ctx,
                min_ps.to_tile_tensor[dtype](),
                input.to_tile_tensor[dtype](),
                out_token_ids.to_tile_tensor(),
                temperature,
            )


@extensibility.register("sampler.apply_penalties")
struct Struct_sampler_apply_penalties:
    """Registers the `sampler.apply_penalties` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        _trace_name: StaticString,
    ](
        logits: Some[MutableInput & Tensor],
        compressed_frequency_data: Some[Input & Tensor],
        frequency_offsets: Some[Input & Tensor],
        frequency_penalty: Some[Input & Tensor],
        presence_penalty: Some[Input & Tensor],
        repetition_penalty: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(logits), TileTensorable)
        comptime assert conforms_to(
            type_of(compressed_frequency_data), TileTensorable
        )
        comptime assert conforms_to(type_of(frequency_offsets), TileTensorable)
        comptime assert conforms_to(type_of(frequency_penalty), TileTensorable)
        comptime assert conforms_to(type_of(presence_penalty), TileTensorable)
        comptime assert conforms_to(type_of(repetition_penalty), TileTensorable)
        comptime penalty_type = type_of(frequency_penalty).dtype

        apply_penalties_to_logits(
            logits.to_tile_tensor(),
            compressed_frequency_data.to_tile_tensor[.int32](),
            frequency_offsets.to_tile_tensor[.uint32](),
            frequency_penalty.to_tile_tensor[penalty_type](),
            presence_penalty.to_tile_tensor[penalty_type](),
            repetition_penalty.to_tile_tensor[penalty_type](),
            ctx,
        )


@extensibility.register("sampler.apply_packed_bitmask_with_penalties")
struct Struct_sampler_apply_packed_bitmask_with_penalties:
    """Registers `sampler.apply_packed_bitmask_with_penalties`: the packed
    grammar mask plus presence/frequency penalties in one output, so the
    penalties ride the mask's full pass over the logits instead of a copy.
    """

    @inline(.always)
    @staticmethod
    def execute[
        dtype: DType,
        //,
        _trace_name: StaticString,
    ](
        output: Some[Output & Tensor],
        logits: Some[Input & Tensor],
        packed: Some[Input & Tensor],
        fill_value: Scalar[dtype],
        compressed_frequency_data: Some[Input & Tensor],
        frequency_offsets: Some[Input & Tensor],
        frequency_penalty: Some[Input & Tensor],
        presence_penalty: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(logits), TileTensorable)
        comptime assert conforms_to(type_of(packed), TileTensorable)
        comptime assert conforms_to(
            type_of(compressed_frequency_data), TileTensorable
        )
        comptime assert conforms_to(type_of(frequency_offsets), TileTensorable)
        comptime assert conforms_to(type_of(frequency_penalty), TileTensorable)
        comptime assert conforms_to(type_of(presence_penalty), TileTensorable)
        comptime penalty_type = type_of(frequency_penalty).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(logits).rank == 2
        comptime assert type_of(packed).rank == 2
        comptime assert type_of(compressed_frequency_data).rank == 2
        comptime assert type_of(frequency_offsets).rank == 1
        comptime assert type_of(frequency_penalty).rank == 1
        comptime assert type_of(presence_penalty).rank == 1

        apply_packed_bitmask(
            output.to_tile_tensor[dtype](),
            logits.to_tile_tensor[dtype](),
            packed.to_tile_tensor[.int32](),
            fill_value,
            ctx,
        )
        apply_masked_penalties_to_logits(
            output.to_tile_tensor[dtype](),
            packed.to_tile_tensor[.int32](),
            compressed_frequency_data.to_tile_tensor[.int32](),
            frequency_offsets.to_tile_tensor[.uint32](),
            frequency_penalty.to_tile_tensor(),
            presence_penalty.to_tile_tensor[penalty_type](),
            ctx,
        )


@extensibility.register("sampler.update_frequency_data")
struct Struct_sampler_update_frequency_data:
    """Registers the `sampler.update_frequency_data` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        _trace_name: StaticString,
    ](
        compressed_frequency_data: Some[MutableInput & Tensor],
        frequency_offsets: Some[Input & Tensor],
        new_tokens: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(
            type_of(compressed_frequency_data), TileTensorable
        )
        comptime assert conforms_to(type_of(frequency_offsets), TileTensorable)
        comptime assert conforms_to(type_of(new_tokens), TileTensorable)

        update_frequency_data(
            compressed_frequency_data.to_tile_tensor[.int32](),
            frequency_offsets.to_tile_tensor[.uint32](),
            new_tokens.to_tile_tensor(),
            ctx,
        )


# ===-----------------------------------------------------------------------===#
# Misc Operations
# ===-----------------------------------------------------------------------===#


# ===-----------------------------------------------------------------------===#
# Eagle Prefill Shift Tokens
# ===-----------------------------------------------------------------------===#


@extensibility.register("speculative.eagle_prefill_shift_tokens")
struct EaglePrefillShiftTokens:
    """Registers the `speculative.eagle_prefill_shift_tokens` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        tokens: Some[Input & Tensor],
        offsets: Some[Input & Tensor],
        shift_next_tokens: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(tokens), TileTensorable)
        comptime assert conforms_to(type_of(offsets), TileTensorable)
        comptime assert conforms_to(type_of(shift_next_tokens), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime assert type_of(tokens).rank == type_of(output).rank
        comptime assert type_of(offsets).rank == 1
        comptime assert type_of(shift_next_tokens).rank == 1
        eagle_prefill_shift_tokens(
            output.to_tile_tensor(),
            tokens.to_tile_tensor[dtype](),
            offsets.to_tile_tensor[.uint32](),
            shift_next_tokens.to_tile_tensor[dtype](),
            ctx,
        )


# ===-----------------------------------------------------------------------===#
# KV Cache Ragged RAdd Kernel
# ===-----------------------------------------------------------------------===#


@extensibility.register("learnable_2d_interp_pos_emb")
struct Learnable2DInterpPosEmb[bilinear: Bool = False]:
    """Registers the `learnable_2d_interp_pos_emb` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        x: Some[Input & Tensor],
        weight: Some[Input & Tensor],
        grid_thws: Some[Input & Tensor],
        time_weight: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime assert conforms_to(type_of(grid_thws), TileTensorable)
        comptime assert conforms_to(type_of(time_weight), TileTensorable)
        comptime assert (
            ctx.target.is_gpu()
        ), "learnable_2d_interp_pos_emb only supported on GPUs"
        comptime dtype = type_of(output).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(x).rank == 2
        comptime assert type_of(weight).rank == 3
        comptime assert type_of(grid_thws).rank == 2
        comptime assert type_of(time_weight).rank == 2

        learnable_2d_interp_pos_emb[dtype, Self.bilinear](
            output.to_tile_tensor(),
            x.to_tile_tensor[dtype](),
            weight.to_tile_tensor[dtype](),
            grid_thws.to_tile_tensor[.int64](),
            time_weight.to_tile_tensor[.float32](),
            ctx,
        )


@extensibility.register("vision.spatial_merge")
struct SpatialMerge:
    """Registers the `vision.spatial_merge` graph op with the graph compiler."""

    @inline(.always)
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        grid_thw: Some[Input & Tensor],
        hidden_size: Int32,
        merge_size: Int32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(grid_thw), TileTensorable)
        comptime assert (
            ctx.target.is_gpu()
        ), "spatial_merge only supported on GPUs"
        comptime dtype = type_of(output).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(input).rank == 2
        comptime assert type_of(grid_thw).rank == 2

        spatial_merge[dtype](
            output.to_tile_tensor(),
            input.to_tile_tensor[dtype](),
            grid_thw.to_tile_tensor[.int64](),
            Int(hidden_size),
            Int(merge_size),
            ctx,
        )


@extensibility.register("tpool_patch_merger")
struct TPoolPatchMerger:
    """Registers the `tpool_patch_merger` graph op with the graph compiler."""

    @inline(.always)
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        grid_thws: Some[Input & Tensor],
        kH: Int32,
        kW: Int32,
        max_h: Int32,
        max_w: Int32,
        _total_output_patches: Int32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(grid_thws), TileTensorable)
        comptime assert (
            ctx.target.is_gpu()
        ), "tpool_patch_merger only supported on GPUs"
        comptime dtype = type_of(output).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(input).rank == 2
        comptime assert type_of(grid_thws).rank == 2

        # Cast the tiles, not their storage handles: the origin casts belong to
        # `TileTensor` and preserve whatever storage policy the argument carries.
        nn_tpool_patch_merger[dtype](
            output.to_tile_tensor().as_unsafe_any_origin(),
            input.to_tile_tensor[dtype]().as_unsafe_any_origin(),
            grid_thws.to_tile_tensor[.int64]().as_unsafe_any_origin(),
            Int(kH),
            Int(kW),
            Int(max_h),
            Int(max_w),
            ctx,
        )


@extensibility.register_shape_function("tpool_patch_merger")
def tpool_patch_merger_shape(
    input: Some[Tensor],
    _grid_thws: Some[Tensor],
    _kH: Int32,
    _kW: Int32,
    _max_h: Int32,
    _max_w: Int32,
    total_output_patches: Int32,
) -> DynamicCoord[.int, 2]:
    """Computes the output shape for the `tpool_patch_merger` graph op.

    Args:
        input: Rank-2 input tensor of shape `(n_tokens, D)`; the second
            dimension is preserved as the output's second dimension.
        _grid_thws: Rank-2 grid dimensions tensor of shape
            `(n_vids, 3)` holding the `(T, H, W)` triple per video.
        _kH: Merge kernel height, in elements.
        _kW: Merge kernel width, in elements.
        _max_h: Maximum `H` across all videos, used for launch grid
            sizing.
        _max_w: Maximum `W` across all videos, used for launch grid
            sizing.
        total_output_patches: Total number of output patches across all
            videos; becomes the first dimension of the output shape.
    """
    comptime assert type_of(input).rank == 2, "input must be rank 2"
    comptime assert type_of(_grid_thws).rank == 2, "_grid_thws must be rank 2"
    comptime assert (
        type_of(_grid_thws).dtype == .int64
    ), "_grid_thws dtype must be int64"
    var input_shape = input.shape()
    return DynamicCoord[.int, 2](Int(total_output_patches), Int(input_shape[1]))


# ===-----------------------------------------------------------------------===#
# State-space kernels
# ===-----------------------------------------------------------------------===#


@extensibility.register("gated_delta_conv1d_fwd")
struct GatedDeltaConv1dFwd[write_state: Bool = True, silu: Bool = False]:
    """Gated DeltaNet causal conv1d forward pass (Pass 1 of two-pass prefill).

    Reads/writes a single mutable conv-state pool of shape
    `[max_slots, conv_dim, kernel_size-1]` in place at slot
    `slot_idx[batch_item]`. No state-out tensor; the only output is the
    per-token conv output. The pool's dtype is independent of the working
    dtype, so the caller can keep the per-token tensors at fp32 while
    storing the pool at the model's native dtype (bf16).

    Parameters:
        write_state: Whether to write the updated window back to
            `conv_state`. False only reads it for the look-back.
        silu: Whether each output is `silu` of the fp32 convolution sum,
            applied before the store rounds it to the output dtype.

    Tensor Shapes:
        - conv_output_ragged : [total_seq_len, conv_dim]                  (OUT)
        - qkv_input_ragged   : [total_seq_len, conv_dim]
        - conv_weight        : [conv_dim, kernel_size]
        - conv_state         : [max_slots, conv_dim, kernel_size-1]       (MUT)
        - slot_idx           : [batch_size]                          uint32
        - input_row_offsets  : [batch_size + 1]                      uint32
    """

    @staticmethod
    def execute(
        conv_output_ragged: Some[Output & Tensor],
        qkv_input_ragged: Some[Input & Tensor],
        conv_weight: Some[Input & Tensor],
        conv_state: Some[MutableInput & Tensor],
        slot_idx: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(conv_output_ragged), TileTensorable)
        comptime assert conforms_to(type_of(qkv_input_ragged), TileTensorable)
        comptime assert conforms_to(type_of(conv_weight), TileTensorable)
        comptime assert conforms_to(type_of(conv_state), TileTensorable)
        comptime assert conforms_to(type_of(slot_idx), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime work_dtype = type_of(conv_output_ragged).dtype
        comptime assert type_of(conv_output_ragged).rank == 2
        comptime assert type_of(qkv_input_ragged).rank == 2
        comptime assert type_of(conv_weight).rank == 2
        comptime assert type_of(conv_state).rank == 3
        comptime assert type_of(slot_idx).rank == 1
        comptime assert type_of(input_row_offsets).rank == 1
        Self.launch[capture_input=False](
            conv_output_ragged.to_tile_tensor(),
            qkv_input_ragged.to_tile_tensor[work_dtype](),
            conv_weight.to_tile_tensor[work_dtype](),
            conv_state.to_tile_tensor(),
            slot_idx.to_tile_tensor[.uint32](),
            input_row_offsets.to_tile_tensor[.uint32](),
            conv_output_ragged.to_tile_tensor(),
            0,
            ctx,
        )

    @staticmethod
    def launch[
        work_dtype: DType,
        state_dtype: DType,
        //,
        capture_input: Bool,
        checkpoint: Bool = False,
    ](
        conv_output_ragged: TileTensor[mut=True, work_dtype, ...],
        qkv_input_ragged: TileTensor[work_dtype, ...],
        conv_weight: TileTensor[work_dtype, ...],
        conv_state: TileTensor[mut=True, state_dtype, ...],
        slot_idx: TileTensor[DType.uint32, ...],
        input_row_offsets: TileTensor[DType.uint32, ...],
        qkv_window: TileTensor[mut=True, work_dtype, ...],
        num_draft_tokens: Int,
        ctx: DeviceContext,
        checkpoint_slots: Int = 0,
        checkpoint_rows: Optional[
            ImmPointer[Scalar[DType.uint32], ImmAnyOrigin]
        ] = None,
        checkpoint_tokens: Optional[
            ImmPointer[Scalar[DType.int32], ImmAnyOrigin]
        ] = None,
    ) raises:
        """Launches the conv. With `capture_input`, a verify's forward
        launch at `num_draft_tokens` drafts, it copies each row that fits a
        slot of `qkv_window` to that slot and writes the window of every
        longer row at the row's last real token (see
        `gated_delta_conv1d_fwd_gpu`). `qkv_window` holds `batch_size` slots
        of equal length and is otherwise never touched. With `checkpoint`,
        `gated_delta_conv1d_fwd_checkpoint_gpu` runs instead and also writes
        each row's checkpoint windows from `checkpoint_rows` and
        `checkpoint_tokens` (`[batch_size, checkpoint_slots]` each, required
        then). Under both, a row the window copy holds takes no checkpoint
        and a longer row's last `num_draft_tokens` tokens take none.
        """
        comptime assert conv_output_ragged.rank == 2
        comptime assert qkv_input_ragged.rank == 2
        comptime assert conv_weight.rank == 2
        comptime assert conv_state.rank == 3
        comptime assert slot_idx.rank == 1
        comptime assert input_row_offsets.rank == 1
        comptime assert qkv_window.rank == 2
        # Number of threads per block along the conv_dim axis.
        comptime CONV1D_BLOCK_DIM: Int = 128

        var total_seq_len = Int(qkv_input_ragged.dim[0]())
        var conv_dim = Int(qkv_input_ragged.dim[1]())
        var kernel_size = Int(conv_weight.dim[1]())
        var batch_size = Int(slot_idx.dim[0]())

        # Host-side shape sanity checks. The kernel indexes the conv_state pool
        # via `slot = slot_idx[batch_item]`; slot bounds are guaranteed by the
        # Python-side `GatedDeltaNetStateCache.claim`, so we only validate that
        # tensor shapes are mutually consistent here.
        debug_assert(
            Int(input_row_offsets.dim[0]()) == batch_size + 1,
            (
                "gated_delta_conv1d_fwd: input_row_offsets must"
                " have batch_size + 1 entries"
            ),
        )
        debug_assert(
            Int(conv_state.dim[0]()) > 0,
            (
                "gated_delta_conv1d_fwd: conv_state pool must"
                " have at least one slot"
            ),
        )
        debug_assert(
            Int(conv_state.dim[1]()) == conv_dim,
            (
                "gated_delta_conv1d_fwd: conv_state pool channel"
                " dim must equal conv_dim"
            ),
        )
        debug_assert(
            Int(conv_state.dim[2]()) == kernel_size - 1,
            (
                "gated_delta_conv1d_fwd: conv_state pool window"
                " dim must equal kernel_size - 1"
            ),
        )

        comptime assert (
            ctx.target.is_gpu()
        ), "gated_delta_conv1d_fwd is only supported on GPU."

        if batch_size == 0 or total_seq_len == 0:
            comptime if checkpoint:
                # Every row is empty, so any requested checkpoint is out of
                # range: trap on the device rather than skip it.
                if batch_size > 0 and checkpoint_slots > 0:
                    if not checkpoint_tokens:
                        raise Error(
                            "gated_delta_conv1d_fwd: a checkpoint launch"
                            " needs checkpoint_tokens"
                        )
                    ctx.enqueue_function[
                        gated_delta_conv1d_checkpoints_none_gpu
                    ](
                        checkpoint_tokens.value(),
                        Int32(batch_size * checkpoint_slots),
                        grid_dim=(1,),
                        block_dim=(CHECKPOINTS_NONE_THREADS,),
                    )
            return

        var window_row_len = 0
        comptime if capture_input:
            window_row_len = Int(qkv_window.dim[0]()) // batch_size
            debug_assert(
                window_row_len * batch_size == Int(qkv_window.dim[0]()),
                "gated_delta_conv1d_fwd: qkv_window must hold one slot per row",
            )
            if num_draft_tokens + 1 > window_row_len:
                raise Error(
                    t"gated_delta_conv1d_fwd: a verify of {num_draft_tokens}"
                    t" drafts needs slots of at least {num_draft_tokens + 1}"
                    t" tokens, got {window_row_len}"
                )

        # The kernel addresses the ragged input, the output and the copy with
        # 32-bit linear offsets (the conv_state pool keeps 64-bit offsets).
        var max_input_offset = (total_seq_len - 1) * Int(
            qkv_input_ragged.dynamic_stride(0)
        ) + (conv_dim - 1) * Int(qkv_input_ragged.dynamic_stride(1))
        var max_output_offset = (total_seq_len - 1) * Int(
            conv_output_ragged.dynamic_stride(0)
        ) + (conv_dim - 1) * Int(conv_output_ragged.dynamic_stride(1))
        var max_window_offset = 0
        comptime if capture_input:
            max_window_offset = (Int(qkv_window.dim[0]()) - 1) * Int(
                qkv_window.dynamic_stride(0)
            ) + (conv_dim - 1) * Int(qkv_window.dynamic_stride(1))
        if max(
            max(max_input_offset, max_output_offset), max_window_offset
        ) > Int(UInt32.max):
            raise Error(
                t"gated_delta_conv1d_fwd: ragged input, output and copy linear"
                t" offsets must be below 2**32 elements, got"
                t" total_seq_len={total_seq_len}, conv_dim={conv_dim}"
            )

        var gpu_ctx = ctx
        # Average-row-length tiles keep short rows' state updates parallel.
        var tokens_per_block = min(
            CONV1D_TOKENS_PER_BLOCK,
            max(1, ceildiv(total_seq_len, batch_size)),
        )
        var grid_dim_tokens = ceildiv(total_seq_len, tokens_per_block)
        var grid_dim_channels = ceildiv(conv_dim, CONV1D_BLOCK_DIM)

        # NOTE: Only kernel_size=4 is currently compiled (Qwen3.5 default).
        # To support a new model with a different kernel size, add a further
        # elif branch here following the same pattern.
        if kernel_size == 4 and checkpoint:
            # Compiled only for the checkpoint op.
            comptime if checkpoint:
                comptime kKernelSize = 4
                if not checkpoint_rows or not checkpoint_tokens:
                    raise Error(
                        "gated_delta_conv1d_fwd: a checkpoint launch needs"
                        " checkpoint_rows and checkpoint_tokens"
                    )
                gpu_ctx.enqueue_function[
                    gated_delta_conv1d_fwd_checkpoint_gpu[
                        work_dtype,
                        state_dtype,
                        kKernelSize,
                        CONV1D_BLOCK_DIM,
                        Self.write_state,
                        qkv_input_ragged.LayoutType,
                        conv_weight.LayoutType,
                        conv_state.LayoutType,
                        slot_idx.LayoutType,
                        input_row_offsets.LayoutType,
                        conv_output_ragged.LayoutType,
                        qkv_input_ragged.Engine,
                        capture_input,
                        qkv_window.LayoutType,
                        Self.silu,
                    ]
                ](
                    Int32(batch_size),
                    Int32(total_seq_len),
                    Int32(conv_dim),
                    Int32(tokens_per_block),
                    Int32(window_row_len),
                    Int32(num_draft_tokens),
                    qkv_input_ragged,
                    conv_weight,
                    conv_state,
                    slot_idx,
                    input_row_offsets,
                    conv_output_ragged,
                    qkv_window,
                    Int32(checkpoint_slots),
                    checkpoint_rows.value(),
                    checkpoint_tokens.value(),
                    execution_config=pdl_launch_config(
                        grid_dim=(grid_dim_tokens, grid_dim_channels),
                        block_dim=(CONV1D_BLOCK_DIM,),
                        pdl_level=PDLLevel.ON,
                    ),
                )
        elif kernel_size == 4:
            comptime kKernelSize = 4
            gpu_ctx.enqueue_function[
                gated_delta_conv1d_fwd_gpu[
                    work_dtype,
                    state_dtype,
                    kKernelSize,
                    CONV1D_BLOCK_DIM,
                    Self.write_state,
                    qkv_input_ragged.LayoutType,
                    conv_weight.LayoutType,
                    conv_state.LayoutType,
                    slot_idx.LayoutType,
                    input_row_offsets.LayoutType,
                    conv_output_ragged.LayoutType,
                    qkv_input_ragged.Engine,
                    capture_input,
                    qkv_window.LayoutType,
                    Self.silu,
                ]
            ](
                Int32(batch_size),
                Int32(total_seq_len),
                Int32(conv_dim),
                Int32(tokens_per_block),
                Int32(window_row_len),
                Int32(num_draft_tokens),
                qkv_input_ragged,
                conv_weight,
                conv_state,
                slot_idx,
                input_row_offsets,
                conv_output_ragged,
                qkv_window,
                execution_config=pdl_launch_config(
                    grid_dim=(grid_dim_tokens, grid_dim_channels),
                    block_dim=(CONV1D_BLOCK_DIM,),
                    pdl_level=PDLLevel.ON,
                ),
            )
        else:
            raise Error(
                String(
                    t"gated_delta_conv1d_fwd: unsupported kernel_size "
                    t"{kernel_size}. Only kernel_size=4 is currently compiled; "
                    t"add a new elif branch in kernels to support other sizes."
                )
            )


@extensibility.register_shape_function("gated_delta_conv1d_fwd")
def gated_delta_conv1d_fwd_shape(
    qkv_input_ragged: Some[Tensor],
    conv_weight: Some[Tensor],
    conv_state: Some[Tensor],
    slot_idx: Some[Tensor],
    input_row_offsets: Some[Tensor],
) -> type_of(qkv_input_ragged.shape()):
    """Computes the output shape for the `gated_delta_conv1d_fwd` graph op.

    Args:
        qkv_input_ragged: Ragged QKV input tensor of shape
            `[total_seq_len, conv_dim]`.
        conv_weight: Convolution filter of shape
            `[conv_dim, kernel_size]`.
        conv_state: Mutable conv-state pool of shape
            `[max_slots, conv_dim, kernel_size-1]`.
        slot_idx: Per-batch slot indices into the conv-state pool, shape
            `[batch_size]`.
        input_row_offsets: Cumulative row offsets per batch, shape
            `[batch_size + 1]`.
    """
    comptime assert (
        type_of(qkv_input_ragged).rank == 2
    ), "qkv_input_ragged must be rank 2"
    comptime assert type_of(conv_weight).rank == 2, "conv_weight must be rank 2"
    comptime assert (
        type_of(conv_weight).dtype == type_of(qkv_input_ragged).dtype
    ), "qkv_input_ragged and conv_weight must share a dtype"
    comptime assert type_of(conv_state).rank == 3, "conv_state must be rank 3"
    comptime assert type_of(slot_idx).rank == 1, "slot_idx must be rank 1"
    comptime assert (
        type_of(slot_idx).dtype == .uint32
    ), "slot_idx dtype must be uint32"
    comptime assert (
        type_of(input_row_offsets).rank == 1
    ), "input_row_offsets must be rank 1"
    comptime assert (
        type_of(input_row_offsets).dtype == .uint32
    ), "input_row_offsets dtype must be uint32"
    # conv_output_ragged has same shape as qkv_input_ragged
    return qkv_input_ragged.shape()


@extensibility.register("gated_delta_conv1d_fwd_checkpoint")
struct GatedDeltaConv1dFwdCheckpoint[
    write_state: Bool = True, silu: Bool = False
]:
    """`gated_delta_conv1d_fwd` that also writes rows' windows at given
    tokens.

    Takes `gated_delta_conv1d_fwd`'s tensors, then three more:

    - checkpoint_tokens: int32 `[batch_size, C]`. Row b's slot c asks for
      the window as it stands after the row's first `t =
      checkpoint_tokens[b, c]` tokens in this call, or for none with -1.
      Used slots come first, in ascending `t`, each `0 < t < len_b`; the
      kernel traps otherwise.
    - checkpoint_rows: uint32 `[num_layers, batch_size, C]`, the leaf's
      whole table. Row `checkpoint_layer`'s entry (b, c) is the pool slot,
      in `slot_idx`'s space, that takes that window.
    - checkpoint_layer: the scalar layer row of `checkpoint_rows` this call
      reads. The op reads the whole table so that the graph slices no
      per-layer copy of it.

    A requested slot gets the `kernel_size - 1` conv inputs before token
    `t`, oldest first: the window the final-state write would leave had the
    row ended at `t`, carrying the old window forward when `t <
    kernel_size - 1`. The output and every other pool slot are those of
    `gated_delta_conv1d_fwd`. A checkpoint slot must be no row's `slot_idx`
    slot, nor another checkpoint's slot.

    Parameters:
        write_state: As `gated_delta_conv1d_fwd`'s.
        silu: As `gated_delta_conv1d_fwd`'s.
    """

    @staticmethod
    def execute(
        conv_output_ragged: Some[Output & Tensor],
        qkv_input_ragged: Some[Input & Tensor],
        conv_weight: Some[Input & Tensor],
        conv_state: Some[MutableInput & Tensor],
        slot_idx: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        checkpoint_tokens: Some[Input & Tensor],
        checkpoint_rows: Some[Input & Tensor],
        checkpoint_layer: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(conv_output_ragged), TileTensorable)
        comptime assert conforms_to(type_of(qkv_input_ragged), TileTensorable)
        comptime assert conforms_to(type_of(conv_weight), TileTensorable)
        comptime assert conforms_to(type_of(conv_state), TileTensorable)
        comptime assert conforms_to(type_of(slot_idx), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(checkpoint_tokens), TileTensorable)
        comptime assert conforms_to(type_of(checkpoint_rows), TileTensorable)
        comptime work_dtype = type_of(conv_output_ragged).dtype
        comptime assert type_of(conv_output_ragged).rank == 2
        comptime assert type_of(qkv_input_ragged).rank == 2
        comptime assert type_of(conv_weight).rank == 2
        comptime assert type_of(conv_state).rank == 3
        comptime assert type_of(slot_idx).rank == 1
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(checkpoint_tokens).rank == 2
        comptime assert type_of(checkpoint_rows).rank == 3
        comptime assert type_of(checkpoint_tokens).dtype == DType.int32
        comptime assert type_of(checkpoint_rows).dtype == DType.uint32
        var batch_size = Int(slot_idx.shape()[0].value())
        var tokens_tt = checkpoint_tokens.to_tile_tensor[.int32]()
        var rows_tt = checkpoint_rows.to_tile_tensor[.uint32]()
        var slots = Int(tokens_tt.dim[1]())
        if (
            Int(tokens_tt.dim[0]()) != batch_size
            or Int(rows_tt.dim[1]()) != batch_size
            or Int(rows_tt.dim[2]()) != slots
            or Int(checkpoint_layer) >= Int(rows_tt.dim[0]())
        ):
            raise Error(
                t"gated_delta_conv1d_fwd_checkpoint: checkpoint_tokens must be"
                t" [{batch_size}, C] and checkpoint_rows [num_layers,"
                t" {batch_size}, C] with layer row {checkpoint_layer} in"
                t" range, got [{Int(tokens_tt.dim[0]())}, {slots}] and"
                t" [{Int(rows_tt.dim[0]())}, {Int(rows_tt.dim[1]())},"
                t" {Int(rows_tt.dim[2]())}]"
            )
        if (
            batch_size > 0
            and slots > 0
            and not (
                Int(tokens_tt.dynamic_stride(1)) == 1
                and Int(tokens_tt.dynamic_stride(0)) == slots
                and Int(rows_tt.dynamic_stride(2)) == 1
                and Int(rows_tt.dynamic_stride(1)) == slots
                and Int(rows_tt.dynamic_stride(0)) == batch_size * slots
            )
        ):
            raise Error(
                "gated_delta_conv1d_fwd_checkpoint: checkpoint_tokens and"
                " checkpoint_rows must be dense"
            )
        GatedDeltaConv1dFwd[Self.write_state, Self.silu].launch[
            capture_input=False, checkpoint=True
        ](
            conv_output_ragged.to_tile_tensor(),
            qkv_input_ragged.to_tile_tensor[work_dtype](),
            conv_weight.to_tile_tensor[work_dtype](),
            conv_state.to_tile_tensor(),
            slot_idx.to_tile_tensor[.uint32](),
            input_row_offsets.to_tile_tensor[.uint32](),
            conv_output_ragged.to_tile_tensor(),
            0,
            ctx,
            checkpoint_slots=slots,
            checkpoint_rows=rows_tt.as_imm()
            .unsafe_ptr()
            .as_unsafe_any_origin()
            .unsafe_offset(Int(checkpoint_layer) * batch_size * slots),
            checkpoint_tokens=tokens_tt.as_imm()
            .unsafe_ptr()
            .as_unsafe_any_origin(),
        )


@extensibility.register_shape_function("gated_delta_conv1d_fwd_checkpoint")
def gated_delta_conv1d_fwd_checkpoint_shape(
    qkv_input_ragged: Some[Tensor],
    conv_weight: Some[Tensor],
    conv_state: Some[Tensor],
    slot_idx: Some[Tensor],
    input_row_offsets: Some[Tensor],
    checkpoint_tokens: Some[Tensor],
    checkpoint_rows: Some[Tensor],
    checkpoint_layer: UInt32,
) -> type_of(qkv_input_ragged.shape()):
    """Computes the output shape for `gated_delta_conv1d_fwd_checkpoint`: as
    `gated_delta_conv1d_fwd`'s, `qkv_input_ragged`'s shape."""
    comptime assert (
        type_of(qkv_input_ragged).rank == 2
    ), "qkv_input_ragged must be rank 2"
    comptime assert (
        type_of(checkpoint_tokens).rank == 2
    ), "checkpoint_tokens must be rank 2"
    comptime assert (
        type_of(checkpoint_rows).rank == 3
    ), "checkpoint_rows must be rank 3"
    return qkv_input_ragged.shape()


@extensibility.register("gated_delta_conv1d_verify_fwd")
struct GatedDeltaConv1dVerifyFwd[rollback: Bool, silu: Bool = False]:
    """`gated_delta_conv1d_fwd` in a speculative verify graph.

    The verify width `K` is the length of `verify_width`, whose contents are
    never read. At `K == 0` the window has no draft to reject, so the forward
    launch writes it and the rollback launch does nothing. At `K > 0` the
    forward launch only reads it and the rollback launch places it at the
    accepted length.

    A rollback launch at `K == 0` leaves `conv_output_ragged` unwritten.

    The forward launch at `K > 0` also copies each row that fits a slot of
    `qkv_window`, as one token and its `K` drafts do, into that slot for the
    rollback to replay. A longer row, as a prompt chunk mixed into the batch,
    is not copied: the forward writes its window at its last real token, so
    the copy stays `batch_size` slots long whatever the chunk. Every other
    launch leaves `qkv_window` unwritten.

    Parameters:
        rollback: Whether this is the rollback's launch.
        silu: Whether the forward launch stores its output through SiLU, as
            `gated_delta_conv1d_fwd`'s `silu` does. The rollback launch's
            output is never read, so it ignores this.

    Tensor Shapes:
        As `gated_delta_conv1d_fwd`, plus
        - qkv_window         : [batch_size * slot_len, conv_dim]     (OUT)
        - verify_width       : [K]                                   int64
    """

    @staticmethod
    def execute(
        conv_output_ragged: Some[Output & Tensor],
        qkv_window: Some[Output & Tensor],
        qkv_input_ragged: Some[Input & Tensor],
        conv_weight: Some[Input & Tensor],
        conv_state: Some[MutableInput & Tensor],
        slot_idx: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        verify_width: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(conv_output_ragged), TileTensorable)
        comptime assert conforms_to(type_of(qkv_window), TileTensorable)
        comptime assert conforms_to(type_of(qkv_input_ragged), TileTensorable)
        comptime assert conforms_to(type_of(conv_weight), TileTensorable)
        comptime assert conforms_to(type_of(conv_state), TileTensorable)
        comptime assert conforms_to(type_of(slot_idx), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(verify_width), TileTensorable)
        comptime work_dtype = type_of(conv_output_ragged).dtype
        comptime assert type_of(conv_output_ragged).rank == 2
        comptime assert type_of(qkv_window).rank == 2
        comptime assert type_of(qkv_input_ragged).rank == 2
        comptime assert type_of(conv_weight).rank == 2
        comptime assert type_of(conv_state).rank == 3
        comptime assert type_of(slot_idx).rank == 1
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(verify_width).rank == 1
        comptime assert type_of(verify_width).dtype == DType.int64
        var num_draft_tokens = Int(verify_width.shape()[0].value())
        var committed = num_draft_tokens == 0
        if Self.rollback and committed:
            return
        if committed or Self.rollback:
            GatedDeltaConv1dFwd[
                write_state=True, silu=Self.silu and not Self.rollback
            ].execute(
                conv_output_ragged,
                qkv_input_ragged,
                conv_weight,
                conv_state,
                slot_idx,
                input_row_offsets,
                ctx,
            )
        else:
            GatedDeltaConv1dFwd[write_state=False, silu=Self.silu].launch[
                capture_input=True
            ](
                conv_output_ragged.to_tile_tensor(),
                qkv_input_ragged.to_tile_tensor[work_dtype](),
                conv_weight.to_tile_tensor[work_dtype](),
                conv_state.to_tile_tensor(),
                slot_idx.to_tile_tensor[.uint32](),
                input_row_offsets.to_tile_tensor[.uint32](),
                qkv_window.to_tile_tensor[work_dtype](),
                num_draft_tokens,
                ctx,
            )


@extensibility.register("gated_delta_conv1d_verify_fwd_checkpoint")
struct GatedDeltaConv1dVerifyFwdCheckpoint[silu: Bool = False]:
    """The forward launch of `gated_delta_conv1d_verify_fwd` that also writes
    its prompt rows' checkpoint windows.

    Takes `gated_delta_conv1d_verify_fwd`'s tensors, then
    `checkpoint_tokens` (int32) and `checkpoint_rows` (uint32),
    `[batch_size, C]` each, as `gated_delta_conv1d_fwd_checkpoint` takes
    them. At `K == 0` it is that op. At `K > 0` a row of at most `K + 1`
    tokens (a token and its drafts) takes no checkpoint, and a longer row (a
    prompt chunk) ends in `K` tokens no state keeps: each `t` must be
    `0 < t < len_b - K`. The kernel traps on any other request.

    Parameters:
        silu: As `gated_delta_conv1d_verify_fwd`'s.
    """

    @staticmethod
    def execute(
        conv_output_ragged: Some[Output & Tensor],
        qkv_window: Some[Output & Tensor],
        qkv_input_ragged: Some[Input & Tensor],
        conv_weight: Some[Input & Tensor],
        conv_state: Some[MutableInput & Tensor],
        slot_idx: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        verify_width: Some[Input & Tensor],
        checkpoint_tokens: Some[Input & Tensor],
        checkpoint_rows: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(conv_output_ragged), TileTensorable)
        comptime assert conforms_to(type_of(qkv_window), TileTensorable)
        comptime assert conforms_to(type_of(qkv_input_ragged), TileTensorable)
        comptime assert conforms_to(type_of(conv_weight), TileTensorable)
        comptime assert conforms_to(type_of(conv_state), TileTensorable)
        comptime assert conforms_to(type_of(slot_idx), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(verify_width), TileTensorable)
        comptime assert conforms_to(type_of(checkpoint_tokens), TileTensorable)
        comptime assert conforms_to(type_of(checkpoint_rows), TileTensorable)
        comptime work_dtype = type_of(conv_output_ragged).dtype
        comptime assert type_of(qkv_window).rank == 2
        comptime assert type_of(verify_width).rank == 1
        comptime assert type_of(verify_width).dtype == DType.int64
        comptime assert type_of(checkpoint_tokens).rank == 2
        comptime assert type_of(checkpoint_rows).rank == 2
        comptime assert type_of(checkpoint_tokens).dtype == DType.int32
        comptime assert type_of(checkpoint_rows).dtype == DType.uint32
        var num_draft_tokens = Int(verify_width.shape()[0].value())
        var batch_size = Int(slot_idx.shape()[0].value())
        var tokens_tt = checkpoint_tokens.to_tile_tensor[.int32]()
        var rows_tt = checkpoint_rows.to_tile_tensor[.uint32]()
        var slots = Int(tokens_tt.dim[1]())
        if (
            Int(tokens_tt.dim[0]()) != batch_size
            or Int(rows_tt.dim[0]()) != batch_size
            or Int(rows_tt.dim[1]()) != slots
        ):
            raise Error(
                "gated_delta_conv1d_verify_fwd_checkpoint: checkpoint_tokens"
                " and checkpoint_rows must be [batch_size, C] each"
            )
        if (
            batch_size > 0
            and slots > 0
            and not (
                Int(tokens_tt.dynamic_stride(1)) == 1
                and Int(tokens_tt.dynamic_stride(0)) == slots
                and Int(rows_tt.dynamic_stride(1)) == 1
                and Int(rows_tt.dynamic_stride(0)) == slots
            )
        ):
            raise Error(
                "gated_delta_conv1d_verify_fwd_checkpoint: checkpoint_tokens"
                " and checkpoint_rows must be dense"
            )
        if num_draft_tokens == 0:
            # No draft to reject: the plain forward launch, which writes the
            # window, with this op's `[batch_size, C]` checkpoint rows.
            GatedDeltaConv1dFwd[write_state=True, silu=Self.silu].launch[
                capture_input=False, checkpoint=True
            ](
                conv_output_ragged.to_tile_tensor(),
                qkv_input_ragged.to_tile_tensor[work_dtype](),
                conv_weight.to_tile_tensor[work_dtype](),
                conv_state.to_tile_tensor(),
                slot_idx.to_tile_tensor[.uint32](),
                input_row_offsets.to_tile_tensor[.uint32](),
                conv_output_ragged.to_tile_tensor(),
                0,
                ctx,
                checkpoint_slots=slots,
                checkpoint_rows=rows_tt.as_imm()
                .unsafe_ptr()
                .as_unsafe_any_origin(),
                checkpoint_tokens=tokens_tt.as_imm()
                .unsafe_ptr()
                .as_unsafe_any_origin(),
            )
            return
        GatedDeltaConv1dFwd[write_state=False, silu=Self.silu].launch[
            capture_input=True, checkpoint=True
        ](
            conv_output_ragged.to_tile_tensor(),
            qkv_input_ragged.to_tile_tensor[work_dtype](),
            conv_weight.to_tile_tensor[work_dtype](),
            conv_state.to_tile_tensor(),
            slot_idx.to_tile_tensor[.uint32](),
            input_row_offsets.to_tile_tensor[.uint32](),
            qkv_window.to_tile_tensor[work_dtype](),
            num_draft_tokens,
            ctx,
            checkpoint_slots=slots,
            checkpoint_rows=rows_tt.as_imm()
            .unsafe_ptr()
            .as_unsafe_any_origin(),
            checkpoint_tokens=tokens_tt.as_imm()
            .unsafe_ptr()
            .as_unsafe_any_origin(),
        )


@extensibility.register("gated_delta_conv_replay")
struct GatedDeltaConvReplay:
    """Lands every layer's conv window at the accepted length, in one launch.

    The verify's forward launch keeps a copy of each layer's conv input,
    one verify-window slot per row. This op rewrites each request's pool
    window from the accepted rows of those copies, carrying the stored
    window when the accepted prefix is shorter, exactly the write the
    per-layer rollback loop made. A row the verify committed itself
    replays nothing, and nothing runs at a verify width of zero.

    The row table must hold a distinct pool row per (layer, request):
    blocks launch in parallel, so two layers sharing a row would race.

    The verify width is read only to skip the launch at zero. The
    window's row count is the plan's geometry and need not match the
    width: a rollback left enabled at a width other than the forward's
    replays the plan the caller built.

    Tensor Shapes:
        - conv_pool         : [max_slots, conv_dim, kernel_size - 1] (MUT)
        - conv_rows         : [num_layers, batch_size]              uint32
        - row_indices       : [plan_rows]                          uint32
        - replay_offsets    : [batch_size + 1]                     uint32
        - verify_width      : [K]                                  int64
        - windows           : num_layers tensors, each
                              [window_rows, conv_dim]
    """

    @staticmethod
    def execute[
        Windows: TypeList[Trait=Input & Tensor, ...],
        //,
    ](
        conv_pool: Some[MutableInput & Tensor],
        conv_rows: Some[Input & Tensor],
        row_indices: Some[Input & Tensor],
        replay_offsets: Some[Input & Tensor],
        verify_width: Some[Input & Tensor],
        windows: TensorTuple[*Windows],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(conv_pool), TileTensorable)
        comptime assert conforms_to(type_of(conv_rows), TileTensorable)
        comptime assert conforms_to(type_of(row_indices), TileTensorable)
        comptime assert conforms_to(type_of(replay_offsets), TileTensorable)
        comptime assert conforms_to(type_of(verify_width), TileTensorable)
        comptime assert type_of(conv_pool).rank == 3
        comptime assert type_of(conv_rows).rank == 2
        comptime assert type_of(row_indices).rank == 1
        comptime assert type_of(replay_offsets).rank == 1
        comptime assert type_of(verify_width).rank == 1
        comptime assert type_of(verify_width).dtype == DType.int64
        comptime assert (
            len(Windows) > 0
        ), "gated_delta_conv_replay needs one window per layer"
        comptime work_dtype = Windows[0].dtype
        comptime state_dtype = type_of(conv_pool).dtype
        comptime NUM_LAYERS = len(Windows)
        comptime for i in range(len(Windows)):
            comptime assert Windows[i].rank == 2
            comptime assert Windows[i].dtype == work_dtype
        comptime assert (
            ctx.target.is_gpu()
        ), "gated_delta_conv_replay is only supported on GPU."
        if Int(verify_width.shape()[0].value()) == 0:
            return
        var batch_size = Int(conv_rows.shape()[1].value())
        if batch_size == 0:
            return
        var conv_dim = Int(conv_pool.shape()[1].value())
        var state_len = Int(conv_pool.shape()[2].value())
        var window_rows = Int(windows[0].shape()[0].value())
        if (
            Int(conv_rows.shape()[0].value()) != NUM_LAYERS
            or window_rows % batch_size != 0
        ):
            raise Error(
                "gated_delta_conv_replay: the conv row table must hold one"
                " row per layer and every window must hold one slot per"
                " request"
            )
        if state_len != 3:
            raise Error(
                t"gated_delta_conv_replay: only kernel_size=4 windows are"
                t" compiled, got {state_len + 1}"
            )
        # The plan carries every row the launch reads, so the window's
        # row count is the plan's geometry, not the verify width's: a
        # rollback left enabled at a width the forward did not run at
        # must replay the plan the caller built, not be refused here.
        if (
            Int(replay_offsets.shape()[0].value()) != batch_size + 1
            or Int(row_indices.shape()[0].value()) != window_rows
        ):
            raise Error(
                "gated_delta_conv_replay: replay_offsets must hold one"
                " offset per request plus one and row_indices one row per"
                " window row"
            )

        comptime Ptr = ImmPointer[Scalar[work_dtype], ImmAnyOrigin]
        var window_ptrs = StaticTuple[Ptr, NUM_LAYERS]()
        comptime for i in range(NUM_LAYERS):
            comptime assert conforms_to(type_of(windows[i]), TileTensorable)
            var window_tt = windows[i].to_tile_tensor[work_dtype]().as_imm()
            if (
                Int(windows[i].shape()[1].value()) != conv_dim
                or Int(window_tt.layout.stride[0]().value()) != conv_dim
                or Int(window_tt.layout.stride[1]().value()) != 1
            ):
                raise Error(
                    "gated_delta_conv_replay: every window must be"
                    " [rows, conv_dim] with the pool's conv_dim"
                )
            window_ptrs[i] = window_tt.unsafe_ptr().as_unsafe_any_origin()

        var conv_pool_tt = conv_pool.to_tile_tensor()
        var conv_rows_tt = conv_rows.to_tile_tensor[.uint32]()
        var row_indices_tt = row_indices.to_tile_tensor[.uint32]()
        var replay_offsets_tt = replay_offsets.to_tile_tensor[.uint32]()
        comptime CONV_REPLAY_BLOCK_DIM = 128
        ctx.enqueue_function[
            gated_delta_conv_replay_gpu[
                work_dtype,
                state_dtype,
                NUM_LAYERS,
                3,
                CONV_REPLAY_BLOCK_DIM,
                conv_pool_tt.LayoutType,
                conv_rows_tt.LayoutType,
                row_indices_tt.LayoutType,
                replay_offsets_tt.LayoutType,
                conv_pool_tt.Engine,
            ]
        ](
            Int32(batch_size),
            Int32(conv_dim),
            Int32(Int(row_indices.shape()[0].value())),
            window_ptrs,
            conv_pool_tt,
            conv_rows_tt,
            row_indices_tt,
            replay_offsets_tt,
            execution_config=pdl_launch_config(
                grid_dim=(
                    batch_size * NUM_LAYERS,
                    ceildiv(conv_dim, CONV_REPLAY_BLOCK_DIM),
                ),
                block_dim=(CONV_REPLAY_BLOCK_DIM,),
                pdl_level=PDLLevel.ON,
            ),
        )


@fieldwise_init
struct _GatedDeltaRecurrenceShape(TrivialRegisterPassable):
    """The dims a gated-delta recurrence launch reads off its operands."""

    var batch_size: Int
    var num_value_heads: Int
    var num_key_heads: Int
    var key_dim: Int
    var key_head_dim: Int
    var value_head_dim: Int

    @staticmethod
    def of[
        work_dtype: DType,
        state_dtype: DType,
        //,
        op_name: StaticString,
    ](
        recurrence_output: TileTensor[work_dtype, ...],
        qkv_conv_output: TileTensor[work_dtype, ...],
        decay_per_token: TileTensor[work_dtype, ...],
        beta_per_token: TileTensor[work_dtype, ...],
        recurrent_state: TileTensor[state_dtype, ...],
        slot_idx: TileTensor[DType.uint32, ...],
        input_row_offsets: TileTensor[DType.uint32, ...],
    ) raises -> Self:
        """Validates the operands of a recurrence launch and returns their
        dims.

        Parameters:
            work_dtype: `DType` of the per-token tensors.
            state_dtype: `DType` of the state pool.
            op_name: The op the errors name.

        Args:
            recurrence_output: `[total_seq_len, value_dim]` output.
            qkv_conv_output: `[total_seq_len, conv_dim]` conv output.
            decay_per_token: `[total_seq_len, nv]` decays.
            beta_per_token: `[total_seq_len, nv]` beta gates.
            recurrent_state: `[max_slots, nv, KD, VD]` state pool.
            slot_idx: `[batch_size]` pool rows.
            input_row_offsets: `[batch_size + 1]` ragged offsets.

        Returns:
            The launch's dims.

        Raises:
            If the operands' shapes disagree.
        """
        comptime assert recurrence_output.rank == 2
        comptime assert qkv_conv_output.rank == 2
        comptime assert decay_per_token.rank == 2
        comptime assert beta_per_token.rank == 2
        comptime assert recurrent_state.rank == 4
        comptime assert slot_idx.rank == 1
        comptime assert input_row_offsets.rank == 1
        var total_seq_len = Int(qkv_conv_output.dim[0]())
        var conv_dim = Int(qkv_conv_output.dim[1]())
        var num_value_heads = Int(decay_per_token.dim[1]())
        var batch_size = Int(slot_idx.dim[0]())
        var key_head_dim = Int(recurrent_state.dim[2]())
        var value_head_dim = Int(recurrent_state.dim[3]())
        var value_dim = num_value_heads * value_head_dim
        # conv_dim = 2 * key_dim + value_dim.
        var key_dim = (conv_dim - value_dim) // 2
        if (
            conv_dim < value_dim
            or (conv_dim - value_dim) % 2 != 0
            or key_dim % key_head_dim != 0
        ):
            raise Error(
                op_name,
                ": conv_dim ",
                conv_dim,
                " is not two whole key widths of ",
                key_head_dim,
                "-dim heads plus the ",
                value_dim,
                "-wide value",
            )
        # The kernel indexes the pool by `slot_idx`, whose bounds the cache
        # guarantees, so only the shapes are checked here.
        if (
            Int(input_row_offsets.dim[0]()) != batch_size + 1
            or Int(recurrent_state.dim[0]()) == 0
            or Int(recurrent_state.dim[1]()) != num_value_heads
            or Int(decay_per_token.dim[0]()) != total_seq_len
            or Int(beta_per_token.dim[0]()) != total_seq_len
            or Int(beta_per_token.dim[1]()) != num_value_heads
            or Int(recurrence_output.dim[0]()) != total_seq_len
            or Int(recurrence_output.dim[1]()) != value_dim
        ):
            raise Error(
                op_name,
                ": expected batch_size + 1 row offsets, a nonempty pool of ",
                num_value_heads,
                " value heads, and decay, beta and output shaped to match",
                " the ",
                total_seq_len,
                " tokens",
            )
        return Self(
            batch_size=batch_size,
            num_value_heads=num_value_heads,
            num_key_heads=key_dim // key_head_dim,
            key_dim=key_dim,
            key_head_dim=key_head_dim,
            value_head_dim=value_head_dim,
        )


def _check_ring_record_stride[
    KEY_HEAD_DIM: Int, VALUE_HEAD_DIM: Int
](op_name: StaticString, record_stride: Int, group_size: Int) raises:
    """Raises unless a ring's records have room for a GQA group's fields."""
    var needed = gated_delta_ring_record_elements[KEY_HEAD_DIM, VALUE_HEAD_DIM](
        group_size
    )
    if record_stride < needed:
        raise Error(
            op_name,
            ": a ring record for ",
            group_size,
            " value heads per key head needs ",
            needed,
            " elements, got a stride of ",
            record_stride,
        )


@extensibility.register("gated_delta_recurrence_fwd")
struct GatedDeltaRecurrenceFwd:
    """Gated DeltaNet recurrence forward pass (Pass 2 of two-pass prefill).

    Reads/writes a single mutable recurrent-state pool of shape
    `[max_slots, num_value_heads, key_head_dim, value_head_dim]` in place
    at slot `slot_idx[batch_item]`. No state-out tensor; the only output
    is the per-token recurrence output.

    Tensor Shapes:
        - recurrence_output : [total_seq_len, value_dim]                  (OUT)
        - qkv_conv_output   : [total_seq_len, conv_dim]
        - decay_per_token   : [total_seq_len, num_value_heads]
        - beta_per_token    : [total_seq_len, num_value_heads]
        - recurrent_state   : [max_slots, num_value_heads, KD, VD]        (MUT)
        - slot_idx          : [batch_size]                          uint32
        - input_row_offsets : [batch_size + 1]                      uint32
    """

    @staticmethod
    def execute(
        recurrence_output: Some[Output & Tensor],
        qkv_conv_output: Some[Input & Tensor],
        decay_per_token: Some[Input & Tensor],
        beta_per_token: Some[Input & Tensor],
        recurrent_state: Some[MutableInput & Tensor],
        slot_idx: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(recurrence_output), TileTensorable)
        comptime assert conforms_to(type_of(qkv_conv_output), TileTensorable)
        comptime assert conforms_to(type_of(decay_per_token), TileTensorable)
        comptime assert conforms_to(type_of(beta_per_token), TileTensorable)
        comptime assert conforms_to(type_of(recurrent_state), TileTensorable)
        comptime assert conforms_to(type_of(slot_idx), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime work_dtype = type_of(recurrence_output).dtype
        Self.launch["gated_delta_recurrence_fwd", checkpoint=False](
            recurrence_output.to_tile_tensor(),
            qkv_conv_output.to_tile_tensor[work_dtype](),
            decay_per_token.to_tile_tensor[work_dtype](),
            beta_per_token.to_tile_tensor[work_dtype](),
            recurrent_state.to_tile_tensor(),
            slot_idx.to_tile_tensor[.uint32](),
            input_row_offsets.to_tile_tensor[.uint32](),
            ctx,
        )

    @staticmethod
    def launch[
        work_dtype: DType,
        state_dtype: DType,
        //,
        op_name: StaticString,
        checkpoint: Bool,
    ](
        recurrence_output: TileTensor[mut=True, work_dtype, ...],
        qkv_conv_output: TileTensor[work_dtype, ...],
        decay_per_token: TileTensor[work_dtype, ...],
        beta_per_token: TileTensor[work_dtype, ...],
        recurrent_state: TileTensor[mut=True, state_dtype, ...],
        slot_idx: TileTensor[DType.uint32, ...],
        input_row_offsets: TileTensor[DType.uint32, ...],
        ctx: DeviceContext,
        checkpoint_slots: Int = 0,
        checkpoint_rows: Optional[
            ImmPointer[Scalar[DType.uint32], ImmAnyOrigin]
        ] = None,
        checkpoint_tokens: Optional[
            ImmPointer[Scalar[DType.int32], ImmAnyOrigin]
        ] = None,
    ) raises:
        """Launches the recurrence. With `checkpoint`,
        `gated_delta_recurrence_fwd_checkpoint_gpu` runs instead and also
        writes each row's checkpoint states from `checkpoint_rows` and
        `checkpoint_tokens` (`[batch_size, checkpoint_slots]` each, required
        then)."""
        comptime assert recurrence_output.rank == 2
        comptime assert qkv_conv_output.rank == 2
        comptime assert decay_per_token.rank == 2
        comptime assert beta_per_token.rank == 2
        comptime assert recurrent_state.rank == 4
        comptime assert slot_idx.rank == 1
        comptime assert input_row_offsets.rank == 1
        var shape = _GatedDeltaRecurrenceShape.of[op_name](
            recurrence_output,
            qkv_conv_output,
            decay_per_token,
            beta_per_token,
            recurrent_state,
            slot_idx,
            input_row_offsets,
        )

        comptime assert (
            ctx.target.is_gpu()
        ), "gated_delta_recurrence_fwd is only supported on GPU."

        # NOTE: Only (key_head_dim=128, value_head_dim=128) is currently
        # compiled (Qwen3.5 default). To support a new model with different
        # head dims, add a further elif branch here following the same pattern.
        if shape.key_head_dim == 128 and shape.value_head_dim == 128:
            comptime kKD = 128
            comptime kVD = 128
            # One CTA per (batch_item, value_head).
            var config = pdl_launch_config(
                grid_dim=(shape.batch_size * shape.num_value_heads,),
                block_dim=(kVD,),
                pdl_level=PDLLevel.ON,
            )
            comptime if checkpoint:
                if not checkpoint_rows or not checkpoint_tokens:
                    raise Error(
                        op_name,
                        (
                            ": a checkpoint launch needs checkpoint_rows and"
                            " checkpoint_tokens"
                        ),
                    )
                ctx.enqueue_function[
                    gated_delta_recurrence_fwd_checkpoint_gpu[
                        work_dtype,
                        state_dtype,
                        kKD,
                        kVD,
                        recurrence_output.LayoutType,
                        qkv_conv_output.LayoutType,
                        decay_per_token.LayoutType,
                        beta_per_token.LayoutType,
                        recurrent_state.LayoutType,
                        slot_idx.LayoutType,
                        input_row_offsets.LayoutType,
                        recurrence_output.Engine,
                    ]
                ](
                    Int32(shape.batch_size),
                    Int32(shape.num_value_heads),
                    Int32(shape.num_key_heads),
                    Int32(shape.key_dim),
                    recurrence_output,
                    recurrent_state,
                    slot_idx,
                    qkv_conv_output,
                    decay_per_token,
                    beta_per_token,
                    input_row_offsets,
                    Int32(checkpoint_slots),
                    checkpoint_rows.value(),
                    checkpoint_tokens.value(),
                    execution_config=config,
                )
            else:
                ctx.enqueue_function[
                    gated_delta_recurrence_fwd_gpu[
                        work_dtype,
                        state_dtype,
                        kKD,
                        kVD,
                        recurrence_output.LayoutType,
                        qkv_conv_output.LayoutType,
                        decay_per_token.LayoutType,
                        beta_per_token.LayoutType,
                        recurrent_state.LayoutType,
                        slot_idx.LayoutType,
                        input_row_offsets.LayoutType,
                        recurrence_output.Engine,
                    ]
                ](
                    Int32(shape.batch_size),
                    Int32(shape.num_value_heads),
                    Int32(shape.num_key_heads),
                    Int32(shape.key_dim),
                    recurrence_output,
                    recurrent_state,
                    slot_idx,
                    qkv_conv_output,
                    decay_per_token,
                    beta_per_token,
                    input_row_offsets,
                    execution_config=config,
                )
        else:
            raise Error(
                String(
                    t"{op_name}: unsupported (key_head_dim, "
                    t"value_head_dim) = ({shape.key_head_dim}, "
                    t"{shape.value_head_dim}). Only (128, 128) is currently "
                    t"compiled; add a new elif branch in kernels to support "
                    t"other sizes."
                )
            )


@extensibility.register("gated_delta_recurrence_fwd_checkpoint")
struct GatedDeltaRecurrenceFwdCheckpoint:
    """`gated_delta_recurrence_fwd` that also writes rows' states at given
    tokens.

    Takes `gated_delta_recurrence_fwd`'s tensors, then two more,
    `[batch_size, C]` each:

    - checkpoint_tokens: int32. Row b's slot c asks for the state as it
      stands after the row's first `t = checkpoint_tokens[b, c]` tokens in
      this call, or for none with -1. Used slots come first, in ascending
      `t`, each `0 < t < len_b`; the kernel traps otherwise.
    - checkpoint_rows: uint32. The pool slot, in `slot_idx`'s space, that
      takes that state.

    A requested slot gets what a call that ended at `t` would leave in the
    row's own slot. The output and every other pool slot are those of
    `gated_delta_recurrence_fwd`. A checkpoint slot must be no row's
    `slot_idx` slot, nor another checkpoint's slot.
    """

    @staticmethod
    def execute(
        recurrence_output: Some[Output & Tensor],
        qkv_conv_output: Some[Input & Tensor],
        decay_per_token: Some[Input & Tensor],
        beta_per_token: Some[Input & Tensor],
        recurrent_state: Some[MutableInput & Tensor],
        slot_idx: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        checkpoint_tokens: Some[Input & Tensor],
        checkpoint_rows: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(recurrence_output), TileTensorable)
        comptime assert conforms_to(type_of(qkv_conv_output), TileTensorable)
        comptime assert conforms_to(type_of(decay_per_token), TileTensorable)
        comptime assert conforms_to(type_of(beta_per_token), TileTensorable)
        comptime assert conforms_to(type_of(recurrent_state), TileTensorable)
        comptime assert conforms_to(type_of(slot_idx), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(checkpoint_tokens), TileTensorable)
        comptime assert conforms_to(type_of(checkpoint_rows), TileTensorable)
        comptime assert type_of(checkpoint_tokens).rank == 2
        comptime assert type_of(checkpoint_rows).rank == 2
        comptime assert type_of(checkpoint_tokens).dtype == DType.int32
        comptime assert type_of(checkpoint_rows).dtype == DType.uint32
        comptime work_dtype = type_of(recurrence_output).dtype
        var batch_size = Int(slot_idx.shape()[0].value())
        var tokens_tt = checkpoint_tokens.to_tile_tensor[.int32]()
        var rows_tt = checkpoint_rows.to_tile_tensor[.uint32]()
        var slots = Int(tokens_tt.dim[1]())
        if (
            Int(tokens_tt.dim[0]()) != batch_size
            or Int(rows_tt.dim[0]()) != batch_size
            or Int(rows_tt.dim[1]()) != slots
        ):
            raise Error(
                t"gated_delta_recurrence_fwd_checkpoint: checkpoint_tokens"
                t" and checkpoint_rows must be [{batch_size}, C] each, got"
                t" [{Int(tokens_tt.dim[0]())}, {slots}] and"
                t" [{Int(rows_tt.dim[0]())}, {Int(rows_tt.dim[1]())}]"
            )
        if (
            batch_size > 0
            and slots > 0
            and not (
                Int(tokens_tt.dynamic_stride(1)) == 1
                and Int(tokens_tt.dynamic_stride(0)) == slots
                and Int(rows_tt.dynamic_stride(1)) == 1
                and Int(rows_tt.dynamic_stride(0)) == slots
            )
        ):
            raise Error(
                "gated_delta_recurrence_fwd_checkpoint: checkpoint_tokens and"
                " checkpoint_rows must be dense"
            )
        GatedDeltaRecurrenceFwd.launch[
            "gated_delta_recurrence_fwd_checkpoint", checkpoint=True
        ](
            recurrence_output.to_tile_tensor(),
            qkv_conv_output.to_tile_tensor[work_dtype](),
            decay_per_token.to_tile_tensor[work_dtype](),
            beta_per_token.to_tile_tensor[work_dtype](),
            recurrent_state.to_tile_tensor(),
            slot_idx.to_tile_tensor[.uint32](),
            input_row_offsets.to_tile_tensor[.uint32](),
            ctx,
            checkpoint_slots=slots,
            checkpoint_rows=rows_tt.as_imm()
            .unsafe_ptr()
            .as_unsafe_any_origin(),
            checkpoint_tokens=tokens_tt.as_imm()
            .unsafe_ptr()
            .as_unsafe_any_origin(),
        )


@extensibility.register_shape_function("gated_delta_recurrence_fwd_checkpoint")
def gated_delta_recurrence_fwd_checkpoint_shape(
    qkv_conv_output: Some[Tensor],
    decay_per_token: Some[Tensor],
    beta_per_token: Some[Tensor],
    recurrent_state: Some[Tensor],
    slot_idx: Some[Tensor],
    input_row_offsets: Some[Tensor],
    checkpoint_tokens: Some[Tensor],
    checkpoint_rows: Some[Tensor],
) -> DynamicCoord[.int, 2]:
    """Computes the output shape for `gated_delta_recurrence_fwd_checkpoint`:
    as `gated_delta_recurrence_fwd`'s."""
    comptime assert (
        type_of(checkpoint_tokens).rank == 2
    ), "checkpoint_tokens must be rank 2"
    comptime assert (
        type_of(checkpoint_rows).rank == 2
    ), "checkpoint_rows must be rank 2"
    return gated_delta_recurrence_fwd_shape(
        qkv_conv_output,
        decay_per_token,
        beta_per_token,
        recurrent_state,
        slot_idx,
        input_row_offsets,
    )


@extensibility.register_shape_function("gated_delta_recurrence_fwd")
def gated_delta_recurrence_fwd_shape(
    qkv_conv_output: Some[Tensor],
    decay_per_token: Some[Tensor],
    beta_per_token: Some[Tensor],
    recurrent_state: Some[Tensor],
    slot_idx: Some[Tensor],
    input_row_offsets: Some[Tensor],
) -> DynamicCoord[.int, 2]:
    """Computes the output shape for the `gated_delta_recurrence_fwd` graph op.

    Args:
        qkv_conv_output: Ragged conv output of shape
            `[total_seq_len, conv_dim]`.
        decay_per_token: Per-token decay factors of shape
            `[total_seq_len, num_value_heads]`.
        beta_per_token: Per-token beta gates of shape
            `[total_seq_len, num_value_heads]`.
        recurrent_state: Mutable recurrent-state pool of shape
            `[max_slots, num_value_heads, key_head_dim, value_head_dim]`.
        slot_idx: Per-batch slot indices into the recurrent-state pool,
            shape `[batch_size]`.
        input_row_offsets: Cumulative row offsets per batch, shape
            `[batch_size + 1]`.
    """
    comptime assert (
        type_of(qkv_conv_output).rank == 2
    ), "qkv_conv_output must be rank 2"
    comptime assert (
        type_of(decay_per_token).rank == 2
    ), "decay_per_token must be rank 2"
    comptime assert (
        type_of(beta_per_token).rank == 2
    ), "beta_per_token must be rank 2"
    comptime assert (
        type_of(recurrent_state).rank == 4
    ), "recurrent_state must be rank 4"
    comptime assert (
        type_of(decay_per_token).dtype == type_of(qkv_conv_output).dtype
        and type_of(beta_per_token).dtype == type_of(qkv_conv_output).dtype
    ), "qkv_conv_output, decay_per_token, and beta_per_token must share a dtype"
    comptime assert type_of(slot_idx).rank == 1, "slot_idx must be rank 1"
    comptime assert (
        type_of(slot_idx).dtype == .uint32
    ), "slot_idx dtype must be uint32"
    comptime assert (
        type_of(input_row_offsets).rank == 1
    ), "input_row_offsets must be rank 1"
    comptime assert (
        type_of(input_row_offsets).dtype == .uint32
    ), "input_row_offsets dtype must be uint32"
    # recurrence_output: [total_seq_len, value_dim]
    var qkv_conv_output_shape = qkv_conv_output.shape()
    var decay_per_token_shape = decay_per_token.shape()
    var recurrent_state_shape = recurrent_state.shape()
    var total_seq_len = Int(qkv_conv_output_shape[0])
    var num_value_heads = Int(decay_per_token_shape[1])
    var value_head_dim = Int(recurrent_state_shape[3])
    var value_dim = num_value_heads * value_head_dim
    return DynamicCoord[.int, 2](total_seq_len, value_dim)


def _gated_delta_ring_lengths(static_len: Int) -> List[Int]:
    var lengths = List[Int]()
    comptime for ring_len in [2, 4, 8, 16]:
        if static_len < 0 or ring_len == static_len:
            lengths.append(ring_len)
    return lengths^


@extensibility.register("gated_delta_recurrence_verify_ring_fwd")
struct GatedDeltaRecurrenceVerifyRingFwd:
    """Gated DeltaNet recurrence over a speculative verify window.

    Produces the same `recurrence_output` as `gated_delta_recurrence_fwd`
    without writing `recurrent_state`. Each token writes its decay, raw key
    and delta factor to its request's `ring` row, which
    `gated_delta_state_fold` applies to the pool once acceptance is known.

    The verify width `K` is the length of `verify_width`, whose contents are
    never read. At `K == 0` there is no draft to reject, so this runs
    `gated_delta_recurrence_fwd` on `recurrent_state` instead and writes no
    ring record. The fold skips at the same width. At `K > 0` a row of at
    most one token and its drafts records; a longer row, as a prompt mixed
    into a verify batch, records nothing and commits its state at its last
    real token, so the graph folds it with zero. With `skip_long_rows` such
    a row writes zeros over its outputs and leaves the state to the
    caller's chunked forward. With `ragged_rows`, rows may hold fewer than
    `K + 1` tokens, so the launch never infers from the token count that no
    row is long.

    Tensor Shapes:
        - recurrence_output  : [total_seq_len, value_dim]                 (OUT)
        - qkv_conv_output    : [total_seq_len, conv_dim]
        - decay_per_token    : [total_seq_len, num_value_heads]
        - beta_per_token     : [total_seq_len, num_value_heads]
        - recurrent_state    : [max_slots, num_value_heads, KD, VD]       (MUT)
        - ring               : [ring_rows, num_key_heads, RING_LEN,
                                record_stride]                          (MUT)
        - slot_idx           : [batch_size]                         uint32
        - ring_slot_idx      : [batch_size]                         uint32
        - input_row_offsets  : [batch_size + 1]                     uint32
        - verify_width       : [K]                                  int64
    """

    @staticmethod
    def execute[
        skip_long_rows: Bool = False,
        ragged_rows: Bool = False,
    ](
        recurrence_output: Some[Output & Tensor],
        qkv_conv_output: Some[Input & Tensor],
        decay_per_token: Some[Input & Tensor],
        beta_per_token: Some[Input & Tensor],
        recurrent_state: Some[MutableInput & Tensor],
        ring: Some[MutableInput & Tensor],
        slot_idx: Some[Input & Tensor],
        ring_slot_idx: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        verify_width: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(recurrence_output), TileTensorable)
        comptime assert conforms_to(type_of(qkv_conv_output), TileTensorable)
        comptime assert conforms_to(type_of(decay_per_token), TileTensorable)
        comptime assert conforms_to(type_of(beta_per_token), TileTensorable)
        comptime assert conforms_to(type_of(recurrent_state), TileTensorable)
        comptime assert conforms_to(type_of(ring), TileTensorable)
        comptime assert conforms_to(type_of(slot_idx), TileTensorable)
        comptime assert conforms_to(type_of(ring_slot_idx), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(verify_width), TileTensorable)
        comptime work_dtype = type_of(recurrence_output).dtype
        comptime state_dtype = type_of(recurrent_state).dtype
        comptime ring_dtype = type_of(ring).dtype
        comptime assert type_of(recurrence_output).rank == 2
        comptime assert type_of(qkv_conv_output).rank == 2
        comptime assert type_of(decay_per_token).rank == 2
        comptime assert type_of(beta_per_token).rank == 2
        comptime assert type_of(recurrent_state).rank == 4
        comptime assert type_of(ring).rank == 4
        comptime assert type_of(slot_idx).rank == 1
        comptime assert type_of(ring_slot_idx).rank == 1
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(verify_width).rank == 1
        comptime assert type_of(verify_width).dtype == DType.int64
        var num_draft_tokens = Int(verify_width.shape()[0].value())
        if num_draft_tokens == 0:
            GatedDeltaRecurrenceFwd.execute(
                recurrence_output,
                qkv_conv_output,
                decay_per_token,
                beta_per_token,
                recurrent_state,
                slot_idx,
                input_row_offsets,
                ctx,
            )
            return

        var recurrence_output_tt = recurrence_output.to_tile_tensor()
        var qkv_conv_output_tt = qkv_conv_output.to_tile_tensor[work_dtype]()
        var decay_per_token_tt = decay_per_token.to_tile_tensor[work_dtype]()
        var beta_per_token_tt = beta_per_token.to_tile_tensor[work_dtype]()
        var recurrent_state_tt = recurrent_state.to_tile_tensor()
        var slot_idx_tt = slot_idx.to_tile_tensor[.uint32]()
        var input_row_offsets_tt = input_row_offsets.to_tile_tensor[.uint32]()
        var shape = _GatedDeltaRecurrenceShape.of[
            "gated_delta_recurrence_verify_ring_fwd"
        ](
            recurrence_output_tt,
            qkv_conv_output_tt,
            decay_per_token_tt,
            beta_per_token_tt,
            recurrent_state_tt,
            slot_idx_tt,
            input_row_offsets_tt,
        )
        var ring_len = Int(ring.shape()[2].value())
        if num_draft_tokens + 1 > ring_len:
            raise Error(
                "gated_delta_recurrence_verify_ring_fwd: a verify of ",
                num_draft_tokens,
                " drafts needs a ring of at least ",
                num_draft_tokens + 1,
                " records, got ",
                ring_len,
            )
        if (
            Int(ring.shape()[1].value()) != shape.num_key_heads
            or Int(ring_slot_idx.shape()[0].value()) != shape.batch_size
        ):
            raise Error(
                "gated_delta_recurrence_verify_ring_fwd: the ring must hold ",
                shape.num_key_heads,
                " key heads and its row table ",
                shape.batch_size,
                " rows, got ",
                Int(ring.shape()[1].value()),
                " and ",
                Int(ring_slot_idx.shape()[0].value()),
            )

        var ring_tt = ring.to_tile_tensor()
        var ring_slot_idx_tt = ring_slot_idx.to_tile_tensor[.uint32]()

        comptime assert (
            ctx.target.is_gpu()
        ), "gated_delta_recurrence_verify_ring_fwd is only supported on GPU."

        # A step of exactly one token and its drafts per row has no long row,
        # unless rows can be narrower than that, where the sum proves nothing.
        var total_seq_len = Int(qkv_conv_output_tt.dim[0]())
        var records_only = not ragged_rows and (
            total_seq_len == shape.batch_size * (num_draft_tokens + 1)
        )
        var dispatched = False
        if shape.key_head_dim == 128 and shape.value_head_dim == 128:
            _check_ring_record_stride[128, 128](
                "gated_delta_recurrence_verify_ring_fwd",
                Int(ring.shape()[3].value()),
                shape.num_value_heads // shape.num_key_heads,
            )
            comptime for kRING_LEN in _gated_delta_ring_lengths(
                type_of(ring_tt).static_shape[2]
            ):
                # The three flag variants; (False, False) is the plain
                # verify, which a mixed batch with skip off still takes.
                comptime for kRECORDS_ONLY, kSKIP in [
                    (True, False),
                    (False, True),
                    (False, False),
                ]:
                    # A records-only batch has no long row, so it runs the
                    # plain records-only kernel.
                    if (
                        ring_len == kRING_LEN
                        and records_only == kRECORDS_ONLY
                        and (skip_long_rows and not records_only) == kSKIP
                    ):
                        dispatched = True
                        # v2 is bit-identical to v1 on sm_100 only; AMD
                        # lowers the chains differently. B200 is sm_100a.
                        comptime RingKernel = (
                            gated_delta_recurrence_verify_ring_v2_gpu if (
                                ctx.target.is_nvidia_gpu["sm_100"]()
                                or ctx.target.is_nvidia_gpu["sm_100a"]()
                            ) else gated_delta_recurrence_verify_ring_gpu
                        )
                        ctx.enqueue_function[
                            RingKernel[
                                work_dtype,
                                state_dtype,
                                ring_dtype,
                                128,
                                128,
                                kRING_LEN,
                                recurrence_output_tt.LayoutType,
                                qkv_conv_output_tt.LayoutType,
                                decay_per_token_tt.LayoutType,
                                beta_per_token_tt.LayoutType,
                                recurrent_state_tt.LayoutType,
                                slot_idx_tt.LayoutType,
                                input_row_offsets_tt.LayoutType,
                                ring_tt.LayoutType,
                                ring_slot_idx_tt.LayoutType,
                                recurrence_output_tt.Engine,
                                kRECORDS_ONLY,
                                kSKIP,
                            ]
                        ](
                            Int32(shape.batch_size),
                            Int32(shape.num_value_heads),
                            Int32(shape.num_key_heads),
                            Int32(shape.key_dim),
                            Int32(num_draft_tokens),
                            recurrence_output_tt,
                            recurrent_state_tt,
                            slot_idx_tt,
                            qkv_conv_output_tt,
                            decay_per_token_tt,
                            beta_per_token_tt,
                            input_row_offsets_tt,
                            ring_tt,
                            ring_slot_idx_tt,
                            execution_config=pdl_launch_config(
                                grid_dim=(
                                    shape.batch_size * shape.num_value_heads,
                                ),
                                block_dim=(128,),
                                pdl_level=PDLLevel.ON,
                            ),
                        )
        if not dispatched:
            raise Error(
                "gated_delta_recurrence_verify_ring_fwd: unsupported",
                " (key_head_dim, value_head_dim, ring_len) = (",
                shape.key_head_dim,
                ", ",
                shape.value_head_dim,
                ", ",
                ring_len,
                "). Only (128, 128) at ring_len in {2, 4, 8, 16} is compiled.",
            )


@extensibility.register_shape_function("gated_delta_recurrence_verify_ring_fwd")
def gated_delta_recurrence_verify_ring_fwd_shape(
    qkv_conv_output: Some[Tensor],
    decay_per_token: Some[Tensor],
    beta_per_token: Some[Tensor],
    recurrent_state: Some[Tensor],
    ring: Some[Tensor],
    slot_idx: Some[Tensor],
    ring_slot_idx: Some[Tensor],
    input_row_offsets: Some[Tensor],
    verify_width: Some[Tensor],
) -> DynamicCoord[.int, 2]:
    """Computes the output shape for `gated_delta_recurrence_verify_ring_fwd`.

    The output is `[total_seq_len, value_dim]`. The ring is written in place.

    Args:
        qkv_conv_output: Ragged conv output, `[total_seq_len, conv_dim]`.
        decay_per_token: Per-token decays, `[total_seq_len, nv]`.
        beta_per_token: Per-token beta gates, `[total_seq_len, nv]`.
        recurrent_state: Live pool, `[max_slots, nv, KD, VD]`.
        ring: Ring pool, `[ring_rows, nk, RING_LEN, record_stride]`.
        slot_idx: Live pool row per batch item, `[batch_size]`.
        ring_slot_idx: Ring row per batch item, `[batch_size]`.
        input_row_offsets: Ragged offsets, `[batch_size + 1]`.
        verify_width: `[K]`, read for its shape only.
    """
    comptime assert type_of(ring).rank == 4, "ring must be rank 4"
    comptime assert (
        type_of(ring_slot_idx).dtype == .uint32
    ), "ring_slot_idx dtype must be uint32"
    comptime assert (
        type_of(verify_width).rank == 1
    ), "verify_width must be rank 1"
    return gated_delta_recurrence_fwd_shape(
        qkv_conv_output,
        decay_per_token,
        beta_per_token,
        recurrent_state,
        slot_idx,
        input_row_offsets,
    )


@extensibility.register("gated_delta_state_fold")
struct GatedDeltaStateFold:
    """Applies a speculative verify's accepted records to the state pool.

    Advances `recurrent_state` over the first `num_accepted[b]` records
    written by `gated_delta_recurrence_verify_ring_fwd`, for every layer in
    one launch. A row with `num_accepted[b] == 0` is left unchanged.

    The verify width `K` is the length of `verify_width`, whose contents are
    never read. At `K == 0` the verify wrote no records and landed the state
    itself, so nothing is launched.

    Tensor Shapes:
        - recurrent_state  : [max_slots, num_value_heads, KD, VD]         (MUT)
        - ring             : [ring_rows, num_key_heads, RING_LEN,
                              record_stride]
        - row_ids          : [num_layers, batch_size]                uint32
        - ring_row_ids     : [num_layers, batch_size]                uint32
        - num_accepted     : [batch_size]                            uint32
        - verify_width     : [K]                                     int64
    """

    @staticmethod
    def execute(
        recurrent_state: Some[MutableInput & Tensor],
        # Mutable, though only read, to order the fold after the verify.
        ring: Some[MutableInput & Tensor],
        row_ids: Some[Input & Tensor],
        ring_row_ids: Some[Input & Tensor],
        num_accepted: Some[Input & Tensor],
        verify_width: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(recurrent_state), TileTensorable)
        comptime assert conforms_to(type_of(ring), TileTensorable)
        comptime assert conforms_to(type_of(row_ids), TileTensorable)
        comptime assert conforms_to(type_of(ring_row_ids), TileTensorable)
        comptime assert conforms_to(type_of(num_accepted), TileTensorable)
        comptime assert conforms_to(type_of(verify_width), TileTensorable)
        comptime state_dtype = type_of(recurrent_state).dtype
        comptime ring_dtype = type_of(ring).dtype
        comptime assert type_of(recurrent_state).rank == 4
        comptime assert type_of(ring).rank == 4
        comptime assert type_of(row_ids).rank == 2
        comptime assert type_of(ring_row_ids).rank == 2
        comptime assert type_of(num_accepted).rank == 1
        comptime assert type_of(verify_width).rank == 1
        comptime assert type_of(verify_width).dtype == DType.int64
        if Int(verify_width.shape()[0].value()) == 0:
            return
        var num_layers = Int(row_ids.shape()[0].value())
        var batch_size = Int(row_ids.shape()[1].value())
        var num_value_heads = Int(recurrent_state.shape()[1].value())
        var num_key_heads = Int(ring.shape()[1].value())
        var key_head_dim = Int(recurrent_state.shape()[2].value())
        var value_head_dim = Int(recurrent_state.shape()[3].value())
        var ring_len = Int(ring.shape()[2].value())

        if (
            Int(ring_row_ids.shape()[0].value()) != num_layers
            or Int(ring_row_ids.shape()[1].value()) != batch_size
            or Int(num_accepted.shape()[0].value()) != batch_size
        ):
            raise Error(
                "gated_delta_state_fold: the ring row table must match the",
                " state's [",
                num_layers,
                ", ",
                batch_size,
                "] and num_accepted hold ",
                batch_size,
                " entries",
            )
        if num_key_heads == 0 or num_value_heads % num_key_heads != 0:
            raise Error(
                "gated_delta_state_fold: ",
                num_value_heads,
                " value heads do not divide into the ring's ",
                num_key_heads,
                " key heads",
            )

        var recurrent_state_tt = recurrent_state.to_tile_tensor()
        var ring_tt = ring.to_tile_tensor()
        var row_ids_tt = row_ids.to_tile_tensor[.uint32]()
        var ring_row_ids_tt = ring_row_ids.to_tile_tensor[.uint32]()
        var num_accepted_tt = num_accepted.to_tile_tensor[.uint32]()

        comptime assert (
            ctx.target.is_gpu()
        ), "gated_delta_state_fold is only supported on GPU."

        var dispatched = False
        if key_head_dim == 128 and value_head_dim == 128:
            _check_ring_record_stride[128, 128](
                "gated_delta_state_fold",
                Int(ring.shape()[3].value()),
                num_value_heads // num_key_heads,
            )
            comptime for kRING_LEN in _gated_delta_ring_lengths(
                type_of(ring_tt).static_shape[2]
            ):
                if ring_len == kRING_LEN:
                    dispatched = True
                    ctx.enqueue_function[
                        gated_delta_state_fold_gpu[
                            state_dtype,
                            ring_dtype,
                            128,
                            128,
                            kRING_LEN,
                            recurrent_state_tt.LayoutType,
                            row_ids_tt.LayoutType,
                            ring_tt.LayoutType,
                            ring_row_ids_tt.LayoutType,
                            num_accepted_tt.LayoutType,
                            recurrent_state_tt.Engine,
                            KEY_DIM_TILE=16,
                        ]
                    ](
                        Int32(batch_size),
                        Int32(num_layers),
                        Int32(num_value_heads),
                        Int32(num_key_heads),
                        recurrent_state_tt,
                        row_ids_tt,
                        ring_tt,
                        ring_row_ids_tt,
                        num_accepted_tt,
                        execution_config=pdl_launch_config(
                            grid_dim=(
                                batch_size * num_layers * num_value_heads,
                            ),
                            block_dim=(128,),
                            pdl_level=PDLLevel.ON,
                        ),
                    )
        if not dispatched:
            raise Error(
                "gated_delta_state_fold: unsupported (key_head_dim,",
                " value_head_dim, ring_len) = (",
                key_head_dim,
                ", ",
                value_head_dim,
                ", ",
                ring_len,
                "). Only (128, 128) at ring_len in {2, 4, 8, 16} is compiled.",
            )


def _ssd_chunked_min_tokens() -> Int:
    """Returns the prefill token count from which the chunked SSD scan runs.

    `MODULAR_SSD_CHUNKED_MIN_TOKENS` overrides the default of 512 tokens; a
    huge value pins the serial scan.
    """
    var v = getenv("MODULAR_SSD_CHUNKED_MIN_TOKENS")
    if v.byte_length() > 0:
        try:
            return Int(v)
        except:
            pass
    return 512


@extensibility.register("mamba2_ssd_chunk_scan_varlen_fwd_inplace")
struct Mamba2SSDChunkScanVarlenFwdInplace[dt_softplus: Bool = True]:
    """Varlen Mamba-2 SSD chunked scan with an in-place SSM state pool.

    Matches `mamba_chunk_scan_combined` semantics for the Nemotron-H
    `NemotronHMamba2Mixer`: per-head scalar `A`, grouped `B`/`C`, per-head
    `dt` + `dt_bias` softplus, and a state reset at each `query_start_loc`
    boundary. Gating `z` and `MambaRMSNormGated` are applied outside this op.

    Each sequence starts from `ssm_pool[cache_indices[b]]` when
    `has_initial_state[b]` is set, and its final state is written back to the
    same slot, so the graph never round-trips the pool. The kernel math lives
    in `state_space.mamba2_ssd_scan` (token-serial scan, used for decode,
    verify and short launches) and `state_space.mamba2_ssd_chunked` (chunked
    state-space-duality scan on tensor cores). On NVIDIA GPUs with bf16 and
    dstate 128, a launch with at least 512 tokens and an average sequence of at
    least 128 tokens takes the chunked path.

    Parameters:
        dt_softplus: If True (default), apply softplus to `dt + dt_bias`.

    Tensor shapes:
        - y: (total_len, nheads, head_dim), output (dtype)  [OUT]
        - x: (total_len, nheads, head_dim), input (dtype)
        - dt: (total_len, nheads)
        - A: (nheads,)
        - B: (total_len, ngroups, dstate)
        - C: (total_len, ngroups, dstate)
        - D: (nheads,) optional/empty
        - dt_bias: (nheads,) optional/empty
        - ssm_pool: (max_slots, nheads, head_dim, dstate) fp32, or bf16 on
          Apple GPUs (storage dtype only; the scan accumulates in fp32)  [MUT]
        - query_start_loc: (batch + 1,) int32
        - has_initial_state: (batch,) bool optional/empty
        - cache_indices: (batch,) or (1, batch) uint32, slot indices into
          ssm_pool
        - update_state: (batch,) bool optional/empty. A clear flag leaves
          that sequence's `ssm_pool` slot untouched (a read-only scan);
          empty writes every sequence's final state.
        - xbc: (total_len, nheads * head_dim + 2 * ngroups * dstate) or
          empty (of any dtype): the conv output that `x`, `B` and `C` are
          column slices of, in that order. With it, a long prefill on B200 reads their
          rows by TMA (`state_space.mamba2_ssd_chunked`).
    """

    @staticmethod
    def execute(
        y: Some[Output & Tensor],
        x: Some[Input & Fused & LoadAccess & Tensor],
        dt: Some[Input & Fused & LoadAccess & Tensor],
        A: Some[Input & Tensor],
        B: Some[Input & Fused & LoadAccess & Tensor],
        C: Some[Input & Fused & LoadAccess & Tensor],
        D: Some[Input & Tensor],
        dt_bias: Some[Input & Tensor],
        # The caller owns this pool and the kernel writes it in place.
        ssm_pool: Some[MutableInput & Tensor],
        query_start_loc: Some[Input & Tensor],
        has_initial_state: Some[Input & Tensor],
        cache_indices: Some[Input & Fused & LoadAccess & Tensor],
        update_state: Some[Input & Tensor],
        xbc: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        _mamba2_ssd_scan_launch[Self.dt_softplus, MIXED=False](
            y,
            x,
            dt,
            A,
            B,
            C,
            D,
            dt_bias,
            ssm_pool,
            query_start_loc,
            has_initial_state,
            cache_indices,
            update_state,
            xbc,
            0,
            ctx,
        )


@extensibility.register("mamba2_ssd_chunk_scan_varlen_fwd_inplace_rows")
struct Mamba2SSDChunkScanVarlenFwdInplaceRows[dt_softplus: Bool = True]:
    """`mamba2_ssd_chunk_scan_varlen_fwd_inplace` in a mixed verify graph.

    The verify width `K` is the length of `verify_width`, whose contents
    are never read. A row longer than `K + 1` tokens is a prefill row: it
    commits its state at its last real token whatever `update_state`
    says; the flag keeps its meaning for shorter rows. A mixed launch
    whose prefill rows reach the chunked floor runs the serial scan with
    `SKIP_LONG_ROWS` and the chunked scan; any other launch runs one
    serial scan with the row rule alone.

    Parameters:
        dt_softplus: If True (default), apply softplus to `dt + dt_bias`.

    Tensor shapes:
        As `mamba2_ssd_chunk_scan_varlen_fwd_inplace`, plus
        - verify_width       : [K]                                   int64
    """

    @staticmethod
    def execute(
        y: Some[Output & Tensor],
        x: Some[Input & Fused & LoadAccess & Tensor],
        dt: Some[Input & Fused & LoadAccess & Tensor],
        A: Some[Input & Tensor],
        B: Some[Input & Fused & LoadAccess & Tensor],
        C: Some[Input & Fused & LoadAccess & Tensor],
        D: Some[Input & Tensor],
        dt_bias: Some[Input & Tensor],
        # The caller owns this pool and the kernel writes it in place.
        ssm_pool: Some[MutableInput & Tensor],
        query_start_loc: Some[Input & Tensor],
        has_initial_state: Some[Input & Tensor],
        cache_indices: Some[Input & Fused & LoadAccess & Tensor],
        update_state: Some[Input & Tensor],
        xbc: Some[Input & Tensor],
        verify_width: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(verify_width), TileTensorable)
        comptime assert type_of(verify_width).rank == 1
        comptime assert type_of(verify_width).dtype == DType.int64
        _mamba2_ssd_scan_launch[Self.dt_softplus, MIXED=True](
            y,
            x,
            dt,
            A,
            B,
            C,
            D,
            dt_bias,
            ssm_pool,
            query_start_loc,
            has_initial_state,
            cache_indices,
            update_state,
            xbc,
            Int(verify_width.shape()[0].value()),
            ctx,
        )


@extensibility.register("mamba2_ssd_chunk_scan_varlen_fwd_inplace_checkpoint")
struct Mamba2SSDChunkScanVarlenFwdInplaceCheckpoint[dt_softplus: Bool = True]:
    """`mamba2_ssd_chunk_scan_varlen_fwd_inplace` that also writes in-forward
    checkpoints.

    For each row `b` and slot `c` with `t = checkpoint_tokens[b, c]` not -1,
    `ssm_pool[checkpoint_rows[layer, b, c]]` gets the state the row would
    have left had its forward ended after its first `t` tokens, bit for bit,
    on whichever algorithm the launch takes; outputs and the final state are
    unchanged (`state_space.mamba2_checkpoints`). Each used `t` must satisfy
    `0 < t < len`, ascending, with unused slots (-1) last, and a decode row
    takes none. A launch with a prefill row traps on any other request; one
    without runs the plain scan, and the layer's
    `causal_conv1d_varlen_fwd_checkpoint`, which reads the same table, traps
    on a request there. A checkpoint row must be no row's own slot nor
    another checkpoint's.

    Tensor shapes:
        As `mamba2_ssd_chunk_scan_varlen_fwd_inplace`, plus
        - checkpoint_tokens: (batch, C) int32
        - checkpoint_rows: (num_layers, batch, C) uint32, read at `layer`
        - layer: uint32 scalar, the row of `checkpoint_rows`
    """

    @staticmethod
    def execute(
        y: Some[Output & Tensor],
        x: Some[Input & Fused & LoadAccess & Tensor],
        dt: Some[Input & Fused & LoadAccess & Tensor],
        A: Some[Input & Tensor],
        B: Some[Input & Fused & LoadAccess & Tensor],
        C: Some[Input & Fused & LoadAccess & Tensor],
        D: Some[Input & Tensor],
        dt_bias: Some[Input & Tensor],
        # The caller owns this pool and the kernel writes it in place.
        ssm_pool: Some[MutableInput & Tensor],
        query_start_loc: Some[Input & Tensor],
        has_initial_state: Some[Input & Tensor],
        cache_indices: Some[Input & Fused & LoadAccess & Tensor],
        update_state: Some[Input & Tensor],
        xbc: Some[Input & Tensor],
        checkpoint_tokens: Some[Input & Tensor],
        checkpoint_rows: Some[Input & Tensor],
        layer: UInt32,
        ctx: DeviceContext,
    ) raises:
        _mamba2_ssd_scan_launch[Self.dt_softplus, MIXED=False, CHECKPOINT=True](
            y,
            x,
            dt,
            A,
            B,
            C,
            D,
            dt_bias,
            ssm_pool,
            query_start_loc,
            has_initial_state,
            cache_indices,
            update_state,
            xbc,
            0,
            ctx,
            _mamba2_checkpoints(
                "mamba2_ssd_chunk_scan_varlen_fwd_inplace_checkpoint",
                checkpoint_tokens,
                checkpoint_rows,
                layer,
                Int(query_start_loc.shape()[0].value()) - 1,
            ),
        )


@extensibility.register(
    "mamba2_ssd_chunk_scan_varlen_fwd_inplace_rows_checkpoint"
)
struct Mamba2SSDChunkScanVarlenFwdInplaceRowsCheckpoint[
    dt_softplus: Bool = True
]:
    """`mamba2_ssd_chunk_scan_varlen_fwd_inplace_rows` that also writes
    in-forward checkpoints, as
    `mamba2_ssd_chunk_scan_varlen_fwd_inplace_checkpoint` does.

    Only a prefill row (longer than `K + 1` tokens) takes checkpoints, inside
    its real tokens: `0 < t < len - K`. A verify row takes none.

    Tensor shapes:
        As `mamba2_ssd_chunk_scan_varlen_fwd_inplace_rows`, plus the
        checkpoint operands of
        `mamba2_ssd_chunk_scan_varlen_fwd_inplace_checkpoint`.
    """

    @staticmethod
    def execute(
        y: Some[Output & Tensor],
        x: Some[Input & Fused & LoadAccess & Tensor],
        dt: Some[Input & Fused & LoadAccess & Tensor],
        A: Some[Input & Tensor],
        B: Some[Input & Fused & LoadAccess & Tensor],
        C: Some[Input & Fused & LoadAccess & Tensor],
        D: Some[Input & Tensor],
        dt_bias: Some[Input & Tensor],
        # The caller owns this pool and the kernel writes it in place.
        ssm_pool: Some[MutableInput & Tensor],
        query_start_loc: Some[Input & Tensor],
        has_initial_state: Some[Input & Tensor],
        cache_indices: Some[Input & Fused & LoadAccess & Tensor],
        update_state: Some[Input & Tensor],
        xbc: Some[Input & Tensor],
        verify_width: Some[Input & Tensor],
        checkpoint_tokens: Some[Input & Tensor],
        checkpoint_rows: Some[Input & Tensor],
        layer: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(verify_width), TileTensorable)
        comptime assert type_of(verify_width).rank == 1
        comptime assert type_of(verify_width).dtype == DType.int64
        _mamba2_ssd_scan_launch[Self.dt_softplus, MIXED=True, CHECKPOINT=True](
            y,
            x,
            dt,
            A,
            B,
            C,
            D,
            dt_bias,
            ssm_pool,
            query_start_loc,
            has_initial_state,
            cache_indices,
            update_state,
            xbc,
            Int(verify_width.shape()[0].value()),
            ctx,
            _mamba2_checkpoints(
                "mamba2_ssd_chunk_scan_varlen_fwd_inplace_rows_checkpoint",
                checkpoint_tokens,
                checkpoint_rows,
                layer,
                Int(query_start_loc.shape()[0].value()) - 1,
            ),
        )


def _mamba2_checkpoints(
    op: StaticString,
    checkpoint_tokens: Some[Input & Tensor],
    checkpoint_rows: Some[Input & Tensor],
    layer: UInt32,
    batch: Int,
) raises -> Checkpoints:
    """Checks a Mamba-2 checkpoint launch's operands on the host and returns
    them (`state_space.mamba2_checkpoints`)."""
    comptime assert conforms_to(type_of(checkpoint_tokens), TileTensorable)
    comptime assert conforms_to(type_of(checkpoint_rows), TileTensorable)
    comptime assert type_of(checkpoint_tokens).rank == 2
    comptime assert type_of(checkpoint_rows).rank == 3
    comptime assert type_of(checkpoint_tokens).dtype == .int32
    comptime assert type_of(checkpoint_rows).dtype == .uint32
    var tokens_tt = checkpoint_tokens.to_tile_tensor[.int32]()
    var rows_tt = checkpoint_rows.to_tile_tensor[.uint32]()
    var slots = Int(checkpoint_tokens.shape()[1].value())
    var num_layers = Int(checkpoint_rows.shape()[0].value())
    if (
        Int(checkpoint_tokens.shape()[0].value()) != batch
        or Int(checkpoint_rows.shape()[1].value()) != batch
        or Int(checkpoint_rows.shape()[2].value()) != slots
    ):
        raise Error(
            op,
            ": checkpoint_tokens must be [",
            batch,
            ", C] and checkpoint_rows [num_layers, ",
            batch,
            ", C] with the same C",
        )
    if slots > MAX_CHECKPOINTS:
        raise Error(
            op, ": at most ", MAX_CHECKPOINTS, " checkpoints a row, got ", slots
        )
    if Int(layer) < 0 or Int(layer) >= num_layers:
        raise Error(
            op, ": layer ", layer, " outside the ", num_layers, " table rows"
        )
    if (
        Int(tokens_tt.layout.stride[1]().value()) != 1
        or Int(tokens_tt.layout.stride[0]().value()) != slots
        or Int(rows_tt.layout.stride[2]().value()) != 1
        or Int(rows_tt.layout.stride[1]().value()) != slots
        or Int(rows_tt.layout.stride[0]().value()) != batch * slots
    ):
        raise Error(op, ": the checkpoint tables must be dense")
    if (
        slots == 2
        and not tokens_tt.unsafe_ptr().is_aligned_to[.of_bytes[8]()]()
    ):
        # A two-slot row's tokens are one 8-byte load (`Checkpoints.pair`).
        raise Error(op, ": checkpoint_tokens must be 8-byte aligned at C = 2")
    return Checkpoints(
        slots,
        Int(layer),
        batch,
        Int(tokens_tt.unsafe_ptr()),
        Int(rows_tt.unsafe_ptr()),
    )


def _mamba2_ssd_scan_launch[
    dt_softplus: Bool, MIXED: Bool, CHECKPOINT: Bool = False
](
    y: Some[Output & Tensor],
    x: Some[Input & Fused & LoadAccess & Tensor],
    dt: Some[Input & Fused & LoadAccess & Tensor],
    A: Some[Input & Tensor],
    B: Some[Input & Fused & LoadAccess & Tensor],
    C: Some[Input & Fused & LoadAccess & Tensor],
    D: Some[Input & Tensor],
    dt_bias: Some[Input & Tensor],
    ssm_pool: Some[MutableInput & Tensor],
    query_start_loc: Some[Input & Tensor],
    has_initial_state: Some[Input & Tensor],
    cache_indices: Some[Input & Fused & LoadAccess & Tensor],
    update_state: Some[Input & Tensor],
    xbc: Some[Input & Tensor],
    num_draft_tokens: Int,
    ctx: DeviceContext,
    checkpoints: Checkpoints = Checkpoints.none(),
) raises:
    comptime if not CHECKPOINT:
        # A table without CHECKPOINT would run the plain kernel and skip
        # every requested checkpoint without a trap.
        if checkpoints.slots != 0:
            raise Error(
                "_mamba2_ssd_scan_launch: checkpoint tables passed"
                " without CHECKPOINT"
            )
    comptime assert conforms_to(type_of(y), TileTensorable)
    comptime assert conforms_to(type_of(A), TileTensorable)
    comptime assert conforms_to(type_of(D), TileTensorable)
    comptime assert conforms_to(type_of(dt_bias), TileTensorable)
    comptime assert conforms_to(type_of(ssm_pool), TileTensorable)
    comptime assert conforms_to(type_of(query_start_loc), TileTensorable)
    comptime assert conforms_to(type_of(has_initial_state), TileTensorable)
    comptime assert conforms_to(type_of(update_state), TileTensorable)
    comptime assert conforms_to(type_of(xbc), TileTensorable)
    comptime dtype = type_of(x).dtype
    comptime state_dtype = type_of(ssm_pool).dtype
    comptime xbc_dtype = type_of(xbc).dtype
    comptime cache_indices_rank = type_of(cache_indices).rank
    comptime assert type_of(y).dtype == dtype
    comptime assert type_of(dt).dtype == dtype
    comptime assert type_of(A).dtype == dtype
    comptime assert type_of(B).dtype == dtype
    comptime assert type_of(C).dtype == dtype
    comptime assert type_of(D).dtype == dtype
    comptime assert type_of(dt_bias).dtype == dtype
    comptime assert type_of(query_start_loc).dtype == .int32
    comptime assert type_of(has_initial_state).dtype == .bool
    comptime assert type_of(cache_indices).dtype == .uint32
    comptime assert type_of(update_state).dtype == .bool
    comptime assert type_of(y).rank == 3
    comptime assert type_of(x).rank == 3
    comptime assert type_of(dt).rank == 2
    comptime assert type_of(A).rank == 1
    comptime assert type_of(B).rank == 3
    comptime assert type_of(C).rank == 3
    comptime assert type_of(D).rank == 1
    comptime assert type_of(dt_bias).rank == 1
    comptime assert type_of(ssm_pool).rank == 4
    comptime assert type_of(query_start_loc).rank == 1
    comptime assert type_of(has_initial_state).rank == 1
    comptime assert type_of(update_state).rank == 1
    comptime assert type_of(xbc).rank == 2

    comptime assert conforms_to(type_of(x), UnsafeFusedView)
    var x_view = unsafe_fused_view(x)
    comptime assert conforms_to(type_of(x_view), Loadable)
    comptime assert conforms_to(type_of(dt), UnsafeFusedView)
    var dt_view = unsafe_fused_view(dt)
    comptime assert conforms_to(type_of(dt_view), Loadable)
    comptime assert conforms_to(type_of(B), UnsafeFusedView)
    var B_view = unsafe_fused_view(B)
    comptime assert conforms_to(type_of(B_view), Loadable)
    comptime assert conforms_to(type_of(C), UnsafeFusedView)
    var C_view = unsafe_fused_view(C)
    comptime assert conforms_to(type_of(C_view), Loadable)
    comptime assert conforms_to(type_of(cache_indices), UnsafeFusedView)
    var cache_indices_view = unsafe_fused_view(cache_indices)
    comptime assert conforms_to(type_of(cache_indices_view), Loadable)

    comptime if cache_indices_rank == 2:
        if Int(cache_indices.shape()[0].value()) != 1:
            raise Error(
                String(
                    t"cache_indices must be [batch] or [1, batch], got"
                    t" leading extent"
                    t" {Int(cache_indices.shape()[0].value())}"
                )
            )
    # fp16 can overflow on the unbounded state, so only the two validated
    # storage dtypes are accepted.
    comptime assert (
        state_dtype == .float32 or state_dtype == .bfloat16
    ), "ssm_pool must be float32 or bfloat16"

    var y_tt = y.to_tile_tensor[dtype]()
    var A_tt = A.to_tile_tensor[dtype]()
    var D_tt = D.to_tile_tensor[dtype]()
    var dt_bias_tt = dt_bias.to_tile_tensor[dtype]()
    var ssm_pool_tt = ssm_pool.to_tile_tensor[state_dtype]()
    var query_start_loc_tt = query_start_loc.to_tile_tensor[.int32]()
    var has_initial_state_tt = has_initial_state.to_tile_tensor[.bool]()
    var update_state_tt = update_state.to_tile_tensor[.bool]()
    var xbc_tt = xbc.to_tile_tensor[xbc_dtype]()

    # The kernels move each dstate run of the pool as one SIMD access. B
    # and C are fused inputs, so their loads handle any stride.
    if Int(ssm_pool_tt.layout.stride[3]().value()) != 1:
        raise Error(
            "the Mamba-2 SSD scan needs a unit stride on the dstate axis"
            " of ssm_pool"
        )

    var nheads = Int(x.shape()[1].value())
    var head_dim = Int(x.shape()[2].value())
    var ngroups = Int(B.shape()[1].value())
    var batch = Int(query_start_loc.shape()[0].value()) - 1
    var total_len = Int(x.shape()[0].value())

    debug_assert(
        num_draft_tokens == 0 or total_len >= batch,
        "each row needs one real token",
    )
    var row_rule = MIXED and is_mixed_launch(num_draft_tokens, batch, total_len)

    # x, dt, B, C and the slot indices are fused inputs: a slice feeding
    # one is folded into its loads instead of being copied.
    @inline(.always)
    def x_fn[
        width: Int, alignment: Int
    ](t: Int, h: Int, p: Int) {var x_view} -> SIMD[dtype, width]:
        return rebind[SIMD[dtype, width]](
            x_view.load[width=width, element_alignment=alignment](
                Coord(t, h, p)
            )
        )

    @inline(.always)
    def dt_fn[
        width: Int, alignment: Int
    ](t: Int, h: Int) {var dt_view} -> SIMD[dtype, width]:
        return rebind[SIMD[dtype, width]](
            dt_view.load[width=width, element_alignment=alignment](Coord(t, h))
        )

    @inline(.always)
    def b_fn[
        width: Int, alignment: Int
    ](t: Int, g: Int, n: Int) {var B_view} -> SIMD[dtype, width]:
        return rebind[SIMD[dtype, width]](
            B_view.load[width=width, element_alignment=alignment](
                Coord(t, g, n)
            )
        )

    @inline(.always)
    def c_fn[
        width: Int, alignment: Int
    ](t: Int, g: Int, n: Int) {var C_view} -> SIMD[dtype, width]:
        return rebind[SIMD[dtype, width]](
            C_view.load[width=width, element_alignment=alignment](
                Coord(t, g, n)
            )
        )

    @inline(.always)
    def slot_fn[
        width: Int, alignment: Int
    ](b: Int) {var cache_indices_view} -> SIMD[DType.uint32, width]:
        comptime if cache_indices_rank == 2:
            return rebind[SIMD[DType.uint32, width]](
                cache_indices_view.load[
                    width=width, element_alignment=alignment
                ](Coord(0, b))
            )
        else:
            return rebind[SIMD[DType.uint32, width]](
                cache_indices_view.load[
                    width=width, element_alignment=alignment
                ](Coord(b))
            )

    @inline(.always)
    def launch[DSTATE: Int]() raises {imm}:
        comptime if CHECKPOINT and (
            ctx.target.is_cpu() or ctx.target.is_apple_gpu()
        ):
            raise Error(
                "the Mamba-2 SSD scan writes in-forward checkpoints on NVIDIA"
                " and AMD GPUs only"
            )
        comptime if ctx.target.is_cpu():
            comptime for rule_i in range(1 + Int(MIXED)):
                comptime rule = rule_i == 1
                if rule == row_rule:
                    mamba2_ssd_chunk_scan_varlen_fwd_inplace_cpu[
                        DSTATE, dt_softplus=dt_softplus, ROW_RULE=rule
                    ](
                        ngroups,
                        Int32(num_draft_tokens),
                        A_tt,
                        D_tt,
                        dt_bias_tt,
                        y_tt,
                        ssm_pool_tt,
                        query_start_loc_tt,
                        has_initial_state_tt,
                        update_state_tt,
                        x_fn,
                        dt_fn,
                        b_fn,
                        c_fn,
                        slot_fn,
                        Optional(ctx.assert_cpu_target()),
                    )
        elif not ctx.target.is_gpu():
            raise Error("Unsupported target device")
        elif ctx.target.is_apple_gpu():
            # One thread per channel; see the kernel docstring.
            comptime BLOCK_SIZE = 64
            comptime for rule_i in range(1 + Int(MIXED)):
                comptime rule = rule_i == 1
                comptime kernel = mamba2_ssd_chunk_scan_varlen_fwd_inplace_gpu_apple[
                    dtype,
                    state_dtype,
                    DSTATE,
                    A_tt.LayoutType,
                    D_tt.LayoutType,
                    dt_bias_tt.LayoutType,
                    y_tt.LayoutType,
                    ssm_pool_tt.LayoutType,
                    query_start_loc_tt.LayoutType,
                    has_initial_state_tt.LayoutType,
                    update_state_tt.LayoutType,
                    y_tt.Engine,
                    type_of(x_fn),
                    type_of(dt_fn),
                    type_of(b_fn),
                    type_of(c_fn),
                    type_of(slot_fn),
                    dt_softplus,
                    ROW_RULE=rule,
                ]
                if rule == row_rule:
                    ctx.enqueue_function[kernel](
                        Int32(ngroups),
                        Int32(num_draft_tokens),
                        A_tt,
                        D_tt,
                        dt_bias_tt,
                        y_tt,
                        ssm_pool_tt,
                        query_start_loc_tt,
                        has_initial_state_tt,
                        update_state_tt,
                        execution_config=GridBlockLaunchConfig(
                            grid_dim=(
                                ceildiv(head_dim, BLOCK_SIZE),
                                nheads,
                                batch,
                            ),
                            block_dim=(BLOCK_SIZE, 1, 1),
                        ),
                        host_args=(x_fn, dt_fn, b_fn, c_fn, slot_fn),
                    )
        else:
            # DSTATE_SPLIT threads cooperate on each channel, and each
            # thread carries CH_PER_THREAD channels so every B/C vector it
            # reads feeds several channels. Decode-shape sweep on B200
            # (bf16, dstate=128), us per launch at batch 1: split1=46.8,
            # split4=22.5, split8=16.6. For dstate 128 on B200, split 16
            # with 4 channels per thread cut the batch-64 speculative
            # verify (8 rows per sequence) from 68.6 to 44.0 us and the
            # replay (5 rows) from 56.4 to 42.0 us. On MI355X split8 is
            # within 20% of the best split for batch-64 decode and
            # 8 x 512 prefill; the wider tile is not tuned there.
            #
            # Single-token decode reads no B/C row twice, so its tile is
            # tuned apart. `ssd_scan_tile_split` holds both choices,
            # shared with the benchmark.
            # The staged long-sequence path costs decode registers and
            # shared memory, so only a launch with a multi-token sequence
            # uses it.
            var has_prefill = total_len > batch
            # The chunked launch owns a prefill row's real tokens, so the
            # serial launch zeroes only its draft rows.
            var skip_long_rows = False
            # A long prefill takes the chunked algorithm, which turns the
            # token-serial recurrence into matmuls; see
            # `state_space.mamba2_ssd_chunked`. On AMD only MI355 has its
            # chunk state and output kernels.
            comptime if (
                DSTATE == 128
                and dtype == .bfloat16
                and (
                    ctx.target._is_sm_8x_or_newer()
                    or ctx.target.is_amd_gpu["gfx950"]()
                )
            ):
                if use_chunked_ssd(
                    total_len,
                    batch,
                    head_dim,
                    _ssd_chunked_min_tokens(),
                ) or (
                    row_rule
                    and use_chunked_ssd(
                        total_len - batch * (num_draft_tokens + 1),
                        1,
                        head_dim,
                        _ssd_chunked_min_tokens(),
                    )
                ):
                    # The sm100 kernels read x, B and C by TMA, and the
                    # MI355 ones 16 bytes a lane, so they need the rows of
                    # the tensor those slice: the conv output
                    # `[total_len, x | B | C]`, when the caller passes it.
                    var xbc_ld = Int(xbc_tt.layout.stride[0]().value())
                    var rows_ok = (
                        xbc_dtype == dtype
                        and Int(xbc.shape()[0].value()) == total_len
                        and Int(xbc.shape()[1].value())
                        == nheads * head_dim + 2 * ngroups * DSTATE
                        and Int(xbc_tt.layout.stride[1]().value()) == 1
                    )
                    var xbc_addr = Int(xbc_tt.unsafe_ptr())
                    var b_off = 2 * nheads * head_dim
                    var c_off = 2 * (nheads * head_dim + ngroups * DSTATE)
                    var take = True
                    comptime if ctx.target.is_amd_gpu():
                        # MI355's kernels are the chunked scan's only
                        # path on AMD; any other launch stays serial.
                        take = rows_ok and use_mi355_ssd(
                            nheads,
                            ngroups,
                            head_dim,
                            DSTATE,
                            Int(y_tt.unsafe_ptr()),
                            xbc_addr,
                            xbc_ld,
                            xbc_addr + b_off,
                            xbc_addr + c_off,
                            xbc_ld,
                            Int(D_tt.layout.stride[0]().value()) if Int(
                                D.shape()[0].value()
                            )
                            > 0 else 1,
                            Int(y_tt.layout.stride[0]().value())
                            == nheads * head_dim
                            and Int(y_tt.layout.stride[1]().value()) == head_dim
                            and Int(y_tt.layout.stride[2]().value()) == 1,
                        )
                    if take:
                        comptime for rule_i in range(1 + Int(MIXED)):
                            comptime rule = rule_i == 1
                            if rule == row_rule:
                                mamba2_ssd_chunked_fwd_inplace_gpu[
                                    DSTATE,
                                    dt_softplus=dt_softplus,
                                    ROW_RULE=rule,
                                    CHECKPOINT=CHECKPOINT,
                                ](
                                    ctx,
                                    total_len,
                                    batch,
                                    ngroups,
                                    A_tt,
                                    D_tt,
                                    dt_bias_tt,
                                    y_tt,
                                    ssm_pool_tt,
                                    query_start_loc_tt,
                                    has_initial_state_tt,
                                    update_state_tt,
                                    x_fn,
                                    dt_fn,
                                    b_fn,
                                    c_fn,
                                    slot_fn,
                                    x_addr=xbc_addr if rows_ok else 0,
                                    x_ld=xbc_ld,
                                    b_addr=(
                                        xbc_addr
                                        + 2
                                        * nheads
                                        * head_dim if rows_ok else 0
                                    ),
                                    c_addr=(
                                        xbc_addr
                                        + 2
                                        * (
                                            nheads * head_dim + ngroups * DSTATE
                                        ) if rows_ok else 0
                                    ),
                                    bc_ld=xbc_ld,
                                    num_draft_tokens=num_draft_tokens,
                                    checkpoints=checkpoints,
                                )
                        if not row_rule:
                            return
                        skip_long_rows = True
            # Decode and verify rows take no checkpoint, and the layer's conv
            # op traps on such a request, so only a launch whose serial rows
            # include a prefill row takes the checkpoint kernel.
            var serial_checkpoints = (
                CHECKPOINT
                and not skip_long_rows
                and total_len > batch * (num_draft_tokens + 1)
            )
            comptime for mode in range(2):
                comptime prefill = mode == 1
                comptime DSTATE_SPLIT = ssd_scan_tile_split(
                    DSTATE,
                    prefill,
                    ctx.target.is_nvidia_gpu(),
                    ctx.target.is_amd_gpu(),
                )
                comptime CH_PER_THREAD = ssd_scan_tile_channels(
                    DSTATE,
                    prefill,
                    ctx.target.is_nvidia_gpu(),
                    ctx.target.is_amd_gpu(),
                )
                comptime ROWS = 128 // DSTATE_SPLIT
                comptime CH_PER_BLOCK = ROWS * CH_PER_THREAD
                comptime for rule_i in range(1 + Int(MIXED)):
                    comptime rule = rule_i == 1
                    comptime for skip_i in range(1 + Int(rule)):
                        comptime skip = skip_i == 1
                        comptime for ck_i in range(
                            1 + Int(CHECKPOINT and not skip)
                        ):
                            comptime ck = ck_i == 1
                            comptime kernel = mamba2_ssd_chunk_scan_varlen_fwd_inplace_gpu_dstate_split[
                                dtype,
                                state_dtype,
                                DSTATE,
                                DSTATE_SPLIT,
                                A_tt.LayoutType,
                                D_tt.LayoutType,
                                dt_bias_tt.LayoutType,
                                y_tt.LayoutType,
                                ssm_pool_tt.LayoutType,
                                query_start_loc_tt.LayoutType,
                                has_initial_state_tt.LayoutType,
                                update_state_tt.LayoutType,
                                y_tt.Engine,
                                type_of(x_fn),
                                type_of(dt_fn),
                                type_of(b_fn),
                                type_of(c_fn),
                                type_of(slot_fn),
                                dt_softplus,
                                prefill,
                                CH_PER_THREAD=CH_PER_THREAD,
                                ROW_RULE=rule,
                                SKIP_LONG_ROWS=skip,
                                CHECKPOINT=ck,
                            ]
                            if (
                                has_prefill == prefill
                                and rule == row_rule
                                and skip == skip_long_rows
                                and ck == serial_checkpoints
                            ):
                                ctx.enqueue_function[kernel](
                                    Int32(ngroups),
                                    Int32(num_draft_tokens),
                                    A_tt,
                                    D_tt,
                                    dt_bias_tt,
                                    y_tt,
                                    ssm_pool_tt,
                                    query_start_loc_tt,
                                    has_initial_state_tt,
                                    update_state_tt,
                                    Int32(checkpoints.slots),
                                    Int32(checkpoints.layer),
                                    Int64(checkpoints.tokens_addr),
                                    Int64(checkpoints.rows_addr),
                                    execution_config=pdl_launch_config(
                                        grid_dim=(
                                            ceildiv(head_dim, CH_PER_BLOCK),
                                            nheads,
                                            batch,
                                        ),
                                        block_dim=(DSTATE_SPLIT, ROWS, 1),
                                        pdl_level=PDLLevel.ON,
                                    ),
                                    host_args=(
                                        x_fn,
                                        dt_fn,
                                        b_fn,
                                        c_fn,
                                        slot_fn,
                                    ),
                                )

    var dstate = Int(B.shape()[2].value())
    match dstate:
        case 16:
            launch[16]()
        case 64:
            launch[64]()
        case 128:
            launch[128]()
        case 256:
            launch[256]()
        case _:
            raise Error(
                String(
                    t"Unsupported dstate: {dstate}. Expected 16, 64, 128, "
                    t"or 256."
                )
            )


@extensibility.register_shape_function(
    "mamba2_ssd_chunk_scan_varlen_fwd_inplace"
)
def mamba2_ssd_chunk_scan_varlen_fwd_inplace_shape(
    x: Some[Tensor],
    dt: Some[Tensor],
    A: Some[Tensor],
    B: Some[Tensor],
    C: Some[Tensor],
    D: Some[Tensor],
    dt_bias: Some[Tensor],
    ssm_pool: Some[Tensor],
    query_start_loc: Some[Tensor],
    has_initial_state: Some[Tensor],
    cache_indices: Some[Tensor],
    update_state: Some[Tensor],
    xbc: Some[Tensor],
) -> type_of(x.shape()):
    """Computes the output shape for the `mamba2_ssd_chunk_scan_varlen_fwd_inplace` graph op.

    Args:
        x: Packed input tensor of shape
            `(total_len, nheads, head_dim)`.
        dt: Per-head time deltas of shape `(total_len, nheads)`.
        A: Per-head scalar decay of shape `(nheads,)`.
        B: Grouped input projection of shape
            `(total_len, ngroups, dstate)`.
        C: Grouped output projection of shape
            `(total_len, ngroups, dstate)`.
        D: Per-head skip connection of shape `(nheads,)`; may
            be empty when unused.
        dt_bias: Per-head bias added to `dt` of shape `(nheads,)`;
            may be empty when unused.
        ssm_pool: Mutable SSM state pool of shape
            `(max_slots, nheads, head_dim, dstate)` in `float32` or
            `bfloat16`;
            final states are written in place at the slots indexed
            by `cache_indices`.
        query_start_loc: Cumulative sequence lengths of shape
            `(batch + 1,)` in `int32`.
        has_initial_state: Per-sequence flag of shape `(batch,)`
            in `bool` indicating whether to load the initial state
            from `ssm_pool`; may be empty when no initial states are
            used.
        cache_indices: Per-sequence slot indices of shape
            `(batch,)` or `(1, batch)` in `uint32` selecting where in
            `ssm_pool` the final states are written.
        update_state: Per-sequence flag of shape `(batch,)` in `bool`
            selecting whether the final state is written back; may be empty
            to write every sequence's.
        xbc: The conv output that `x`, `B` and `C` slice, or empty; it does
            not change the output shape.
    """
    comptime assert type_of(x).rank == 3, "x must be rank 3"
    comptime assert type_of(dt).rank == 2, "dt must be rank 2"
    comptime assert type_of(A).rank == 1, "A must be rank 1"
    comptime assert type_of(B).rank == 3, "B must be rank 3"
    comptime assert type_of(C).rank == 3, "C must be rank 3"
    comptime assert type_of(D).rank == 1, "D must be rank 1"
    comptime assert type_of(dt_bias).rank == 1, "dt_bias must be rank 1"
    comptime assert type_of(ssm_pool).rank == 4, "ssm_pool must be rank 4"
    comptime assert (
        type_of(query_start_loc).rank == 1
    ), "query_start_loc must be rank 1"
    comptime assert (
        type_of(query_start_loc).dtype == .int32
    ), "query_start_loc dtype must be int32"
    comptime assert (
        type_of(has_initial_state).rank == 1
    ), "has_initial_state must be rank 1"
    comptime assert (
        type_of(has_initial_state).dtype == .bool
    ), "has_initial_state dtype must be bool"
    comptime assert (
        type_of(cache_indices).rank == 1
    ), "cache_indices must be rank 1"
    comptime assert (
        type_of(cache_indices).dtype == .uint32
    ), "cache_indices dtype must be uint32"
    comptime assert (
        type_of(update_state).rank == 1
    ), "update_state must be rank 1"
    comptime assert (
        type_of(update_state).dtype == .bool
    ), "update_state dtype must be bool"
    comptime assert (
        type_of(dt).dtype == type_of(x).dtype
        and type_of(A).dtype == type_of(x).dtype
        and type_of(B).dtype == type_of(x).dtype
        and type_of(C).dtype == type_of(x).dtype
        and type_of(D).dtype == type_of(x).dtype
        and type_of(dt_bias).dtype == type_of(x).dtype
    ), "x, dt, A, B, C, D, and dt_bias must share a dtype"
    # y has the same shape as x: (total_len, nheads, head_dim).
    return x.shape()


@extensibility.register("mamba2_replay_fold")
struct Mamba2ReplayFold[dt_softplus: Bool = True]:
    """Commits a speculative verify's accepted rows to every Mamba-2 layer.

    For each layer and request, sets the conv window to the last
    `width - 1` accepted conv inputs and folds the accepted rows into the SSM
    state, in one launch with no output. The SSM state lands bit-identical to
    replaying the rows through `mamba2_ssd_chunk_scan_varlen_fwd_inplace`;
    see `state_space.mamba2_replay_fold`. Every request continues its live
    state. A row longer than `K + 1` tokens is a prefill row and folds
    nothing: the verify committed its state itself. GPU only.

    Parameters:
        dt_softplus: If True (default), apply softplus to `dt + dt_bias`.

    Tensor shapes:
        - conv_pool: (max_slots, conv_dim, width - 1)  [MUT]
        - ssm_pool: (max_slots, nheads, head_dim, dstate) fp32 or bf16  [MUT]
        - conv_rows: (num_layers, batch) uint32
        - ssm_rows: (num_layers, batch) uint32
        - replay_bounds: (2 * batch,) int32, each request's accepted
          `(start, end)` rows
        - merged_offsets: (batch + 1,) uint32 cumulative row offsets
        - verify_width: (K,) int64, read for its length only
        - layers: `4 * num_layers` tensors, in four runs of `num_layers`:
          each layer's `in_proj` output rows `(rows, nheads * head_dim +
          conv_dim + nheads)`, its conv output rows `(rows, conv_dim)`, its
          `A` as `(1, nheads)` and its `dt_bias` as `(1, nheads)`. Every
          tensor's rows are contiguous.
    """

    @staticmethod
    def execute[
        Layers: TypeList[Trait=Input & Tensor, ...],
        //,
    ](
        conv_pool: Some[MutableInput & Tensor],
        ssm_pool: Some[MutableInput & Tensor],
        conv_rows: Some[Input & Tensor],
        ssm_rows: Some[Input & Tensor],
        replay_bounds: Some[Input & Tensor],
        merged_offsets: Some[Input & Tensor],
        verify_width: Some[Input & Tensor],
        layers: TensorTuple[*Layers],
        ctx: DeviceContext,
    ) raises:
        comptime if not ctx.target.is_gpu():
            raise Error("mamba2_replay_fold runs on GPUs only")
        else:
            comptime assert conforms_to(type_of(conv_pool), TileTensorable)
            comptime assert conforms_to(type_of(ssm_pool), TileTensorable)
            comptime assert conforms_to(type_of(conv_rows), TileTensorable)
            comptime assert conforms_to(type_of(ssm_rows), TileTensorable)
            comptime assert conforms_to(type_of(replay_bounds), TileTensorable)
            comptime assert conforms_to(type_of(merged_offsets), TileTensorable)
            comptime assert conforms_to(type_of(verify_width), TileTensorable)
            comptime dtype = Layers[0].dtype
            comptime conv_dtype = type_of(conv_pool).dtype
            comptime state_dtype = type_of(ssm_pool).dtype
            comptime assert type_of(conv_pool).rank == 3
            comptime assert type_of(ssm_pool).rank == 4
            comptime assert type_of(conv_rows).dtype == .uint32
            comptime assert type_of(ssm_rows).dtype == .uint32
            comptime assert type_of(replay_bounds).dtype == .int32
            comptime assert type_of(merged_offsets).dtype == .uint32
            comptime assert type_of(verify_width).dtype == .int64
            comptime assert type_of(conv_rows).rank == 2
            comptime assert type_of(ssm_rows).rank == 2
            comptime assert type_of(replay_bounds).rank == 1
            comptime assert type_of(merged_offsets).rank == 1
            comptime assert type_of(verify_width).rank == 1
            comptime assert (
                len(Layers) % 4 == 0
            ), "layers holds four tensors per layer"
            comptime NUM_LAYERS = len(Layers) // 4
            comptime assert (
                state_dtype == .float32 or state_dtype == .bfloat16
            ), "ssm_pool must be float32 or bfloat16"
            comptime for i in range(len(Layers)):
                comptime assert Layers[i].rank == 2
                comptime assert Layers[i].dtype == dtype
            if (
                Int(conv_rows.shape()[0].value()) != NUM_LAYERS
                or Int(ssm_rows.shape()[0].value()) != NUM_LAYERS
            ):
                raise Error(
                    String(
                        t"conv_rows and ssm_rows need one row per layer, "
                        t"{NUM_LAYERS}"
                    )
                )
            if (
                Int(merged_offsets.shape()[0].value())
                != Int(replay_bounds.shape()[0].value()) // 2 + 1
            ):
                raise Error(
                    "merged_offsets must hold one offset per request plus one"
                )
            var conv_pool_tt = conv_pool.to_tile_tensor[conv_dtype]()
            var ssm_pool_tt = ssm_pool.to_tile_tensor[state_dtype]()
            # Each thread moves its dstate lanes of the pool as one vector.
            if Int(ssm_pool_tt.layout.stride[3]().value()) != 1:
                raise Error(
                    "the replay fold needs a unit stride on the dstate axis"
                    " of ssm_pool"
                )
            var nheads = Int(ssm_pool.shape()[1].value())
            var head_dim = Int(ssm_pool.shape()[2].value())
            var dstate = Int(ssm_pool.shape()[3].value())
            var conv_dim = Int(conv_pool.shape()[1].value())
            var ngroups = (conv_dim - nheads * head_dim) // (2 * dstate)
            comptime assert conforms_to(type_of(layers[0]), TileTensorable)
            comptime assert conforms_to(
                type_of(layers[NUM_LAYERS]), TileTensorable
            )
            var projected_stride = Int(
                layers[0].to_tile_tensor[dtype]().layout.stride[0]().value()
            )
            var convolved_stride = Int(
                layers[NUM_LAYERS]
                .to_tile_tensor[dtype]()
                .layout.stride[0]()
                .value()
            )

            comptime Ptr = ImmPointer[Scalar[dtype], ImmAnyOrigin]
            var projected = StaticTuple[Ptr, NUM_LAYERS]()
            var convolved = StaticTuple[Ptr, NUM_LAYERS]()
            var A = StaticTuple[Ptr, NUM_LAYERS]()
            var dt_bias = StaticTuple[Ptr, NUM_LAYERS]()
            comptime for i in range(NUM_LAYERS):
                comptime assert conforms_to(type_of(layers[i]), TileTensorable)
                comptime assert conforms_to(
                    type_of(layers[NUM_LAYERS + i]), TileTensorable
                )
                comptime assert conforms_to(
                    type_of(layers[2 * NUM_LAYERS + i]), TileTensorable
                )
                comptime assert conforms_to(
                    type_of(layers[3 * NUM_LAYERS + i]), TileTensorable
                )
                var projected_tt = layers[i].to_tile_tensor[dtype]().as_imm()
                var convolved_tt = (
                    layers[NUM_LAYERS + i].to_tile_tensor[dtype]().as_imm()
                )
                if (
                    Int(layers[i].shape()[1].value())
                    != nheads * head_dim + conv_dim + nheads
                    or Int(projected_tt.layout.stride[0]().value())
                    != projected_stride
                    or Int(projected_tt.layout.stride[1]().value()) != 1
                ):
                    raise Error(
                        "every in_proj tensor must be (rows, intermediate +"
                        " conv_dim + nheads) with one row stride"
                    )
                if (
                    Int(layers[NUM_LAYERS + i].shape()[1].value()) != conv_dim
                    or Int(convolved_tt.layout.stride[0]().value())
                    != convolved_stride
                    or Int(convolved_tt.layout.stride[1]().value()) != 1
                ):
                    raise Error(
                        "every conv output must be (rows, conv_dim) with one"
                        " row stride"
                    )
                var A_tt = (
                    layers[2 * NUM_LAYERS + i].to_tile_tensor[dtype]().as_imm()
                )
                var dt_bias_tt = (
                    layers[3 * NUM_LAYERS + i].to_tile_tensor[dtype]().as_imm()
                )
                if (
                    Int(A_tt.dim[1]()) != nheads
                    or Int(A_tt.layout.stride[1]().value()) != 1
                    or Int(dt_bias_tt.dim[1]()) != nheads
                    or Int(dt_bias_tt.layout.stride[1]().value()) != 1
                ):
                    raise Error("A and dt_bias must be (1, nheads)")
                projected[i] = projected_tt.unsafe_ptr().as_unsafe_any_origin()
                convolved[i] = convolved_tt.unsafe_ptr().as_unsafe_any_origin()
                A[i] = A_tt.unsafe_ptr().as_unsafe_any_origin()
                dt_bias[i] = dt_bias_tt.unsafe_ptr().as_unsafe_any_origin()

            mamba2_replay_fold_launch[dt_softplus=Self.dt_softplus](
                projected,
                convolved,
                A,
                dt_bias,
                projected_stride,
                convolved_stride,
                ngroups,
                conv_pool_tt,
                ssm_pool_tt,
                conv_rows.to_tile_tensor[.uint32](),
                ssm_rows.to_tile_tensor[.uint32](),
                replay_bounds.to_tile_tensor[.int32](),
                merged_offsets.to_tile_tensor[.uint32](),
                verify_width.to_tile_tensor[.int64](),
                ctx,
            )


@extensibility.register("causal_conv1d_varlen_fwd")
struct CausalConv1DVarlenFwd[
    activation: StaticString,
    channels_last: Bool = False,
    use_residual: Bool = False,
]:
    """Varlen causal 1D convolution forward pass.

    Performs causal 1D convolution on variable-length sequences that are
    concatenated together. Uses cumulative sequence lengths to identify
    sequence boundaries.

    `channels_last=True` lets a tokens-major caller skip the transposes on
    both sides of the op.

    Parameters:
        activation: Activation function - "none" or "silu".
        channels_last: If True, `x` and `output` are tokens-major
            (total_seqlen, dim) instead of (dim, total_seqlen).
        use_residual: If True, adds `x[d, s]` to the convolution sum at each
            output position, before `activation`.

    Tensor Shapes:
        - output: (dim, total_seqlen) - Output tensor
          ((total_seqlen, dim) when `channels_last`)
        - x: (dim, total_seqlen) - Input tensor (concatenated sequences)
          ((total_seqlen, dim) when `channels_last`)
        - weight: (dim, width) - Convolution weights per channel
        - bias: (dim,) - Per-channel bias
        - query_start_loc: (batch + 1,) - Cumulative sequence lengths
        - cache_indices: (batch,) or (1, batch) - Indices into conv_states
          (optional)
        - has_initial_state: (batch,) - Whether to use initial state (optional)
        - update_state: (batch,) - Whether to write the new window back to
          `conv_states` (optional; empty writes every sequence's)
        - conv_states: (batch, dim, width - 1) - Conv states (optional, in/out)
    """

    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        x: Some[Input & Fused & LoadAccess & Tensor],
        weight: Some[Input & Tensor],
        bias: Some[Input & Tensor],
        # The caller owns this pool and the kernel writes it in place.
        conv_states: Some[MutableInput & Tensor],
        query_start_loc: Some[Input & Tensor],
        cache_indices: Some[Input & Fused & LoadAccess & Tensor],
        has_initial_state: Some[Input & Tensor],
        update_state: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        _causal_conv1d_varlen_fwd_launch[
            Self.activation,
            Self.channels_last,
            Self.use_residual,
            MIXED=False,
        ](
            output,
            x,
            weight,
            bias,
            conv_states,
            query_start_loc,
            cache_indices,
            has_initial_state,
            update_state,
            0,
            ctx,
        )


@extensibility.register("causal_conv1d_varlen_fwd_rows")
struct CausalConv1DVarlenFwdRows[
    activation: StaticString,
    channels_last: Bool = False,
    use_residual: Bool = False,
]:
    """`causal_conv1d_varlen_fwd` in a mixed verify graph.

    The verify width `K` is the length of `verify_width`, whose contents
    are never read. A row longer than `K + 1` tokens is a prefill row: it
    writes its state window ending at its last real token whatever
    `update_state` says; the flag keeps its meaning for shorter rows. A
    launch with no prefill row runs main's convolution.

    Parameters:
        activation: Activation function - "none" or "silu".
        channels_last: If True, `x` and `output` are tokens-major
            (total_seqlen, dim) instead of (dim, total_seqlen).
        use_residual: If True, adds `x[d, s]` to the convolution sum at each
            output position, before `activation`.

    Tensor Shapes:
        As `causal_conv1d_varlen_fwd`, plus
        - verify_width       : [K]                                   int64
    """

    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        x: Some[Input & Fused & LoadAccess & Tensor],
        weight: Some[Input & Tensor],
        bias: Some[Input & Tensor],
        # The caller owns this pool and the kernel writes it in place.
        conv_states: Some[MutableInput & Tensor],
        query_start_loc: Some[Input & Tensor],
        cache_indices: Some[Input & Fused & LoadAccess & Tensor],
        has_initial_state: Some[Input & Tensor],
        update_state: Some[Input & Tensor],
        verify_width: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(verify_width), TileTensorable)
        comptime assert type_of(verify_width).rank == 1
        comptime assert type_of(verify_width).dtype == DType.int64
        _causal_conv1d_varlen_fwd_launch[
            Self.activation,
            Self.channels_last,
            Self.use_residual,
            MIXED=True,
        ](
            output,
            x,
            weight,
            bias,
            conv_states,
            query_start_loc,
            cache_indices,
            has_initial_state,
            update_state,
            Int(verify_width.shape()[0].value()),
            ctx,
        )


@extensibility.register("causal_conv1d_varlen_fwd_checkpoint")
struct CausalConv1DVarlenFwdCheckpoint[
    activation: StaticString,
    channels_last: Bool = False,
    use_residual: Bool = False,
]:
    """`causal_conv1d_varlen_fwd` that also writes in-forward checkpoints.

    For each row `b` and slot `c` with `t = checkpoint_tokens[b, c]` not -1,
    `conv_states[checkpoint_rows[layer, b, c]]` gets the window the row would
    have left had its forward ended after its first `t` tokens
    (`state_space.mamba2_checkpoints`). Each used `t` must satisfy
    `0 < t < len`, ascending, with unused slots (-1) last, and a decode row
    takes none; the launch traps on any other request. A checkpoint row must
    be no row's own slot nor another checkpoint's.

    Tensor Shapes:
        As `causal_conv1d_varlen_fwd`, plus
        - checkpoint_tokens: (batch, C) int32
        - checkpoint_rows: (num_layers, batch, C) uint32, read at `layer`
        - layer: uint32 scalar, the row of `checkpoint_rows`
    """

    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        x: Some[Input & Fused & LoadAccess & Tensor],
        weight: Some[Input & Tensor],
        bias: Some[Input & Tensor],
        # The caller owns this pool and the kernel writes it in place.
        conv_states: Some[MutableInput & Tensor],
        query_start_loc: Some[Input & Tensor],
        cache_indices: Some[Input & Fused & LoadAccess & Tensor],
        has_initial_state: Some[Input & Tensor],
        update_state: Some[Input & Tensor],
        checkpoint_tokens: Some[Input & Tensor],
        checkpoint_rows: Some[Input & Tensor],
        layer: UInt32,
        ctx: DeviceContext,
    ) raises:
        _causal_conv1d_varlen_fwd_launch[
            Self.activation,
            Self.channels_last,
            Self.use_residual,
            MIXED=False,
            CHECKPOINT=True,
        ](
            output,
            x,
            weight,
            bias,
            conv_states,
            query_start_loc,
            cache_indices,
            has_initial_state,
            update_state,
            0,
            ctx,
            _mamba2_checkpoints(
                "causal_conv1d_varlen_fwd_checkpoint",
                checkpoint_tokens,
                checkpoint_rows,
                layer,
                Int(query_start_loc.shape()[0].value()) - 1,
            ),
        )


@extensibility.register("causal_conv1d_varlen_fwd_rows_checkpoint")
struct CausalConv1DVarlenFwdRowsCheckpoint[
    activation: StaticString,
    channels_last: Bool = False,
    use_residual: Bool = False,
]:
    """`causal_conv1d_varlen_fwd_rows` that also writes in-forward
    checkpoints, as `causal_conv1d_varlen_fwd_checkpoint` does.

    Only a prefill row (longer than `K + 1` tokens) takes checkpoints, inside
    its real tokens: `0 < t < len - K`. A verify row takes none.

    Tensor Shapes:
        As `causal_conv1d_varlen_fwd_rows`, plus the checkpoint operands of
        `causal_conv1d_varlen_fwd_checkpoint`.
    """

    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        x: Some[Input & Fused & LoadAccess & Tensor],
        weight: Some[Input & Tensor],
        bias: Some[Input & Tensor],
        # The caller owns this pool and the kernel writes it in place.
        conv_states: Some[MutableInput & Tensor],
        query_start_loc: Some[Input & Tensor],
        cache_indices: Some[Input & Fused & LoadAccess & Tensor],
        has_initial_state: Some[Input & Tensor],
        update_state: Some[Input & Tensor],
        verify_width: Some[Input & Tensor],
        checkpoint_tokens: Some[Input & Tensor],
        checkpoint_rows: Some[Input & Tensor],
        layer: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(verify_width), TileTensorable)
        comptime assert type_of(verify_width).rank == 1
        comptime assert type_of(verify_width).dtype == DType.int64
        _causal_conv1d_varlen_fwd_launch[
            Self.activation,
            Self.channels_last,
            Self.use_residual,
            MIXED=True,
            CHECKPOINT=True,
        ](
            output,
            x,
            weight,
            bias,
            conv_states,
            query_start_loc,
            cache_indices,
            has_initial_state,
            update_state,
            Int(verify_width.shape()[0].value()),
            ctx,
            _mamba2_checkpoints(
                "causal_conv1d_varlen_fwd_rows_checkpoint",
                checkpoint_tokens,
                checkpoint_rows,
                layer,
                Int(query_start_loc.shape()[0].value()) - 1,
            ),
        )


def _causal_conv1d_varlen_fwd_launch[
    activation: StaticString,
    channels_last: Bool,
    use_residual: Bool,
    MIXED: Bool,
    CHECKPOINT: Bool = False,
](
    output: Some[Output & Tensor],
    x: Some[Input & Fused & LoadAccess & Tensor],
    weight: Some[Input & Tensor],
    bias: Some[Input & Tensor],
    conv_states: Some[MutableInput & Tensor],
    query_start_loc: Some[Input & Tensor],
    cache_indices: Some[Input & Fused & LoadAccess & Tensor],
    has_initial_state: Some[Input & Tensor],
    update_state: Some[Input & Tensor],
    num_draft_tokens: Int,
    ctx: DeviceContext,
    checkpoints: Checkpoints = Checkpoints.none(),
) raises:
    comptime if not CHECKPOINT:
        # A table without CHECKPOINT would run the plain kernel and skip
        # every requested checkpoint without a trap.
        if checkpoints.slots != 0:
            raise Error(
                "_causal_conv1d_varlen_fwd_launch: checkpoint tables passed"
                " without CHECKPOINT"
            )
    comptime assert conforms_to(type_of(output), TileTensorable)
    comptime assert conforms_to(type_of(weight), TileTensorable)
    comptime assert conforms_to(type_of(bias), TileTensorable)
    comptime assert conforms_to(type_of(conv_states), TileTensorable)
    comptime assert conforms_to(type_of(query_start_loc), TileTensorable)
    comptime assert conforms_to(type_of(has_initial_state), TileTensorable)
    comptime assert conforms_to(type_of(update_state), TileTensorable)
    comptime dtype = type_of(x).dtype
    comptime conv_states_dtype = type_of(conv_states).dtype
    comptime cache_indices_rank = type_of(cache_indices).rank
    comptime assert type_of(output).dtype == dtype
    comptime assert type_of(weight).dtype == dtype
    comptime assert type_of(bias).dtype == dtype
    comptime assert type_of(query_start_loc).dtype == .int32
    comptime assert type_of(cache_indices).dtype == .uint32
    comptime assert type_of(has_initial_state).dtype == .bool
    comptime assert type_of(update_state).dtype == .bool
    comptime assert type_of(output).rank == 2
    comptime assert type_of(x).rank == 2
    comptime assert type_of(weight).rank == 2
    comptime assert type_of(bias).rank == 1
    comptime assert type_of(conv_states).rank == 3
    comptime assert type_of(query_start_loc).rank == 1
    comptime assert type_of(has_initial_state).rank == 1
    comptime assert type_of(update_state).rank == 1

    comptime assert conforms_to(type_of(x), UnsafeFusedView)
    var x_view = unsafe_fused_view(x)
    comptime assert conforms_to(type_of(x_view), Loadable)
    comptime assert conforms_to(type_of(cache_indices), UnsafeFusedView)
    var cache_indices_view = unsafe_fused_view(cache_indices)
    comptime assert conforms_to(type_of(cache_indices_view), Loadable)

    comptime if cache_indices_rank == 2:
        if Int(cache_indices.shape()[0].value()) != 1:
            raise Error(
                String(
                    t"cache_indices must be [batch] or [1, batch], got"
                    t" leading extent"
                    t" {Int(cache_indices.shape()[0].value())}"
                )
            )
    comptime silu_activation = activation == "silu"

    var output_tt = output.to_tile_tensor[dtype]()
    var weight_tt = weight.to_tile_tensor[dtype]()
    var bias_tt = bias.to_tile_tensor[dtype]()
    var query_start_loc_tt = query_start_loc.to_tile_tensor[.int32]()
    var has_initial_state_tt = has_initial_state.to_tile_tensor[.bool]()
    var update_state_tt = update_state.to_tile_tensor[.bool]()
    var conv_states_tt = conv_states.to_tile_tensor[conv_states_dtype]()

    var batch = Int(query_start_loc.shape()[0].value()) - 1
    var total_len = Int(x.shape()[0 if channels_last else 1].value())
    var row_rule = MIXED and is_mixed_launch(num_draft_tokens, batch, total_len)

    # x and the slot indices are fused inputs: a slice feeding one is
    # folded into its loads instead of being copied.
    @inline(.always)
    def x_fn[
        width: Int, _alignment: Int
    ](i: Int, j: Int) {var x_view} -> SIMD[dtype, width]:
        # A fused load applies its slice offset inside the functor. The
        # slice pointer is the backing base, so a wide load can be
        # misaligned even when that base is not. Read one element at a
        # time; bias, SiLU and the store can still be vectors.
        var v = SIMD[dtype, width]()
        comptime for c in range(width):
            v[c] = rebind[Scalar[dtype]](
                x_view.load[width=1, element_alignment=1](Coord(i, j + c))
            )
        return v

    # An empty `cache_indices` maps sequence `b` to slot `b`.
    var has_cache_indices = (
        Int(cache_indices.shape()[cache_indices_rank - 1].value()) > 0
    )

    @inline(.always)
    def slot_fn[
        width: Int, alignment: Int
    ](b: Int) {var cache_indices_view, var has_cache_indices} -> SIMD[
        DType.uint32, width
    ]:
        if not has_cache_indices:
            return SIMD[DType.uint32, width](UInt32(b))
        comptime if cache_indices_rank == 2:
            return rebind[SIMD[DType.uint32, width]](
                cache_indices_view.load[
                    width=width, element_alignment=alignment
                ](Coord(0, b))
            )
        else:
            return rebind[SIMD[DType.uint32, width]](
                cache_indices_view.load[
                    width=width, element_alignment=alignment
                ](Coord(b))
            )

    comptime if CHECKPOINT and (
        ctx.target.is_cpu() or ctx.target.is_apple_gpu()
    ):
        raise Error(
            "causal_conv1d_varlen_fwd writes in-forward checkpoints on NVIDIA"
            " and AMD GPUs only"
        )
    comptime if ctx.target.is_cpu():
        comptime for rule_i in range(1 + Int(MIXED)):
            comptime rule = rule_i == 1
            if rule == row_rule:
                causal_conv1d_varlen_fwd_cpu[
                    silu_activation,
                    use_residual=use_residual,
                    channels_last=channels_last,
                    ROW_RULE=rule,
                ](
                    weight_tt,
                    bias_tt,
                    query_start_loc_tt,
                    has_initial_state_tt,
                    update_state_tt,
                    conv_states_tt,
                    output_tt,
                    x_fn,
                    slot_fn,
                    num_draft_tokens,
                )
    elif ctx.target.is_gpu():

        @inline(.always)
        def launch_gpu[WIDTH: Int]() raises {imm}:
            # `x` is a fused input. Its tile pointer is not the address
            # `_fused_load` uses, and the prologue stamps the device's
            # preferred alignment rather than the view's, so that metadata
            # is not a proof. `x_fn` loads scalars; pass no x address.
            comptime for rule_i in range(1 + Int(MIXED)):
                comptime rule = rule_i == 1
                if rule == row_rule:
                    causal_conv1d_varlen_fwd_gpu[
                        WIDTH,
                        silu_activation,
                        use_residual,
                        channels_last,
                        ROW_RULE=rule,
                        CHECKPOINT=CHECKPOINT,
                    ](
                        weight_tt,
                        bias_tt,
                        query_start_loc_tt,
                        has_initial_state_tt,
                        update_state_tt,
                        conv_states_tt,
                        output_tt,
                        0,
                        0,
                        x_fn,
                        slot_fn,
                        ctx,
                        x_vector_loads=False,
                        num_draft_tokens=num_draft_tokens,
                        checkpoints=checkpoints,
                    )

        match Int(weight.shape()[1].value()):
            case 1:
                launch_gpu[1]()
            case 2:
                launch_gpu[2]()
            case 3:
                launch_gpu[3]()
            case 4:
                launch_gpu[4]()
            case 7:
                launch_gpu[7]()
            # A 4-tap conv at dilation 3, passed as zero-padded dense
            # taps.
            case 10:
                launch_gpu[10]()
            case _:
                raise Error(
                    "Unsupported kernel width: only widths 1, 2, 3, 4, 7,"
                    " 10 are supported"
                )
    else:
        raise Error("Unsupported target device")


@extensibility.register_shape_function("causal_conv1d_varlen_fwd")
def causal_conv1d_varlen_fwd_shape(
    x: Some[Tensor],
    weight: Some[Tensor],
    bias: Some[Tensor],
    # The shape function must take the same tensors as execute, or the op
    # is rejected.
    conv_states: Some[Tensor],
    query_start_loc: Some[Tensor],
    cache_indices: Some[Tensor],
    has_initial_state: Some[Tensor],
    update_state: Some[Tensor],
) -> type_of(x.shape()):
    """Computes the output shape for the `causal_conv1d_varlen_fwd` graph op.

    Args:
        x: Input tensor of concatenated sequence elements with shape
            (dim, total_seqlen).
        weight: Convolution weight tensor with shape (dim, width).
        bias: Per-channel bias tensor with shape (dim,).
        conv_states: Slot-indexed in/out pool of conv states with shape
            (batch, dim, width - 1).
        query_start_loc: Cumulative sequence lengths with shape
            (batch + 1,).
        cache_indices: Indices into the conv_states pool with shape (batch,).
        has_initial_state: Whether each sequence has an initial state with
            shape (batch,).
        update_state: Whether each sequence writes its new window back to
            `conv_states`, shape (batch,); may be empty to write all.
    """
    comptime assert type_of(x).rank == 2, "x must be rank 2"
    comptime assert type_of(weight).rank == 2, "weight must be rank 2"
    comptime assert type_of(bias).rank == 1, "bias must be rank 1"
    comptime assert type_of(conv_states).rank == 3, "conv_states must be rank 3"
    comptime assert (
        type_of(weight).dtype == type_of(x).dtype
        and type_of(bias).dtype == type_of(x).dtype
    ), "x, weight, and bias must share a dtype"
    comptime assert (
        type_of(query_start_loc).rank == 1
    ), "query_start_loc must be rank 1"
    comptime assert (
        type_of(query_start_loc).dtype == .int32
    ), "query_start_loc dtype must be int32"
    comptime assert (
        type_of(cache_indices).rank == 1
    ), "cache_indices must be rank 1"
    comptime assert (
        type_of(cache_indices).dtype == .uint32
    ), "cache_indices dtype must be uint32"
    comptime assert (
        type_of(has_initial_state).rank == 1
    ), "has_initial_state must be rank 1"
    comptime assert (
        type_of(has_initial_state).dtype == .bool
    ), "has_initial_state dtype must be bool"
    comptime assert (
        type_of(update_state).rank == 1
    ), "update_state must be rank 1"
    comptime assert (
        type_of(update_state).dtype == .bool
    ), "update_state dtype must be bool"
    return x.shape()


# ===-----------------------------------------------------------------------===#
# Gated group-RMSNorm (Mamba-2 mixer, `norm_before_gate=False`)
# ===-----------------------------------------------------------------------===#


@extensibility.register("gated_group_rmsnorm")
struct GatedGroupRMSNorm[group_size: Int]:
    """Fused silu-gate + group RMSNorm + weight-scale for the Mamba-2 mixer.

    Collapses `cast -> silu(gate) * y -> group rms_norm -> * norm_weight -> cast`
    into one dispatch, matching HF `Zamba2RMSNormGated` with
    `norm_before_gate=False`. The registration lives here in the built-in kernel
    library (mirroring the `causal_conv1d_varlen_fwd` /
    `mamba2_ssd_chunk_scan_varlen_fwd_inplace` precedents) so the graph compiler
    / serve path resolves the op with no out-of-tree `custom_extensions`. The
    kernel math lives in `state_space.gated_group_rmsnorm`.

    Parameters:
        group_size: Width of each independently normalized group along the
            intermediate axis (`intermediate // n_groups`).

    Tensor shapes:
        - output: `(n_rows, intermediate)` - model dtype.
        - y: `(n_rows, intermediate)` - SSD scan output, model dtype.
        - gate: `(n_rows, intermediate)` - gate projection (any float dtype;
          may be a strided split view of the fused in-proj).
        - weight: `(intermediate,)` - fp32 RMSNorm weight.
        - eps: Scalar epsilon (fp32) inside `rsqrt(mean_sq + eps)`.
    """

    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        y: Some[Input & Tensor],
        gate: Some[Input & Fused & LoadAccess & Tensor],
        weight: Some[Input & Tensor],
        eps: Float32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(y), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(y).rank == 2
        comptime assert type_of(gate).rank == 2
        comptime assert type_of(weight).rank == 1
        comptime dtype = type_of(output).dtype
        comptime gate_dtype = type_of(gate).dtype
        comptime assert type_of(y).dtype == dtype
        var n_rows = Int(y.shape()[0].value())
        var intermediate = Int(y.shape()[1].value())
        comptime gs = Self.group_size
        # The kernel floor-divides `intermediate // gs`; a non-multiple would
        # silently drop the tail columns of the last (partial) group. The
        # unfused `ops.reshape(yf, [-1, group_size])` this replaced errored on
        # a non-multiple, so guard the invariant here (production 7680/960=8 is
        # exact -- this is a guard, not a behavior change).
        debug_assert(
            intermediate % gs == 0,
            (
                "gated_group_rmsnorm: intermediate must be a multiple of"
                " group_size"
            ),
        )
        var num_groups = intermediate // gs

        var output_tt = output.to_tile_tensor[dtype]()
        var y_tt = y.to_tile_tensor[dtype]()
        var weight_tt = weight.to_tile_tensor[.float32]()

        comptime assert conforms_to(type_of(gate), UnsafeFusedView)
        var gate_view = unsafe_fused_view(gate)
        comptime assert conforms_to(type_of(gate_view), Loadable)

        # The gate is often a slice of the in-projection output, fused into
        # this input instead of being copied.
        @inline(.always)
        def gate_fn[
            width: Int, alignment: Int
        ](n: Int, col: Int) {var gate_view} -> SIMD[gate_dtype, width]:
            return rebind[SIMD[gate_dtype, width]](
                gate_view.load[width=width, element_alignment=alignment](
                    Coord(n, col)
                )
            )

        comptime if ctx.target.is_cpu():
            gated_group_rmsnorm_cpu[dtype, gate_dtype](
                output_tt,
                y_tt,
                gate_fn,
                weight_tt,
                n_rows,
                num_groups,
                gs,
                eps,
            )
        elif ctx.target.is_gpu():
            gated_group_rmsnorm_gpu[dtype, gate_dtype, gs, type_of(gate_fn)](
                output_tt,
                y_tt,
                gate_fn,
                weight_tt,
                n_rows,
                num_groups,
                eps,
                ctx,
            )
        else:
            raise Error("gated_group_rmsnorm: unsupported target device")


@extensibility.register_shape_function("gated_group_rmsnorm")
def gated_group_rmsnorm_shape(
    y: Some[Tensor],
    gate: Some[Tensor],
    weight: Some[Tensor],
    eps: Float32,
) -> type_of(y.shape()):
    comptime assert type_of(y).rank == 2, "y must be rank 2"
    comptime assert type_of(gate).rank == 2, "gate must be rank 2"
    comptime assert type_of(weight).rank == 1, "weight must be rank 1"
    comptime assert (
        type_of(weight).dtype == .float32
    ), "weight dtype must be float32"
    return y.shape()


# ===-----------------------------------------------------------------------===#
# Sleep kernel
# ===-----------------------------------------------------------------------===#


@extensibility.register("runtime.sleep")
struct Sleep:
    """Registers the `runtime.sleep` graph op with the graph compiler."""

    @staticmethod
    def execute(
        # In order to prevent this kernel from being DCE'd, we pass in a mutable
        # input buffer. A fix is tracked in GEX-3080.
        duration_sec_buffer: Some[MutableInput & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(
            type_of(duration_sec_buffer), TileTensorable
        )
        comptime assert type_of(duration_sec_buffer).rank == 1
        var duration_sec = duration_sec_buffer.to_tile_tensor[.float64]().load[
            width=1
        ](Coord(0))
        if duration_sec < 0:
            raise Error(
                "Sleep duration must be non-negative. Found: ", duration_sec
            )

        comptime if ctx.target.is_gpu():

            @__name("sleep")
            def sleep_kernel(duration_sec: Float64):
                sleep(duration_sec)

            var device_ctx = ctx
            device_ctx.enqueue_function[sleep_kernel](
                duration_sec,
                execution_config=GridBlockLaunchConfig(
                    grid_dim=(1,), block_dim=(1,)
                ),
            )
        else:
            sleep(duration_sec)


# ===-----------------------------------------------------------------------===#
# In-place memcpy kernel
# ===-----------------------------------------------------------------------===#


@extensibility.register("state_space_copy_rows")
struct StateSpaceCopyRows:
    """Copies selected state rows into a separately addressed scratch pool.

    Only the active batch's rows move; the pool may be much larger. A `dst`
    with more axes than `src` counts its rows over the leading ones, so a row
    of `src` can fill part of a pool row. Both operands are mutable to order
    this snapshot with the verify and replay.
    """

    @staticmethod
    def execute(
        dst: Some[MutableInput & Tensor],
        src: Some[MutableInput & Tensor],
        dst_rows: Some[Input & Tensor],
        src_rows: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        from max.gpu import global_idx

        comptime assert conforms_to(type_of(dst), TileTensorable)
        comptime assert conforms_to(type_of(src), TileTensorable)
        comptime assert conforms_to(type_of(dst_rows), TileTensorable)
        comptime assert conforms_to(type_of(src_rows), TileTensorable)
        comptime dtype = type_of(dst).dtype
        comptime rank = type_of(src).rank
        comptime leading = type_of(dst).rank - rank
        comptime assert type_of(src).dtype == dtype
        comptime assert leading >= 0
        comptime assert type_of(dst_rows).dtype == .uint32
        comptime assert type_of(src_rows).dtype == .uint32
        comptime assert type_of(dst_rows).rank == 2
        comptime assert type_of(src_rows).rank == 2

        var dst_rows_tt = dst_rows.to_tile_tensor[.uint32]().as_imm()
        var src_rows_tt = src_rows.to_tile_tensor[.uint32]().as_imm()
        var dst_tt = dst.to_tile_tensor[dtype]()
        # `src` is only read. Its tensor stays mutable to order the
        # snapshot in the graph.
        var src_tt = src.to_tile_tensor[dtype]().as_imm()

        if Int(dst_rows.shape()[0].value()) != Int(
            src_rows.shape()[0].value()
        ) or (
            Int(dst_rows.shape()[1].value()) != Int(src_rows.shape()[1].value())
        ):
            raise Error("state_space_copy_rows: row tables must match")
        var row_size = 1
        comptime for axis in range(1, rank):
            if Int(dst.shape()[leading + axis].value()) != Int(
                src.shape()[axis].value()
            ):
                raise Error("state_space_copy_rows: row shapes must match")
            row_size *= Int(src.shape()[axis].value())
        var rows = Int(src_rows.shape().product())
        if rows == 0:
            return

        @__name("state_space_copy_rows")
        def copy_rows_kernel(
            dst_ptr: MutPointer[Scalar[dtype], MutUnsafeUntrackedOrigin],
            src_ptr: ImmPointer[Scalar[dtype], ImmUnsafeUntrackedOrigin],
            dst_ids: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
            src_ids: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
            count: Int64,
            width: Int64,
        ):
            var index = global_idx.x
            var row_width = Int(width)
            if index < Int(count) * row_width:
                var row, col = divmod(index, row_width)
                dst_ptr.unsafe_offset(
                    Int(dst_ids.unsafe_offset(row)[]) * row_width + col
                )[] = src_ptr.unsafe_offset(
                    Int(src_ids.unsafe_offset(row)[]) * row_width + col
                )[]

        comptime if ctx.target.is_gpu():
            ctx.enqueue_function[copy_rows_kernel](
                dst_tt.unsafe_ptr(),
                src_tt.unsafe_ptr(),
                dst_rows_tt.unsafe_ptr(),
                src_rows_tt.unsafe_ptr(),
                Int64(rows),
                Int64(row_size),
                execution_config=GridBlockLaunchConfig(
                    grid_dim=(ceildiv(rows * row_size, 256),), block_dim=(256,)
                ),
            )
        else:
            for row in range(rows):
                var dst_row = Int(dst_rows_tt.unsafe_ptr().unsafe_offset(row)[])
                var src_row = Int(src_rows_tt.unsafe_ptr().unsafe_offset(row)[])
                for col in range(row_size):
                    dst_tt.unsafe_ptr().unsafe_offset(
                        dst_row * row_size + col
                    )[] = src_tt.unsafe_ptr().unsafe_offset(
                        src_row * row_size + col
                    )[]


@extensibility.register("runtime.inplace_memcpy")
struct InplaceMemcpy[DstDevice: StaticString, SrcDevice: StaticString]:
    """Copies the contents of `src` into `dst` in place.

    Semantically equivalent to `Buffer.inplace_copy_from`, but exposed
    as a graph op so the copy can be scheduled as part of a compiled MAX
    graph. Both operands must have the same dtype, rank, and total
    element count.

    Supports the four direction combinations expressible with a single
    `DeviceContext`: GPU-to-GPU on the same device, GPU-to-CPU,
    CPU-to-GPU, and CPU-to-CPU. Cross-GPU memcpy (different GPU ids) is
    rejected by the Python wrapper at graph build time.

    Parameters:
        DstDevice: Device type of the destination buffer, for example, `\"gpu\"` or
            `\"cpu\"`.
        SrcDevice: Device type of the source buffer, for example, `\"gpu\"` or
            `\"cpu\"`.
    """

    @staticmethod
    def execute(
        dst: Some[MutableInput & Tensor],
        src: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(dst), TileTensorable)
        comptime assert conforms_to(type_of(src), TileTensorable)
        comptime dtype = type_of(dst).dtype
        comptime assert type_of(src).dtype == dtype
        comptime assert type_of(src).rank == type_of(dst).rank

        var count = Int(dst.shape().product())
        var dst_ptr = dst.to_tile_tensor[dtype]().unsafe_ptr()
        var src_ptr = src.to_tile_tensor[dtype]().as_imm().unsafe_ptr()
        comptime if is_gpu[Self.DstDevice]() and is_gpu[Self.SrcDevice]():
            # Same-GPU async memcpy.
            ctx.enqueue_copy[dtype](dst_ptr, src_ptr, count)
        elif is_gpu[Self.DstDevice]() and is_cpu[Self.SrcDevice]():
            # Host-to-device async memcpy. Wrap the GPU dst pointer as a
            # non-owning `DeviceBuffer` so the typed overload is selected.
            ctx.enqueue_copy[dtype](
                DeviceBuffer[dtype](ctx, dst_ptr, count, owning=False) if count
                > 0 else DeviceBuffer[dtype].empty(ctx),
                src_ptr,
            )
        elif is_cpu[Self.DstDevice]() and is_gpu[Self.SrcDevice]():
            # Device-to-host async memcpy.
            ctx.enqueue_copy[dtype](
                dst_ptr,
                DeviceBuffer[dtype](ctx, src_ptr, count, owning=False) if count
                > 0 else DeviceBuffer[dtype].empty(ctx),
            )
        elif is_cpu[Self.DstDevice]() and is_cpu[Self.SrcDevice]():
            # Host-to-host. Plain synchronous memcpy.
            unsafe_memcpy(
                dest=dst_ptr,
                src=src_ptr,
                count=count,
            )
        else:
            # Cross-device memcpy are unsupported since stream is ambiguous.
            raise Error("InplaceMemcpy does not support cross-gpu memcpy")


# ===-----------------------------------------------------------------------===#
# Host function launch kernel
# ===-----------------------------------------------------------------------===#


@extensibility.register("runtime.launch_host_func")
struct LaunchHostFunc:
    """Enqueues a pre-packed host callback on the device's default stream.

    Corresponds to CUDA's `cuLaunchHostFunc`. Accepts a 1-D int64 buffer of
    shape `[2]` whose elements are raw pointer-sized integers:

    - `payload[0]`: address of a `void (*)(void *)` trampoline function.
    - `payload[1]`: address of an opaque user-data block owned by the
      trampoline (freed after the callback runs).

    Both values are produced by `max._core.driver._pack_host_func(fn)` on
    the Python side. Currently only CUDA streams support host callbacks;
    non-CUDA backends raise at runtime.
    """

    @staticmethod
    def execute(
        # A mutable input buffer prevents the op from being DCE'd (see
        # `runtime.sleep` above; tracked in GEX-3080).
        payload: Some[MutableInput & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(payload), TileTensorable)
        comptime assert type_of(payload).rank == 1
        comptime _HostFuncTy = def(OpaquePointer[MutAnyOrigin]) thin -> None
        var payload_tile = payload.to_tile_tensor[.int64]()
        var tr_addr = Int(payload_tile.load[width=1](Coord(0)))
        var ud_addr = Int(payload_tile.load[width=1](Coord(1)))
        var tr_ptr = OpaquePointer[MutAnyOrigin](unsafe_from_address=tr_addr)
        var ud_ptr = OpaquePointer[MutAnyOrigin](unsafe_from_address=ud_addr)
        # Reinterpret the raw trampoline address as a thin function value.
        var tr_fn = Pointer(to=tr_ptr).unsafe_bitcast[_HostFuncTy]()[]
        ctx.stream().enqueue_host_func(tr_fn, ud_ptr)


@extensibility.register("runtime.wait_host_value")
struct WaitHostValue:
    """Stalls the stream until a host-visible flag reaches a given value.

    Waits through `DeviceStream.wait_for_flag`. Accepts a 1-D int64 buffer of
    shape `[2]`, mirroring `runtime.launch_host_func`'s payload shape:

    - `payload[0]`: raw address of a `M::Driver::CompletionFlag` (as
      u64). Typically obtained from
      `max.driver.CompletionFlag._unsafe_ptr` and packed into the
      buffer by the Python caller; the C++ object must outlive any
      graph execution that references it.
    - `payload[1]`: the 64-bit value to wait for (the int64 element is
      reinterpreted as a u64).

    On CUDA and HIP it records into a captured device graph as a wait-value /
    batch-mem-op node, so this op can sit inside a captured forward graph just
    before the sampling kernel to gate the sampler on the bitmask compute
    finishing while the rest of the forward body runs concurrently. On HIP that
    node is recorded explicitly by the driver layer, because ROCm's stream
    capture does not record `hipStreamWaitValue64` itself. Supported on CUDA,
    HIP and Metal streams; other backends raise at runtime.
    """

    @staticmethod
    def execute(
        # A `MutableInput` payload mirrors `runtime.launch_host_func` so this op is
        # not DCE'd. Both the CompletionFlag pointer and the expected
        # value encode into 64-bit elements.
        payload: Some[MutableInput & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(payload), TileTensorable)
        comptime assert type_of(payload).rank == 1
        var payload_tile = payload.to_tile_tensor[.int64]()
        var flag = CompletionFlag(
            unsafe_from_address=Int(payload_tile.load[width=1](Coord(0)))
        )
        var value = UInt64(Int(payload_tile.load[width=1](Coord(1))))
        ctx.stream().wait_for_flag(flag, value)


@extensibility.register("runtime.wait_host_value_with_dep")
struct WaitHostValueWithDep:
    """Variant of `runtime.wait_host_value` that takes a fake mutable
    dependency operand.

    Behaves identically to `runtime.wait_host_value` at runtime -- the `dep`
    tensor is never read or written by the kernel body -- but the
    graph compiler sees `dep` as mutated by this op, which forces any
    downstream op that consumes `dep` (e.g. `runtime.inplace_memcpy(scratch,
    dep)`) to chain after this wait.

    `dep` also carries the mutation that keeps the op alive, so the payload
    is a plain input. Its bytes are read on the host when the op runs or
    records, so a device graph keys on them, and a payload written once per
    flag replays without a rebuild.

    Use this when you need the wait to gate a `cuStreamWaitValue64`
    followed by an `inplace_memcpy` of the buffer the host callback
    fills: without a shared mutable operand the two custom ops carry no
    data dependency and the graph compiler / cuGraph capture is free to
    parallelise them, so the memcpy can read stale pinned data before
    the worker signals the flag.
    """

    @staticmethod
    def execute(
        payload: Some[Input & Tensor],
        # `dep` is intentionally unused: it exists only to register a
        # mutation on the buffer so downstream consumers of the same
        # buffer chain after this op.
        dep: Some[MutableInput & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(payload), TileTensorable)
        comptime assert conforms_to(type_of(dep), TileTensorable)
        comptime assert type_of(payload).rank == 1
        var payload_tile = payload.to_tile_tensor[.int64]()
        var flag = CompletionFlag(
            unsafe_from_address=Int(payload_tile.load[width=1](Coord(0)))
        )
        var value = UInt64(Int(payload_tile.load[width=1](Coord(1))))
        ctx.stream().wait_for_flag(flag, value)


# ===-----------------------------------------------------------------------===#
# DSpine Draft Head (dspine_modulev3)
# ===-----------------------------------------------------------------------===#


@extensibility.register("reduction.top_k.row_ids")
struct TopkRowIds:
    """Selects each row's top-k columns over a wide vocabulary in one launch.

    The staged path chunks the row into tie-span stages, one warp kernel
    per row-chunk. This op runs the block-level histogram select over
    the whole row: one launch, one block per row, descending score with
    ties to the lower column. NaN scores must already be mapped to
    `-inf` by the caller; the select's key transform orders NaN above
    `+inf`, the opposite of the staged contract.

    Tensor Shapes:
        - indices : [rows, k] int64                       (OUT)
        - logits  : [rows, n] float32 or bfloat16
    """

    @staticmethod
    def execute[
        k: Int,
    ](
        indices: Some[Output & Tensor],
        logits: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(indices), TileTensorable)
        comptime assert conforms_to(type_of(logits), TileTensorable)
        comptime assert type_of(indices).rank == 2
        comptime assert type_of(logits).rank == 2
        comptime assert (
            type_of(indices).dtype == DType.int64
        ), "reduction.top_k.row_ids indices must be int64"
        comptime dtype = type_of(logits).dtype
        # The select widens bfloat16 keys exactly; it rejects float16.
        comptime assert (
            dtype == .float32 or dtype == .bfloat16
        ), "reduction.top_k.row_ids logits must be float32 or bfloat16"
        comptime assert (
            ctx.target.is_gpu()
        ), "reduction.top_k.row_ids is GPU only"
        var rows = Int(logits.shape()[0].value())
        var n = Int(logits.shape()[1].value())
        topk_row_ids_gpu(
            ctx,
            logits.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .as_imm(),
            indices.to_tile_tensor[DType.int64]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            rows,
            n,
            k,
        )


@extensibility.register("batched_dot_fp32")
struct BatchedDotFp32:
    """Computes one fp32 batched product per launch, bit-identically.

    The staged path dispatches the refinement's small-M batched
    matmuls to a naive 16x16-thread kernel that leaves most threads
    idle. This op runs one block per batch element, keeping the naive
    path's serial-K accumulation order. B is taken in its natural
    `[batch, n, k]` layout, so the transposed operand the caller holds
    is read in place, never copied to a contiguous `[batch, k, n]`
    buffer.

    Tensor Shapes:
        - c : [batch, m, n] float32                     (OUT)
        - a : [batch, m, k] float32
        - b : [batch, n, k] float32
    """

    @staticmethod
    def execute(
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert type_of(c).rank == 3
        comptime assert type_of(a).rank == 3
        comptime assert type_of(b).rank == 3
        comptime assert (
            type_of(c).dtype == DType.float32
        ), "batched_dot_fp32 is fp32 only"
        comptime assert (
            type_of(a).dtype == DType.float32
        ), "batched_dot_fp32 is fp32 only"
        comptime assert (
            type_of(b).dtype == DType.float32
        ), "batched_dot_fp32 is fp32 only"
        comptime assert ctx.target.is_gpu(), "batched_dot_fp32 is GPU only"
        var batch = Int(c.shape()[0].value())
        var m = Int(c.shape()[1].value())
        var n = Int(c.shape()[2].value())
        var k = Int(a.shape()[2].value())
        if (
            Int(b.shape()[0].value()) != batch
            or Int(b.shape()[1].value()) != n
            or Int(b.shape()[2].value()) != k
        ):
            raise Error(
                "batched_dot_fp32: b must be [batch, n, k] with c's batch"
                " and n and a's k"
            )
        batched_dot_fp32(
            ctx,
            a.to_tile_tensor[DType.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .as_imm(),
            b.to_tile_tensor[DType.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .as_imm(),
            c.to_tile_tensor[DType.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            batch,
            m,
            n,
            k,
        )
