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

"""Provides FP8 quantization kernels supporting static, dynamic, and blockwise scaling."""

from std.collections.string.string_span import get_static_string
from std.math import align_up, ceildiv
from max.gpu.host.info import B200
from std.math.uutils import ufloordiv
from std.sys import simd_width_of
from std.sys import size_of, get_defined_bool
import max.gpu.primitives.block as block
import max.gpu.primitives.warp as warp
from max.algorithm.functional import _elementwise_impl_gpu
from max.gpu import (
    MAX_THREADS_PER_BLOCK_METADATA,
    WARP_SIZE,
    block_idx,
    global_idx,
    grid_dim,
    lane_id,
    thread_idx,
    warp_id,
)
from max.gpu.primitives.grid_controls import PDL, pdl_launch_attributes
from max.gpu.host import DeviceContext, Dim, GridBlockLaunchConfig
from max.gpu.host.info import GPUInfo, MI355X, _is_sm10x_gpu
from layout import (
    Coord,
    Idx,
    TileTensor,
    row_major,
)
from layout.layout import TensorLayout
from layout.tensor_engine import TensorEngine
from std.logger import Logger
from std.memory import bitcast
from max.runtime.tracing import Trace, TraceLevel, trace_arg
from max.algorithm import elementwise
from std.utils.coord import Coord, Idx
from std.utils.index import StaticTuple
from std.utils.numerics import get_accum_type

from .matmul import matmul
from .matmul.gpu.amd.blockwise_scaled_fp8_matmul_amd import (
    blockwise_scaled_fp8_matmul_amd,
)
from .matmul.gpu.blockwise_scaled_fp8_matmul_nvidia import (
    _nvidia_blockwise_tiled_ok,
    blockwise_scaled_fp8_matmul_nvidia,
)
from .matmul.gpu.sm100_structured.blockwise_fp8.blockwise_fp8_matmul import (
    blockwise_fp8_matmul,
)
from .utils import (
    ElementwiseEpilogueFn,
    no_epilogue_fn,
)
from .fp4_utils import (
    MXFP8_SF_DTYPE,
    MXFP8_SF_VECTOR_SIZE,
    SF_ATOM_K,
    SF_ATOM_M,
    SF_MN_GROUP_SIZE,
)
from linalg.matmul.gpu.sm100_structured.structured_kernels.config import (
    MatmulConfig,
    GEMMKind,
)
from internal_utils.fp8_utils import (
    compute_dynamic_fp8_scale,
    fp8_quantize,
    guarded_inv_scale,
)
from max.gpu.primitives.grid_controls import PDLLevel

comptime logger = Logger()


comptime _row_col_input_fn_trait[
    in_dtype: DType
] = ImplicitlyCopyable & RegisterPassable & (
    def[width: Int, alignment: Int](row: Int, col: Int) -> SIMD[in_dtype, width]
)

comptime _batched_input_fn_trait[
    in_dtype: DType
] = ImplicitlyCopyable & RegisterPassable & (
    def[
        width: Int, alignment: Int
    ](batch: Int, row: Int, col: Int) -> SIMD[in_dtype, width]
)


########################################################
# static scaled fp8 quantization
########################################################


@inline(.always)
def quantize_static_scaled_fp8[
    out_dtype: DType,
    in_dtype: DType,
    scale_is_inverted: Bool = True,
](
    out_tensor: TileTensor[mut=True, out_dtype, ...],
    in_tensor: TileTensor[mut=False, in_dtype, ...],
    scale: Float32,
    context: DeviceContext,
) raises:
    """TileTensor implementation of static scaled FP8 quantization."""
    comptime assert out_tensor.rank == 2, "expected rank-2 output"
    comptime assert in_tensor.rank == 2, "expected rank-2 input"
    comptime assert in_dtype in (
        DType.float32,
        DType.float16,
        DType.bfloat16,
    ), "input dtype should be float16, bfloat16 or float32"
    comptime assert out_dtype in (
        DType.float8_e4m3fn,
        DType.float8_e4m3fnuz,
    ), "output dtype should be float8_e4m3fn or float8_e4m3fnuz"

    @inline(.always)
    def scaled_fp8_quant[width: Int, alignment: Int = 1](idx: Coord) {var}:
        comptime assert idx.rank == 2, "rank should be equal to 2"

        var in_vec_f32 = in_tensor.load[width](idx).cast[.float32]()
        var inversed_scale: Float32 = 1.0 / scale
        out_tensor.store(
            idx,
            fp8_quantize[out_dtype, use_clamp=True](in_vec_f32, inversed_scale),
        )

    comptime target_simd_width = simd_width_of[
        in_dtype, target=context.target
    ]()

    _elementwise_impl_gpu[
        simd_width=target_simd_width,
        trace_description="scaled_fp8_quant",
    ](
        scaled_fp8_quant,
        shape=(Int(in_tensor.dim[0]()), Int(in_tensor.dim[1]())),
        ctx=context,
    )


@inline(.always)
def quantize_tensor_dynamic_scaled_fp8[
    out_dtype: DType,
    in_dtype: DType,
    scales_dtype: DType,
    InputFnType: _row_col_input_fn_trait[in_dtype],
    //,
    group_size_or_per_token: Int,
    num_cols: Int,
    pdl_level: PDLLevel = PDLLevel.OVERLAP_AT_BEGINNING,
](
    input_fn: InputFnType,
    scaled_output: TileTensor[mut=True, out_dtype, ...],
    scales: TileTensor[mut=True, scales_dtype, ...],
    scale_ub: Float32,
    ctx: DeviceContext,
    num_rows: Int,
) raises:
    """TileTensor primary implementation of dynamic scaled FP8 quantization.

    Parameters:
        out_dtype: FP8 dtype of the quantized output; must be
            `float8_e4m3fn`.
        in_dtype: Dtype of the input values loaded by `input_fn`.
        scales_dtype: Dtype of the per-group scale factors written
            to `scales`; one of `bfloat16`, `float16`, or `float32`.
        InputFnType: Compile-time callable type that loads
            `SIMD[in_dtype, width]` tiles for a given `(row, col)`
            (inferred).
        group_size_or_per_token: Number of columns per quantization
            group; `-1` selects per-tensor scaling over all
            `num_cols`.
        num_cols: Number of columns in the input; the hidden
            dimension size.
        pdl_level: Programmatic dependent launch level for the
            kernels (defaults to `PDLLevel.OVERLAP_AT_BEGINNING`).

    Args:
        input_fn: Callable that loads input tiles for a given
            `(row, col)` pair.
        scaled_output: Rank-2 output `TileTensor` of FP8-quantized
            values.
        scales: Rank-2 output `TileTensor` of per-group scale
            factors.
        scale_ub: Upper bound for the dynamic scale factor.
        ctx: Device context used to enqueue the kernels.
        num_rows: Number of rows to quantize; `0` skips the launch.
    """
    comptime assert scaled_output.rank == 2, "expected rank-2 output"
    comptime assert scales.rank == 2, "expected rank-2 scales"

    comptime assert scales_dtype in (
        DType.bfloat16,
        DType.float16,
        DType.float32,
    ), "scales dtype should be bfloat16, float16 or float32"
    comptime assert out_dtype in (
        DType.float8_e4m3fn,
    ), "output dtype should be float8_e4m3fn or float8_e4m3fnuz"

    comptime assert (scales_dtype != .float8_e8m0fnu) or (
        out_dtype == .float8_e4m3fn
    ), "float8_e8m0fnu is only supported for float8_e4m3fn output dtype"

    comptime group_size = num_cols if group_size_or_per_token == -1 else group_size_or_per_token
    comptime simd_width = 16 if group_size % 16 == 0 else 8 if group_size % 8 == 0 else 4
    comptime warp_size = ctx.default_device_info.warp_size
    comptime max_warps_per_block = ctx.default_device_info.max_thread_block_size // warp_size
    comptime warps_per_block = min(
        ceildiv(group_size // simd_width, warp_size), max_warps_per_block
    )
    comptime num_threads = warps_per_block * warp_size

    comptime assert (
        group_size % simd_width == 0
    ), "group size must be multiple of simd size"

    # TODO: MOCO-4295
    @inline(.always)
    def wrap[
        width: Int, alignment: Int
    ](row: Int, col: Int) {var input_fn} -> SIMD[in_dtype, width]:
        return input_fn.__call__[width=width, alignment=alignment](row, col)

    with Trace[TraceLevel.OP, target=StaticString("gpu")](
        "quantize_tensor_dynamic_scaled_fp8",
        task_id=Int(ctx.device().id),
    ):
        if num_rows == 0:
            return

        # Per-tensor mode runs three launches, and each one only reads what an
        # earlier launch wrote, since blocks of one grid can't order a read of
        # a slot against another block's write to it.
        # 1) Every (row, group) block writes its group max to scales.
        # 2) One block reduces those maxes and writes the per-tensor scale back
        #    to every slot.
        # 3) Every block quantizes its group with the scale in its own slot.
        if num_rows > 1:
            var scales_kernel = _ComputeScalesFp8Kernel[
                out_type=out_dtype,
                num_threads=num_threads,
                group_size=group_size,
                simd_width=simd_width,
                pdl_level=pdl_level,
            ](
                wrap,
                scales.address_space_cast[.generic](),
                scale_ub.cast[scales_dtype](),
            )

            ctx.enqueue_closure(
                scales_kernel,
                grid_dim=(num_rows, num_cols // group_size, 1),
                block_dim=num_threads,
                attributes=pdl_launch_attributes(pdl_level),
            )

            var reduce_kernel = _ReducePerTensorScaleFp8Kernel[
                out_type=out_dtype,
                num_threads=num_threads,
                num_groups=num_cols // group_size,
                pdl_level=pdl_level,
            ](
                scales.address_space_cast[.generic](),
                scale_ub.cast[scales_dtype](),
                Int32(num_rows),
            )

            ctx.enqueue_closure(
                reduce_kernel,
                grid_dim=1,
                block_dim=num_threads,
                attributes=pdl_launch_attributes(pdl_level),
            )

            var quant_kernel = _QuantizeFp8KernelPerTensor[
                num_threads=num_threads,
                group_size=group_size,
                simd_width=simd_width,
                pdl_level=pdl_level,
            ](
                wrap,
                scaled_output.address_space_cast[.generic](),
                scales.address_space_cast[.generic](),
            )

            ctx.enqueue_closure(
                quant_kernel,
                grid_dim=(num_rows, num_cols // group_size, 1),
                block_dim=num_threads,
                attributes=pdl_launch_attributes(pdl_level),
            )
        else:
            var kernel = _QuantizeFp8Kernel[
                num_threads=num_threads,
                group_size=group_size,
                simd_width=simd_width,
                pdl_level=pdl_level,
            ](
                wrap,
                scaled_output.address_space_cast[.generic](),
                scales.address_space_cast[.generic](),
                scale_ub.cast[scales_dtype](),
                0.0,
                None,
                num_rows,
            )

            ctx.enqueue_closure(
                kernel,
                grid_dim=(num_rows, num_cols // group_size, 1),
                block_dim=num_threads,
                attributes=pdl_launch_attributes(pdl_level),
            )


########################################################
# dynamic scaled fp8 quantization
########################################################


@inline(.always)
def quantize_dynamic_scaled_fp8[
    out_dtype: DType,
    in_dtype: DType,
    scales_dtype: DType,
    InputFnType: _row_col_input_fn_trait[in_dtype],
    //,
    group_size_or_per_token: Int,
    num_cols: Int,
    pdl_level: PDLLevel = PDLLevel.OVERLAP_AT_BEGINNING,
    row_bounded: Bool = False,
    pow2_scales: Bool = False,
](
    input_fn: InputFnType,
    scaled_output: TileTensor[mut=True, out_dtype, ...],
    scales: TileTensor[mut=True, scales_dtype, ...],
    scale_ub: Float32,
    ctx: DeviceContext,
    num_rows: Int,
    amax_floor: Float32 = 0.0,
    row_limit: Optional[Pointer[UInt32, ImmUnsafeUntrackedOrigin]] = None,
) raises:
    """TileTensor primary implementation of dynamic scaled FP8 quantization.

    `amax_floor` lower-bounds a group's max-abs before the scale is derived,
    which is how QAT recipes such as DeepSeek-V4's `act_quant` (floor 1e-4)
    keep near-zero activation groups on the scale grid the checkpoint was
    trained against. It is only honored on the `float8_e8m0fnu` scale path;
    `0` (the default) leaves the scale unchanged.

    `pow2_scales` derives each scale as the `float8_e8m0fnu` path does and
    stores it widened to `scales_dtype`, which a consumer that wants float32
    UE8M0 scales would otherwise get from a separate cast.

    When `row_bounded`, `row_limit` points at a device-resident count of live
    rows and the kernel grid-strides over `[0, row_limit)` instead of covering
    all `num_rows`. Rows at or past that count keep whatever the output and
    scales buffers already held.

    `pdl_level` picks when the kernel releases its dependents. The kernel
    always waits for the predecessor grid before it reads anything a
    predecessor wrote, including `row_limit`. At the default
    `PDLLevel.OVERLAP_AT_BEGINNING` it releases dependents right after that
    wait, so a PDL-aware consumer can run its predecessor-independent setup
    while the quantizer runs; `PDLLevel.ON` releases them when the kernel
    exits, and `PDLLevel.OFF` launches without PDL. A dependent's own wait
    still blocks until this grid has completed, so every level is safe for a
    consumer that waits before reading the outputs.
    """
    comptime assert scaled_output.rank == 2, "expected rank-2 output"
    comptime assert scales.rank == 2, "expected rank-2 scales"

    comptime assert scales_dtype in (
        DType.bfloat16,
        DType.float16,
        DType.float32,
        DType.float8_e8m0fnu,
    ), "scales dtype should be bfloat16, float16 or float32"
    comptime assert out_dtype in (
        DType.float8_e4m3fn,
        DType.float8_e4m3fnuz,
    ), "output dtype should be float8_e4m3fn or float8_e4m3fnuz"

    comptime assert (scales_dtype != .float8_e8m0fnu) or (
        out_dtype == .float8_e4m3fn
    ), "float8_e8m0fnu is only supported for float8_e4m3fn output dtype"
    comptime assert not pow2_scales or (
        scales_dtype == .float32 and out_dtype == .float8_e4m3fn
    ), "pow2_scales widens UE8M0 scales to float32 for float8_e4m3fn output"

    comptime group_size = num_cols if group_size_or_per_token == -1 else group_size_or_per_token
    comptime simd_width = 16 if group_size % 16 == 0 else 8 if group_size % 8 == 0 else 4
    comptime warp_size = ctx.default_device_info.warp_size
    comptime max_warps_per_block = ctx.default_device_info.max_thread_block_size // warp_size
    comptime groups_per_warp = _groups_per_warp[group_size, simd_width]()
    comptime warps_per_block = _SUBWARP_BLOCK_WARPS if groups_per_warp > 0 else min(
        ceildiv(group_size // simd_width, warp_size), max_warps_per_block
    )
    comptime num_threads = warps_per_block * warp_size
    comptime rows_per_block = warps_per_block * groups_per_warp if groups_per_warp > 0 else 1

    comptime assert (
        group_size % simd_width == 0
    ), "group size must be multiple of simd size"

    # TODO: MOCO-4295
    @inline(.always)
    def wrap[
        width: Int, alignment: Int
    ](row: Int, col: Int) {var input_fn} -> SIMD[in_dtype, width]:
        return input_fn.__call__[width=width, alignment=alignment](row, col)

    with Trace[TraceLevel.OP, target=StaticString("gpu")](
        "quantize_dynamic_scaled_fp8",
        task_id=Int(ctx.device().id),
    ):
        if num_rows == 0:
            return

        comptime if get_defined_bool["ENABLE_PER_TENSOR_FP8_QUANTIZE", False]():
            # Per-tensor scaling reduces across every row, so a row bound would
            # change the scale itself rather than just skip work.
            comptime assert not row_bounded, (
                "row_bounded is not supported with"
                " ENABLE_PER_TENSOR_FP8_QUANTIZE"
            )
            quantize_tensor_dynamic_scaled_fp8[
                in_dtype=in_dtype,
                group_size_or_per_token=group_size_or_per_token,
                num_cols=num_cols,
                pdl_level=pdl_level,
            ](
                input_fn,
                scaled_output,
                scales,
                scale_ub,
                ctx,
                num_rows,
            )

        else:
            var kernel = _QuantizeFp8Kernel[
                num_threads=num_threads,
                group_size=group_size,
                simd_width=simd_width,
                row_bounded=row_bounded,
                pdl_level=pdl_level,
                pow2_scales=pow2_scales,
            ](
                wrap,
                scaled_output.address_space_cast[.generic](),
                scales.address_space_cast[.generic](),
                scale_ub.cast[scales_dtype](),
                amax_floor,
                row_limit,
                num_rows,
            )

            comptime num_groups = num_cols // group_size
            var grid_rows = ceildiv(num_rows, rows_per_block)
            var grid = Dim(grid_rows, num_groups)
            comptime if row_bounded:
                # Cover the device several times over so a bounded launch still
                # saturates it, while keeping the decode shape (a few live rows
                # in a worst-case-sized buffer) off the empty-block floor a
                # full-height grid would pay. Purely a launch-geometry choice:
                # the kernel grid-strides to the device-side live count, so any
                # cap computes the same result.
                comptime blocks_per_sm = 12 if groups_per_warp > 0 else 64
                comptime grid_row_cap = max(
                    1,
                    ceildiv(
                        ctx.default_device_info.sm_count * blocks_per_sm,
                        num_groups,
                    ),
                )
                grid_rows = min(grid_rows, grid_row_cap)
                # The column groups go in grid x and the row blocks in y.
                # Blocks dispatch in grid order, x fastest, so this starts the
                # live rows of every group first and leaves the blocks past
                # the live count, which only read it and exit, to the end.
                # With the row blocks in x, a group's live blocks would queue
                # behind every block of the groups before it.
                grid = Dim(num_groups, grid_rows)
            ctx.enqueue_closure(
                kernel,
                grid_dim=grid,
                block_dim=num_threads,
                attributes=pdl_launch_attributes(pdl_level),
            )


# Warps per block when a warp covers whole quantization groups.
comptime _SUBWARP_BLOCK_WARPS = 4


def _groups_per_warp[group_size: Int, simd_width: Int]() -> Int:
    """Returns how many groups a warp quantizes at once, or 0 if one is wider.

    A group spans `group_size // simd_width` lanes. When that divides the warp,
    each warp packs several groups (one per lane slice) and reduces their max
    with shuffles instead of leaving most of a block's lanes idle.
    """
    comptime lanes_per_group = group_size // simd_width
    comptime if lanes_per_group <= WARP_SIZE and (
        WARP_SIZE % lanes_per_group == 0
    ):
        return WARP_SIZE // lanes_per_group
    return 0


@fieldwise_init
struct _QuantizeFp8Kernel[
    out_type: DType,
    scales_type: DType,
    output_layout: TensorLayout,
    output_origin: MutOrigin,
    output_engine: TensorEngine,
    output_idx_type: DType,
    scales_layout: TensorLayout,
    scales_origin: MutOrigin,
    scales_engine: TensorEngine,
    scales_idx_type: DType,
    //,
    in_type: DType,
    InputFnType: _row_col_input_fn_trait[in_type],
    num_threads: Int,
    group_size: Int,
    simd_width: Int,
    pdl_level: PDLLevel,
    row_bounded: Bool = False,
    pow2_scales: Bool = False,
](ImplicitlyCopyable, RegisterPassable, def() -> None):
    var input_fn: Self.InputFnType
    var output: TileTensor[
        mut=True,
        Self.out_type,
        Self.output_layout,
        Self.output_origin,
        Engine=Self.output_engine,
        linear_idx_type=Self.output_idx_type,
    ]
    var scales: TileTensor[
        mut=True,
        Self.scales_type,
        Self.scales_layout,
        Self.scales_origin,
        Engine=Self.scales_engine,
        linear_idx_type=Self.scales_idx_type,
    ]
    var scale_ub: Scalar[Self.scales_type]
    var amax_floor: Float32
    # Device-resident live row count, read once per block when `row_bounded`.
    # It cannot be a launch parameter: on the EP path the dispatch that fills
    # the activation buffer publishes this count from the GPU, so the host has
    # no safe value for it at enqueue time.
    var row_limit: Optional[Pointer[UInt32, ImmUnsafeUntrackedOrigin]]
    var num_rows: Int

    @staticmethod
    @inline(.always)
    def _group_scale[
        accum_type: DType
    ](
        group_max: Scalar[accum_type],
        scale_ub: Scalar[Self.scales_type],
        amax_floor: Float32,
    ) -> Tuple[Scalar[Self.scales_type], Scalar[accum_type]]:
        """Derives a group's scale and its reciprocal from the group max-abs."""
        comptime fp8_max = Scalar[Self.out_type].max_finite

        comptime if Self.scales_type == .float8_e8m0fnu or Self.pow2_scales:
            var scale_factor = (
                max(
                    max(group_max, amax_floor.cast[accum_type]())
                    / fp8_max.cast[accum_type](),
                    Float64(1e-10).cast[accum_type](),
                )
                .cast[.float8_e8m0fnu]()
                .cast[Self.scales_type]()
            )
            var scale_factor_recip = (
                Scalar[accum_type](0) if group_max
                == 0 else Scalar[accum_type](1)
                / scale_factor.cast[accum_type]()
            )
            return (scale_factor, scale_factor_recip)
        else:
            return compute_dynamic_fp8_scale[Self.out_type](group_max, scale_ub)

    @staticmethod
    @inline(.always)
    def _row_block() -> Int:
        """Returns this block's row-block index.

        A row-bounded launch puts the column groups in grid x and the row
        blocks in y (see `quantize_dynamic_scaled_fp8`); an unbounded one the
        other way around.
        """
        comptime if Self.row_bounded:
            return block_idx.y
        return block_idx.x

    @staticmethod
    @inline(.always)
    def _row_blocks() -> Int:
        """Returns the number of row blocks in the grid."""
        comptime if Self.row_bounded:
            return grid_dim.y
        return grid_dim.x

    @staticmethod
    @inline(.always)
    def _group() -> Int:
        """Returns this block's column-group index."""
        comptime if Self.row_bounded:
            return block_idx.x
        return block_idx.y

    @inline(.always)
    def _quantize_warp_groups(self):
        """Quantizes with a warp per several groups, one row per lane slice.

        A group is `lanes_per_group` consecutive lanes, so a warp quantizes
        `WARP_SIZE // lanes_per_group` rows of the same column group at once;
        the max is a shuffle reduce and the scales of those rows land
        contiguously. Rows past the bound still run the shuffles (the warp
        stays convergent) but load zeros and store nothing.
        """
        comptime lanes_per_group = Self.group_size // Self.simd_width
        comptime groups_per_warp = WARP_SIZE // lanes_per_group
        comptime rows_per_block = (
            Self.num_threads // WARP_SIZE
        ) * groups_per_warp
        comptime accum_type = get_accum_type[Self.in_type]()

        comptime assert (Self.scales_type != .float8_e8m0fnu) or (
            accum_type == .float32
        ), (
            "float8_e8m0fnu quantization is only supported for float32 accum"
            " type"
        )

        var input_fn = self.input_fn
        var output = self.output
        var scales = self.scales
        var scale_ub = self.scale_ub
        var amax_floor = self.amax_floor

        var group_idx = Self._group()
        var lane = lane_id()
        var lane_in_group = lane % lanes_per_group
        var row_in_block = warp_id() * groups_per_warp + lane // lanes_per_group
        var col = group_idx * Self.group_size + lane_in_group * Self.simd_width

        with PDL[Self.pdl_level == PDLLevel.OVERLAP_AT_BEGINNING]():
            var row_end = self.num_rows
            comptime if Self.row_bounded:
                # Clamp the device-side count rather than trust it, as in the
                # block-per-group path. An earlier grid writes it, so it is
                # read only once the PDL wait has returned.
                row_end = min(
                    Int(self.row_limit.value()[]), Int(output.dim[0]())
                )

            for tile in range(
                Self._row_block() * rows_per_block,
                row_end,
                Self._row_blocks() * rows_per_block,
            ):
                var row = tile + row_in_block
                var live = row < row_end

                var input_vec = SIMD[accum_type, Self.simd_width](0)
                if live:
                    input_vec = input_fn[
                        width=Self.simd_width,
                        alignment=Self.simd_width,
                    ](row, col).cast[accum_type]()

                var group_max = abs(input_vec).reduce_max()
                comptime if lanes_per_group > 1:
                    group_max = warp.lane_group_max[lanes_per_group](group_max)

                var scale_factor, scale_factor_recip = Self._group_scale(
                    group_max, scale_ub, amax_floor
                )

                if live:
                    if lane_in_group == 0:
                        scales.store((group_idx, row), scale_factor)
                    output.store(
                        (row, col),
                        fp8_quantize[Self.out_type](
                            input_vec, scale_factor_recip
                        ),
                    )

    @__llvm_metadata(
        MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](
            Int32(Self.num_threads)
        )
    )
    @__name(
        t"fp8_quantize_{Self.out_type}_{Self.scales_type}_gs{Self.group_size}_w{Self.simd_width}_t{Self.num_threads}{'_rb' if Self.row_bounded else ''}",
    )
    def __call__(self):
        comptime if _groups_per_warp[Self.group_size, Self.simd_width]() > 0:
            self._quantize_warp_groups()
            return

        var input_fn = self.input_fn
        var output = self.output
        var scales = self.scales
        var scale_ub = self.scale_ub
        var amax_floor = self.amax_floor
        comptime use_warp_tiling = Self.group_size <= Self.num_threads * Self.simd_width
        comptime accum_type = get_accum_type[Self.in_type]()

        comptime assert (Self.scales_type != .float8_e8m0fnu) or (
            accum_type == .float32
        ), (
            "float8_e8m0fnu quantization is only supported for float32 accum"
            " type"
        )

        var tid = thread_idx.x
        var group_idx = Self._group()

        # Both bounds are block-uniform, so every thread runs the same trip
        # count and the `block.max` barrier below stays convergent. Unbounded
        # launches keep one row per block, exactly as before.
        var row_start = Self._row_block()

        with PDL[Self.pdl_level == PDLLevel.OVERLAP_AT_BEGINNING]():
            var row_end: Int
            var row_step: Int
            comptime if Self.row_bounded:
                # The count comes from device memory, so clamp it rather than
                # trust it: a malformed prefix sum would otherwise write past
                # the end of both output buffers. An earlier grid writes it, so
                # it is read only once the PDL wait has returned.
                row_end = min(
                    Int(self.row_limit.value()[]), Int(output.dim[0]())
                )
                row_step = Self._row_blocks()
            else:
                row_end = row_start + 1
                row_step = 1

            for row in range(row_start, row_end, row_step):
                var input_vec = SIMD[accum_type, Self.simd_width](0)
                var thread_max = Scalar[accum_type](0)

                for i in range(
                    tid, Self.group_size // Self.simd_width, Self.num_threads
                ):
                    var idx: Int = (
                        i * Self.simd_width + group_idx * Self.group_size
                    )
                    input_vec = input_fn.__call__[
                        width=Self.simd_width,
                        alignment=Self.simd_width,
                    ](row, idx).cast[accum_type]()
                    thread_max = max(thread_max, abs(input_vec).reduce_max())

                var group_max = block.max[
                    block_size=Self.num_threads, broadcast=True
                ](thread_max)

                var scale_factor, scale_factor_recip = Self._group_scale(
                    group_max, scale_ub, amax_floor
                )

                if tid == 0:
                    scales.store(Coord(group_idx, row), scale_factor)

                for i in range(
                    tid, Self.group_size // Self.simd_width, Self.num_threads
                ):
                    var idx: Int = (
                        i * Self.simd_width + group_idx * Self.group_size
                    )

                    comptime if use_warp_tiling:
                        pass
                    else:
                        input_vec = input_fn.__call__[
                            width=Self.simd_width,
                            alignment=Self.simd_width,
                        ](row, idx).cast[accum_type]()

                    output.store(
                        Coord(row, idx),
                        fp8_quantize[Self.out_type](
                            input_vec, scale_factor_recip
                        ),
                    )


########################################################
# dynamic scaled fp8 quantization into grouped MX scale tiles
########################################################

# One 1x128 power-of-two scale repeated over its four 32-element MX groups is
# exactly one SF-atom column: 4 contiguous bytes of the 5D TCGEN layout.
comptime _GROUPED_MX_GROUP_SIZE = SF_ATOM_K * MXFP8_SF_VECTOR_SIZE


def quantize_dynamic_scaled_fp8_grouped_mx[
    out_dtype: DType,
    in_dtype: DType,
    scales_dtype: DType,
    InputFnType: _row_col_input_fn_trait[in_dtype],
    //,
    num_cols: Int,
    pdl_level: PDLLevel = PDLLevel.ON,
](
    input_fn: InputFnType,
    scaled_output: TileTensor[mut=True, out_dtype, ...],
    scales_mx: TileTensor[mut=True, scales_dtype, address_space=.generic, ...],
    group_starts: TileTensor[
        mut=False, DType.uint32, address_space=.generic, ...
    ],
    scale_offsets: TileTensor[
        mut=False, DType.uint32, address_space=.generic, ...
    ],
    ctx: DeviceContext,
    num_rows: Int,
    amax_floor: Float32 = 0.0,
) raises:
    """1x128 e8m0 dynamic fp8 quantization of group-sorted rows, with the
    scales written straight into the 5D MX scale tiles of a grouped
    block-scaled GEMM.

    The codes and scales are those of `quantize_dynamic_scaled_fp8` with
    `group_size_or_per_token=128` and `float8_e8m0fnu` scales, bit for bit.
    Each 128-element scale is stored over its four 32-element MX groups, at
    the scale row the grouped GEMM reads for that activation row: row `m` of
    group `g` (`group_starts[g] <= m < group_starts[g + 1]`) lands in tile
    `(m - start) // 128 + start // 128 + scale_offsets[g]`, row
    `(m - start) % 128`. The rest of each group's last tile is zeroed; tiles
    no group reaches are not written. Rows at or past `group_starts[-1]`
    (rows no GEMM group covers) get codes only.

    Parameters:
        out_dtype: Code dtype; must be `float8_e4m3fn`.
        in_dtype: Input dtype (inferred).
        scales_dtype: Scale dtype; must be `float8_e8m0fnu`.
        InputFnType: Input lambda type (inferred).
        num_cols: K, a multiple of 128.
        pdl_level: Programmatic dependent launch level.

    Args:
        input_fn: Loads `width` input elements at `(row, col)`.
        scaled_output: `[num_rows, K]` fp8 codes.
        scales_mx: `[scale_rows / 128, K / 128, 32, 4, 4]` e8m0 MX scale tiles.
        group_starts: `[groups + 1]` exclusive prefix sum of the group sizes.
        scale_offsets: `[groups]` per-group scale tile offsets, as passed to
            the grouped GEMM.
        ctx: Device context used to enqueue the kernel.
        num_rows: Number of activation rows.
        amax_floor: Lower bound on a group's max-abs, as in
            `quantize_dynamic_scaled_fp8`.
    """
    comptime assert out_dtype == .float8_e4m3fn, "codes must be float8_e4m3fn"
    comptime assert (
        scales_dtype == MXFP8_SF_DTYPE
    ), "MX scale tiles need float8_e8m0fnu scales"
    comptime assert (
        num_cols % _GROUPED_MX_GROUP_SIZE == 0
    ), "K must be a multiple of 128"
    comptime assert scaled_output.rank == 2, "expected rank-2 output"
    comptime assert scales_mx.rank == 5, "expected rank-5 MX scales"

    # Eight lanes per group, 16 elements a lane. The group max is exact
    # under any reduction order, so this matches
    # `quantize_dynamic_scaled_fp8`'s packed-warp launch bit for bit.
    comptime group_size = _GROUPED_MX_GROUP_SIZE
    comptime simd_width = 16
    comptime num_threads = WARP_SIZE

    # TODO: MOCO-4295
    @inline(.always)
    def wrap[
        width: Int, alignment: Int
    ](row: Int, col: Int) {var input_fn} -> SIMD[in_dtype, width]:
        return input_fn.__call__[width=width, alignment=alignment](row, col)

    with Trace[TraceLevel.OP, target=StaticString("gpu")](
        "quantize_dynamic_scaled_fp8_grouped_mx",
        task_id=Int(ctx.device().id),
    ):
        if num_rows == 0:
            return

        # A warp quantizes four groups a pass. Decode rows spread one pass
        # a warp over the grid; prefill rows take a whole row a warp, so the
        # launch is not hundreds of thousands of one-warp blocks.
        comptime per_pass = num_threads * simd_width // group_size
        var passes = ceildiv(num_cols // group_size, per_pass)
        var passes_per_warp = 1 if num_rows <= 64 else passes
        var kernel = _QuantizeFp8GroupedMxKernel[
            num_threads=num_threads,
            group_size=group_size,
            simd_width=simd_width,
        ](
            wrap,
            scaled_output.address_space_cast[.generic](),
            scales_mx,
            group_starts,
            scale_offsets,
            Int(scale_offsets.dim[0]()),
            num_cols // group_size,
            amax_floor,
            passes_per_warp,
        )

        ctx.enqueue_closure(
            kernel,
            grid_dim=(num_rows, ceildiv(passes, passes_per_warp), 1),
            block_dim=num_threads,
            attributes=pdl_launch_attributes(pdl_level),
        )


@fieldwise_init
struct _QuantizeFp8GroupedMxKernel[
    out_type: DType,
    output_layout: TensorLayout,
    output_origin: MutOrigin,
    output_engine: TensorEngine,
    output_idx_type: DType,
    scales_type: DType,
    scales_layout: TensorLayout,
    scales_origin: MutOrigin,
    scales_engine: TensorEngine,
    scales_idx_type: DType,
    starts_layout: TensorLayout,
    starts_origin: ImmOrigin,
    starts_engine: TensorEngine,
    starts_idx_type: DType,
    offsets_layout: TensorLayout,
    offsets_origin: ImmOrigin,
    offsets_engine: TensorEngine,
    offsets_idx_type: DType,
    //,
    in_type: DType,
    InputFnType: _row_col_input_fn_trait[in_type],
    num_threads: Int,
    group_size: Int,
    simd_width: Int,
](ImplicitlyCopyable, RegisterPassable, def() -> None):
    var input_fn: Self.InputFnType
    var output: TileTensor[
        mut=True,
        Self.out_type,
        Self.output_layout,
        Self.output_origin,
        Engine=Self.output_engine,
        linear_idx_type=Self.output_idx_type,
    ]
    var scales_mx: TileTensor[
        mut=True,
        Self.scales_type,
        Self.scales_layout,
        Self.scales_origin,
        Engine=Self.scales_engine,
        linear_idx_type=Self.scales_idx_type,
    ]
    var group_starts: TileTensor[
        mut=False,
        DType.uint32,
        Self.starts_layout,
        Self.starts_origin,
        Engine=Self.starts_engine,
        linear_idx_type=Self.starts_idx_type,
    ]
    var scale_offsets: TileTensor[
        mut=False,
        DType.uint32,
        Self.offsets_layout,
        Self.offsets_origin,
        Engine=Self.offsets_engine,
        linear_idx_type=Self.offsets_idx_type,
    ]
    var num_groups: Int
    var sf_cols: Int
    var amax_floor: Float32
    var passes_per_warp: Int

    @inline(.always)
    def _sf_word(self, sf_row: Int, sf_col: Int) -> Int:
        # Index, in 4-byte words, of SF-atom column `sf_col` of scale row
        # `sf_row` in the layout `set_scale_factor` writes.
        comptime atom_words = SF_ATOM_M[0] * SF_ATOM_M[1]
        return (
            (sf_row // SF_MN_GROUP_SIZE * self.sf_cols + sf_col) * atom_words
            + (sf_row % SF_ATOM_M[0]) * SF_ATOM_M[1]
            + (sf_row % SF_MN_GROUP_SIZE) // SF_ATOM_M[0]
        )

    @__llvm_metadata(
        MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](
            Int32(Self.num_threads)
        )
    )
    def __call__(self):
        var passes_per_warp = self.passes_per_warp
        var input_fn = self.input_fn
        var output = TileTensor(self.output.unsafe_ptr(), self.output.layout)
        var amax_floor = self.amax_floor
        comptime fp8_max = Scalar[Self.out_type].max_finite
        comptime accum_type = get_accum_type[Self.in_type]()
        comptime assert accum_type == .float32, (
            "float8_e8m0fnu quantization is only supported for float32 accum"
            " type"
        )
        comptime lanes = Self.group_size // Self.simd_width
        comptime per_pass = Self.num_threads // lanes
        comptime assert lanes * per_pass == Self.num_threads

        var lane = Int(thread_idx.x)
        var row = Int(block_idx.x)
        var seg = lane // lanes
        var sub = lane - seg * lanes
        var first = Int(block_idx.y) * passes_per_warp
        # Each scale fills one SF-atom column: 4 contiguous e8m0 bytes.
        var words = self.scales_mx.unsafe_ptr().unsafe_bitcast[UInt32]()

        with PDL():
            # Under PDL this grid may start before its predecessor has
            # finished: nothing a predecessor wrote (`group_starts`,
            # `scale_offsets`, the input) may be read before the wait above.
            var sf_row, pad_end = self._scale_row(row)
            for p in range(first, first + passes_per_warp):
                var group_idx = p * per_pass + seg
                var live = group_idx < self.sf_cols
                var idx = sub * Self.simd_width + group_idx * Self.group_size
                # The scale and codes below must stay `_QuantizeFp8Kernel`'s
                # e8m0 `_group_scale`, operation for operation.
                var input_vec = SIMD[accum_type, Self.simd_width](0)
                if live:
                    input_vec = input_fn.__call__[
                        width=Self.simd_width,
                        alignment=Self.simd_width,
                    ](row, idx).cast[accum_type]()
                var thread_max = max(
                    Scalar[accum_type](0), abs(input_vec).reduce_max()
                )
                var group_max = warp.lane_group_max[num_lanes=lanes](thread_max)

                var scale_factor = max(
                    max(group_max, amax_floor.cast[accum_type]())
                    / fp8_max.cast[accum_type](),
                    Float64(1e-10).cast[accum_type](),
                ).cast[MXFP8_SF_DTYPE]()
                var scale_factor_recip = (
                    Scalar[accum_type](0) if group_max
                    == 0 else Scalar[accum_type](1)
                    / scale_factor.cast[accum_type]()
                )
                if not live:
                    continue
                if sub == 0 and sf_row >= 0:
                    var byte = bitcast[DType.uint8](scale_factor).cast[
                        DType.uint32
                    ]()
                    words.unsafe_store(
                        self._sf_word(sf_row, group_idx), byte * 0x01010101
                    )
                output.store(
                    (row, idx),
                    fp8_quantize[Self.out_type](input_vec, scale_factor_recip),
                )

            # The group's last row also clears the rest of its last tile;
            # those rows are only ever multiplied into rows the GEMM does not
            # store.
            for p in range(first, first + passes_per_warp):
                for sf_col in range(
                    p * per_pass, min((p + 1) * per_pass, self.sf_cols)
                ):
                    for pad_row in range(
                        sf_row + 1 + lane, pad_end, Self.num_threads
                    ):
                        words.unsafe_store(
                            self._sf_word(pad_row, sf_col), UInt32(0)
                        )

    @inline(.always)
    def _scale_row(self, row: Int) -> Tuple[Int, Int]:
        """``(scale-tile row of activation row ``row``, end of the padding
        it clears)``: ``(-1, 0)`` past the last group, and an empty padding
        range unless ``row`` is its group's last."""
        var n = self.num_groups
        if row >= Int(self.group_starts[n]):
            return (-1, 0)
        # The group holding `row`: the last g with group_starts[g] <= row.
        # An empty group shares its start with the next group and loses.
        var lo = 0
        var hi = n - 1
        while lo < hi:
            var mid = (lo + hi + 1) // 2
            if Int(self.group_starts[mid]) <= row:
                lo = mid
            else:
                hi = mid - 1
        var start = Int(self.group_starts[lo])
        var end = Int(self.group_starts[lo + 1])
        var tile_base = (
            start // SF_MN_GROUP_SIZE + Int(self.scale_offsets[lo])
        ) * SF_MN_GROUP_SIZE
        var sf_row = tile_base + (row - start)
        if row != end - 1:
            return (sf_row, 0)
        return (sf_row, tile_base + align_up(end - start, SF_MN_GROUP_SIZE))


@fieldwise_init
struct _ComputeScalesFp8Kernel[
    out_type: DType,
    scales_type: DType,
    scales_layout: TensorLayout,
    scales_origin: MutOrigin,
    scales_engine: TensorEngine,
    scales_idx_type: DType,
    //,
    in_type: DType,
    InputFnType: _row_col_input_fn_trait[in_type],
    num_threads: Int,
    group_size: Int,
    simd_width: Int,
    pdl_level: PDLLevel,
](ImplicitlyCopyable, RegisterPassable, def() -> None):
    var input_fn: Self.InputFnType
    var scales: TileTensor[
        mut=True,
        Self.scales_type,
        Self.scales_layout,
        Self.scales_origin,
        Engine=Self.scales_engine,
        linear_idx_type=Self.scales_idx_type,
    ]
    var scale_ub: Scalar[Self.scales_type]

    @__llvm_metadata(
        MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](
            Int32(Self.num_threads)
        )
    )
    @__name(
        t"fp8_compute_scales_{Self.out_type}_{Self.scales_type}_gs{Self.group_size}_w{Self.simd_width}_t{Self.num_threads}",
    )
    def __call__(self):
        """Compute per-group FP8 scale factors without quantizing.

        Each block scans its (row, group) tile via ``input_fn``, computes the
        group's max-abs, and writes it to ``scales[group_idx, row]``. This is
        the first launch of the per-tensor path; `_ReducePerTensorScaleFp8Kernel`
        reduces these maxes to the tensor-wide scale.
        """
        var input_fn = self.input_fn
        var scales = self.scales
        comptime fp8_max = Scalar[Self.out_type].max_finite
        comptime accum_type = get_accum_type[Self.in_type]()

        comptime assert Self.scales_type in (
            DType.bfloat16,
            DType.float16,
            DType.float32,
        ), "scales dtype should be bfloat16, float16 or float32"
        comptime assert (Self.scales_type != .float8_e8m0fnu) or (
            accum_type == .float32
        ), (
            "float8_e8m0fnu quantization is only supported for float32 accum"
            " type"
        )

        var thread_max = Scalar[accum_type](0)

        var tid = thread_idx.x
        var row = block_idx.x
        var group_idx = block_idx.y

        with PDL[Self.pdl_level == PDLLevel.OVERLAP_AT_BEGINNING]():
            for i in range(
                Int(tid), Self.group_size // Self.simd_width, Self.num_threads
            ):
                var idx: Int = i * Self.simd_width + group_idx * Self.group_size
                var input_vec = input_fn.__call__[
                    width=Self.simd_width,
                    alignment=Self.simd_width,
                ](row, idx).cast[accum_type]()
                thread_max = max(thread_max, abs(input_vec).reduce_max())

            var group_max = block.max[
                block_size=Self.num_threads, broadcast=True
            ](thread_max)

            if tid == 0:
                scales.store(
                    Coord(group_idx, row), group_max.cast[Self.scales_type]()
                )


@fieldwise_init
struct _ReducePerTensorScaleFp8Kernel[
    scales_type: DType,
    scales_layout: TensorLayout,
    scales_origin: MutOrigin,
    scales_engine: TensorEngine,
    scales_idx_type: DType,
    //,
    out_type: DType,
    num_threads: Int,
    num_groups: Int,
    pdl_level: PDLLevel,
](ImplicitlyCopyable, RegisterPassable, def() -> None):
    var scales: TileTensor[
        mut=True,
        Self.scales_type,
        Self.scales_layout,
        Self.scales_origin,
        Engine=Self.scales_engine,
        linear_idx_type=Self.scales_idx_type,
    ]
    var scale_ub: Scalar[Self.scales_type]
    var num_rows_dev: Int32

    @__llvm_metadata(
        MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](
            Int32(Self.num_threads)
        )
    )
    @__name(
        t"fp8_reduce_per_tensor_scale_{Self.scales_type}_{Self.out_type}_g{Self.num_groups}_t{Self.num_threads}",
    )
    def __call__(self):
        """Reduces the per-group maxes to one per-tensor FP8 scale.

        Runs as a single block. It reads every group max that
        `_ComputeScalesFp8Kernel` wrote to ``scales``, then overwrites every
        slot with the per-tensor scale factor, so downstream readers that index
        ``scales[group_idx, row]`` all see the same value.
        """
        var scales = self.scales
        var num_rows = Int(self.num_rows_dev)
        var tid = thread_idx.x

        with PDL[Self.pdl_level == PDLLevel.OVERLAP_AT_BEGINNING]():
            var thread_max = Scalar[Self.scales_type](0)
            comptime for g in range(Self.num_groups):
                for r in range(tid, num_rows, Self.num_threads):
                    thread_max = max(
                        thread_max,
                        rebind[Scalar[Self.scales_type]](
                            scales.load(Coord(g, r))
                        ),
                    )

            # The writes below need no barrier: each thread overwrites only
            # the slots it read itself.
            var tensor_max = block.max[
                block_size=Self.num_threads, broadcast=True
            ](thread_max)
            var scale_factor = compute_dynamic_fp8_scale[Self.out_type](
                tensor_max, self.scale_ub
            )[0]

            comptime for g in range(Self.num_groups):
                for r in range(tid, num_rows, Self.num_threads):
                    scales.store(Coord(g, r), scale_factor)


@fieldwise_init
struct _QuantizeFp8KernelPerTensor[
    out_type: DType,
    scales_type: DType,
    output_layout: TensorLayout,
    output_origin: MutOrigin,
    output_engine: TensorEngine,
    output_idx_type: DType,
    scales_layout: TensorLayout,
    scales_origin: MutOrigin,
    scales_engine: TensorEngine,
    scales_idx_type: DType,
    //,
    in_type: DType,
    InputFnType: _row_col_input_fn_trait[in_type],
    num_threads: Int,
    group_size: Int,
    simd_width: Int,
    pdl_level: PDLLevel,
](ImplicitlyCopyable, RegisterPassable, def() -> None):
    var input_fn: Self.InputFnType
    var output: TileTensor[
        mut=True,
        Self.out_type,
        Self.output_layout,
        Self.output_origin,
        Engine=Self.output_engine,
        linear_idx_type=Self.output_idx_type,
    ]
    var scales: TileTensor[
        mut=True,
        Self.scales_type,
        Self.scales_layout,
        Self.scales_origin,
        Engine=Self.scales_engine,
        linear_idx_type=Self.scales_idx_type,
    ]

    @__llvm_metadata(
        MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](
            Int32(Self.num_threads)
        )
    )
    @__name(
        t"fp8_quantize_per_tensor_{Self.out_type}_{Self.scales_type}_gs{Self.group_size}_w{Self.simd_width}_t{Self.num_threads}",
    )
    def __call__(self):
        """Quantizes one (row, group) tile with the per-tensor FP8 scale.

        Reads the scale that `_ReducePerTensorScaleFp8Kernel` wrote to
        ``scales[group_idx, row]`` and does not write ``scales``.
        """
        var input_fn = self.input_fn
        var output = self.output
        var scales = self.scales
        comptime accum_type = get_accum_type[Self.in_type]()

        var tid = thread_idx.x
        var row = block_idx.x
        var group_idx = block_idx.y

        with PDL[Self.pdl_level == PDLLevel.OVERLAP_AT_BEGINNING]():
            # The same guarded reciprocal compute_dynamic_fp8_scale uses, so a
            # near-zero tensor quantizes to fp8 zero instead of 0 * Inf.
            var scale_factor_recip = guarded_inv_scale(
                rebind[Scalar[Self.scales_type]](
                    scales.load(Coord(group_idx, row))
                ).cast[accum_type]()
            )

            for i in range(
                Int(tid), Self.group_size // Self.simd_width, Self.num_threads
            ):
                var idx: Int = i * Self.simd_width + group_idx * Self.group_size
                var input_vec = input_fn.__call__[
                    width=Self.simd_width,
                    alignment=Self.simd_width,
                ](row, idx).cast[accum_type]()
                output.store(
                    Coord(row, idx),
                    fp8_quantize[Self.out_type](input_vec, scale_factor_recip),
                )


@inline(.always)
def batched_quantize_dynamic_scaled_fp8[
    out_dtype: DType,
    in_dtype: DType,
    scales_dtype: DType,
    InputFnType: _batched_input_fn_trait[in_dtype],
    //,
    group_size_or_per_token: Int,
    num_cols: Int,
    pdl_level: PDLLevel = PDLLevel.OVERLAP_AT_BEGINNING,
](
    input_fn: InputFnType,
    scaled_output: TileTensor[mut=True, out_dtype, ...],
    scales: TileTensor[mut=True, scales_dtype, ...],
    scale_ub: Float32,
    ctx: DeviceContext,
    num_rows: Int,
    batch_size: Int,
) raises:
    """TileTensor primary implementation of batched dynamic scaled FP8
    quantization.

    `pdl_level` picks when the kernel releases its dependents, as in
    `quantize_dynamic_scaled_fp8`: right after the wait for the predecessor
    grid at the default `PDLLevel.OVERLAP_AT_BEGINNING`, at kernel exit for
    `PDLLevel.ON`.
    """
    comptime assert scaled_output.rank == 3, "expected rank-3 output"
    comptime assert scales.rank == 3, "expected rank-3 scales"

    comptime assert scales_dtype in (
        DType.bfloat16,
        DType.float16,
        DType.float32,
    ), "scales dtype should be bfloat16, float16 or float32"
    comptime assert out_dtype in (
        DType.float8_e4m3fn,
        DType.float8_e4m3fnuz,
    ), "output dtype should be float8_e4m3fn or float8_e4m3fnuz"

    comptime group_size = num_cols if group_size_or_per_token == -1 else group_size_or_per_token
    comptime simd_width = 16 if group_size % 16 == 0 else 8 if group_size % 8 == 0 else 4
    comptime warp_size = ctx.default_device_info.warp_size
    comptime max_warps_per_block = ctx.default_device_info.max_thread_block_size // warp_size
    comptime warps_per_block = min(
        ceildiv(group_size // simd_width, warp_size), max_warps_per_block
    )
    comptime num_threads = warps_per_block * warp_size

    comptime assert (
        group_size % simd_width == 0
    ), "group size must be multiple of simd size"

    if batch_size == 0 or num_rows == 0:
        return

    # TODO: MOCO-4295
    @inline(.always)
    def wrap[
        width: Int, alignment: Int
    ](batch: Int, row: Int, col: Int) {var input_fn} -> SIMD[in_dtype, width]:
        return input_fn.__call__[width=width, alignment=alignment](
            batch, row, col
        )

    var kernel = _BatchedQuantizeFp8Kernel[
        num_threads=num_threads,
        group_size=group_size,
        simd_width=simd_width,
        pdl_level=pdl_level,
    ](
        wrap,
        scaled_output.address_space_cast[.generic](),
        scales.address_space_cast[.generic](),
        scale_ub.cast[scales_dtype](),
    )

    ctx.enqueue_closure(
        kernel,
        grid_dim=(num_rows, num_cols // group_size, batch_size),
        block_dim=num_threads,
        attributes=pdl_launch_attributes(pdl_level),
    )


@fieldwise_init
struct _BatchedQuantizeFp8Kernel[
    out_type: DType,
    scales_type: DType,
    output_layout: TensorLayout,
    output_origin: MutOrigin,
    output_engine: TensorEngine,
    output_idx_type: DType,
    scales_layout: TensorLayout,
    scales_origin: MutOrigin,
    scales_engine: TensorEngine,
    scales_idx_type: DType,
    //,
    in_type: DType,
    InputFnType: _batched_input_fn_trait[in_type],
    num_threads: Int,
    group_size: Int,
    simd_width: Int,
    pdl_level: PDLLevel,
](ImplicitlyCopyable, RegisterPassable, def() -> None):
    var input_fn: Self.InputFnType
    var output: TileTensor[
        mut=True,
        Self.out_type,
        Self.output_layout,
        Self.output_origin,
        Engine=Self.output_engine,
        linear_idx_type=Self.output_idx_type,
    ]
    var scales: TileTensor[
        mut=True,
        Self.scales_type,
        Self.scales_layout,
        Self.scales_origin,
        Engine=Self.scales_engine,
        linear_idx_type=Self.scales_idx_type,
    ]
    var scale_ub: Scalar[Self.scales_type]

    @__llvm_metadata(
        MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](
            Int32(Self.num_threads)
        )
    )
    @__name(
        t"fp8_batched_quantize_{Self.out_type}_{Self.scales_type}_gs{Self.group_size}_w{Self.simd_width}_t{Self.num_threads}",
    )
    def __call__(self):
        var input_fn = self.input_fn
        var output = self.output
        var scales = self.scales
        var scale_ub = self.scale_ub
        comptime use_warp_tiling = Self.group_size <= Self.num_threads * Self.simd_width
        comptime accum_type = get_accum_type[Self.in_type]()

        var input_vec = SIMD[accum_type, Self.simd_width](0)
        var thread_max = Scalar[accum_type](0)

        var tid = thread_idx.x
        var row = block_idx.x
        var group_idx = block_idx.y
        var batch_idx = block_idx.z

        with PDL[Self.pdl_level == PDLLevel.OVERLAP_AT_BEGINNING]():
            for i in range(
                tid, Self.group_size // Self.simd_width, Self.num_threads
            ):
                var idx: Int = i * Self.simd_width + group_idx * Self.group_size
                input_vec = input_fn.__call__[
                    width=Self.simd_width,
                    alignment=Self.simd_width,
                ](batch_idx, row, idx).cast[accum_type]()
                thread_max = max(thread_max, abs(input_vec).reduce_max())

            var group_max = block.max[
                block_size=Self.num_threads, broadcast=True
            ](thread_max)

            var scale_factor, scale_factor_recip = compute_dynamic_fp8_scale[
                Self.out_type
            ](group_max, scale_ub)

            if tid == 0:
                scales.store(Coord(batch_idx, group_idx, row), scale_factor)

            for i in range(
                tid, Self.group_size // Self.simd_width, Self.num_threads
            ):
                var idx: Int = i * Self.simd_width + group_idx * Self.group_size

                comptime if use_warp_tiling:
                    pass
                else:
                    input_vec = input_fn.__call__[
                        width=Self.simd_width,
                        alignment=Self.simd_width,
                    ](batch_idx, row, idx).cast[accum_type]()

                output.store(
                    Coord(batch_idx, row, idx),
                    fp8_quantize[Self.out_type](input_vec, scale_factor_recip),
                )


########################################################
# scaled fp8 matmul
########################################################


@inline(.always)
def matmul_dynamic_scaled_fp8[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    a_scales_type: DType,
    b_scales_type: DType,
    //,
    input_scale_granularity: StaticString,
    weight_scale_granularity: StaticString,
    m_scale_granularity: Int,
    n_scale_granularity: Int,
    k_scale_granularity: Int,
    transpose_b: Bool = False,
    pdl_level: PDLLevel = PDLLevel.ON,
](
    c: TileTensor[mut=True, c_type, address_space=.generic, ...],
    a: TileTensor[mut=False, a_type, address_space=.generic, ...],
    b: TileTensor[mut=False, b_type, address_space=.generic, ...],
    a_scales: TileTensor[mut=False, a_scales_type, address_space=.generic, ...],
    b_scales: TileTensor[mut=False, b_scales_type, address_space=.generic, ...],
    ctx: DeviceContext,
) raises:
    """TileTensor primary implementation of dynamic scaled FP8 matmul."""
    comptime assert c.rank == 2
    comptime assert a.rank == 2
    comptime assert b.rank == 2
    comptime assert a_scales.rank == 2
    comptime assert b_scales.rank == 2

    comptime assert a_type == b_type, "input A and B dtype should be the same"
    comptime assert (
        a_scales_type == b_scales_type
    ), "input A and B scales dtype should be the same"

    comptime assert a_type in (
        DType.float8_e4m3fn,
        DType.float8_e4m3fnuz,
    ), "input A dtype should be float8_e4m3fn, float8_e4m3fnuz"
    comptime assert b_type in (
        DType.float8_e4m3fn,
        DType.float8_e4m3fnuz,
    ), "input B dtype should be float8_e4m3fn, float8_e4m3fnuz"
    comptime assert a_scales_type in (
        DType.bfloat16,
        DType.float16,
        DType.float32,
    ), "input A scales dtype should be bfloat16, float16 or float32"
    comptime assert b_scales_type in (
        DType.bfloat16,
        DType.float16,
        DType.float32,
    ), "input B scales dtype should be bfloat16, float16 or float32"

    _matmul_dynamic_scaled_fp8_impl[
        input_scale_granularity,
        weight_scale_granularity,
        m_scale_granularity,
        n_scale_granularity,
        k_scale_granularity,
        transpose_b,
        pdl_level,
    ](
        c,
        a,
        b,
        a_scales,
        b_scales,
        ctx,
    )


def _matmul_dynamic_scaled_fp8_impl[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    a_scales_type: DType,
    b_scales_type: DType,
    //,
    input_scale_granularity: StaticString,
    weight_scale_granularity: StaticString,
    m_scale_granularity: Int,
    n_scale_granularity: Int,
    k_scale_granularity: Int,
    transpose_b: Bool = False,
    pdl_level: PDLLevel = PDLLevel(),
](
    c: TileTensor[mut=True, c_type, address_space=.generic, ...],
    a: TileTensor[mut=False, a_type, address_space=.generic, ...],
    b: TileTensor[mut=False, b_type, address_space=.generic, ...],
    a_scales: TileTensor[mut=False, a_scales_type, address_space=.generic, ...],
    b_scales: TileTensor[mut=False, b_scales_type, address_space=.generic, ...],
    ctx: DeviceContext,
) raises:
    """TileTensor implementation of dynamic scaled FP8 matmul."""
    comptime assert a_type == b_type, "input A and B dtype should be the same"
    comptime assert (
        a_scales_type == b_scales_type
    ), "input A and B scales dtype should be the same"

    comptime assert a_type in (
        DType.float8_e4m3fn,
        DType.float8_e4m3fnuz,
    ), "input A dtype should be float8_e4m3fn, float8_e4m3fnuz"
    comptime assert b_type in (
        DType.float8_e4m3fn,
        DType.float8_e4m3fnuz,
    ), "input B dtype should be float8_e4m3fn, float8_e4m3fnuz"
    comptime assert a_scales_type in (
        DType.bfloat16,
        DType.float16,
        DType.float32,
    ), "input A scales dtype should be bfloat16, float16 or float32"
    comptime assert b_scales_type in (
        DType.bfloat16,
        DType.float16,
        DType.float32,
    ), "input B scales dtype should be bfloat16, float16 or float32"

    comptime assert c.rank == 2
    comptime assert a.rank == 2
    comptime assert b.rank == 2
    comptime assert a_scales.rank == 2
    comptime assert b_scales.rank == 2
    # Provide evidence that flat_rank >= 2 for Coord(..., ...)
    # loads/stores on a_scales, b_scales, and c below.
    comptime assert c.flat_rank >= 2
    comptime assert a_scales.flat_rank >= 2
    comptime assert b_scales.flat_rank >= 2

    comptime b_row_axis = 0 if transpose_b else 1
    var M = Int(a.dim[0]())

    if M == 0:
        return

    # get_static_string requires compile-time values, so we use
    # static_shape (which is -1 for dynamic dims). We map -1 to 0
    # in the trace string since trace_arg formats the shape as-is
    # and 0 is a clearer indicator of "unknown at compile time".
    comptime _trace_string = get_static_string[
        trace_arg(
            "A_scales",
            Coord(
                a_scales.static_shape[0] if a_scales.static_shape[0]
                > -1 else 0,
                a_scales.static_shape[1] if a_scales.static_shape[1]
                > -1 else 0,
            ),
            a_scales_type,
        ),
        ";",
        trace_arg(
            "B_scales",
            Coord(
                b_scales.static_shape[0] if b_scales.static_shape[0]
                > -1 else 0,
                b_scales.static_shape[1] if b_scales.static_shape[1]
                > -1 else 0,
            ),
            b_scales_type,
        ),
    ]()

    # Tensorwise and Channelwise scaling
    comptime if (
        input_scale_granularity == "colwise"
        and weight_scale_granularity == "rowwise"
    ) or (input_scale_granularity == weight_scale_granularity == "tensor"):
        logger.info(
            "Dispatching Matmul Dynamic Scaled FP8. Input Scale Granularity: ",
            input_scale_granularity,
            ", Weight Scale Granularity: ",
            weight_scale_granularity,
        )

        comptime if _is_sm10x_gpu(ctx.default_device_info):

            @inline(.always)
            def scale_compute_lambda_fn[
                _dtype: DType,
                width: SIMDLength,
                *,
                alignment: Int,
            ](idx: Coord, val: SIMD[_dtype, width]) {
                var a_scales, var b_scales
            } -> SIMD[_dtype, width]:
                comptime assert (
                    idx.rank == 2
                ), "the matmul epilogue contract is rank 2"
                var a_scale = a_scales.load[width=1]((Idx[0], idx[0])).cast[
                    .float32
                ]()
                var b_scale: SIMD[.float32, width]

                comptime if transpose_b:
                    b_scale = b_scales.load[width=width]((idx[1], Idx[0])).cast[
                        .float32
                    ]()
                else:
                    b_scale = b_scales.load[width=width]((Idx[0], idx[1])).cast[
                        .float32
                    ]()

                var scaled_val = val.cast[.float32]() * a_scale * b_scale
                return scaled_val.cast[_dtype]()

            @inline(.always)
            def scale_compute_lambda_fn_tensor[
                _dtype: DType,
                width: SIMDLength,
                *,
                alignment: Int,
            ](idx: Coord, val: SIMD[_dtype, width]) {
                var a_scales, var b_scales
            } -> SIMD[_dtype, width]:
                comptime assert (
                    idx.rank == 2
                ), "the matmul epilogue contract is rank 2"
                var a_scale = a_scales.load[width=1]((Idx[0], Idx[0])).cast[
                    .float32
                ]()
                var b_scale = b_scales.load[width=1]((Idx[0], Idx[0])).cast[
                    .float32
                ]()
                var scaled_val = val.cast[.float32]() * a_scale * b_scale
                return scaled_val.cast[_dtype]()

            comptime if input_scale_granularity == "tensor":
                matmul[
                    transpose_b=transpose_b,
                    _trace_description=_trace_string,
                ](
                    c,
                    a,
                    b,
                    scale_compute_lambda_fn_tensor,
                    Optional(ctx),
                )
            else:
                matmul[
                    transpose_b=transpose_b,
                    _trace_description=_trace_string,
                ](
                    c,
                    a,
                    b,
                    scale_compute_lambda_fn,
                    Optional(ctx),
                )

        else:
            # create a dummy TileTensor to instruct the matmul kernel to
            # output values in the correct dtype.

            @inline(.always)
            def scaled_output_fn[
                dtype: DType, width: SIMDLength, *, alignment: Int
            ](idx: Coord, val: SIMD[dtype, width]) {
                var c, var a_scales, var b_scales
            }:
                comptime assert (
                    idx.rank == 2
                ), "the matmul epilogue contract is rank 2"
                var a_scale = a_scales.load[width=1]((Idx[0], idx[0])).cast[
                    dtype
                ]()
                var b_scale: SIMD[dtype, width]

                comptime if transpose_b:
                    b_scale = b_scales.load[width=width]((idx[1], Idx[0])).cast[
                        dtype
                    ]()
                else:
                    b_scale = b_scales.load[width=width]((Idx[0], idx[1])).cast[
                        dtype
                    ]()

                var scaled_val = val * a_scale * b_scale

                c.store[alignment=alignment](idx, scaled_val.cast[c_type]())

            @inline(.always)
            def scaled_output_fn_tensor[
                dtype: DType, width: SIMDLength, *, alignment: Int
            ](idx: Coord, val: SIMD[dtype, width]) {
                var c, var a_scales, var b_scales
            }:
                comptime assert (
                    idx.rank == 2
                ), "the matmul epilogue contract is rank 2"
                var a_scale = a_scales.load[width=1]((Idx[0], Idx[0])).cast[
                    dtype
                ]()
                var b_scale = b_scales.load[width=1]((Idx[0], Idx[0])).cast[
                    dtype
                ]()
                var scaled_val = val * a_scale * b_scale

                c.store[alignment=alignment](idx, scaled_val.cast[c_type]())

            # Allocate an fp32 scratch buffer for the matmul accumulator;
            # the epilogue lambda reads from it, applies scaling, and
            # writes the quantized result into the real fp8 `c`.
            # Preserve the compile-time-static N dimension from b so the
            # SM90 dispatch sees c.static_shape[1] > -1.
            comptime b_N = b.static_shape[b_row_axis]
            comptime if b_N > -1:
                var scratch_buffer = ctx.enqueue_create_buffer[.float32](
                    M * b_N
                )
                var c_scratch = TileTensor(
                    scratch_buffer.unsafe_ptr(),
                    row_major(M, Idx[b_N]),
                )

                comptime if input_scale_granularity == "tensor":
                    matmul[
                        transpose_b=transpose_b,
                        _trace_description=_trace_string,
                    ](
                        c_scratch,
                        a,
                        b,
                        scaled_output_fn_tensor,
                        Optional(ctx),
                    )
                else:
                    matmul[
                        transpose_b=transpose_b,
                        _trace_description=_trace_string,
                    ](
                        c_scratch,
                        a,
                        b,
                        scaled_output_fn,
                        Optional(ctx),
                    )
            else:
                var N_rt = Int(b.dim[b_row_axis]())
                var scratch_buffer = ctx.enqueue_create_buffer[.float32](
                    M * N_rt
                )
                var c_scratch = TileTensor(
                    scratch_buffer.unsafe_ptr(),
                    row_major(M, N_rt),
                )

                comptime if input_scale_granularity == "tensor":
                    matmul[
                        transpose_b=transpose_b,
                        _trace_description=_trace_string,
                    ](
                        c_scratch,
                        a,
                        b,
                        scaled_output_fn_tensor,
                        Optional(ctx),
                    )
                else:
                    matmul[
                        transpose_b=transpose_b,
                        _trace_description=_trace_string,
                    ](
                        c_scratch,
                        a,
                        b,
                        scaled_output_fn,
                        Optional(ctx),
                    )

    elif (
        input_scale_granularity == "block"
        and weight_scale_granularity == "block"
    ):
        blockwise_scaled_fp8_with_epilogue[
            transpose_b=transpose_b,
            scales_granularity_mnk=(
                m_scale_granularity,
                n_scale_granularity,
                k_scale_granularity,
            ),
            pdl_level=pdl_level,
        ](c, a, b, a_scales, b_scales, ctx)

    else:
        comptime assert False, (
            "Unsupported scaling mode: input_scale_granularity="
            + input_scale_granularity
            + ", weight_scale_granularity="
            + weight_scale_granularity
        )


def naive_blockwise_scaled_fp8_matmul[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    a_scales_type: DType,
    b_scales_type: DType,
    EpilogueFnType: ElementwiseEpilogueFn = type_of(no_epilogue_fn),
    //,
    *,
    BLOCK_DIM: Int = 16,
    transpose_b: Bool = False,
    accum_type: DType = get_accum_type[c_type](),
    scales_granularity_mnk: Optional[Coord[Int, Int, Int]] = None,
    has_epilogue_fn: Bool = False,
](
    c: TileTensor[mut=True, c_type, address_space=.generic, ...],
    a: TileTensor[mut=False, a_type, address_space=.generic, ...],
    b: TileTensor[mut=False, b_type, address_space=.generic, ...],
    a_scales: TileTensor[mut=False, a_scales_type, address_space=.generic, ...],
    b_scales: TileTensor[mut=False, b_scales_type, address_space=.generic, ...],
    ctx: DeviceContext,
    epilogue_fn: EpilogueFnType = no_epilogue_fn,
) raises:
    """Dispatches the naive blockwise scaled FP8 matmul kernel on the GPU.

    Enqueues ``naive_blockwise_scaled_fp8_matmul_kernel`` with a 2D grid of
    ``BLOCK_DIM``-sized tiles covering the ``M`` x ``N`` output.

    Args:
        c: Rank-2 output accumulator tensor.
        a: Rank-2 FP8 input matrix in K-major format.
        b: Rank-2 FP8 weight matrix; K-major when ``transpose_b`` is True, otherwise N-major.
        a_scales: Rank-2 per-block scales for ``a`` in M-major format.
        b_scales: Rank-2 per-block scales for ``b``; K-major when ``transpose_b`` is True, otherwise N-major.
        ctx: Device context used to enqueue the kernel.
        epilogue_fn: With ``has_epilogue_fn``, stores each output value at
            its ``(m, n)`` instead of the kernel writing ``c``.
    """
    comptime assert a_type == b_type == .float8_e4m3fn, (
        "Only float8_e4m3fn is supported for input dtype for blockwise"
        " scaled fp8 matmul"
    )

    comptime assert (
        a_scales_type == b_scales_type
    ), "input A and B scales dtype should be same"

    comptime assert (
        accum_type == .float32
    ), "Only float32 is supported for accumulation for scaled matmul"

    var M = Int(c.dim[0]())
    var N = Int(c.dim[1]())
    var K = Int(a.dim[1]())

    var a_scales_dim0 = Int(a_scales.dim[0]())
    var b_scales_dim0 = Int(b_scales.dim[0]())
    var b_scales_dim1 = Int(b_scales.dim[1]())

    if M == 0 or N == 0 or K == 0:
        return

    # these checks are only applicable when A_SCALES_SIZE and B_SCALES_SIZE are not provided
    comptime if not scales_granularity_mnk:
        if K % a_scales_dim0 != 0:
            raise Error(
                "K must be divisible by a_scales.dim(0) if A_SCALES_SIZE is not"
                " provided"
            )

        if transpose_b and (K % b_scales_dim1 != 0 or N % b_scales_dim0 != 0):
            raise Error(
                "K must be divisible by b_scales.dim(1) and N must be divisible"
                " by b_scales.dim(0) if B_SCALES_SIZE is not provided"
            )

        if not transpose_b and (
            K % b_scales_dim0 != 0 or N % b_scales_dim1 != 0
        ):
            raise Error(
                "K must be divisible by b_scales.dim(0) and N must be divisible"
                " by b_scales.dim(1) if B_SCALES_SIZE is not provided"
            )

    logger.info("Executing Naive Blockwise Scaled FP8 GEMM")
    logger.info("Problem Shape: MNK=[", M, ", ", N, ", ", K, "]", sep="")
    logger.info(
        "A Scales Shape: [", a_scales.dim(0), ", ", a_scales.dim(1), "]", sep=""
    )
    logger.info(
        "B Scales Shape: [", b_scales.dim(0), ", ", b_scales.dim(1), "]", sep=""
    )

    comptime kernel = naive_blockwise_scaled_fp8_matmul_kernel[
        c_type,
        a_type,
        b_type,
        a_scales_type,
        b_scales_type,
        accum_type,
        a.LayoutType,
        b.LayoutType,
        c.LayoutType,
        a_scales.LayoutType,
        b_scales.LayoutType,
        BLOCK_DIM=BLOCK_DIM,
        transpose_b=transpose_b,
        scales_granularity_mnk=scales_granularity_mnk,
        EpilogueFnType=EpilogueFnType,
        has_epilogue_fn=has_epilogue_fn,
    ]

    ctx.enqueue_function[kernel](
        c,
        a,
        b,
        a_scales,
        b_scales,
        execution_config=GridBlockLaunchConfig(
            grid_dim=(ceildiv(M, BLOCK_DIM), ceildiv(N, BLOCK_DIM), 1),
            block_dim=(BLOCK_DIM, BLOCK_DIM, 1),
        ),
        host_args=(epilogue_fn,),
    )


@__name(
    t"naive_blockwise_scaled_fp8_matmul_{c_type}_{a_type}_{b_type}_bd{BLOCK_DIM}{'_tb' if transpose_b else ''}{'_ep' if has_epilogue_fn else ''}",
)
def naive_blockwise_scaled_fp8_matmul_kernel[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    a_scales_type: DType,
    b_scales_type: DType,
    accum_type: DType,
    a_layout: TensorLayout,
    b_layout: TensorLayout,
    c_layout: TensorLayout,
    a_scale_layout: TensorLayout,
    b_scale_layout: TensorLayout,
    BLOCK_DIM: Int,
    transpose_b: Bool = False,
    scales_granularity_mnk: Optional[Coord[Int, Int, Int]] = None,
    *,
    EpilogueFnType: ElementwiseEpilogueFn,
    has_epilogue_fn: Bool,
](
    c: TileTensor[mut=True, c_type, c_layout, MutAnyOrigin],
    a: TileTensor[a_type, a_layout, ImmAnyOrigin],
    b: TileTensor[b_type, b_layout, ImmAnyOrigin],
    a_scales: TileTensor[a_scales_type, a_scale_layout, ImmAnyOrigin],
    b_scales: TileTensor[b_scales_type, b_scale_layout, ImmAnyOrigin],
    epilogue_fn: EpilogueFnType,
):
    """Computes one output element per thread for the naive blockwise scaled FP8 matmul GPU kernel.

    Each thread accumulates the scaled dot product for a single ``(row, col)``
    output element by looping over the K dimension, loading the corresponding
    ``a`` and ``b`` values and their per-block scale factors, and applying the
    optional elementwise epilogue before storing the result.

    Supports two scaling modes: inferred per-group scale sizes from the input
    and scale tensor shapes (when ``scales_granularity_mnk`` is ``None``), or
    explicit ``(M, N, K)`` scale granularities provided via
    ``scales_granularity_mnk``.

    Args:
        c: Rank-2 output accumulator tensor.
        a: Rank-2 FP8 input matrix in K-major format.
        b: Rank-2 FP8 weight matrix; K-major when ``transpose_b`` is True, otherwise N-major.
        a_scales: Rank-2 per-block scales for ``a`` in M-major format.
        b_scales: Rank-2 per-block scales for ``b``; K-major when ``transpose_b`` is True, otherwise N-major.
        epilogue_fn: With ``has_epilogue_fn``, stores the output element
            instead of the kernel writing ``c``.
    """
    # Note: This is a naive kernel that supports a generalized blockwise scaled
    # fp8 matmul.
    # Currently, it supports two modes:
    # 1. [1 x SCALE_SIZE_K] x [SCALE_SIZE_K x SCALE_SIZE_N] blockwise scaling if
    #    scales_granularity_mnk is not provided. In this mode, the kernel will infer
    #    the scale sizes from the input and scale tensor shapes. The input shapes
    #    must be divisible by the scale sizes otherwise it will raise an error.
    # 2. [SCALE_SIZE_M x SCALE_SIZE_K] x [SCALE_SIZE_K x SCALE_SIZE_N] blockwise scaling if
    #    scales_granularity_mnk is provided. In this mode, the kernel will use the
    #    provided scale sizes to compute the scaled matmul.
    #
    # Assumptions:
    # 1. a should be always in K-major format
    # 2. b should be in K-major format if transpose_b is True otherwise it is in N-major format
    # 3. a_scales should be always in M-major format
    # 4. b_scales should be in K-major format if transpose_b is True otherwise it is in N-major format

    comptime assert (
        accum_type == .float32
    ), "Only float32 is supported for accumulation for scaled matmul"

    comptime assert c.rank == 2
    comptime assert a.rank == 2
    comptime assert b.rank == 2
    comptime assert a_scales.rank == 2
    comptime assert b_scales.rank == 2

    var M = Int(c.dim[0]())
    var N = Int(c.dim[1]())
    var K = Int(a.dim[1]())

    var x = global_idx.x
    var y = global_idx.y

    if x >= M or y >= N:
        return

    var MAT_A_ROWS_SCALE_SIZE: Int
    var MAT_A_COLS_SCALE_SIZE: Int
    var MAT_B_ROWS_SCALE_SIZE: Int
    var MAT_B_COLS_SCALE_SIZE: Int

    comptime if case .some(scales_granularity) = scales_granularity_mnk:
        MAT_A_ROWS_SCALE_SIZE = scales_granularity[2]
        MAT_A_COLS_SCALE_SIZE = scales_granularity[0]
        MAT_B_ROWS_SCALE_SIZE = scales_granularity[
            1
        ] if transpose_b else scales_granularity[2]
        MAT_B_COLS_SCALE_SIZE = scales_granularity[
            2
        ] if transpose_b else scales_granularity[1]

    else:
        var a_scale_0 = Int(a_scales.dim[0]())
        # var a_scale_1 = Int(a_scales.dim[1]())
        var b_scale_0 = Int(b_scales.dim[0]())
        var b_scale_1 = Int(b_scales.dim[1]())
        MAT_A_ROWS_SCALE_SIZE = K // a_scale_0
        # MAT_A_COLS_SCALE_SIZE = M // a_scale_1
        MAT_A_COLS_SCALE_SIZE = 1
        MAT_B_ROWS_SCALE_SIZE = (
            N // b_scale_0 if transpose_b else K // b_scale_0
        )
        MAT_B_COLS_SCALE_SIZE = (
            K // b_scale_1 if transpose_b else N // b_scale_1
        )

    var accum = Scalar[accum_type](0)
    for k in range(K):
        var a_val = rebind[Scalar[a_type]](a.load(Coord(x, k))).cast[
            accum_type
        ]()
        var a_scale_factor = rebind[Scalar[a_scales_type]](
            a_scales.load(
                Coord(
                    k // MAT_A_ROWS_SCALE_SIZE,
                    ufloordiv(x, MAT_A_COLS_SCALE_SIZE),
                )
            )
        ).cast[accum_type]()

        var b_val: Scalar[accum_type]
        var b_scale_factor: Scalar[accum_type]

        comptime if transpose_b:
            b_val = rebind[Scalar[b_type]](b.load(Coord(y, k))).cast[
                accum_type
            ]()
            b_scale_factor = rebind[Scalar[b_scales_type]](
                b_scales.load(
                    Coord(
                        ufloordiv(y, MAT_B_ROWS_SCALE_SIZE),
                        k // MAT_B_COLS_SCALE_SIZE,
                    )
                )
            ).cast[accum_type]()
        else:
            b_val = rebind[Scalar[b_type]](b.load(Coord(k, y))).cast[
                accum_type
            ]()
            b_scale_factor = rebind[Scalar[b_scales_type]](
                b_scales.load(
                    Coord(
                        k // MAT_B_ROWS_SCALE_SIZE,
                        ufloordiv(y, MAT_B_COLS_SCALE_SIZE),
                    )
                )
            ).cast[accum_type]()

        accum += a_val * b_val * a_scale_factor * b_scale_factor

    comptime if has_epilogue_fn:
        epilogue_fn[c_type, 1, alignment=1]((x, y), accum.cast[c_type]())
    else:
        c.store(Coord(x, y), accum.cast[c_type]())


def naive_blockwise_scaled_fp8_grouped_matmul[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    a_scales_type: DType,
    b_scales_type: DType,
    a_offsets_type: DType,
    expert_ids_type: DType,
    c_layout: TensorLayout,
    a_layout: TensorLayout,
    b_layout: TensorLayout,
    a_scale_layout: TensorLayout,
    b_scale_layout: TensorLayout,
    a_offsets_layout: TensorLayout,
    expert_ids_layout: TensorLayout,
    //,
    BLOCK_DIM_N: Int = 32,
    BLOCK_DIM_M: Int = 16,
    transpose_b: Bool = True,
    scales_granularity_mnk: Optional[Coord[Int, Int, Int]] = None,
](
    c: TileTensor[mut=True, c_type, c_layout, ...],
    a: TileTensor[mut=False, a_type, a_layout, ...],
    b: TileTensor[mut=False, b_type, b_layout, ...],
    a_scales: TileTensor[mut=False, a_scales_type, a_scale_layout, ...],
    b_scales: TileTensor[mut=False, b_scales_type, b_scale_layout, ...],
    a_offsets: TileTensor[mut=False, a_offsets_type, a_offsets_layout, ...],
    expert_ids: TileTensor[mut=False, expert_ids_type, expert_ids_layout, ...],
    max_num_tokens_per_expert: Int,
    num_active_experts: Int,
    ctx: DeviceContext,
) raises:
    """Dispatches the naive blockwise scaled FP8 grouped matmul kernel on the GPU.

    Enqueues ``naive_blockwise_scaled_fp8_grouped_matmul_kernel`` with one
    expert per grid-Z slice, tiling the per-expert ``M_local`` x ``N`` output
    with ``BLOCK_DIM_M`` x ``BLOCK_DIM_N`` thread blocks.

    Args:
        c: Rank-2 output accumulator tensor holding all expert outputs.
        a: Rank-2 FP8 input matrix in K-major format.
        b: Rank-3 FP8 weight tensor indexed by expert, in K-major format.
        a_scales: Per-block scales for ``a`` in M-major format.
        b_scales: Per-block scales for ``b`` indexed by expert.
        a_offsets: Prefix-sum offsets delimiting each expert's rows in ``a``.
        expert_ids: Expert id (or ``-1`` to skip) for each grid-Z slice.
        max_num_tokens_per_expert: Maximum row count assigned to any single expert.
        num_active_experts: Number of active experts to dispatch.
        ctx: Device context used to enqueue the kernel.
    """
    comptime accum_type = get_accum_type[a_type]()

    comptime assert (
        transpose_b
    ), "Only support transposed B in grouped fp8 matmul."
    comptime assert a_type == b_type == .float8_e4m3fn, (
        "Only float8_e4m3fn is supported for inputs in grouped blockwise"
        " scaled fp8 matmul"
    )
    comptime assert (
        accum_type == .float32
    ), "Only float32 is supported for accumulation for scaled matmul"

    comptime assert a_offsets_type == .uint32, (
        "Only uint32 is supported for a_offsets in grouped blockwise scaled"
        " fp8 matmul"
    )
    comptime assert expert_ids_type == .int32, (
        "Only int32 is supported for expert_ids in grouped blockwise scaled"
        " fp8 matmul"
    )

    if max_num_tokens_per_expert == 0:
        return

    logger.info("Executing Naive Grouped Blockwise Scaled FP8 GEMM")

    comptime kernel = naive_blockwise_scaled_fp8_grouped_matmul_kernel[
        c_layout,
        a_layout,
        b_layout,
        a_scale_layout,
        b_scale_layout,
        a_offsets_layout,
        expert_ids_layout,
        c_type,
        a_type,
        b_type,
        a_scales_type,
        b_scales_type,
        a_offsets_type,
        expert_ids_type,
        accum_type,
        transpose_b,
        scales_granularity_mnk,
    ]

    ctx.enqueue_function[kernel](
        c,
        a,
        b,
        a_offsets,
        expert_ids,
        a_scales,
        b_scales,
        execution_config=GridBlockLaunchConfig(
            grid_dim=(
                ceildiv(Int(c.dim(1)), BLOCK_DIM_N),
                ceildiv(max_num_tokens_per_expert, BLOCK_DIM_M),
                num_active_experts,
            ),
            block_dim=(BLOCK_DIM_N, BLOCK_DIM_M, 1),
        ),
    )


@__name(
    t"naive_blockwise_scaled_fp8_grouped_matmul_{c_type}_{a_type}_{b_type}{'_ntb' if not transpose_b else ''}",
)
def naive_blockwise_scaled_fp8_grouped_matmul_kernel[
    c_layout: TensorLayout,
    a_layout: TensorLayout,
    b_layout: TensorLayout,
    a_scale_layout: TensorLayout,
    b_scale_layout: TensorLayout,
    a_offsets_layout: TensorLayout,
    expert_ids_layout: TensorLayout,
    c_type: DType,
    a_type: DType,
    b_type: DType,
    a_scales_type: DType,
    b_scales_type: DType,
    a_offsets_type: DType,
    expert_ids_type: DType,
    accum_type: DType,
    transpose_b: Bool = True,
    scales_granularity_mnk: Optional[Coord[Int, Int, Int]] = None,
](
    c: TileTensor[c_type, c_layout, MutAnyOrigin],
    a: TileTensor[a_type, a_layout, ImmAnyOrigin],
    b: TileTensor[b_type, b_layout, ImmAnyOrigin],
    a_offsets: TileTensor[a_offsets_type, a_offsets_layout, ImmAnyOrigin],
    expert_ids: TileTensor[expert_ids_type, expert_ids_layout, ImmAnyOrigin],
    a_scales: TileTensor[a_scales_type, a_scale_layout, ImmAnyOrigin],
    b_scales: TileTensor[b_scales_type, b_scale_layout, ImmAnyOrigin],
):
    """Computes one output element per thread for the naive blockwise scaled FP8 grouped matmul GPU kernel.

    Each thread handles a single ``(m_local, n)`` output element within one
    expert's tile, determined by ``block_idx.z`` and the ``a_offsets`` prefix
    sum. The thread loops over the K dimension, loading the expert's ``a`` row
    and ``b`` slice along with their per-block scale factors, accumulates the
    scaled product, and applies the optional elementwise epilogue before
    storing the result.

    Args:
        c: Rank-2 output accumulator tensor holding all expert outputs.
        a: Rank-2 FP8 input matrix in K-major format.
        b: Rank-3 FP8 weight tensor indexed by expert, in K-major format.
        a_offsets: Prefix-sum offsets delimiting each expert's rows in ``a``.
        expert_ids: Expert id (or ``-1`` to skip) for each grid-Z slice.
        a_scales: Per-block scales for ``a`` in M-major format.
        b_scales: Per-block scales for ``b`` indexed by expert.
    """
    comptime assert (
        accum_type == .float32
    ), "Only float32 is supported for accumulation for scaled matmul"

    comptime assert c.flat_rank == 2
    comptime assert a.flat_rank == 2
    comptime assert b.flat_rank == 3
    comptime assert a_offsets.flat_rank == 1
    comptime assert expert_ids.flat_rank == 1
    comptime assert a_scales.flat_rank == 2
    comptime assert b_scales.flat_rank == 3

    var N = Int(b.dim[1]())
    var K = Int(b.dim[2]())

    # Indices in current expert's matmul tile
    var n = global_idx.x
    var m_local = global_idx.y

    var expert_idx = block_idx.z

    # Determine rows for this expert
    var M_local: Int = Int(a_offsets[expert_idx + 1] - a_offsets[expert_idx])
    if n >= N or m_local >= M_local:
        return

    var MAT_A_ROWS_SCALE_SIZE: Int
    var MAT_A_COLS_SCALE_SIZE: Int
    var MAT_B_ROWS_SCALE_SIZE: Int
    var MAT_B_COLS_SCALE_SIZE: Int

    comptime if case .some(scales_granularity) = scales_granularity_mnk:
        MAT_A_ROWS_SCALE_SIZE = scales_granularity[2]
        MAT_A_COLS_SCALE_SIZE = scales_granularity[0]
        MAT_B_ROWS_SCALE_SIZE = scales_granularity[1]
        MAT_B_COLS_SCALE_SIZE = scales_granularity[2]

    else:
        var a_s0 = Int(a_scales.dim(0))
        var a_s1 = Int(a_scales.dim(1))
        var b_s0 = Int(b_scales.dim(1))
        var b_s1 = Int(b_scales.dim(2))
        MAT_A_ROWS_SCALE_SIZE = K // a_s0
        MAT_A_COLS_SCALE_SIZE = Int(c.dim(0)) // a_s1
        MAT_B_ROWS_SCALE_SIZE = N // b_s0
        MAT_B_COLS_SCALE_SIZE = K // b_s1

    var a_start_row = Int(a_offsets[expert_idx])
    var expert = Int(expert_ids[expert_idx])
    var skip = expert == -1
    var accum = Scalar[accum_type](0)

    var a_rows = a.reshape(row_major(Int(a.dim[0]()), K))
    var b_rows = b.reshape(row_major(Int(b.dim[0]()), N, K))
    var c_rows = c.reshape(row_major(Int(c.dim[0]()), N))

    if not skip:
        var m_global = a_start_row + m_local
        for k in range(K):
            var a_val = a_rows[m_global, k].cast[accum_type]()
            var a_scale = rebind[Scalar[a_scales_type]](
                a_scales[
                    k // MAT_A_ROWS_SCALE_SIZE,
                    m_global // MAT_A_COLS_SCALE_SIZE,
                ]
            ).cast[accum_type]()
            var b_val = b_rows[expert, n, k].cast[accum_type]()
            var b_scale = rebind[Scalar[b_scales_type]](
                b_scales[
                    expert,
                    n // MAT_B_ROWS_SCALE_SIZE,
                    k // MAT_B_COLS_SCALE_SIZE,
                ]
            ).cast[accum_type]()
            accum += a_val * b_val * a_scale * b_scale

    c_rows[a_start_row + m_local, n] = accum.cast[c_type]()


########################################################
# FP8 E4M3FN to E4M3FNUZ Conversion for AMD GPUs
########################################################


@inline(.always)
def convert_e4m3fn_to_e4m3fnuz(
    input_buffer: TileTensor[mut=False, .float8_e4m3fn, ...],
    output_buffer: TileTensor[mut=True, .float8_e4m3fnuz, ...],
    context: DeviceContext,
) raises:
    """Convert E4M3FN weights to E4M3FNUZ format for AMD GPU compatibility.

    This conversion handles the key differences between E4M3FN and E4M3FNUZ:
    1. The bit pattern 10000000 (-128) represents zero in E4M3FN but NaN in E4M3FNUZ

    Args:
        input_buffer: Input tensor in E4M3FN format.
        output_buffer: Output tensor to store E4M3FNUZ format.
        context: Device context for kernel execution.
    """
    comptime assert input_buffer.rank == 2, "expected rank-2 input"
    comptime assert output_buffer.rank == 2, "expected rank-2 output"
    debug_assert(
        Int(input_buffer.dim[0]()) == Int(output_buffer.dim[0]())
        and Int(input_buffer.dim[1]()) == Int(output_buffer.dim[1]()),
        "Input and output shapes must match",
    )

    @inline(.always)
    def convert_kernel[width: Int, alignment: Int = 1](idx: Coord) {var}:
        comptime assert idx.rank == 2, "rank should be equal to 2"

        var input_vec_e4m3fn = input_buffer.load[width](idx)
        var input_vec_int8 = bitcast[.int8](input_vec_e4m3fn)

        comptime ROCM_FP8_NAN_AS_INT = -128

        input_vec_int8 = input_vec_int8.eq(ROCM_FP8_NAN_AS_INT).select(
            Int8(0), input_vec_int8
        )
        var output_vec = bitcast[.float8_e4m3fnuz](input_vec_int8)
        output_buffer.store(idx, output_vec)

    comptime target_simd_width = simd_width_of[
        DType.float8_e4m3fn, target=context.target
    ]()

    _elementwise_impl_gpu[
        simd_width=target_simd_width,
        trace_description="fp8_e4m3fn_to_e4m3fnuz_convert",
    ](
        convert_kernel,
        shape=(
            Int(input_buffer.dim[0]()),
            Int(input_buffer.dim[1]()),
        ),
        ctx=context,
    )


########################################################
# SM100 Blockwise Scaled FP8 + FP32 with normal epilogue kernel dispatch
########################################################


def _amd_blockwise_tiled_ok[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    a_scales_type: DType,
    b_scales_type: DType,
    transpose_b: Bool,
    scales_granularity_mnk: Coord[Int, Int, Int],
    device_info: GPUInfo,
    a_static_k: Int,
    c_static_n: Int,
]() -> Bool:
    """Gate for the AMD gfx950 tiled blockwise-FP8 dense matmul.

    Extracted so a test can `assert_true` the gate directly instead of only
    exercising `via_dispatch=True`, which passes even if this predicate
    silently regresses to False (falls back to the naive kernel with
    identical numerics). `a_static_k` / `c_static_n` are the caller's
    `type_of(a).static_shape[1]` / `type_of(c).static_shape[1]` (K of A, N
    of C); pass -1 for a dynamic (non-comptime-known) dimension.
    """
    return comptime (
        device_info == MI355X.gpu_info()
        and transpose_b
        and a_type == .float8_e4m3fn
        and b_type == .float8_e4m3fn
        and a_scales_type == .float32
        and b_scales_type == .float32
        and (c_type == .bfloat16 or c_type == .float32)
        and scales_granularity_mnk[0] == 1
        and scales_granularity_mnk[1] == 128
        and scales_granularity_mnk[2] == 128
        and a_static_k > 0
        and c_static_n > 0
        # K need not be a multiple of 128: the tiled kernel zero-masks the
        # partial final K-slab and indexes the per-128-block scale by real
        # `kb`.
    )


def _one_wave_mma_n(static_n: Int, max_mma_n: Int) -> Int:
    """Picks `MMA_N` for the one-CTA-per-tile `M <= 64` config.

    Returns the narrowest of 64, 128, 192 and 256 (at most `max_mma_n`) for
    which one CTA per `MMA_N` columns fits in one wave of B200 SMs, since a
    second, mostly empty wave costs a full wave of latency. When none fits it
    returns the widest candidate, `min(256, max_mma_n)`.

    Args:
        static_n: Compile-time N of the output.
        max_mma_n: Widest allowed `MMA_N`; the caller passes twice the B-scale
            block width, so 128 for 64-wide scales and 256 for 128-wide ones.

    Returns:
        The `MMA_N` to use.
    """
    var mma_n = 64
    while (
        mma_n < min(256, max_mma_n)
        and ceildiv(static_n, mma_n) > B200.gpu_info().sm_count
    ):
        mma_n += 64
    return min(mma_n, max_mma_n)


def _pair_fits_wave(static_n: Int) -> Bool:
    """Whether the 128-wide 2-CTA pair config of `64 < M <= 128` fits one wave.

    The pair launches `2 * ceildiv(static_n, 128)` CTAs, so it fits while that
    is at most the SM count. An unknown N (`static_n <= 0`) keeps the pair.

    Args:
        static_n: Compile-time N of the output, or a non-positive value if it
            is dynamic.

    Returns:
        True to use the 2-CTA pair, False for one CTA per tile.
    """
    return (
        static_n <= 0 or ceildiv(static_n, 128) <= B200.gpu_info().sm_count // 2
    )


def _swap_ab_serves(
    m: Int, static_n: Int, swap_bm: Int, token_tile: Int = 16
) -> Bool:
    """Whether `m` token rows run on the swap-AB tile of `token_tile` tokens.

    The grid replicates over token tiles, so up to 64 rows stay on the tile
    while all `ceildiv(static_n, swap_bm) * ceildiv(m, token_tile)` CTAs fit
    in one wave of B200 SMs. A second wave costs a full wave of latency, which
    loses to the one-CTA-per-tile config.

    Args:
        m: Runtime number of token rows.
        static_n: Compile-time N of the output.
        swap_bm: Weight rows per swap-AB CTA.
        token_tile: Token rows per CTA, the tile's UMMA N.

    Returns:
        True to use the swap-AB tile, False for the next config.
    """
    return m <= token_tile or (
        m <= 64
        and ceildiv(static_n, swap_bm) * ceildiv(m, token_tile)
        <= B200.gpu_info().sm_count
    )


def blockwise_scaled_fp8_with_epilogue[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    a_scales_type: DType,
    b_scales_type: DType,
    EpilogueFnType: ElementwiseEpilogueFn = type_of(no_epilogue_fn),
    //,
    *,
    scales_granularity_mnk: Coord[Int, Int, Int],
    transpose_b: Bool = False,
    has_epilogue_fn: Bool = False,
    pdl_level: PDLLevel = PDLLevel.ON,
](
    c: TileTensor[mut=True, c_type, address_space=.generic, ...],
    a: TileTensor[mut=False, a_type, address_space=.generic, ...],
    b: TileTensor[mut=False, b_type, address_space=.generic, ...],
    a_scales: TileTensor[mut=False, a_scales_type, address_space=.generic, ...],
    b_scales: TileTensor[mut=False, b_scales_type, address_space=.generic, ...],
    ctx: DeviceContext,
    epilogue_fn: EpilogueFnType = no_epilogue_fn,
) raises:
    """Our sm100 blockwise scaled fp8 matmul kernel still does not support fusion of elementwise
    operations. This is a temporary implementation that uses our sm100 blockwise scaled fp8 matmul
    kernel and dispatch a separate epilogue kernel to apply the elementwise
    operations. For non B200 GPUs, we use the naive blockwise scaled fp8 matmul which support normal epilogue natively.
    Callers must allocate `c`; with `has_epilogue_fn` the matmul result is
    written into `c` and then read back by `epilogue_fn`.

    `pdl_level` applies to the SM100 matmul and epilogue launches. It defaults
    to `ON`: they wait for their predecessor at entry and release their
    dependents at exit.
    """

    # 1D/2D blockwise scaling with (m, n, k) granularity in
    # (1, {64,128}, 128).
    comptime if (
        _is_sm10x_gpu(ctx.default_device_info)
        and transpose_b
        and c_type == .bfloat16
        and scales_granularity_mnk[0] == 1
        and scales_granularity_mnk[2] == 128
        and scales_granularity_mnk[1] in (64, 128)
    ):
        comptime N_G = scales_granularity_mnk[1]
        comptime MMA_K = 32
        # The M <= 64 MMA_N below is capped at 2 * N_G, the range this tuning
        # covered. That cap is not a correctness bound: the accumulator loads
        # every B-scale block a tile spans (`num_b_scales` in
        # `blockwise_fp8_accumulator.mojo`).
        #
        # B200 tuning (mm-sm100 campaign, CUDA-graph replays): MMA_N=128
        # beats the previous 192-wide tile at every measured shape —
        # (N=2304, K=16384, M=300): 35.6 vs 47.8 us, also 4% past cuBLASLt;
        # (N=16384, K=2048, M=4096): 182.6 vs 234.3 us with cta_group=1.
        # cta_group=1 wins where the N/BN tile grid already covers the
        # 148-SM device (wide N; M=512, N=16384: 31.3 vs 36.7 us): the
        # 2-CTA MMA pair would only halve the CTA count. Narrow N keeps
        # the 2-CTA pair (N=2304: 35.5 us at cta_group=2 vs 49.4 at 1)
        # because one CTA per tile strand fewer SMs; the crossover is
        # ceildiv(N, 128) >= num_SMs/4 (36 N-tiles at N=4608, B200).
        # Four M-regimes. The M > 128 rows are from the fp8vllm campaign's
        # full bench_matmul.yaml sweep (78 cells, CUDA-graph replays, every
        # cell bit-identical to the previous config on the campaign's
        # exact inputs — the tile choice changes no output bit):
        #
        #   M <= 64    one CTA per MMA_N columns with a 64-row MMA tile
        #              (cta_group=1, no cluster). MMA_N is the narrowest of
        #              64/128/192/256 whose N grid fits in one wave of
        #              SMs, so N <= 9472 uses 64 and N <= 18944 uses 128.
        #              (M=64, N=7168, K=16384) 30.8 us vs 54.3 for the
        #              256-wide 2-CTA pair this replaced, (N=5120,
        #              K=12288) 23.4 vs 45.9, (N=2048, K=6144) 13.7 vs 16.2.
        #   M <= 128   a 128-row tile: the 2-CTA pair at MMA_N=128 while
        #              its 2 * ceildiv(N, 128) CTAs fit in one wave
        #              (N <= 9472), else one CTA per tile (cta_group=1, no
        #              cluster). (M=128, N=7168, K=16384) 38.5 us vs 55.0,
        #              (N=36864, K=7168) 58.7 vs 66.3.
        #   M <= 512   the previous N-width rule is optimal: cta_group=1
        #              for wide N (ceildiv(N,128) >= sm_count/4),
        #              cta_group=2 for narrow N (N=2304: 35 us vs 49).
        #   M > 512    one CTA per tile wins even at narrow N once the
        #              grid is tall: (M=2048, N=2304, K=16384) 98 us vs
        #              130 at cta_group=2, (M=8192) 385 vs 516; tiny-N
        #              shapes (ceildiv(N,128) < 8) keep the pair.
        #
        # The M <= 128 rows were re-swept on B200 for 128-wide scales (FP8
        # quantize -> GEMM chains in a CUDA graph, B L2-cold, M = 1..128,
        # ~40 DeepSeek-V3, Qwen3 and GLM linear shapes), again with
        # bit-identical outputs. Without a static N the grid size is unknown
        # and both M <= 128 branches keep the 128-wide pair.
        comptime static_N = c.static_shape[1]
        comptime n_tiles = ceildiv(static_N, 128) if static_N > 0 else 0
        comptime wide_N = n_tiles >= B200.gpu_info().sm_count // 4
        comptime cluster_shape = (2, 1, 1)
        comptime pair_fits_wave = _pair_fits_wave(static_N)
        # 64 < M <= 128 (runtime branch below).
        comptime small_m_config = MatmulConfig[
            a_type, b_type, c_type, transpose_b
        ](
            cluster_shape=(2 if pair_fits_wave else 1, 1, 1),
            mma_shape=(128, 128, MMA_K),
            cta_group=2 if pair_fits_wave else 1,
            gemm_kind=GEMMKind.BLOCK_SCALED_1D2D_FP8,
        )
        # M <= 64 (runtime branch below).
        comptime tiny_mma_n = _one_wave_mma_n(static_N, 2 * N_G)
        comptime tiny_m_config = MatmulConfig[
            a_type, b_type, c_type, transpose_b
        ](
            cluster_shape=(1, 1, 1),
            mma_shape=(64, tiny_mma_n, MMA_K),
            cta_group=1,
            # One wave of tiles needs no cluster launch control.
            num_clc_pipeline_stages=0 if ceildiv(static_N, tiny_mma_n)
            <= B200.gpu_info().sm_count else 2,
            gemm_kind=GEMMKind.BLOCK_SCALED_1D2D_FP8,
        ) if static_N > 0 else small_m_config
        # 128 < M <= 512: the previous N-width rule.
        comptime mid_m_config = MatmulConfig[
            a_type, b_type, c_type, transpose_b
        ](
            cluster_shape=cluster_shape,
            mma_shape=(128, 128, MMA_K),
            cta_group=1 if wide_N else 2,
            gemm_kind=GEMMKind.BLOCK_SCALED_1D2D_FP8,
        )
        # M > 512: one CTA per tile for every N grid with >= 8 tiles.
        comptime big_m_config = MatmulConfig[
            a_type, b_type, c_type, transpose_b
        ](
            cluster_shape=cluster_shape,
            mma_shape=(128, 128, MMA_K),
            cta_group=1 if n_tiles >= 8 else 2,
            gemm_kind=GEMMKind.BLOCK_SCALED_1D2D_FP8,
        )
        comptime tiny_m_max = 64
        comptime small_m_max = 128
        comptime mid_m_max = 512

        # M <= 16, and up to 64 while the token-tile grid fits one wave of SMs
        # (`_swap_ab_serves`): swap AB so the weight fills UMMA M=64 and the
        # activation rows sit on UMMA N=16 (the 64-row activation tile was
        # mostly TMA zero fill and 4x the MMA work). Its K chain is half as
        # long per K tile as the 64-row tile's: one pipeline stage carries 4
        # K tiles and the B scales are prefetched, where the 64-row tile pays
        # a stage and a dependent B-scale load per K tile. The MMA and
        # epilogue warps each pay a fixed mbarrier/commit handshake per
        # pipeline stage, so a stage carries 4 (or 2) K tiles when that
        # divides K/128. K order per
        # output is unchanged. Only for 128-wide scales (one scale block per
        # weight tile) and a static N (one-wave grid known at compile time).
        comptime static_K = type_of(b).static_shape[1]
        comptime swap_k_group = 4 if static_K > 0 and static_K % (
            4 * 128
        ) == 0 else (2 if static_K > 0 and static_K % (2 * 128) == 0 else 1)
        comptime swap_m_max = 16
        comptime use_swap_ab = N_G == 128 and static_N > 0
        # 128 weight rows per CTA when 64-row tiles would take a second wave.
        comptime swap_bm = 128 if static_N > 64 * B200.gpu_info().sm_count else 64
        comptime swap_config = MatmulConfig[
            a_type, b_type, c_type, transpose_b
        ](
            cluster_shape=(1, 1, 1),
            mma_shape=(swap_bm, swap_m_max, MMA_K),
            cta_group=1,
            k_group_size=swap_k_group,
            num_clc_pipeline_stages=0 if ceildiv(static_N, swap_bm)
            <= B200.gpu_info().sm_count else 2,
            gemm_kind=GEMMKind.BLOCK_SCALED_1D2D_FP8,
        ) if use_swap_ab else tiny_m_config
        # Rows the 16-token tile cannot serve in one wave (`_swap_ab_serves`)
        # take a 32-token tile: half the token tiles, so half the CTAs, while
        # the epilogue's per-K-tile chain stays short (a 64-token tile has a
        # longer one and measures slower). Only for a 64-row weight tile.
        comptime swap_wide_n = 32
        comptime use_wide_swap = use_swap_ab and swap_bm == 64
        comptime swap_wide_config = MatmulConfig[
            a_type, b_type, c_type, transpose_b
        ](
            cluster_shape=(1, 1, 1),
            mma_shape=(swap_bm, swap_wide_n, MMA_K),
            cta_group=1,
            k_group_size=swap_k_group,
            num_clc_pipeline_stages=0,
            gemm_kind=GEMMKind.BLOCK_SCALED_1D2D_FP8,
        ) if use_wide_swap else tiny_m_config

        comptime if has_epilogue_fn:
            comptime simd_size = 32 // size_of[c_type]()
            var m = Int(c.dim[0]())
            var n = Int(c.dim[1]())

            def value_epilogue_wrapper[
                simd_width: Int, alignment: Int = 1
            ](idx: Coord) {var c, var epilogue_fn}:
                var c_val = c.load[simd_width](idx)
                epilogue_fn[c_type, simd_width, alignment=alignment](idx, c_val)

            if use_swap_ab and _swap_ab_serves(m, static_N, swap_bm):
                blockwise_fp8_matmul[
                    transpose_b=transpose_b,
                    a_scales_type=a_scales_type,
                    b_scales_type=b_scales_type,
                    config=swap_config,
                    n_scale_granularity=scales_granularity_mnk[1],
                    pdl_level=pdl_level,
                    # Folds to the tiny-M kernel when the swap gate is off, so
                    # no swap-AB instantiation exists for 64-wide scales.
                    swap_ab=use_swap_ab,
                ](c, a, b, a_scales, b_scales, ctx)
            elif use_wide_swap and _swap_ab_serves(
                m, static_N, swap_bm, swap_wide_n
            ):
                blockwise_fp8_matmul[
                    transpose_b=transpose_b,
                    a_scales_type=a_scales_type,
                    b_scales_type=b_scales_type,
                    config=swap_wide_config,
                    n_scale_granularity=scales_granularity_mnk[1],
                    pdl_level=pdl_level,
                    # Folds to the tiny-M kernel when this tile is off.
                    swap_ab=use_wide_swap,
                ](c, a, b, a_scales, b_scales, ctx)
            elif m <= tiny_m_max:
                blockwise_fp8_matmul[
                    transpose_b=transpose_b,
                    a_scales_type=a_scales_type,
                    b_scales_type=b_scales_type,
                    config=tiny_m_config,
                    n_scale_granularity=scales_granularity_mnk[1],
                    pdl_level=pdl_level,
                ](c, a, b, a_scales, b_scales, ctx)
            elif m <= small_m_max:
                blockwise_fp8_matmul[
                    transpose_b=transpose_b,
                    a_scales_type=a_scales_type,
                    b_scales_type=b_scales_type,
                    config=small_m_config,
                    n_scale_granularity=scales_granularity_mnk[1],
                    pdl_level=pdl_level,
                ](c, a, b, a_scales, b_scales, ctx)
            elif m <= mid_m_max:
                blockwise_fp8_matmul[
                    transpose_b=transpose_b,
                    a_scales_type=a_scales_type,
                    b_scales_type=b_scales_type,
                    config=mid_m_config,
                    n_scale_granularity=scales_granularity_mnk[1],
                    pdl_level=pdl_level,
                ](c, a, b, a_scales, b_scales, ctx)
            else:
                blockwise_fp8_matmul[
                    transpose_b=transpose_b,
                    a_scales_type=a_scales_type,
                    b_scales_type=b_scales_type,
                    config=big_m_config,
                    n_scale_granularity=scales_granularity_mnk[1],
                    pdl_level=pdl_level,
                ](c, a, b, a_scales, b_scales, ctx)
            elementwise[
                simd_size,
                _trace_description="elementwise_blockwise_scaled_fp8_epilogue",
            ](value_epilogue_wrapper, Coord(m, n), ctx)
        else:
            var m_runtime = Int(c.dim[0]())
            if use_swap_ab and _swap_ab_serves(m_runtime, static_N, swap_bm):
                blockwise_fp8_matmul[
                    transpose_b=transpose_b,
                    a_scales_type=a_scales_type,
                    b_scales_type=b_scales_type,
                    config=swap_config,
                    n_scale_granularity=scales_granularity_mnk[1],
                    pdl_level=pdl_level,
                    # Folds to the tiny-M kernel when the swap gate is off, so
                    # no swap-AB instantiation exists for 64-wide scales.
                    swap_ab=use_swap_ab,
                ](c, a, b, a_scales, b_scales, ctx)
            elif use_wide_swap and _swap_ab_serves(
                m_runtime, static_N, swap_bm, swap_wide_n
            ):
                blockwise_fp8_matmul[
                    transpose_b=transpose_b,
                    a_scales_type=a_scales_type,
                    b_scales_type=b_scales_type,
                    config=swap_wide_config,
                    n_scale_granularity=scales_granularity_mnk[1],
                    pdl_level=pdl_level,
                    # Folds to the tiny-M kernel when this tile is off.
                    swap_ab=use_wide_swap,
                ](c, a, b, a_scales, b_scales, ctx)
            elif m_runtime <= tiny_m_max:
                blockwise_fp8_matmul[
                    transpose_b=transpose_b,
                    a_scales_type=a_scales_type,
                    b_scales_type=b_scales_type,
                    config=tiny_m_config,
                    n_scale_granularity=scales_granularity_mnk[1],
                    pdl_level=pdl_level,
                ](c, a, b, a_scales, b_scales, ctx)
            elif m_runtime <= small_m_max:
                blockwise_fp8_matmul[
                    transpose_b=transpose_b,
                    a_scales_type=a_scales_type,
                    b_scales_type=b_scales_type,
                    config=small_m_config,
                    n_scale_granularity=scales_granularity_mnk[1],
                    pdl_level=pdl_level,
                ](c, a, b, a_scales, b_scales, ctx)
            elif m_runtime <= mid_m_max:
                blockwise_fp8_matmul[
                    transpose_b=transpose_b,
                    a_scales_type=a_scales_type,
                    b_scales_type=b_scales_type,
                    config=mid_m_config,
                    n_scale_granularity=scales_granularity_mnk[1],
                    pdl_level=pdl_level,
                ](c, a, b, a_scales, b_scales, ctx)
            else:
                blockwise_fp8_matmul[
                    transpose_b=transpose_b,
                    a_scales_type=a_scales_type,
                    b_scales_type=b_scales_type,
                    config=big_m_config,
                    n_scale_granularity=scales_granularity_mnk[1],
                    pdl_level=pdl_level,
                ](c, a, b, a_scales, b_scales, ctx)

    else:
        # NVIDIA parts without tcgen05 (sm_12x: GB10 today) get the tiled,
        # bandwidth-first blockwise-FP8 dense matmul. Structurally portable to
        # sm_80/sm_90; the gate keeps those on the naive kernel until measured.
        comptime nvidia_blockwise_tiled_ok = _nvidia_blockwise_tiled_ok[
            c_type=c_type,
            a_type=a_type,
            b_type=b_type,
            a_scales_type=a_scales_type,
            b_scales_type=b_scales_type,
            transpose_b=transpose_b,
            scales_granularity_mnk=scales_granularity_mnk,
            device_info=ctx.default_device_info,
        ]()
        # AMD gfx950: tiled MFMA blockwise-FP8 dense matmul for the GLM E4M3 +
        # fp32-per-[128,128]-block case; everything else falls back to naive.
        comptime amd_blockwise_tiled_ok = not has_epilogue_fn and _amd_blockwise_tiled_ok[
            c_type=c_type,
            a_type=a_type,
            b_type=b_type,
            a_scales_type=a_scales_type,
            b_scales_type=b_scales_type,
            transpose_b=transpose_b,
            scales_granularity_mnk=scales_granularity_mnk,
            device_info=ctx.default_device_info,
            a_static_k=type_of(a).static_shape[1],
            c_static_n=type_of(c).static_shape[1],
        ]()

        comptime if nvidia_blockwise_tiled_ok:
            blockwise_scaled_fp8_matmul_nvidia[
                transpose_b=transpose_b,
                scales_granularity_mnk=scales_granularity_mnk,
                has_epilogue_fn=has_epilogue_fn,
                EpilogueFnType=EpilogueFnType,
            ](c, a, b, a_scales, b_scales, ctx, epilogue_fn)
            return
        comptime if amd_blockwise_tiled_ok:
            blockwise_scaled_fp8_matmul_amd[
                transpose_b=transpose_b,
                N_SCALE=scales_granularity_mnk[1],
                K_SCALE=scales_granularity_mnk[2],
            ](c, a, b, a_scales, b_scales, ctx)
        else:
            # The naive kernel supports the normal epilogue on non-B200 GPUs.
            naive_blockwise_scaled_fp8_matmul[
                transpose_b=transpose_b,
                scales_granularity_mnk=scales_granularity_mnk,
                has_epilogue_fn=has_epilogue_fn,
            ](
                c,
                a,
                b,
                a_scales,
                b_scales,
                ctx,
                epilogue_fn,
            )
        return
