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
"""SM100 matmul configuration types and utilities.

This module provides configuration structs for SM100 (Blackwell) GPU matmul
operations, including standard matmul and block-scaled matmul variants.

Two config types share 17 common fields (tile shapes, pipeline stages,
swizzle modes, etc.) and the same `__init__` helpers (`_compute_block_tile_shape`,
`_compute_output_tile_shape`, `_compute_swizzle_modes`, `_maximize_pipeline_stages`).
BlockScaledMatmulConfig extends this with 3 scaling-specific fields
(`scaling_kind`, `vec_sf_size`, `num_sf_k_tiles`). Each has its own heuristic
(`choose_config` / `choose_block_scaled_config`) because the valid MMA shape
ranges and alignment requirements differ between standard and scaled kernels.
"""

from std.builtin._enum import EnumLike
from std.hash.hasher import Hasher
from std.collections.set import Set
from max.gpu.host.nvidia.tma import TensorMapSwizzle
from max.gpu.host.info import B200
from std.itertools.itertools import product
from layout.tensor_core import get_mma_shape
from std.utils.numerics import get_accum_type
from std.sys import size_of
from std.math import align_down, align_up, ceildiv
from ...tile_scheduler import RasterOrder
from linalg.fp4_utils import (
    SF_MN_GROUP_SIZE,
    SF_ATOM_M,
    SF_ATOM_K,
    NVFP4_SF_VECTOR_SIZE,
    MXFP4_SF_VECTOR_SIZE,
    MXFP8_SF_VECTOR_SIZE,
    block_scaled_operands_compatible,
    block_scaled_umma_kind,
)
from max.gpu.compute.arch.mma_nvidia_sm100 import UMMAKind


@fieldwise_init("implicit")
struct GEMMKind(
    EnumLike, Equatable, Hashable, TrivialRegisterPassable, Writable
):
    """Struct for GEMM types.

    This struct defines the different types of GEMM that is supported by BlackWell Such as BMM, GEMM, GMM, etc.
    """

    var _value: Int32

    comptime GEMM = Self(0)
    """GEMM type."""

    comptime BMM = Self(1)
    """BMM type."""

    comptime GMM = Self(2)
    """GMM type."""

    comptime BLOCK_SCALED_1D2D_FP8 = Self(3)
    """BLOCK_SCALED_1D2D_FP8 type."""

    # The implicit fieldwise initializer permits raw backing values the named
    # cases do not cover; `write_to` / `__str__` keep their `unknown` catch-alls
    # for them, so the enum is not exhaustive.
    comptime _enum_is_exhaustive = False

    comptime _enum_case_names = ParameterList.Of[
        "GEMM".value,
        "BMM".value,
        "GMM".value,
        "BLOCK_SCALED_1D2D_FP8".value,
    ].values

    comptime _enum_case_types = TypeList.Splat[
        ParameterList[Self._enum_case_names].length, Tuple[]
    ].values

    @inline(.always)
    def _get_enum_discriminant(self) -> Int:
        return Int(self._value)

    @inline(.always)
    def _unsafe_get_enum_payload[
        id: Int
    ](ref self) -> ref[self] TypeList[Trait=AnyType, Self._enum_case_types]()[
        id
    ]:
        comptime assert False, "GEMMKind has no payload"

    @inline(.nodebug)
    def __int__(self) -> Int:
        """Convert GEMM kind to an integer value.

        Returns:
            The integer value representing the GEMM type.
        """
        return Int(self._value)

    @inline(.always)
    def __eq__(self, other: Self) -> Bool:
        """Check if two GEMM kinds are equal.

        Args:
            other: The other GEMM kind to compare with.

        Returns:
            True if the GEMM kinds are equal, False otherwise.
        """
        return self._value == other._value

    @inline(.always)
    def __ne__(self, other: Self) -> Bool:
        """Check if two GEMM kinds are not equal.

        Args:
            other: The other GEMM kind to compare with.

        Returns:
            True if the GEMM kinds are not equal, False otherwise.
        """
        return self._value != other._value

    @inline(.always)
    def write_to(self, mut writer: Some[Writer]):
        """Write the GEMM kind to a writer.

        Args:
            writer: The writer to write the GEMM kind to.
        """
        match self:
            case .GEMM:
                writer.write("kind::gemm")
            case .BMM:
                writer.write("kind::bmm")
            case .GMM:
                writer.write("kind::gmm")
            case .BLOCK_SCALED_1D2D_FP8:
                writer.write("kind::block_scaled_1d2d_fp8")
            case _:
                writer.write("kind::unknown")

    @inline(.always)
    def __str__(self) -> String:
        """Convert GEMM kind to a string."""
        match self:
            case .GEMM:
                return "gemm"
            case .BMM:
                return "bmm"
            case .GMM:
                return "gmm"
            case .BLOCK_SCALED_1D2D_FP8:
                return "block_scaled_1d2d_fp8"
            case _:
                return "unknown"


# ============================================================================
# Output Pipeline Configuration
# ============================================================================


@fieldwise_init
struct OutputPipelineConfig(Copyable, Equatable, TrivialRegisterPassable):
    """Configuration for the MMA-to-Epilogue output pipeline.

    Bundles the three parameters that jointly define TMEM accumulator
    stage management for MMA/epilogue synchronization:
    - num_stages: Number of accumulator pipeline stages (typically 1 or 2).
    - stage_stride_cols: TMEM column stride between accumulator stages.
    - cta_group: CTA group size (1 or 2).

    **stage_stride_cols computation**: Two strategies are used depending on
    the kernel family:
    - Standard kernels (default, blockwise_fp8): `NUM_TMEM_COLS // num_stages`
      (= 512 // stages). Divides all 512 TMEM columns evenly among stages.
    - Block-scaled kernels (block_scaled, grouped, 1d1d variants): `MMA_N`.
      Sizes each stage to match the MMA output width, which may be smaller
      than half of TMEM when MMA_N < 256.

    Constructed once per kernel struct and propagated to all pipeline
    types (OutputTilePipeline, warp contexts, TileWriter, etc.).
    """

    var num_stages: Int
    var stage_stride_cols: Int
    var cta_group: Int


# ============================================================================
# Shared Configuration Helpers
# ============================================================================


def _compute_block_tile_shape[
    a_type: DType
](mma_shape: Tuple[Int, Int, Int], cta_group: Int) -> Tuple[Int, Int, Int]:
    """Compute block tile shape from MMA shape and CTA group."""
    return (
        mma_shape[0] // cta_group,
        mma_shape[1] // cta_group,
        128 // size_of[a_type](),
    )


def _compute_output_tile_shape(
    c_type: DType,
    mma_shape: Tuple[Int, Int, Int],
    cta_group: Int,
    AB_swapped: Bool,
) -> Tuple[Int, Int]:
    """Compute output tile shape based on MMA config."""
    # If MMA_M is 256, each of the pair ctas has the entire MMA_N.
    # If MMA_M is 128, each of the pair ctas has 1/2 of MMA_N.
    # If cta_group=1, the cta has the entire MMA_N.

    # MMA_M=128/256 cta_group=2 all use 128 rows in output tile.
    var output_tile_m = 128 if cta_group == 2 else mma_shape[0]

    if c_type == .bfloat16:
        var c_tile_n = mma_shape[1] if (
            mma_shape[0] == 256 or cta_group == 1
        ) else (mma_shape[1] // 2)
        var output_tile_n = 8
        # For AB_swapped, c_swizzle is picked independently of output_tile_n
        # (see _compute_swizzle_modes). This in turn limits the chosen TMA
        # op (see c_tile_dim1 in matmul_kernels.mojo).
        if c_tile_n % 64 == 0 and not AB_swapped:
            output_tile_n = 64
        elif c_tile_n % 32 == 0:
            output_tile_n = 32
        elif c_tile_n % 16 == 0:
            output_tile_n = 16
        return (output_tile_n, output_tile_m) if AB_swapped else (
            output_tile_m,
            output_tile_n,
        )
    elif c_type == .float32:
        var c_tile_n = mma_shape[1] if (
            mma_shape[0] == 256 or cta_group == 1
        ) else (mma_shape[1] // 2)
        var output_tile_n = 8
        if c_tile_n % 32 == 0 and not AB_swapped:
            output_tile_n = 32
        elif c_tile_n % 16 == 0:
            output_tile_n = 16
        return (output_tile_n, output_tile_m) if AB_swapped else (
            output_tile_m,
            output_tile_n,
        )
    else:  # FP8 output tile shape
        var output_tile_n = 16  # no swizzle for fp8 output dtype
        return (output_tile_n, output_tile_m) if AB_swapped else (
            output_tile_m,
            output_tile_n,
        )


def _compute_swizzle_modes(
    c_type: DType,
    output_tile_shape: Tuple[Int, Int],
    AB_swapped: Bool,
    is_gmm: Bool = False,
) -> Tuple[TensorMapSwizzle, TensorMapSwizzle, TensorMapSwizzle]:
    """Compute A, B, C swizzle modes."""
    var a_swizzle = TensorMapSwizzle.SWIZZLE_128B
    var b_swizzle = TensorMapSwizzle.SWIZZLE_128B
    var c_swizzle = TensorMapSwizzle.SWIZZLE_NONE

    if c_type == .bfloat16 or c_type == .float32:
        if AB_swapped:
            c_swizzle = (
                TensorMapSwizzle.SWIZZLE_32B if is_gmm else TensorMapSwizzle.SWIZZLE_128B
            )
        else:
            # When not swapped, Int(output_tile_shape[1]) is the N dimension.
            # Key the swizzle off bytes so it is dtype-generic: bf16 tile_n
            # {64,32,16} and fp32 tile_n {32,16,8} both map to {128B,64B,32B}.
            var elem_size = 2 if c_type == .bfloat16 else 4
            var row_bytes = Int(output_tile_shape[1]) * elem_size
            match row_bytes:
                case 128:
                    c_swizzle = TensorMapSwizzle.SWIZZLE_128B
                case 64:
                    c_swizzle = TensorMapSwizzle.SWIZZLE_64B
                case 32:
                    c_swizzle = TensorMapSwizzle.SWIZZLE_32B
                case _:
                    pass
    else:
        c_swizzle = TensorMapSwizzle.SWIZZLE_NONE

    return (a_swizzle, b_swizzle, c_swizzle)


def _compute_epi_load_swizzle[
    c_type: DType,
](contiguous_elems: Int) -> TensorMapSwizzle:
    """Compute epilogue tensor TMA swizzle mode from the contiguous dimension size.

    Picks the largest swizzle whose byte width evenly divides the row size.
    """
    var row_bytes = contiguous_elems * size_of[c_type]()
    if row_bytes % 128 == 0:
        return TensorMapSwizzle.SWIZZLE_128B
    if row_bytes % 64 == 0:
        return TensorMapSwizzle.SWIZZLE_64B
    if row_bytes % 32 == 0:
        return TensorMapSwizzle.SWIZZLE_32B
    return TensorMapSwizzle.SWIZZLE_NONE


def _maximize_pipeline_stages[
    a_type: DType, b_type: DType, c_type: DType
](
    block_tile_shape: Tuple[Int, Int, Int],
    mma_shape: Tuple[Int, Int, Int],
    output_tile_shape: Tuple[Int, Int],
    num_output_stages: Int,
    num_clc_pipeline_stages: Int,
    num_accum_pipeline_stages: Int,
    extra_smem_per_stage: Int = 0,
    use_tma_epilogue_load: Bool = False,
    num_tma_epilogue_pipeline_stages: Int = 2,
    AB_swapped: Bool = False,
    epilogue_is_1d: Bool = False,
    reserved_smem: Int = 0,
) -> Int:
    """Calculate max pipeline stages based on shared memory budget.

    `reserved_smem` carves a fixed byte block out of the budget before the
    per-stage division (unlike `extra_smem_per_stage`, which scales with the
    stage count). A persistent megakernel that hosts an extra warp-class
    needing its own fixed SMEM region (e.g. an EP-dispatch send buffer) passes
    that region's size here so the FFN pipeline shrinks to leave room; 0
    (default) is the standalone-matmul behavior.
    """
    comptime b200_smem = B200.gpu_info().shared_memory_per_multiprocessor - 1024

    var c_smem_bytes = (
        Int(output_tile_shape[0])
        * Int(output_tile_shape[1])
        * num_output_stages
        * size_of[c_type]()
    )
    # Add tmem addr (4 bytes) and tmem dealloc mbar (8 bytes).
    var output_smem_bytes = c_smem_bytes + 12

    var epi_load_smem_bytes = 0
    if use_tma_epilogue_load:
        var num_epi_stages = num_tma_epilogue_pipeline_stages
        if epilogue_is_1d:
            var bias_tile_elems = Int(
                block_tile_shape[0]
            ) if AB_swapped else Int(Int(mma_shape[1]))
            epi_load_smem_bytes = (
                bias_tile_elems * num_epi_stages * size_of[c_type]()
            )
        elif AB_swapped:
            epi_load_smem_bytes = (
                Int(mma_shape[1])
                * Int(block_tile_shape[0])
                * num_epi_stages
                * size_of[c_type]()
            )
        else:
            epi_load_smem_bytes = (
                Int(block_tile_shape[0])
                * Int(output_tile_shape[1])
                * num_epi_stages
                * size_of[c_type]()
            )
        # Add epi_load barrier pairs × 16 bytes
        epi_load_smem_bytes += num_epi_stages * 16

    # Response 128B, clc mbar 16B, clc-load pipeline mbar 16B.
    var clc_smem_bytes = 160 * num_clc_pipeline_stages
    # Usage by mma-output-pipeline.
    var mma_output_smem_bytes = num_accum_pipeline_stages * 16

    var a_smem_bytes_per_stage = (
        Int(block_tile_shape[0]) * Int(block_tile_shape[2]) * size_of[a_type]()
    )
    var b_smem_bytes_per_stage = (
        Int(block_tile_shape[1]) * Int(block_tile_shape[2]) * size_of[b_type]()
    )
    # Include 16 bytes for consumer and producer mbar per stage.
    var AB_smem_per_stage = (
        a_smem_bytes_per_stage
        + b_smem_bytes_per_stage
        + 16
        + extra_smem_per_stage
    )

    return (
        b200_smem
        - reserved_smem
        - output_smem_bytes
        - clc_smem_bytes
        - mma_output_smem_bytes
        - epi_load_smem_bytes
    ) // AB_smem_per_stage


def _write_common_config[
    W: Writer,
    a_type: DType,
    c_type: DType,
    transpose_b: Bool,
](
    mut writer: W,
    cta_group: Int,
    mma_shape: Tuple[Int, Int, Int],
    cluster_shape: Tuple[Int, Int, Int],
    num_pipeline_stages: Int,
    k_group_size: Int,
    num_clc_pipeline_stages: Int,
    num_accum_pipeline_stages: Int,
    num_output_stages: Int,
    output_tile_shape: Tuple[Int, Int],
    AB_swapped: Bool,
    a_swizzle: TensorMapSwizzle,
    b_swizzle: TensorMapSwizzle,
    c_swizzle: TensorMapSwizzle,
    block_swizzle_size: Int,
    raster_order: RasterOrder,
    num_split_k: Int,
    register_based_epilogue: Bool,
    use_tma_epilogue_load: Bool = False,
    num_tma_epilogue_pipeline_stages: Int = 0,
    epilogue_is_1d: Bool = False,
):
    """Write common config fields to string."""
    writer.write(a_type, "_")
    writer.write(c_type, "_")
    writer.write("cta", cta_group, "_")
    writer.write(
        "mma",
        Int(mma_shape[0]),
        "x",
        Int(mma_shape[1]),
        "x",
        Int(mma_shape[2]),
        "_",
    )
    writer.write(
        "cluster",
        Int(cluster_shape[0]),
        "x",
        Int(cluster_shape[1]),
        "x",
        Int(cluster_shape[2]),
        "_",
    )
    writer.write("stages", num_pipeline_stages, "_")
    writer.write("k_group", k_group_size, "_")
    writer.write("clc", num_clc_pipeline_stages, "_")
    writer.write("accum", num_accum_pipeline_stages, "_")
    writer.write("out", num_output_stages, "_")
    writer.write(Int(output_tile_shape[0]), "x", Int(output_tile_shape[1]), "_")
    writer.write("swap" if AB_swapped else "noswap", "_")
    writer.write("K_" if transpose_b else "MN_")
    writer.write("asz", a_swizzle.bytes(), "_")
    writer.write("bsz", b_swizzle.bytes(), "_")
    writer.write("csz", c_swizzle.bytes(), "_")
    writer.write("bz", block_swizzle_size, "_", raster_order)
    writer.write("splitk", num_split_k, "_")
    writer.write(
        "rbe_" if register_based_epilogue else "sbe_"
    )  # (rbe) register based epilogue or (sbe) shared memory based epilogue
    if use_tma_epilogue_load:
        writer.write(
            "epi1d_" if epilogue_is_1d else "epi2d_",
            String(num_tma_epilogue_pipeline_stages),
            "stages_",
        )
    writer.write("_")


def _get_dtype_name(dtype: DType) -> String:
    match dtype:
        case .bfloat16:
            return "bf16"
        case .float8_e4m3fn:
            return "e4m3"
        case .uint8:
            return "e2m1"
        case _:
            return String(dtype)


def _get_common_config_string[
    a_type: DType,
    b_type: DType,
    c_type: DType,
    transpose_b: Bool,
](
    cta_group: Int,
    mma_shape: Tuple[Int, Int, Int],
    cluster_shape: Tuple[Int, Int, Int],
    num_pipeline_stages: Int,
    k_group_size: Int,
    num_clc_pipeline_stages: Int,
    num_accum_pipeline_stages: Int,
    num_output_stages: Int,
    output_tile_shape: Tuple[Int, Int],
    AB_swapped: Bool,
    a_swizzle: TensorMapSwizzle,
    b_swizzle: TensorMapSwizzle,
    c_swizzle: TensorMapSwizzle,
    block_swizzle_size: Int,
    raster_order: RasterOrder,
    num_split_k: Int,
    register_based_epilogue: Bool,
    use_tma_epilogue_load: Bool,
) -> String:
    """Get common config string."""
    return String(
        _get_dtype_name(a_type)
        + "_"
        + _get_dtype_name(b_type)
        + "_"
        + _get_dtype_name(c_type)
        + "_"
        + String(cta_group)
        + "sm_"
        + String(Int(mma_shape[0]) // cta_group)
        + "x"
        + String(Int(mma_shape[1]) // cta_group)
        + "x"
        + String(Int(mma_shape[2]))
        + "_"
        + String(Int(cluster_shape[0]))
        + "x"
        + String(Int(cluster_shape[1]))
        + "x"
        + String(Int(cluster_shape[2]))
        + "_"
        + String(num_pipeline_stages)
        + "stages_"
        + String(k_group_size)
        + "kg_"
        + String(num_clc_pipeline_stages)
        + "clc_"
        + String(num_accum_pipeline_stages)
        + "acc_"
        + String(num_output_stages)
        + "out_"
        + String(Int(output_tile_shape[0]))
        + "x"
        + String(Int(output_tile_shape[1]))
        + "_"
        + ("swap" if AB_swapped else "noswap")
        + "_"
        + ("K" if transpose_b else "MN")
        + "_"
        + String(a_swizzle.bytes())
        + "asz_"
        + String(b_swizzle.bytes())
        + "bsz_"
        + String(c_swizzle.bytes())
        + "csz_"
        + String(block_swizzle_size)
        + "bz_"
        + String(raster_order)
        + "_"
        + ((String(num_split_k) + "splitk_") if num_split_k > 1 else "")
        + ("rbe_" if register_based_epilogue else "sbe_")
        + ("with_tma_epilogue_" if use_tma_epilogue_load else "")
    )


def _maximize_tma_epi_pipeline_stages[
    a_type: DType, b_type: DType, c_type: DType
](
    block_tile_shape: Tuple[Int, Int, Int],
    mma_shape: Tuple[Int, Int, Int],
    output_tile_shape: Tuple[Int, Int],
    num_output_stages: Int,
    num_clc_pipeline_stages: Int,
    num_accum_pipeline_stages: Int,
    max_num_pipeline_stages_wo_tma_epi: Int,
    AB_swapped: Bool,
    epilogue_is_1d: Bool = False,
) -> Int:
    """Calculate max tma epilogue pipeline stages based on smem budget."""

    if AB_swapped or epilogue_is_1d:
        return num_accum_pipeline_stages
    elif Int(mma_shape[0]) == Int(mma_shape[1]) == 256:
        return 1
    elif max_num_pipeline_stages_wo_tma_epi >= 8:
        return 4
    else:
        return 2


@fieldwise_init
struct MatmulConfig[
    a_type: DType,
    b_type: DType,
    c_type: DType,
    transpose_b: Bool = True,
](Equatable, Hashable, ImplicitlyCopyable, RegisterPassable, Writable):
    """Static configuration of GPU matmul.

    Parameters:
        a_type: `DType` of the A (left) operand elements; must equal
            `b_type`.
        b_type: `DType` of the B (right) operand elements.
        c_type: `DType` of the output matrix elements; `float32` input
            requires `float32` output.
        transpose_b: Whether the B operand is stored transposed (defaults to
            `True`).
    """

    # Mandatory parameters
    var cta_group: Int
    var mma_shape: Tuple[Int, Int, Int]
    var cluster_shape: Tuple[Int, Int, Int]
    var AB_swapped: Bool
    var block_swizzle_size: Int
    var raster_order: RasterOrder
    var register_based_epilogue: Bool

    comptime accum_type = get_accum_type[Self.a_type]()

    # Has default values or derivable from mandatory parameters
    var block_tile_shape: Tuple[Int, Int, Int]
    var num_split_k: Int
    var num_pipeline_stages: Int
    var num_clc_pipeline_stages: Int
    var num_accum_pipeline_stages: Int
    var num_output_stages: Int
    var output_tile_shape: Tuple[Int, Int]
    var a_swizzle: TensorMapSwizzle
    var b_swizzle: TensorMapSwizzle
    var c_swizzle: TensorMapSwizzle
    var epi_load_swizzle: TensorMapSwizzle

    var k_group_size: Int
    var prefetch_tiles_n: Int

    var gemm_kind: GEMMKind

    var use_tma_epilogue_load: Bool
    var num_tma_epilogue_pipeline_stages: Int
    var epilogue_is_1d: Bool

    def __init__(
        out self,
        *,
        cta_group: Int = 2,
        mma_shape: Tuple[Int, Int, Int] = get_mma_shape[
            Self.a_type, Self.accum_type
        ](),
        cluster_shape: Tuple[Int, Int, Int] = (2, 1, 1),
        AB_swapped: Bool = False,
        num_split_k: Int = 1,
        block_swizzle_size: Int = 0,
        raster_order: RasterOrder = RasterOrder.AlongM,
        k_group_size: Int = 1,
        prefetch_tiles_n: Int = 0,
        num_pipeline_stages: Optional[Int] = None,
        num_accum_pipeline_stages: Int = 2,
        num_clc_pipeline_stages: Int = 2,
        num_output_stages: Int = 2,
        register_based_epilogue: Bool = True,
        extra_smem_per_stage: Int = 0,
        gemm_kind: GEMMKind = GEMMKind.GEMM,
        use_tma_epilogue_load: Bool = False,
        num_tma_epilogue_pipeline_stages: Optional[Int] = None,
        epilogue_is_1d: Bool = False,
        output_tile_shape: Optional[Tuple[Int, Int]] = None,
        c_swizzle: Optional[TensorMapSwizzle] = None,
    ):
        comptime assert Self.a_type == Self.b_type
        comptime assert (
            Self.a_type != .float32 or Self.c_type == .float32
        ), "float32 input only supports float32 output"

        self.cta_group = cta_group
        self.mma_shape = mma_shape
        self.cluster_shape = cluster_shape
        self.AB_swapped = AB_swapped
        self.block_swizzle_size = block_swizzle_size
        self.raster_order = raster_order
        self.k_group_size = k_group_size
        self.prefetch_tiles_n = prefetch_tiles_n
        self.register_based_epilogue = register_based_epilogue
        self.gemm_kind = gemm_kind
        self.use_tma_epilogue_load = use_tma_epilogue_load
        self.epilogue_is_1d = epilogue_is_1d

        self.block_tile_shape = _compute_block_tile_shape[Self.a_type](
            mma_shape, cta_group
        )
        self.output_tile_shape = _compute_output_tile_shape(
            Self.c_type, mma_shape, cta_group, AB_swapped
        )

        self.num_clc_pipeline_stages = num_clc_pipeline_stages
        self.num_accum_pipeline_stages = num_accum_pipeline_stages
        self.num_output_stages = num_output_stages
        self.num_split_k = num_split_k

        var swizzles = _compute_swizzle_modes(
            self.c_type, self.output_tile_shape, AB_swapped
        )
        self.a_swizzle = swizzles[0]
        self.b_swizzle = swizzles[1]
        self.c_swizzle = swizzles[2]
        # For non-AB_swapped: each epilogue stage loads BM×stageN (= Int(output_tile_shape[1])).
        # For AB_swapped: tile is MMA_N×BM, contiguous dim is BM.
        var epi_load_contiguous = self.block_tile_shape[
            0
        ] if AB_swapped else self.output_tile_shape[1]
        self.epi_load_swizzle = _compute_epi_load_swizzle[Self.c_type](
            epi_load_contiguous
        )

        # Calculate max pipeline stages without tma epilogue load.
        var max_num_pipeline_stages_wo_tma_epi = _maximize_pipeline_stages[
            Self.a_type, Self.b_type, Self.c_type
        ](
            self.block_tile_shape,
            self.mma_shape,
            self.output_tile_shape,
            self.num_output_stages,
            self.num_clc_pipeline_stages,
            self.num_accum_pipeline_stages,
            extra_smem_per_stage,
            AB_swapped=AB_swapped,
        )

        var max_num_tma_epi_pipeline_stages = _maximize_tma_epi_pipeline_stages[
            Self.a_type, Self.b_type, Self.c_type
        ](
            self.block_tile_shape,
            self.mma_shape,
            self.output_tile_shape,
            self.num_output_stages,
            self.num_clc_pipeline_stages,
            self.num_accum_pipeline_stages,
            max_num_pipeline_stages_wo_tma_epi,
            AB_swapped,
            epilogue_is_1d,
        )

        if case .some(epilogue_stages) = num_tma_epilogue_pipeline_stages:
            self.num_tma_epilogue_pipeline_stages = epilogue_stages
        else:
            self.num_tma_epilogue_pipeline_stages = (
                max_num_tma_epi_pipeline_stages
            )

        var max_num_pipeline_stages = _maximize_pipeline_stages[
            Self.a_type, Self.b_type, Self.c_type
        ](
            self.block_tile_shape,
            self.mma_shape,
            self.output_tile_shape,
            self.num_output_stages,
            self.num_clc_pipeline_stages,
            self.num_accum_pipeline_stages,
            extra_smem_per_stage,
            use_tma_epilogue_load=self.use_tma_epilogue_load,
            num_tma_epilogue_pipeline_stages=self.num_tma_epilogue_pipeline_stages,
            AB_swapped=AB_swapped,
            epilogue_is_1d=self.epilogue_is_1d,
        )

        if case .some(num_pipeline_stages) = num_pipeline_stages:
            assert (
                num_pipeline_stages <= max_num_pipeline_stages
            ), "MatmulConfig requested num_pipeline_stages exceeds smem budget."
            self.num_pipeline_stages = num_pipeline_stages
        else:
            # Every tile whose smem budget reaches past 16 stages is
            # faster with the deeper prefetch, by 2-9% at M<=96 on B200.
            # min() with the computed budget so the cap can never
            # overcommit smem.
            self.num_pipeline_stages = min(max_num_pipeline_stages, 24)

        # SM100 kernel only supports k grouping when num_pipeline_stages is a multiple of k_group_size.
        self.num_pipeline_stages = align_down(
            self.num_pipeline_stages, self.k_group_size
        )
        # A grouping wider than the depth allows rounds it to zero, which
        # leaves the pipeline with no stage to arm: the kernel would launch,
        # wait on a barrier nobody fills, and hang. A zero multiple passes
        # every check above, so bound it here.
        assert (
            self.num_pipeline_stages > 0
        ), "k_group_size exceeds the pipeline depth it divides"

        # Optional caller overrides for decode-mode matmul+RS. The fused
        # kernel widens the C SMEM row (Int(output_tile_shape[1])) so per-row
        # TMA slices meet the 128B source-alignment requirement, and forces
        # a non-swizzled C layout so per-row slicing composes. Neither is
        # derivable from mma_shape, so they are explicit opt-in knobs;
        # applied last so the default derivations (block_tile_shape, A/B
        # swizzles) are unaffected.
        if case .some(output_tile_shape) = output_tile_shape:
            self.output_tile_shape = output_tile_shape
        if case .some(c_swizzle) = c_swizzle:
            self.c_swizzle = c_swizzle

    def swap_AB_type(
        self,
    ) -> MatmulConfig[Self.b_type, Self.a_type, Self.c_type, Self.transpose_b]:
        return MatmulConfig[
            Self.b_type, Self.a_type, Self.c_type, Self.transpose_b
        ](
            cta_group=self.cta_group,
            mma_shape=self.mma_shape,
            cluster_shape=self.cluster_shape,
            AB_swapped=self.AB_swapped,
            num_pipeline_stages=self.num_pipeline_stages,
            num_accum_pipeline_stages=self.num_accum_pipeline_stages,
            num_clc_pipeline_stages=self.num_clc_pipeline_stages,
            block_swizzle_size=self.block_swizzle_size,
            raster_order=self.raster_order,
            k_group_size=self.k_group_size,
            prefetch_tiles_n=self.prefetch_tiles_n,
            num_split_k=self.num_split_k,
            register_based_epilogue=self.register_based_epilogue,
            gemm_kind=self.gemm_kind,
            use_tma_epilogue_load=self.use_tma_epilogue_load,
            num_tma_epilogue_pipeline_stages=self.num_tma_epilogue_pipeline_stages,
            epilogue_is_1d=self.epilogue_is_1d,
        )

    def write_to[W: Writer](self, mut writer: W):
        writer.write(String(t"SM100_{self.gemm_kind}_"))
        _write_common_config[W, Self.a_type, Self.c_type, Self.transpose_b](
            writer,
            self.cta_group,
            self.mma_shape,
            self.cluster_shape,
            self.num_pipeline_stages,
            self.k_group_size,
            self.num_clc_pipeline_stages,
            self.num_accum_pipeline_stages,
            self.num_output_stages,
            self.output_tile_shape,
            self.AB_swapped,
            self.a_swizzle,
            self.b_swizzle,
            self.c_swizzle,
            self.block_swizzle_size,
            self.raster_order,
            self.num_split_k,
            self.register_based_epilogue,
            self.use_tma_epilogue_load,
            self.num_tma_epilogue_pipeline_stages,
            self.epilogue_is_1d,
        )

    def write_repr_to(self, mut writer: Some[Writer]):
        self.write_to(writer)

    def get_kernel_name(self) -> String:
        return (
            "SM100_"
            + String(self.gemm_kind)
            + "_"
            + _get_common_config_string[
                Self.a_type, Self.b_type, Self.c_type, Self.transpose_b
            ](
                self.cta_group,
                self.mma_shape,
                self.cluster_shape,
                self.num_pipeline_stages,
                self.k_group_size,
                self.num_clc_pipeline_stages,
                self.num_accum_pipeline_stages,
                self.num_output_stages,
                self.output_tile_shape,
                self.AB_swapped,
                self.a_swizzle,
                self.b_swizzle,
                self.c_swizzle,
                self.block_swizzle_size,
                self.raster_order,
                self.num_split_k,
                self.register_based_epilogue,
                self.use_tma_epilogue_load,
            )
        )

    def __eq__(self, other: Self) -> Bool:
        """Check whether two MatmulConfig values are identical.

        Args:
            other: The configuration to compare with.

        Returns:
            True if every field matches.
        """
        return (
            self.cta_group == other.cta_group
            and self.mma_shape == other.mma_shape
            and self.cluster_shape == other.cluster_shape
            and self.AB_swapped == other.AB_swapped
            and self.block_swizzle_size == other.block_swizzle_size
            and self.raster_order == other.raster_order
            and self.register_based_epilogue == other.register_based_epilogue
            and self.block_tile_shape == other.block_tile_shape
            and self.num_split_k == other.num_split_k
            and self.num_pipeline_stages == other.num_pipeline_stages
            and self.num_clc_pipeline_stages == other.num_clc_pipeline_stages
            and self.num_accum_pipeline_stages
            == other.num_accum_pipeline_stages
            and self.num_output_stages == other.num_output_stages
            and self.output_tile_shape == other.output_tile_shape
            and self.a_swizzle == other.a_swizzle
            and self.b_swizzle == other.b_swizzle
            and self.c_swizzle == other.c_swizzle
            and self.epi_load_swizzle == other.epi_load_swizzle
            and self.k_group_size == other.k_group_size
            and self.prefetch_tiles_n == other.prefetch_tiles_n
            and self.gemm_kind == other.gemm_kind
            and self.use_tma_epilogue_load == other.use_tma_epilogue_load
            and self.num_tma_epilogue_pipeline_stages
            == other.num_tma_epilogue_pipeline_stages
            and self.epilogue_is_1d == other.epilogue_is_1d
        )

    def __ne__(self, other: Self) -> Bool:
        """Check whether two MatmulConfig values differ.

        Args:
            other: The configuration to compare with.

        Returns:
            True if any field differs.
        """
        return not self.__eq__(other)

    def __hash__[H: Hasher](self, mut hasher: H):
        """Updates hasher with the underlying bytes.

        Parameters:
            H: The hasher type.

        Args:
            hasher: The hasher instance.
        """
        self.cta_group.__hash__(hasher)
        self.mma_shape.__hash__(hasher)
        self.cluster_shape.__hash__(hasher)
        self.AB_swapped.__hash__(hasher)
        self.block_swizzle_size.__hash__(hasher)
        self.raster_order.__hash__(hasher)
        self.register_based_epilogue.__hash__(hasher)
        self.block_tile_shape.__hash__(hasher)
        self.num_split_k.__hash__(hasher)
        self.num_pipeline_stages.__hash__(hasher)
        self.num_clc_pipeline_stages.__hash__(hasher)
        self.num_accum_pipeline_stages.__hash__(hasher)
        self.num_output_stages.__hash__(hasher)
        self.output_tile_shape.__hash__(hasher)
        self.a_swizzle.__hash__(hasher)
        self.b_swizzle.__hash__(hasher)
        self.c_swizzle.__hash__(hasher)
        self.epi_load_swizzle.__hash__(hasher)
        self.k_group_size.__hash__(hasher)
        self.prefetch_tiles_n.__hash__(hasher)
        self.gemm_kind.__hash__(hasher)
        self.use_tma_epilogue_load.__hash__(hasher)
        self.num_tma_epilogue_pipeline_stages.__hash__(hasher)
        self.epilogue_is_1d.__hash__(hasher)


@fieldwise_init
struct _SM100MMAChoice(TrivialRegisterPassable):
    """The MMA tile and cluster that minimize waves for an SM100 matmul shape.

    `choose_config` and the fused SwiGLU heuristic share this search, so a
    heuristic change reaches both kernels.
    """

    var cta_group: Int
    """CTAs that cooperate on one MMA (1 or 2)."""
    var mma_m: Int
    """MMA M across the CTA group."""
    var mma_n: Int
    """MMA N."""
    var AB_swapped: Bool
    """Whether A and B swap so the smaller dimension maps to MMA N."""
    var num_waves: Int
    """Waves of clusters over the SMs for the chosen tile."""

    def block_m(self) -> Int:
        """Returns the tile height of one CTA.

        Returns:
            `mma_m // cta_group`.
        """
        return self.mma_m // self.cta_group

    def output_block_size(self) -> Int:
        """Returns the number of output elements one CTA computes per tile.

        Returns:
            `block_m() * mma_n`.
        """
        return self.block_m() * self.mma_n

    def mma_shape[a_type: DType](self) -> Tuple[Int, Int, Int]:
        """Returns the MMA instruction shape.

        Parameters:
            a_type: `DType` of the A operand elements.

        Returns:
            `(mma_m, mma_n, mma_k)`, where one MMA reads 32 bytes of K.
        """
        return (self.mma_m, self.mma_n, 32 // size_of[a_type]())

    def k_group_size[
        a_type: DType
    ](self, K: Int, deep_weight_prefetch: Bool) -> Int:
        """Returns how many K tiles share one TMA-MMA synchronization.

        Small tiles group several K tiles per synchronization. Prefetch depth
        counts groups, so grouping doubles what each group prefetches; a
        kernel with a deep weight prefetch keeps the narrower grouping.

        Parameters:
            a_type: `DType` of the A operand elements.

        Args:
            K: The K dimension of the matmul.
            deep_weight_prefetch: Whether the kernel prefetches weights deep
                enough that 64-row blocks group two K tiles only up to 64x96,
                rather than up to 64x160.

        Returns:
            The K group size: 1, 2 or 4.
        """
        # One K tile is 128 bytes, the 128B swizzle width.
        comptime BK = 128 // size_of[a_type]()
        var num_k_tiles = ceildiv(K, BK)
        var output_block_size = self.output_block_size()
        var max_k_group_2_block = 64 * 96
        if self.block_m() == 64 and not deep_weight_prefetch:
            max_k_group_2_block = 64 * 160
        if num_k_tiles % 4 == 0 and output_block_size <= 64 * 16:
            return 4
        if num_k_tiles % 2 == 0 and output_block_size <= max_k_group_2_block:
            return 2
        return 1

    def block_swizzle_size(self, M: Int) -> Int:
        """Returns the block swizzle that minimizes the load volume per wave.

        Args:
            M: The M dimension of the matmul.

        Returns:
            The swizzle tile size, or 0 for fewer than 4 waves.
        """
        comptime num_SMs = B200.gpu_info().sm_count
        var min_load_volume = Int.max
        var optimal_block_swizzle_size = 0

        # Tile waves when there are >= 4 waves. In theory it should be >=2, but
        # let's be conservative.
        if self.num_waves >= 4:
            # Represent the load volume by
            #    BM * num_ctas_per_wave_m + MMA_N * num_ctas_per_wave_N
            # Use MMA_N because cta_group = 2, 2 ctas cover entire MMA_N.
            # cta_group = 1 has BN = MMA_N.
            # Traverse the tile sizes to find min load volume per wave.
            # TODO: consider the L2 resue across waves. # spellchecker:disable-line
            var BM = self.block_m()
            for tile_size in [1, 2, 4, 8]:
                var num_ctas_m = ceildiv(M, BM)
                # When tile_size is small, it's possible that a wave has more
                # ctas then num_ctas_m * tile_size and num_ctas_per_wave_m >
                # num_ctas_m. The ctas mapping will "wrap around" and include
                # following tile_sizes.
                var num_ctas_per_wave_m = ceildiv(num_SMs, tile_size)
                var num_ctas_per_wave_n = tile_size * ceildiv(
                    num_ctas_per_wave_m, num_ctas_m
                )
                num_ctas_per_wave_m = min(num_ctas_per_wave_m, num_ctas_m)
                var load_volume_per_wave = (
                    num_ctas_per_wave_m * BM + num_ctas_per_wave_n * self.mma_n
                )
                if load_volume_per_wave < min_load_volume:
                    min_load_volume = load_volume_per_wave
                    optimal_block_swizzle_size = tile_size
        return optimal_block_swizzle_size

    def num_clc_pipeline_stages(self) -> Int:
        """Returns the CLC pipeline depth: none for a single wave, else 2.

        Returns:
            0 or 2.
        """
        # TODO: evaluate min(num_waves - 1, 2).
        return 0 if self.num_waves == 1 else 2

    def num_accum_pipeline_stages(self) -> Int:
        """Returns the accumulator pipeline depth: 1 for one wave, else 2.

        Returns:
            1 or 2.
        """
        return min(2, self.num_waves)


def _choose_sm100_mma[
    c_type: DType
](M: Int, N: Int, B: Int = 1) -> _SM100MMAChoice:
    """Selects the MMA tile and cluster that minimize waves per SM.

    Parameters:
        c_type: `DType` of the output; float8 output needs a coarser MMA N.

    Args:
        M: The M dimension of the matmul.
        N: The N dimension of the matmul.
        B: The batch dimension of the matmul (defaults to 1).

    Returns:
        The chosen MMA tile, CTA group, AB swap and wave count.
    """
    comptime num_SMs = B200.gpu_info().sm_count
    comptime M_pivote = 32

    var cta_group = 1 if M < M_pivote else 2
    var swapAB = True if M < M_pivote else False

    var mma_mn = Tuple[Int, Int](256, 256)
    var min_num_waves = Int.max

    # Traverse possible combinations of BM x MMA_N to choose the one minimizes the
    # workload per SM. The computation per SM is the flops (ignoring 2x in 2MNK)
    # timed by max number of ctas per SM i.e. number of waves.
    # We first minimize the number of waves, then use the flops to break tie.

    # For small M, swap A and B so that the small M maps to mma_n since it supports
    # a larger range than mma_m.
    if M < M_pivote:
        # when output dtype is float8_e4m3fn, due to output TMA requirement, we need to use 16 as the granularity for 1CTA.
        var MMA_N_GRANULARITY = 16 if c_type == .float8_e4m3fn else 8
        for bm, mma_n in product(
            [64, 128],
            range(
                MMA_N_GRANULARITY,
                align_up(M, MMA_N_GRANULARITY) + 1,
                MMA_N_GRANULARITY,
            ),
        ):
            var num_ctas = ceildiv(M, mma_n) * ceildiv(N, bm) * B
            var num_waves = ceildiv(num_ctas, num_SMs)
            if num_waves < min_num_waves or (
                num_waves == min_num_waves
                and bm * mma_n < mma_mn[0] * mma_mn[1]
            ):
                min_num_waves = num_waves
                mma_mn[0] = bm
                mma_mn[1] = mma_n

    # For large M, use 2xSM mma
    else:

        @inline(.always)
        def select_mma_mn(
            M: Int, N: Int, _swapAB: Bool = False
        ) {mut min_num_waves, mut mma_mn, mut swapAB, imm}:
            for bm in [64, 128]:
                var N_aligned = align_up(N, 16)
                var MMA_N_GRANULARITY = 16
                # when output dtype is float8_e4m3fn, due to output TMA requirement, we need to use 32 as the granularity for 2CTA and MMA_M=128.
                if c_type == .float8_e4m3fn and bm == 64:
                    N_aligned = align_up(N, 32)
                    MMA_N_GRANULARITY = 32

                var max_mma_n = min(N_aligned, 256)
                # In practice 64x16 mma creates too many ctas and increase L2
                # load volume, ends up hurting performance.
                var min_mma_n = min(N_aligned, 32)

                for mma_n in range(
                    max_mma_n, min_mma_n - 1, -MMA_N_GRANULARITY
                ):
                    var mma_m = bm * cta_group
                    var num_clusters = ceildiv(M, mma_m) * ceildiv(N, mma_n) * B
                    var num_waves = ceildiv(num_clusters, num_SMs // cta_group)
                    if num_waves > min_num_waves:
                        break
                    elif num_waves < min_num_waves or (
                        num_waves == min_num_waves
                        and mma_m * mma_n < mma_mn[0] * mma_mn[1]
                    ):
                        min_num_waves = num_waves
                        mma_mn[0] = mma_m
                        mma_mn[1] = mma_n
                        swapAB = _swapAB

        # Swap AB may work better for M = 192 and not-multiple-of-128 values.
        # Capture and update min_num_waves, mma_mn
        select_mma_mn(M, N)
        select_mma_mn(N, M, True)

    return _SM100MMAChoice(
        cta_group=cta_group,
        mma_m=mma_mn[0],
        mma_n=mma_mn[1],
        AB_swapped=swapAB,
        num_waves=min_num_waves,
    )


def choose_config[
    a_type: DType,
    b_type: DType,
    c_type: DType,
    transpose_b: Bool = True,
    gemm_kind: GEMMKind = GEMMKind.GEMM,
    has_epilogue_tensor: Bool = False,
    epilogue_is_1d: Bool = False,
](M: Int, N: Int, K: Int, B: Int) -> MatmulConfig[
    a_type, b_type, c_type, transpose_b
]:
    """Select a `MatmulConfig` that minimizes waves per SM for the given problem shape.

    Parameters:
        a_type: `DType` of the A (left) operand elements; must equal
            `b_type`.
        b_type: `DType` of the B (right) operand elements.
        c_type: `DType` of the output matrix elements.
        transpose_b: Whether the B operand is stored transposed (defaults
            to `True`).
        gemm_kind: The `GEMMKind` selecting the kernel variant, for
            example `GEMM` or `BMM` (defaults to `GEMMKind.GEMM`).
        has_epilogue_tensor: Whether the kernel uses a TMA epilogue load
            for an epilogue tensor (defaults to `False`).
        epilogue_is_1d: Whether the epilogue tensor is 1D, for example a
            bias vector (defaults to `False`).

    Args:
        M: The M dimension of the matmul.
        N: The N dimension of the matmul.
        K: The K dimension of the matmul.
        B: The batch dimension of the matmul.

    Returns:
        A `MatmulConfig` tuned for the given problem dimensions.
    """
    comptime assert a_type == b_type, "a_type and b_type must be the same"

    var choice = _choose_sm100_mma[c_type](M, N, B)

    # Prefetch needs this grid to leave SMs free for the dependent kernel's
    # prologue, so it stays off for second-wave shapes and inside the grouping
    # zone, and turns on for one-wave shapes whose blocks are too large to
    # group.
    # Only a plain GEMM's B is a static weight; a batched matmul's operands
    # are activations a predecessor may still be writing.
    var prefetch_weights = gemm_kind == GEMMKind.GEMM and M < 128
    if (
        gemm_kind == GEMMKind.GEMM
        and not prefetch_weights
        and choice.num_waves == 1
        and M <= 1024
        and choice.output_block_size() > 64 * 160
    ):
        prefetch_weights = True

    var config = MatmulConfig[a_type, b_type, c_type, transpose_b](
        mma_shape=choice.mma_shape[a_type](),
        cta_group=choice.cta_group,
        cluster_shape=(choice.cta_group, 1, 1),
        AB_swapped=choice.AB_swapped,
        block_swizzle_size=choice.block_swizzle_size(M),
        num_accum_pipeline_stages=choice.num_accum_pipeline_stages(),
        num_clc_pipeline_stages=choice.num_clc_pipeline_stages(),
        k_group_size=choice.k_group_size[a_type](
            K, deep_weight_prefetch=prefetch_weights
        ),
        gemm_kind=gemm_kind,
        use_tma_epilogue_load=has_epilogue_tensor,
        epilogue_is_1d=epilogue_is_1d,
    )

    # At decode M the producer releases its dependents early, so this kernel is
    # resident while the producer still runs and can spend that window on
    # weights. It stops paying once M fills the device. The depth is capped by
    # the ring: a deeper prefetch would fill it before any barrier can fire.
    if prefetch_weights:
        config.prefetch_tiles_n = min(
            4, config.num_pipeline_stages // config.k_group_size
        )

    return config


def build_sm100_matmul_configs[
    a_type: DType,
    b_type: DType,
    c_type: DType,
    N: Int,
    K: Int,
    transpose_b: Bool = True,
    has_epilogue_tensor: Bool = False,
    epilogue_is_1d: Bool = False,
]() -> Set[MatmulConfig[a_type, b_type, c_type, transpose_b]]:
    """Build a set of `MatmulConfig` instances by sweeping M from 8 to 8192.

    Parameters:
        a_type: `DType` of the A (left) operand elements; must equal
            `b_type`.
        b_type: `DType` of the B (right) operand elements.
        c_type: `DType` of the output matrix elements.
        N: The N dimension (output columns) of the matmul.
        K: The K dimension (contraction axis) of the matmul.
        transpose_b: Whether the B operand is stored transposed (defaults
            to `True`).
        has_epilogue_tensor: Whether the kernel uses a TMA epilogue load
            for an epilogue tensor (defaults to `False`).
        epilogue_is_1d: Whether the epilogue tensor is 1D, for example a
            bias vector (defaults to `False`).

    Returns:
        A set of unique `MatmulConfig` instances covering the swept M range.
    """
    comptime config_t = MatmulConfig[a_type, b_type, c_type, transpose_b]

    var set = Set[config_t]()

    for m in range(8, 256, 8):  # [8, 256)
        var config = choose_config[
            a_type,
            b_type,
            c_type,
            transpose_b,
            has_epilogue_tensor=has_epilogue_tensor,
            epilogue_is_1d=epilogue_is_1d,
        ](m, N, K, 1)
        if config not in set:
            set.add(config)

    for m in range(256, 8192 + 1, 64):  # [256, 8192]
        var config = choose_config[
            a_type,
            b_type,
            c_type,
            transpose_b,
            has_epilogue_tensor=has_epilogue_tensor,
            epilogue_is_1d=epilogue_is_1d,
        ](m, N, K, 1)
        if config not in set:
            set.add(config)

    return set^


def build_sm100_batched_matmul_configs[
    a_type: DType,
    b_type: DType,
    c_type: DType,
    N: Int,
    K: Int,
    transpose_b: Bool = True,
]() -> Set[MatmulConfig[a_type, b_type, c_type, transpose_b]]:
    """Build a set of batched matmul `MatmulConfig` instances by sweeping batch and M.

    Parameters:
        a_type: `DType` of the A (left) operand elements.
        b_type: `DType` of the B (right) operand elements.
        c_type: `DType` of the output matrix elements.
        N: The N dimension (output columns) of the matmul.
        K: The K dimension (contraction axis) of the matmul.
        transpose_b: Whether the B operand is stored transposed (defaults to
            `True`).

    Returns:
        A set of unique batched `MatmulConfig` instances covering the swept ranges.
    """
    comptime config_t = MatmulConfig[a_type, b_type, c_type, transpose_b]

    var set = Set[config_t]()

    for b in [1, 2, 4, 8, 16, 32, 64, 128]:
        for m in range(8, 256, 8):  # [8, 256)
            var config = choose_config[
                a_type, b_type, c_type, transpose_b, gemm_kind=GEMMKind.BMM
            ](m, N, K, b)
            if config not in set:
                set.add(config)

    for b in [1, 2, 4, 8, 16, 32, 64, 128]:
        for m in range(256, 8192 + 1, 64):  # [256, 8192]
            var config = choose_config[
                a_type, b_type, c_type, transpose_b, gemm_kind=GEMMKind.BMM
            ](m, N, K, b)
            if config not in set:
                set.add(config)

    return set^


@fieldwise_init
struct BlockScaledMatmulConfig[
    a_type: DType,
    b_type: DType,
    c_type: DType,
    sfa_dtype: DType,
    sfb_dtype: DType,
    transpose_b: Bool = True,
](Equatable, Hashable, ImplicitlyCopyable, RegisterPassable, Writable):
    """Static configuration of GPU matmul.

    Parameters:
        a_type: `DType` of the A (left) operand elements; `uint8` indicates
            packed FP4. Must equal `b_type`, except for the W4A8 pair (see
            `block_scaled_operands_compatible`).
        b_type: `DType` of the B (right) operand elements.
        c_type: `DType` of the output matrix elements.
        sfa_dtype: `DType` of the A operand block scaling factors; selects
            the block-scaled MMA kind.
        sfb_dtype: `DType` of the B operand block scaling factors; must
            equal `sfa_dtype`.
        transpose_b: Whether the B operand is stored transposed (defaults to
            `True`).
    """

    # Mandatory parameters
    var cta_group: Int
    var mma_shape: Tuple[Int, Int, Int]
    var cluster_shape: Tuple[Int, Int, Int]
    var AB_swapped: Bool
    var block_swizzle_size: Int
    var raster_order: RasterOrder
    var register_based_epilogue: Bool

    comptime accum_type = get_accum_type[Self.a_type]()

    comptime sf_block_atom_size = SF_ATOM_M[0] * SF_ATOM_M[1] * SF_ATOM_K

    # Has default values or derivable from mandatory parameters
    var block_tile_shape: Tuple[Int, Int, Int]
    var num_split_k: Int
    var num_pipeline_stages: Int
    var num_clc_pipeline_stages: Int
    var num_accum_pipeline_stages: Int
    var num_output_stages: Int
    var output_tile_shape: Tuple[Int, Int]
    var a_swizzle: TensorMapSwizzle
    var b_swizzle: TensorMapSwizzle
    var c_swizzle: TensorMapSwizzle
    var k_group_size: Int
    var scaling_kind: UMMAKind
    var vec_sf_size: Int
    var num_sf_k_tiles: Int
    var is_small_bn: Bool
    var gemm_kind: GEMMKind
    var prefetch_tiles_n: Int
    # How many k-groups ahead of its TMA loads the load warp prefetches the
    # weights into L2. 0 disables it.
    var l2_prefetch_k_groups: Int
    # Epilogue warpgroups, each owning its own output band, staging buffer and
    # barrier id. 1 (default) is the single-pipeline epilogue every existing
    # caller has; 2 gives a second, independent store-block pipeline.
    var num_epilogue_warpgroups: Int

    def __init__(
        out self,
        *,
        scaling_kind: UMMAKind,
        cta_group: Int = 2,
        mma_shape: Tuple[Int, Int, Int] = get_mma_shape[
            Self.a_type, Self.accum_type
        ](),
        cluster_shape: Tuple[Int, Int, Int] = (2, 1, 1),
        AB_swapped: Bool = False,
        num_split_k: Int = 1,
        block_swizzle_size: Int = 0,
        raster_order: RasterOrder = RasterOrder.AlongM,
        k_group_size: Int = 1,
        num_pipeline_stages: Optional[Int] = None,
        num_accum_pipeline_stages: Int = 2,
        num_clc_pipeline_stages: Int = 2,
        is_gmm: Bool = False,
        is_small_bn: Bool = False,
        register_based_epilogue: Bool = True,
        gemm_kind: GEMMKind = GEMMKind.GEMM,
        prefetch_tiles_n: Int = 0,
        l2_prefetch_k_groups: Int = 0,
        num_epilogue_warpgroups: Int = 1,
        # Fixed SMEM (bytes) reserved out of the pipeline budget for a
        # co-resident non-matmul warp-class (persistent megakernel). 0
        # (default) = standalone matmul, auto-max stages unchanged.
        reserved_smem: Int = 0,
        # C-tile SMEM buffers. The fused SwiGLU epilogue under one accumulator
        # stage stages every epilogue sub-stage at once and needs one each.
        num_output_stages: Int = 2,
    ):
        comptime assert block_scaled_operands_compatible[
            Self.a_type, Self.b_type
        ](), "a_type and b_type must be the same, or the W4A8 pair"

        self.cta_group = cta_group
        self.is_small_bn = is_small_bn
        self.mma_shape = mma_shape
        self.cluster_shape = cluster_shape
        self.AB_swapped = AB_swapped
        self.block_swizzle_size = block_swizzle_size
        self.raster_order = raster_order
        self.k_group_size = k_group_size
        self.register_based_epilogue = register_based_epilogue

        self.block_tile_shape = _compute_block_tile_shape[Self.a_type](
            mma_shape, cta_group
        )
        self.output_tile_shape = _compute_output_tile_shape(
            Self.c_type, mma_shape, cta_group, AB_swapped
        )

        self.gemm_kind = gemm_kind
        self.num_epilogue_warpgroups = num_epilogue_warpgroups
        self.prefetch_tiles_n = prefetch_tiles_n
        self.l2_prefetch_k_groups = l2_prefetch_k_groups

        # Scaling factors configuration (SFA, SFB)
        self.scaling_kind = scaling_kind
        if self.scaling_kind == UMMAKind.KIND_MXF4NVF4:
            self.vec_sf_size = NVFP4_SF_VECTOR_SIZE
        elif self.scaling_kind == UMMAKind.KIND_MXF4:
            self.vec_sf_size = MXFP4_SF_VECTOR_SIZE
        else:
            self.vec_sf_size = MXFP8_SF_VECTOR_SIZE
        var sf_k_group_size = self.vec_sf_size * SF_ATOM_K
        # A K-tile spans `Int(block_tile_shape[2])` shared-memory bytes and, under
        # every kind but the FP4-only ones, one element per byte. The FP4-only
        # kinds keep both operands nibble-packed, so their tile covers twice
        # the elements.
        if (
            self.scaling_kind == UMMAKind.KIND_MXF4NVF4
            or self.scaling_kind == UMMAKind.KIND_MXF4
        ):
            self.num_sf_k_tiles = (
                2 * self.block_tile_shape[2]
            ) // sf_k_group_size
        else:
            self.num_sf_k_tiles = self.block_tile_shape[2] // sf_k_group_size

        self.num_clc_pipeline_stages = num_clc_pipeline_stages
        self.num_accum_pipeline_stages = num_accum_pipeline_stages
        self.num_output_stages = num_output_stages
        self.num_split_k = num_split_k

        var swizzles = _compute_swizzle_modes(
            self.c_type, self.output_tile_shape, AB_swapped, is_gmm
        )
        self.a_swizzle = swizzles[0]
        self.b_swizzle = swizzles[1]
        self.c_swizzle = swizzles[2]

        # Calculate scaling factor shared memory per stage
        var a_scales_smem_bytes_per_stage = (
            self.num_sf_k_tiles
            * (self.block_tile_shape[0] // SF_MN_GROUP_SIZE)
            * Self.sf_block_atom_size
            * size_of[Self.sfa_dtype]()
        )
        # Always use atom layout size for SFB SMEM — cp.async now scatters
        # into atom positions so tcgen05_cp can bulk-copy to TMEM.
        var b_scales_smem_bytes_per_stage = (
            self.num_sf_k_tiles
            * (
                align_up(Int(self.mma_shape[1]), SF_MN_GROUP_SIZE)
                // SF_MN_GROUP_SIZE
            )
            * Self.sf_block_atom_size
            * size_of[Self.sfb_dtype]()
        )

        # right now we only need 8 bytes (one barrier only for producer) but when we separate the sfb tma load and sfb tmem load, we will need 16 bytes.
        var sfb_tmem_load_mbars_size = 16
        var sf_smem_per_stage = (
            a_scales_smem_bytes_per_stage
            + b_scales_smem_bytes_per_stage
            + sfb_tmem_load_mbars_size
        )

        var max_num_pipeline_stages = _maximize_pipeline_stages[
            Self.a_type, Self.b_type, Self.c_type
        ](
            self.block_tile_shape,
            self.mma_shape,
            self.output_tile_shape,
            self.num_output_stages,
            self.num_clc_pipeline_stages,
            self.num_accum_pipeline_stages,
            sf_smem_per_stage,
            reserved_smem=reserved_smem,
        )

        if case .some(num_pipeline_stages) = num_pipeline_stages:
            assert num_pipeline_stages <= max_num_pipeline_stages, (
                "BlockScaledMatmulConfig requested num_pipeline_stages exceeds"
                " smem budget. "
            )
            self.num_pipeline_stages = num_pipeline_stages
        else:
            self.num_pipeline_stages = max_num_pipeline_stages

        # SM100 kernel only supports k grouping when num_pipeline_stages is a multiple of k_group_size.
        self.num_pipeline_stages = align_down(
            self.num_pipeline_stages, self.k_group_size
        )
        # A grouping wider than the depth allows rounds it to zero, which
        # leaves the pipeline with no stage to arm: the kernel would launch,
        # wait on a barrier nobody fills, and hang. A zero multiple passes
        # every check above, so bound it here.
        assert (
            self.num_pipeline_stages > 0
        ), "k_group_size exceeds the pipeline depth it divides"

    def with_weight_prefetch(self, depth: Int = 4, l2_depth: Int = 0) -> Self:
        """Returns this config loading up to `depth` weight k-groups before
        the PDL wait, capped by the ring, and prefetching the weights into L2
        `l2_depth` k-groups ahead of their loads.

        Args:
            depth: Most k-groups to prefetch.
            l2_depth: K-groups the L2 prefetch runs ahead; 0 disables it.

        Returns:
            The config with `prefetch_tiles_n` and `l2_prefetch_k_groups` set.
        """
        var config = self
        config.prefetch_tiles_n = min(
            depth, config.num_pipeline_stages // config.k_group_size
        )
        config.l2_prefetch_k_groups = l2_depth
        return config

    def swap_AB_type(
        self,
    ) -> BlockScaledMatmulConfig[
        Self.b_type,
        Self.a_type,
        Self.c_type,
        Self.sfb_dtype,
        Self.sfa_dtype,
        Self.transpose_b,
    ]:
        return BlockScaledMatmulConfig[
            Self.b_type,
            Self.a_type,
            Self.c_type,
            Self.sfb_dtype,
            Self.sfa_dtype,
            Self.transpose_b,
        ](
            cta_group=self.cta_group,
            mma_shape=self.mma_shape,
            cluster_shape=self.cluster_shape,
            AB_swapped=self.AB_swapped,
            num_pipeline_stages=self.num_pipeline_stages,
            num_accum_pipeline_stages=self.num_accum_pipeline_stages,
            num_clc_pipeline_stages=self.num_clc_pipeline_stages,
            block_swizzle_size=self.block_swizzle_size,
            raster_order=self.raster_order,
            k_group_size=self.k_group_size,
            num_split_k=self.num_split_k,
            scaling_kind=self.scaling_kind,
            is_small_bn=self.is_small_bn,
            register_based_epilogue=self.register_based_epilogue,
            gemm_kind=self.gemm_kind,
            prefetch_tiles_n=self.prefetch_tiles_n,
            l2_prefetch_k_groups=self.l2_prefetch_k_groups,
        )

    def write_to[W: Writer](self, mut writer: W):
        writer.write(String(t"SM100_block_scaled_{self.gemm_kind}_"))
        writer.write(self.scaling_kind, "_")
        writer.write("A_vec", self.vec_sf_size, "_")
        writer.write(Self.sfa_dtype, "_")
        writer.write("B_vec", self.vec_sf_size, "_")
        writer.write(Self.sfb_dtype, "_")
        writer.write("cpasync_sfb", "_")
        writer.write(
            "small_bn_" if self.is_small_bn else "",
        )
        _write_common_config[W, Self.a_type, Self.c_type, Self.transpose_b](
            writer,
            self.cta_group,
            self.mma_shape,
            self.cluster_shape,
            self.num_pipeline_stages,
            self.k_group_size,
            self.num_clc_pipeline_stages,
            self.num_accum_pipeline_stages,
            self.num_output_stages,
            self.output_tile_shape,
            self.AB_swapped,
            self.a_swizzle,
            self.b_swizzle,
            self.c_swizzle,
            self.block_swizzle_size,
            self.raster_order,
            self.num_split_k,
            self.register_based_epilogue,
        )

    def write_repr_to(self, mut writer: Some[Writer]):
        self.write_to(writer)

    def get_kernel_name(self) -> String:
        var name = String(t"SM100_block_scaled_{self.gemm_kind}_")
        name += String(t"{self.scaling_kind}_")
        name += _get_common_config_string[
            Self.a_type, Self.b_type, Self.c_type, Self.transpose_b
        ](
            self.cta_group,
            self.mma_shape,
            self.cluster_shape,
            self.num_pipeline_stages,
            self.k_group_size,
            self.num_clc_pipeline_stages,
            self.num_accum_pipeline_stages,
            self.num_output_stages,
            self.output_tile_shape,
            self.AB_swapped,
            self.a_swizzle,
            self.b_swizzle,
            self.c_swizzle,
            self.block_swizzle_size,
            self.raster_order,
            self.num_split_k,
            self.register_based_epilogue,
            False,
        )
        name += String(t"A_vec{self.vec_sf_size}_")
        name += String(t"{_get_dtype_name(Self.sfa_dtype)}_")
        name += String(t"B_vec{self.vec_sf_size}_")
        name += String(t"{_get_dtype_name(Self.sfb_dtype)}_")
        name += String("cpasync_sfb_" if self.is_small_bn else "")

        return name

    def __eq__(self, other: Self) -> Bool:
        """Check whether two BlockScaledMatmulConfig values are identical.

        Args:
            other: The configuration to compare with.

        Returns:
            True if every field matches.
        """
        return (
            self.cta_group == other.cta_group
            and self.mma_shape == other.mma_shape
            and self.cluster_shape == other.cluster_shape
            and self.AB_swapped == other.AB_swapped
            and self.block_swizzle_size == other.block_swizzle_size
            and self.raster_order == other.raster_order
            and self.register_based_epilogue == other.register_based_epilogue
            and self.block_tile_shape == other.block_tile_shape
            and self.num_split_k == other.num_split_k
            and self.num_pipeline_stages == other.num_pipeline_stages
            and self.num_clc_pipeline_stages == other.num_clc_pipeline_stages
            and self.num_accum_pipeline_stages
            == other.num_accum_pipeline_stages
            and self.num_output_stages == other.num_output_stages
            and self.output_tile_shape == other.output_tile_shape
            and self.a_swizzle == other.a_swizzle
            and self.b_swizzle == other.b_swizzle
            and self.c_swizzle == other.c_swizzle
            and self.k_group_size == other.k_group_size
            and self.scaling_kind == other.scaling_kind
            and self.vec_sf_size == other.vec_sf_size
            and self.num_sf_k_tiles == other.num_sf_k_tiles
            and self.is_small_bn == other.is_small_bn
            and self.gemm_kind == other.gemm_kind
            and self.prefetch_tiles_n == other.prefetch_tiles_n
            and self.l2_prefetch_k_groups == other.l2_prefetch_k_groups
            and self.num_epilogue_warpgroups == other.num_epilogue_warpgroups
        )

    def __ne__(self, other: Self) -> Bool:
        """Check whether two BlockScaledMatmulConfig values differ.

        Args:
            other: The configuration to compare with.

        Returns:
            True if any field differs.
        """
        return not self.__eq__(other)

    def __hash__[H: Hasher](self, mut hasher: H):
        """Updates hasher with the underlying bytes.

        Parameters:
            H: The hasher type.

        Args:
            hasher: The hasher instance.
        """
        self.cta_group.__hash__(hasher)
        self.mma_shape.__hash__(hasher)
        self.cluster_shape.__hash__(hasher)
        self.AB_swapped.__hash__(hasher)
        self.block_swizzle_size.__hash__(hasher)
        self.raster_order.__hash__(hasher)
        self.register_based_epilogue.__hash__(hasher)
        self.block_tile_shape.__hash__(hasher)
        self.num_split_k.__hash__(hasher)
        self.num_pipeline_stages.__hash__(hasher)
        self.num_clc_pipeline_stages.__hash__(hasher)
        self.num_accum_pipeline_stages.__hash__(hasher)
        self.num_output_stages.__hash__(hasher)
        self.output_tile_shape.__hash__(hasher)
        self.a_swizzle.__hash__(hasher)
        self.b_swizzle.__hash__(hasher)
        self.c_swizzle.__hash__(hasher)
        self.k_group_size.__hash__(hasher)
        self.scaling_kind.__hash__(hasher)
        self.vec_sf_size.__hash__(hasher)
        self.num_sf_k_tiles.__hash__(hasher)
        self.is_small_bn.__hash__(hasher)
        self.gemm_kind.__hash__(hasher)
        self.prefetch_tiles_n.__hash__(hasher)
        self.l2_prefetch_k_groups.__hash__(hasher)
        self.num_epilogue_warpgroups.__hash__(hasher)


def choose_block_scaled_config[
    a_type: DType,
    b_type: DType,
    c_type: DType,
    sfa_dtype: DType,
    sfb_dtype: DType,
    transpose_b: Bool = True,
    gemm_kind: GEMMKind = GEMMKind.GEMM,
](M: Int, N: Int, K: Int) -> BlockScaledMatmulConfig[
    a_type, b_type, c_type, sfa_dtype, sfb_dtype, transpose_b
]:
    """Select a `BlockScaledMatmulConfig` that minimizes waves per SM for the given shape.

    Parameters:
        a_type: `DType` of the A (left) operand elements; `uint8`
            indicates packed FP4; must equal `b_type`.
        b_type: `DType` of the B (right) operand elements.
        c_type: `DType` of the output matrix elements.
        sfa_dtype: `DType` of the A operand block scaling factors; must
            equal `sfb_dtype`.
        sfb_dtype: `DType` of the B operand block scaling factors; must
            equal `sfa_dtype`.
        transpose_b: Whether the B operand is stored transposed (defaults
            to `True`).
        gemm_kind: The `GEMMKind` selecting the kernel variant (defaults to
            `GEMMKind.GEMM`).

    Args:
        M: The M dimension of the matmul.
        N: The N dimension of the matmul.
        K: The K dimension of the matmul.

    Returns:
        A `BlockScaledMatmulConfig` tuned for the given problem dimensions.
    """
    comptime assert a_type == b_type, "a_type and b_type must be the same"
    comptime assert (
        sfa_dtype == sfb_dtype
    ), "sfa_dtype and sfb_dtype must be the same"

    comptime is_fp4 = a_type == .uint8

    comptime num_SMs = B200.gpu_info().sm_count
    # Nvidia mma instruction process 32B in K.
    comptime Kbytes_per_mma = 32
    # We use 128B swizzle, tile size in K is 128B over element size.
    comptime BK = 128 // size_of[a_type]()

    comptime M_pivote = 32

    var cta_group = 1 if M < M_pivote else 2
    var swapAB = True if M < M_pivote else False
    var k_group_size = 1  # maybe increased for small M later

    var mma_mn = Tuple[Int, Int](256, 256)
    var min_num_waves = Int.max

    # Traverse possible combinations of BM x MMA_N to choose the one minimizes the
    # workload per SM. The computation per SM is the flops (ignoring 2x in 2MNK)
    # timed by max number of ctas per SM i.e. number of waves.
    # We first minimize the number of waves, then use the flops to break tie.

    # For small M, swap A and B so that the small M maps to mma_n since it supports
    # a larger range than mma_m.
    if M < M_pivote:
        for bm, mma_n in product([128], range(64, align_up(M, 64) + 1, 64)):
            var num_ctas = ceildiv(M, mma_n) * ceildiv(N, bm)
            var num_waves = ceildiv(num_ctas, num_SMs)
            if num_waves < min_num_waves or (
                num_waves == min_num_waves
                and bm * mma_n < mma_mn[0] * mma_mn[1]
            ):
                min_num_waves = num_waves
                mma_mn[0] = bm
                mma_mn[1] = mma_n

    # For large M, use 2xSM mma
    else:

        @inline(.always)
        def select_mma_mn(
            M: Int, N: Int, _swapAB: Bool = False
        ) {mut min_num_waves, mut mma_mn, mut swapAB, imm}:
            var N_alignby64 = align_up(N, 64)
            var max_mma_n = min(N_alignby64, 256)
            # In practice 64x16 mma creates too many ctas and increase L2
            # load volume, ends up hurting performance.
            var min_mma_n = min(N_alignby64, 64)
            for bm in [128]:
                for mma_n in range(max_mma_n, min_mma_n - 1, -64):
                    var mma_m = bm * cta_group
                    var num_clusters = ceildiv(M, mma_m) * ceildiv(N, mma_n)
                    var num_waves = ceildiv(num_clusters, num_SMs // cta_group)
                    if num_waves > min_num_waves:
                        break
                    elif num_waves < min_num_waves or (
                        num_waves == min_num_waves
                        and mma_m * mma_n < mma_mn[0] * mma_mn[1]
                    ):
                        min_num_waves = num_waves
                        mma_mn[0] = mma_m
                        mma_mn[1] = mma_n
                        swapAB = _swapAB

        # Swap AB may work better for M = 192 and not-multiple-of-128 values.
        # Capture and update min_num_waves, mma_mn
        select_mma_mn(M, N)
        select_mma_mn(N, M, True)

    # For small mmas, we group multiple tiles per tma-mma synchronization.
    var output_block_size = (mma_mn[0] // cta_group) * mma_mn[1]
    var num_k_iters = ceildiv(K // 2, BK) if is_fp4 else ceildiv(K, BK)
    if output_block_size <= 64 * 96 and num_k_iters % 2 == 0:
        k_group_size = 2
    # For very small mmas we can group more aggressively.
    if output_block_size <= 64 * 16 and num_k_iters % 4 == 0:
        k_group_size = 4

    var min_load_volume = Int.max
    var optimal_block_swizzle_size = 0

    # Tile waves when there are >= 4 waves. In theory it should be >=2, but let's
    # be conservative.
    if min_num_waves >= 4:
        # Represent the load volume by
        #    BM * num_ctas_per_wave_m + MMA_N * num_ctas_per_wave_N
        # Use MMA_N because cta_group = 2, 2 ctas cover entire MMA_N. cta_group = 1
        # has BN = MMA_N.
        # Traverse the tile sizes to find min load volume per wave.
        # TODO: consider the L2 resue across waves. # spellchecker:disable-line
        var BM = mma_mn[0] // cta_group
        for tile_size in [1, 2, 4, 8]:
            var num_ctas_m = ceildiv(M, BM)
            # When tile_size is small, it's possible that a wave has more ctas
            # then num_ctas_m * tile_size and num_ctas_per_wave_m > num_ctas_m.
            # The ctas mapping will "wrap around" and include following tile_sizes.
            var num_ctas_per_wave_m = ceildiv(num_SMs, tile_size)
            var num_ctas_per_wave_n = tile_size * ceildiv(
                num_ctas_per_wave_m, num_ctas_m
            )
            num_ctas_per_wave_m = min(num_ctas_per_wave_m, num_ctas_m)
            var load_volume_per_wave = (
                num_ctas_per_wave_m * BM + num_ctas_per_wave_n * mma_mn[1]
            )
            if load_volume_per_wave < min_load_volume:
                min_load_volume = load_volume_per_wave
                optimal_block_swizzle_size = tile_size

    # TODO: evaluate the comment's perf impact
    # var num_clc_pipeline_stages: Int = Int(min(min_num_waves-1, 2))
    var num_clc_pipeline_stages = 0 if min_num_waves == 1 else 2

    var num_accum_pipeline_stages = 2 if mma_mn[1] <= 128 else 1

    # `a_type == b_type` is asserted above, so this can never see the mixed
    # W4A8 pair -- it reads B's dtype only to stay on the shared mapping.
    comptime scaling_kind = block_scaled_umma_kind[a_type, b_type, sfa_dtype]()

    return BlockScaledMatmulConfig[
        a_type, b_type, c_type, sfa_dtype, sfb_dtype, transpose_b
    ](
        scaling_kind=scaling_kind,
        mma_shape=(mma_mn[0], mma_mn[1], Kbytes_per_mma // size_of[a_type]()),
        cta_group=cta_group,
        cluster_shape=(cta_group, 1, 1),
        AB_swapped=swapAB,
        block_swizzle_size=optimal_block_swizzle_size,
        num_accum_pipeline_stages=num_accum_pipeline_stages,
        num_clc_pipeline_stages=num_clc_pipeline_stages,
        k_group_size=k_group_size,
        gemm_kind=gemm_kind,
    )


comptime BLOCK_SCALED_CONFIGS_MAX_M = 8192
"""The largest M that `build_block_scaled_configs` sweeps."""


def build_block_scaled_configs[
    a_type: DType,
    b_type: DType,
    c_type: DType,
    sfa_dtype: DType,
    sfb_dtype: DType,
    N: Int,
    K: Int,
    transpose_b: Bool = True,
]() -> Set[
    BlockScaledMatmulConfig[
        a_type, b_type, c_type, sfa_dtype, sfb_dtype, transpose_b
    ]
]:
    """Build a set of `BlockScaledMatmulConfig` instances by sweeping M from 8 to 8192.

    Parameters:
        a_type: `DType` of the A (left) operand elements.
        b_type: `DType` of the B (right) operand elements.
        c_type: `DType` of the output matrix elements.
        sfa_dtype: `DType` of the A operand block scaling factors.
        sfb_dtype: `DType` of the B operand block scaling factors.
        N: The N dimension (output columns) of the matmul.
        K: The K dimension (contraction axis) of the matmul.
        transpose_b: Whether the B operand is stored transposed (defaults to
            `True`).

    Returns:
        A set of unique `BlockScaledMatmulConfig` instances covering the swept M range.
    """
    comptime config_t = BlockScaledMatmulConfig[
        a_type, b_type, c_type, sfa_dtype, sfb_dtype, transpose_b
    ]

    var set = Set[config_t]()

    # Enumerate only MMA tiles the kernel accepts (its tile `constrained[]`):
    # one unsupported tile in this comptime-instantiated set fails the whole
    # compile; a shape with no matching config falls through to vendor.
    def _kernel_supported(cfg: config_t) {} -> Bool:
        var mma_m_ok = Int(cfg.mma_shape[0]) == (
            256 if cfg.cta_group == 2 else 128
        )
        return mma_m_ok and Int(cfg.mma_shape[1]) in (64, 128, 192, 256)

    for m in range(8, 128, 8):  # [8, 128]
        var config = choose_block_scaled_config[
            a_type, b_type, c_type, sfa_dtype, sfb_dtype, transpose_b
        ](m, N, K)
        if _kernel_supported(config) and config not in set:
            set.add(config)

    for m in range(128, BLOCK_SCALED_CONFIGS_MAX_M + 1, 64):
        var config = choose_block_scaled_config[
            a_type, b_type, c_type, sfa_dtype, sfb_dtype, transpose_b
        ](m, N, K)
        if _kernel_supported(config) and config not in set:
            set.add(config)

    return set^


def default_matmul_config_bf16_fp8[
    a_type: DType,
    b_type: DType,
    c_type: DType,
    transpose_b: Bool = True,
    cta_group: Int = 2,
    gemm_kind: GEMMKind = GEMMKind.GEMM,
    has_epilogue_tensor: Bool = False,
]() -> MatmulConfig[a_type, b_type, c_type, transpose_b]:
    """Return a default `MatmulConfig` for bf16-output FP8 matmul kernels.

    Parameters:
        a_type: `DType` of the A (left) operand elements; must equal
            `b_type`.
        b_type: `DType` of the B (right) operand elements.
        c_type: `DType` of the output matrix elements.
        transpose_b: Whether the B operand is stored transposed (defaults
            to `True`).
        cta_group: CTA group size, 1 or 2, setting the number of CTAs
            cooperating per MMA (defaults to 2).
        gemm_kind: The `GEMMKind` selecting the kernel variant (defaults
            to `GEMMKind.GEMM`).
        has_epilogue_tensor: Whether the kernel uses a TMA epilogue load
            for an epilogue tensor (defaults to `False`).

    Returns:
        A `MatmulConfig` with a 128x128 block tile and default pipeline stages.
    """
    # Nvidia mma instruction process 32B in K.
    comptime Kbytes_per_mma = 32

    comptime MMA_K = 32 // size_of[a_type]()
    comptime BK = TensorMapSwizzle.SWIZZLE_128B.bytes() // size_of[a_type]()

    comptime block_tile_shape = (128, 128, BK)
    comptime umma_shape = (
        block_tile_shape[0] * cta_group,
        block_tile_shape[1] * cta_group,
        MMA_K,
    )

    return MatmulConfig[a_type, b_type, c_type, transpose_b](
        mma_shape=(
            umma_shape[0],
            umma_shape[1],
            Kbytes_per_mma // size_of[a_type](),
        ),
        cta_group=cta_group,
        cluster_shape=(cta_group, 1, 1),
        AB_swapped=False,
        block_swizzle_size=0,
        num_accum_pipeline_stages=2,
        num_clc_pipeline_stages=2,
        k_group_size=1,
        gemm_kind=gemm_kind,
        use_tma_epilogue_load=has_epilogue_tensor,
    )
