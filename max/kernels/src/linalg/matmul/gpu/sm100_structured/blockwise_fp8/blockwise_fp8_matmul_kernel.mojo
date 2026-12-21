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

"""Blockwise FP8 SM100 matmul kernel - Structured kernel with register accumulation.

Unlike standard SM100 matmul which accumulates in TMEM, blockwise FP8 applies
scaling factors per-K-iteration in CUDA cores, accumulating in registers.

Architecture:
- Load warp: TMA loads A, B, and A-scales into SMEM
- MMA warp: Standard MMA operations (partial results to TMEM)
- Epilogue warp: Per-K TMEM read → scale → register accumulate → final output

Key differences from standard/block-scaled kernels:
- Uses MmaOpSM100_SS (not block-scaled MMA)
- A-scales loaded via TMA, B-scales from global memory
- BlockwiseFP8Accumulator for register-based K-loop accumulation
- BlockwiseFP8TileWriter for final register → SMEM → GMEM flow
"""

from std.sys import size_of

from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.memory import MutOpaquePointer

from max.gpu import WARP_SIZE
from max.gpu.primitives.cluster import (
    cluster_sync,
    elect_one_sync,
)
from max.gpu.memory import (
    external_memory,
    fence_mbarrier_init,
)
from max.gpu.compute.arch.mma_nvidia_sm100 import *
from max.gpu.primitives.grid_controls import (
    PDLLevel,
    launch_dependent_grids,
    wait_on_dependent_grids,
)
from max.gpu.sync import named_barrier
from max.gpu.compute.arch.tcgen05 import *
from layout import (
    Coord,
    DefaultEngine,
    TensorLayout,
    TensorEngine,
    TileTensor,
)
from layout.layout import row_major as tt_row_major

from std.utils.static_tuple import StaticTuple

from linalg.arch.sm100 import MmaOpSM100_SS
from ..structured_kernels.config import MatmulConfig, OutputPipelineConfig

# Structured kernel imports
from structured_kernels.kernel_common import (
    WarpRole,
    KernelContext,
    compute_tma_tile_dims,
    compute_clc_barrier_counts,
    compute_accum_barrier_counts,
    compute_input_consumer_count,
    init_core_barriers,
    init_clc_barriers,
)
from .blockwise_fp8_smem import BlockwiseFP8Smem
from ..structured_kernels.tile_pipeline import (
    InputTilePipeline,
    InputProducerStage,
    InputConsumerStage,
    MbarPtr,
)
from structured_kernels.tile_types import (
    TmaOpType,
    static_row_major,
)
from ..structured_kernels.tile_pipeline import BlockwiseFP8TilePayload
from ..structured_kernels.tile_scheduler import (
    TileScheduler as StructuredTileScheduler,
)
from ..structured_kernels.tile_loader import TileLoader, ScalesLoader
from ..structured_kernels.tmem import (
    TmemAllocation,
    TmemTensor,
    TmemDeallocBarrier,
)
from ..structured_kernels.warp_context import (
    MmaWarpContext,
    EpilogueWarpContext,
    MmaWarp,
    EpilogueWarp,
)
from ..structured_kernels.tile_pipeline import OutputTilePipeline

# Blockwise FP8 specific components
from .blockwise_fp8_accumulator import (
    BlockwiseFP8Accumulator,
    BlockwiseFP8BScales,
    BlockwiseFP8SwapAccumulator,
    get_accumulator_dims,
    is_lower_fragment_required,
)
from .blockwise_fp8_output_writer import BlockwiseFP8TileWriter


# =============================================================================
# SwapOutput - the swap-AB tile's output argument
# =============================================================================


struct SwapOutput[c_type: DType](DevicePassable, TrivialRegisterPassable):
    """Base pointer of row-major C for the swap-AB epilogue's direct stores.

    Parameters:
        c_type: Element type of C.
    """

    comptime device_type: AnyType = Self

    var ptr: MutPointer[Scalar[Self.c_type], MutUnsafeUntrackedOrigin]

    @inline(.always)
    def __init__(
        out self, ptr: MutPointer[Scalar[Self.c_type], MutUnsafeUntrackedOrigin]
    ):
        self.ptr = ptr

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode_fields[Self](self, target)

    @staticmethod
    def get_type_name() -> String:
        return String(t"SwapOutput[{Self.c_type}]")


# =============================================================================
# BlackwellBlockwiseFP8MatmulKernel - Structured blockwise FP8 matmul kernel
# =============================================================================


struct BlackwellBlockwiseFP8MatmulKernel[
    # Core types
    a_type: DType,
    b_type: DType,
    c_type: DType,
    a_scales_type: DType,
    b_scales_type: DType,
    # B-scales layout (new TensorLayout for shape constants)
    b_scales_layout: TensorLayout,
    # Configuration
    transpose_b: Bool,
    config: MatmulConfig[a_type, b_type, c_type, transpose_b],
    # Cluster shape (for LLVM metadata)
    cluster_shape: Coord[Int, Int, Int] = Coord[Int, Int, Int](1, 1, 1),
    # B-scale N-direction block size (independent of BK_kernel).
    n_scale_granularity: Int = 128,
    b_scales_engine: TensorEngine = DefaultEngine[element_width=1],
    pdl_level: PDLLevel = PDLLevel(),
    swap_ab: Bool = False,
]:
    """Blockwise FP8 matmul kernel with register-based accumulation.

    This kernel implements per-K-iteration scaling in CUDA cores:
    1. Load warp: TMA loads A, B, A-scales to SMEM
    2. MMA warp: Standard MMA (partial to TMEM)
    3. Epilogue warp: TMEM read → scale → register accumulate → output

    Parameters:
        a_type: Element type of the A matrix tiles.
        b_type: Element type of the B matrix tiles.
        c_type: Element type of the C output matrix tiles.
        a_scales_type: A-scales element type (must equal `b_scales_type`).
        b_scales_type: B-scales element type (must equal `a_scales_type`).
        b_scales_layout: Memory layout of the B-scales tensor.
        transpose_b: Whether B is stored transposed (must be `True`).
        config: Matmul tile, MMA, pipeline, and cluster configuration.
        cluster_shape: CTA cluster shape `(x, y, z)` for LLVM metadata
            (defaults to `(1, 1, 1)`).
        n_scale_granularity: B-scales N-direction block size in elements
            (defaults to 128).
        b_scales_engine: Engine of the B-scales `TileTensor`.
        pdl_level: Programmatic dependent launch level. Above `PDLLevel.OFF`
            the load warp waits for the predecessor grid immediately before
            its first TMA load of the activations and the A-scales (with
            `swap_ab`, after the weight loads of its first
            `weight_groups_ahead` groups), and the MMA warp releases
            dependent grids once its main loop is done (defaults to
            `PDLLevel.OVERLAP_AT_BEGINNING`).
        swap_ab: The MMA's A operand is the weight (`b`) and its B operand
            the activation (`a`), so a decode-sized M sits on UMMA N and the
            tile computes C^T; the epilogue stores it transposed.
    """

    # ========== Derived Constants (from config) ==========

    comptime BM = Self.config.block_tile_shape[0]
    comptime BN = Self.config.block_tile_shape[1]
    comptime BK = Self.config.block_tile_shape[2]

    comptime MMA_M = Self.config.mma_shape[0]
    comptime MMA_N = Self.config.mma_shape[1]
    comptime MMA_K = Self.config.mma_shape[2]

    comptime OutputM = Self.config.output_tile_shape[0]
    comptime OutputN = Self.config.output_tile_shape[1]

    comptime accum_type = DType.float32
    comptime cta_group = Self.config.cta_group

    comptime CLUSTER_M: Int = Self.config.cluster_shape[0]
    comptime CLUSTER_N: Int = Self.config.cluster_shape[1]
    comptime CLUSTER_SIZE = Self.CLUSTER_M * Self.CLUSTER_N

    # ========== Thread/Warp Organization ==========

    comptime num_output_warps = 4
    comptime SCHEDULER_THREADS = WARP_SIZE
    comptime TMA_LOAD_THREADS = WARP_SIZE
    comptime MMA_THREADS = WARP_SIZE
    comptime EPILOGUE_THREADS = Self.num_output_warps * WARP_SIZE

    comptime NUM_THREADS = (
        Self.SCHEDULER_THREADS
        + Self.TMA_LOAD_THREADS
        + Self.MMA_THREADS
        + Self.EPILOGUE_THREADS
    )

    # ========== Pipeline Configuration ==========

    comptime num_pipeline_stages = Self.config.num_pipeline_stages
    comptime num_group_pipeline_stages = Self.num_pipeline_stages // Self.config.k_group_size
    comptime num_clc_pipeline_stages: Int = Self.config.num_clc_pipeline_stages
    # Swap-AB groups whose weights load before the PDL wait. A deeper
    # prefetch delays the first activation load once the wait clears.
    comptime weight_groups_ahead = 1
    comptime num_accum_pipeline_stages = Self.config.num_accum_pipeline_stages
    comptime num_output_stages = Self.config.num_output_stages

    # TMEM configuration — divide all 512 columns evenly among accum stages.
    comptime NUM_TMEM_COLS = 512
    comptime stage_stride_cols = Self.NUM_TMEM_COLS // Self.config.num_accum_pipeline_stages

    # Output pipeline config (bundles accum stages, stride, and cta_group)
    comptime opc = OutputPipelineConfig(
        Self.num_accum_pipeline_stages,
        Self.stage_stride_cols,
        Self.cta_group,
    )

    # ========== Barrier Arrival Counts ==========

    comptime _clc_barrier_counts = compute_clc_barrier_counts[
        Self.SCHEDULER_THREADS,
        Self.TMA_LOAD_THREADS,
        Self.MMA_THREADS,
        Self.EPILOGUE_THREADS,
        Self.CLUSTER_SIZE,
        Self.cta_group,
    ]()
    comptime clc_producer_arv_count = Self._clc_barrier_counts[0]
    comptime clc_consumer_arv_count = Self._clc_barrier_counts[1]
    comptime clc_throttle_producer_arv_count = Self._clc_barrier_counts[2]
    comptime clc_throttle_consumer_arv_count = Self._clc_barrier_counts[3]

    comptime _accum_barrier_counts = compute_accum_barrier_counts[
        Self.EPILOGUE_THREADS, Self.cta_group
    ]()
    comptime accum_pipeline_producer_arv_count = Self._accum_barrier_counts[0]
    comptime accum_pipeline_consumer_arv_count = Self._accum_barrier_counts[1]

    # ========== TMA Load Size Constants ==========
    comptime a_expected_bytes = Self.BM * Self.BK * size_of[Self.a_type]()
    comptime b_expected_bytes = Self.BN * Self.BK * size_of[Self.b_type]()
    comptime a_scales_expected_bytes = Self.BM * size_of[Self.a_scales_type]()
    comptime input_expected_bytes = (
        Self.cta_group
        * Self.config.k_group_size
        * (
            Self.a_expected_bytes
            + Self.b_expected_bytes
            + Self.a_scales_expected_bytes
        )
    )

    # ========== TMA Layouts (computed from config, new Layout types) ==========

    comptime _tma_tile_dims = compute_tma_tile_dims[
        Self.BM,
        Self.BN,
        Self.MMA_M,
        Self.OutputM,
        Self.CLUSTER_M,
        Self.CLUSTER_N,
        Self.cta_group,
    ]()
    comptime a_tile_dim0 = Self._tma_tile_dims[0]
    comptime b_tile_dim0 = Self._tma_tile_dims[1]
    comptime a_swizzle_elems = Self.config.a_swizzle.bytes() // size_of[
        Self.a_type
    ]()
    comptime b_swizzle_elems = Self.config.b_swizzle.bytes() // size_of[
        Self.b_type
    ]()
    comptime c_swizzle_elems = Self.config.c_swizzle.bytes() // size_of[
        Self.c_type
    ]()

    # C tile shape depends on MMA shape and cta_group
    comptime c_tile_dim0 = Self._tma_tile_dims[2]

    comptime ATileLayout = static_row_major[Self.a_tile_dim0, Self.BK]
    comptime ADescLayout = static_row_major[
        Self.a_tile_dim0, Self.a_swizzle_elems
    ]
    comptime BTileLayout = static_row_major[Self.b_tile_dim0, Self.BK]
    comptime BDescLayout = static_row_major[
        Self.b_tile_dim0, Self.b_swizzle_elems
    ]
    comptime CTileLayout = static_row_major[Self.c_tile_dim0, Self.OutputN]
    comptime CDescLayout = static_row_major[
        Self.c_tile_dim0, Self.c_swizzle_elems
    ]
    comptime AScalesLayout = static_row_major[1, Self.BM]

    # TMA load size constants (from desc layout dimensions)
    comptime a_tma_load_size = Self.a_tile_dim0 * Self.a_swizzle_elems
    comptime b_tma_load_size = Self.b_tile_dim0 * Self.b_swizzle_elems
    comptime a_tma_rows = Self.a_tile_dim0
    comptime b_tma_rows = Self.b_tile_dim0

    # TMA operation types (derived from new Layout types)
    comptime CTmaOp = TmaOpType[Self.c_type, Self.CTileLayout, Self.CDescLayout]

    # B-scales TileTensor type
    comptime BScalesTile = TileTensor[
        Self.b_scales_type,
        Self.b_scales_layout,
        ImmAnyOrigin,
        Engine=Self.b_scales_engine,
    ]

    # ========== Shared Memory Type ==========
    comptime SmemType = BlockwiseFP8Smem[
        Self.a_type,
        Self.b_type,
        Self.c_type,
        Self.a_scales_type,
        Self.transpose_b,
        config=Self.config,
    ]

    # ========== MMA Operation Type ==========
    # Standard MMA (not block-scaled) - scaling applied in CUDA cores
    comptime MmaOp = MmaOpSM100_SS[
        Self.c_type,
        Self.a_type,
        Self.b_type,
        Self.config.block_tile_shape,
        (
            Self.config.mma_shape[0],
            Self.config.mma_shape[1],
            Self.config.mma_shape[2],
        ),
        accum_type=Self.accum_type,
        cta_group=Self.cta_group,
        cluster_shape=Self.config.cluster_shape,
        a_swizzle=Self.config.a_swizzle,
        b_swizzle=Self.config.b_swizzle,
        transpose_b=Self.transpose_b,
    ]

    # ========== Kernel Context Type ==========
    comptime Context = KernelContext[
        Self.num_clc_pipeline_stages,
        Self.cta_group,
        Self.CLUSTER_M,
        Self.CLUSTER_N,
    ]

    # ========== Tile Scheduler Type ==========
    comptime Scheduler = StructuredTileScheduler[
        num_stages=Self.num_clc_pipeline_stages,
        cluster_shape=Self.config.cluster_shape,
        block_swizzle_size=Self.config.block_swizzle_size,
        rasterize_order=Self.config.raster_order,
    ]

    # ========== Tile Pipeline Type ==========
    # TileTensor-native payload - tiles passed directly to TMA/MMA
    comptime TilePayload = BlockwiseFP8TilePayload[
        Self.a_type,
        Self.b_type,
        Self.a_scales_type,
        (Self.SmemType.Core.BM, Self.SmemType.Core.BK),  # A tile shape
        (Self.SmemType.Core.BN, Self.SmemType.Core.BK),  # B tile shape
        (1, Self.SmemType.Core.BM),  # A-scales shape
        Self.SmemType.Core.num_pipeline_stages,
    ]
    comptime InputTilePipeline = InputTilePipeline[
        Self.TilePayload,
        Self.SmemType.Core.num_group_pipeline_stages,
        Self.config.k_group_size,
    ]

    # ========== TMA Operation Types (for run() params) ==========
    comptime ATmaOp = TmaOpType[Self.a_type, Self.ATileLayout, Self.ADescLayout]
    comptime BTmaOp = TmaOpType[Self.b_type, Self.BTileLayout, Self.BDescLayout]
    comptime AScalesTmaOp = TmaOpType[
        Self.a_scales_type, Self.AScalesLayout, Self.AScalesLayout
    ]

    # ========== TMEM Types ==========
    comptime Tmem = TmemAllocation[Self.opc.cta_group]
    comptime TmemDealloc = TmemDeallocBarrier[Self.opc.cta_group]

    # Layout-parameterized TMEM tensor for typed accumulator access
    comptime tmem_accum_layout = tt_row_major[Self.MMA_M, Self.MMA_N]()
    comptime AccumTensor = TmemTensor[
        Self.accum_type,
        type_of(Self.tmem_accum_layout),
        Self.tmem_accum_layout,
        cta_group=Self.cta_group,
    ]

    # ========== Output Pipeline Type ==========
    comptime OutputPipeline = OutputTilePipeline[Self.opc]

    # ========== Warp Context Types ==========
    comptime MmaCtx = MmaWarpContext[
        Self.opc,
        Self.MMA_THREADS,
        Self.EPILOGUE_THREADS,
    ]

    comptime EpilogueCtx = EpilogueWarpContext[
        Self.opc,
        Self.MMA_THREADS,
        Self.EPILOGUE_THREADS,
    ]

    # Linear type handles (flat code structure, compiler-enforced cleanup)
    comptime MmaHandle = MmaWarp[
        Self.opc,
        Self.MMA_THREADS,
        Self.EPILOGUE_THREADS,
    ]

    comptime EpilogueHandle = EpilogueWarp[
        Self.opc,
        Self.MMA_THREADS,
        Self.EPILOGUE_THREADS,
    ]

    # ========== Accumulator Type ==========
    comptime is_lower_required = is_lower_fragment_required[
        Self.cta_group, Self.config.block_tile_shape
    ]()

    comptime accum_dims = get_accumulator_dims[
        c_smem_dim1=Self.OutputN,
        block_tile_shape=Self.config.block_tile_shape,
        mma_shape=(
            Self.config.mma_shape[0],
            Self.config.mma_shape[1],
            Self.config.mma_shape[2],
        ),
        cta_group=Self.cta_group,
    ]()

    comptime SwapAccumulator = BlockwiseFP8SwapAccumulator[
        Self.accum_type, Self.MMA_M, Self.MMA_N, Self.CLUSTER_SIZE
    ]
    # With swap_ab a tile's B scale is the weight rows' (BM of them).
    comptime SwapBScales = BlockwiseFP8BScales[
        Self.accum_type, Self.BM, Self.n_scale_granularity
    ]

    comptime Accumulator = BlockwiseFP8Accumulator[
        Self.accum_type,
        Self.accum_dims[0],
        Self.accum_dims[1],
        Self.is_lower_required,
        Self.config.block_tile_shape,
        (
            Self.config.mma_shape[0],
            Self.config.mma_shape[1],
            Self.config.mma_shape[2],
        ),
        Self.CLUSTER_SIZE,
        Self.n_scale_granularity,
    ]

    # ========== Output Writer Type ==========
    comptime TileWriterType = BlockwiseFP8TileWriter[
        Self.c_type,
        Self.OutputM,
        Self.OutputN,
        Self.accum_type,
        Self.accum_dims[0],
        Self.accum_dims[1],
        block_tile_shape=Self.config.block_tile_shape,
        mma_shape=(
            Self.config.mma_shape[0],
            Self.config.mma_shape[1],
            Self.config.mma_shape[2],
        ),
        is_lower_frag_required=Self.is_lower_required,
        cta_group=Self.cta_group,
        num_output_stages=Self.num_output_stages,
        num_output_warps=Self.num_output_warps,
        c_swizzle=Self.config.c_swizzle,
    ]

    # ========== Load Input Tiles ==========

    @staticmethod
    @inline(.always)
    def load_input_tiles[
        a_tma_origin: ImmOrigin,
        b_tma_origin: ImmOrigin,
        a_scales_tma_origin: ImmOrigin,
        tiles_origin: MutOrigin,
        //,
    ](
        a_loader: TileLoader[
            a_tma_origin,
            Self.a_type,
            Self.ATileLayout,
            Self.ADescLayout,
            cta_group=Self.cta_group,
        ],
        b_loader: TileLoader[
            b_tma_origin,
            Self.b_type,
            Self.BTileLayout,
            Self.BDescLayout,
            cta_group=Self.cta_group,
        ],
        a_scales_loader: ScalesLoader[
            a_scales_tma_origin,
            Self.a_scales_type,
            Self.AScalesLayout,
            cta_group=Self.cta_group,
        ],
        tiles: InputProducerStage[
            tiles_origin,
            Self.TilePayload,
            Self.SmemType.Core.num_group_pipeline_stages,
            Self.config.k_group_size,
        ],
        peer_cta_coord: Tuple[Int, Int, Int],
        work_tile_coord: Tuple[Int, Int],
        iter_idx: Int,
        elect_one_cta: Bool,
    ):
        """Load A, B, and A-scales tiles using TMA.

        Parameters:
            a_tma_origin: Immutable origin of the A TMA descriptor (inferred).
            b_tma_origin: Immutable origin of the B TMA descriptor (inferred).
            a_scales_tma_origin: Immutable origin of A-scales TMA descriptor
                (inferred).
            tiles_origin: Mutable origin of the producer tiles (inferred).

        Args:
            a_loader: TileLoader for A matrix.
            b_loader: TileLoader for B matrix.
            a_scales_loader: ScalesLoader for A-scales.
            tiles: InputProducerStage context with encapsulated tile access.
            peer_cta_coord: Peer CTA coordinates for multicast.
            work_tile_coord: Current work tile M/N coordinates.
            iter_idx: Index of the group of `k_group_size` K tiles.
            elect_one_cta: Whether this is the elected CTA in the cluster.
        """
        Self.load_group_tiles[weights=True, activations=True](
            a_loader,
            b_loader,
            a_scales_loader,
            tiles.payload(),
            tiles.stage(),
            tiles.barrier(),
            peer_cta_coord,
            work_tile_coord,
            iter_idx,
            elect_one_cta,
        )

    @staticmethod
    @inline(.always)
    def load_group_tiles[
        a_tma_origin: ImmOrigin,
        b_tma_origin: ImmOrigin,
        a_scales_tma_origin: ImmOrigin,
        //,
        *,
        weights: Bool,
        activations: Bool,
    ](
        a_loader: TileLoader[
            a_tma_origin,
            Self.a_type,
            Self.ATileLayout,
            Self.ADescLayout,
            cta_group=Self.cta_group,
        ],
        b_loader: TileLoader[
            b_tma_origin,
            Self.b_type,
            Self.BTileLayout,
            Self.BDescLayout,
            cta_group=Self.cta_group,
        ],
        a_scales_loader: ScalesLoader[
            a_scales_tma_origin,
            Self.a_scales_type,
            Self.AScalesLayout,
            cta_group=Self.cta_group,
        ],
        payload: Self.TilePayload,
        stage: UInt32,
        barrier: MbarPtr,
        peer_cta_coord: Tuple[Int, Int, Int],
        work_tile_coord: Tuple[Int, Int],
        iter_idx: Int,
        elect_one_cta: Bool,
    ):
        """Load the weight tiles, the activation tiles, or both, of one stage.

        The weights are the MMA's A operand with `swap_ab` and its B operand
        otherwise; the activations are the other operand and the A-scales.
        The call that loads the weights sets the stage's expected bytes for
        all three, so a stage split around the PDL wait (weights first)
        completes only when the activation loads land.

        Parameters:
            a_tma_origin: Immutable origin of the A TMA descriptor (inferred).
            b_tma_origin: Immutable origin of the B TMA descriptor (inferred).
            a_scales_tma_origin: Immutable origin of A-scales TMA descriptor
                (inferred).
            weights: Whether to load the weight tiles and set the stage's
                expected bytes.
            activations: Whether to load the activation tiles and A-scales.

        Args:
            a_loader: TileLoader for A matrix.
            b_loader: TileLoader for B matrix.
            a_scales_loader: ScalesLoader for A-scales.
            payload: The input pipeline's tile payload.
            stage: Index of the acquired stage.
            barrier: The stage's full barrier.
            peer_cta_coord: Peer CTA coordinates for multicast.
            work_tile_coord: Current work tile M/N coordinates.
            iter_idx: Index of the group of `k_group_size` K tiles.
            elect_one_cta: Whether this is the elected CTA in the cluster.
        """
        comptime load_a = weights if Self.swap_ab else activations
        comptime load_b = activations if Self.swap_ab else weights

        var peer_rank_n = peer_cta_coord[0]
        var peer_rank_m = peer_cta_coord[1]
        var peer_m_rank = peer_cta_coord[2]

        var a_gmem_m_coord = (
            peer_m_rank * Self.a_tma_rows + work_tile_coord[0] * Self.BM
        )
        var b_gmem_n_coord = (
            peer_rank_m * Self.b_tma_rows
            + peer_rank_n * Self.BN
            + work_tile_coord[1] * Self.MMA_N
        )

        if elect_one_sync():
            comptime if weights:
                if elect_one_cta:
                    barrier[0].expect_bytes(Int32(Self.input_expected_bytes))

            comptime for jj in range(Self.config.k_group_size):
                var k_tile = iter_idx * Self.config.k_group_size + jj

                # Get tiles as TileTensor (native SMEM storage)
                var a_tile, b_tile, a_scales_tile = payload.get_tile[
                    Self.config.k_group_size
                ](stage, jj)

                # Load A, B, and A-scales via TMA, each into this peer CTA's
                # slice of the tile.
                comptime if load_a:
                    var a_peer_tile = type_of(a_tile)(
                        a_tile._storage.unsafe_offset(
                            peer_m_rank * Self.a_tma_load_size
                        ),
                        a_tile.layout,
                    )
                    a_loader.load(
                        a_peer_tile,
                        barrier[0],
                        k_tile * Self.BK,
                        a_gmem_m_coord,
                    )
                comptime if load_b:
                    var b_peer_tile = type_of(b_tile)(
                        b_tile._storage.unsafe_offset(
                            peer_rank_m * Self.b_tma_load_size
                        ),
                        b_tile.layout,
                    )
                    b_loader.load(
                        b_peer_tile,
                        barrier[0],
                        k_tile * Self.BK,
                        b_gmem_n_coord,
                    )
                # A-scales follow the activation rows: tile M, or with
                # swap_ab the tile's UMMA N.
                comptime if activations:
                    a_scales_loader.load(
                        a_scales_tile,
                        barrier[0],
                        work_tile_coord[1]
                        * Self.MMA_N if Self.swap_ab else work_tile_coord[0]
                        * Self.BM,
                        k_tile,
                    )

    # ========== MMA Operation ==========

    @staticmethod
    @inline(.always)
    def mma[
        tiles_origin: MutOrigin,
        //,
    ](
        tiles: InputConsumerStage[
            tiles_origin,
            Self.TilePayload,
            Self.SmemType.Core.num_group_pipeline_stages,
            Self.config.k_group_size,
        ],
        mma_op: Self.MmaOp,
        accum_tensor: Self.AccumTensor,
    ):
        """Execute standard MMA operations (partial results to TMEM).

        For blockwise FP8, each K iteration writes a fresh partial to TMEM.
        The epilogue accumulates across K in registers, not TMEM.
        Therefore init_c is always True (unlike standard matmul).

        Parameters:
            tiles_origin: Mutable origin of the consumer tiles (inferred).

        Args:
            tiles: Input consumer stage with A, B, A-scales tiles.
            mma_op: The MMA operator.
            accum_tensor: Typed TMEM tensor view for the accumulator stage.
        """
        if elect_one_sync():
            # Loop through k_group_size tiles (typically 1)
            for jj in range(Self.config.k_group_size):
                # Get tiles as TileTensor (native SMEM storage)
                var a_tile, b_tile, _ = tiles.payload().get_tile[
                    Self.config.k_group_size
                ](tiles.stage(), jj)

                # Blockwise FP8: always init_c=True since epilogue accumulates
                # in registers, not TMEM. Each K tile of a group writes its
                # own partial, MMA_N columns apart.
                mma_op.mma(
                    a_tile,
                    b_tile,
                    UInt32(accum_tensor.offset() + jj * Self.MMA_N),
                    init_c=True,
                )

            mma_op.commit(tiles.mbar())

    # ========== Compile-Time Validation ==========

    @staticmethod
    def validate_config():
        """Validate configuration constraints at compile time."""
        comptime assert Self.transpose_b, "Only support transposed B"
        comptime assert (
            Self.a_scales_type == Self.b_scales_type
        ), "a_scales_type and b_scales_type must match"
        comptime assert Self.cta_group in (
            1,
            2,
        ), "Only support cta_group == 1 or 2"
        comptime assert Self.BK in (64, 128), "Only support BK in (64, 128)"
        comptime assert not Self.swap_ab or (
            Self.cta_group == 1
            and Self.CLUSTER_SIZE == 1
            and Self.MMA_M in (64, 128)
            and Self.MMA_N % 8 == 0
            and Self.MMA_N <= 64
            and Self.n_scale_granularity % Self.BM == 0
        ), (
            "swap_ab needs a 1-SM {64, 128} x {8, 16, ..., 64} tile inside one"
            " B-scale block"
        )
        comptime assert Self.config.k_group_size == 1 or (
            Self.swap_ab
            and Self.config.k_group_size * Self.MMA_N <= Self.stage_stride_cols
        ), "K-tile groups need swap_ab and a TMEM stage per group"
        # The weights-ahead loads step through these stages before the PDL
        # wait; a stage reused there waits on an MMA that needs the
        # activations loaded after the wait, so the load warp hangs.
        comptime assert (
            Self.weight_groups_ahead <= Self.num_group_pipeline_stages
        ), "weight_groups_ahead must fit in one ring of group stages"

    # ========== Static Helper Methods ==========

    @staticmethod
    @inline(.always)
    def init_barriers[
        COut: AnyType
    ](
        ctx: Self.Context,
        a_tma_op: Self.ATmaOp,
        b_tma_op: Self.BTmaOp,
        c_out: COut,
        a_scales_tma_op: Self.AScalesTmaOp,
        input_barriers: Self.SmemType.Pipelines.InputBarriers,
        accum_barriers: Self.SmemType.Pipelines.AccumBarriers,
        clc_throttle: Self.SmemType.Pipelines.ClcThrottleBarriers,
        clc_full: Self.SmemType.Pipelines.ClcBarriers,
        clc_empty: Self.SmemType.Pipelines.ClcBarriers,
        tmem_dealloc: Self.SmemType.Pipelines.TmemDealloc,
    ):
        """Initialize barriers and prefetch TMA descriptors.

        Parameters:
            COut: The C descriptor op, or with `swap_ab` the C base pointer.

        Args:
            ctx: Kernel context with warp and CTA role and multicast masks.
            a_tma_op: TMA descriptor op for A matrix tiles.
            b_tma_op: TMA descriptor op for B matrix tiles.
            c_out: TMA descriptor op for C output tiles, or with `swap_ab`
                the base pointer of C.
            a_scales_tma_op: TMA descriptor op for A-scales tiles.
            input_barriers: Input pipeline barriers for producer and consumer.
            accum_barriers: Accumulator barriers for MMA to epilogue sync.
            clc_throttle: CLC throttle barriers for scheduler backpressure.
            clc_full: CLC full barriers signalling tile availability.
            clc_empty: CLC empty barriers signalling tile consumption.
            tmem_dealloc: TMEM deallocation barrier for accumulator slot reuse.
        """
        if ctx.elect_one_warp and ctx.elect_one_thread:
            a_tma_op.prefetch_descriptor()
            b_tma_op.prefetch_descriptor()
            comptime if not Self.swap_ab:
                rebind[Self.CTmaOp](c_out).prefetch_descriptor()
            a_scales_tma_op.prefetch_descriptor()

            # Epilogue warps also consume A-scales from input pipeline.
            init_core_barriers[
                Self.num_group_pipeline_stages,
                Self.num_accum_pipeline_stages,
            ](
                input_barriers.ptr,
                Int32(
                    compute_input_consumer_count[
                        Self.CLUSTER_M,
                        Self.CLUSTER_N,
                        Self.cta_group,
                        CLUSTER_SIZE=Self.CLUSTER_SIZE,
                        epilogue_threads=Self.EPILOGUE_THREADS,
                    ]()
                ),
                accum_barriers.ptr,
                Int32(Self.accum_pipeline_producer_arv_count),
                Int32(Self.accum_pipeline_consumer_arv_count),
                tmem_dealloc.ptr,
                Int32(Self.EPILOGUE_THREADS * Self.cta_group),
            )

            Self.Scheduler.init_throttle_barriers(
                clc_throttle.ptr,
                Int32(Self.clc_throttle_producer_arv_count),
                Int32(Self.clc_throttle_consumer_arv_count),
            )

            init_clc_barriers[Self.num_clc_pipeline_stages](
                clc_full.ptr,
                clc_empty.ptr,
                Int32(Self.clc_producer_arv_count),
                Int32(Self.clc_consumer_arv_count),
            )

        fence_mbarrier_init()
        cluster_sync()

    # ========== Kernel Entry Points ==========

    @staticmethod
    @inline(.always)
    @__llvm_metadata(
        `nvvm.cluster_dim`=StaticTuple[Int32, 3](
            Int32(Self.cluster_shape[0]),
            Int32(Self.cluster_shape[1]),
            Int32(Self.cluster_shape[2]),
        )
    )
    @__llvm_arg_metadata(a_tma_op, `nvvm.grid_constant`)
    @__llvm_arg_metadata(b_tma_op, `nvvm.grid_constant`)
    @__llvm_arg_metadata(c_tma_op, `nvvm.grid_constant`)
    @__llvm_arg_metadata(a_scales_tma_op, `nvvm.grid_constant`)
    @__name(StaticString(Self.config.get_kernel_name()))
    def run(
        # TMA descriptors -- types derived from loader's legacy layout computation
        a_tma_op: Self.ATmaOp,
        b_tma_op: Self.BTmaOp,
        c_tma_op: Self.CTmaOp,
        a_scales_tma_op: Self.AScalesTmaOp,
        cluster_dim: StaticTuple[Int32, 3],
        num_iters: Int32,
        b_scales: Self.BScalesTile,
        problem_shape: StaticTuple[Int32, 3],
    ):
        """Kernel entry point for blockwise FP8 matmul."""
        comptime assert not Self.swap_ab, "swap_ab launches run_swap"
        Self._run(
            a_tma_op,
            b_tma_op,
            c_tma_op,
            a_scales_tma_op,
            cluster_dim,
            num_iters,
            b_scales,
            problem_shape,
        )

    # The swap-AB tile has the same config as a plain 64/128 x N tile; its
    # epilogue stores through C's base pointer, so there is no C descriptor.
    @staticmethod
    @inline(.always)
    @__llvm_metadata(
        `nvvm.cluster_dim`=StaticTuple[Int32, 3](
            Int32(Self.cluster_shape[0]),
            Int32(Self.cluster_shape[1]),
            Int32(Self.cluster_shape[2]),
        )
    )
    @__llvm_arg_metadata(a_tma_op, `nvvm.grid_constant`)
    @__llvm_arg_metadata(b_tma_op, `nvvm.grid_constant`)
    @__llvm_arg_metadata(a_scales_tma_op, `nvvm.grid_constant`)
    @__name(StaticString(Self.config.get_kernel_name() + "_swapab"))
    def run_swap(
        a_tma_op: Self.ATmaOp,
        b_tma_op: Self.BTmaOp,
        c_out: SwapOutput[Self.c_type],
        a_scales_tma_op: Self.AScalesTmaOp,
        cluster_dim: StaticTuple[Int32, 3],
        num_iters: Int32,
        b_scales: Self.BScalesTile,
        problem_shape: StaticTuple[Int32, 3],
    ):
        """Kernel entry point for the swap-AB blockwise FP8 matmul."""
        comptime assert Self.swap_ab, "run_swap needs swap_ab"
        Self._run(
            a_tma_op,
            b_tma_op,
            c_out,
            a_scales_tma_op,
            cluster_dim,
            num_iters,
            b_scales,
            problem_shape,
        )

    @staticmethod
    @inline(.always)
    def _run[
        COut: AnyType
    ](
        a_tma_op: Self.ATmaOp,
        b_tma_op: Self.BTmaOp,
        c_out: COut,
        a_scales_tma_op: Self.AScalesTmaOp,
        cluster_dim: StaticTuple[Int32, 3],
        num_iters: Int32,
        b_scales: Self.BScalesTile,
        problem_shape: StaticTuple[Int32, 3],
    ):
        var _num_iters = Int(num_iters)
        # Pipeline steps: one per group of k_group_size K tiles. The dispatch
        # only groups K tiles when the group size divides num_iters.
        var _num_groups = _num_iters // Self.config.k_group_size
        Self.validate_config()

        # ===== Shared Memory Setup =====
        ref smem = external_memory[
            UInt8,
            address_space=.shared,
            alignment=128,
        ]().unsafe_bitcast[Self.SmemType]()[]

        var a_tiles = smem.a_tiles()
        var b_tiles = smem.b_tiles()
        var c_tiles = smem.c_tiles()
        var a_scales_tiles = smem.a_scales_tiles()

        var input_barriers = smem.pipelines.input_barriers()
        var accum_barriers = smem.pipelines.accum_barriers()
        var clc_full = smem.pipelines.clc_full()
        var clc_empty = smem.pipelines.clc_empty()
        var clc_throttle = smem.pipelines.clc_throttle()
        var clc_response_arr = smem.pipelines.clc_response()
        var tmem_addr_arr = smem.pipelines.tmem_addr()
        var tmem_addr_storage = tmem_addr_arr.ptr

        var tile_payload = Self.TilePayload(a_tiles, b_tiles, a_scales_tiles)
        var input_pipeline = Self.InputTilePipeline(
            input_barriers, tile_payload
        )

        var ctx = Self.Context(smem.pipelines.tmem_addr().ptr)

        # ===== Barrier Initialization =====
        Self.init_barriers(
            ctx,
            a_tma_op,
            b_tma_op,
            c_out,
            a_scales_tma_op,
            input_barriers,
            accum_barriers,
            clc_throttle,
            clc_full,
            clc_empty,
            smem.pipelines.tmem_dealloc(),
        )

        var mma_op = Self.MmaOp()

        # Create structured scheduler
        var scheduler = Self.Scheduler(
            cluster_dim, clc_response_arr, clc_full, clc_empty, clc_throttle
        )

        # ===== TMA LOAD WARP (Linear-style API) =====
        # Flat code structure with explicit acquire/release.
        if WarpRole.is_main_load():
            var load_iter = scheduler.work_iterator()

            # Construct loaders with new Layout types.
            # tma_origin inferred from Pointer, rebind inside __init__.
            var a_loader = TileLoader[
                _,
                Self.a_type,
                Self.ATileLayout,
                Self.ADescLayout,
                cta_group=Self.cta_group,
            ](Pointer(to=a_tma_op), ctx.a_multicast_mask)
            var b_loader = TileLoader[
                _,
                Self.b_type,
                Self.BTileLayout,
                Self.BDescLayout,
                cta_group=Self.cta_group,
            ](Pointer(to=b_tma_op), ctx.b_multicast_mask)
            var a_scales_loader = ScalesLoader[
                _,
                Self.a_scales_type,
                Self.AScalesLayout,
                cta_group=Self.cta_group,
            ](Pointer(to=a_scales_tma_op))

            var producer = input_pipeline.producer()

            # The predecessor grid writes the activations and A-scales;
            # weights are constant by contract, so with swap_ab the first
            # work tile loads its first groups' weights before the wait and
            # their activations after it. The MMA and epilogue warps only
            # consume what this warp loads, so they need no wait.
            # Moka component (`-D AHEAD=1`):
            # Kernels/moka/kernels/moka_matmul/blockwise_fp8_swap_csk_plan.mojo
            comptime weights_ahead = (
                Self.swap_ab and Self.pdl_level > PDLLevel.OFF
            )
            comptime if Self.pdl_level > PDLLevel.OFF and not weights_ahead:
                wait_on_dependent_grids()

            var waited = not weights_ahead
            for current in load_iter:
                scheduler.throttle_signal(ctx.is_first_cta_in_cluster)

                var first_group = 0
                comptime if weights_ahead:
                    if not waited:
                        waited = True
                        first_group = min(_num_groups, Self.weight_groups_ahead)
                        var first_stage = UInt32(0)
                        for i in range(first_group):
                            var tiles = producer.acquire_stage()
                            if i == 0:
                                first_stage = tiles.stage()
                            Self.load_group_tiles[
                                weights=True, activations=False
                            ](
                                a_loader,
                                b_loader,
                                a_scales_loader,
                                tiles.payload(),
                                tiles.stage(),
                                tiles.barrier(),
                                ctx.peer_cta_coord,
                                current.coord(),
                                i,
                                ctx.elect_one_cta,
                            )
                            tiles^.release()

                        wait_on_dependent_grids()

                        # The stages just stepped past, in order; at most one
                        # ring's worth (`validate_config`), so none is reused.
                        for i in range(first_group):
                            var tiles = producer.tiles_at(
                                (first_stage + UInt32(i))
                                % UInt32(Self.num_group_pipeline_stages)
                            )
                            Self.load_group_tiles[
                                weights=False, activations=True
                            ](
                                a_loader,
                                b_loader,
                                a_scales_loader,
                                tiles.payload(),
                                tiles.stage(),
                                tiles.barrier(),
                                ctx.peer_cta_coord,
                                current.coord(),
                                i,
                                ctx.elect_one_cta,
                            )

                for i in range(first_group, _num_groups):
                    # Acquire tiles (waits for consumer to free slot)
                    var tiles = producer.acquire_stage()
                    Self.load_input_tiles(
                        a_loader,
                        b_loader,
                        a_scales_loader,
                        tiles,
                        ctx.peer_cta_coord,
                        current.coord(),
                        i,
                        ctx.elect_one_cta,
                    )
                    tiles^.release()  # Advance producer stage

            producer.drain()  # Wait for consumer before CTA exits

        # ===== SCHEDULER WARP =====
        if WarpRole.is_scheduler() and ctx.is_first_cta_in_cluster:
            comptime if Self.num_clc_pipeline_stages == 0:
                return

            var sched_iter = scheduler.scheduler_iterator()

            for _ in sched_iter:
                sched_iter.signal_and_advance()

            sched_iter.drain()

        # ===== MMA WARP (Linear Types API) =====
        # Flat code structure with compiler-enforced cleanup.
        # Compare to context manager version in the docstring.
        if WarpRole.is_mma():
            var mma_iter = scheduler.work_iterator()

            # Create linear handle - allocates TMEM, signals sync barrier
            var mma_handle = Self.MmaHandle.create(
                smem.pipelines.tmem_addr(),
                accum_barriers.ptr,
                smem.pipelines.tmem_dealloc(),
                UInt16(ctx.mma_complete_mask),
            )

            for _ in mma_iter:
                if ctx.elect_one_cta:
                    for _ in range(_num_groups):
                        # Acquire MMA stage (waits for epilogue)
                        var mma_stage = mma_handle.acquire_k_stage_linear()
                        var accum = Self.AccumTensor(mma_stage.tmem_offset())

                        # Acquire input tiles (waits for TMA)
                        var input_tiles = input_pipeline.acquire_consumer()
                        Self.mma(input_tiles, mma_op, accum)

                        # Release resources (compiler enforces these calls)
                        input_tiles^.release()
                        mma_stage^.release()

            # Every MMA has been issued; a dependent grid's own wait still
            # blocks until this grid completes and its stores are visible.
            comptime if Self.pdl_level > PDLLevel.OFF:
                launch_dependent_grids()

            # Wait for epilogue and deallocate TMEM
            mma_handle^.release()

        # ===== EPILOGUE WARP (Linear Types API) =====
        # Flat code structure with compiler-enforced cleanup.
        if WarpRole.is_epilogue():
            Self.EpilogueHandle.Sync.wait()

            # Create linear handle - reads TMEM address from shared memory
            var epi_handle = Self.EpilogueHandle.create(
                smem.pipelines.tmem_addr(),
                accum_barriers.ptr,
                smem.pipelines.tmem_dealloc(),
                UInt16(ctx.mma_complete_mask),
            )

            var epi_iter = scheduler.work_iterator()

            for current in epi_iter:
                comptime if Self.swap_ab:
                    # Tile coord: (weight-row tile, activation-row tile).
                    var acc = Self.SwapAccumulator()
                    var w_sc = Self.SwapBScales(
                        b_scales, current.coord()[0], _num_iters
                    )
                    for g in range(_num_groups):
                        var w_g = SIMD[
                            Self.accum_type, Self.config.k_group_size
                        ]()
                        comptime for j in range(Self.config.k_group_size):
                            var k_iter = g * Self.config.k_group_size + j
                            w_sc.advance(b_scales, k_iter)
                            w_g[j] = w_sc.get(k_iter)
                        with epi_handle.per_k_stage(
                            input_pipeline
                        ) as epi_stage:
                            acc.promote[Self.config.k_group_size](
                                w_g, a_scales_tiles, epi_stage
                            )
                    acc.store(
                        rebind[SwapOutput[Self.c_type]](c_out).ptr,
                        problem_shape,
                        current.coord()[0] * Self.BM,
                        current.coord()[1] * Self.MMA_N,
                    )
                else:
                    var accum = Self.Accumulator()

                    # Per-K stages still use context manager for bundled sync
                    # (combines MMA→Epilogue and A-scales pipelines)
                    for k_iter in range(_num_iters):
                        with epi_handle.per_k_stage(
                            input_pipeline
                        ) as epi_stage:
                            accum.promote(
                                b_scales,
                                a_scales_tiles,
                                epi_stage,
                                work_tile_coord=current.coord(),
                                k_iter=k_iter,
                                problem_shape=problem_shape,
                            )

                    named_barrier[Int32(Self.num_output_warps * WARP_SIZE)]()

                    Self.TileWriterType.write(
                        accum,
                        c_tiles,
                        rebind[Self.CTmaOp](c_out),
                        c_coord=current.coord(),
                    )

            # Signal epilogue completion
            epi_handle^.release()
