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

"""Provides the split-K tile scheduler for GPU matmul kernels on SM90.

Partitions the K dimension across thread blocks and reduces partial
accumulations with semaphore-ordered or atomic strategies for deterministic
or nondeterministic numeric behavior.
"""

from std.builtin._enum import EnumLike
from std.math import ceildiv
from std.math.uutils import umod, ualign_up
from std.atomic import Atomic
from std.sys import size_of

from max.gpu.sync import NamedBarrierSemaphore
from max.gpu.globals import WARPGROUP_SIZE
from max.gpu.host.info import H100
from max.gpu import block_idx, grid_dim, thread_idx
from layout import (
    Coord,
    DefaultEngine,
    TensorEngine,
    TensorLayout,
    TileTensor,
)
from layout.layout import Layout as _StaticLayout, _RowMajor
from std.utils.coord import Coord, _IntToComptimeInt
from std.bit import log2_floor

from .tile_scheduler import RasterOrder, WorkInfo


@inline(.nodebug)
def _check_scheduler_constraints[
    prob_shape_nk: Tuple[Int, Int],
    tile_shape: Tuple[Int, Int, Int],
    splits: UInt32,
    num_consumer: UInt32,
    num_pipeline_stages: UInt32,
    cluster_shape: Tuple[Int, Int],
    raster_order: RasterOrder,
    reduction_mode: ReductionMode,
]():
    comptime num_k_iters = ceildiv(prob_shape_nk[1], tile_shape[2])

    comptime assert (
        reduction_mode == ReductionMode.Deterministic
    ), "Currently SplitK only supports Deterministic reduction"

    comptime assert splits <= UInt32(
        H100.sm_count
    ), "splits must be less than or equal to the number of SMs"

    comptime assert splits <= UInt32(
        num_k_iters
    ), "splits must be less than or equal to the number of output tiles"
    comptime assert (
        UInt32(num_k_iters) % splits
    ) == 0, "BK must be divisible by splits"


@inline(.nodebug)
def _view_row_major[
    *new_shape: Int
](
    tensor: TileTensor,
    offset: Int,
) -> tensor.OffsetViewType[
    TypeList.Of[Scalar[tensor.linear_idx_type]](),
    _StaticLayout[
        shape_types=_IntToComptimeInt[*new_shape],
        stride_types=_RowMajor[*_IntToComptimeInt[*new_shape]],
    ],
]:
    """Reinterpret the tensor's storage at an element offset as a
    fully static row-major tensor.

    The native replacement for legacy
    ``TileTensor[...](ptr + offset, row_major[...])`` view
    arithmetic: keeps the parent's storage engine, origin, and
    address space while replacing the layout. The result's static
    size must fit within the parent's.

    Preconditions are body asserts rather than where clauses:
    the workspace reaches this through trait-bounded
    ``layout: TensorLayout`` parameters, where the compiler cannot
    prove ``all_dims_known`` / ``is_row_major`` from the trait
    alone.

    The caller is responsible for keeping ``offset`` in bounds at
    runtime.

    Parameters:
        new_shape: The result's static shape; its product must
            fit within the parent's static product.

    Args:
        tensor: The row-major parent tensor to reinterpret.
        offset: Element offset from the parent's storage base.

    Returns:
        A row-major ``[new_shape...]`` view of the parent's
        storage starting at ``offset``.
    """
    comptime assert (
        tensor.all_dims_known
    ), "_view_row_major requires all_dims_known"
    comptime assert (
        tensor.is_row_major
    ), "_view_row_major requires a row-major parent"
    comptime assert (
        Coord[*_IntToComptimeInt[*new_shape]].static_product
        <= Coord[*tensor.LayoutType._shape_types].static_product
    ), "_view_row_major result must fit within the parent"
    comptime comptime_new_shape = _IntToComptimeInt[*new_shape]
    comptime new_stride = _RowMajor[*comptime_new_shape]
    return {
        tensor._offset_storage(Scalar[tensor.linear_idx_type](offset)),
        _StaticLayout[shape_types=comptime_new_shape, stride_types=new_stride](
            Coord[*comptime_new_shape](),
            Coord[*new_stride](),
        ),
    }


@fieldwise_init
struct ReductionMode(EnumLike, TrivialRegisterPassable):
    """Reduction strategy for split-K partial accumulations.

    `Deterministic` serializes CTA reductions using named-barrier semaphores
    for bit-reproducible results. `Nondeterministic` uses atomic adds for
    higher throughput at the cost of non-deterministic floating-point output.
    """

    var _value: Int32

    # CTAs perform reduction in a serialized fashion so we will have deterministic numeric behavior
    comptime Deterministic = Self(0)

    # CTAs perform reduction atomically but we will have nondeterministic numeric behavior
    comptime Nondeterministic = Self(1)

    comptime _enum_case_names = ParameterList.Of[
        "Deterministic".value,
        "Nondeterministic".value,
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
        comptime assert False, "ReductionMode has no payload"

    @inline(.always)
    def __eq__(self, other: Self) -> Bool:
        return self._value == other._value

    @inline(.always)
    def __ne__(self, other: Self) -> Bool:
        return self._value != other._value


# ===----------------------------------------------------------------------=== #
# Output Tile Scheduler
# ===----------------------------------------------------------------------=== #


struct SplitKTileScheduler[
    locks_origin: MutOrigin,
    //,
    problem_shape_nk: Tuple[Int, Int],
    tile_shape: Tuple[Int, Int, Int],
    splits: UInt32,
    num_consumer: UInt32,
    num_pipeline_stages: UInt32,
    cluster_shape: Tuple[Int, Int],
    raster_order: RasterOrder,
    reduction_mode: ReductionMode = ReductionMode.Deterministic,
](TrivialRegisterPassable):
    """Tile scheduler for split-K GPU matmul reductions on SM90.

    Partitions the K dimension into `splits` independent chunks, each processed
    by a separate thread block. Partial results are accumulated into a workspace
    buffer and reduced using semaphore-based ordering (`Deterministic`) or
    atomic additions (`Nondeterministic`). Cluster-aware rasterization keeps
    spatially close tiles on the same set of SMs for L2 reuse.

    Parameters:
        locks_origin: Memory origin for the synchronization lock buffer.
        problem_shape_nk: Static (N, K) dimensions of the matmul problem.
        tile_shape: Static (BM, BN, BK) tile sizes.
        splits: Number of K-dimension splits.
        num_consumer: Number of warp groups consuming each output tile.
        num_pipeline_stages: Number of software-pipeline stages.
        cluster_shape: (cluster_m, cluster_n) block cluster dimensions.
        raster_order: Traversal direction for the output tile grid.
        reduction_mode: Whether reduction is deterministic or non-deterministic.
    """

    var prob_shape: Coord[Int, Int, Int]  # M x N x K
    var block_id_in_cluster: Coord[Int, Int]
    var blocks_per_problem: UInt32
    var current_work_linear_idx: UInt32

    # Like tile blocks that are in a 2D grid and have `m` and `n` indices and a they have a notion of major and minor for each dimension,
    # block clusters can also be thought of as a smaller 2D grid of sub-blocks.
    # Therefore, we have a notion of major and minor dimensions for each dimension of a block cluster.
    # For example, when we rasterize along N, the major dimension is blocks on the N dimension and the minor dimension is blocks on the M dimension.
    # and therefore, cluster_shape_major and cluster_shape_minor for sub blocks in the each cluster will be CLUSTER_N and CLUSTER_M, respectively.
    var log_cluster_shape_major: UInt32
    var log_cluster_shape_minor: UInt32

    var cluster_blk_major: UInt32

    var locks_ptr: MutPointer[Int32, Self.locks_origin]

    comptime k_tiles_per_output_tile = UInt32(
        ceildiv(Self.problem_shape_nk[1], Self.tile_shape[2])
    )
    # we don't support uneven splits so for num_iters per split can be compile time constant
    comptime k_tiles_per_split = UInt32(
        ceildiv(Self.problem_shape_nk[1], Self.tile_shape[2])
    ) // Self.splits
    # cluster size is power of 2 (1, 2 ,4)
    comptime log_cluster_size = log2_floor(
        Self.cluster_shape[0] * Self.cluster_shape[1]
    )

    @inline(.always)
    def __init__(
        out self,
        prob_shape: Coord[Int, Int, Int],
        block_id_in_cluster: Coord[Int, Int],
        locks_ptr: MutPointer[UInt8, Self.locks_origin],
    ):
        _check_scheduler_constraints[
            Self.problem_shape_nk,
            Self.tile_shape,
            Self.splits,
            Self.num_consumer,
            Self.num_pipeline_stages,
            Self.cluster_shape,
            Self.raster_order,
            Self.reduction_mode,
        ]()

        self.prob_shape = prob_shape
        self.block_id_in_cluster = block_id_in_cluster
        self.locks_ptr = locks_ptr.unsafe_bitcast[Int32]()

        var problem_blocks = Self.get_problem_blocks_shape(
            prob_shape, Self.tile_shape, Self.cluster_shape
        )
        var problem_blocks_m = ualign_up(
            problem_blocks[0],
            self.cluster_shape[0],
        )
        var problem_blocks_n = ualign_up(
            problem_blocks[1],
            self.cluster_shape[1],
        )

        comptime if Self.raster_order == RasterOrder.AlongN:
            self.current_work_linear_idx = UInt32(block_idx.x) + UInt32(
                grid_dim.x
            ) * UInt32(block_idx.y)
            self.log_cluster_shape_major = UInt32(
                log2_floor(self.cluster_shape[1])
            )
            self.log_cluster_shape_minor = UInt32(
                log2_floor(self.cluster_shape[0])
            )
            self.cluster_blk_major = UInt32(
                problem_blocks_n >> Int(self.log_cluster_shape_major)
            )

        else:  # rasterize along M
            self.current_work_linear_idx = UInt32(block_idx.x) * UInt32(
                grid_dim.y
            ) + UInt32(block_idx.y)
            self.log_cluster_shape_major = UInt32(
                log2_floor(self.cluster_shape[0])
            )
            self.log_cluster_shape_minor = UInt32(
                log2_floor(self.cluster_shape[1])
            )
            self.cluster_blk_major = UInt32(
                problem_blocks_m >> Int(self.log_cluster_shape_major)
            )

        self.blocks_per_problem = UInt32(problem_blocks_m) * UInt32(
            problem_blocks_n
        )

    @inline(.always)
    def get_sm_num(self) -> UInt32:
        comptime if Self.raster_order == RasterOrder.AlongN:
            return UInt32(block_idx.x) + UInt32(grid_dim.x) * UInt32(
                block_idx.y
            )
        else:
            return UInt32(block_idx.x) * UInt32(grid_dim.y) + UInt32(
                block_idx.y
            )

    @staticmethod
    @inline(.always)
    def get_problem_blocks_shape(
        problem_shape: Coord[Int, Int, Int],
        dyn_tile_shape: Tuple[Int, Int, Int],
        dyn_cluster_shape: Tuple[Int, Int],
    ) -> Tuple[Int, Int]:
        var num_blocks_m = ceildiv(problem_shape[0], dyn_tile_shape[0])
        var num_blocks_n = ceildiv(problem_shape[1], dyn_tile_shape[1])

        var problem_blocks_m = (
            ceildiv(num_blocks_m, dyn_cluster_shape[0])
        ) * dyn_cluster_shape[0]
        var problem_blocks_n = (
            ceildiv(num_blocks_n, dyn_cluster_shape[1])
        ) * dyn_cluster_shape[1]

        return (problem_blocks_m, problem_blocks_n)

    @inline(.always)
    def initial_work_tile_info(mut self) -> WorkInfo:
        return self.get_current_work_info()

    @inline(.always)
    def get_current_work_info(mut self) -> WorkInfo:
        if (
            self.current_work_linear_idx
            >= self.blocks_per_problem * Self.splits
        ):
            return WorkInfo.INVALID_WORK_INFO

        var work_tile_info = WorkInfo()
        self.assign_work(work_tile_info, self.current_work_linear_idx)

        work_tile_info.is_valid_tile = True

        return work_tile_info

    @inline(.always)
    def get_worktile_m_n_idx(
        mut self,
        mut work_tile_info: WorkInfo,
        linear_tile_id: UInt32,
    ):
        var rank_m_in_cluster = self.block_id_in_cluster[0]
        var rank_n_in_cluster = self.block_id_in_cluster[1]

        var tile_id = linear_tile_id % self.blocks_per_problem

        var cta_per_grid_dim = tile_id >> self.log_cluster_shape_minor

        var cluster_id = cta_per_grid_dim >> self.log_cluster_shape_major
        var cluster_major_offset = cta_per_grid_dim & (
            (1 << self.log_cluster_shape_major) - 1
        )

        var cluster_minor_offset: UInt32

        comptime if self.raster_order == RasterOrder.AlongN:
            cluster_minor_offset = UInt32(rank_m_in_cluster)
        else:
            cluster_minor_offset = UInt32(rank_n_in_cluster)

        var cluster_idx_minor = cluster_id / self.cluster_blk_major
        var cluster_idx_major = cluster_id % self.cluster_blk_major

        var minor_work_idx = (
            cluster_idx_minor << self.log_cluster_shape_minor
        ) + cluster_minor_offset

        var major_work_idx = (
            cluster_idx_major << self.log_cluster_shape_major
        ) + cluster_major_offset

        var work_idx_m: UInt32
        var work_idx_n: UInt32

        comptime if self.raster_order == RasterOrder.AlongN:
            work_idx_m = minor_work_idx
            work_idx_n = major_work_idx
        else:
            work_idx_m = major_work_idx
            work_idx_n = minor_work_idx

        work_tile_info.m = work_idx_m
        work_tile_info.n = work_idx_n

    @inline(.always)
    def assign_work(mut self, mut work_tile_info: WorkInfo, linear_idx: UInt32):
        var linear_tile_id = self.get_k_start_and_linear_tile_id(
            work_tile_info, linear_idx
        )

        self.get_worktile_m_n_idx(work_tile_info, linear_tile_id)

    @inline(.always)
    def get_k_start_and_linear_tile_id(
        mut self, mut work_tile_info: WorkInfo, linear_idx: UInt32
    ) -> UInt32:
        var linear_cluster_id = linear_idx >> UInt32(self.log_cluster_size)
        var num_tile_clusters = self.blocks_per_problem >> UInt32(
            self.log_cluster_size
        )

        var split = linear_cluster_id / num_tile_clusters
        var cluster_linear_idx = linear_cluster_id % num_tile_clusters

        # Bring the linearized tile ID back into the space of tiles, rather than clusters
        var linear_tile_id = cluster_linear_idx << UInt32(self.log_cluster_size)

        var rank_m_in_cluster = self.block_id_in_cluster[0]
        var rank_n_in_cluster = self.block_id_in_cluster[1]

        # The final linearized tile ID is in units of the cluster dimension over which we rasterize.
        comptime if self.raster_order == RasterOrder.AlongN:
            linear_tile_id += (
                UInt32(rank_n_in_cluster) << self.log_cluster_shape_minor
            )
        else:
            linear_tile_id += (
                UInt32(rank_m_in_cluster) << self.log_cluster_shape_minor
            )

        work_tile_info.k_start = self.k_tiles_per_split * split
        work_tile_info.num_k_tiles = (
            UInt32(ceildiv(Self.problem_shape_nk[1], Self.tile_shape[2]))
            // Self.splits
        )

        return linear_tile_id  # basically linear index of the output tile

    @inline(.always)
    def fetch_next_work(mut self, mut work_tile_info: WorkInfo) -> WorkInfo:
        self.advance_to_next_work()
        return self.get_current_work_info()

    @inline(.always)
    def requires_reduction(self, work_tile_info: WorkInfo) -> Bool:
        var m = work_tile_info.m * UInt32(self.tile_shape[0])
        var n = work_tile_info.n * UInt32(self.tile_shape[1])
        var is_valid = m < UInt32(self.prob_shape[0]) and n < UInt32(
            self.prob_shape[1]
        )

        return (
            is_valid
            and work_tile_info.is_valid()
            and work_tile_info.num_k_tiles != self.k_tiles_per_output_tile
        )

    @inline(.always)
    def advance_to_next_work(mut self):
        self.current_work_linear_idx += (
            UInt32(grid_dim.x) * UInt32(grid_dim.y) * UInt32(grid_dim.z)
        )

    @inline(.always)
    def is_last_split(
        self,
        work_tile_info: WorkInfo,
    ) -> Bool:
        var m = work_tile_info.m * UInt32(self.tile_shape[0])
        var n = work_tile_info.n * UInt32(self.tile_shape[1])
        var is_valid = m < UInt32(self.prob_shape[0]) and n < UInt32(
            self.prob_shape[1]
        )
        return (
            is_valid
            and work_tile_info.is_valid()
            and work_tile_info.is_final_split(self.k_tiles_per_output_tile)
        )

    @staticmethod
    @inline(.always)
    def get_grid_shape(
        dyn_cluster_shape: Tuple[Int, Int, Int],
        dyn_raster_order: RasterOrder = RasterOrder.AlongN,
    ) raises -> Tuple[Int, Int, Int]:
        var launch_grid_shape = (1, 1, 1)

        if dyn_raster_order == RasterOrder.AlongN:
            launch_grid_shape[0] = dyn_cluster_shape[0]
        else:
            launch_grid_shape[1] = dyn_cluster_shape[1]

        var cluster_size = dyn_cluster_shape[0] * dyn_cluster_shape[1]

        if cluster_size == 1:
            if dyn_raster_order == RasterOrder.AlongN:
                launch_grid_shape[1] = H100.sm_count
            else:
                launch_grid_shape[0] = H100.sm_count
        else:
            if dyn_raster_order == RasterOrder.AlongN:
                launch_grid_shape[1] = H100.sm_count // dyn_cluster_shape[0]
            else:
                launch_grid_shape[0] = H100.sm_count // dyn_cluster_shape[1]

        return launch_grid_shape

    @staticmethod
    @inline(.always)
    def get_num_tiles(
        problem_shape: Coord[Int, Int, Int],
        dyn_tile_shape: Tuple[Int, Int, Int],
        dyn_cluster_shape: Tuple[Int, Int],
    ) -> Int:
        var problem_blocks = Self.get_problem_blocks_shape(
            problem_shape, dyn_tile_shape, dyn_cluster_shape
        )

        var problem_blocks_m = ualign_up(
            problem_blocks[0],
            dyn_cluster_shape[0],
        )
        var problem_blocks_n = ualign_up(
            problem_blocks[1],
            dyn_cluster_shape[1],
        )
        return problem_blocks_m * problem_blocks_n

    @staticmethod
    @inline(.always)
    def get_required_locks_buffer_size_bytes[
        accum_type: DType, dyn_num_consumer: UInt32
    ](
        problem_shape: Coord[Int, Int, Int],
        dyn_tile_shape: Tuple[Int, Int, Int],
        dyn_cluster_shape: Tuple[Int, Int],
    ) -> Int:
        comptime assert (
            accum_type == .float32
        ), "Only support float32 accumulator type"

        var num_output_tiles = Self.get_num_tiles(
            problem_shape, dyn_tile_shape, dyn_cluster_shape
        )

        var locks_workspace_bytes = (
            UInt32(num_output_tiles * size_of[Int32]()) * dyn_num_consumer
        )

        return Int(locks_workspace_bytes)

    @inline(.always)
    def get_linear_idx_from_m_and_n(
        self, tile_m: UInt32, tile_n: UInt32
    ) -> UInt32:
        var minor_work_idx: UInt32
        var major_work_idx: UInt32
        var cluster_minor_offset: UInt32

        comptime if self.raster_order == RasterOrder.AlongN:
            minor_work_idx = tile_m
            major_work_idx = tile_n
            var cluster_m = (
                tile_m >> self.log_cluster_shape_minor
            ) << self.log_cluster_shape_minor
            cluster_minor_offset = tile_m - cluster_m
        else:
            major_work_idx = tile_m
            minor_work_idx = tile_n
            var cluster_n = (
                tile_n >> self.log_cluster_shape_minor
            ) << self.log_cluster_shape_minor
            cluster_minor_offset = tile_n - cluster_n

        var cluster_idx_minor = (
            minor_work_idx - cluster_minor_offset
        ) >> self.log_cluster_shape_minor

        var cluster_idx_major = major_work_idx >> self.log_cluster_shape_major
        var cluster_major_offset = major_work_idx & (
            (1 << self.log_cluster_shape_major) - 1
        )

        var cluster_id = (
            cluster_idx_minor * self.cluster_blk_major + cluster_idx_major
        )

        var linear_idx = (
            (
                (cluster_id << self.log_cluster_shape_major)
                + cluster_major_offset
            )
            << self.log_cluster_shape_minor
        ) + cluster_minor_offset

        return linear_idx

    @inline(.always)
    def output_tile_index(self, work_tile_info: WorkInfo) -> UInt32:
        return self.get_linear_idx_from_m_and_n(
            work_tile_info.m, work_tile_info.n
        )

    @inline(.always)
    def reduction[
        accum_type: DType,
        c_reg_layout: TensorLayout,
        workspace_layout: TensorLayout,
        workspace_engine: TensorEngine,
    ](
        self,
        reduction_workspace: TileTensor[
            mut=True, accum_type, workspace_layout, _, Engine=workspace_engine
        ],
        c_reg_tile: TileTensor[
            mut=True, accum_type, c_reg_layout, address_space=.local, ...
        ],
        work_tile_info: WorkInfo,
        num_barriers: UInt32,
        warp_group_local_idx: UInt32,
    ):
        comptime assert (
            reduction_workspace.rank == reduction_workspace.flat_rank == 3
        )
        comptime assert workspace_layout.static_shape[1] > 0
        comptime assert workspace_layout.static_shape[2] > 0
        comptime assert reduction_workspace.element_size == 1
        comptime assert workspace_engine == DefaultEngine[element_width=1]

        if not self.requires_reduction(work_tile_info):
            return

        var reduction_tile_idx = self.output_tile_index(work_tile_info)

        # Index of the lock on which to wait
        var lock_idx = (
            reduction_tile_idx * num_barriers
        ) + warp_group_local_idx

        var warp_group_thread_idx = umod(thread_idx.x, WARPGROUP_SIZE)

        if not self.is_last_split(work_tile_info):
            if work_tile_info.k_start == 0:
                # The first split of the tile initializes the workspace partials,
                self.store_accumulator(
                    reduction_workspace,
                    c_reg_tile,
                    reduction_tile_idx,
                    warp_group_local_idx,
                    UInt32(warp_group_thread_idx),
                )

            else:
                comptime if Self.reduction_mode == ReductionMode.Deterministic:
                    # Wait until the preceding split added its accumulators
                    Self.wait_eq(
                        self.locks_ptr,
                        Int32(warp_group_local_idx),
                        warp_group_thread_idx,
                        lock_idx,
                        work_tile_info.k_start,
                    )

                else:
                    Self.wait_lt(
                        self.locks_ptr,
                        Int32(warp_group_local_idx),
                        warp_group_thread_idx,
                        lock_idx,
                        1,
                    )

                self.reduce_add[write_back=True](
                    reduction_workspace,
                    c_reg_tile,
                    reduction_tile_idx,
                    warp_group_local_idx,
                    UInt32(warp_group_thread_idx),
                )

            var increment = work_tile_info.num_k_tiles + work_tile_info.k_start

            Self.arrive_set(
                self.locks_ptr,
                Int32(warp_group_local_idx),
                warp_group_thread_idx,
                lock_idx,
                increment,
            )

        else:
            # last split of the tile. Wait until all the other splits have written their accumulators
            Self.wait_eq(
                self.locks_ptr,
                Int32(warp_group_local_idx),
                warp_group_thread_idx,
                lock_idx,
                work_tile_info.k_start,
            )

            self.reduce_add[write_back=False](
                reduction_workspace,
                c_reg_tile,
                reduction_tile_idx,
                warp_group_local_idx,
                UInt32(warp_group_thread_idx),
            )

    @staticmethod
    @inline(.always)
    def wait_eq(
        lock_ptr: MutPointer[Int32, _],
        barrier_id: Int32,
        barrier_group_thread_idx: Int,
        lock_idx: UInt32,
        val: UInt32,
    ):
        var sema = NamedBarrierSemaphore[
            Int32(WARPGROUP_SIZE), 4, Int32(Self.num_consumer)
        ](lock_ptr.unsafe_offset(lock_idx), barrier_group_thread_idx)
        sema.wait_eq(barrier_id, Int32(val))

    @staticmethod
    @inline(.always)
    def wait_lt(
        lock_ptr: MutPointer[Int32, _],
        barrier_id: Int32,
        barrier_group_thread_idx: Int,
        lock_idx: UInt32,
        count: UInt32,
    ):
        var sema = NamedBarrierSemaphore[
            Int32(WARPGROUP_SIZE), 4, Int32(Self.num_consumer)
        ](lock_ptr.unsafe_offset(lock_idx), barrier_group_thread_idx)
        sema.wait_lt(barrier_id, Int32(count))

    @staticmethod
    @inline(.always)
    def arrive_set(
        lock_ptr: MutPointer[Int32, _],
        barrier_id: Int32,
        barrier_group_thread_idx: Int,
        lock_idx: UInt32,
        increment: UInt32,
    ):
        var sema = NamedBarrierSemaphore[
            Int32(WARPGROUP_SIZE), 4, Int32(Self.num_consumer)
        ](lock_ptr.unsafe_offset(lock_idx), barrier_group_thread_idx)
        sema.arrive_set(barrier_id, Int32(increment))

    @inline(.always)
    def store_accumulator[
        accum_type: DType,
        c_reg_layout: TensorLayout,
        workspace_layout: TensorLayout,
        workspace_origin: MutOrigin,
        workspace_engine: TensorEngine,
    ](
        self,
        reduction_workspace: TileTensor[
            accum_type,
            workspace_layout,
            workspace_origin,
            Engine=workspace_engine,
        ],
        c_reg_tile: TileTensor[
            mut=True, accum_type, c_reg_layout, address_space=.local, ...
        ],
        reduction_tile_idx: UInt32,
        warp_group_local_idx: UInt32,
        warp_group_thread_idx: UInt32,
    ):
        comptime assert (
            accum_type == .float32
        ), "Only support float32 accumulator type"

        comptime num_mma = c_reg_tile.static_shape[0]
        comptime c_frag_size = c_reg_tile.static_shape[1]
        comptime slab_scalar_count = (
            Int(UInt32(workspace_layout.static_shape[1]) // Self.num_consumer)
            * workspace_layout.static_shape[2]
        )
        comptime assert (
            num_mma * c_frag_size * WARPGROUP_SIZE == slab_scalar_count
        ), "accumulator fragment must exactly cover the workspace slab"

        var work_space_tile_reshaped = self._workspace_slab_reshaped(
            reduction_workspace, reduction_tile_idx, warp_group_local_idx
        )

        comptime for mma_id in range(num_mma):
            comptime for i in range(c_frag_size):
                work_space_tile_reshaped.store(
                    (mma_id * c_frag_size + i, Int(warp_group_thread_idx)),
                    c_reg_tile.load[width=1]((mma_id, i)),
                )

    @inline(.always)
    def reduce_add[
        accum_type: DType,
        c_reg_layout: TensorLayout,
        workspace_layout: TensorLayout,
        workspace_origin: MutOrigin,
        workspace_engine: TensorEngine,
        //,
        *,
        write_back: Bool,
    ](
        self,
        reduction_workspace: TileTensor[
            accum_type,
            workspace_layout,
            workspace_origin,
            Engine=workspace_engine,
        ],
        c_reg_tile: TileTensor[
            mut=True, accum_type, c_reg_layout, address_space=.local, ...
        ],
        reduction_tile_idx: UInt32,
        warp_group_local_idx: UInt32,
        warp_group_thread_idx: UInt32,
    ):
        comptime assert (
            accum_type == .float32
        ), "Only support float32 accumulator type"

        comptime num_mma = c_reg_tile.static_shape[0]
        comptime c_frag_size = c_reg_tile.static_shape[1]
        comptime slab_scalar_count = (
            Int(UInt32(workspace_layout.static_shape[1]) // Self.num_consumer)
            * workspace_layout.static_shape[2]
        )
        comptime assert (
            num_mma * c_frag_size * WARPGROUP_SIZE == slab_scalar_count
        ), "accumulator fragment must exactly cover the workspace slab"

        var work_space_tile_reshaped = self._workspace_slab_reshaped(
            reduction_workspace, reduction_tile_idx, warp_group_local_idx
        )

        comptime for mma_id in range(num_mma):
            comptime for i in range(c_frag_size):
                var sum_val = work_space_tile_reshaped.load[width=1](
                    (mma_id * c_frag_size + i, Int(warp_group_thread_idx))
                ) + c_reg_tile.load[width=1]((mma_id, i))

                comptime if write_back:
                    comptime if Self.reduction_mode == ReductionMode.Nondeterministic:
                        var offset = (
                            UInt32((mma_id * c_frag_size + i) * WARPGROUP_SIZE)
                            + warp_group_thread_idx
                        )
                        _ = Atomic.fetch_add(
                            work_space_tile_reshaped.unsafe_ptr().unsafe_offset(
                                offset
                            ),
                            c_reg_tile.load[width=1]((mma_id, i)),
                        )
                    else:
                        work_space_tile_reshaped.store(
                            (
                                mma_id * c_frag_size + i,
                                Int(warp_group_thread_idx),
                            ),
                            sum_val,
                        )
                else:
                    c_reg_tile[mma_id, i] = sum_val

    @inline(.always)
    def _workspace_slab_reshaped[
        accum_type: DType,
        workspace_layout: TensorLayout,
        workspace_origin: MutOrigin,
        workspace_engine: TensorEngine,
    ](
        self,
        reduction_workspace: TileTensor[
            accum_type,
            workspace_layout,
            workspace_origin,
            Engine=workspace_engine,
        ],
        reduction_tile_idx: UInt32,
        warp_group_local_idx: UInt32,
    ) -> type_of(
        _view_row_major[
            (
                Int(
                    UInt32(workspace_layout.static_shape[1])
                    // Self.num_consumer
                )
                * workspace_layout.static_shape[2]
            )
            // WARPGROUP_SIZE,
            WARPGROUP_SIZE,
        ](reduction_workspace, 0)
    ):
        """View of one warp group's workspace slab, reshaped to
        ``[slab_scalar_count // WARPGROUP_SIZE, WARPGROUP_SIZE]`` so each
        row is one lane's fragment slice across the slab.

        Built from the private layout-module ``_view_row_major`` view
        over the caller's workspace; no raw pointer arithmetic.
        """
        comptime BM = workspace_layout.static_shape[1]
        comptime BN = workspace_layout.static_shape[2]

        comptime assert (
            reduction_workspace.rank == reduction_workspace.flat_rank == 3
        )
        comptime assert BM > 0, "workspace BM must be static and positive"
        comptime assert BN > 0, "workspace BN must be static and positive"
        comptime assert reduction_workspace.element_size == 1
        comptime assert workspace_engine == DefaultEngine[element_width=1]
        comptime assert (
            UInt32(BM) % Self.num_consumer == 0
        ), "workspace BM must be divisible by num_consumer"

        comptime slab_rows = Int(UInt32(BM) // Self.num_consumer)
        comptime slab_cols = BN
        comptime slab_scalar_count = slab_rows * slab_cols
        comptime assert slab_scalar_count % WARPGROUP_SIZE == 0

        # Select this output tile's [BM, BN] slab from the leading
        # [NUM_TILES] axis, then this warp group's rows within it, as
        # one _view_row_major call (replacing the legacy
        # raw-pointer `ptr + idx * BM * BN` slab arithmetic). The
        # combined element offset is: output-tile slab base +
        # warp-group row block.
        var slab_offset = (
            Int(reduction_tile_idx) * BM * BN
            + Int(warp_group_local_idx) * slab_rows * BN
        )
        return _view_row_major[
            slab_scalar_count // WARPGROUP_SIZE, WARPGROUP_SIZE
        ](reduction_workspace, slab_offset)
