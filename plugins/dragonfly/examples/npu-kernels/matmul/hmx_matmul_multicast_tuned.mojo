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

from .utils import MulticastOps, DMAOps, DoubleBufferState, compute_dst_mask

from qaic_std.target import (
    AicJitEntryPointConfig,
    AicJitPointerArray,
    npu_get_buffer,
)

from qaic_std.qshim import (
    qshim_get_base_vtcm_addr,
    qshim_get_vtcm_size,
    qshim_query,
    QSHIM_QUERY_HMX_THREAD_ID,
    QSHIM_QUERY_NUM_CORES,
)

from qaic_std.hmx import (
    HMXMatmulDims,
    hmx_crouton_dims_from_flat,
    hmx_flat_dims_yd,
    hmx_matmul_bias_init_16b,
    hmx_crouton_matmul_16b,
    hmx_crouton_size_in_bytes,
    hmx_sync_hvx_and_dma_threads,
    hmx_sync_hvx_and_hmx_threads,
    HMX_ALIGNMENT,
    HMX_INPUT_ALIGNMENT,
    HMX_WEIGHT_ALIGNMENT,
)
from builtin_kernels.qaic.tile.hmx_crouton import (
    hmx_matmul_crouton_to_rm_16b,
    hmx_rm_matmul_lhs_to_crouton_16b,
    hmx_rm_matmul_rhs_to_crouton_16b,
)

from std.math import align_up, ceildiv
from std.sys import is_defined


# ===----------------------------------------------------------------------=== #
# Constants and Comptime Parameters
# ===----------------------------------------------------------------------=== #

comptime NUM_NSPS: Int = 16  # Total number of NSPs available;

# Element size in bytes for float16.
comptime DTYPE_SIZE: UInt32 = 2

# Crouton tiles require 32-way alignment on each dimension.
comptime ALIGN_CROUTON_DIM: UInt32 = 32

# Ping-pong buffer slot indices.
comptime PING: Int = 0
comptime PONG: Int = 1

# Total alignment padding reserved when laying out crouton scratch regions in VTCM.
comptime HMX_ALIGN_MEM_REQ: UInt32 = UInt32(
    (HMX_INPUT_ALIGNMENT * 2)
    + (HMX_INPUT_ALIGNMENT * 2)
    + HMX_ALIGNMENT
    + HMX_WEIGHT_ALIGNMENT
    + HMX_ALIGNMENT
)

# NSP 0 is the designated sender that fetches RHS from DDR and multicasts it.
comptime SENDER_NSP: UInt32 = 0
comptime dst_mask = compute_dst_mask[NUM_NSPS]()

# ===-----------------------------------------------------------------------===#
# Tiling Kernel with Multicast
# ===-----------------------------------------------------------------------===#


# NOTE: have to check why nsp sync is slowing down the pipeline;


@align(128)
struct TilingHmxMatmulMulticast:
    # Thread and NSP info
    var thread_id: UInt32
    var nsp_id: UInt32
    var hmx_tid: UInt32
    var dma_tid: UInt32

    # DDR pointers for output and both inputs.
    @__allow_legacy_any_origin_fields
    var dst_ptr: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var lhs_ptr: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var rhs_ptr: Pointer[UInt8, MutUnsafeAnyOrigin]

    # Inter-NSP problem shape assigned to this core.
    var num_inter_rows: UInt32
    var num_inter_cols: UInt32
    var lhs_stride: UInt32
    var rhs_stride: UInt32
    var dst_stride: UInt32
    var k: UInt32

    # Intra-NSP tile shape.
    var num_intra_rows: UInt32
    var num_intra_cols: UInt32
    var last_rows: UInt32
    var last_cols: UInt32
    var num_row_tiles: UInt32
    var num_col_tiles: UInt32

    # Current tile dimensions per ping-pong slot.
    var rows: Array[UInt32, 2]
    var cols: Array[UInt32, 2]

    # Row-major VTCM staging buffers (ping and pong).
    @__allow_legacy_any_origin_fields
    var lhs_buf: Array[Pointer[UInt8, MutUnsafeAnyOrigin], 2]

    @__allow_legacy_any_origin_fields
    var rhs_buf: Array[Pointer[UInt8, MutUnsafeAnyOrigin], 2]

    @__allow_legacy_any_origin_fields
    var out_buf: Array[Pointer[UInt8, MutUnsafeAnyOrigin], 2]

    # Crouton scratch regions in VTCM.
    @__allow_legacy_any_origin_fields
    var lhs_crouton: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var rhs_crouton: Pointer[UInt8, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var out_crouton: Pointer[UInt8, MutUnsafeAnyOrigin]

    # state for double buffering logic..
    var state: DoubleBufferState

    # DMA handles for in flight transfers.
    var lhs_dma_handle: Array[UInt32, 2]
    var rhs_dma_handle: Array[UInt32, 2]
    var out_dma_handle: Array[UInt32, 2]

    # Flags to skip redundant RHS transfers when reusing data from a prior row tile.
    var rhs_data_transfer_flag: Bool
    var rhs_crouton_conv_flag: Bool

    # Row origin of the current row tile in the output matrix.
    var curr_row_start: UInt32
    var tile_mode: UInt32

    # Multicast configuration for the current nsp.
    var is_sender: Bool  # True for NSP 0 in row-split mode
    var dst_nsp_mask: UInt32  # Bitmask of receiver NSPs for the multicast call

    # VTCM offsets for rhs buffers, used by multicast;
    var rhs_vtcm_offset: Array[UInt32, 2]

    def __init__(
        out self,
        entry_config: Pointer[AicJitEntryPointConfig, MutUnsafeAnyOrigin],
        pointer_array: Pointer[AicJitPointerArray, MutUnsafeAnyOrigin],
    ):
        var config = entry_config[]
        self.thread_id = UInt32(config.thread_id)
        self.nsp_id = UInt32(config.core_id)

        self.hmx_tid = Self.query_u32(QSHIM_QUERY_HMX_THREAD_ID)
        self.dma_tid = self.hmx_tid

        self.dst_ptr = Pointer[UInt8, MutUnsafeAnyOrigin].unsafe_dangling()
        self.lhs_ptr = Pointer[UInt8, MutUnsafeAnyOrigin].unsafe_dangling()
        self.rhs_ptr = Pointer[UInt8, MutUnsafeAnyOrigin].unsafe_dangling()

        self.num_inter_rows = 0
        self.num_inter_cols = 0
        self.lhs_stride = 0
        self.rhs_stride = 0
        self.dst_stride = 0
        self.k = 0

        self.num_intra_rows = 0
        self.num_intra_cols = 0
        self.last_rows = 0
        self.last_cols = 0
        self.num_row_tiles = 0
        self.num_col_tiles = 0

        self.rows = [0, 0]
        self.cols = [0, 0]

        self.lhs_buf = Array[Pointer[UInt8, MutUnsafeAnyOrigin], 2](
            uninitialized=True
        )
        self.rhs_buf = Array[Pointer[UInt8, MutUnsafeAnyOrigin], 2](
            uninitialized=True
        )
        self.out_buf = Array[Pointer[UInt8, MutUnsafeAnyOrigin], 2](
            uninitialized=True
        )

        self.lhs_crouton = Pointer[UInt8, MutUnsafeAnyOrigin].unsafe_dangling()
        self.rhs_crouton = Pointer[UInt8, MutUnsafeAnyOrigin].unsafe_dangling()
        self.out_crouton = Pointer[UInt8, MutUnsafeAnyOrigin].unsafe_dangling()

        self.state = DoubleBufferState()

        self.lhs_dma_handle = [0, 0]
        self.rhs_dma_handle = [0, 0]
        self.out_dma_handle = [0, 0]

        self.rhs_data_transfer_flag = True
        self.rhs_crouton_conv_flag = True
        self.curr_row_start = 0
        self.tile_mode = 0
        self.is_sender = self.nsp_id == SENDER_NSP
        self.dst_nsp_mask = dst_mask
        self.rhs_vtcm_offset = [0, 0]

        var c_ptr = npu_get_buffer[UInt8](pointer_array, 0)
        var a_ptr = npu_get_buffer[UInt8](pointer_array, 1)
        var b_ptr = npu_get_buffer[UInt8](pointer_array, 2)
        var m = npu_get_buffer[UInt32](pointer_array, 3)[0]
        self.k = npu_get_buffer[UInt32](pointer_array, 4)[0]
        var n = npu_get_buffer[UInt32](pointer_array, 5)[0]
        # as of now, use all the nsps
        _ = npu_get_buffer[UInt32](pointer_array, 6)[0]
        self.tile_mode = npu_get_buffer[UInt32](pointer_array, 7)[0]

        # tile_mode == 0: row-split, all nsps share rhs, nsp 0 multicasts it
        # each nsp fetches its own lhs slice
        if self.tile_mode == UInt32(0):
            var rows_per_core = m // UInt32(NUM_NSPS)
            var row_start = self.nsp_id * rows_per_core
            var rows_this_core = rows_per_core
            if self.nsp_id == UInt32(NUM_NSPS) - 1:
                rows_this_core = m - row_start

            self.dst_ptr = c_ptr.unsafe_offset(Int(row_start * n * DTYPE_SIZE))
            self.lhs_ptr = a_ptr.unsafe_offset(
                Int(row_start * self.k * DTYPE_SIZE)
            )
            self.rhs_ptr = b_ptr  # full RHS shared by all NSPs
            self.num_inter_rows = rows_this_core
            self.num_inter_cols = n

        # tile_mode != 0: col split, each nsp fetches its own rhs slice
        # and all nsps share the full LHS; nsp 0 multicasts its LHS slice to other nsps
        else:
            var cols_per_core = n // UInt32(NUM_NSPS)
            var col_start = self.nsp_id * cols_per_core
            var cols_this_core = cols_per_core
            if self.nsp_id == UInt32(NUM_NSPS) - 1:
                cols_this_core = n - col_start

            self.dst_ptr = c_ptr.unsafe_offset(Int(col_start * DTYPE_SIZE))
            self.lhs_ptr = a_ptr  # full LHS shared by all NSPs
            self.rhs_ptr = b_ptr.unsafe_offset(
                Int(col_start * DTYPE_SIZE)
            )  # each NSP's column slice
            self.num_inter_rows = m
            self.num_inter_cols = cols_this_core

        self.lhs_stride = self.k
        self.rhs_stride = n
        self.dst_stride = n

        self.setup_intra_tiling()
        self.setup_vtcm_buffers()

    @staticmethod
    @inline(.always)
    def query_u32(attr: UInt32) -> UInt32:
        var val: Int64 = 0
        _ = qshim_query(attr, Pointer(to=val))
        return UInt32(val)

    @staticmethod
    @inline(.always)
    def vtcm_alloc_aligned(
        vtcm_base: Pointer[UInt8, MutUnsafeAnyOrigin],
        mut vtcm_used: UInt32,
        size: UInt32,
        alignment: Int,
    ) -> Pointer[UInt8, MutUnsafeAnyOrigin]:
        var aligned_offset = UInt32(align_up(Int(vtcm_used), Int(alignment)))
        vtcm_used = aligned_offset + size
        return vtcm_base.unsafe_offset(Int(aligned_offset))

    @inline(.always)
    def has_work(self) -> Bool:
        return self.num_inter_rows != 0 and self.num_inter_cols != 0

    def setup_intra_tiling(mut self):
        var k_aligned = UInt32(align_up(Int(self.k), Int(ALIGN_CROUTON_DIM)))
        var vtcm_size = UInt32(qshim_get_vtcm_size())

        var num_intra_rows: UInt32 = 0
        var num_intra_cols: UInt32 = self.num_inter_cols

        var min_cols: UInt32 = (
            64 if self.num_inter_cols > 512 else ALIGN_CROUTON_DIM
        )
        var num_cols: UInt32 = (
            min_cols if min_cols <= self.num_inter_cols else self.num_inter_cols
        )
        # N-partition: start from out_cols to prefer wider column tiles
        comptime if is_defined["partitionN"]():
            num_cols = UInt32(
                (Int(self.num_inter_cols) // Int(ALIGN_CROUTON_DIM))
                * Int(ALIGN_CROUTON_DIM)
            )
            if num_cols == 0:
                num_cols = ALIGN_CROUTON_DIM

        while num_cols >= ALIGN_CROUTON_DIM:
            num_intra_cols = num_cols

            var mem_req_rhs = (
                num_cols * k_aligned * DTYPE_SIZE * 3 + HMX_ALIGN_MEM_REQ
            )

            var rows_scale: UInt32 = ((self.k + num_cols) * DTYPE_SIZE * 2) + (
                (k_aligned + num_cols) * DTYPE_SIZE
            )
            if rows_scale == 0:
                rows_scale = 1

            if vtcm_size > mem_req_rhs:
                num_intra_rows = (
                    ((vtcm_size - mem_req_rhs) // rows_scale)
                    // ALIGN_CROUTON_DIM
                ) * ALIGN_CROUTON_DIM
            if num_intra_rows > 0:
                break

            if num_cols == ALIGN_CROUTON_DIM:
                break

            num_cols = num_cols - ALIGN_CROUTON_DIM
        # If all rows fit in one tile, try to widen the column count.
        if num_intra_rows >= self.num_inter_rows and num_intra_rows != 0:
            num_intra_rows = self.num_inter_rows

            var rows_aligned = UInt32(
                align_up(Int(self.num_inter_rows), Int(ALIGN_CROUTON_DIM))
            )

            var mem_req_lhs = (
                self.num_inter_rows * self.k * DTYPE_SIZE * 2
            ) + (rows_aligned * k_aligned * DTYPE_SIZE + HMX_ALIGN_MEM_REQ)

            var cols_scale: UInt32 = (
                (self.k + self.num_inter_rows) * DTYPE_SIZE * 2
            ) + ((k_aligned + rows_aligned) * DTYPE_SIZE)

            if cols_scale == 0:
                cols_scale = 1

            var calc_cols: UInt32 = self.num_inter_cols
            if vtcm_size > mem_req_lhs:
                calc_cols = (vtcm_size - mem_req_lhs) // cols_scale

            if calc_cols > min_cols:
                calc_cols = (calc_cols // min_cols) * min_cols

            if calc_cols > 0 and calc_cols < self.num_inter_cols:
                num_intra_cols = calc_cols
            else:
                num_intra_cols = self.num_inter_cols
        # Fallback: use the minimum tile size if nothing fit above.
        if num_intra_rows == 0:
            num_intra_rows = self.num_inter_rows
            if num_intra_rows > ALIGN_CROUTON_DIM:
                num_intra_rows = ALIGN_CROUTON_DIM

            num_intra_cols = self.num_inter_cols
            if num_intra_cols > min_cols:
                num_intra_cols = min_cols

        # clamping...
        if num_intra_rows > self.num_inter_rows:
            num_intra_rows = self.num_inter_rows

        if num_intra_cols > self.num_inter_cols:
            num_intra_cols = self.num_inter_cols

        self.num_intra_rows = num_intra_rows
        self.num_intra_cols = num_intra_cols

        self.num_row_tiles = UInt32(
            ceildiv(Int(self.num_inter_rows), Int(self.num_intra_rows))
        )
        self.num_col_tiles = UInt32(
            ceildiv(Int(self.num_inter_cols), Int(self.num_intra_cols))
        )
        # Tail tile sizes for the last row and column tiles.
        self.last_rows = self.num_inter_rows - (
            self.num_intra_rows * (self.num_row_tiles - 1)
        )
        self.last_cols = self.num_inter_cols - (
            self.num_intra_cols * (self.num_col_tiles - 1)
        )

        self.rows[PING] = self.num_intra_rows
        self.rows[PONG] = self.num_intra_rows
        self.cols[PING] = self.num_intra_cols
        self.cols[PONG] = self.num_intra_cols

    def setup_vtcm_buffers(mut self):
        var k_aligned = UInt32(align_up(Int(self.k), Int(ALIGN_CROUTON_DIM)))
        var vtcm_base = qshim_get_base_vtcm_addr()
        var vtcm_used: UInt32 = 0

        var m = self.num_intra_rows
        var n = self.num_intra_cols

        var lhs_bytes = m * self.k * DTYPE_SIZE
        var rhs_bytes = self.k * n * DTYPE_SIZE
        var out_bytes = m * n * DTYPE_SIZE

        var rows_aligned = UInt32(align_up(Int(m), Int(ALIGN_CROUTON_DIM)))
        var cols_aligned = UInt32(align_up(Int(n), Int(ALIGN_CROUTON_DIM)))

        var lhs_cr_bytes = rows_aligned * k_aligned * DTYPE_SIZE
        var rhs_cr_bytes = k_aligned * cols_aligned * DTYPE_SIZE
        var out_cr_bytes = rows_aligned * cols_aligned * DTYPE_SIZE
        # Allocate ping-pong LHS staging buffers.
        self.lhs_buf[PING] = Self.vtcm_alloc_aligned(
            vtcm_base, vtcm_used, lhs_bytes, HMX_INPUT_ALIGNMENT
        )
        self.lhs_buf[PONG] = Self.vtcm_alloc_aligned(
            vtcm_base, vtcm_used, lhs_bytes, HMX_INPUT_ALIGNMENT
        )

        # Allocate ping-pong RHS staging buffers, recording their VTCM offsets
        # so the sender can reference them in the multicast call.
        self.rhs_vtcm_offset[PING] = UInt32(
            align_up(Int(vtcm_used), HMX_INPUT_ALIGNMENT)
        )
        self.rhs_buf[PING] = Self.vtcm_alloc_aligned(
            vtcm_base, vtcm_used, rhs_bytes, HMX_INPUT_ALIGNMENT
        )

        self.rhs_vtcm_offset[PONG] = UInt32(
            align_up(Int(vtcm_used), HMX_INPUT_ALIGNMENT)
        )
        self.rhs_buf[PONG] = Self.vtcm_alloc_aligned(
            vtcm_base, vtcm_used, rhs_bytes, HMX_INPUT_ALIGNMENT
        )
        # Allocate crouton scratch regions (RHS, LHS, output).
        self.rhs_crouton = Self.vtcm_alloc_aligned(
            vtcm_base, vtcm_used, rhs_cr_bytes, HMX_WEIGHT_ALIGNMENT
        )
        self.lhs_crouton = Self.vtcm_alloc_aligned(
            vtcm_base, vtcm_used, lhs_cr_bytes, HMX_ALIGNMENT
        )
        self.out_crouton = Self.vtcm_alloc_aligned(
            vtcm_base, vtcm_used, out_cr_bytes, HMX_ALIGNMENT
        )
        # Output staging buffers follow immediately after the crouton regions.
        self.out_buf[PING] = vtcm_base.unsafe_offset(Int(vtcm_used))
        vtcm_used = vtcm_used + out_bytes
        self.out_buf[PONG] = vtcm_base.unsafe_offset(Int(vtcm_used))

    @inline(.always)
    def nsp_prefetch_first_lhs_tile(mut self, row_tile: Int):
        self.curr_row_start = UInt32(row_tile) * self.num_intra_rows
        var curr_rows = self.num_intra_rows

        if UInt32(row_tile) == self.num_row_tiles - 1:
            curr_rows = self.last_rows

        self.rows[PING] = curr_rows
        self.rows[PONG] = curr_rows

        var src_ptr = self.lhs_ptr.unsafe_offset(
            Int(self.curr_row_start * self.lhs_stride * DTYPE_SIZE)
        )

        var lhs_bytes = curr_rows * self.k * DTYPE_SIZE

        # in row tile mode, LHS is fetched from DDR via DMA on every NSP.
        if self.tile_mode == 0:
            self.lhs_dma_handle[PING] = DMAOps.submit_linear(
                self.thread_id,
                src_ptr,
                lhs_bytes,
                self.lhs_buf[PING],
                True,
                0,
            )

        # in column tile mode, NSP 0 fetches the full LHS and multicasts it to other NSPs.
        if self.tile_mode != 0:
            if self.is_sender:
                self.lhs_dma_handle[PING] = DMAOps.submit_linear(
                    self.thread_id,
                    src_ptr,
                    lhs_bytes,
                    self.lhs_buf[PING],
                    True,
                    0,
                )

    @inline(.always)
    def nsp_prefetch_first_rhs_tile(mut self, row_tile: Int):
        self.cols[PING] = self.num_intra_cols
        self.cols[PONG] = self.num_intra_cols

        if self.num_col_tiles == 1:
            self.cols[PING] = self.last_cols
            self.cols[PONG] = self.last_cols

        # On subsequent row tiles, skip RHS transfers if the data is still valid.
        self.rhs_data_transfer_flag = True
        self.rhs_crouton_conv_flag = True

        if row_tile != 0:
            if self.num_col_tiles <= 2:
                self.rhs_data_transfer_flag = False
            if self.num_col_tiles == 1:
                self.rhs_crouton_conv_flag = False

        if self.rhs_data_transfer_flag:
            if self.is_sender and self.tile_mode == 0:
                comptime if is_defined["packb"]():
                    # packed B: linear DMA of K*cols contiguous bytes
                    var rhs_bytes = (
                        self.cols[self.state.curr] * self.k * DTYPE_SIZE
                    )
                    self.rhs_dma_handle[self.state.curr] = DMAOps.submit_linear(
                        self.thread_id,
                        self.rhs_ptr,
                        rhs_bytes,
                        self.rhs_buf[self.state.curr],
                        True,
                        0,
                    )
                else:
                    self.rhs_dma_handle[
                        self.state.curr
                    ] = DMAOps.nsp_dma_submit(
                        self.thread_id,
                        self.rhs_ptr,
                        self.rhs_buf[self.state.curr],
                        self.k,
                        self.cols[self.state.curr] * DTYPE_SIZE,
                        self.cols[self.state.curr] * DTYPE_SIZE,
                        self.rhs_stride * DTYPE_SIZE,
                        0,
                    )

            if self.tile_mode != 0:
                comptime if is_defined["packb"]():
                    # in col split mode, each NSP fetches its own RHS slice; no multicast
                    var rhs_bytes = (
                        self.cols[self.state.curr] * self.k * DTYPE_SIZE
                    )
                    self.rhs_dma_handle[self.state.curr] = DMAOps.submit_linear(
                        self.thread_id,
                        self.rhs_ptr,
                        rhs_bytes,
                        self.rhs_buf[self.state.curr],
                        True,
                        0,
                    )
                else:
                    self.rhs_dma_handle[
                        self.state.curr
                    ] = DMAOps.nsp_dma_submit(
                        self.thread_id,
                        self.rhs_ptr,
                        self.rhs_buf[self.state.curr],
                        self.k,
                        self.cols[self.state.curr] * DTYPE_SIZE,
                        self.cols[self.state.curr] * DTYPE_SIZE,
                        self.rhs_stride * DTYPE_SIZE,
                        0,
                    )

    # start the pipeline for one row tile by pulling lhs and the first rhs tile...
    @inline(.always)
    def nsp_prefetch_first_tiles(mut self, row_tile: Int):
        if self.thread_id == self.dma_tid:
            self.nsp_prefetch_first_lhs_tile(row_tile)
            self.nsp_prefetch_first_rhs_tile(row_tile)

            if self.tile_mode == 0:
                _ = DMAOps.wait(self.lhs_dma_handle[PING])

            if self.tile_mode != 0:
                var curr_rows = self.num_intra_rows

                if UInt32(row_tile) == self.num_row_tiles - 1:
                    curr_rows = self.last_rows

                if self.is_sender:
                    _ = DMAOps.wait(self.lhs_dma_handle[PING])

                    _ = MulticastOps._multicast[
                        "_lhs_mc_offsets", num_nsps=NUM_NSPS, root_nsp=0
                    ](
                        self.thread_id,
                        self.lhs_buf[PING],
                        UInt32(0),  # LHS PING is always at offset 0 in VTCM
                        self.k * curr_rows * DTYPE_SIZE,
                        UInt32(PING),
                        self.dst_nsp_mask,
                    )

                # receivers will be waiting on this sender on the nsp syncpoint.
                else:
                    _ = MulticastOps.wait(UInt32(PING))

                # NOTE: using nsp sync is working but slowing down the pipeline;
                # # before proceeding, ensure all NSPs have received the first tiles via multicast and are in sync...
                _ = MulticastOps.sync_nsps()

    # while compute is busy on the current tile, queue the next rhs tile
    @inline(.always)
    def nsp_prefetch_next_col_tile(mut self, col_tile: Int):
        if not self.rhs_data_transfer_flag:
            return

        if self.thread_id == self.dma_tid:
            var next_col_tile = UInt32(col_tile + 1) * self.num_intra_cols

            var cols_next_tile = self.num_intra_cols
            if UInt32(col_tile + 1) == self.num_col_tiles - 1:
                cols_next_tile = self.last_cols

            self.cols[self.state.next] = cols_next_tile

            # packed B: strip i starts at rhs_ptr + i * K * num_intra_cols
            # non-packed: strip i starts at rhs_ptr + i * num_intra_cols * DTYPE_SIZE (col offset only)
            var rhs_src_packed = self.rhs_ptr.unsafe_offset(
                Int(
                    UInt32(col_tile + 1)
                    * self.k
                    * self.num_intra_cols
                    * DTYPE_SIZE
                )
            )
            var rhs_src_unpacked = self.rhs_ptr.unsafe_offset(
                Int(next_col_tile * DTYPE_SIZE)
            )
            var rhs_bytes_next = cols_next_tile * self.k * DTYPE_SIZE

            if self.tile_mode == 0:
                if self.is_sender:
                    comptime if is_defined["packb"]():
                        self.rhs_dma_handle[
                            self.state.next
                        ] = DMAOps.submit_linear(
                            self.thread_id,
                            rhs_src_packed,
                            rhs_bytes_next,
                            self.rhs_buf[self.state.next],
                            True,
                            0,
                        )
                    else:
                        self.rhs_dma_handle[
                            self.state.next
                        ] = DMAOps.nsp_dma_submit(
                            self.thread_id,
                            rhs_src_unpacked,
                            self.rhs_buf[self.state.next],
                            self.k,
                            cols_next_tile * DTYPE_SIZE,
                            cols_next_tile * DTYPE_SIZE,
                            self.rhs_stride * DTYPE_SIZE,
                            0,
                        )

                    # in row tile mode, the sender is responsible for fetching and
                    # multicasting RHS tile to other NSPs.
                    var rhs_bytes = (
                        self.k * self.cols[self.state.curr] * DTYPE_SIZE
                    )
                    _ = DMAOps.wait(self.rhs_dma_handle[self.state.curr])

                    _ = MulticastOps._multicast[
                        "_rhs_mc_offsets", num_nsps=NUM_NSPS, root_nsp=0
                    ](
                        self.thread_id,
                        self.rhs_buf[self.state.curr],
                        self.rhs_vtcm_offset[self.state.curr],
                        rhs_bytes,
                        UInt32(self.state.curr),
                        self.dst_nsp_mask,
                    )

                else:
                    # receivers will be waiting on this sender on the nsp sync.
                    _ = MulticastOps.wait(UInt32(self.state.curr))

                # NOTE: using nsp sync is working but slowing down the pipeline;
                _ = MulticastOps.sync_nsps()

            if self.tile_mode != 0:
                # in column tile mode, each NSP fetches its own RHS slice; no multicast
                comptime if is_defined["packb"]():
                    self.rhs_dma_handle[self.state.next] = DMAOps.submit_linear(
                        self.thread_id,
                        rhs_src_packed,
                        rhs_bytes_next,
                        self.rhs_buf[self.state.next],
                        True,
                        0,
                    )
                else:
                    self.rhs_dma_handle[
                        self.state.next
                    ] = DMAOps.nsp_dma_submit(
                        self.thread_id,
                        rhs_src_unpacked,
                        self.rhs_buf[self.state.next],
                        self.k,
                        cols_next_tile * DTYPE_SIZE,
                        cols_next_tile * DTYPE_SIZE,
                        self.rhs_stride * DTYPE_SIZE,
                        0,
                    )

                _ = DMAOps.wait(self.rhs_dma_handle[self.state.curr])

    # this runs one full matmul tile through rhs/lhs crouton conversion, hmx and output unpack
    @inline(.always)
    def compute_hmx_matmul(self, col_tile: Int):
        """Converts inputs to crouton layout, runs HMX matmul, and unpacks the output.
        """
        var rows = self.rows[self.state.curr]
        var cols = self.cols[self.state.curr]

        var lhs_flat = hmx_flat_dims_yd(Int(rows), Int(self.k))
        var dims = HMXMatmulDims(Int(rows), Int(cols), Int(self.k))

        # HVX threads: pack RHS and (on the first column tile) LHS into crouton format.
        if self.thread_id != self.hmx_tid:
            if self.rhs_crouton_conv_flag:
                _ = hmx_rm_matmul_rhs_to_crouton_16b(
                    self.rhs_crouton,
                    self.rhs_buf[self.state.curr],
                    Pointer(to=dims.weight).unsafe_bitcast[UInt8](),
                    Int32(self.thread_id),
                )

            if col_tile == 0:
                _ = hmx_rm_matmul_lhs_to_crouton_16b(
                    self.lhs_crouton,
                    self.lhs_buf[PING],
                    Pointer(to=dims.lhs_crouton).unsafe_bitcast[UInt8](),
                    Pointer(to=lhs_flat).unsafe_bitcast[UInt8](),
                    Int32(self.thread_id),
                )

        hmx_sync_hvx_and_hmx_threads(self.thread_id)

        # HMX thread: execute the matrix multiply on the crouton-packed inputs.
        if self.thread_id == self.hmx_tid:
            _ = hmx_crouton_matmul_16b(
                self.out_crouton,
                self.lhs_crouton.as_imm(),
                self.rhs_crouton,
                Pointer(to=dims),
                clear_acc=True,
                write_dst=True,
            )

        hmx_sync_hvx_and_hmx_threads(self.thread_id)

        # HVX threads: unpack the crouton output back to row-major layout.
        if self.thread_id != self.hmx_tid:
            _ = hmx_matmul_crouton_to_rm_16b(
                self.out_buf[self.state.curr],
                self.out_crouton,
                Pointer(to=dims.out_flat).unsafe_bitcast[UInt8](),
                Pointer(to=dims.out_crouton).unsafe_bitcast[UInt8](),
                Int32(self.thread_id),
            )

    # write this tile back to ddr, then rotate the ping-pong states
    @inline(.always)
    def nsp_writeback_out_tile(mut self, col_tile: Int):
        if self.thread_id == self.dma_tid:
            var col_start = UInt32(col_tile) * self.num_intra_cols
            var rows = self.rows[self.state.curr]
            var cols = self.cols[self.state.curr]

            var dst = self.dst_ptr.unsafe_offset(
                Int(
                    ((self.curr_row_start * self.dst_stride) + col_start)
                    * DTYPE_SIZE
                )
            )

            # Fire the current tile writeback and wait only for the previous tile,
            # allowing the current writeback to overlap with the next compute tile.
            self.out_dma_handle[self.state.curr] = DMAOps.nsp_dma_submit(
                self.thread_id,
                self.out_buf[self.state.curr],
                dst,
                rows,
                cols * DTYPE_SIZE,
                self.dst_stride * DTYPE_SIZE,
                cols * DTYPE_SIZE,
                0,
            )

            if col_tile != 0:
                _ = DMAOps.wait(self.out_dma_handle[self.state.prev])

        self.state.toggle()

    # wait for the final prefetched rhs tile before computing on it
    @inline(.always)
    def nsp_dma_wait_tail_col_tile(mut self):
        if self.thread_id == self.dma_tid and self.rhs_data_transfer_flag:
            if self.tile_mode == 0:
                if self.is_sender:
                    var rhs_tail_bytes = self.k * self.last_cols * DTYPE_SIZE

                    _ = DMAOps.wait(self.rhs_dma_handle[self.state.curr])

                    _ = MulticastOps._multicast[
                        "_rhs_mc_offsets", num_nsps=NUM_NSPS, root_nsp=0
                    ](
                        self.thread_id,
                        self.rhs_buf[self.state.curr],
                        self.rhs_vtcm_offset[self.state.curr],
                        rhs_tail_bytes,
                        UInt32(self.state.curr),
                        self.dst_nsp_mask,
                    )
                else:
                    # receivers will be waiting on this sender on the nsp syncpoint.
                    _ = MulticastOps.wait(UInt32(self.state.curr))

                # NOTE: using nsp sync is working but slowing down the pipeline;
                # # before proceeding, ensure all NSPs have received the first tiles via multicast and are in sync...
                _ = MulticastOps.sync_nsps()

            if self.tile_mode != 0:
                _ = DMAOps.wait(self.rhs_dma_handle[self.state.curr])

        self.cols[self.state.curr] = self.last_cols

    # final writeback for the tail column tile...
    @inline(.always)
    def nsp_writeback_tail_col(mut self):
        """Submits and waits for the writeback of the last column tile."""

        if self.thread_id == self.dma_tid:
            var last_col_tile = self.num_col_tiles - 1
            var col_start = last_col_tile * self.num_intra_cols
            var rows = self.rows[self.state.curr]
            var cols = self.cols[self.state.curr]

            var dst = self.dst_ptr.unsafe_offset(
                Int(
                    ((self.curr_row_start * self.dst_stride) + col_start)
                    * DTYPE_SIZE
                )
            )

            self.out_dma_handle[self.state.curr] = DMAOps.nsp_dma_submit(
                self.thread_id,
                self.out_buf[self.state.curr],
                dst,
                rows,
                cols * DTYPE_SIZE,
                self.dst_stride * DTYPE_SIZE,
                cols * DTYPE_SIZE,
                1,
            )

            if self.num_col_tiles > 1:
                _ = DMAOps.wait(self.out_dma_handle[self.state.prev])

            _ = DMAOps.wait(self.out_dma_handle[self.state.curr])


# ===-----------------------------------------------------------------------===#
# VTCM Feasibility Check
# ===-----------------------------------------------------------------------===#


def is_tiling_across_common_dim_matmul_hmx(
    pointer_array: Pointer[AicJitPointerArray, MutUnsafeAnyOrigin],
) -> Bool:
    """Returns True if the minimum HMX tile (32x32x32) does not fit in VTCM.

    Computes the worst-case VTCM footprint for a single 32x32 output tile
    (ping-pong LHS/RHS staging, crouton workspaces, output buffers, and all
    alignment padding). Returns True if K-dimension tiling would be required,
    which is not yet implemented.
    """
    var nsp_vtcm_size = qshim_get_vtcm_size()

    var k_in = npu_get_buffer[UInt32](pointer_array, 4)[0]

    # Use minimum crouton-aligned tile dimensions for the feasibility check.
    var m: UInt32 = ALIGN_CROUTON_DIM
    var n: UInt32 = ALIGN_CROUTON_DIM
    var k = UInt32(align_up(Int(k_in), Int(ALIGN_CROUTON_DIM)))

    var vtcm_used_in_bytes: UInt32 = 0
    var vtcm_alignment_requirement: UInt32 = 0

    # Ping-pong LHS staging buffers.
    vtcm_used_in_bytes = vtcm_used_in_bytes + (m * k * DTYPE_SIZE * 2)
    vtcm_alignment_requirement = vtcm_alignment_requirement + UInt32(
        HMX_INPUT_ALIGNMENT * 2
    )

    # Ping-pong RHS staging buffers.
    vtcm_used_in_bytes = vtcm_used_in_bytes + (k * n * DTYPE_SIZE * 2)
    vtcm_alignment_requirement = vtcm_alignment_requirement + UInt32(
        HMX_INPUT_ALIGNMENT * 2
    )

    # RHS crouton workspace.
    var weight_size_in_bytes = (
        UInt32(align_up(Int(k), Int(ALIGN_CROUTON_DIM)))
        * UInt32(align_up(Int(n), Int(ALIGN_CROUTON_DIM)))
        * DTYPE_SIZE
    )
    vtcm_used_in_bytes = vtcm_used_in_bytes + weight_size_in_bytes
    vtcm_alignment_requirement = vtcm_alignment_requirement + UInt32(
        HMX_WEIGHT_ALIGNMENT
    )

    # LHS crouton workspace.
    var lhs_in_dims = hmx_flat_dims_yd(Int(m), Int(k))
    var lhs_crouton_dims = hmx_crouton_dims_from_flat(lhs_in_dims)
    var crouton_output_in_bytes = UInt32(
        hmx_crouton_size_in_bytes(lhs_crouton_dims)
    )
    vtcm_used_in_bytes = vtcm_used_in_bytes + crouton_output_in_bytes
    vtcm_alignment_requirement = vtcm_alignment_requirement + UInt32(
        HMX_ALIGNMENT
    )

    # Output crouton workspace.
    var out_flat_dims = hmx_flat_dims_yd(Int(m), Int(n))
    var out_crouton_dims = hmx_crouton_dims_from_flat(out_flat_dims)
    var matmul_crouton_size_in_bytes = UInt32(
        hmx_crouton_size_in_bytes(out_crouton_dims)
    )
    vtcm_used_in_bytes = vtcm_used_in_bytes + matmul_crouton_size_in_bytes
    vtcm_alignment_requirement = vtcm_alignment_requirement + UInt32(
        HMX_ALIGNMENT
    )

    # Ping-pong output staging buffers plus all alignment padding.
    vtcm_used_in_bytes = vtcm_used_in_bytes + (m * n * DTYPE_SIZE * 2)
    vtcm_used_in_bytes = vtcm_used_in_bytes + vtcm_alignment_requirement

    return vtcm_used_in_bytes > nsp_vtcm_size


# ===-----------------------------------------------------------------------===#
# Entry Point
# ===-----------------------------------------------------------------------===#


def multinsp_multithreaded_matmul_hmx_multicast_tuned_hf(
    entry_config: Pointer[AicJitEntryPointConfig, MutUnsafeAnyOrigin],
    pointer_array: Pointer[AicJitPointerArray, MutUnsafeAnyOrigin],
) -> UInt32:
    """NSP kernel entry point for the tiled multi-NSP HMX FP16 matmul with multicast RHS.
    """

    # as of now we only support tiling across M dimension with a shared RHS;
    # check if the problem dimensions would require tiling across K dimension, which is not yet implemented.
    var is_split_across_k_dim = is_tiling_across_common_dim_matmul_hmx(
        pointer_array
    )
    if is_split_across_k_dim:
        return UInt32(1)

    var thread_id = entry_config[].thread_id
    var hmx_thread_id = TilingHmxMatmulMulticast.query_u32(
        QSHIM_QUERY_HMX_THREAD_ID
    )

    # bias init is a one time hmx side init before the tiled loop starts
    if thread_id == hmx_thread_id:
        _ = hmx_matmul_bias_init_16b()
    hmx_sync_hvx_and_hmx_threads(thread_id)

    var kernel = TilingHmxMatmulMulticast(entry_config, pointer_array)

    for row_tile in range(Int(kernel.num_row_tiles)):
        # first stage of the pipeline:
        # preload lhs + first rhs tile so the first compute tile starts hot.
        kernel.nsp_prefetch_first_tiles(row_tile)

        for col_tile in range(Int(kernel.num_col_tiles) - 1):
            kernel.nsp_prefetch_next_col_tile(col_tile)

            hmx_sync_hvx_and_dma_threads(kernel.thread_id)

            kernel.compute_hmx_matmul(col_tile)

            hmx_sync_hvx_and_hmx_threads(kernel.thread_id)

            kernel.nsp_writeback_out_tile(col_tile)

            hmx_sync_hvx_and_dma_threads(kernel.thread_id)

        kernel.nsp_dma_wait_tail_col_tile()

        hmx_sync_hvx_and_dma_threads(kernel.thread_id)

        kernel.compute_hmx_matmul(Int(kernel.num_col_tiles) - 1)

        hmx_sync_hvx_and_hmx_threads(kernel.thread_id)

        kernel.nsp_writeback_tail_col()

        hmx_sync_hvx_and_dma_threads(kernel.thread_id)

    return 0
