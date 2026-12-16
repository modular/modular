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

from qaic_max._qaic_target_info import default_qaic_accelerator

from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max.host._qaic_profiling import (
    qaic_start_profiling,
    qaic_stop_profiling,
    qaic_is_profiling_active,
    QAIC_PROFILING_INFERENCE_TRACE_TYPE,
)
from qaic_max.host.qaic import (
    qaic_get_jit_device,
    qaic_allocate_jit_buffer,
    qaic_release_jit_buffer,
    qaic_load_jit_function,
    qaic_execute_jit_function,
    qaic_release_jit_function,
    qaic_copy_jit_buffer,
    QAicBuf,
    QAIC_BUFFER_TYPE_DEV_DDR,
    QAIC_DEV_BUF_IO_RW,
    QAIC_COPY_TO_DEVICE,
    QAIC_COPY_FROM_DEVICE,
)

from qaic_std.target import (
    AicJitEntryPointConfig,
    AicJitPointerArray,
    npu_get_buffer,
)
from qaic_max.target import compile_info_npu

from qaic_std.qshim import (
    qshim_get_base_vtcm_addr,
    qshim_get_vtcm_size,
    qshim_linear_udma_submit,
    #   qshim_2d_udma_submit,
    qshim_query,
    qshim_udma_wait,
    QShimUdmaDescCommonAttrs,
    #   QShim2DUdmaDescAttrs,
    QSHIM_QUERY_HMX_THREAD_ID,
    QSHIM_QUERY_NUM_CORES,
    to_aic_jit_ptr,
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
from std.compile import compile_info
from std.math import ceildiv, align_up
from std.pathlib import Path
from std.ffi import external_call
from std.time import perf_counter_ns
from std.sys import is_defined

from internal_utils import arg_parse

from helpers import cpu_matmul_f16

# ===-----------------------------------------------------------------------===#
# Constants
# ===-----------------------------------------------------------------------===#

comptime _STATUS_OK: UInt32 = 0

comptime DTYPE_SIZE: UInt32 = 2

# crouton tiles need 32-way alignment on dims
comptime ALIGN_CROUTON_DIM: UInt32 = 32

comptime PING: Int = 0
comptime PONG: Int = 1

comptime UINT16_MAX_U32: UInt32 = 65535

# alignment headroom that the reference kernel reserves before packing the
# crouton scratch regions in vtcm.
comptime HMX_ALIGN_MEM_REQ: UInt32 = UInt32(
    (HMX_INPUT_ALIGNMENT * 2)
    + (HMX_INPUT_ALIGNMENT * 2)
    + HMX_ALIGNMENT
    + HMX_WEIGHT_ALIGNMENT
    + HMX_ALIGNMENT
)


# ===-----------------------------------------------------------------------===#
# 2D DMA Support
# ===-----------------------------------------------------------------------===#


# this is a problem i dont see any reason why the mojo is defining the 2d descriptors (height, width as 32bit instead of 16)
# the rival c defined struct is defined as 32 bit for the height and width but only uses 16
# so we define our own 2d descriptor here... and also the 2d submit..
@fieldwise_init
struct QShim2DUdmaDescAttrs[common_origin: MutOrigin](TrivialRegisterPassable):
    # desc type and reserved bits are packed into the first 32b word..
    var desc_type_reserved: UInt32
    # height / width are laid out as 16b + 16b just like the c side expects
    var height: UInt16
    var width: UInt16
    # same idea for the stride pair...
    var dest_stride: UInt16
    var src_stride: UInt16
    # reserved 32b word from the descriptor
    var reserved: UInt32

    # common attrs ptr carries ordering / flags metadata
    var common_attrs: MutPointer[QShimUdmaDescCommonAttrs, Self.common_origin]


# this is just the raw ffi shim for the native 2d dma submit...
@inline(.always)
def qshim_2d_udma_submit[
    common_origin: MutOrigin, //
](
    thread_id: UInt32,
    src: ImmPointer[UInt8, _],
    dst: MutPointer[UInt8, _],
    udma_desc_attrs: MutPointer[QShim2DUdmaDescAttrs[common_origin], _],
    require_handle: Bool,
    status: MutPointer[UInt32, _],
) -> UInt32:
    return external_call["qshim2DUdmaSubmit", UInt32](
        thread_id,
        UInt64(UInt32(Int(src))),
        UInt64(UInt32(Int(dst))),
        udma_desc_attrs,
        require_handle,
        status,
    )


# small dma helper group mirroring the clean helper style from softmax.
struct DMAOps:
    @staticmethod
    @inline(.always)
    def submit_linear(
        thread_id: UInt32,
        src: Pointer[UInt8, MutAnyOrigin],
        size: UInt32,
        dst: Pointer[UInt8, MutAnyOrigin],
        require_handle: Bool,
        order: UInt32,
    ) -> UInt32:
        var attrs = QShimUdmaDescCommonAttrs(order_and_reserved=order)
        var status: UInt32 = _STATUS_OK
        return qshim_linear_udma_submit(
            thread_id,
            to_aic_jit_ptr(src),
            size,
            to_aic_jit_ptr(dst),
            Pointer(to=attrs),
            require_handle,
            Pointer(to=status),
        )

    # a 2d submit but implemented using linear submits,
    # This is a fallback impl for submit_2d_unsafe
    @staticmethod
    @inline(.always)
    def _custom_submits_2d(
        thread_id: UInt32,
        src: Pointer[UInt8, MutAnyOrigin],
        dst: Pointer[UInt8, MutAnyOrigin],
        height: UInt32,
        width_bytes: UInt32,
        dst_stride_bytes: UInt32,
        src_stride_bytes: UInt32,
        require_handle: Bool,
        order: UInt32,
    ) -> UInt32:
        var last_handle: UInt32 = 0
        # basically walk row by row and emit linear chunks...
        for i in range(Int(height)):
            var src_row = src.unsafe_offset(i * Int(src_stride_bytes))
            var dst_row = dst.unsafe_offset(i * Int(dst_stride_bytes))
            var bytes_done: UInt32 = 0
            while bytes_done < width_bytes:
                var chunk = width_bytes - bytes_done
                # native linear dma also has the 16-bit transfer size cap...
                if chunk > UINT16_MAX_U32:
                    chunk = UINT16_MAX_U32

                var is_last = False
                # only the final chunk of the final row carries the requested handle
                if i == Int(height) - 1 and bytes_done + chunk >= width_bytes:
                    is_last = require_handle

                last_handle = Self.submit_linear(
                    thread_id,
                    (src_row.unsafe_offset(Int(bytes_done))),
                    chunk,
                    (dst_row.unsafe_offset(Int(bytes_done))),
                    is_last,
                    order,
                )
                bytes_done = bytes_done + chunk
        return last_handle

    # build the compact 2d descriptor and issue the native submit...
    @staticmethod
    def submit_2d_unsafe(
        thread_id: UInt32,
        src: Pointer[UInt8, MutAnyOrigin],
        dst: Pointer[UInt8, MutAnyOrigin],
        height: UInt32,
        width: UInt32,
        dest_stride: UInt32,
        src_stride: UInt32,
        require_handle: Bool,
        order: UInt32,
    ) -> UInt32:
        var common_attrs = QShimUdmaDescCommonAttrs(order_and_reserved=order)

        # the hw descriptor wants all of these as 16b values...
        var h16 = height.cast[.uint16]()
        var w16 = width.cast[.uint16]()
        var dest16 = dest_stride.cast[.uint16]()
        var src16 = src_stride.cast[.uint16]()

        # tried using the bit trick, but this is not working for some reason!!!
        # var height_width: UInt32 = (h16.cast[DType.uint32]() << 16) | w16.cast[DType.uint32]()
        # var dest_src_stride: UInt32 = (dest16.cast[DType.uint32]() << 16) | src16.cast[DType.uint32]()

        var dma_attrs = QShim2DUdmaDescAttrs(
            desc_type_reserved=0,
            height=h16,
            width=w16,
            dest_stride=dest16,
            src_stride=src16,
            reserved=0,
            common_attrs=Pointer(to=common_attrs),
        )
        var status: UInt32 = _STATUS_OK
        return qshim_2d_udma_submit(
            thread_id,
            src,
            dst,
            Pointer(to=dma_attrs),
            require_handle,
            Pointer(to=status),
        )


# this helper decides whether we can use one native 2d dma or need to break it up...
def nsp_2d_udma_submit(
    thread_id: UInt32,
    src_ptr: Pointer[UInt8, MutAnyOrigin],
    dst_ptr: Pointer[UInt8, MutAnyOrigin],
    height: UInt32,
    width: UInt32,
    dest_stride: UInt32,
    src_stride: UInt32,
    udma_desc_attrs_order: UInt32,
) -> UInt32:
    # Fast path: one native 2D descriptor.
    var dma_handle: UInt32 = 0

    if (
        dest_stride <= UINT16_MAX_U32
        and src_stride <= UINT16_MAX_U32
        and height <= UINT16_MAX_U32
    ):
        return DMAOps.submit_2d_unsafe(
            thread_id,
            src_ptr,
            dst_ptr,
            height,
            width,
            dest_stride,
            src_stride,
            True,
            udma_desc_attrs_order,
        )

    # Fallback 1: strides exceed 16-bit limits => break into linear copies.
    if dest_stride > UINT16_MAX_U32 or src_stride > UINT16_MAX_U32:
        for i in range(Int(height)):
            var dst_row = dst_ptr.unsafe_offset(i * Int(dest_stride))
            var src_row = src_ptr.unsafe_offset(i * Int(src_stride))
            var j: UInt32 = 0

            # width can also exceed what one linear submit can carry...
            while j < width:
                var num_elements = width - j
                if num_elements > UINT16_MAX_U32:
                    num_elements = UINT16_MAX_U32

                var last_iteration = (i == Int(height) - 1) and (
                    j + num_elements >= width
                )

                var dst_chunk = dst_row.unsafe_offset(Int(j))
                var src_chunk = src_row.unsafe_offset(Int(j))

                if not last_iteration:
                    _ = DMAOps.submit_linear(
                        thread_id,
                        src_chunk,
                        num_elements,
                        dst_chunk,
                        False,
                        0,
                    )
                else:
                    dma_handle = DMAOps.submit_linear(
                        thread_id,
                        src_chunk,
                        num_elements,
                        dst_chunk,
                        True,
                        1,
                    )
                j = j + num_elements
        return dma_handle

    # Fallback 2: height exceeds 16-bit limits => split into multiple 2D DMAs.
    var i: UInt32 = 0
    while i < height:
        var dst_row = dst_ptr.unsafe_offset(Int(i * dest_stride))
        var src_row = src_ptr.unsafe_offset(Int(i * src_stride))

        var rows_this_iter = height - i
        if rows_this_iter > UINT16_MAX_U32:
            rows_this_iter = UINT16_MAX_U32

        var last_iter = i + rows_this_iter >= height
        var order: UInt32 = 0
        if last_iter:
            order = 1
        dma_handle = DMAOps.submit_2d_unsafe(
            thread_id,
            src_row,
            dst_row,
            rows_this_iter,
            width,
            dest_stride,
            src_stride,
            last_iter,
            order,
        )
        i = i + rows_this_iter

    return dma_handle


# this is basically a tiling kernel that contains all the api;s as well
# simplifies the entry kernel
@align(128)
struct TilingHmxMatmul:
    var thread_id: UInt32
    var nsp_id: UInt32
    var hmx_tid: UInt32
    var dma_tid: UInt32

    # ddr pointers for output and both inputs
    @__allow_legacy_any_origin_fields
    var dst_ptr: Pointer[UInt8, MutAnyOrigin]

    @__allow_legacy_any_origin_fields
    var lhs_ptr: Pointer[UInt8, MutAnyOrigin]

    @__allow_legacy_any_origin_fields
    var rhs_ptr: Pointer[UInt8, MutAnyOrigin]

    # inter-nsp problem shape assigned to this core...
    var num_inter_rows: UInt32
    var num_inter_cols: UInt32
    var lhs_stride: UInt32
    var rhs_stride: UInt32
    var dst_stride: UInt32
    var k: UInt32
    var k_aligned: UInt32

    # intra tile shape inside one nsp...
    var num_intra_rows: UInt32
    var num_intra_cols: UInt32
    var last_rows: UInt32
    var last_cols: UInt32
    var num_row_tiles: UInt32
    var num_col_tiles: UInt32

    # current tile dims carried per ping-pong state
    var vtcm_rows: Array[UInt32, 2]
    var vtcm_cols: Array[UInt32, 2]

    # row-major vtcm staging buffers...
    @__allow_legacy_any_origin_fields
    var lhs_buf: Array[Pointer[UInt8, MutAnyOrigin], 2]

    @__allow_legacy_any_origin_fields
    var rhs_buf: Array[Pointer[UInt8, MutAnyOrigin], 2]

    @__allow_legacy_any_origin_fields
    var out_buf: Array[Pointer[UInt8, MutAnyOrigin], 2]

    # crouton work regions in vtcm, basically this is scratch region
    @__allow_legacy_any_origin_fields
    var lhs_crouton: Pointer[UInt8, MutAnyOrigin]

    @__allow_legacy_any_origin_fields
    var rhs_crouton: Pointer[UInt8, MutAnyOrigin]

    @__allow_legacy_any_origin_fields
    var out_crouton: Pointer[UInt8, MutAnyOrigin]

    # these are state indices for double buffering logic..
    var prev: Int
    var curr: Int
    var next: Int

    # handles that are used by dma sumbits..  # spellchecker:disable-line
    var lhs_dma_handle: Array[UInt32, 2]
    var rhs_dma_handle: Array[UInt32, 2]
    var out_dma_handle: Array[UInt32, 2]

    # these let us skip rhs work when the previous row tile already left valid data
    var rhs_data_transfer_flag: Bool
    var rhs_crouton_conv_flag: Bool

    # current row tile origin in the output matrix
    var curr_row_start: UInt32

    # set up all runtime state needed for the tiled hmx matmul pipeline
    # basically this is both inter and intra tiling...
    def __init__(
        out self,
        entry_config: Pointer[AicJitEntryPointConfig, MutAnyOrigin],
        pointer_array: Pointer[AicJitPointerArray, MutAnyOrigin],
    ):
        var config = entry_config[]
        self.thread_id = UInt32(config.thread_id)
        self.nsp_id = UInt32(config.core_id)

        self.hmx_tid = Self.query_u32(QSHIM_QUERY_HMX_THREAD_ID)
        self.dma_tid = self.hmx_tid

        self.dst_ptr = Pointer[UInt8, MutAnyOrigin].unsafe_dangling()
        self.lhs_ptr = Pointer[UInt8, MutAnyOrigin].unsafe_dangling()
        self.rhs_ptr = Pointer[UInt8, MutAnyOrigin].unsafe_dangling()

        self.num_inter_rows = 0
        self.num_inter_cols = 0
        self.lhs_stride = 0
        self.rhs_stride = 0
        self.dst_stride = 0
        self.k = 0
        self.k_aligned = 0

        self.num_intra_rows = 0
        self.num_intra_cols = 0
        self.last_rows = 0
        self.last_cols = 0
        self.num_row_tiles = 0
        self.num_col_tiles = 0

        self.vtcm_rows = [0, 0]
        self.vtcm_cols = [0, 0]

        self.lhs_buf = Array[Pointer[UInt8, MutAnyOrigin], 2](
            uninitialized=True
        )
        self.rhs_buf = Array[Pointer[UInt8, MutAnyOrigin], 2](
            uninitialized=True
        )
        self.out_buf = Array[Pointer[UInt8, MutAnyOrigin], 2](
            uninitialized=True
        )

        self.lhs_crouton = Pointer[UInt8, MutAnyOrigin].unsafe_dangling()
        self.rhs_crouton = Pointer[UInt8, MutAnyOrigin].unsafe_dangling()
        self.out_crouton = Pointer[UInt8, MutAnyOrigin].unsafe_dangling()

        self.prev = PONG
        self.curr = PING
        self.next = PONG

        self.lhs_dma_handle = [0, 0]
        self.rhs_dma_handle = [0, 0]
        self.out_dma_handle = [0, 0]

        self.rhs_data_transfer_flag = True
        self.rhs_crouton_conv_flag = True

        self.curr_row_start = 0

        # shapes / config that are provided by host...
        var c_ptr = npu_get_buffer[UInt8](pointer_array, 0)
        var a_ptr = npu_get_buffer[UInt8](pointer_array, 1)
        var b_ptr = npu_get_buffer[UInt8](pointer_array, 2)
        var m = npu_get_buffer[UInt32](pointer_array, 3).unsafe_offset(0)[]
        var k = npu_get_buffer[UInt32](pointer_array, 4).unsafe_offset(0)[]
        var n = npu_get_buffer[UInt32](pointer_array, 5).unsafe_offset(0)[]
        var max_cores = npu_get_buffer[UInt32](pointer_array, 6).unsafe_offset(
            0
        )[]
        var tile_mode = npu_get_buffer[UInt32](pointer_array, 7).unsafe_offset(
            0
        )[]

        # cap the requested core count to what the target actually exposes
        var num_cores = Self.query_u32(QSHIM_QUERY_NUM_CORES)
        if max_cores == 0 or max_cores > num_cores:
            max_cores = num_cores

        self.k = k
        self.k_aligned = UInt32(align_up(Int(k), Int(ALIGN_CROUTON_DIM)))

        # tile_mode == 0 means split across rows...
        # means when the lhs has more data than cores, we split the rows
        if tile_mode == UInt32(0):
            var rows_per_core = m // max_cores
            var row_start = self.nsp_id * rows_per_core
            var rows_this_core = rows_per_core
            # let the last nsp pick up the leftover work
            if self.nsp_id == max_cores - 1:
                rows_this_core = m - row_start

            self.dst_ptr = c_ptr.unsafe_offset(Int(row_start * n * DTYPE_SIZE))
            self.lhs_ptr = a_ptr.unsafe_offset(Int(row_start * k * DTYPE_SIZE))
            self.rhs_ptr = b_ptr
            self.num_inter_rows = rows_this_core
            self.num_inter_cols = n
        else:
            # N-partition: split columns across cores
            var cols_per_core = n // max_cores
            var col_start = self.nsp_id * cols_per_core
            var cols_this_core = cols_per_core
            if self.nsp_id == max_cores - 1:
                cols_this_core = n - col_start

            self.dst_ptr = c_ptr.unsafe_offset(Int(col_start * DTYPE_SIZE))
            self.lhs_ptr = a_ptr
            self.rhs_ptr = b_ptr.unsafe_offset(Int(col_start * DTYPE_SIZE))
            self.num_inter_rows = m
            self.num_inter_cols = cols_this_core

        self.lhs_stride = k
        self.rhs_stride = n
        self.dst_stride = n

        if self.num_inter_rows == 0 or self.num_inter_cols == 0:
            return

        self.setup_intra_tiling()
        self.setup_vtcm_buffers()

    @staticmethod
    @inline(.always)
    # tiny helper around qshim_query for u32 attrs...
    def query_u32(attr: UInt32) -> UInt32:
        var val: Int64 = 0
        _ = qshim_query(attr, Pointer(to=val))
        return UInt32(val)

    @inline(.always)
    def has_work(self) -> Bool:
        return self.num_inter_rows != 0 and self.num_inter_cols != 0

    # pick the intra-nsp tile shape that fits in vtcm...
    @inline(.always)
    def setup_intra_tiling(mut self):
        var out_rows = self.num_inter_rows
        var out_cols = self.num_inter_cols
        var vtcm_size = UInt32(qshim_get_vtcm_size())

        var min_optimal_cols: UInt32 = ALIGN_CROUTON_DIM

        var num_intra_rows: UInt32 = 0
        var num_intra_cols: UInt32 = out_cols

        # For N-partition or packed B: start from out_cols to maximize column width
        # For default M-partition: use original heuristic (start at 64)
        var num_cols: UInt32
        comptime if is_defined["partitionN"]():
            num_cols = UInt32(
                (Int(out_cols) // Int(ALIGN_CROUTON_DIM))
                * Int(ALIGN_CROUTON_DIM)
            )
        else:
            if out_cols > 512:
                num_cols = UInt32(64)
            else:
                num_cols = ALIGN_CROUTON_DIM
        if num_cols == 0 or num_cols > out_cols:
            num_cols = out_cols

        while num_cols >= ALIGN_CROUTON_DIM:
            var num_intra_cols = num_cols
            var num_intra_crouton_cols = num_cols

            var mem_req_rhs = num_intra_cols * self.k_aligned * DTYPE_SIZE * 2
            var mem_req_crouton_rhs = (
                num_intra_crouton_cols * self.k_aligned * DTYPE_SIZE
            )
            var mem_req_rhs_with_alignment = (
                mem_req_rhs + mem_req_crouton_rhs + HMX_ALIGN_MEM_REQ
            )

            var num_rows_mem_scale_factor: UInt32 = 0
            num_rows_mem_scale_factor = num_rows_mem_scale_factor + (
                (self.k + num_intra_cols) * DTYPE_SIZE * 2
            )
            num_rows_mem_scale_factor = num_rows_mem_scale_factor + (
                (self.k_aligned + num_intra_crouton_cols) * DTYPE_SIZE
            )

            if num_rows_mem_scale_factor == 0:
                num_rows_mem_scale_factor = 1

            if vtcm_size > mem_req_rhs_with_alignment:
                num_intra_rows = (
                    vtcm_size - mem_req_rhs_with_alignment
                ) // num_rows_mem_scale_factor
                num_intra_rows = (
                    num_intra_rows // ALIGN_CROUTON_DIM
                ) * ALIGN_CROUTON_DIM

            if num_intra_rows > 0:
                break

            if num_cols == ALIGN_CROUTON_DIM:
                break

            num_cols = num_cols - ALIGN_CROUTON_DIM

        if num_intra_rows >= out_rows and num_intra_rows != 0:
            num_intra_rows = out_rows

            var rows_aligned = UInt32(
                align_up(Int(out_rows), Int(ALIGN_CROUTON_DIM))
            )

            var mem_req_lhs = out_rows * self.k * DTYPE_SIZE * 2
            var mem_req_crouton_lhs = rows_aligned * self.k_aligned * DTYPE_SIZE
            var mem_req_lhs_with_alignment = (
                mem_req_lhs + mem_req_crouton_lhs + HMX_ALIGN_MEM_REQ
            )

            var num_cols_mem_scale_factor: UInt32 = 0
            num_cols_mem_scale_factor = num_cols_mem_scale_factor + (
                (self.k + out_rows) * DTYPE_SIZE * 2
            )
            num_cols_mem_scale_factor = num_cols_mem_scale_factor + (
                (self.k_aligned + rows_aligned) * DTYPE_SIZE
            )

            if num_cols_mem_scale_factor == 0:
                num_cols_mem_scale_factor = 1

            var calc_cols: UInt32 = out_cols
            if vtcm_size > mem_req_lhs_with_alignment:
                calc_cols = (
                    vtcm_size - mem_req_lhs_with_alignment
                ) // num_cols_mem_scale_factor

            if calc_cols > min_optimal_cols:
                calc_cols = (calc_cols // min_optimal_cols) * min_optimal_cols

            if calc_cols > 0 and calc_cols < out_cols:
                num_intra_cols = calc_cols
            else:
                num_intra_cols = out_cols

        if num_intra_rows == 0:
            num_intra_rows = out_rows
            if num_intra_rows > ALIGN_CROUTON_DIM:
                num_intra_rows = ALIGN_CROUTON_DIM

            num_intra_cols = out_cols
            if num_intra_cols > min_optimal_cols:
                num_intra_cols = min_optimal_cols

        if num_intra_rows > out_rows:
            num_intra_rows = out_rows
        if num_intra_cols > out_cols:
            num_intra_cols = out_cols

        self.num_intra_rows = num_intra_rows
        self.num_intra_cols = num_intra_cols

        self.num_row_tiles = UInt32(
            ceildiv(Int(out_rows), Int(self.num_intra_rows))
        )
        self.num_col_tiles = UInt32(
            ceildiv(Int(out_cols), Int(self.num_intra_cols))
        )

        self.last_rows = out_rows - (
            self.num_intra_rows * (self.num_row_tiles - 1)
        )
        self.last_cols = out_cols - (
            self.num_intra_cols * (self.num_col_tiles - 1)
        )

        self.vtcm_rows[PING] = self.num_intra_rows
        self.vtcm_rows[PONG] = self.num_intra_rows
        self.vtcm_cols[PING] = self.num_intra_cols
        self.vtcm_cols[PONG] = self.num_intra_cols

    # lay out all vtcm regions for ping-pong row-major buffers and crouton workspaces...
    @inline(.always)
    def setup_vtcm_buffers(mut self):
        var vtcm_base = qshim_get_base_vtcm_addr()
        var vtcm_used: UInt32 = 0

        var m = self.num_intra_rows
        var n = self.num_intra_cols

        # keep row-major staging buffers sized to the true data volume, not the
        var lhs_bytes = m * self.k * DTYPE_SIZE
        var rhs_bytes = self.k * n * DTYPE_SIZE
        var out_bytes = m * n * DTYPE_SIZE

        var rows_aligned = UInt32(align_up(Int(m), Int(ALIGN_CROUTON_DIM)))
        var cols_aligned = UInt32(align_up(Int(n), Int(ALIGN_CROUTON_DIM)))

        var lhs_cr_bytes = rows_aligned * self.k_aligned * DTYPE_SIZE
        var rhs_cr_bytes = self.k_aligned * cols_aligned * DTYPE_SIZE
        var out_cr_bytes = rows_aligned * cols_aligned * DTYPE_SIZE

        var aligned_offset = UInt32(
            align_up(Int(vtcm_used), Int(HMX_INPUT_ALIGNMENT))
        )
        self.lhs_buf[PING] = vtcm_base.unsafe_offset(Int(aligned_offset))
        vtcm_used = aligned_offset + lhs_bytes

        aligned_offset = UInt32(
            align_up(Int(vtcm_used), Int(HMX_INPUT_ALIGNMENT))
        )
        self.lhs_buf[PONG] = vtcm_base.unsafe_offset(Int(aligned_offset))
        vtcm_used = aligned_offset + lhs_bytes

        aligned_offset = UInt32(
            align_up(Int(vtcm_used), Int(HMX_INPUT_ALIGNMENT))
        )
        self.rhs_buf[PING] = vtcm_base.unsafe_offset(Int(aligned_offset))
        vtcm_used = aligned_offset + rhs_bytes

        aligned_offset = UInt32(
            align_up(Int(vtcm_used), Int(HMX_INPUT_ALIGNMENT))
        )
        self.rhs_buf[PONG] = vtcm_base.unsafe_offset(Int(aligned_offset))
        vtcm_used = aligned_offset + rhs_bytes

        aligned_offset = UInt32(
            align_up(Int(vtcm_used), Int(HMX_WEIGHT_ALIGNMENT))
        )
        self.rhs_crouton = vtcm_base.unsafe_offset(Int(aligned_offset))
        vtcm_used = aligned_offset + rhs_cr_bytes

        aligned_offset = UInt32(align_up(Int(vtcm_used), Int(HMX_ALIGNMENT)))
        self.lhs_crouton = vtcm_base.unsafe_offset(Int(aligned_offset))
        vtcm_used = aligned_offset + lhs_cr_bytes

        aligned_offset = UInt32(align_up(Int(vtcm_used), Int(HMX_ALIGNMENT)))
        self.out_crouton = vtcm_base.unsafe_offset(Int(aligned_offset))
        vtcm_used = aligned_offset + out_cr_bytes

        self.out_buf[PING] = vtcm_base.unsafe_offset(Int(vtcm_used))
        vtcm_used = vtcm_used + out_bytes
        self.out_buf[PONG] = vtcm_base.unsafe_offset(Int(vtcm_used))

    # start the pipeline for one row tile by pulling lhs and the first rhs tile...
    @inline(.always)
    def nsp_prefetch_first_col_tile(mut self, row_tile: Int):
        self.prev = PONG
        self.curr = PING
        self.next = PONG

        self.curr_row_start = UInt32(row_tile) * self.num_intra_rows
        var curr_rows = self.num_intra_rows
        if UInt32(row_tile) == self.num_row_tiles - 1:
            curr_rows = self.last_rows

        self.vtcm_rows[PING] = curr_rows
        self.vtcm_rows[PONG] = curr_rows
        self.vtcm_cols[PING] = self.num_intra_cols
        self.vtcm_cols[PONG] = self.num_intra_cols

        if self.num_col_tiles == 1:
            self.vtcm_cols[PING] = self.last_cols
            self.vtcm_cols[PONG] = self.last_cols

        self.rhs_data_transfer_flag = True
        self.rhs_crouton_conv_flag = True
        if row_tile != 0:
            if self.num_col_tiles <= 2:
                self.rhs_data_transfer_flag = False
            if self.num_col_tiles == 1:
                self.rhs_crouton_conv_flag = False

        if self.thread_id == self.dma_tid:
            var lhs_src = self.lhs_ptr.unsafe_offset(
                Int(self.curr_row_start * self.lhs_stride * DTYPE_SIZE)
            )
            var lhs_bytes = curr_rows * self.k * DTYPE_SIZE

            # submit lhs first-tile dma.
            self.lhs_dma_handle[PING] = DMAOps.submit_linear(
                self.thread_id,
                lhs_src,
                lhs_bytes,
                self.lhs_buf[PING],
                True,
                0,
            )

            # submit rhs[0] in parallel so it can overlap with the lhs wait.
            if self.rhs_data_transfer_flag:
                comptime if is_defined["packb"]():
                    var rhs_bytes = (
                        self.vtcm_cols[self.curr] * self.k * DTYPE_SIZE
                    )
                    self.rhs_dma_handle[self.curr] = DMAOps.submit_linear(
                        self.thread_id,
                        self.rhs_ptr,
                        rhs_bytes,
                        self.rhs_buf[self.curr],
                        True,
                        0,
                    )
                else:
                    self.rhs_dma_handle[self.curr] = nsp_2d_udma_submit(
                        self.thread_id,
                        self.rhs_ptr,
                        self.rhs_buf[self.curr],
                        self.k,
                        self.vtcm_cols[self.curr] * DTYPE_SIZE,
                        self.vtcm_cols[self.curr] * DTYPE_SIZE,
                        self.rhs_stride * DTYPE_SIZE,
                        0,
                    )

            _ = qshim_udma_wait(self.lhs_dma_handle[PING])

    # while compute is busy on the current tile, queue the next rhs tile
    @inline(.always)
    def nsp_prefetch_next_col_tile(mut self, col_tile: Int):
        if self.thread_id == self.dma_tid and self.rhs_data_transfer_flag:
            var next_col_start = UInt32(col_tile + 1) * self.num_intra_cols
            var next_cols = self.num_intra_cols
            if UInt32(col_tile) == self.num_col_tiles - 2:
                next_cols = self.last_cols

            self.vtcm_cols[self.next] = next_cols

            comptime if is_defined["packb"]():
                var rhs_src = self.rhs_ptr.unsafe_offset(
                    Int(
                        UInt32(col_tile + 1)
                        * self.k
                        * self.num_intra_cols
                        * DTYPE_SIZE
                    )
                )
                var rhs_bytes = next_cols * self.k * DTYPE_SIZE
                self.rhs_dma_handle[self.next] = DMAOps.submit_linear(
                    self.thread_id,
                    rhs_src,
                    rhs_bytes,
                    self.rhs_buf[self.next],
                    True,
                    0,
                )
            else:
                var rhs_src = self.rhs_ptr.unsafe_offset(
                    Int(next_col_start * DTYPE_SIZE)
                )
                self.rhs_dma_handle[self.next] = nsp_2d_udma_submit(
                    self.thread_id,
                    rhs_src,
                    self.rhs_buf[self.next],
                    self.k,
                    next_cols * DTYPE_SIZE,
                    next_cols * DTYPE_SIZE,
                    self.rhs_stride * DTYPE_SIZE,
                    0,
                )

            # wait only on the current rhs tile. the next tile stays in flight
            # while the current tile goes into compute.
            _ = qshim_udma_wait(self.rhs_dma_handle[self.curr])

    # this runs one full matmul tile through rhs/lhs crouton conversion, hmx and output unpack
    @inline(.always)
    def compute_col_tile(self, col_tile: Int):
        var rows = self.vtcm_rows[self.curr]
        var cols = self.vtcm_cols[self.curr]

        var lhs_flat = hmx_flat_dims_yd(Int(rows), Int(self.k))
        var dims = HMXMatmulDims(Int(rows), Int(cols), Int(self.k))
        if self.thread_id != self.hmx_tid:
            if self.rhs_crouton_conv_flag:
                _ = hmx_rm_matmul_rhs_to_crouton_16b(
                    self.rhs_crouton,
                    self.rhs_buf[self.curr],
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

        if self.thread_id != self.hmx_tid:
            _ = hmx_matmul_crouton_to_rm_16b(
                self.out_buf[self.curr],
                self.out_crouton,
                Pointer(to=dims.out_flat).unsafe_bitcast[UInt8](),
                Pointer(to=dims.out_crouton).unsafe_bitcast[UInt8](),
                Int32(self.thread_id),
            )

    # write this tile back to ddr, then rotate the ping-pong states
    @inline(.always)
    def nsp_writeback_col_tile(mut self, col_tile: Int):
        if self.thread_id == self.dma_tid:
            var col_start = UInt32(col_tile) * self.num_intra_cols
            var rows = self.vtcm_rows[self.curr]
            var cols = self.vtcm_cols[self.curr]

            var dst = self.dst_ptr.unsafe_offset(
                Int(
                    ((self.curr_row_start * self.dst_stride) + col_start)
                    * DTYPE_SIZE
                )
            )

            # fire current tile writeback and only wait for the previous tile.
            # this is the main output-side overlap optimization.
            self.out_dma_handle[self.curr] = nsp_2d_udma_submit(
                self.thread_id,
                self.out_buf[self.curr],
                dst,
                rows,
                cols * DTYPE_SIZE,
                self.dst_stride * DTYPE_SIZE,
                cols * DTYPE_SIZE,
                0,
            )

            if col_tile != 0:
                _ = qshim_udma_wait(self.out_dma_handle[self.prev])

        self.prev = self.curr
        self.curr = self.next
        self.next = self.prev

    # wait for the final prefetched rhs tile before computing on it
    @inline(.always)
    def nsp_dma_wait_tail_col_tile(mut self):
        if self.thread_id == self.dma_tid and self.rhs_data_transfer_flag:
            _ = qshim_udma_wait(self.rhs_dma_handle[self.curr])

        self.vtcm_cols[self.curr] = self.last_cols

    # final writeback for the tail column tile...
    @inline(.always)
    def nsp_writeback_tail_col(mut self):
        if self.thread_id == self.dma_tid:
            var last_col_tile = self.num_col_tiles - 1
            var col_start = last_col_tile * self.num_intra_cols
            var rows = self.vtcm_rows[self.curr]
            var cols = self.vtcm_cols[self.curr]

            var dst = self.dst_ptr.unsafe_offset(
                Int(
                    ((self.curr_row_start * self.dst_stride) + col_start)
                    * DTYPE_SIZE
                )
            )

            self.out_dma_handle[self.curr] = nsp_2d_udma_submit(
                self.thread_id,
                self.out_buf[self.curr],
                dst,
                rows,
                cols * DTYPE_SIZE,
                self.dst_stride * DTYPE_SIZE,
                cols * DTYPE_SIZE,
                1,
            )

            if self.num_col_tiles > 1:
                _ = qshim_udma_wait(self.out_dma_handle[self.prev])

            _ = qshim_udma_wait(self.out_dma_handle[self.curr])


# this checks whether one minimal working hmx tile still does not fit in vtcm
# if so we need a different kernel that also tiles across k...
def is_tiling_across_common_dim_matmul_hmx(
    pointer_array: Pointer[AicJitPointerArray, MutAnyOrigin],
) -> Bool:
    var nsp_vtcm_size = qshim_get_vtcm_size()

    var k_in = npu_get_buffer[UInt32](pointer_array, 4).unsafe_offset(0)[]

    var m: UInt32 = ALIGN_CROUTON_DIM
    var n: UInt32 = ALIGN_CROUTON_DIM
    var k = UInt32(align_up(Int(k_in), Int(ALIGN_CROUTON_DIM)))

    var size_of_lhs_in_bytes = m * k * DTYPE_SIZE
    var size_of_rhs_in_bytes = k * n * DTYPE_SIZE

    var vtcm_used_in_bytes: UInt32 = 0
    var vtcm_alignment_requirement: UInt32 = 0

    vtcm_used_in_bytes = vtcm_used_in_bytes + (size_of_lhs_in_bytes * 2)
    vtcm_alignment_requirement = vtcm_alignment_requirement + UInt32(
        HMX_INPUT_ALIGNMENT * 2
    )

    vtcm_used_in_bytes = vtcm_used_in_bytes + (size_of_rhs_in_bytes * 2)
    vtcm_alignment_requirement = vtcm_alignment_requirement + UInt32(
        HMX_INPUT_ALIGNMENT * 2
    )

    var weight_size_in_bytes = (
        UInt32(align_up(Int(k), Int(ALIGN_CROUTON_DIM)))
        * UInt32(align_up(Int(n), Int(ALIGN_CROUTON_DIM)))
        * DTYPE_SIZE
    )
    vtcm_used_in_bytes = vtcm_used_in_bytes + weight_size_in_bytes
    vtcm_alignment_requirement = vtcm_alignment_requirement + UInt32(
        HMX_WEIGHT_ALIGNMENT
    )

    var lhs_in_dims = hmx_flat_dims_yd(Int(m), Int(k))
    var lhs_crouton_dims = hmx_crouton_dims_from_flat(lhs_in_dims)
    var crouton_output_in_bytes = UInt32(
        hmx_crouton_size_in_bytes(lhs_crouton_dims)
    )
    vtcm_used_in_bytes = vtcm_used_in_bytes + crouton_output_in_bytes
    vtcm_alignment_requirement = vtcm_alignment_requirement + UInt32(
        HMX_ALIGNMENT
    )

    var out_flat_dims = hmx_flat_dims_yd(Int(m), Int(n))
    var out_crouton_dims = hmx_crouton_dims_from_flat(out_flat_dims)
    var matmul_crouton_size_in_bytes = UInt32(
        hmx_crouton_size_in_bytes(out_crouton_dims)
    )
    vtcm_used_in_bytes = vtcm_used_in_bytes + matmul_crouton_size_in_bytes
    vtcm_alignment_requirement = vtcm_alignment_requirement + UInt32(
        HMX_ALIGNMENT
    )

    var output_size_in_bytes = m * n * DTYPE_SIZE
    vtcm_used_in_bytes = vtcm_used_in_bytes + (output_size_in_bytes * 2)
    vtcm_used_in_bytes = vtcm_used_in_bytes + vtcm_alignment_requirement

    return vtcm_used_in_bytes > nsp_vtcm_size


# ===-----------------------------------------------------------------------===#
# Entry Point
# ===-----------------------------------------------------------------------===#


# this is the entry point of the hmx matmul kernel...
def multinsp_multithreaded_matmul_hmx_hf(
    entry_config: Pointer[AicJitEntryPointConfig, MutAnyOrigin],
    pointer_array: Pointer[AicJitPointerArray, MutAnyOrigin],
) -> UInt32:
    var is_split_across_k_dim = is_tiling_across_common_dim_matmul_hmx(
        pointer_array
    )
    if is_split_across_k_dim:
        return UInt32(1)

    var core_id = entry_config[].core_id
    var thread_id = entry_config[].thread_id
    var hmx_thread_id = TilingHmxMatmul.query_u32(QSHIM_QUERY_HMX_THREAD_ID)

    # bias init is a one time hmx side init before the tiled loop starts
    if thread_id == hmx_thread_id:
        _ = hmx_matmul_bias_init_16b()
    hmx_sync_hvx_and_hmx_threads(thread_id)

    var kernel = TilingHmxMatmul(entry_config, pointer_array)

    # just a check so that we have data to compute...
    if not kernel.has_work():
        return _STATUS_OK

    for row_tile in range(Int(kernel.num_row_tiles)):
        # first stage of the pipeline:
        # preload lhs + first rhs tile so the first compute tile starts hot.
        kernel.nsp_prefetch_first_col_tile(row_tile)

        for col_tile in range(Int(kernel.num_col_tiles) - 1):
            # queue the next rhs tile while compute works on the current tile.
            kernel.nsp_prefetch_next_col_tile(col_tile)

            hmx_sync_hvx_and_hmx_threads(kernel.thread_id)

            kernel.compute_col_tile(col_tile)

            hmx_sync_hvx_and_hmx_threads(kernel.thread_id)

            # queue current output writeback while the next tile is prepared.
            kernel.nsp_writeback_col_tile(col_tile)

            hmx_sync_hvx_and_hmx_threads(kernel.thread_id)

        kernel.nsp_dma_wait_tail_col_tile()

        hmx_sync_hvx_and_dma_threads(kernel.thread_id)

        kernel.compute_col_tile(Int(kernel.num_col_tiles) - 1)

        hmx_sync_hvx_and_dma_threads(kernel.thread_id)

        kernel.nsp_writeback_tail_col()

        hmx_sync_hvx_and_dma_threads(kernel.thread_id)

    return _STATUS_OK


# ===-----------------------------------------------------------------------===#
# Device query kernel
# ===-----------------------------------------------------------------------===#


def query_vtcm_size_kernel(
    entry_config: Pointer[AicJitEntryPointConfig, MutAnyOrigin],
    pointer_array: Pointer[AicJitPointerArray, MutAnyOrigin],
) -> UInt32:
    var result = npu_get_buffer[UInt32](pointer_array, 0)
    result.unsafe_offset(0)[] = UInt32(qshim_get_vtcm_size())
    return _STATUS_OK


# ===-----------------------------------------------------------------------===#
# Host-side Test
# ===-----------------------------------------------------------------------===#

comptime NUM_NSPS = 16
comptime NUM_ITERS = 10


def print_separator():
    """Prints a visual separator line for test output formatting."""
    print("=" * 60)


def check_qaic_available() raises -> Bool:
    """Checks if QAIC hardware is available."""
    try:
        var ctx = DeviceContext.qaic(device_id=0)
        _ = ctx
        return True
    except e:
        print("QAIC not available:", e)
        return False


def main() raises:
    # Shape + verbosity from command-line args:
    #   mojo hmx_matmul_tuned_v2.mojo --m=8192 --n=2048 --k=512 --verbose=True
    # Defaults to a 1024^3 run, quiet output.
    var M: Int = arg_parse("m", 1024)
    var K: Int = arg_parse("k", 1024)
    var N: Int = arg_parse("n", 1024)
    var verbose: Bool = arg_parse("verbose", False)

    if verbose:
        print_separator()
        print("QAIC HMX Matrix Multiplication Test")
        print_separator()
        print()
        print("Step 1: Checking QAIC availability...")
    if not check_qaic_available():
        return

    if verbose:
        print("Step 2: Compiling HMX matmul kernel...")
    var elf = compile_info_npu[multinsp_multithreaded_matmul_hmx_hf]()
    if verbose:
        print("  ELF size:", elf.asm.byte_length(), "bytes")
        print("Step 3: Emitting asm and llvm ir...")
    var asm = compile_info[
        multinsp_multithreaded_matmul_hmx_hf,
        emission_kind="asm",
        target=default_qaic_accelerator(),
    ]()
    var llvm = compile_info[
        multinsp_multithreaded_matmul_hmx_hf,
        emission_kind="llvm",
        target=default_qaic_accelerator(),
    ]()

    var output = Path("./kernel_logs/matmul")
    var ir_dir = output / Path("kernel_ir_asm")
    (ir_dir / ("hmx_matmul" + ".s")).write_text(String(asm.asm))
    (ir_dir / ("hmx_matmul" + ".ll")).write_text(String(llvm.asm))
    print()

    print("Step 4: Creating QAIC DeviceContext...")
    var ctx = DeviceContext.qaic(device_id=0)
    var jit_device = qaic_get_jit_device(ctx)
    print("  Context and JIT device ready")

    # Query VTCM size from device
    var vtcm_elf = compile_info_npu[query_vtcm_size_kernel]()
    var vtcm_func = qaic_load_jit_function(
        ctx,
        vtcm_elf.function_name,
        vtcm_elf.asm.unsafe_ptr()
        .unsafe_bitcast[UInt8]()
        .as_unsafe_any_origin(),
        UInt64(vtcm_elf.asm.byte_length()),
    )
    var alignment: UInt32 = 128
    var cu_bitmap: UInt64 = 0xFFFFFFFFFFFFFFFF
    var vtcm_buf = qaic_allocate_jit_buffer(
        ctx,
        jit_device,
        QAIC_BUFFER_TYPE_DEV_DDR,
        QAIC_DEV_BUF_IO_RW,
        UInt64(4),
        alignment,
        cu_bitmap,
    )
    var vtcm_bufs: List[QAicBuf] = [vtcm_buf]
    qaic_execute_jit_function(
        ctx, vtcm_func, vtcm_bufs.unsafe_ptr(), 1, 1, 0x1F
    )
    var vtcm_host = List(length=1, fill=UInt32(0))
    qaic_copy_jit_buffer(
        vtcm_buf,
        vtcm_host.unsafe_ptr().unsafe_bitcast[UInt8](),
        UInt64(4),
        QAIC_COPY_FROM_DEVICE,
    )
    print(
        "  VTCM size per NSP:",
        vtcm_host[0],
        "bytes (",
        vtcm_host[0] // 1024,
        "KB )",
    )
    qaic_release_jit_buffer(ctx, vtcm_buf)
    qaic_release_jit_function(vtcm_func)
    print()

    print("Step 5: Loading JIT function...")
    var jit_func = qaic_load_jit_function(
        ctx,
        elf.function_name,
        elf.asm.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin(),
        UInt64(elf.asm.byte_length()),
    )
    print("  Loaded successfully")
    print()

    var passed_tests = 0
    var failed_tests = 0
    comptime total_tests = 1

    for _ in range(1):
        var A_size = M * K
        var B_size = K * N
        var C_size = M * N

        var A_bytes = A_size * 2
        var B_bytes = B_size * 2
        var C_bytes = C_size * 2
        var dim_bytes: Int = 4

        print("Matrix dimensions (float16):")
        print("  A:", M, "x", K, "(", A_size, "elements,", A_bytes, "bytes)")
        print("  B:", K, "x", N, "(", B_size, "elements,", B_bytes, "bytes)")
        print("  C:", M, "x", N, "(", C_size, "elements,", C_bytes, "bytes)")
        print("  Launch NSP cores:", NUM_NSPS)
        print()

        print("Step 6: Allocating buffers...")
        var alignment: UInt32 = 128
        var cu_bitmap: UInt64 = 0xFFFFFFFFFFFFFFFF

        var C_buf = qaic_allocate_jit_buffer(
            ctx,
            jit_device,
            QAIC_BUFFER_TYPE_DEV_DDR,
            QAIC_DEV_BUF_IO_RW,
            UInt64(C_bytes),
            alignment,
            cu_bitmap,
        )
        var A_buf = qaic_allocate_jit_buffer(
            ctx,
            jit_device,
            QAIC_BUFFER_TYPE_DEV_DDR,
            QAIC_DEV_BUF_IO_RW,
            UInt64(A_bytes),
            alignment,
            cu_bitmap,
        )
        var B_buf = qaic_allocate_jit_buffer(
            ctx,
            jit_device,
            QAIC_BUFFER_TYPE_DEV_DDR,
            QAIC_DEV_BUF_IO_RW,
            UInt64(B_bytes),
            alignment,
            cu_bitmap,
        )
        var M_buf = qaic_allocate_jit_buffer(
            ctx,
            jit_device,
            QAIC_BUFFER_TYPE_DEV_DDR,
            QAIC_DEV_BUF_IO_RW,
            UInt64(dim_bytes),
            alignment,
            cu_bitmap,
        )
        var K_buf = qaic_allocate_jit_buffer(
            ctx,
            jit_device,
            QAIC_BUFFER_TYPE_DEV_DDR,
            QAIC_DEV_BUF_IO_RW,
            UInt64(dim_bytes),
            alignment,
            cu_bitmap,
        )
        var N_buf = qaic_allocate_jit_buffer(
            ctx,
            jit_device,
            QAIC_BUFFER_TYPE_DEV_DDR,
            QAIC_DEV_BUF_IO_RW,
            UInt64(dim_bytes),
            alignment,
            cu_bitmap,
        )
        var cores_buf = qaic_allocate_jit_buffer(
            ctx,
            jit_device,
            QAIC_BUFFER_TYPE_DEV_DDR,
            QAIC_DEV_BUF_IO_RW,
            UInt64(dim_bytes),
            alignment,
            cu_bitmap,
        )
        var mode_buf = qaic_allocate_jit_buffer(
            ctx,
            jit_device,
            QAIC_BUFFER_TYPE_DEV_DDR,
            QAIC_DEV_BUF_IO_RW,
            UInt64(dim_bytes),
            alignment,
            cu_bitmap,
        )
        print("  Allocated 8 buffers (C, A, B, M, K, N, cores, mode)")
        print()

        print("Step 7: Preparing input data...")
        var A_host = List(length=A_size, fill=Float16(0))
        var B_host = List(length=B_size, fill=Float16(0))

        # initialize host inputs with deterministic values...
        for i in range(M):
            for k_idx in range(K):
                A_host[i * K + k_idx] = Float16(Float64((i + k_idx) % 7) * 0.5)

        for k_idx in range(K):
            for j in range(N):
                B_host[k_idx * N + j] = Float16(
                    Float64((k_idx * 3 + j) % 5) * 0.25
                )

        comptime use_packb = is_defined["packb"]()
        comptime use_partitionN = is_defined["partitionN"]()

        var cols_per_core = N // NUM_NSPS
        var B_packed = List[Float16]()

        comptime if use_packb:
            B_packed = List(length=B_size, fill=Float16(0))
            comptime if use_partitionN:
                # Pack B into N-partition blocks: 16 blocks of [K × cols_per_core]
                for core in range(NUM_NSPS):
                    var col_start = core * cols_per_core
                    var cols = cols_per_core
                    if core == NUM_NSPS - 1:
                        cols = N - col_start
                    for k_idx in range(K):
                        for c in range(cols):
                            B_packed[
                                core * K * cols_per_core + k_idx * cols + c
                            ] = B_host[k_idx * N + col_start + c]
                print(
                    "  B packed for N-partition:",
                    NUM_NSPS,
                    "blocks of",
                    cols_per_core,
                    "columns",
                )
            else:
                # Pack B into M-partition column strips: 64 strips of [K × 64]
                var tile_cols = 64
                var num_strips = ceildiv(N, tile_cols)
                for strip in range(num_strips):
                    var col_start = strip * tile_cols
                    var cols = min(tile_cols, N - col_start)
                    for k_idx in range(K):
                        for c in range(cols):
                            B_packed[
                                strip * K * tile_cols + k_idx * tile_cols + c
                            ] = B_host[k_idx * N + col_start + c]
                        for c in range(cols, tile_cols):
                            B_packed[
                                strip * K * tile_cols + k_idx * tile_cols + c
                            ] = Float16(0)
                print(
                    "  B packed into",
                    num_strips,
                    "strips of",
                    tile_cols,
                    "columns",
                )

        var M_host: List[UInt32] = [UInt32(M)]
        var K_host: List[UInt32] = [UInt32(K)]
        var N_host: List[UInt32] = [UInt32(N)]
        var cores_host: List[UInt32] = [UInt32(NUM_NSPS)]
        var mode_host = List(length=1, fill=UInt32(0))
        comptime if use_partitionN:
            mode_host[0] = UInt32(1)
        else:
            mode_host[0] = UInt32(0)

        comptime if use_partitionN:
            print("  Mode: N-partition")
        comptime if use_packb and not use_partitionN:
            print("  Mode: M-partition + packed B")
        comptime if not use_packb and not use_partitionN:
            print("  Mode: M-partition (original)")
        print("  Done")
        print()

        print("Step 8: Copying data to device...")
        qaic_copy_jit_buffer(
            A_buf,
            A_host.unsafe_ptr().unsafe_bitcast[UInt8](),
            UInt64(A_bytes),
            QAIC_COPY_TO_DEVICE,
        )
        comptime if use_packb:
            qaic_copy_jit_buffer(
                B_buf,
                B_packed.unsafe_ptr().unsafe_bitcast[UInt8](),
                UInt64(B_bytes),
                QAIC_COPY_TO_DEVICE,
            )
        else:
            qaic_copy_jit_buffer(
                B_buf,
                B_host.unsafe_ptr().unsafe_bitcast[UInt8](),
                UInt64(B_bytes),
                QAIC_COPY_TO_DEVICE,
            )
        qaic_copy_jit_buffer(
            M_buf,
            M_host.unsafe_ptr().unsafe_bitcast[UInt8](),
            UInt64(dim_bytes),
            QAIC_COPY_TO_DEVICE,
        )
        qaic_copy_jit_buffer(
            K_buf,
            K_host.unsafe_ptr().unsafe_bitcast[UInt8](),
            UInt64(dim_bytes),
            QAIC_COPY_TO_DEVICE,
        )
        qaic_copy_jit_buffer(
            N_buf,
            N_host.unsafe_ptr().unsafe_bitcast[UInt8](),
            UInt64(dim_bytes),
            QAIC_COPY_TO_DEVICE,
        )
        qaic_copy_jit_buffer(
            cores_buf,
            cores_host.unsafe_ptr().unsafe_bitcast[UInt8](),
            UInt64(dim_bytes),
            QAIC_COPY_TO_DEVICE,
        )
        qaic_copy_jit_buffer(
            mode_buf,
            mode_host.unsafe_ptr().unsafe_bitcast[UInt8](),
            UInt64(dim_bytes),
            QAIC_COPY_TO_DEVICE,
        )
        print("  Copied all data to device")
        print()

        print("Step 9: Executing HMX matmul kernel...")
        var buffers: List[QAicBuf] = [
            C_buf,
            A_buf,
            B_buf,
            M_buf,
            K_buf,
            N_buf,
            cores_buf,
            mode_buf,
        ]

        # Warmup iteration (triggers lazy DMA copies, warms caches)
        print("  Warmup execution...")
        qaic_execute_jit_function(
            ctx, jit_func, buffers.unsafe_ptr(), 8, NUM_NSPS, 0x1F
        )
        print("  Warmup done")
        print()

        # Verify correctness after warmup, before timed iterations
        print("Step 10: Verifying results...")
        var C_host = List(length=C_size, fill=Float16(0))
        qaic_copy_jit_buffer(
            C_buf,
            C_host.unsafe_ptr().unsafe_bitcast[UInt8](),
            UInt64(C_bytes),
            QAIC_COPY_FROM_DEVICE,
        )

        # Reference matmul using original unpacked B.
        var expected = List(length=C_size, fill=Float16(0))
        cpu_matmul_f16(
            A_host.unsafe_ptr(),
            B_host.unsafe_ptr(),
            expected.unsafe_ptr(),
            M,
            K,
            N,
        )

        var errors = 0
        var max_err: Float32 = 0.0
        for idx in range(C_size):
            var exp = Float32(expected[idx])
            var act = Float32(C_host[idx])
            var err = abs(act - exp)
            var ref_val = max(abs(exp), Float32(1.0))
            if err / ref_val > 0.05:
                errors += 1
                if errors <= 5:
                    print(
                        "  ERROR at idx",
                        idx,
                        ": expected",
                        exp,
                        "got",
                        act,
                        "err",
                        err,
                    )
            if err > max_err:
                max_err = err

        print("  Max absolute error:", max_err)

        if errors == 0:
            print("  SUCCESS: All", C_size, "elements verified!")
            passed_tests += 1
        else:
            print("  FAILED:", errors, "errors out of", C_size)
            failed_tests += 1

        print()

        # Timed iterations with profiling
        print("Step 11: Benchmarking (", NUM_ITERS, "iterations )...")
        var perf_output_dir = String(output / "profiling_mojo")

        qaic_start_profiling(
            ctx,
            profiling_level=1,
            profiling_type=QAIC_PROFILING_INFERENCE_TRACE_TYPE,
            file_name_prefix="hmx_matmul_"
            + String(M)
            + "x"
            + String(K)
            + "x"
            + String(N),
            profiling_dir=perf_output_dir,
        )

        var start_ns = perf_counter_ns()
        for _ in range(NUM_ITERS):
            qaic_execute_jit_function(
                ctx, jit_func, buffers.unsafe_ptr(), 8, NUM_NSPS, 0x1F
            )
        var elapsed_ns = perf_counter_ns() - start_ns

        qaic_stop_profiling(ctx)

        var elapsed_ms = Float64(elapsed_ns) / 1_000_000.0 / Float64(NUM_ITERS)
        var elapsed_s = (
            Float64(elapsed_ns) / 1_000_000_000.0 / Float64(NUM_ITERS)
        )
        var mac_ops = Float64(M) * Float64(N) * Float64(K)
        var tflops = mac_ops / elapsed_s / 1e12

        print("  Avg host time:", elapsed_ms, "ms")
        print("  Performance:", tflops, "TFLOPS")
        print("  MACs:", mac_ops)
        print("  Profiling trace:", perf_output_dir)
        print()

        print("Step 12: Cleaning up...")
        qaic_release_jit_buffer(ctx, C_buf)
        qaic_release_jit_buffer(ctx, A_buf)
        qaic_release_jit_buffer(ctx, B_buf)
        qaic_release_jit_buffer(ctx, M_buf)
        qaic_release_jit_buffer(ctx, K_buf)
        qaic_release_jit_buffer(ctx, N_buf)
        qaic_release_jit_buffer(ctx, cores_buf)
        qaic_release_jit_buffer(ctx, mode_buf)
        print("  Done")

        print()
        print_separator()
        print_separator()
        print("  Total  :", total_tests)
        print("  Passed :", passed_tests)
        print("  Failed :", failed_tests)
        print_separator()
        if failed_tests == 0:
            print("ALL TESTS PASSED!")
        else:
            print("SOME TESTS FAILED!")
        print_separator()

    qaic_release_jit_function(jit_func)
    _ = ctx
