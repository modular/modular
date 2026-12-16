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

from std.utils.numerics import min_or_neg_inf
from std.math import iota, align_up
from std.math import exp as std_exp
from std.math.math import exp_approx_f32
from std.memory import bitcast
from std.pathlib import Path
from std.sys import simd_width_of, size_of, align_of
from std.sys import masked_load, masked_store, bit_width_of
from std.compile import compile_info
from std.builtin.globals import global_constant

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
    QAIC_DEV_BUF_IO_WRITE,
    QAIC_DEV_BUF_IO_RW,
    QAIC_COPY_TO_DEVICE,
    QAIC_COPY_FROM_DEVICE,
    QAIC_DEV_BUF_RESIDENT_KEEP,
    QAIC_DEV_BUF_AUTO_MAP,
    QAIC_DEV_BUF_ADDR_MODE_HSV32,
    QAicBufferDescriptor,
)

from qaic_std.target import (
    AicJitEntryPointConfig,
    AicJitPointerArray,
    HVX_VECTOR_SIZE,
)

from qaic_std.qshim import *

from helpers import (
    print_separator,
    check_qaic_available,
    print_qaic_not_available_message,
)

# ===-----------------------------------------------------------------------===#
# Configuration
# ===-----------------------------------------------------------------------===#

# Log2 of thread count - must match thread_mask in execute call
# 0 = 1 thread, 1 = 2 threads, 2 = 4 threads, 3 = 8 threads
comptime LOG2_THREADS: UInt32 = 2  # 4 threads
comptime NUM_THREADS: UInt32 = 4
comptime NUM_NSPS: UInt32 = 16
comptime DMA_THREAD: UInt32 = 4
comptime NUM_COMPUTE_THREADS: UInt32 = 4


@inline(.always)
def get_unroll_factor[dtype: DType]() -> Int:
    comptime numbytes = bit_width_of[
        dtype, target=default_qaic_accelerator()
    ]() // 8
    return numbytes


def reduce_max[dtype: DType, width: Int](x: SIMD[dtype, width]) -> type_of(x):
    var reduced: SIMD[dtype, width] = x

    comptime for i in range(8, -1, -1):
        comptime if (1 << i) < width:
            reduced = max(reduced, reduced.rotate_right[1 << i]())
    return reduced


def reduce_add[dtype: DType, width: Int](x: SIMD[dtype, width]) -> type_of(x):
    var reduced: SIMD[dtype, width] = x

    comptime for i in range(8, -1, -1):
        comptime if (1 << i) < width:
            reduced += reduced.rotate_right[1 << i]()
    return reduced


# the exp_approx_f32 from math is scalarising the fmul on vec -> sfmpy in the ai100 target ???
@inline(.always)
def exp[dtype: DType, width: Int](vec: SIMD[dtype, width]) -> type_of(vec):
    comptime assert dtype.is_floating_point(), "not a floating point"

    # comptime if dtype == DType.float32:
    #     return rebind[SIMD[dtype, width]](
    #         exp_approx_f32(rebind[SIMD[DType.float32, width]](vec))
    #     )

    return std_exp(vec)


# Tiled softmax driver handling NSP partitioning, VTCM layout,
# ping-pong buffers, and DMA flow.
@align(128)
struct TilingSoftmax2d[dtype: DType]:
    comptime dtype_size: Int = size_of[
        Self.dtype, target=default_qaic_accelerator()
    ]()
    comptime nelts = HVX_VECTOR_SIZE / Self.dtype_size

    var thread_id: UInt32
    var nsp_id: UInt32

    @__allow_legacy_any_origin_fields
    var output_ddr_ptr: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var input_ddr_ptr: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin]

    var num_rows: Int
    var row_length: Int
    var elems_this_nsp: Int
    var num_intra_tiles: Int
    var num_elements_bytes: Int
    var last_tile_bytes: Int

    # tile dims, ..
    var tiledim: Array[Int, 2]

    @__allow_legacy_any_origin_fields
    var qshim_tsync_ptr: Pointer[QShimThreadSyncStruct, MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var out_buf: Array[Pointer[UInt8, MutUnsafeAnyOrigin], 2]

    @__allow_legacy_any_origin_fields
    var in_buf: Array[Pointer[UInt8, MutUnsafeAnyOrigin], 2]

    @__allow_legacy_any_origin_fields
    var scratch: Pointer[UInt8, MutUnsafeAnyOrigin]

    # State indices for double-buffering logic.
    var prev: Int
    var curr: Int
    var next: Int

    # Handles used by DMA submits.
    var src_dma_handle: Array[UInt32, 2]
    var dst_dma_handle: Array[UInt32, 2]

    def __init__(
        out self,
        entry_config: Pointer[AicJitEntryPointConfig, MutUnsafeAnyOrigin],
        pointer_array: Pointer[AicJitPointerArray, MutUnsafeAnyOrigin],
    ):
        var config = entry_config[]
        self.thread_id = UInt32(config.thread_id)
        self.nsp_id = UInt32(config.core_id)

        var base = pointer_array.unsafe_bitcast[UInt64]()
        var ptr0_addr = base.unsafe_offset(1)[]
        var ptr1_addr = base.unsafe_offset(2)[]
        var ptr2_addr = base.unsafe_offset(3)[]

        self.input_ddr_ptr = Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin](
            unsafe_from_address=Int(ptr0_addr)
        )
        self.output_ddr_ptr = Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin](
            unsafe_from_address=Int(ptr1_addr)
        )

        # Tensor shape provided by the host.
        var size_ptr = Pointer[UInt32, MutUnsafeAnyOrigin](
            unsafe_from_address=Int(ptr2_addr)
        )
        # rows x cols
        self.num_rows = Int(size_ptr.unsafe_offset(0)[])
        self.row_length = Int(size_ptr.unsafe_offset(1)[])

        # Thread sync point created with the active thread mask.
        self.qshim_tsync_ptr = qshim_create_thread_sync_point[
            0x1F
        ]().as_unsafe_any_origin()

        # Scratch space reserved for the inner kernel.
        var scratch_size = UInt32(
            2 * Int(NUM_COMPUTE_THREADS) * (Int(HVX_VECTOR_SIZE))
        )
        scratch_size = UInt32(align_up(Int(scratch_size), Int(HVX_VECTOR_SIZE)))

        var vtcm_base_ptr = qshim_get_base_vtcm_addr()
        var vtcm_size = qshim_get_vtcm_size()
        # Split the remaining VTCM across the ping-pong buffers.
        var usable_vtcm = (vtcm_size - scratch_size) // 2

        var total_elems = self.num_rows * self.row_length
        var rows_per_nsp = self.num_rows // Int(NUM_NSPS)
        var elems_per_nsp = rows_per_nsp * self.row_length

        self.elems_this_nsp = elems_per_nsp

        # Let the last NSP pick up the leftover work.
        if self.nsp_id == NUM_NSPS - 1:
            self.elems_this_nsp = total_elems - (
                elems_per_nsp * (Int(NUM_NSPS) - 1)
            )

        self.input_ddr_ptr = self.input_ddr_ptr.unsafe_offset(
            Int(self.nsp_id) * elems_per_nsp
        )
        self.output_ddr_ptr = self.output_ddr_ptr.unsafe_offset(
            Int(self.nsp_id) * elems_per_nsp
        )

        var num_bytes_per_row = 2 * self.row_length * Self.dtype_size
        var num_rows_per_nsp = self.elems_this_nsp // self.row_length

        # Pick the largest row tile that still fits in VTCM.
        var max_rows_per_tile = Int(usable_vtcm) // num_bytes_per_row
        if max_rows_per_tile <= 0:
            max_rows_per_tile = 1

        self.num_intra_tiles = (
            num_rows_per_nsp + (max_rows_per_tile - 1)
        ) // max_rows_per_tile

        var max_elems_per_tile = max_rows_per_tile * self.row_length
        if (num_rows_per_nsp * self.row_length) < max_elems_per_tile:
            max_elems_per_tile = num_rows_per_nsp * self.row_length

        var num_elems_last_tile = self.elems_this_nsp - (
            max_elems_per_tile * (self.num_intra_tiles - 1)
        )

        self.num_elements_bytes = max_elems_per_tile * Self.dtype_size
        self.last_tile_bytes = num_elems_last_tile * Self.dtype_size

        self.out_buf = Array[Pointer[UInt8, MutUnsafeAnyOrigin], 2](
            uninitialized=True
        )
        self.in_buf = Array[Pointer[UInt8, MutUnsafeAnyOrigin], 2](
            uninitialized=True
        )

        self.scratch = Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=Int(
                align_up((Int(vtcm_base_ptr)), Int(HVX_VECTOR_SIZE))
            )
        )

        # VTCM layout: [common scratch area][out0][in0][out1][in1]
        self.out_buf[0] = self.scratch.unsafe_offset(scratch_size)
        self.in_buf[0] = self.out_buf[0].unsafe_offset(self.num_elements_bytes)
        self.out_buf[1] = self.in_buf[0].unsafe_offset(self.num_elements_bytes)
        self.in_buf[1] = self.out_buf[1].unsafe_offset(self.num_elements_bytes)

        self.tiledim = [0, 0]
        var tile_elems = self.num_elements_bytes // Self.dtype_size
        # tiledim = [rows_in_tile, cols_per_row]
        self.tiledim[0] = Int(
            (tile_elems + (self.row_length - 1)) // self.row_length
        )
        self.tiledim[1] = self.row_length

        # Initialize ping-pong buffer state.
        self.prev = 1
        self.curr = 0
        self.next = 1

        self.src_dma_handle = [0, 0]
        self.dst_dma_handle = [0, 0]

    @inline(.always)
    def has_work(self) -> Bool:
        return self.elems_this_nsp != 0 and self.num_intra_tiles > 0

    # Synchronize threads using the sync point created during tiling.
    @inline(.always)
    def sync_threads(self):
        _ = qshim_sync_threads(self.thread_id, self.qshim_tsync_ptr)

    # Start the first DDR -> VTCM copy so compute has data ready.
    def nsp_prefetch_first_tile(mut self):
        if self.thread_id == DMA_THREAD:
            var first_bytes = self.num_elements_bytes
            if self.num_intra_tiles == 1:
                first_bytes = self.last_tile_bytes

            var attrs = QShimUdmaDescCommonAttrs(order_and_reserved=0)
            var status: UInt32 = 0

            self.src_dma_handle[self.curr] = qshim_linear_udma_submit(
                self.thread_id,
                to_aic_jit_ptr(self.input_ddr_ptr.unsafe_bitcast[UInt8]()),
                UInt32(first_bytes),
                to_aic_jit_ptr(self.in_buf[self.curr]),
                Pointer(to=attrs),
                True,
                Pointer(to=status),
            )

    # While compute is busy on the current tile, queue the next input DMA.
    def nsp_prefetch_next_tile(mut self, tile: Int):
        if self.thread_id == DMA_THREAD:
            var prefetch_bytes = self.num_elements_bytes
            if tile == self.num_intra_tiles - 2:
                prefetch_bytes = self.last_tile_bytes

            var src_next = self.input_ddr_ptr.unsafe_bitcast[
                UInt8
            ]().unsafe_offset((tile + 1) * self.num_elements_bytes)
            var attrs = QShimUdmaDescCommonAttrs(order_and_reserved=0)
            var status: UInt32 = 0

            self.src_dma_handle[self.next] = qshim_linear_udma_submit(
                self.thread_id,
                to_aic_jit_ptr(src_next),
                UInt32(prefetch_bytes),
                to_aic_jit_ptr(self.in_buf[self.next]),
                Pointer(to=attrs),
                True,
                Pointer(to=status),
            )

            _ = qshim_udma_wait(self.src_dma_handle[self.curr])

    # The DMA thread stays out of compute; only worker threads run softmax.
    def compute_tile(mut self):
        if self.thread_id != DMA_THREAD:
            softmax_outer[Self.dtype](
                self.thread_id,
                self.out_buf[self.curr].unsafe_bitcast[Scalar[Self.dtype]](),
                self.in_buf[self.curr].unsafe_bitcast[Scalar[Self.dtype]](),
                self.scratch.unsafe_bitcast[Scalar[Self.dtype]](),
                self.tiledim[0],
                self.tiledim[1],
            )

    # Write the output tile back to DDR, then rotate ping-pong buffers.
    def nsp_writeback_tile(mut self, tile: Int):
        if self.thread_id == DMA_THREAD:
            var dst_curr = self.output_ddr_ptr.unsafe_bitcast[
                UInt8
            ]().unsafe_offset(tile * self.num_elements_bytes)
            var attrs = QShimUdmaDescCommonAttrs(order_and_reserved=0)
            var status: UInt32 = 0

            self.dst_dma_handle[self.curr] = qshim_linear_udma_submit(
                self.thread_id,
                to_aic_jit_ptr(self.out_buf[self.curr]),
                UInt32(self.num_elements_bytes),
                to_aic_jit_ptr(dst_curr),
                Pointer(to=attrs),
                True,
                Pointer(to=status),
            )

            if tile != 0:
                _ = qshim_udma_wait(self.dst_dma_handle[self.prev])

        self.prev = self.curr
        self.curr = self.next
        self.next = self.prev

    # Wait for the last prefetched tile before computing on it.
    def nsp_dma_wait_tail_tile(self):
        if self.thread_id == DMA_THREAD:
            _ = qshim_udma_wait(self.src_dma_handle[self.curr])

    # The tail tile can be smaller, so recompute tiledim for it.
    def set_tail_tiledim(mut self):
        self.tiledim[0] = Int(
            (self.last_tile_bytes // Self.dtype_size) // self.row_length
        )
        self.tiledim[1] = self.row_length

    # Final writeback for the tail tile using the exact tail byte count.
    def nsp_writeback_tail(mut self):
        if self.thread_id == DMA_THREAD:
            var dst_last = self.output_ddr_ptr.unsafe_bitcast[
                UInt8
            ]().unsafe_offset(
                (self.num_intra_tiles - 1) * self.num_elements_bytes
            )
            var attrs = QShimUdmaDescCommonAttrs(order_and_reserved=1)
            var status: UInt32 = 0

            self.dst_dma_handle[self.curr] = qshim_linear_udma_submit(
                self.thread_id,
                to_aic_jit_ptr(self.out_buf[self.curr]),
                UInt32(self.last_tile_bytes),
                to_aic_jit_ptr(dst_last),
                Pointer(to=attrs),
                True,
                Pointer(to=status),
            )

            if self.num_intra_tiles > 1:
                _ = qshim_udma_wait(self.dst_dma_handle[self.prev])

            _ = qshim_udma_wait(self.dst_dma_handle[self.curr])


# Each compute thread processes a subset of rows.
@inline(.never)
def softmax_outer[
    dtype: DType, unroll: Int = get_unroll_factor[dtype]()
](
    thread_id: UInt32,
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    scratch: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    rows: Int,
    col_size: Int,
):
    comptime nelts = simd_width_of[dtype, target=default_qaic_accelerator()]()
    comptime seq = iota[.uint32, nelts]()
    comptime blockSize = unroll * nelts

    var large_block = (col_size // blockSize) * blockSize
    var small_block = (col_size // nelts) * nelts

    var rows_per_thread = rows // Int(NUM_COMPUTE_THREADS)
    var start_row = Int(thread_id) * rows_per_thread
    var end_row = start_row + rows_per_thread

    # Make sure the last thread handles any remaining rows.

    if thread_id == NUM_COMPUTE_THREADS - 1:
        end_row = rows

    for i in range(start_row, end_row):
        var inp = input.unsafe_offset(i * col_size)
        var outp = output.unsafe_offset(i * col_size)

        # here we need to achieve ILP ...
        # we need unroll size number of vectors (to store running max) without any dependencies
        # the ilp is still not guaranteed... not sure that compiler will spit this into unroll num of registers
        var running_max_big = SIMD[dtype, blockSize](min_or_neg_inf[dtype]())

        # Step 1: Calculate the maximum for the full row.
        for j in range(0, large_block, blockSize):
            var vec_big = inp.unsafe_load[width=blockSize](j)

            running_max_big = max(running_max_big, vec_big)

        var running_max_vec = running_max_big.slice[nelts, offset=0]()
        comptime for k in range(1, unroll):
            var part = running_max_big.slice[nelts, offset=k * nelts]()
            running_max_vec = max(running_max_vec, part)

        for j in range(large_block, small_block, nelts):
            var vec = inp.unsafe_load[width=nelts](j)
            running_max_vec = max(running_max_vec, vec)

        if small_block < col_size:
            var mask = seq.lt(SIMD[.uint32, nelts](col_size - small_block))
            var vec = masked_load[
                dtype=dtype, size=nelts, alignment=align_of[dtype]()
            ](
                addr=inp.unsafe_offset(small_block).as_imm(),
                mask=mask,
                passthrough=SIMD[dtype, nelts](min_or_neg_inf[dtype]()),
            )
            running_max_vec = max(running_max_vec, vec)

        var row_max = reduce_max(running_max_vec)[0]

        var running_max = SIMD[dtype, nelts](row_max)
        var running_sum_vec = SIMD[dtype, nelts](0)

        # Step 2: Calculate exponentials and accumulate their sum.
        for j in range(0, small_block, nelts):
            var vec = inp.unsafe_load[width=nelts](j)
            var exp_vec = exp(vec - running_max)
            running_sum_vec += exp_vec
            outp.unsafe_store[width=nelts](j, exp_vec)

        if small_block < col_size:
            var mask = seq.lt(SIMD[.uint32, nelts](col_size - small_block))
            var vec = masked_load[
                dtype=dtype, size=nelts, alignment=align_of[dtype]()
            ](
                addr=inp.unsafe_offset(small_block).as_imm(),
                mask=mask,
                passthrough=running_max,
            )

            var exp_vec = exp(vec - running_max)
            var valid_exp_vec = mask.select(exp_vec, SIMD[dtype, nelts](0))
            running_sum_vec += valid_exp_vec
            masked_store[size=nelts, alignment=align_of[dtype]()](
                value=valid_exp_vec,
                addr=(outp.unsafe_offset(small_block)),
                mask=mask,
            )

        var row_sum = reduce_add(running_sum_vec)[0]
        var inv_sum = Scalar[dtype](1) / row_sum

        var sum_inv_vec_big = SIMD[dtype, blockSize](inv_sum)

        # Step 3: Normalize by sum(exp(x_i - max)).
        for j in range(0, large_block, blockSize):
            var vec_big = outp.unsafe_load[width=blockSize](j)
            vec_big *= sum_inv_vec_big
            outp.unsafe_store[width=blockSize](j, vec_big)

        var running_sum_inv_vec = SIMD[dtype, nelts](inv_sum)

        for j in range(large_block, small_block, nelts):
            var vec = outp.unsafe_load[width=nelts](j)
            vec *= running_sum_inv_vec
            outp.unsafe_store[width=nelts](j, vec)

        if small_block < col_size:
            var mask = seq.lt(SIMD[.uint32, nelts](col_size - small_block))
            var norm_val = masked_load[
                dtype=dtype, size=nelts, alignment=align_of[dtype]()
            ](
                addr=outp.unsafe_offset(small_block).as_imm(),
                mask=mask,
                passthrough=SIMD[dtype, nelts](0),
            )
            var norm_vec = norm_val * running_sum_inv_vec

            masked_store[size=nelts, alignment=align_of[dtype]()](
                value=norm_vec,
                addr=(outp.unsafe_offset(small_block)),
                mask=mask,
            )


# ===-----------------------------------------------------------------------===#
# Kernel: Multi-threaded Softmax
# ===-----------------------------------------------------------------------===#


# Entry point for the tiled softmax kernel.
def softmax_kernel[
    dt: DType
](
    entry_config: Pointer[AicJitEntryPointConfig, MutUnsafeAnyOrigin],
    pointer_array: Pointer[AicJitPointerArray, MutUnsafeAnyOrigin],
) -> UInt32:
    var kernel = TilingSoftmax2d[dt](entry_config, pointer_array)

    # Return early if this NSP has no work.
    if not kernel.has_work():
        return 0

    # Prefetch the first tile.
    kernel.nsp_prefetch_first_tile()

    for tile in range(kernel.num_intra_tiles - 1):
        # Queue the next tile load.
        kernel.nsp_prefetch_next_tile(tile)

        # Barrier so compute threads wait for DMA.
        kernel.sync_threads()

        # Compute the current tile.
        kernel.compute_tile()

        # Barrier so compute and DMA threads meet up.
        kernel.sync_threads()

        # Write back the computed results.
        kernel.nsp_writeback_tile(tile)

    # Wait for the last tile load queued in the loop.
    kernel.nsp_dma_wait_tail_tile()

    # Update tile dimensions for the tail tile.
    kernel.set_tail_tiledim()

    # Wait until data is ready for the final compute step.
    kernel.sync_threads()

    # Compute the final tile.
    kernel.compute_tile()

    # Wait for compute to complete.
    kernel.sync_threads()

    # Write back the final tile; this call waits for DMA completion.
    kernel.nsp_writeback_tail()

    return 0


def main() raises:
    print_separator()
    print("QAIC Multi-threaded Softmax Test")
    print_separator()
    print()

    print("Step 1: Checking QAIC availability...")
    var qaic_available: Bool
    try:
        qaic_available = check_qaic_available()
    except:
        qaic_available = False

    if not qaic_available:
        print_qaic_not_available_message()
        return

    print("  QAIC device found!")
    print()

    comptime test_config_row: Array[Int, 1] = [
        1024,
        # 2048,
        # 4096,
        # 4096,
        # 8192,
        # 16384,
    ]

    comptime test_config_col: Array[Int, 1] = [
        1024,
        # 2048,
        # 4096,
        # 8192,
        # 8192,
        # 8192,
    ]

    comptime dtypes: Array[DType, 1] = [.float16]
    comptime assert len(test_config_row) == len(test_config_col)

    comptime total_tests = len(test_config_row)
    comptime total_types = len(dtypes)
    var passed_tests = 0
    var failed_tests = 0

    var output_dir = Path("./kernel_logs/softmax/")

    var ctx = DeviceContext.qaic(device_id=0)
    var jit_device = qaic_get_jit_device(ctx)
    print("  Context and JIT device ready")
    print()

    comptime for dtype_idx in range(len(dtypes)):
        comptime dtype = dtypes[dtype_idx]

        comptime kernel = softmax_kernel[dtype]

        print("=" * 60)
        print("DTYPE:", dtype, "  (", dtype_idx + 1, "/", total_types, ")")
        print("=" * 60)
        print()

        print("Step 2: Compiling multi-threaded kernel for", dtype, "...")
        var elf = compile_info[
            kernel,
            emission_kind="object",
            target=default_qaic_accelerator(),
        ]()
        print("  ELF size:", elf.asm.byte_length(), "bytes")
        print()

        print("Compiling smax kernel... for asm")
        var smax_asm = compile_info[
            kernel,
            emission_kind="asm",
            target=default_qaic_accelerator(),
        ]()
        print("  smax Assembly size:", smax_asm.asm.byte_length(), "bytes")

        var llvm_ir = compile_info[
            kernel,
            emission_kind="llvm",
            target=default_qaic_accelerator(),
        ]()

        var ir_dir = output_dir / Path("kernel_ir_asm")
        (ir_dir / ("smax_2d_" + String(dtype) + ".s")).write_text(
            String(smax_asm.asm)
        )
        (ir_dir / ("smax_2d_" + String(dtype) + ".ll")).write_text(
            String(llvm_ir.asm)
        )
        print("  ASM / LLVM-IR written to", output_dir)
        print()

        print("Loading JIT function...")
        var jit_func = qaic_load_jit_function(
            ctx,
            elf.function_name,
            elf.asm.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin(),
            UInt64(elf.asm.byte_length()),
        )
        print("  Loaded successfully")
        print()

        comptime for cfg_idx in range(total_tests):
            var _row_size = global_constant[test_config_row]()[cfg_idx]
            var _col_size = global_constant[test_config_col]()[cfg_idx]

            print_separator()
            print("Test ", cfg_idx + 1, "/", total_tests)
            print("rows =", _row_size, "  cols =", _col_size)
            print_separator()
            print()

            var total_size: Int = _col_size * _row_size
            var data_size: Int = (
                total_size * size_of[dtype, target=default_qaic_accelerator()]()
            )
            var size_buffer_size: Int = 2 * 4
            var alignment: UInt32 = 64
            var cu_bitmap: UInt64 = 0xFFFFFFFFFFFFFFFF

            print("Configuration:")
            print("  Total size:", total_size, "elements")
            print(
                "  Thread count:",
                NUM_THREADS,
                "(NUM_THREADS =",
                NUM_THREADS,
                ")",
            )
            print("  NSP count:", NUM_NSPS)
            print()

            print("Step 3: Allocating buffers...")
            print("data size used ...", data_size)

            var input_buf = qaic_allocate_jit_buffer(
                ctx,
                jit_device,
                QAIC_BUFFER_TYPE_DEV_DDR,
                QAIC_DEV_BUF_IO_RW,
                UInt64(data_size),
                alignment,
                cu_bitmap,
            )
            var output_buf = qaic_allocate_jit_buffer(
                ctx,
                jit_device,
                QAIC_BUFFER_TYPE_DEV_DDR,
                QAIC_DEV_BUF_IO_RW,
                UInt64(data_size),
                alignment,
                cu_bitmap,
            )
            var size_buf = qaic_allocate_jit_buffer(
                ctx,
                jit_device,
                QAIC_BUFFER_TYPE_DEV_DDR,
                QAIC_DEV_BUF_IO_RW,
                UInt64(size_buffer_size),
                alignment,
                cu_bitmap,
            )

            print("  Allocated input_a, output, size , udma sync buffers")
            print()

            print("Step 4: Preparing input data...")
            var input_host = List(
                length=total_size,
                fill_with=lambda (i: Int) -> Scalar[dtype]: Scalar[dtype](
                    Scalar[dtype](i) * 0.01
                ),
            )
            var output_host = List(length=total_size, fill=Scalar[dtype](0))
            var size_host: List[UInt32] = [
                UInt32(_row_size),
                UInt32(_col_size),
            ]

            print("  Input: a[i] = i * 0.01 for softmax size of ", total_size)
            print()
            print(
                "  softmax row and col sizes ",
                size_host[0],
                size_host[1],
            )
            print()

            print("Step 5: Copying data to device...")
            qaic_copy_jit_buffer(
                input_buf,
                input_host.unsafe_ptr().unsafe_bitcast[UInt8](),
                UInt64(data_size),
                QAIC_COPY_TO_DEVICE,
            )
            qaic_copy_jit_buffer(
                size_buf,
                size_host.unsafe_ptr().unsafe_bitcast[UInt8](),
                UInt64(size_buffer_size),
                QAIC_COPY_TO_DEVICE,
            )

            print("  Copied to device")
            print()

            print(
                "Step 6: Executing with",
                NUM_THREADS,
                "threads using per-core descriptors...",
            )

            var descs = List(
                length=Int(NUM_NSPS * 3),
                fill=QAicBufferDescriptor(input_buf, 0, 0, 0, 0, 0),
            )

            for core in range(NUM_NSPS):
                descs[core * 3 + 0] = QAicBufferDescriptor(
                    input_buf,
                    0,
                    UInt64(data_size),
                    QAIC_DEV_BUF_RESIDENT_KEEP,
                    QAIC_DEV_BUF_AUTO_MAP,
                    QAIC_DEV_BUF_ADDR_MODE_HSV32,
                )
                descs[core * 3 + 1] = QAicBufferDescriptor(
                    output_buf,
                    0,
                    UInt64(data_size),
                    QAIC_DEV_BUF_RESIDENT_KEEP,
                    QAIC_DEV_BUF_AUTO_MAP,
                    QAIC_DEV_BUF_ADDR_MODE_HSV32,
                )
                descs[core * 3 + 2] = QAicBufferDescriptor(
                    size_buf,
                    0,
                    UInt64(size_buffer_size),
                    QAIC_DEV_BUF_RESIDENT_KEEP,
                    QAIC_DEV_BUF_AUTO_MAP,
                    QAIC_DEV_BUF_ADDR_MODE_HSV32,
                )

            var file_name_prefix = String(
                "smax_2d",
                _row_size,
                "x",
                _col_size,
                "x",
                dtype,
            )
            var perf_output_dir = String(
                output_dir / ("profiling_mojo_" + String(dtype))
            )

            qaic_start_profiling(
                ctx,
                profiling_level=1,
                profiling_type=QAIC_PROFILING_INFERENCE_TRACE_TYPE,
                file_name_prefix=file_name_prefix,
                profiling_dir=perf_output_dir,
            )

            var is_active = qaic_is_profiling_active(ctx)
            print("  Profiling active after start:", is_active)
            print("  Output directory: ", perf_output_dir)
            print()

            qaic_execute_jit_function(
                ctx,
                jit_func,
                descs.unsafe_ptr(),
                3,
                NUM_NSPS,
                0x1F,
            )
            print("  Execution completed")
            print()

            qaic_stop_profiling(ctx)

            is_active = qaic_is_profiling_active(ctx)
            print("  Profiling active after stop:", is_active)
            print("  Profiling data written to ", perf_output_dir)
            print()

            print("Step 7: Copying results from device...")
            qaic_copy_jit_buffer(
                output_buf,
                output_host.unsafe_ptr().unsafe_bitcast[UInt8](),
                UInt64(data_size),
                QAIC_COPY_FROM_DEVICE,
            )
            print("  Copied output from device")
            print()

            print("Step 8: Verifying results...")
            var errors = 0

            for i in range(_row_size):
                var sum: Float32 = 0.0
                for j in range(_col_size):
                    var actual = output_host[_col_size * i + j]
                    sum = sum + actual.cast[.float32]()
                if abs(sum - 1.0) > 0.001:
                    errors += 1
                    print("bad row =", i, " sum =", sum)

            if errors == 0:
                print("  SUCCESS: All", total_size, "elements verified!")
                passed_tests += 1
            else:
                print("  FAILED:", errors, "row(s) with incorrect softmax sum")
                failed_tests += 1
            print()

            print("Step 9: Cleaning up...")
            qaic_release_jit_buffer(ctx, input_buf)
            qaic_release_jit_buffer(ctx, output_buf)
            qaic_release_jit_buffer(ctx, size_buf)
            print("  Done")
            print()

        qaic_release_jit_function(jit_func)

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
