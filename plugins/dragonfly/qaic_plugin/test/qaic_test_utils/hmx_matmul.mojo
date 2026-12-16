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
"""Shared single-NSP HMX 16-bit matmul kernel and host launcher.

The kernel computes `C = A * B` (row-major FP16 or BF16, FP32 accumulation) on
one NSP using the HMX unit; BF16 requires a V81 target. Dimensions are passed
via device buffers so a single loaded JIT function can be reused across matmuls
of different shapes — the tensor-parallel tests rely on this to run two
back-to-back matmuls per rank.

The matmul and the QCCL collective tests share this one definition.
Constraints of the single-tile design: `A`, `B`, `C` plus their crouton-format
copies must all fit in VTCM at once, so it targets small shapes (the tiled
`hmx_gemm` variant handles large ones).
"""

from max.gpu.host import DeviceContext
from qaic_max.host.qaic import (
    qaic_allocate_jit_buffer,
    qaic_copy_jit_buffer,
    qaic_execute_jit_function,
    qaic_load_jit_function,
    qaic_release_jit_buffer,
    QAicBuf,
    QAicDevice,
    QAicJitFunction,
    QAIC_BUFFER_TYPE_DEV_DDR,
    QAIC_COPY_TO_DEVICE,
    QAIC_DEV_BUF_IO_RW,
)

from qaic_max.sync import sync_threads
from qaic_max.target import compile_info_npu, thread_mask
from qaic_std.target import (
    dma_thread_id,
    hmx_thread_id,
    npu_thread_idx,
    num_hvx_threads,
)
from qaic_std.qshim import (
    qshim_get_base_vtcm_addr,
    qshim_linear_udma_submit,
    qshim_udma_wait,
    QShimUdmaDescCommonAttrs,
    to_aic_jit_ptr,
)
from qaic_std.hmx import (
    HMXMatmulDims,
    hmx_flat_dims_yd,
    hmx_crouton_matmul_16b,
    hmx_crouton_size_in_bytes,
    hmx_matmul_bias_init_16b,
    HMX_ALIGNMENT,
    HMX_INPUT_ALIGNMENT,
    HMX_WEIGHT_ALIGNMENT,
)
from builtin_kernels.qaic.tile.hmx_crouton import (
    hmx_matmul_crouton_to_rm_16b,
    hmx_rm_matmul_lhs_to_crouton_16b,
    hmx_rm_matmul_rhs_to_crouton_16b,
)

from .hmx import vtcm_align


# ===-----------------------------------------------------------------------===#
# HMX Matmul Kernel (runs on device)
# ===-----------------------------------------------------------------------===#


def hmx_matmul_kernel[
    is_bf16: Bool = False
](
    c_ptr: Pointer[UInt8, MutUnsafeAnyOrigin],
    a_ptr: Pointer[UInt8, MutUnsafeAnyOrigin],
    b_ptr: Pointer[UInt8, MutUnsafeAnyOrigin],
    m_ptr: Pointer[UInt32, MutUnsafeAnyOrigin],
    k_ptr: Pointer[UInt32, MutUnsafeAnyOrigin],
    n_ptr: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    """HMX-accelerated 16-bit matrix multiplication kernel.

    Computes C = A * B using HMX hardware on a single NSP.

    Parameters:
        is_bf16: Whether the operands and output are BF16 rather than FP16.
            BF16 requires a V81 target.

    Dispatched on every thread of one NSP (`thread_mask()`). The HVX threads
    run the crouton conversions, the HMX thread runs bias init and the matmul,
    and the DMA thread moves data between DDR and VTCM. On V68 the HMX and DMA
    roles share one thread. Every thread meets at each phase barrier.
    """
    var thread_id = UInt32(npu_thread_idx())
    var tid = Int(thread_id)
    var is_hvx = tid < num_hvx_threads()
    var is_hmx = tid == hmx_thread_id()
    var is_dma = tid == dma_thread_id()

    var m = Int(m_ptr[0])
    var k = Int(k_ptr[0])
    var n = Int(n_ptr[0])

    var lhs_bytes = m * k * 2
    var rhs_bytes = k * n * 2
    var out_bytes = m * n * 2

    # ---- Phase 0: HMX bias init ----
    # Bias init stages a table at VTCM offset 0, which the input DMA reuses.
    if is_hmx:
        _ = hmx_matmul_bias_init_16b(is_bf16)
    sync_threads(thread_id)

    # ---- VTCM allocation ----
    var vtcm_base = qshim_get_base_vtcm_addr()
    var off = 0

    off = vtcm_align(off, HMX_INPUT_ALIGNMENT)
    var lhs_vtcm = vtcm_base.unsafe_offset(off)
    off = off + lhs_bytes
    off = vtcm_align(off, HMX_INPUT_ALIGNMENT)
    var rhs_vtcm = vtcm_base.unsafe_offset(off)
    off = off + rhs_bytes

    var lhs_flat = hmx_flat_dims_yd(m, k)
    var dims = HMXMatmulDims(m, n, k)
    var lhs_crouton_bytes = hmx_crouton_size_in_bytes(dims.lhs_crouton)

    off = vtcm_align(off, HMX_ALIGNMENT)
    var lhs_crouton_vtcm = vtcm_base.unsafe_offset(off)
    off = off + lhs_crouton_bytes

    var k_aligned = (k + 31) & ~31
    var n_aligned = (n + 31) & ~31
    var rhs_weight_bytes = k_aligned * n_aligned * 2

    off = vtcm_align(off, HMX_WEIGHT_ALIGNMENT)
    var rhs_crouton_vtcm = vtcm_base.unsafe_offset(off)
    off = off + rhs_weight_bytes

    var out_crouton_bytes = hmx_crouton_size_in_bytes(dims.out_crouton)

    off = vtcm_align(off, HMX_ALIGNMENT)
    var out_crouton_vtcm = vtcm_base.unsafe_offset(off)
    off = off + out_crouton_bytes

    off = vtcm_align(off, 128)
    var out_vtcm = vtcm_base.unsafe_offset(off)
    off = off + out_bytes

    # ---- Phase 1: DMA input DDR -> VTCM ----
    if is_dma:
        var st1: UInt32 = 0
        var st2: UInt32 = 0
        var at1 = QShimUdmaDescCommonAttrs(order_and_reserved=0)
        var at2 = QShimUdmaDescCommonAttrs(order_and_reserved=0)
        var h1 = qshim_linear_udma_submit(
            thread_id,
            to_aic_jit_ptr(a_ptr),
            UInt32(lhs_bytes),
            to_aic_jit_ptr(lhs_vtcm),
            Pointer(to=at1),
            True,
            Pointer(to=st1),
        )
        var h2 = qshim_linear_udma_submit(
            thread_id,
            to_aic_jit_ptr(b_ptr),
            UInt32(rhs_bytes),
            to_aic_jit_ptr(rhs_vtcm),
            Pointer(to=at2),
            True,
            Pointer(to=st2),
        )
        _ = qshim_udma_wait(h1)
        _ = qshim_udma_wait(h2)
    sync_threads(thread_id)

    # ---- Phase 2: Convert to crouton ----
    if is_hvx:
        _ = hmx_rm_matmul_rhs_to_crouton_16b(
            rhs_crouton_vtcm,
            rhs_vtcm,
            Pointer(to=dims.weight).unsafe_bitcast[UInt8](),
            Int32(thread_id),
        )
        _ = hmx_rm_matmul_lhs_to_crouton_16b(
            lhs_crouton_vtcm,
            lhs_vtcm,
            Pointer(to=dims.lhs_crouton).unsafe_bitcast[UInt8](),
            Pointer(to=lhs_flat).unsafe_bitcast[UInt8](),
            Int32(thread_id),
        )
    sync_threads(thread_id)

    # ---- Phase 3: HMX matmul ----
    if is_hmx:
        _ = hmx_crouton_matmul_16b(
            out_crouton_vtcm,
            lhs_crouton_vtcm.as_imm(),
            rhs_crouton_vtcm,
            Pointer(to=dims),
            clear_acc=True,
            write_dst=True,
            is_bf16=is_bf16,
        )
    sync_threads(thread_id)

    # ---- Phase 4: Convert output crouton -> row-major ----
    if is_hvx:
        _ = hmx_matmul_crouton_to_rm_16b(
            out_vtcm,
            out_crouton_vtcm,
            Pointer(to=dims.out_flat).unsafe_bitcast[UInt8](),
            Pointer(to=dims.out_crouton).unsafe_bitcast[UInt8](),
            Int32(thread_id),
        )
    sync_threads(thread_id)

    # ---- Phase 5: DMA output VTCM -> DDR ----
    if is_dma:
        var st_out: UInt32 = 0
        var at_out = QShimUdmaDescCommonAttrs(order_and_reserved=0)
        var h_out = qshim_linear_udma_submit(
            thread_id,
            to_aic_jit_ptr(out_vtcm),
            UInt32(out_bytes),
            to_aic_jit_ptr(c_ptr),
            Pointer(to=at_out),
            True,
            Pointer(to=st_out),
        )
        _ = qshim_udma_wait(h_out)
    sync_threads(thread_id)


# ===-----------------------------------------------------------------------===#
# Host-side launch helpers
# ===-----------------------------------------------------------------------===#


def alloc_dev_16b(
    ctx: DeviceContext, jit_device: QAicDevice, n_elems: Int
) raises -> QAicBuf:
    """Allocates a read-write device DDR buffer holding `n_elems` 16-bit values.

    Args:
        ctx: The QAIC DeviceContext.
        jit_device: The JIT device handle.
        n_elems: Number of 16-bit elements (buffer is `2 * n_elems` bytes).

    Returns:
        A device buffer handle; release with `qaic_release_jit_buffer`.
    """
    return qaic_allocate_jit_buffer(
        ctx,
        jit_device,
        QAIC_BUFFER_TYPE_DEV_DDR,
        QAIC_DEV_BUF_IO_RW,
        UInt64(n_elems * 2),
        128,
        0xFFFFFFFFFFFFFFFF,
    )


def alloc_dev_fp16(
    ctx: DeviceContext, jit_device: QAicDevice, n_elems: Int
) raises -> QAicBuf:
    """Allocates a read-write device DDR buffer holding `n_elems` FP16
    values."""
    return alloc_dev_16b(ctx, jit_device, n_elems)


def compile_and_load_hmx_matmul[
    is_bf16: Bool = False
](ctx: DeviceContext) raises -> QAicJitFunction:
    """Compile `hmx_matmul_kernel` and load it onto `ctx`'s JIT device.

    Parameters:
        is_bf16: Whether to compile the BF16 kernel rather than the FP16 one.

    Args:
        ctx: The QAIC DeviceContext to load the kernel onto.

    Returns:
        A loaded JIT function handle, reusable across matmuls of any shape.
    """
    var elf = compile_info_npu[hmx_matmul_kernel[is_bf16]]()
    return qaic_load_jit_function(
        ctx,
        elf.function_name,
        elf.asm.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin(),
        UInt64(elf.asm.byte_length()),
    )


def run_hmx_matmul(
    ctx: DeviceContext,
    jit_device: QAicDevice,
    jit_func: QAicJitFunction,
    c_buf: QAicBuf,
    a_buf: QAicBuf,
    b_buf: QAicBuf,
    m: Int,
    k: Int,
    n: Int,
) raises:
    """Runs `C = A * B` on device, blocking until the kernel completes.

    `a_buf`/`b_buf` must already hold the row-major FP16 inputs (`[m, k]` and
    `[k, n]`); `c_buf` receives the row-major FP16 output (`[m, n]`). Dimensions
    are uploaded into scratch device buffers, so the same `jit_func` works for
    any shape. Execution is synchronous: on return, `c_buf` holds the result.

    Args:
        ctx: The QAIC DeviceContext.
        jit_device: The JIT device handle (for dim-buffer allocation).
        jit_func: A function handle from `compile_and_load_hmx_matmul`.
        c_buf: Output buffer, `[m, n]` FP16.
        a_buf: LHS buffer, `[m, k]` FP16.
        b_buf: RHS buffer, `[k, n]` FP16.
        m: Output rows.
        k: Contraction dimension.
        n: Output columns.
    """
    comptime ALIGNMENT: UInt32 = 128
    comptime CU_BITMAP: UInt64 = 0xFFFFFFFFFFFFFFFF
    comptime DIM_BYTES: UInt64 = 4

    var m_buf = qaic_allocate_jit_buffer(
        ctx,
        jit_device,
        QAIC_BUFFER_TYPE_DEV_DDR,
        QAIC_DEV_BUF_IO_RW,
        DIM_BYTES,
        ALIGNMENT,
        CU_BITMAP,
    )
    var k_buf = qaic_allocate_jit_buffer(
        ctx,
        jit_device,
        QAIC_BUFFER_TYPE_DEV_DDR,
        QAIC_DEV_BUF_IO_RW,
        DIM_BYTES,
        ALIGNMENT,
        CU_BITMAP,
    )
    var n_buf = qaic_allocate_jit_buffer(
        ctx,
        jit_device,
        QAIC_BUFFER_TYPE_DEV_DDR,
        QAIC_DEV_BUF_IO_RW,
        DIM_BYTES,
        ALIGNMENT,
        CU_BITMAP,
    )

    var m_host: List[UInt32] = [UInt32(m)]
    var k_host: List[UInt32] = [UInt32(k)]
    var n_host: List[UInt32] = [UInt32(n)]
    qaic_copy_jit_buffer(
        m_buf,
        m_host.unsafe_ptr().unsafe_bitcast[UInt8](),
        DIM_BYTES,
        QAIC_COPY_TO_DEVICE,
    )
    qaic_copy_jit_buffer(
        k_buf,
        k_host.unsafe_ptr().unsafe_bitcast[UInt8](),
        DIM_BYTES,
        QAIC_COPY_TO_DEVICE,
    )
    qaic_copy_jit_buffer(
        n_buf,
        n_host.unsafe_ptr().unsafe_bitcast[UInt8](),
        DIM_BYTES,
        QAIC_COPY_TO_DEVICE,
    )

    var buffers: List[QAicBuf] = [c_buf, a_buf, b_buf, m_buf, k_buf, n_buf]

    # One NSP, every thread. Blocks until complete.
    qaic_execute_jit_function(
        ctx,
        jit_func,
        buffers.unsafe_ptr(),
        6,
        1,
        UInt32(thread_mask()),
    )

    qaic_release_jit_buffer(ctx, m_buf)
    qaic_release_jit_buffer(ctx, k_buf)
    qaic_release_jit_buffer(ctx, n_buf)
