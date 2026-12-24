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
"""Check crouton padding at the DMA/HMX boundary for unaligned shapes.

Crouton dims round M and K up to a multiple of 32, so a shape that is not a
whole number of 32x32 tiles gives a crouton buffer with pad lanes that have no
row-major source element. The production kernels use only whole tiles; this
test drives the sub-tile and unaligned shapes through the crouton converters
and checks two things:

1. `row-major -> crouton -> row-major` reconstructs the valid [M, K] region
   exactly.

2. The packed crouton holds every valid element at its crouton-layout address
   and zero in every pad lane, so a caller need not pre-zero crouton scratch.
   The kernel fills the scratch with a 0xAB sentinel before packing, so a pad
   lane the converter skips shows up as nonzero.

It is registered `manual` because the production kernels never take these
shapes.
"""

from common import print_separator, print_test_header
from qaic_test_utils.rng import Xorshift32
from qaic_test_utils.hmx import vtcm_align, npu_is_hmx_thread

from std.math import align_up

from std.testing import TestSuite, assert_equal
from std.utils.coord import Coord


from qaic_max import DeviceContext  # extend DeviceContext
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

from qaic_max.target import (
    npu_thread_idx,
    compile_info_npu,
)
from qaic_max.qshim import (
    qshim_get_base_vtcm_addr,
    qshim_linear_udma_submit,
    qshim_udma_wait,
    QShimUdmaDescCommonAttrs,
    to_aic_jit_ptr,
)
from qaic_max.hmx import (
    hmx_flat_dims_yd,
    hmx_crouton_dims_from_flat,
    hmx_crouton_size_in_bytes,
    hmx_matmul_bias_init_16b,
    hmx_sync_hvx_and_hmx_threads,
    hmx_sync_hvx_and_dma_threads,
    HMX_ALIGNMENT,
    HMX_INPUT_ALIGNMENT,
)
from builtin_kernels.qaic.tile.crouton_layout import (
    CroutonGridOrder,
    CroutonOrder,
    crouton_layout,
    crouton_tile_cols,
    crouton_tile_rows,
)
from builtin_kernels.qaic.tile.hmx_crouton import (
    hmx_rm_matmul_lhs_to_crouton_16b,
    hmx_matmul_crouton_to_rm_16b,
)


comptime PAD_SENTINEL: UInt8 = 0xAB


def crouton_pad_probe_kernel(
    out_rm_ptr: Pointer[UInt8, MutUnsafeAnyOrigin],
    out_crouton_ptr: Pointer[UInt8, MutUnsafeAnyOrigin],
    inp_ptr: Pointer[UInt8, MutUnsafeAnyOrigin],
    m_ptr: Pointer[UInt32, MutUnsafeAnyOrigin],
    k_ptr: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    """Packs [M,K] into a sentinel-filled crouton buffer and exports both the
    reconstructed row-major result and the raw crouton bytes.
    """
    var thread_id = UInt32(npu_thread_idx())
    var is_hmx = npu_is_hmx_thread()

    var m = Int(m_ptr[])
    var k = Int(k_ptr[])
    var data_bytes = m * k * 2

    var flat = hmx_flat_dims_yd(m, k)
    var crouton = hmx_crouton_dims_from_flat(flat)
    var crouton_bytes = hmx_crouton_size_in_bytes(crouton)

    if is_hmx:
        _ = hmx_matmul_bias_init_16b()
    hmx_sync_hvx_and_hmx_threads(thread_id)

    var vtcm = qshim_get_base_vtcm_addr()
    var off = 0
    off = vtcm_align(off, HMX_INPUT_ALIGNMENT)
    var inp_vtcm = vtcm.unsafe_offset(off)
    off += data_bytes
    off = vtcm_align(off, HMX_ALIGNMENT)
    var crouton_vtcm = vtcm.unsafe_offset(off)
    off += crouton_bytes
    off = vtcm_align(off, HMX_INPUT_ALIGNMENT)
    var out_vtcm = vtcm.unsafe_offset(off)

    # Phase 1: DMA input DDR -> VTCM and pre-fill the crouton scratch with a
    # sentinel so untouched pad lanes are recognizable after packing.
    if is_hmx:
        var st: UInt32 = 0
        var at = QShimUdmaDescCommonAttrs(order_and_reserved=0)
        var h = qshim_linear_udma_submit(
            thread_id,
            to_aic_jit_ptr(inp_ptr),
            UInt32(data_bytes),
            to_aic_jit_ptr(inp_vtcm),
            Pointer(to=at),
            True,
            Pointer(to=st),
        )
        _ = qshim_udma_wait(h)
        for i in range(crouton_bytes):
            crouton_vtcm.unsafe_offset(i)[] = PAD_SENTINEL
    hmx_sync_hvx_and_dma_threads(thread_id)

    # Phase 2: pack row-major -> crouton.
    if not is_hmx:
        _ = hmx_rm_matmul_lhs_to_crouton_16b(
            crouton_vtcm,
            inp_vtcm,
            Pointer(to=crouton).unsafe_bitcast[UInt8](),
            Pointer(to=flat).unsafe_bitcast[UInt8](),
            Int32(thread_id),
        )
    hmx_sync_hvx_and_hmx_threads(thread_id)

    # Phase 3: unpack crouton -> row-major (valid [M,K] extent only).
    if not is_hmx:
        _ = hmx_matmul_crouton_to_rm_16b(
            out_vtcm,
            crouton_vtcm,
            Pointer(to=flat).unsafe_bitcast[UInt8](),
            Pointer(to=crouton).unsafe_bitcast[UInt8](),
            Int32(thread_id),
        )
    hmx_sync_hvx_and_hmx_threads(thread_id)

    # Phase 4: export reconstructed row-major and raw crouton bytes.
    if is_hmx:
        var st: UInt32 = 0
        var at = QShimUdmaDescCommonAttrs(order_and_reserved=0)
        var h_rm = qshim_linear_udma_submit(
            thread_id,
            to_aic_jit_ptr(out_vtcm),
            UInt32(data_bytes),
            to_aic_jit_ptr(out_rm_ptr),
            Pointer(to=at),
            True,
            Pointer(to=st),
        )
        _ = qshim_udma_wait(h_rm)
        var h_cr = qshim_linear_udma_submit(
            thread_id,
            to_aic_jit_ptr(crouton_vtcm),
            UInt32(crouton_bytes),
            to_aic_jit_ptr(out_crouton_ptr),
            Pointer(to=at),
            True,
            Pointer(to=st),
        )
        _ = qshim_udma_wait(h_cr)
    hmx_sync_hvx_and_dma_threads(thread_id)


def probe_shape(M: Int, K: Int, ctx: DeviceContext) raises:
    var flat = hmx_flat_dims_yd(M, K)
    var crouton = hmx_crouton_dims_from_flat(flat)
    var crouton_bytes = hmx_crouton_size_in_bytes(crouton)
    var y_tiles = Int(crouton.y_dim)
    var d_tiles = Int(crouton.d_dim)
    var valid_elems = M * K
    var tile_elems = y_tiles * 32 * d_tiles * 32

    print(
        "  shape [",
        M,
        ",",
        K,
        "] -> crouton",
        y_tiles,
        "x",
        d_tiles,
        "tiles;",
        valid_elems,
        "valid /",
        tile_elems,
        "padded elements",
    )

    var size = M * K
    var data_bytes = size * 2
    var jit_device = qaic_get_jit_device(ctx)

    var inp_buf = qaic_allocate_jit_buffer(
        ctx,
        jit_device,
        QAIC_BUFFER_TYPE_DEV_DDR,
        QAIC_DEV_BUF_IO_RW,
        UInt64(data_bytes),
        128,
        0xFFFFFFFFFFFFFFFF,
    )
    var out_rm_buf = qaic_allocate_jit_buffer(
        ctx,
        jit_device,
        QAIC_BUFFER_TYPE_DEV_DDR,
        QAIC_DEV_BUF_IO_RW,
        UInt64(data_bytes),
        128,
        0xFFFFFFFFFFFFFFFF,
    )
    var out_crouton_buf = qaic_allocate_jit_buffer(
        ctx,
        jit_device,
        QAIC_BUFFER_TYPE_DEV_DDR,
        QAIC_DEV_BUF_IO_RW,
        UInt64(crouton_bytes),
        128,
        0xFFFFFFFFFFFFFFFF,
    )
    var m_buf = qaic_allocate_jit_buffer(
        ctx,
        jit_device,
        QAIC_BUFFER_TYPE_DEV_DDR,
        QAIC_DEV_BUF_IO_RW,
        UInt64(4),
        128,
        0xFFFFFFFFFFFFFFFF,
    )
    var k_buf = qaic_allocate_jit_buffer(
        ctx,
        jit_device,
        QAIC_BUFFER_TYPE_DEV_DDR,
        QAIC_DEV_BUF_IO_RW,
        UInt64(4),
        128,
        0xFFFFFFFFFFFFFFFF,
    )

    var inp_host = List(length=size, fill=Float16(0))
    var out_rm_host = List(length=size, fill=Float16(0))
    var out_crouton_host = List(length=crouton_bytes, fill=UInt8(0))
    var rng = Xorshift32.from_time()
    # Avoid 0.0 so a zero in the reconstructed buffer is unambiguous.
    rng.fill_fp16(inp_host.unsafe_ptr(), size, scale=1.0)
    for i in range(size):
        if inp_host[i] == Float16(0):
            inp_host[i] = Float16(0.5)

    var m_host: List[UInt32] = [UInt32(M)]
    var k_host: List[UInt32] = [UInt32(K)]

    qaic_copy_jit_buffer(
        inp_buf,
        inp_host.unsafe_ptr().unsafe_bitcast[UInt8](),
        UInt64(data_bytes),
        QAIC_COPY_TO_DEVICE,
    )
    qaic_copy_jit_buffer(
        m_buf,
        m_host.unsafe_ptr().unsafe_bitcast[UInt8](),
        UInt64(4),
        QAIC_COPY_TO_DEVICE,
    )
    qaic_copy_jit_buffer(
        k_buf,
        k_host.unsafe_ptr().unsafe_bitcast[UInt8](),
        UInt64(4),
        QAIC_COPY_TO_DEVICE,
    )

    var elf = compile_info_npu[crouton_pad_probe_kernel]()
    var jit_func = qaic_load_jit_function(
        ctx,
        elf.function_name,
        elf.asm.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin(),
        UInt64(elf.asm.byte_length()),
    )

    var buffers: List[QAicBuf] = [
        out_rm_buf,
        out_crouton_buf,
        inp_buf,
        m_buf,
        k_buf,
    ]
    qaic_execute_jit_function(
        ctx,
        jit_func,
        buffers.unsafe_ptr(),
        5,
        num_cores=1,
        thread_mask=UInt32(0x1F),
    )

    qaic_copy_jit_buffer(
        out_rm_buf,
        out_rm_host.unsafe_ptr().unsafe_bitcast[UInt8](),
        UInt64(data_bytes),
        QAIC_COPY_FROM_DEVICE,
    )
    qaic_copy_jit_buffer(
        out_crouton_buf,
        out_crouton_host.unsafe_ptr(),
        UInt64(crouton_bytes),
        QAIC_COPY_FROM_DEVICE,
    )

    # (1) Reconstruction of the valid region.
    var mismatches = 0
    for i in range(size):
        if out_rm_host[i] != inp_host[i]:
            mismatches += 1
    print(
        "    valid-region round-trip:",
        size - mismatches,
        "/",
        size,
        "exact (",
        mismatches,
        "mismatches )",
    )

    # (2) Every crouton lane: the input element, or zero for a pad lane.
    var layout = crouton_layout[
        DType.float16, CroutonOrder.SPATIAL_MAJOR, CroutonGridOrder.ROW_MAJOR
    ](M, K)
    var crouton_host = out_crouton_host.unsafe_ptr().unsafe_bitcast[UInt16]()
    var inp_bits = inp_host.unsafe_ptr().unsafe_bitcast[UInt16]()
    var lane_mismatches = 0
    var nonzero_pads = 0
    for row in range(align_up(M, crouton_tile_rows[DType.float16]())):
        for col in range(align_up(K, crouton_tile_cols())):
            var lane = crouton_host.unsafe_offset(
                Int(layout(Coord(row, col)))
            )[]
            if row < M and col < K:
                if lane != inp_bits.unsafe_offset(row * K + col)[]:
                    lane_mismatches += 1
            elif lane != 0:
                nonzero_pads += 1
    print(
        "    crouton lanes:",
        lane_mismatches,
        "valid mismatches |",
        nonzero_pads,
        "nonzero pad lanes",
    )

    qaic_release_jit_buffer(ctx, inp_buf)
    qaic_release_jit_buffer(ctx, out_rm_buf)
    qaic_release_jit_buffer(ctx, out_crouton_buf)
    qaic_release_jit_buffer(ctx, m_buf)
    qaic_release_jit_buffer(ctx, k_buf)
    qaic_release_jit_function(jit_func)

    assert_equal(mismatches, 0)
    assert_equal(lane_mismatches, 0)
    assert_equal(nonzero_pads, 0)


def test_crouton_padding_subtile() raises:
    print_test_header("crouton padding: sub-tile shapes (< 32)")
    var ctx = DeviceContext.qaic(device_id=0)
    probe_shape(8, 8, ctx)
    probe_shape(16, 16, ctx)
    probe_shape(31, 31, ctx)


def test_crouton_padding_unaligned() raises:
    print_test_header("crouton padding: unaligned shapes")
    var ctx = DeviceContext.qaic(device_id=0)
    probe_shape(33, 33, ctx)
    probe_shape(40, 24, ctx)
    probe_shape(33, 17, ctx)
    probe_shape(17, 65, ctx)
    print_separator()
    print("TEST PASSED!")
    print_separator()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
