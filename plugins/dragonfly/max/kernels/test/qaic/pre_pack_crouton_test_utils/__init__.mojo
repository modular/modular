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
"""Test-only utilities for constructing pre-packed (crouton tile-major) B.

These device kernels build the tile-major HMX crouton layout that the
`b_packed=True` matmul consumers expect, from a raw row-major ([K, N]) or
transposed ([N, K]) B. They are test-data-construction helpers — NOT part of
the production matmul dispatch — used by the matmul and grouped-matmul tests to
generate packed B inputs. Relocated here (with their small VTCM/DMA helpers)
when the legacy BLIS backend they used to live beside was removed.
"""

from std.math import ceildiv, align_up
from std.memory import AddressSpace
from qaic_max.target import (
    hmx_thread_id,
    npu_core_idx,
    npu_thread_idx,
)
from qaic_max.qshim import (
    QShim2DUdmaDescAttrs,
    QShimUdmaDescCommonAttrs,
    qshim_2d_udma_submit,
    qshim_get_base_vtcm_addr,
    qshim_linear_udma_submit,
    qshim_udma_wait,
    to_aic_jit_ptr,
)
from qaic_max.hmx import (
    QAicHMXDims,
    HMX_ALIGNMENT,
)
from builtin_kernels.qaic.tile.hmx_crouton import (
    hmx_cm_matmul_rhs_to_crouton_16b,
    hmx_rm_matmul_rhs_to_crouton_16b,
)
from builtin_kernels.qaic.matmul.matmul_universal_impl import (
    CONVERT_REPLICATION,
    NUM_CROUTON_HVX,
)
from qaic_max.sync import sync_threads


@inline(.always)
def vtcm_alloc_aligned(
    vtcm_base: Pointer[UInt8, MutUnsafeAnyOrigin],
    mut vtcm_used: UInt32,
    size: UInt32,
    alignment: Int,
) -> Pointer[UInt8, MutUnsafeAnyOrigin]:
    """Bump-allocate `size` bytes from `vtcm_base`, aligning the start to
    `alignment`. Updates `vtcm_used`."""
    var aligned_offset = UInt32(align_up(Int(vtcm_used), alignment))
    vtcm_used = aligned_offset + size
    return vtcm_base.unsafe_offset(Int(aligned_offset))


@inline(.always)
def _hmx_dma_submit_2d(
    tid: UInt32,
    src: Pointer[UInt8, MutUnsafeAnyOrigin],
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
    height: UInt32,
    width_bytes: UInt32,
    src_stride_bytes: UInt32,
    dst_stride_bytes: UInt32,
) -> UInt32:
    """2D strided DMA. height rows of width_bytes each; row strides as given."""
    var height_width = (width_bytes << 16) | height
    var dest_stride_src_stride = (src_stride_bytes << 16) | dst_stride_bytes
    var attrs = QShim2DUdmaDescAttrs[](
        desc_type_reserved=0,
        height_width=height_width,
        dest_stride_src_stride=dest_stride_src_stride,
        reserved=0,
        common_attrs={},
    )
    var status: UInt32 = 0
    return qshim_2d_udma_submit(
        tid,
        to_aic_jit_ptr(src),
        to_aic_jit_ptr(dst),
        Pointer(to=attrs),
        True,
        Pointer(to=status),
    )


@inline(.always)
def _hmx_dma_submit_2d_safe(
    tid: UInt32,
    src: Pointer[UInt8, MutUnsafeAnyOrigin],
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
    height: UInt32,
    width_bytes: UInt32,
    src_stride_bytes: UInt32,
    dst_stride_bytes: UInt32,
) -> UInt32:
    """2D strided DMA with overflow fallback.

    If either stride exceeds the 16-bit limit of QShim2DUdmaDescAttrs (65535
    bytes — N > 32768 fp16), falls back to `height` serial 1D DMAs: each
    intermediate row is awaited before submitting the next. Returns the last
    row's handle so callers can unconditionally call qshim_udma_wait — same
    contract as the fast path.
    """
    if src_stride_bytes <= UInt32(65535) and dst_stride_bytes <= UInt32(65535):
        return _hmx_dma_submit_2d(
            tid,
            src,
            dst,
            height,
            width_bytes,
            src_stride_bytes,
            dst_stride_bytes,
        )
    # Large-stride fallback: serialize to fix two bugs in the old parallel path:
    #   (1) Array[UInt32, 512] overflowed when height > 512 (kc_curr=768
    #       for b_transposed=False with N > 32768) → Hexagon DSP stack corruption.
    #   (2) Returning 0 caused callers to call qshim_udma_wait(INVALID_UDMA_HANDLE)
    #       which faults the device → ERROR FATAL.
    var attrs = QShimUdmaDescCommonAttrs(order_and_reserved=0)
    var status: UInt32 = 0
    var h: UInt32 = 0
    for r in range(Int(height)):
        if r > 0:
            _ = qshim_udma_wait(h)
        h = qshim_linear_udma_submit(
            tid,
            to_aic_jit_ptr(src.unsafe_offset(Int(src_stride_bytes) * r)),
            width_bytes,
            to_aic_jit_ptr(dst.unsafe_offset(Int(dst_stride_bytes) * r)),
            Pointer(to=attrs),
            True,
            Pointer(to=status),
        )
    return h


# =====================================================================
# pre_pack_crouton_b_npu_kernel: device pack + crouton for row-major B
# (K × N) into tile-major + crouton at B_dst.
# =====================================================================
def pre_pack_crouton_b_npu_kernel[
    in_type: DType
](
    B_src: Pointer[Scalar[in_type], MutUnsafeAnyOrigin],
    B_dst: Pointer[Scalar[in_type], MutUnsafeAnyOrigin],
    N_i: Int32,
    K_i: Int32,
    KC_i: Int32,
    NC_i: Int32,
    num_cores_i: Int32,
):
    # Shape/tile dims arrive as inline scalar args (baked into the command
    # buffer as local storage), NOT a small `dims` device buffer — a small
    # constant passed as a device-buffer descriptor triggers a QAIC
    # completion-path hazard under async submission ("Response hdr size is
    # zero" / QS_ERROR).
    var N = Int(N_i)
    var K = Int(K_i)
    var kc = Int(KC_i)
    var nc = Int(NC_i)
    var num_cores = Int(num_cores_i)
    var num_k = K // kc
    var num_n = ceildiv(N, nc)
    var total_tiles = num_k * num_n

    var nsp_id = Int(npu_core_idx())
    var thread_id = UInt32(npu_thread_idx())

    # The HMX thread issues the DMAs, so every phase ends in a barrier over
    # all threads: on AI200 the HMX and DMA threads differ, and the HVX+HMX
    # and HVX+DMA barriers each leave one launched thread out.
    var hmx_tid = UInt32(hmx_thread_id())
    var is_hmx = thread_id == hmx_tid

    var bc_bytes = UInt32(kc * nc * 2)

    var vtcm_base = qshim_get_base_vtcm_addr()
    var used: UInt32 = 0
    var Bc_raw_stage = vtcm_alloc_aligned(
        vtcm_base, used, bc_bytes, HMX_ALIGNMENT
    )
    var Bc_crouton_stage = vtcm_alloc_aligned(
        vtcm_base, used, bc_bytes, HMX_ALIGNMENT
    )

    var B_src_u8 = Pointer[UInt8, MutUnsafeAnyOrigin](
        unsafe_from_address=Int(B_src)
    )
    var B_dst_u8 = Pointer[UInt8, MutUnsafeAnyOrigin](
        unsafe_from_address=Int(B_dst)
    )

    var tile_id = nsp_id
    while tile_id < total_tiles:
        var p, j = divmod(tile_id, num_n)
        var jc = j * nc
        var nc_curr_tile = nc
        if jc + nc > N:
            nc_curr_tile = N - jc
        var valid_bytes = UInt32(kc * nc_curr_tile * 2)
        var src_off = (p * kc * N + jc) * 2
        var dst_off = tile_id * Int(bc_bytes)
        var src_addr = B_src_u8.unsafe_offset(src_off)
        var dst_addr = B_dst_u8.unsafe_offset(dst_off)

        # Phase 1: 2D-strided DMA from row-major B → Bc_raw_stage. Width
        # clamped to nc_curr_tile to avoid reading past N. The src row stride is
        # a raw N*2, which overflows the 16-bit UDMA stride field for N > 32768
        # (e.g. wide-N B); _hmx_dma_submit_2d_safe falls back to per-row 1D DMAs
        # there, matching the safe-DMA path the runtime croutonize uses.
        if is_hmx:
            var h = _hmx_dma_submit_2d_safe(
                thread_id,
                src_addr,
                Bc_raw_stage,
                UInt32(kc),  # height
                UInt32(nc_curr_tile * 2),  # width bytes (clamped)
                UInt32(N * 2),  # src stride
                UInt32(nc_curr_tile * 2),  # dst stride = packed nc_curr
            )
            _ = qshim_udma_wait(h)
        sync_threads(thread_id)

        # Phase 2: HVX shuffle with per-tile bc_wt (y_dim=nc_curr_tile).
        var bc_wt_tile = QAicHMXDims(
            n_dim=Int32(1),
            x_dim=Int32(kc),
            y_dim=Int32(nc_curr_tile),
            d_dim=Int32(0),
            elem_size=Int32(0),
        )
        # The library's converter split: AI200's DMA thread is not an HVX
        # shard, and its 8 HVX shards run on the first 4 threads.
        if thread_id < UInt32(NUM_CROUTON_HVX):
            comptime for rep in range(CONVERT_REPLICATION):
                _ = hmx_rm_matmul_rhs_to_crouton_16b(
                    Bc_crouton_stage,
                    Bc_raw_stage,
                    Pointer(to=bc_wt_tile).unsafe_bitcast[UInt8](),
                    Int32(Int(thread_id) + rep * NUM_CROUTON_HVX),
                )
        sync_threads(thread_id)

        # Phase 3: linear DMA crouton (kc × nc_curr_tile) → B_dst slot start.
        if is_hmx:
            var attrs = QShimUdmaDescCommonAttrs(order_and_reserved=0)
            var status: UInt32 = 0
            var h = qshim_linear_udma_submit(
                thread_id,
                to_aic_jit_ptr(Bc_crouton_stage),
                valid_bytes,
                to_aic_jit_ptr(dst_addr),
                Pointer(to=attrs),
                True,
                Pointer(to=status),
            )
            _ = qshim_udma_wait(h)
        sync_threads(thread_id)

        tile_id += num_cores


# =====================================================================
# pre_pack_crouton_b_transposed_npu_kernel: variant for N × K source
# layout (model weights, or partition_n's swap-AB kernel-B). Uses
# cm_to_crouton shuffle instead of rm_to_crouton.
# =====================================================================
def pre_pack_crouton_b_transposed_npu_kernel[
    in_type: DType
](
    B_src: Pointer[Scalar[in_type], MutUnsafeAnyOrigin],
    B_dst: Pointer[Scalar[in_type], MutUnsafeAnyOrigin],
    N_i: Int32,
    K_i: Int32,
    KC_i: Int32,
    NC_i: Int32,
    num_cores_i: Int32,
):
    # Inline scalar dims (see pre_pack_crouton_b_npu_kernel): no small `dims`
    # device buffer, which would be a QAIC completion-path hazard under async.
    var N = Int(N_i)
    var K = Int(K_i)
    var kc = Int(KC_i)
    var nc = Int(NC_i)
    var num_cores = Int(num_cores_i)
    var num_k = K // kc
    var num_n = ceildiv(N, nc)
    var total_tiles = num_k * num_n

    var nsp_id = Int(npu_core_idx())
    var thread_id = UInt32(npu_thread_idx())

    # The HMX thread issues the DMAs, so every phase ends in a barrier over
    # all threads: on AI200 the HMX and DMA threads differ, and the HVX+HMX
    # and HVX+DMA barriers each leave one launched thread out.
    var hmx_tid = UInt32(hmx_thread_id())
    var is_hmx = thread_id == hmx_tid

    var bc_bytes = UInt32(kc * nc * 2)

    var vtcm_base = qshim_get_base_vtcm_addr()
    var used: UInt32 = 0
    var Bc_raw_stage = vtcm_alloc_aligned(
        vtcm_base, used, bc_bytes, HMX_ALIGNMENT
    )
    var Bc_crouton_stage = vtcm_alloc_aligned(
        vtcm_base, used, bc_bytes, HMX_ALIGNMENT
    )

    var B_src_u8 = Pointer[UInt8, MutUnsafeAnyOrigin](
        unsafe_from_address=Int(B_src)
    )
    var B_dst_u8 = Pointer[UInt8, MutUnsafeAnyOrigin](
        unsafe_from_address=Int(B_dst)
    )

    comptime HMX_N_T: Int = 32
    var tile_id = nsp_id
    while tile_id < total_tiles:
        var p, j = divmod(tile_id, num_n)
        var jc = j * nc
        var nc_curr_real = nc
        if jc + nc > N:
            nc_curr_real = N - jc
        var nc_curr_padded = (ceildiv(nc_curr_real, HMX_N_T)) * HMX_N_T
        var valid_bytes = UInt32(kc * nc_curr_padded * 2)
        # Transposed (N×K) source: tile reads nc_curr_real rows ×
        # kc cols. Last n-tile pads to nc_curr_padded with zeros so the
        # crouton conversion's y_dim is a multiple of HMX_N.
        var src_off = (jc * K + p * kc) * 2
        var dst_off = tile_id * Int(bc_bytes)
        var src_addr = B_src_u8.unsafe_offset(src_off)
        var dst_addr = B_dst_u8.unsafe_offset(dst_off)

        # Phase 1a: DMA nc_curr_real real rows.
        if is_hmx:
            var h = _hmx_dma_submit_2d(
                thread_id,
                src_addr,
                Bc_raw_stage,
                UInt32(nc_curr_real),
                UInt32(kc * 2),
                UInt32(K * 2),
                UInt32(kc * 2),
            )
            _ = qshim_udma_wait(h)
        sync_threads(thread_id)

        # Phase 1b: zero-fill rows [nc_curr_real, nc_curr_padded).
        # Single HVX thread (0) handles it via scalar stores — simple
        # and correct; only runs for the partial last tile.
        if not is_hmx:
            if thread_id == UInt32(0) and nc_curr_padded > nc_curr_real:
                var pad_ptr = Bc_raw_stage.unsafe_bitcast[Float16]()
                for r in range(nc_curr_real, nc_curr_padded):
                    var row_base = r * kc
                    for c in range(kc):
                        pad_ptr.unsafe_offset(row_base + c)[] = Float16(0)
        sync_threads(thread_id)

        # Phase 2: HVX cm shuffle with per-tile bc_wt (y_dim padded).
        var bc_wt_tile = QAicHMXDims(
            n_dim=Int32(1),
            x_dim=Int32(kc),
            y_dim=Int32(nc_curr_padded),
            d_dim=Int32(0),
            elem_size=Int32(0),
        )
        # The library's converter split: AI200's DMA thread is not an HVX
        # shard, and its 8 HVX shards run on the first 4 threads.
        if thread_id < UInt32(NUM_CROUTON_HVX):
            comptime for rep in range(CONVERT_REPLICATION):
                _ = hmx_cm_matmul_rhs_to_crouton_16b(
                    Bc_crouton_stage,
                    Bc_raw_stage,
                    Pointer(to=bc_wt_tile).unsafe_bitcast[UInt8](),
                    Int32(Int(thread_id) + rep * NUM_CROUTON_HVX),
                )
        sync_threads(thread_id)

        # Phase 3: linear DMA crouton (kc × nc_curr_padded) → B_dst.
        if is_hmx:
            var attrs = QShimUdmaDescCommonAttrs(order_and_reserved=0)
            var status: UInt32 = 0
            var h = qshim_linear_udma_submit(
                thread_id,
                to_aic_jit_ptr(Bc_crouton_stage),
                valid_bytes,
                to_aic_jit_ptr(dst_addr),
                Pointer(to=attrs),
                True,
                Pointer(to=status),
            )
            _ = qshim_udma_wait(h)
        sync_threads(thread_id)

        tile_id += num_cores
