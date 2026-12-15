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

from qaic_max import NPUExecutionConfiguration

from qaic_std.qshim import (
    QShim2DUdmaDescAttrs,
    QShimUdmaDescCommonAttrs,
    qshim_2d_udma_submit,
    qshim_linear_udma_submit,
    qshim_udma_wait,
)

from qaic_max._qaic_target_info import default_qaic_gpu_info
from qaic_std.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_thread_idx,
    dma_thread_id,
    is_aic100,
    is_aic200,
    num_hvx_threads,
)

from .pipeline import sync_threads_all_nsps

from std.math import ceildiv
from std.memory import bitcast
from max.gpu.host import DeviceContext
from std.sys import inlined_assembly, size_of
from std.sys.intrinsics import llvm_intrinsic
from std.utils.numerics import FPUtils
from extensibility import InputTensor
from layout import Coord, TileTensor

comptime UINT16_MAX_U32: UInt32 = 65535

# `page_stride` sentinel meaning the paged KV pool is contiguous. Mirrors
# `PACKED_PAGE_STRIDE` in `max/python/max/nn/kv_cache/cache_params.py`, which
# is what `KVCacheInputSymbols.values_page_stride()` supplies whenever the
# pool carries no page padding.
comptime PACKED_PAGE_STRIDE: Int = -1


def require_packed_pages(
    page_stride: InputTensor[dtype=DType.int64, rank=1, ...],
    op: StaticString,
) raises:
    """Raises unless the paged KV pool this op was handed is contiguous.

    Every QAIC paged kernel addresses `kv_blocks` as a dense rank-6 pool and
    hands flat pointers to the NSPs, so a padded pool would be read at the
    wrong page offsets with no error of its own. The canonical GPU ops carry
    the distance instead, reading it host-side exactly like this
    (`generic_get_paged_cache`, `nn/kv_cache.mojo`), so the operand has to be
    accepted either way to keep the overlay's arity; this turns "QAIC only
    ever sees packed pages" from an accident into a checked precondition.
    """
    var stride = Int(page_stride.unsafe_ptr().unsafe_offset(0)[])
    if stride != PACKED_PAGE_STRIDE:
        raise Error(
            op,
            " on QAIC: paged KV pool must be contiguous (page_stride ",
            PACKED_PAGE_STRIDE,
            "), got ",
            stride,
            ". The QAIC paged kernels have no strided-page addressing.",
        )


def require_packed_pages(
    page_stride: TileTensor[DType.int64, address_space=.generic, ...],
    op: StaticString,
) raises:
    """Raises unless the paged KV pool this op was handed is contiguous.

    Reads the distance from a projected tile; see the overload above for why
    the QAIC paged kernels require packed pages.

    Args:
        page_stride: Page-to-page distance of the pool, in elements, `[1]`.
        op: The op name, for the error message.

    Raises:
        If the pool's page stride is not the packed stride.
    """
    var stride = Int(page_stride.load[width=1](Coord(0)))
    if stride != PACKED_PAGE_STRIDE:
        raise Error(
            op,
            " on QAIC: paged KV pool must be contiguous (page_stride ",
            PACKED_PAGE_STRIDE,
            "), got ",
            stride,
            ". The QAIC paged kernels have no strided-page addressing.",
        )


@inline(.always)
def pointer_tile(
    tile: TileTensor[address_space=.generic, ...],
) -> TileTensor[tile.dtype, tile.LayoutType, MutUnsafeAnyOrigin]:
    """Rebuilds `tile` as a mutable view over its pointer.

    The QAIC dispatchers take pointer-backed tiles, so a projected argument
    with another storage policy aborts here at run time.

    Args:
        tile: The projected tile to rebuild.

    Returns:
        A mutable, default-engine tile over `tile`'s data and layout.
    """
    return TileTensor[tile.dtype, tile.LayoutType, MutUnsafeAnyOrigin](
        ptr=tile.unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutUnsafeAnyOrigin](),
        layout=tile.layout,
    )


# TODO(MAXPLAT-497): This should not be defined via `sm_count`
comptime DRAGONFLY_NUM_CORES: Int = default_qaic_gpu_info().sm_count


@inline(.nodebug)
def _dragonfly_vtcm_bytes() -> Int:
    comptime if is_aic100():
        return 8 * 1024 * 1024
    elif is_aic200():
        return 16 * 1024 * 1024
    else:
        comptime assert False, (
            "DRAGONFLY_VTCM_BYTES: unrecognized target (expected aic100 or"
            " aic200)"
        )


comptime DRAGONFLY_VTCM_BYTES: Int = _dragonfly_vtcm_bytes()
"""The per-NSP VTCM budget the kernels may carve on this target, in bytes:
8 MiB on aic100, 16 MiB on aic200."""

comptime HVX_BESIDE_HMX: Int = (
    num_hvx_threads() - 1 if is_aic200() else num_hvx_threads()
)
"""HVX threads that may run while the HMX thread is active: every one on
aic100; on aic200 one fewer, as at most seven run beside an active HMX."""

# One 1024-bit HVX vector (128-byte mode) holds 64 fp16 lanes; the fp32
# accumulator for the half-precision MAC is a vector pair of the same lane
# count (64 fp32 across two 1024-bit registers).
comptime _HVX_FMAC_LANES: Int = 64
# 32-bit words per HVX vector, the granularity `extract_word`/`splat_word_hf`
# address. Spelled as a literal so it unifies with literal-width SIMD types.
comptime _HVX_WORDS: Int = 32


@inline(.always)
def read_cycle_counter() -> UInt64:
    """Reads the per-core cycle counter (PCYCLE) via @llvm.readcyclecounter.

    Hexagon lowers this to the GETPCYCLE pair load. Returns a monotonic
    cycle count from the calling thread's NSP. Use only for in-kernel
    profiling; the cost is a few cycles and the call itself has
    `has_side_effect=True` to keep it from being reordered.
    """
    return llvm_intrinsic[
        "llvm.readcyclecounter",
        UInt64,
        has_side_effect=True,
    ]()


@inline(.always)
def fmac_sf_hf[
    dtype: DType,
    width: Int,
](
    c: SIMD[.float32, width],
    a: SIMD[dtype, width],
    b: SIMD[dtype, width],
) -> SIMD[.float32, width]:
    """Returns `c + a*b` via the HVX `V6_vmpy_sf_hf_acc` instruction.

    A single fused fp16 x fp16 + fp32 -> fp32 multiply-accumulate. Plain
    `c + a.cast[f32]() * b.cast[f32]()` does not lower to this (the backend
    emits ~14 packets), so the intrinsic is called directly. Result lanes are
    in the instruction's native (interleaved) order — fine for an
    order-independent horizontal reduction.

    Parameters:
        dtype: Input element type; must be `float16`.
        width: SIMD lane count; must be 64 (the 128-byte HVX vector width).

    Args:
        c: `width` fp32 accumulator lanes (a vector pair).
        a: `width` fp16 lanes (one HVX vector).
        b: `width` fp16 lanes (one HVX vector).

    Returns:
        The `width`-wide fp32 result `c + a*b`.
    """
    comptime assert (
        dtype == .float16
    ), "fmac_sf_hf requires fp16 inputs (V6_vmpy_sf_hf_acc is `.hf`)"
    comptime assert (
        width == _HVX_FMAC_LANES
    ), "V6_vmpy_sf_hf_acc operates on 64 fp16 lanes (1024-bit HVX, 128B mode)"

    # Reinterpret as the i32 vector / pair the intrinsic is typed against
    # (same bitwidth, no value conversion): c -> v64i32, a/b -> v32i32.
    var acc_i = bitcast[.int32, width](c)
    var a_i = bitcast[.int32, width // 2](a)
    var b_i = bitcast[.int32, width // 2](b)

    var res_i = llvm_intrinsic[
        "llvm.hexagon.V6.vmpy.sf.hf.acc.128B",
        SIMD[.int32, width],
        has_side_effect=False,
    ](acc_i, a_i, b_i)

    return bitcast[.float32, width](res_i)


@inline(.always)
def splat_word_hf(word: Int32) -> SIMD[.float16, _HVX_FMAC_LANES]:
    """Returns one 32-bit word broadcast across all 16 lanes of an HVX vector.

    Read as fp16, that is a 2-element pattern repeated 32 times. `SIMD`'s own
    splat constructor does not lower to the broadcast instruction here (it
    builds the vector a lane at a time), so the instruction is named directly,
    the same way `fmac_sf_hf` names its multiply-accumulate.

    Args:
        word: The 32-bit pattern to broadcast.

    Returns:
        The broadcast vector, viewed as `_HVX_FMAC_LANES` fp16 lanes.
    """
    return bitcast[.float16, _HVX_FMAC_LANES](
        llvm_intrinsic[
            "llvm.hexagon.V6.lvsplatw.128B",
            SIMD[.int32, _HVX_WORDS],
            has_side_effect=False,
        ](word)
    )


@inline(.always)
def extract_word[idx: Int](v: SIMD[.int32, _HVX_WORDS]) -> Int32:
    """Returns word `idx` of an HVX vector, moved to a general register.

    Lets a kernel keep a run of scalars in a vector register and pull them out
    one at a time, instead of reloading each one from memory.

    Parameters:
        idx: Word position within the vector.

    Args:
        v: The source vector.

    Returns:
        The selected 32-bit word.
    """
    comptime assert (
        0 <= idx < _HVX_WORDS
    ), "extract_word index outside the vector"
    # The instruction selects by BYTE offset, not by word index.
    return llvm_intrinsic[
        "llvm.hexagon.V6.extractw.128B", Int32, has_side_effect=False
    ](v, Int32(idx * 4))


@inline(.always)
def wait(handle: UInt32) -> UInt32:
    return qshim_udma_wait(handle)


@inline(.always)
def global_barrier[num_cores: Int]():
    var thread_id = npu_thread_idx()
    _ = sync_threads_all_nsps(UInt32(thread_id))


struct DMAOps:
    @staticmethod
    @inline(.always)
    def _descriptor_order(
        requested_order: UInt32,
        is_last: Bool,
        has_multiple_submits: Bool,
    ) -> UInt32:
        """Return ordering attributes for one descriptor in a logical copy.

        Ordered copies put an ordering point on every descriptor so none can
        bypass DMA work submitted before the logical copy. Unordered split
        copies make only the final descriptor an ordering point, so its handle
        covers all earlier descriptors in that logical copy.
        """
        if (requested_order & UInt32(1)) != UInt32(0):
            return requested_order
        if is_last and has_multiple_submits:
            return requested_order | UInt32(1)
        return requested_order

    @staticmethod
    @inline(.always)
    def _fits_native_2d_descriptor(
        height: UInt32,
        width_bytes: UInt32,
        dst_stride_bytes: UInt32,
        src_stride_bytes: UInt32,
    ) -> Bool:
        """Return whether every packed native 2-D field fits in 16 bits."""
        return (
            height <= UINT16_MAX_U32
            and width_bytes <= UINT16_MAX_U32
            and dst_stride_bytes <= UINT16_MAX_U32
            and src_stride_bytes <= UINT16_MAX_U32
        )

    @staticmethod
    @inline(.always)
    def submit_linear(
        thread_id: UInt32,
        src: ImmPointer[UInt8, _],
        size: UInt32,
        dst: MutPointer[UInt8, _],
        requires_handle: Bool,
        order: UInt32,
    ) -> UInt32:
        var attrs = QShimUdmaDescCommonAttrs(order_and_reserved=order)
        var status: UInt32 = 0

        return qshim_linear_udma_submit(
            thread_id,
            src,
            size,
            dst,
            Pointer(to=attrs),
            requires_handle,
            Pointer(to=status),
        )

    @staticmethod
    @inline(.always)
    def submit_linear_copy(
        thread_id: UInt32,
        src: ImmPointer[UInt8, _],
        size_bytes: Int,
        dst: MutPointer[UInt8, _],
        order: UInt32,
    ) -> UInt32:
        """Submit a logical linear copy in descriptor-sized chunks."""
        # Whole vectors, so every descriptor of a split copy keeps the
        # copy's own alignment.
        var max_chunk = Int(UINT16_MAX_U32) // HVX_VECTOR_SIZE * HVX_VECTOR_SIZE
        var has_multiple_submits = size_bytes > max_chunk
        var bytes_done = 0
        var handle: UInt32 = 0

        while bytes_done < size_bytes:
            var chunk = min(max_chunk, size_bytes - bytes_done)
            var is_last = bytes_done + chunk >= size_bytes
            handle = Self.submit_linear(
                thread_id,
                src.unsafe_offset(bytes_done),
                UInt32(chunk),
                dst.unsafe_offset(bytes_done),
                is_last,
                Self._descriptor_order(order, is_last, has_multiple_submits),
            )
            bytes_done += chunk

        return handle

    @staticmethod
    def submit_2d(
        thread_id: UInt32,
        src: ImmPointer[UInt8, _],
        dst: MutPointer[UInt8, _],
        height: UInt32,
        width_bytes: UInt32,
        dst_stride_bytes: UInt32,
        src_stride_bytes: UInt32,
        requires_handle: Bool,
        order: UInt32,
    ) -> UInt32:
        var common_attrs = QShimUdmaDescCommonAttrs(order_and_reserved=order)
        var attrs = QShim2DUdmaDescAttrs(
            desc_type_reserved=0,
            height_width=height | (width_bytes << 16),
            dest_stride_src_stride=dst_stride_bytes | (src_stride_bytes << 16),
            reserved=0,
            common_attrs=Pointer(to=common_attrs),
        )
        var status: UInt32 = 0

        var handle = qshim_2d_udma_submit(
            thread_id,
            src,
            dst,
            Pointer(to=attrs),
            requires_handle,
            Pointer(to=status),
        )
        # qshim reads `common_attrs` through `attrs`, and the erased origin
        # hides that use: without this, its lifetime ends before the call and
        # its initializing store is dropped.
        _ = common_attrs
        return handle

    @staticmethod
    def submit_2d_tall(
        thread_id: UInt32,
        src: ImmPointer[UInt8, _],
        dst: MutPointer[UInt8, _],
        height: UInt32,
        width_bytes: UInt32,
        dst_stride_bytes: UInt32,
        src_stride_bytes: UInt32,
        requires_handle: Bool,
        order: UInt32,
        is_final_region: Bool = True,
        has_other_regions: Bool = False,
    ) -> UInt32:
        var row: UInt32 = 0
        var handle: UInt32 = 0
        var has_multiple_submits = has_other_regions or height > UINT16_MAX_U32

        while row < height:
            var rows_this_submit = height - row
            if rows_this_submit > UINT16_MAX_U32:
                rows_this_submit = UINT16_MAX_U32

            var is_last = is_final_region and (row + rows_this_submit >= height)
            var submit_order = Self._descriptor_order(
                order, is_last, has_multiple_submits
            )

            handle = Self.submit_2d(
                thread_id,
                src.unsafe_offset(Int(row * src_stride_bytes)),
                dst.unsafe_offset(Int(row * dst_stride_bytes)),
                rows_this_submit,
                width_bytes,
                dst_stride_bytes,
                src_stride_bytes,
                is_last and requires_handle,
                submit_order,
            )

            row = row + rows_this_submit

        return handle

    @staticmethod
    def submit_2d_linear_fallback(
        thread_id: UInt32,
        src: ImmPointer[UInt8, _],
        dst: MutPointer[UInt8, _],
        height: UInt32,
        width_bytes: UInt32,
        dst_stride_bytes: UInt32,
        src_stride_bytes: UInt32,
        requires_handle: Bool,
        order: UInt32,
        is_final_region: Bool = True,
        has_other_regions: Bool = False,
    ) -> UInt32:
        var handle: UInt32 = 0
        var has_multiple_submits = (
            has_other_regions
            or height > UInt32(1)
            or width_bytes > UINT16_MAX_U32
        )

        for row in range(Int(height)):
            var bytes_done: UInt32 = 0
            while bytes_done < width_bytes:
                var chunk = width_bytes - bytes_done
                if chunk > UINT16_MAX_U32:
                    chunk = UINT16_MAX_U32

                var is_last = (
                    is_final_region
                    and row == Int(height) - 1
                    and bytes_done + chunk >= width_bytes
                )

                var submit_order = Self._descriptor_order(
                    order, is_last, has_multiple_submits
                )

                handle = Self.submit_linear(
                    thread_id,
                    src.unsafe_offset(
                        row * Int(src_stride_bytes)
                    ).unsafe_offset(Int(bytes_done)),
                    chunk,
                    dst.unsafe_offset(
                        row * Int(dst_stride_bytes)
                    ).unsafe_offset(Int(bytes_done)),
                    is_last and requires_handle,
                    submit_order,
                )

                bytes_done = bytes_done + chunk

        return handle

    @staticmethod
    def submit_2d_region(
        thread_id: UInt32,
        src_ptr: ImmPointer[UInt8, _],
        dst_ptr: MutPointer[UInt8, _],
        height: UInt32,
        width: UInt32,
        dest_stride: UInt32,
        src_stride: UInt32,
        is_final_region: Bool,
        has_other_regions: Bool,
        order: UInt32,
    ) -> UInt32:
        """Submit one region belonging to a potentially larger logical copy."""
        if Self._fits_native_2d_descriptor(
            height, width, dest_stride, src_stride
        ):
            return DMAOps.submit_2d(
                thread_id,
                src_ptr,
                dst_ptr,
                height,
                width,
                dest_stride,
                src_stride,
                is_final_region,
                Self._descriptor_order(
                    order, is_final_region, has_other_regions
                ),
            )

        if (
            height > UINT16_MAX_U32
            and width <= UINT16_MAX_U32
            and src_stride <= UINT16_MAX_U32
            and dest_stride <= UINT16_MAX_U32
        ):
            return DMAOps.submit_2d_tall(
                thread_id,
                src_ptr,
                dst_ptr,
                height,
                width,
                dest_stride,
                src_stride,
                True,
                order,
                is_final_region,
                has_other_regions,
            )

        return DMAOps.submit_2d_linear_fallback(
            thread_id,
            src_ptr,
            dst_ptr,
            height,
            width,
            dest_stride,
            src_stride,
            True,
            order,
            is_final_region,
            has_other_regions,
        )

    @staticmethod
    def submit_2d(
        thread_id: UInt32,
        src_ptr: ImmPointer[UInt8, _],
        dst_ptr: MutPointer[UInt8, _],
        height: UInt32,
        width: UInt32,
        dest_stride: UInt32,
        src_stride: UInt32,
        order: UInt32,
    ) -> UInt32:
        """Submit a 2D DMA transfer, falling back to linear submits if needed.

        Uses one native descriptor when all packed fields fit in 16 bits.
        Splits a tall transfer into native 2-D descriptors when only its height
        exceeds that limit, and uses chunked linear descriptors otherwise.
        """
        return DMAOps.submit_2d_region(
            thread_id,
            src_ptr,
            dst_ptr,
            height,
            width,
            dest_stride,
            src_stride,
            True,
            False,
            order,
        )

    @staticmethod
    @inline(.always)
    def wait(handle: UInt32) -> UInt32:
        return qshim_udma_wait(handle)


@fieldwise_init
struct DoubleBufferState(TrivialRegisterPassable):
    comptime Ping = 0
    comptime Pong = 1

    var prev: Int
    var curr: Int
    var next: Int

    def __init__(out self):
        self.prev = 1
        self.curr = 0
        self.next = 1

    @inline(.always)
    def toggle(mut self):
        self.prev = self.curr
        self.curr = self.next
        self.next = self.prev


# Only the DMA thread issues transfers (matches concat / layer_norm / elemwise).
comptime _DMA_THREAD: UInt32 = UInt32(dma_thread_id())


def memcopy_kernel[
    dtype: DType, num_cores: Int
](
    src: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    dst: type_of(src),
    size: Int,
):
    # Shard the copy across the grid's cores: core `c` copies the contiguous
    # element range [c*chunk, (c+1)*chunk). For num_cores==1 this collapses to
    # copying the whole buffer on core 0.
    #
    # Each core's slice moves through its DMA engine rather than a scalar
    # `unsafe_memcpy`. Scalar DDR-to-DDR copying is far enough below the
    # streaming ceiling to dominate any caller that copies more than a few
    # KB.
    var thread_id = UInt32(npu_thread_idx())
    if thread_id != _DMA_THREAD:
        return
    var core = Int(npu_core_idx())
    var chunk = ceildiv(size, num_cores)
    var start = core * chunk
    if start >= size:
        return
    comptime esize = size_of[dtype]()
    var span_bytes = UInt32(min(chunk, size - start) * esize)
    # A height-1 logical 2-D transfer becomes one native descriptor when it
    # fits, or chunked linear descriptors when its width exceeds 16 bits. The
    # dispatcher makes the final chunk an ordering point, so one wait covers
    # the whole slice.
    var handle = DMAOps.submit_2d(
        thread_id,
        src.unsafe_bitcast[UInt8]().unsafe_offset(start * esize),
        dst.unsafe_bitcast[UInt8]().unsafe_offset(start * esize),
        1,
        span_bytes,
        span_bytes,
        span_bytes,
        0,
    )
    _ = DMAOps.wait(handle)


def memcopy[
    dtype: DType, //, num_cores: Int = DRAGONFLY_NUM_CORES
](
    src: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    dst: type_of(src),
    size: Int,
    ctx: DeviceContext,
) raises:
    comptime func = memcopy_kernel[dtype, num_cores]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        src,
        dst,
        size,
    )


comptime _ELF_MAGIC: UInt32 = 0x464C457F
comptime _PT_LOAD: UInt32 = 1
comptime _PF_X: UInt32 = 1
comptime _MAX_IMAGE_PAGES: Int = 256


@inline(.always)
def _load_u32(address: Int) -> UInt32:
    return Pointer[UInt32, MutUnsafeAnyOrigin](unsafe_from_address=address)[]


comptime _L2FETCH_BOX_LINES: Int = 255
"""Lines of one `l2fetch` box (the height field is 8 bits)."""


@inline(.always)
def _code_base_and_size() -> Tuple[Int, Int]:
    """The kernel image's base address and code segment size, found from the
    program counter by walking down to the ELF header the loader maps at the
    image's base; `(0, 0)` when it is not found."""
    var pc = Int(
        inlined_assembly[
            "$0=c9", UInt32, constraints="=r", has_side_effect=True
        ]()
    )
    var base = pc & ~4095
    var pages = 0
    while _load_u32(base) != _ELF_MAGIC:
        base -= 4096
        pages += 1
        if pages == _MAX_IMAGE_PAGES:
            return (0, 0)
    # The code segment is the executable `PT_LOAD` program header (`e_phoff`
    # at 28, `e_phentsize` and `e_phnum` at 42 and 44; `p_type`, `p_vaddr`,
    # `p_memsz` and `p_flags` at 0, 8, 20 and 24 within it). It is not always
    # the first: LLD puts a `PT_PHDR` header before it.
    var phoff = Int(_load_u32(base + 28))
    var entsize = Int(_load_u32(base + 40) >> 16)
    var count = Int(_load_u32(base + 44) & 0xFFFF)
    for i in range(count):
        var ph = base + phoff + i * entsize
        if _load_u32(ph) == _PT_LOAD and (_load_u32(ph + 24) & _PF_X) != 0:
            return (base + Int(_load_u32(ph + 8)), Int(_load_u32(ph + 20)))
    return (0, 0)


@inline(.always)
def _prefetch_code_box(index: Int):
    """Starts box `index` (`_L2FETCH_BOX_LINES` 128-byte lines) of the
    kernel's program image into the core's L2; boxes past the image's end are
    skipped. An `l2fetch` box in flight is replaced by the next one the same
    thread issues, so a box goes out per thread."""
    var base_size = _code_base_and_size()
    var start = base_size[0] + index * _L2FETCH_BOX_LINES * 128
    var lines = (base_size[1] + 127) // 128 - index * _L2FETCH_BOX_LINES
    if base_size[0] == 0 or lines <= 0:
        return
    llvm_intrinsic["llvm.hexagon.Y4.l2fetch", NoneType, has_side_effect=True](
        Pointer[UInt8, MutUnsafeAnyOrigin](unsafe_from_address=start),
        UInt32((128 << 16) | (128 << 8) | min(lines, _L2FETCH_BOX_LINES)),
    )


@inline(.always)
def monotone_key[
    dtype: DType, width: Int
](x: SIMD[dtype, width]) -> SIMD[DType.uint32, width]:
    """Maps float `x` to uint32 keys in the order of the floats.

    A float flips all its bits when negative and its sign bit otherwise.
    `-0.0` takes the key of `+0.0`, as the two compare equal,
    and a NaN takes key 0, below `-inf`, so it never wins.
    """
    # A float keys on its own bits,
    # since a device vector cast from fp16 to fp32 can come out one ulp high.
    var bits = x.to_bits()
    comptime Bits = type_of(bits)
    comptime sign_bit = Bits(FPUtils[dtype].sign_mask())
    comptime zero = Bits(0)
    var b = bits.eq(sign_bit).select(zero, bits)
    var key = b.ge(sign_bit).select(~b, b | sign_bit)
    var magnitude = b & Bits(FPUtils[dtype].exponent_mantissa_mask())
    var is_nan = magnitude.gt(Bits(FPUtils[dtype].exponent_mask()))
    return is_nan.select(zero, key).cast[DType.uint32]()
