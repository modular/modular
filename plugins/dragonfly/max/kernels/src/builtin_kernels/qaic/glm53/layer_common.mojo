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
"""Pieces the GLM-5.3-Flash whole-layer decode composites share.

Target: AI100 (aic100); compiles for AI200 (aic200), whose run stays gated
off until a device passes. Cores and HVX threads come from the target.

A layer composite runs the stage bodies of one decoder layer in one launch,
a `global_barrier` between two stages where a later one reads what an earlier
one wrote on another core. Each stage is its own `@inline(.never)` function
(an inlined body bloats the frame and moves HVX allocations out of their role
guards, either of which hangs the kernel; `fused_attn_mxfp6.mojo`). The two
all-reduces of a layer run as phases on core 0's HVX threads
(`qshmem_allreduce_put_body`), in place on the sublayer's partial sum, and
the launch goes through `_enqueue_layer_kernel`, which carries the qshmem
regions.
"""

from std.math import align_up, ceildiv
from std.sys import size_of
from std.utils import StaticTuple

from max.gpu.host import DeviceContext

from qaic_max.host.qaic import QAicJitScalarArg

from qaic_max.qshmem_device import (
    QSHMEM_CMP_GE,
    QSHMEM_SIGNAL_SET,
    qshmem_my_pe,
    qshmem_n_pes,
)
from qaic_max.sync import sync_hvx_threads_across_nsps, sync_threads
from qaic_max.target import (
    is_aic200,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
    NPU_NUM_THREADS,
)
from qaic_max.vtcm import VTCMAllocator

from ..ffn_mega_moe.ffn_activation import ffn_clamped_silu, get_ffn_activation
from ..ffn_mega_moe.gemma4_moe_layer import _enqueue_layer_kernel
from ..matmul.device_adapter import (
    matmul_hmx_batched_body,
    matmul_scratch_sizes,
    matmul_hmx_body,
    matmul_hmx_geometry,
)
from ..matmul.epilogue import matmul_no_epilogue
from ..matmul.matmul_multi import matmul_hmx_single_pipe_stage
from ..qshmem_allreduce import (
    HVX_LANES,
    _AR2_DATA_BUF_BYTES,
    _AR2_RAW_OFFSET,
    _AR_HEADER_NPES_WORD,
    _AR_HEADER_PE_WORD,
    _AR_LAYER_AR2_SEQ_WORD,
    _AR_NUM_COMPUTE_THREADS,
    _LAYER_AR2_SIGNAL_DONE_BASE,
    _LAYER_AR2_SIGNAL_READY2_BASE,
    _LAYER_AR2_SIGNAL_READY_BASE,
    _QSHMEM_AR_MAX_RANKS,
    _ar2_part_count,
    _ar_worker_span,
    _qshmem_signal_retry,
    _qshmem_uint_get_retry,
    _qshmem_wait_until_retry,
    qshmem_allreduce_put_body,
)
from ..elemwise import elemwise_kernel
from ..gemv import gemv_batched_kernel, gemv_kernel
from ..gemv_mxfp8 import gemv_mxfp8_batched_kernel, gemv_mxfp8_kernel
from ..rms_norm import residual_add_rms_norm_kernel, rms_norm_impl
from ..utils import _prefetch_code_box, global_barrier
from qaic_max.dma import DMAOps
from .layer_trace import glm53_stamp

comptime F16Ptr = Pointer[Float16, MutUnsafeAnyOrigin]
comptime F32Ptr = Pointer[Float32, MutUnsafeAnyOrigin]
comptime I32Ptr = Pointer[Int32, MutUnsafeAnyOrigin]
comptime U32Ptr = Pointer[UInt32, MutUnsafeAnyOrigin]
comptime U8Ptr = Pointer[UInt8, MutUnsafeAnyOrigin]

comptime MAX_LAUNCH_ARGS: Int = 128
"""Arguments one launch descriptor list holds."""


# `layer_ptr` table entry: the pointer argument is mapped by its own
# descriptor.
comptime LAYER_PTR_DIRECT: UInt32 = 0xFFFFFFFF


@always_inline
def layer_ptr[
    T: AnyType, n: Int
](raw: StaticTuple[Int, n], fix: U32Ptr, i: Int) -> Pointer[
    T, MutUnsafeAnyOrigin
]:
    """Pointer argument `i` of a `packed` `enqueue_layer` launch: its own
    address, or its leader's mapped address plus its byte offset from it."""
    var lead = fix.unsafe_offset(2 * i)[]
    var addr = raw[i]
    if lead != LAYER_PTR_DIRECT:
        addr = raw[Int(lead)] + Int(fix.unsafe_offset(2 * i + 1)[])
    return Pointer[T, MutUnsafeAnyOrigin](unsafe_from_address=addr)


comptime SCRATCH_ALIGN: Int = 128
"""Alignment of every scratch region, the DMA's."""

comptime PREFILL_ROWS: Int = 1024
"""Rows the prefill arena is sized in: a launch of more than one token takes
an arena of `align_up(tokens, PREFILL_ROWS)` rows, so every prefill launch of
a step (and of the next layers) asks for the same size and the driver's
buffer pool hands the same DDR back."""

comptime ALLREDUCE_CHUNK_BYTES: Int = 128 * 1024
"""Largest payload one `qshmem_allreduce_put_body` call takes: half a
contribution slot."""


struct Scratch:
    """Byte offsets of the regions of one op's DDR scratch arena, laid out in
    the order `take` is called. The host sizes the buffer with `bytes`, and
    the kernel finds each region at the same offsets by calling `take` in the
    same order."""

    var bytes: Int

    def __init__(out self):
        self.bytes = 0

    def take(mut self, count: Int, element_bytes: Int) -> Int:
        """Reserves `count` elements and returns the region's byte offset."""
        var at = self.bytes
        self.bytes += align_up(count * element_bytes, SCRATCH_ALIGN)
        return at


@always_inline
def region[T: AnyType](base: U8Ptr, at: Int) -> Pointer[T, MutUnsafeAnyOrigin]:
    """The scratch region at byte offset `at`, typed."""
    return base.unsafe_offset(at).unsafe_bitcast[T]()


@inline(.always)
def hvx_global_barrier[num_cores: Int]():
    """`global_barrier` over the HVX threads only: the DMA thread is not a
    participant (it is streaming weights, `glm53_resident_stream`)."""
    sync_hvx_threads_across_nsps(UInt32(npu_thread_idx()), num_cores)


@inline(.always)
def core_barrier():
    """Orders this core's threads between two stages that do not need the
    other cores: a stage's threads may still be reading the VTCM the next
    stage's first thread re-stages, as the GEMV's shared activation vector
    is. A launch boundary does this between the separate ops."""
    sync_threads(UInt32(npu_thread_idx()))


@inline(.always)
def prefetch_code_first():
    """Starts the first box of the kernel's program image into the core's L2,
    from thread 0 at the start of a launch: the first stages' code, which
    would otherwise be fetched from DDR a line at a time.

    A decode launch runs each stage's code once, and a first run costs much
    more than a warm one: instruction fetches miss to DDR a line at a time,
    and the stages' unrolled bodies are several KiB each. The rest of the image
    follows from `prefetch_code_rest` once the first stage has used its DDR
    bandwidth, so the fetch does not slow that stage's own DMA."""
    if npu_thread_idx() == 0:
        _prefetch_code_box(0)


@inline(.always)
def prefetch_code_rest():
    """Starts the rest of the program image, one box of 32 KiB per thread
    (thread `t` takes box `t`, thread 0 the box past the last thread's: five
    boxes on aic100, ten on aic200), from the first stage boundary of a
    launch."""
    var tid = Int(npu_thread_idx())
    if tid == 0:
        _prefetch_code_box(NPU_NUM_THREADS)
    else:
        _prefetch_code_box(tid)


comptime GEMV_GROUP_ROWS: Int = 8
"""Rows one batched GEMV applies a weight read to; more rows read the weights
again per group of this many."""

comptime GEMV_MXFP8_GROUP_ROWS: Int = 7 if is_aic200() else GEMV_GROUP_ROWS
"""`GEMV_GROUP_ROWS` for the MXFP8 grid. On aic200 the 8-row
`gemv_mxfp8_batched_kernel` writes nan to its third row, so groups stop at
7 rows there."""


@always_inline
def gemv_rows[
    num_cores: Int
](C: F16Ptr, A: F16Ptr, B: F16Ptr, K: Int, N: Int, rows: Int):
    """`C[rows, N] = A[rows, K] @ B[N, K].T` for fp16 `B`: groups of up to
    `GEMV_GROUP_ROWS` rows read the weights once each through
    `gemv_batched_kernel`, whose every output is the one-row `gemv_kernel`'s
    fp32 dot product in the same order. The core's threads meet between
    groups: the next group re-stages the shared activation rows."""
    var r0 = 0
    while r0 < rows:
        if r0 > 0:
            core_barrier()
        var m = min(GEMV_GROUP_ROWS, rows - r0)
        var c = C.unsafe_offset(r0 * N)
        var a = A.unsafe_offset(r0 * K)
        if m == 1:
            gemv_kernel[num_cores](c, a, B, K, N)
        comptime for M in range(2, GEMV_GROUP_ROWS + 1):
            if m == M:
                gemv_batched_kernel[num_cores, M](c, a, B, K, N)
        r0 += m


@always_inline
def gemv_mxfp8_rows[
    num_cores: Int
](C: F16Ptr, A: F16Ptr, B: U8Ptr, K: Int, N: Int, rows: Int):
    """`gemv_rows` for an MXFP8 grid: `gemv_mxfp8_kernel` or groups of
    `gemv_mxfp8_batched_kernel`, every row bit-identical to the one-row
    kernel's."""
    var r0 = 0
    while r0 < rows:
        if r0 > 0:
            core_barrier()
        var m = min(GEMV_MXFP8_GROUP_ROWS, rows - r0)
        var c = C.unsafe_offset(r0 * N)
        var a = A.unsafe_offset(r0 * K)
        if m == 1:
            gemv_mxfp8_kernel[num_cores](c, a, B, K, N)
        comptime for M in range(2, GEMV_MXFP8_GROUP_ROWS + 1):
            if m == M:
                gemv_mxfp8_batched_kernel[num_cores, M](c, a, B, K, N)
        r0 += m


@inline(.always)
def prefetch_code_more(round: Int):
    """Starts one more box per thread, past those `prefetch_code_first` and
    `prefetch_code_rest` cover: box `NPU_NUM_THREADS + 1 + round *
    NPU_NUM_THREADS + tid`; boxes past the image's end are skipped."""
    _prefetch_code_box(
        NPU_NUM_THREADS + 1 + round * NPU_NUM_THREADS + Int(npu_thread_idx())
    )


@inline(.never)
def rms_norm_stage[
    num_cores: Int, multiply_before_cast: Bool, eps: Float32
](input: F16Ptr, output: F16Ptr, gamma: F16Ptr, rows: Int, length: Int):
    """`rms_norm_impl` as a stage, with no weight offset."""
    rms_norm_impl[num_cores, multiply_before_cast=multiply_before_cast](
        input, output, gamma, rows, length, eps, Float16(0)
    )


@inline(.never)
def residual_rms_norm_stage[
    num_cores: Int, multiply_before_cast: Bool, eps: Float32
](
    normed: F16Ptr,
    residual_out: F16Ptr,
    x: F16Ptr,
    residual: F16Ptr,
    gamma: F16Ptr,
    rows: Int,
    length: Int,
):
    """`residual_out = x + residual` (fp16), then `normed =
    rms_norm(residual_out) * gamma`: a plain residual stream's add and the
    next sublayer's input norm, `residual_add_rms_norm_kernel` as a stage."""
    residual_add_rms_norm_kernel[
        num_cores, multiply_before_cast=multiply_before_cast
    ](
        normed,
        residual_out,
        x,
        residual,
        gamma,
        rows,
        length,
        eps,
        Float16(0),
    )


@inline(.never)
def residual_add_stage[
    num_cores: Int
](dst: F16Ptr, x: F16Ptr, residual: F16Ptr, count: Int):
    """`dst = x + residual` over `count` fp16 values: a plain residual
    stream's last add, the binary `elemwise_kernel` as a stage."""
    elemwise_kernel[
        dtype=DType.float16, SIMD[DType.float16, _].__add__, num_cores
    ](dst, x, residual, count)


@inline(.never)
def swiglu_stage[
    num_cores: Int, limit: Float32, swiglu_clamp: Bool = True
](result: F16Ptr, gate: F16Ptr, up: F16Ptr, length: Int):
    """`out = clamped_swiglu(gate, up)` over a decode layer's dense
    feed-forward intermediate vector, the activation
    `glm53_moe_decode_kernel` applies, on core 0's first HVX thread: the vector is a few KiB, which a transfer
    in, 24 vector ops and a transfer out cover without a cross-core split.
    The kernel never loads or stores DDR directly. With `swiglu_clamp`
    False the SwiGLU clamps nothing (`ffn_clamped_silu` at `limit` 0)."""
    comptime act = get_ffn_activation[
        "silu", Float32(0.0), limit
    ] if swiglu_clamp else ffn_clamped_silu[Float32(0.0), _]
    comptime lanes = 64
    if Int(npu_core_idx()) != 0 or Int(npu_thread_idx()) != 0:
        return
    var vtcm = VTCMAllocator()
    var g_v = vtcm.alloc(length * 2).unsafe_bitcast[Float16]()
    var u_v = vtcm.alloc(length * 2).unsafe_bitcast[Float16]()
    var h_g = DMAOps.submit_linear_copy(
        UInt32(0),
        gate.unsafe_bitcast[UInt8](),
        length * 2,
        g_v.unsafe_bitcast[UInt8](),
        0,
    )
    var h_u = DMAOps.submit_linear_copy(
        UInt32(0),
        up.unsafe_bitcast[UInt8](),
        length * 2,
        u_v.unsafe_bitcast[UInt8](),
        0,
    )
    _ = DMAOps.wait(h_g)
    _ = DMAOps.wait(h_u)
    for i in range(0, length, lanes):
        g_v.unsafe_store[width=lanes](
            i,
            act[lanes](
                g_v.unsafe_load[width=lanes](i),
                u_v.unsafe_load[width=lanes](i),
                SIMD[.float16, lanes](1.0),
            ),
        )
    _ = DMAOps.wait(
        DMAOps.submit_linear(
            UInt32(0),
            g_v.unsafe_bitcast[UInt8](),
            UInt32(length * 2),
            result.unsafe_bitcast[UInt8](),
            True,
            0,
        )
    )


@inline(.always)
def allreduce_phase[
    num_cores: Int, stamp_base: Int = -1
](
    partial: F16Ptr,
    nbytes: Int,
    n_ranks: Int,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """Sums `partial` over the ranks, in place, on core 0's HVX threads.

    The barrier before it orders every core's stores of the partial sum
    before the reduce reads them; the one after orders the result before the
    stage that reads it. With one rank the phase is empty and the regions are
    never read.

    A build with `GLM53_LAYER_STAMP` stamps the end of the first barrier, of
    the collective and of the second barrier as `stamp_base + 0, 1, 2`, unless
    `stamp_base` is negative.
    """
    if n_ranks > 1:
        global_barrier[num_cores]()
        comptime if stamp_base >= 0:
            glm53_stamp(stamp_base)
        if (
            Int(npu_core_idx()) == 0
            and Int(npu_thread_idx()) < _AR_NUM_COMPUTE_THREADS
        ):
            # A prefill payload is many slots long: the collective runs once
            # per slot-sized piece, in place.
            for off in range(0, nbytes, ALLREDUCE_CHUNK_BYTES):
                var piece = partial.unsafe_offset(off // 2)
                qshmem_allreduce_put_body[.float16](
                    piece,
                    piece,
                    data,
                    tcm,
                    signals,
                    UInt32(min(ALLREDUCE_CHUNK_BYTES, nbytes - off)),
                )
        comptime if stamp_base >= 0:
            glm53_stamp(stamp_base + 1)
        global_barrier[num_cores]()
        comptime if stamp_base >= 0:
            glm53_stamp(stamp_base + 2)


@inline(.always)
def allreduce_begin[
    num_cores: Int, stamp_base: Int = -1, entry_round: Bool = False
](
    partial: F16Ptr,
    nbytes: Int,
    n_ranks: Int,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """`allreduce_phase` up to its second barrier (`allreduce_end`): the
    other cores are free meanwhile, for work that does not read `partial`.
    `entry_round` is `qshmem_allreduce_put_body`'s."""
    if n_ranks > 1:
        global_barrier[num_cores]()
        comptime if stamp_base >= 0:
            glm53_stamp(stamp_base)
        if (
            Int(npu_core_idx()) == 0
            and Int(npu_thread_idx()) < _AR_NUM_COMPUTE_THREADS
        ):
            for off in range(0, nbytes, ALLREDUCE_CHUNK_BYTES):
                var piece = partial.unsafe_offset(off // 2)
                qshmem_allreduce_put_body[.float16, entry_round](
                    piece,
                    piece,
                    data,
                    tcm,
                    signals,
                    UInt32(min(ALLREDUCE_CHUNK_BYTES, nbytes - off)),
                )
        comptime if stamp_base >= 0:
            glm53_stamp(stamp_base + 1)


@inline(.always)
def allreduce_end[num_cores: Int, stamp_base: Int = -1](n_ranks: Int):
    """The second barrier of `allreduce_phase`, after `allreduce_begin`."""
    if n_ranks > 1:
        global_barrier[num_cores]()
        comptime if stamp_base >= 0:
            glm53_stamp(stamp_base + 2)


comptime _PREFILL_AR_PIECE_ELEMS: Int = (
    (
        (
            Int(_AR2_DATA_BUF_BYTES - _AR2_RAW_OFFSET) // 2
            - _QSHMEM_AR_MAX_RANKS * HVX_LANES
        )
        * _QSHMEM_AR_MAX_RANKS
        // (2 * _QSHMEM_AR_MAX_RANKS - 1)
    )
    // (_QSHMEM_AR_MAX_RANKS * HVX_LANES)
    * (_QSHMEM_AR_MAX_RANKS * HVX_LANES)
)
"""Largest piece one round of `prefill_allreduce_phase` reduces: the 2-stage
DATA buffer holds the piece's staged copy and a landing slot per peer for
this rank's partition, `(2n - 1) / n` pieces at `n` ranks."""


@always_inline
def _prefill_ar_copy(src: F16Ptr, dst: F16Ptr, count: Int) -> UInt32:
    """Submits a DMA of `count` contiguous elements as one 2D descriptor of
    rows as wide as divides it, not a run of linear ones of 64 KiB at most:
    the lead's descriptor submits are on the collective's critical path."""
    var nbytes = count * 2
    var width = HVX_LANES * 2 * 256
    while width > HVX_LANES * 2 and (
        nbytes % width != 0 or nbytes // width > 0xFFFF
    ):
        width //= 2
    if nbytes % width != 0 or nbytes // width > 0xFFFF:
        return DMAOps.submit_linear_copy(
            UInt32(0),
            src.unsafe_bitcast[UInt8](),
            nbytes,
            dst.unsafe_bitcast[UInt8](),
            0,
        )
    return DMAOps.submit_2d_unsafe(
        UInt32(0),
        src.unsafe_bitcast[UInt8](),
        dst.unsafe_bitcast[UInt8](),
        UInt32(nbytes // width),
        UInt32(width),
        UInt32(width),
        UInt32(width),
        True,
        0,
    )


@always_inline
def _prefill_ar_landing(
    landings: F16Ptr, p: Int, pe: Int, n_pes: Int, part: Int
) -> F16Ptr:
    """Landing slot of peer `p`'s share of this rank's partition: the peers
    in order after `pe`, so the `n - 1` slots leave no gap."""
    var j = p - pe - 1
    if j < 0:
        j += n_pes
    return landings.unsafe_offset(j * part)


@always_inline
def _prefill_ar_publish(
    k: Int,
    handle: UInt32,
    pending: Bool,
    signals: U32Ptr,
    pe: Int,
    seq: UInt32,
):
    """Tells peer `k` that its partition of this rank's piece is staged."""
    if pending:
        _ = DMAOps.wait(handle)
    _qshmem_signal_retry(
        signals.unsafe_offset(
            _LAYER_AR2_SIGNAL_READY_BASE + pe
        ).as_unsafe_any_origin(),
        seq,
        QSHMEM_SIGNAL_SET,
        Int32(k),
    )


@inline(.never)
def _prefill_ar_scatter(
    src: F16Ptr,
    raw: F16Ptr,
    landings: F16Ptr,
    signals: U32Ptr,
    seq: UInt32,
    pe: Int,
    n_pes: Int,
    nelems: Int,
    part: Int,
):
    """Reduce-scatter transport, on the lead: stages partition `k` of this
    rank's piece into the DATA buffer for peer `k`, and pulls partition `pe`
    of every peer's piece into a landing slot. The order and the drip-fed
    publishing are `qshmem_allreduce_2stage_kernel`'s: rank `pe` serves peer
    `pe + 1` first and pulls from peer `pe - 1` first, so no rank waits on a
    peer that waits on it."""
    var handles = Array[UInt32, _QSHMEM_AR_MAX_RANKS](fill=0)
    var pending = Array[Bool, _QSHMEM_AR_MAX_RANKS](fill=False)
    for j in range(1, n_pes):
        var k = (pe + j) % n_pes
        var count = _ar2_part_count(k, nelems, part)
        if count == 0:
            continue
        handles[k] = _prefill_ar_copy(
            src.unsafe_offset(k * part), raw.unsafe_offset(k * part), count
        )
        pending[k] = True

    var published = 0
    for _ in range(2):
        if published < n_pes - 1:
            published += 1
            var k = (pe + published) % n_pes
            _prefill_ar_publish(k, handles[k], pending[k], signals, pe, seq)

    var words = UInt32((_ar2_part_count(pe, nelems, part) * 2 + 3) // 4)
    for j in range(1, n_pes):
        var p = (pe - j + n_pes) % n_pes
        _qshmem_wait_until_retry(
            signals.unsafe_offset(
                _LAYER_AR2_SIGNAL_READY_BASE + p
            ).as_unsafe_any_origin(),
            QSHMEM_CMP_GE,
            seq,
        )
        if words > 0:
            _qshmem_uint_get_retry(
                _prefill_ar_landing(landings, p, pe, n_pes, part)
                .unsafe_bitcast[UInt32]()
                .as_unsafe_any_origin(),
                raw.unsafe_offset(pe * part)
                .unsafe_bitcast[UInt32]()
                .as_unsafe_any_origin(),
                words,
                Int32(p),
            )
        if published < n_pes - 1:
            published += 1
            var k = (pe + published) % n_pes
            _prefill_ar_publish(k, handles[k], pending[k], signals, pe, seq)


@inline(.never)
def _prefill_ar_reduce(
    src: F16Ptr,
    raw: F16Ptr,
    landings: F16Ptr,
    pe: Int,
    n_pes: Int,
    nelems: Int,
    part: Int,
    worker: Int,
    n_workers: Int,
):
    """Sums this worker's slice of partition `pe` over the ranks into the
    partial sum, in place, and into the DATA buffer for the peers to pull.

    The order and precision are `_ar_reduce_slots`', so the sum is bit for bit
    the mesh's (`qshmem_allreduce_put_body`): an fp32 accumulator seeded with
    rank 0's element, ranks 1 to `n - 1` added in rank order, one rounding to
    fp16 on the store."""
    var start, count = _ar_worker_span(
        _ar2_part_count(pe, nelems, part), worker, n_workers
    )
    if count == 0:
        return
    var own = src.unsafe_offset(pe * part + start)
    var red = raw.unsafe_offset(pe * part + start)

    @always_inline
    @__allow_legacy_any_origin_fields
    def contribution(p: Int) {imm} -> F16Ptr:
        if p == pe:
            return own
        return _prefill_ar_landing(landings, p, pe, n_pes, part).unsafe_offset(
            start
        )

    var vec_elems = (count // HVX_LANES) * HVX_LANES
    for i in range(0, vec_elems, HVX_LANES):
        var acc = contribution(0).unsafe_load[HVX_LANES](i).cast[.float32]()
        for p in range(1, n_pes):
            acc += contribution(p).unsafe_load[HVX_LANES](i).cast[.float32]()
        var sum = acc.cast[.float16]()
        own.unsafe_store[HVX_LANES](i, sum)
        red.unsafe_store[HVX_LANES](i, sum)
    for i in range(vec_elems, count):
        var acc = contribution(0).unsafe_offset(i)[].cast[.float32]()
        for p in range(1, n_pes):
            acc += contribution(p).unsafe_offset(i)[].cast[.float32]()
        var sum = acc.cast[.float16]()
        own.unsafe_offset(i)[] = sum
        red.unsafe_offset(i)[] = sum


@inline(.never)
def _prefill_ar_gather(
    output: F16Ptr,
    raw: F16Ptr,
    signals: U32Ptr,
    seq: UInt32,
    pe: Int,
    n_pes: Int,
    nelems: Int,
    part: Int,
):
    """All-gather transport, on the lead: pulls every peer's reduced
    partition into the DATA buffer over the staged one that peer has read,
    copies it out to the partial sum, and ends with a DONE round. A rank
    sends DONE after its last access to its DATA buffer, so a peer that has
    every DONE may reuse it (the next piece, or a later collective on the same
    buffer)."""
    for p in range(n_pes):
        if p == pe:
            continue
        _qshmem_signal_retry(
            signals.unsafe_offset(
                _LAYER_AR2_SIGNAL_READY2_BASE + pe
            ).as_unsafe_any_origin(),
            seq,
            QSHMEM_SIGNAL_SET,
            Int32(p),
        )
    var handles = Array[UInt32, _QSHMEM_AR_MAX_RANKS](fill=0)
    var pending = Array[Bool, _QSHMEM_AR_MAX_RANKS](fill=False)
    for j in range(1, n_pes):
        var p = (pe - j + n_pes) % n_pes
        _qshmem_wait_until_retry(
            signals.unsafe_offset(
                _LAYER_AR2_SIGNAL_READY2_BASE + p
            ).as_unsafe_any_origin(),
            QSHMEM_CMP_GE,
            seq,
        )
        var count = _ar2_part_count(p, nelems, part)
        if count == 0:
            continue
        var slot = raw.unsafe_offset(p * part)
        _qshmem_uint_get_retry(
            slot.unsafe_bitcast[UInt32]().as_unsafe_any_origin(),
            slot.unsafe_bitcast[UInt32]().as_unsafe_any_origin(),
            UInt32((count * 2 + 3) // 4),
            Int32(p),
        )
        handles[p] = _prefill_ar_copy(
            slot, output.unsafe_offset(p * part), count
        )
        pending[p] = True
    for p in range(n_pes):
        if pending[p]:
            _ = DMAOps.wait(handles[p])
    for p in range(n_pes):
        if p == pe:
            continue
        _qshmem_signal_retry(
            signals.unsafe_offset(
                _LAYER_AR2_SIGNAL_DONE_BASE + pe
            ).as_unsafe_any_origin(),
            seq,
            QSHMEM_SIGNAL_SET,
            Int32(p),
        )
    for p in range(n_pes):
        if p == pe:
            continue
        _qshmem_wait_until_retry(
            signals.unsafe_offset(
                _LAYER_AR2_SIGNAL_DONE_BASE + p
            ).as_unsafe_any_origin(),
            QSHMEM_CMP_GE,
            seq,
        )


@inline(.always)
def prefill_allreduce_phase[
    num_cores: Int, stamp_base: Int = -1
](
    partial: F16Ptr,
    nbytes: Int,
    n_ranks: Int,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """`allreduce_phase` for a prefill payload: the same sum, bit for bit,
    as a reduce-scatter and an all-gather over every core.

    The mesh puts the whole payload to each of the `n - 1` peers from one
    core; this moves `2 (n - 1) / n` of it per rank and spreads the reduce
    over the HVX threads of every core, the algorithm of
    `qshmem_allreduce_2stage_kernel`, inside the launch and in that
    collective's DATA buffer, which the prefill launch carries in place of the
    1-stage one (`enqueue_layer`'s `two_stage_data`). Core 0's thread 0 runs
    the transport, as only NSP0 may call qshmem. The payload goes in pieces of
    up to `_PREFILL_AR_PIECE_ELEMS`, one round each. The sequence counter and
    the signals are this collective's own, so it interleaves with the other
    collectives on the same buffers.

    Stamps as `allreduce_phase` does; `tcm` is not used.
    """
    if n_ranks > 1:
        var thread_id = Int(npu_thread_idx())
        var core_id = Int(npu_core_idx())
        var is_lead = core_id == 0 and thread_id == 0
        var header = data.unsafe_bitcast[UInt32]()
        # `qshmem_my_pe` answers only on NSP0: the lead publishes it before
        # the barrier, as `qshmem_allreduce_2stage_kernel` does.
        if is_lead:
            header.unsafe_offset(_AR_HEADER_PE_WORD)[] = UInt32(qshmem_my_pe())
            header.unsafe_offset(_AR_HEADER_NPES_WORD)[] = UInt32(
                qshmem_n_pes()
            )
        global_barrier[num_cores]()
        comptime if stamp_base >= 0:
            glm53_stamp(stamp_base)
        var pe = Int(header.unsafe_offset(_AR_HEADER_PE_WORD)[])
        var n_pes = Int(header.unsafe_offset(_AR_HEADER_NPES_WORD)[])
        var nelems = nbytes // 2
        var piece = align_up(
            ceildiv(nelems, ceildiv(nelems, _PREFILL_AR_PIECE_ELEMS)),
            HVX_LANES,
        )
        var raw = data.unsafe_offset(Int(_AR2_RAW_OFFSET)).unsafe_bitcast[
            Float16
        ]()
        var landings = raw.unsafe_offset(_PREFILL_AR_PIECE_ELEMS)
        var is_worker = thread_id < _AR_NUM_COMPUTE_THREADS
        var worker = core_id * _AR_NUM_COMPUTE_THREADS + thread_id
        var n_workers = Int(npu_num_cores()) * _AR_NUM_COMPUTE_THREADS
        var seq: UInt32 = 0
        if is_lead:
            seq = header.unsafe_offset(_AR_LAYER_AR2_SEQ_WORD)[]
        var done = 0
        while done < nelems:
            var count = min(piece, nelems - done)
            var part = align_up(ceildiv(count, n_pes), HVX_LANES)
            var src = partial.unsafe_offset(done)
            if is_lead:
                seq += 1
                header.unsafe_offset(_AR_LAYER_AR2_SEQ_WORD)[] = seq
                _prefill_ar_scatter(
                    src, raw, landings, signals, seq, pe, n_pes, count, part
                )
            global_barrier[num_cores]()
            if is_worker:
                _prefill_ar_reduce(
                    src,
                    raw,
                    landings,
                    pe,
                    n_pes,
                    count,
                    part,
                    worker,
                    n_workers,
                )
            global_barrier[num_cores]()
            if is_lead:
                _prefill_ar_gather(
                    src, raw, signals, seq, pe, n_pes, count, part
                )
            done += count
        comptime if stamp_base >= 0:
            glm53_stamp(stamp_base + 1)
        global_barrier[num_cores]()
        comptime if stamp_base >= 0:
            glm53_stamp(stamp_base + 2)


@inline(.never)
def gemm_fp16_stage[
    num_cores: Int
](c: F16Ptr, a: F16Ptr, w: F16Ptr, b_scratch: U8Ptr, M: Int, K: Int, N: Int,):
    """`c[M, N] = a[M, K] @ w[N, K]^T` on the HMX tile backend over every
    core: what `mo.matmul` does for a prefill-sized fp16 projection. A raw `w`
    that prepacks goes through `b_scratch` (see `max_b_scratch_bytes`), so two
    calls need a global barrier between them."""
    matmul_hmx_batched_body[.float16, num_cores, True](
        c.unsafe_bitcast[UInt8](),
        a.unsafe_bitcast[UInt8](),
        w.unsafe_bitcast[UInt8](),
        1,
        M,
        K,
        N,
        0,
        0,
        0,
        b_scratch,
    )


@inline(.never)
def gemm_mxfp8_stage[
    num_cores: Int, pipelined: Bool = False
](c: F16Ptr, a: F16Ptr, w: U8Ptr, M: Int, K: Int, N: Int):
    """`c[M, N] = a[M, K] @ w^T` for an MXFP8 grid `w` (`matmul.mxfp8`'s
    operand) on the HMX tile backend over every core."""
    comptime if pipelined:
        if K % 32 == 0:
            matmul_hmx_single_pipe_stage[num_cores](
                c.unsafe_bitcast[UInt8](),
                a.unsafe_bitcast[UInt8](),
                w,
                M,
                K,
                N,
            )
            return
    var g = matmul_hmx_geometry[.float16, True](
        M, K, N, min(num_cores, Int(npu_num_cores()))
    )
    matmul_hmx_body[.float16, num_cores, True, b_mxfp8=True](
        c.unsafe_bitcast[UInt8](),
        a.unsafe_bitcast[UInt8](),
        w,
        Int32(M),
        Int32(K),
        Int32(N),
        g.M_pad,
        g.K_pad,
        g.N_pad,
        g.MC,
        g.KC,
        g.NC,
        matmul_no_epilogue,
    )


def max_b_scratch_bytes(rows: Int, K: Int, N: Int) -> Int:
    """Bytes of the shared B grid `gemm_fp16_stage` may croutonize into for a
    `K x N` weight at any row count up to `rows`, which the tile shape (and
    with it the prepack decision) depends on; 1 when no row count prepacks.
    The sizing is the host launcher's (`matmul_scratch_sizes`)."""
    var most = 1
    for m in range(32, rows + 1, 32):
        most = max(most, matmul_scratch_sizes[.float16](m, K, N, 1)[1] * 2)
    return most


def enqueue_layer[
    declared_arg_types: TypeList[Trait=AnyType, ...],
    //,
    kernel: def(*args: *declared_arg_types) thin -> None,
    num_ptrs: Int,
    num_ints: Int,
    packed: Bool = False,
](
    ctx: DeviceContext,
    ptrs: StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], num_ptrs],
    ints: StaticTuple[Int, num_ints],
    rank: UInt32,
    n_ranks: UInt32,
    two_stage_data: Bool = False,
) raises:
    """Launches a layer kernel of `num_ptrs` pointer arguments then `num_ints`
    `Int` arguments, then the three qshmem regions. A prefill launch passes
    `two_stage_data`, for `prefill_allreduce_phase`.

    With `packed` the kernel takes one more argument after the ints, a
    `U32Ptr` rebase table read through `layer_ptr`: pointers that share a
    backing buffer are mapped by ONE descriptor spanning them (their leader's)
    and the rest are placeholders the kernel rebases off the leader, so a
    launch maps a few contiguous regions instead of one per tensor."""
    comptime nfix = 1 if packed else 0
    comptime nargs = num_ptrs + num_ints + nfix + 3
    comptime assert (
        nargs <= MAX_LAUNCH_ARGS
    ), "glm53 layer composite: too many launch arguments"
    var ptr_h = List(length=num_ptrs, fill=ptrs[0])
    for i in range(1, num_ptrs):
        ptr_h[i] = ptrs[i]
    var ints_h = List(
        length=num_ints, fill_with=lambda (i: Int) {imm ints} -> Int: ints[i]
    )
    var scalars = List(length=nargs, fill=QAicJitScalarArg(0, 0))
    for i in range(num_ints):
        scalars[num_ptrs + i] = QAicJitScalarArg(
            UInt64(Int(ints_h.unsafe_ptr().unsafe_offset(i))),
            UInt32(size_of[Int]()),
        )
    var fix = List(length=2 * num_ptrs, fill=LAYER_PTR_DIRECT)
    comptime if packed:
        scalars[num_ptrs + num_ints] = QAicJitScalarArg(
            UInt64(Int(fix.unsafe_ptr())), UInt32(8 * num_ptrs)
        )
    _enqueue_layer_kernel[kernel](
        ctx,
        ptr_h.unsafe_ptr(),
        num_ptrs,
        scalars,
        nargs,
        rank,
        n_ranks,
        two_stage_data,
        fix_addr=Int(fix.unsafe_ptr()) if packed else 0,
    )
    # The launch reads these lists only through their addresses; keep them
    # alive past the launch.
    _ = ints_h^
    _ = fix^
