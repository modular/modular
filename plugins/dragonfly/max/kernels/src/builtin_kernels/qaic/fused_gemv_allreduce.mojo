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
"""A row-parallel projection and its allreduce as one kernel launch.

Tensor-parallel decode ends every attention block and every FFN the same way:
a row-parallel projection (`o_proj`, `down_proj`) leaves a partial sum on each
rank and an allreduce adds them. This runs both in one dispatch, which is the
reason a device-side collective exists: QCCL is a host-called library entry
point and cannot be placed inside a kernel; a qshmem collective is device code
and can.

One call, on `num_cores` NSPs:

1. every core computes its slice of `C = A @ W^T` (`gemv_kernel`, with the
   gate/up activation folded in for the FFN)
2. `global_barrier`, so every core's partial is visible
3. NSP0 alone runs `qshmem_allreduce_1stage_kernel` in place on `C`
4. `global_barrier`, so the reduced result is visible to whatever follows

In place on `C` is safe: the collective stages `C` into its symmetric slot
behind `sync_hvx_threads` before the reduce writes back.
"""

from std.math import ceildiv
from std.memory import alloc
from std.sys import size_of

from qaic_max import NPUExecutionConfiguration
from qaic_max.host.qaic import (
    qaic_launch,
    QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    QAIC_DEV_BUF_RESIDENT_KEEP,
    QAicBufferDescriptor,
    QAicJitScalarArg,
    qaic_get_jit_buffer,
)

from qaic_std.target import (
    is_hvx,
    npu_core_idx,
    npu_thread_idx,
)
from qaic_max.target import NPU_ALL_THREADS

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable
from layout import TileTensor

from max.gpu.host import DeviceContext

from ._device import DRAGONFLY
from .fused_batch_mxfp6 import (
    batch_crouton_pack,
    batch_crouton_unpack,
    batch_crouton_matmul,
    batch_crouton_gelu,
    batch_rm_allreduce,
)
from .tile.batch_crouton import BATCH_CROUTON_ROWS
from .gemv import gemv_kernel
from .gemv_mxfp6 import gemv_mxfp6_kernel
from .gemv_mxfp6 import (
    MXFP6_GEMV_WIN_CHUNKS,
    gemv_mxfp6_gelu_gate_up,
    gemv_mxfp6_vtcm_bytes,
)
from .elemwise import gelu_gate_up_prod
from .matmul import matmul
from .matmul.matmul_smem_alloc import GENERIC_VTCM_SLACK, GENERIC_VTCM_TOTAL
from .matmul.adapter import (
    dispatch_gemv_mxfp6_batched_gelu_gate_up,
    gemv_mxfp6_batch_band_applies,
)
from .mxfp6 import (
    MXFP6_BLOCK_SIZE,
    MXFP6_NUM_BYTES_PER_CHUNK,
    MXFP6_NUM_ELEMENTS_PER_CHUNK,
)
from .qshmem_allreduce import (
    qshmem_allreduce_2stage_kernel,
    HVX_THREAD_MASK,
    QSHMEM_ALLREDUCE_MAX_ELEMS,
    QSHMEM_ALLREDUCE_2STAGE_MAX_ELEMS,
    _AR_NUM_COMPUTE_THREADS,
    _AR_DATA_BUF_BYTES,
    _AR_TCM_BUF_BYTES,
    _AR2_DATA_BUF_BYTES,
    _ar_desc,
    _ar_require_ranks,
    _ar_sync_header_nbytes,
    _qshmem_allreduce_state_for_rank,
    qshmem_allreduce_1stage_kernel,
)
from .utils import DRAGONFLY_NUM_CORES, global_barrier
from .rms_norm import (
    rms_norm_fused_residual_scale_norm,
    rms_norm_fused_residual_scale_norm_kernel,
)


@inline(.never)
def gemv_allreduce_kernel[
    dtype: DType,
    //,
    num_cores: Int,
    gelu_scale: Float64,
    fold_gelu: Bool = True,
    w_mxfp6: Bool = False,
    unroll: Int = 8,
](
    C: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    A: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    W: Pointer[UInt8, MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
    data: MutPointer[UInt8, MutUnsafeAnyOrigin],
    tcm: MutPointer[UInt8, MutUnsafeAnyOrigin],
    signals: MutPointer[UInt32, MutUnsafeAnyOrigin],
):
    """Projects `A @ W^T` into `C`, then allreduces `C` across every rank.

    `W` is bytes: `[N, K]` `dtype` elements, or the MXFP6 fixed grid when
    `w_mxfp6`.
    """
    comptime if w_mxfp6:
        comptime assert (
            dtype == .float16
        ), "the MXFP6 gemv requires fp16 activations"
        gemv_mxfp6_kernel[
            num_cores=num_cores,
            win_chunks=MXFP6_GEMV_WIN_CHUNKS,
            fold_gelu_gate_up=fold_gelu,
            gelu_scale=gelu_scale,
        ](C.unsafe_bitcast[Float16](), A.unsafe_bitcast[Float16](), W, K, N)
    else:
        gemv_kernel[
            dtype=dtype,
            num_cores=num_cores,
            unroll=unroll,
            fold_gelu_gate_up=fold_gelu,
            gelu_scale=gelu_scale,
        ](C, A, W.unsafe_bitcast[Scalar[dtype]](), K, N)

    global_barrier[num_cores]()

    # The gemv needs every thread including the HMX/DMA one, so the dispatch
    # mask is NPU_ALL_THREADS; the collective's `sync_hvx_threads` requires
    # exactly the HVX threads, and the DMA thread must not call it.
    if (
        Int(npu_core_idx()) == 0
        and Int(npu_thread_idx()) < _AR_NUM_COMPUTE_THREADS
    ):
        qshmem_allreduce_1stage_kernel[dtype](
            C.as_unsafe_any_origin(),
            C.as_unsafe_any_origin(),
            data,
            tcm,
            signals,
        )

    global_barrier[num_cores]()


def gemv_allreduce_rank[
    dtype: DType,
    //,
    gelu_scale: Float64,
    fold_gelu: Bool = True,
    w_mxfp6: Bool = False,
    num_cores: Int = DRAGONFLY_NUM_CORES,
](
    out_ptr: MutPointer[NoneType, MutAnyOrigin],
    a_ptr: MutPointer[NoneType, MutAnyOrigin],
    w_ptr: MutPointer[NoneType, MutAnyOrigin],
    k: Int,
    n: Int,
    w_bytes: Int,
    rank: UInt32,
    n_ranks: UInt32,
    ctx: DeviceContext,
) raises:
    """Enqueues one rank's fused projection and allreduce.

    `a_ptr` is `[1, 2*k]` concatenated gate|up when `fold_gelu`, otherwise
    `[1, k]`; `w_ptr` is `w_bytes` of weight -- `[n, k]` transposed elements,
    or the MXFP6 fixed grid when `w_mxfp6`; `out_ptr` is `[1, n]` and doubles
    as the collective's in-place buffer. The first call per process creates the
    shared qshmem state with a cross-rank rendezvous, so the ranks' callers
    must be on separate threads for that call.

    Raises:
        If `n_ranks` exceeds the rank cap, or a dispatch fails.
    """
    _ar_require_ranks["gemv_allreduce_rank"](Int(n_ranks))

    comptime kernel = gemv_allreduce_kernel[
        dtype=dtype,
        num_cores=num_cores,
        gelu_scale=gelu_scale,
        fold_gelu=fold_gelu,
        w_mxfp6=w_mxfp6,
    ]
    var index = Int(rank)
    var set = _qshmem_allreduce_state_for_rank(ctx, rank, n_ranks)
    var data_buf = set[].data_bufs[index]
    var tcm_buf = set[].tcm_bufs[index]
    var signal_buf = set[].signal_bufs[index]

    comptime elem_bytes = size_of[dtype]()
    var payload_bytes = UInt32(n * elem_bytes)
    _ar_sync_header_nbytes(
        ctx,
        data_buf,
        Pointer(to=set[].header_nbytes[index]),
        payload_bytes,
        already_drained=False,
        site="gemv_ar_size",
        rank=index,
        drains=Pointer(to=set[].drains[index]),
    )

    var ob = qaic_get_jit_buffer(ctx, out_ptr)
    var ab = qaic_get_jit_buffer(ctx, a_ptr)
    var wb = qaic_get_jit_buffer(ctx, w_ptr)
    var a_elems = 2 * k if fold_gelu else k

    # K and N ride as inline scalars in kernel-argument order: the recorder
    # bakes their bytes into the command buffer, and their descriptor slots
    # are placeholders it never reads.
    comptime _NARGS = 8
    comptime _K_ARG = 3
    comptime _N_ARG = 4
    var kn: List[Int] = [k, n]
    var scalars = List(length=_NARGS, fill=QAicJitScalarArg(0, 0))
    scalars[_K_ARG] = QAicJitScalarArg(
        UInt64(Int(kn.unsafe_ptr())), UInt32(size_of[Int]())
    )
    scalars[_N_ARG] = QAicJitScalarArg(
        UInt64(Int(kn.unsafe_ptr().unsafe_offset(1))), UInt32(size_of[Int]())
    )

    # One full descriptor set per core: recordCommandBuffers builds a command
    # buffer per core and reads a set for each, and fails with "buffer is
    # null" given only one.
    var descs = List(
        length=_NARGS * num_cores,
        fill=_ar_desc(
            data_buf, UInt64(0), UInt64(0), QAIC_DEV_BUF_RESIDENT_CMD_BUF
        ),
    )
    for c in range(num_cores):
        var b = c * _NARGS
        descs[b + 0] = _ar_desc(
            ob[0],
            ob[1],
            UInt64(n * elem_bytes),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
        descs[b + 1] = _ar_desc(
            ab[0],
            ab[1],
            UInt64(a_elems * elem_bytes),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
        descs[b + 2] = _ar_desc(
            wb[0],
            wb[1],
            UInt64(w_bytes),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
        descs[b + _K_ARG] = _ar_desc(
            data_buf, UInt64(0), UInt64(0), QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
        descs[b + _N_ARG] = _ar_desc(
            data_buf, UInt64(0), UInt64(0), QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
        descs[b + 5] = _ar_desc(
            data_buf,
            UInt64(0),
            _AR_DATA_BUF_BYTES,
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
        descs[b + 6] = _ar_desc(
            tcm_buf,
            UInt64(0),
            _AR_TCM_BUF_BYTES,
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
        descs[b + 7] = _ar_desc(
            signal_buf, UInt64(0), UInt64(4096), QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
    qaic_launch[kernel](
        ctx,
        descs.unsafe_ptr(),
        _NARGS,
        num_cores,
        UInt32(NPU_ALL_THREADS),
        scalar_args=scalars,
    )
    # The launch reads this list only through its address; keep it alive past
    # the launch.
    _ = kn^


def _allreduce_1stage_rank[
    dtype: DType
](
    in_ptr: MutPointer[NoneType, MutAnyOrigin],
    out_ptr: MutPointer[NoneType, MutAnyOrigin],
    nelems: Int,
    rank: UInt32,
    n_ranks: UInt32,
    ctx: DeviceContext,
) raises:
    """Runs the unfused 1-stage collective for one rank, chunked to slot size.

    The prefill path: its `M * N` payload is millions of elements against slots
    sized for `QSHMEM_ALLREDUCE_MAX_ELEMS`. Every rank derives the same chunk
    boundaries from the same `nelems`, so the per-chunk rendezvous stays in
    lockstep with no agreement traffic. `out_ptr` may alias `in_ptr`.
    """
    comptime elem_bytes = size_of[dtype]()
    comptime kernel = qshmem_allreduce_1stage_kernel[dtype]
    var set = _qshmem_allreduce_state_for_rank(ctx, rank, n_ranks)
    var index = Int(rank)
    var data_buf = set[].data_bufs[index]
    var tcm_buf = set[].tcm_bufs[index]
    var signal_buf = set[].signal_bufs[index]

    var done = 0
    while done < nelems:
        var this_chunk = nelems - done
        if this_chunk > QSHMEM_ALLREDUCE_MAX_ELEMS:
            this_chunk = QSHMEM_ALLREDUCE_MAX_ELEMS
        var byte_off = UInt64(done * elem_bytes)
        var chunk_bytes = UInt64(this_chunk * elem_bytes)

        _ar_sync_header_nbytes(
            ctx,
            data_buf,
            Pointer(to=set[].header_nbytes[index]),
            UInt32(chunk_bytes),
            already_drained=False,
            site="gemv_ar_size",
            rank=index,
            drains=Pointer(to=set[].drains[index]),
        )

        var ib = qaic_get_jit_buffer(ctx, in_ptr)
        var ob = qaic_get_jit_buffer(ctx, out_ptr)
        var descs: List[QAicBufferDescriptor] = [
            _ar_desc(
                ib[0],
                ib[1] + byte_off,
                chunk_bytes,
                QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            ),
            _ar_desc(
                ob[0],
                ob[1] + byte_off,
                chunk_bytes,
                QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            ),
            _ar_desc(
                data_buf,
                UInt64(0),
                _AR_DATA_BUF_BYTES,
                QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            ),
            _ar_desc(
                tcm_buf,
                UInt64(0),
                _AR_TCM_BUF_BYTES,
                QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            ),
            _ar_desc(
                signal_buf,
                UInt64(0),
                UInt64(4096),
                QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            ),
        ]
        qaic_launch[kernel](ctx, descs.unsafe_ptr(), 5, 1, HVX_THREAD_MASK)
        done += this_chunk


def _allreduce_2stage_rank[
    dtype: DType
](
    in_ptr: MutPointer[NoneType, MutAnyOrigin],
    out_ptr: MutPointer[NoneType, MutAnyOrigin],
    nelems: Int,
    rank: UInt32,
    n_ranks: UInt32,
    ctx: DeviceContext,
) raises:
    """Runs the unfused 2-stage collective for one rank, chunked to slot size.

    `qshmem_allreduce_2stage`'s per-rank form, for payloads past the 1-stage
    slot, where chaining 1-stage chunks costs an order of magnitude more
    serial rendezvous rounds (the 2-stage slot is 16x the 1-stage one and the
    reduce spreads across every core instead of NSP0). Chunks split evenly
    rather than slot-filling for the same header-rewrite reason as the array
    form, and every rank derives the same boundaries from the same `nelems`,
    so the per-chunk rendezvous stays in lockstep. `out_ptr` may alias
    `in_ptr`.
    """
    comptime elem_bytes = size_of[dtype]()
    var set = _qshmem_allreduce_state_for_rank(ctx, rank, n_ranks)
    var index = Int(rank)
    var data_buf = set[].data2_bufs[index]
    var signal_buf = set[].signal_bufs[index]

    var chunk_elems = nelems
    if nelems > QSHMEM_ALLREDUCE_2STAGE_MAX_ELEMS:
        var min_chunks = ceildiv(nelems, QSHMEM_ALLREDUCE_2STAGE_MAX_ELEMS)
        chunk_elems = QSHMEM_ALLREDUCE_2STAGE_MAX_ELEMS
        for n in range(min_chunks, 2 * min_chunks + 1):
            if nelems % n == 0:
                chunk_elems = nelems // n
                break

    var ib = qaic_get_jit_buffer(ctx, in_ptr)
    var ob = qaic_get_jit_buffer(ctx, out_ptr)

    var done = 0
    while done < nelems:
        var this_chunk = nelems - done
        if this_chunk > chunk_elems:
            this_chunk = chunk_elems
        var byte_off = UInt64(done * elem_bytes)
        var chunk_bytes = UInt64(this_chunk * elem_bytes)

        _ar_sync_header_nbytes(
            ctx,
            data_buf,
            Pointer(to=set[].header2_nbytes[index]),
            UInt32(chunk_bytes),
            already_drained=False,
            site="gemv_ar_size",
            rank=index,
            drains=Pointer(to=set[].drains[index]),
        )

        # Core-major per-core descriptors, as the array form builds them: the
        # reduce spreads across every core, transport stays on NSP0.
        comptime n_cores = DRAGONFLY_NUM_CORES
        var descs = List(
            length=4 * n_cores,
            fill=_ar_desc(
                signal_buf,
                UInt64(0),
                UInt64(4096),
                QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            ),
        )
        for c in range(n_cores):
            descs[c * 4] = _ar_desc(
                ib[0],
                ib[1] + byte_off,
                chunk_bytes,
                QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            )
            descs[c * 4 + 1] = _ar_desc(
                ob[0],
                ob[1] + byte_off,
                chunk_bytes,
                QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            )
            descs[c * 4 + 2] = _ar_desc(
                data_buf,
                UInt64(0),
                _AR2_DATA_BUF_BYTES,
                QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            )
        qaic_launch[qshmem_allreduce_2stage_kernel[dtype]](
            ctx, descs.unsafe_ptr(), 4, n_cores, HVX_THREAD_MASK
        )
        done += this_chunk


# Per-device, unlike the generated multi-device `mo.distributed.allreduce.sum`:
# `ops.custom` takes one device, so each rank's graph carries its own instance,
# told its rank by a parameter, and the ranks rendezvous on device through the
# collective's signal words. No signal-buffer input for the same reason -- the
# ordering that matters is on device, and the collective's entry barrier
# already absorbs ranks being dispatched at different times.
def _execute[
    dtype: DType,
    w_dtype: DType,
    //,
    fold_gelu: Bool,
    gelu_scale: Float64,
    w_mxfp6: Bool = False,
](
    output: TileTensor[mut=True, dtype, address_space=.generic, ...],
    a: TileTensor[dtype, address_space=.generic, ...],
    w: TileTensor[w_dtype, address_space=.generic, ...],
    rank_id: Int,
    num_ranks: Int,
    ctx: DeviceContext,
) raises:
    """Shared body of the ops: decode (M == 1) takes the fused launch, prefill
    runs the unfused projection followed by the chunked collective."""
    comptime assert output.rank == 2
    comptime assert a.rank == 2
    comptime assert w.rank == 2
    var m = Int(a.dim[0]())
    var n = Int(output.dim[1]())
    var a_cols = Int(a.dim[1]())
    var k = a_cols // 2 if fold_gelu else a_cols
    if k % 64 != 0:
        raise Error("K must be a multiple of 64 (HVX vector width)")

    var w_bytes: Int
    comptime if w_mxfp6:
        # The fixed grid has no `[N, K]` view, so check its total byte count
        # against the tile/chunk grid, as `matmul.mxfp6` does.
        w_bytes = Int(w.dim[0]()) * Int(w.dim[1]()) * size_of[Scalar[w_dtype]]()
        var expected = (
            ceildiv(n, MXFP6_BLOCK_SIZE)
            * ceildiv(k, MXFP6_NUM_ELEMENTS_PER_CHUNK // MXFP6_BLOCK_SIZE)
            * MXFP6_NUM_BYTES_PER_CHUNK
        )
        if w_bytes != expected:
            raise Error(
                (
                    "MXFP6 weight must be ceildiv(N, 32) * ceildiv(K, 128) *"
                    " 3200 bytes, got "
                ),
                w_bytes,
                ", expected ",
                expected,
            )
    else:
        if Int(w.dim[0]()) != n or Int(w.dim[1]()) != k:
            raise Error("weight must be [N, K] = [", n, ", ", k, "]")
        w_bytes = n * k * size_of[Scalar[dtype]]()

    var out_p = (
        output.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType]()
    )
    var a_p = (
        a.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType]()
    )
    var w_p = (
        w.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType]()
    )

    if m == 1:
        gemv_allreduce_rank[
            dtype=dtype,
            gelu_scale=gelu_scale,
            fold_gelu=fold_gelu,
            w_mxfp6=w_mxfp6,
        ](
            out_p,
            a_p,
            w_p,
            k,
            n,
            w_bytes,
            UInt32(rank_id),
            UInt32(num_ranks),
            ctx,
        )
        return

    # M > 1 does NOT fuse the collective (only M == 1 takes the single-launch
    # path above); it runs the unfused projection followed by the chunked
    # collective. The projection must match what the unfused `matmul.mxfp6`
    # picks so spec decode is not regressed: its few-row band (2 <= M <= max)
    # goes to the batched folded GEMV, not the prefill matmul.
    comptime if fold_gelu:
        var did_batch_gemv = False
        comptime if w_mxfp6:
            if gemv_mxfp6_batch_band_applies[fold_gelu_gate_up=True](m, k, n):
                dispatch_gemv_mxfp6_batched_gelu_gate_up[
                    num_cores=DRAGONFLY_NUM_CORES, gelu_scale=gelu_scale
                ](
                    output.as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True]()
                    .unsafe_bitcast[Scalar[.float16]](),
                    a.as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True]()
                    .unsafe_bitcast[Scalar[.float16]](),
                    w.as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True]()
                    .unsafe_bitcast[Scalar[.uint8]](),
                    m,
                    k,
                    n,
                    ctx,
                )
                did_batch_gemv = True
        if not did_batch_gemv:
            var prod = ctx.enqueue_create_buffer[dtype](m * k)
            gelu_gate_up_prod[
                num_cores=DRAGONFLY_NUM_CORES, gelu_scale=gelu_scale
            ](
                prod.unsafe_ptr().as_unsafe_any_origin(),
                a.as_unsafe_any_origin().unsafe_ptr().unsafe_mut_cast[True](),
                m,
                k,
                ctx,
            )
            matmul[
                num_cores=DRAGONFLY_NUM_CORES,
                tile_mode=1,
                b_transposed=True,
                b_mxfp6=w_mxfp6,
            ](
                output.as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                prod.unsafe_ptr().as_unsafe_any_origin(),
                w.as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_bitcast[Scalar[dtype]](),
                Int32(m),
                Int32(k),
                Int32(n),
                ctx,
            )
            _ = prod^
    else:
        matmul[
            num_cores=DRAGONFLY_NUM_CORES,
            tile_mode=1,
            b_transposed=True,
            b_mxfp6=w_mxfp6,
        ](
            output.as_unsafe_any_origin().unsafe_ptr().unsafe_mut_cast[True](),
            a.as_unsafe_any_origin().unsafe_ptr().unsafe_mut_cast[True](),
            w.as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[Scalar[dtype]](),
            Int32(m),
            Int32(k),
            Int32(n),
            ctx,
        )
    # Route by payload like `mo.distributed.allreduce.sum` does: past the
    # 1-stage slot a chained 1-stage costs ~10 serial rendezvous rounds per
    # call at prefill shapes where one 2-stage collective does.
    if m * n <= QSHMEM_ALLREDUCE_MAX_ELEMS:
        _allreduce_1stage_rank[dtype](
            out_p, out_p, m * n, UInt32(rank_id), UInt32(num_ranks), ctx
        )
    else:
        _allreduce_2stage_rank[dtype](
            out_p, out_p, m * n, UInt32(rank_id), UInt32(num_ranks), ctx
        )


@extensibility.register("matmul.gelu_gate_up_down_gemv_allreduce", DRAGONFLY)
struct GeluGateUpDownGemvAllreduce:
    @staticmethod
    def execute[
        rank_id: Int,
        num_ranks: Int,
        loss_scale_recip: Int = 256,
    ](
        output: Some[Output & Tensor],
        gate_up: Some[Input & Tensor],
        w_down: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        """Down-projects `[M, 2*K]` gate|up activations with the gelu folded in
        and allreduces the `[M, N]` result, one launch for this rank."""
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(gate_up), TileTensorable)
        comptime assert conforms_to(type_of(w_down), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(gate_up).rank == 2
        comptime assert type_of(gate_up).dtype == dtype
        comptime assert type_of(w_down).rank == 2
        comptime assert type_of(w_down).dtype == dtype
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "matmul.gelu_gate_up_down_gemv_allreduce: unsupported target ",
                ctx.target.device_kind_label(),
            )
        comptime assert (
            dtype == .float16
        ), "matmul.gelu_gate_up_down_gemv_allreduce on QAIC: fp16 only"
        comptime gelu_scale = 1.0 / Float64(loss_scale_recip)
        _execute[fold_gelu=True, gelu_scale=gelu_scale](
            output.to_tile_tensor[dtype](),
            gate_up.to_tile_tensor[dtype](),
            w_down.to_tile_tensor[dtype](),
            rank_id,
            num_ranks,
            ctx,
        )


def gemv_allreduce_norm_kernel[
    num_cores: Int,
    gelu_scale: Float64,
    fold_gelu: Bool = True,
    w_mxfp6: Bool = False,
](
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    W: Pointer[UInt8, MutUnsafeAnyOrigin],
    residual_out: Pointer[Float16, MutUnsafeAnyOrigin],
    normed_out: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_in: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma1: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma2: Pointer[Float16, MutUnsafeAnyOrigin],
    layer_scalar: Pointer[Float16, MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
    epsilon1: Float32,
    epsilon2: Float32,
    data: MutPointer[UInt8, MutUnsafeAnyOrigin],
    tcm: MutPointer[UInt8, MutUnsafeAnyOrigin],
    signals: MutPointer[UInt32, MutUnsafeAnyOrigin],
):
    """`gemv_allreduce_kernel`, then the layer-boundary norm chain on the
     reduced output: `residual_out = layer_scalar * (residual_in +
     rms_norm(C, gamma1))`, `normed_out = rms_norm(residual_out, gamma2)`
    ."""
    gemv_allreduce_kernel[
        num_cores=num_cores,
        gelu_scale=gelu_scale,
        fold_gelu=fold_gelu,
        w_mxfp6=w_mxfp6,
    ](C, A, W, K, N, data, tcm, signals)
    rms_norm_fused_residual_scale_norm_kernel[num_cores=num_cores](
        normed_out,
        residual_out,
        C,
        residual_in,
        gamma1,
        gamma2,
        layer_scalar,
        1,
        N,
        epsilon1,
        epsilon2,
        Float16(0),
        Float16(0),
    )


def gemv_allreduce_norm_tail(
    normed_out: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_out: Pointer[Float16, MutUnsafeAnyOrigin],
    ffn_out: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_in: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma1: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma2: Pointer[Float16, MutUnsafeAnyOrigin],
    layer_scalar: Pointer[Float16, MutUnsafeAnyOrigin],
    rows: Int,
    hidden: Int,
    epsilon1: Float32,
    epsilon2: Float32,
    ctx: DeviceContext,
) raises:
    """Enqueues the boundary norm chain over `rows` reduced FFN rows as its own
    launch: what `matmul.mxfp6_ffn_allreduce_norm` runs for M > 1,
    where the fused kernel does not fold the norm."""
    rms_norm_fused_residual_scale_norm[num_cores=DRAGONFLY_NUM_CORES](
        normed_out,
        residual_out,
        ffn_out,
        residual_in,
        gamma1,
        gamma2,
        layer_scalar,
        rows,
        hidden,
        epsilon1,
        epsilon2,
        Float16(0),
        Float16(0),
        ctx,
    )


# The attention counterpart: `o_proj` is row-parallel too, so it ends the same
# way. Same kernel with the gate/up folding off.
@extensibility.register("matmul.gemv_allreduce", DRAGONFLY)
struct GemvAllreduce:
    @staticmethod
    def execute[
        rank_id: Int,
        num_ranks: Int,
    ](
        output: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        """Projects `[M, K]` activations against a transposed `[N, K]` weight
        and allreduces the `[M, N]` result, one launch for this rank."""
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(a).dtype == dtype
        comptime assert type_of(b).rank == 2
        comptime assert type_of(b).dtype == dtype
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "matmul.gemv_allreduce: unsupported target ",
                ctx.target.device_kind_label(),
            )
        comptime assert (
            dtype == .float16
        ), "matmul.gemv_allreduce on QAIC: fp16 only"
        _execute[fold_gelu=False, gelu_scale=1.0](
            output.to_tile_tensor[dtype](),
            a.to_tile_tensor[dtype](),
            b.to_tile_tensor[dtype](),
            rank_id,
            num_ranks,
            ctx,
        )


@inline(.never)
def ffn_mxfp6_kernel[
    num_cores: Int,
    gelu_scale: Float64,
](
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    GU: Pointer[Float16, MutUnsafeAnyOrigin],
    X: Pointer[Float16, MutUnsafeAnyOrigin],
    W_gu: Pointer[UInt8, MutUnsafeAnyOrigin],
    W_dn: Pointer[UInt8, MutUnsafeAnyOrigin],
    hidden: Int,
    ffl: Int,
):
    """The decode MXFP6 FFN in one launch: `GU = X @ W_gu.T` over every core,
    a barrier so each core can read the whole `GU` row, then the
    gelu-folded down projection into `C`."""
    gemv_mxfp6_kernel[num_cores, MXFP6_GEMV_WIN_CHUNKS](
        GU, X, W_gu, hidden, 2 * ffl
    )
    global_barrier[num_cores]()
    gemv_mxfp6_kernel[
        num_cores=num_cores,
        win_chunks=MXFP6_GEMV_WIN_CHUNKS,
        fold_gelu_gate_up=True,
        gelu_scale=gelu_scale,
    ](C, GU, W_dn, ffl, hidden)


@inline(.never)
def ffn_mxfp6_batch_allreduce_kernel[
    num_cores: Int,
    gelu_scale: Float64,
    with_norm: Bool,
    with_allreduce: Bool = True,
](
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    GU: Pointer[Float16, MutUnsafeAnyOrigin],
    X: Pointer[Float16, MutUnsafeAnyOrigin],
    W_gu: Pointer[UInt8, MutUnsafeAnyOrigin],
    W_dn: Pointer[UInt8, MutUnsafeAnyOrigin],
    residual_out: Pointer[Float16, MutUnsafeAnyOrigin],
    normed_out: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_in: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma1: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma2: Pointer[Float16, MutUnsafeAnyOrigin],
    layer_scalar: Pointer[Float16, MutUnsafeAnyOrigin],
    hidden: Int,
    ffl: Int,
    epsilon1: Float32,
    epsilon2: Float32,
    data: MutPointer[UInt8, MutUnsafeAnyOrigin],
    tcm: MutPointer[UInt8, MutUnsafeAnyOrigin],
    signals: MutPointer[UInt32, MutUnsafeAnyOrigin],
    rows: Int,
    workspace: MutPointer[Float16, MutUnsafeAnyOrigin],
):
    """Runs the batched FFN with Crouton projections and RM reduction."""
    var hvx = is_hvx(npu_thread_idx())
    var a = workspace
    var gu = a.unsafe_offset(BATCH_CROUTON_ROWS * max(hidden, ffl))
    var c = gu.unsafe_offset(BATCH_CROUTON_ROWS * max(2 * ffl, hidden))
    if hvx:
        batch_crouton_pack[num_cores](a, X, rows, hidden)
    global_barrier[num_cores]()
    batch_crouton_matmul[num_cores,](gu, a, W_gu, hidden, 2 * ffl)
    global_barrier[num_cores]()
    if hvx:
        batch_crouton_gelu[num_cores, gelu_scale](a, gu, ffl)
    # GU is also a public scratch output; its materialization is a side store,
    # and the down projection consumes the Crouton product directly.
    if hvx:
        batch_crouton_unpack[num_cores](gu, GU, rows, 2 * ffl)
    global_barrier[num_cores]()
    batch_crouton_matmul[num_cores,](c, a, W_dn, ffl, hidden)
    global_barrier[num_cores]()
    if hvx:
        batch_crouton_unpack[num_cores](c, C, rows, hidden)
    comptime if with_allreduce:
        batch_rm_allreduce[num_cores,](C, rows, hidden, data, tcm, signals)
    else:
        global_barrier[num_cores]()
    comptime if with_norm:
        rms_norm_fused_residual_scale_norm_kernel[num_cores=num_cores](
            normed_out,
            residual_out,
            C,
            residual_in,
            gamma1,
            gamma2,
            layer_scalar,
            rows,
            hidden,
            epsilon1,
            epsilon2,
            Float16(0),
            Float16(0),
        )
        global_barrier[num_cores]()


@inline(.never)
def ffn_mxfp6_allreduce_kernel[
    num_cores: Int,
    gelu_scale: Float64,
    with_norm: Bool,
](
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    GU: Pointer[Float16, MutUnsafeAnyOrigin],
    X: Pointer[Float16, MutUnsafeAnyOrigin],
    W_gu: Pointer[UInt8, MutUnsafeAnyOrigin],
    W_dn: Pointer[UInt8, MutUnsafeAnyOrigin],
    residual_out: Pointer[Float16, MutUnsafeAnyOrigin],
    normed_out: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_in: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma1: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma2: Pointer[Float16, MutUnsafeAnyOrigin],
    layer_scalar: Pointer[Float16, MutUnsafeAnyOrigin],
    hidden: Int,
    ffl: Int,
    epsilon1: Float32,
    epsilon2: Float32,
    data: MutPointer[UInt8, MutUnsafeAnyOrigin],
    tcm: MutPointer[UInt8, MutUnsafeAnyOrigin],
    signals: MutPointer[UInt32, MutUnsafeAnyOrigin],
):
    """The decode MXFP6 FFN and its allreduce in one launch: gate|up, a
    barrier, then the down projection and the collective, and with
    `with_norm` the layer-boundary norm chain (the norm operands go unread
    without it)."""
    gemv_mxfp6_kernel[num_cores, MXFP6_GEMV_WIN_CHUNKS](
        GU, X, W_gu, hidden, 2 * ffl
    )
    global_barrier[num_cores]()
    comptime if with_norm:
        gemv_allreduce_norm_kernel[
            num_cores=num_cores,
            gelu_scale=gelu_scale,
            fold_gelu=True,
            w_mxfp6=True,
        ](
            C,
            GU,
            W_dn,
            residual_out,
            normed_out,
            residual_in,
            gamma1,
            gamma2,
            layer_scalar,
            ffl,
            hidden,
            epsilon1,
            epsilon2,
            data,
            tcm,
            signals,
        )
    else:
        gemv_allreduce_kernel[
            num_cores=num_cores,
            gelu_scale=gelu_scale,
            fold_gelu=True,
            w_mxfp6=True,
        ](C, GU, W_dn, ffl, hidden, data, tcm, signals)


def ffn_mxfp6_allreduce_rank[
    gelu_scale: Float64,
    with_norm: Bool,
    num_cores: Int = DRAGONFLY_NUM_CORES,
](
    out_ptr: MutPointer[NoneType, MutAnyOrigin],
    gu_ptr: MutPointer[NoneType, MutAnyOrigin],
    x_ptr: MutPointer[NoneType, MutAnyOrigin],
    w_gu_ptr: MutPointer[NoneType, MutAnyOrigin],
    w_dn_ptr: MutPointer[NoneType, MutAnyOrigin],
    residual_out: MutPointer[NoneType, MutAnyOrigin],
    normed_out: MutPointer[NoneType, MutAnyOrigin],
    residual_in: MutPointer[NoneType, MutAnyOrigin],
    gamma1: MutPointer[NoneType, MutAnyOrigin],
    gamma2: MutPointer[NoneType, MutAnyOrigin],
    layer_scalar: MutPointer[NoneType, MutAnyOrigin],
    hidden: Int,
    ffl: Int,
    w_gu_bytes: Int,
    w_dn_bytes: Int,
    epsilon1: Float32,
    epsilon2: Float32,
    rank: UInt32,
    n_ranks: UInt32,
    ctx: DeviceContext,
) raises:
    """Enqueues one rank's single-launch FFN and allreduce (fp16); without
    `with_norm` the six norm operands are placeholders the kernel never
    reads."""
    _ar_require_ranks["ffn_mxfp6_allreduce_rank"](Int(n_ranks))
    comptime kernel = ffn_mxfp6_allreduce_kernel[
        num_cores=num_cores, gelu_scale=gelu_scale, with_norm=with_norm
    ]
    var index = Int(rank)
    var set = _qshmem_allreduce_state_for_rank(ctx, rank, n_ranks)
    var data_buf = set[].data_bufs[index]
    var tcm_buf = set[].tcm_bufs[index]
    var signal_buf = set[].signal_bufs[index]
    comptime elem_bytes = size_of[Float16]()
    _ar_sync_header_nbytes(
        ctx,
        data_buf,
        Pointer(to=set[].header_nbytes[index]),
        UInt32(hidden * elem_bytes),
        already_drained=False,
        site="ffn_mxfp6_ar_size",
        rank=index,
        drains=Pointer(to=set[].drains[index]),
    )
    var ob = qaic_get_jit_buffer(ctx, out_ptr)
    var gb = qaic_get_jit_buffer(ctx, gu_ptr)
    var xb = qaic_get_jit_buffer(ctx, x_ptr)
    var wgb = qaic_get_jit_buffer(ctx, w_gu_ptr)
    var wdb = qaic_get_jit_buffer(ctx, w_dn_ptr)
    var rob = qaic_get_jit_buffer(ctx, residual_out)
    var nob = qaic_get_jit_buffer(ctx, normed_out)
    var rib = qaic_get_jit_buffer(ctx, residual_in)
    var g1b = qaic_get_jit_buffer(ctx, gamma1)
    var g2b = qaic_get_jit_buffer(ctx, gamma2)
    var lsb = qaic_get_jit_buffer(ctx, layer_scalar)

    # Kernel-signature order: C, GU, X, W_gu, W_dn, 6 norm tensors, hidden,
    # ffl, eps1, eps2, then the three symmetric regions.
    comptime _NARGS = 18
    var ints: List[Int] = [hidden, ffl]
    var eps: List[Float32] = [epsilon1, epsilon2]
    var scalars = List(length=_NARGS, fill=QAicJitScalarArg(0, 0))
    scalars[11] = QAicJitScalarArg(
        UInt64(Int(ints.unsafe_ptr())), UInt32(size_of[Int]())
    )
    scalars[12] = QAicJitScalarArg(
        UInt64(Int(ints.unsafe_ptr().unsafe_offset(1))), UInt32(size_of[Int]())
    )
    scalars[13] = QAicJitScalarArg(
        UInt64(Int(eps.unsafe_ptr())), UInt32(size_of[Float32]())
    )
    scalars[14] = QAicJitScalarArg(
        UInt64(Int(eps.unsafe_ptr().unsafe_offset(1))),
        UInt32(size_of[Float32]()),
    )
    var row = UInt64(hidden * elem_bytes)
    var descs = List(
        length=_NARGS * num_cores,
        fill=_ar_desc(
            data_buf, UInt64(0), UInt64(0), QAIC_DEV_BUF_RESIDENT_CMD_BUF
        ),
    )
    for c in range(num_cores):
        var b = c * _NARGS
        descs[b + 0] = _ar_desc(
            ob[0], ob[1], row, QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
        descs[b + 1] = _ar_desc(
            gb[0],
            gb[1],
            UInt64(2 * ffl * elem_bytes),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
        descs[b + 2] = _ar_desc(
            xb[0], xb[1], row, QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
        descs[b + 3] = _ar_desc(
            wgb[0], wgb[1], UInt64(w_gu_bytes), QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
        descs[b + 4] = _ar_desc(
            wdb[0], wdb[1], UInt64(w_dn_bytes), QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
        descs[b + 5] = _ar_desc(
            rob[0], rob[1], row, QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
        descs[b + 6] = _ar_desc(
            nob[0], nob[1], row, QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
        descs[b + 7] = _ar_desc(
            rib[0], rib[1], row, QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
        descs[b + 8] = _ar_desc(
            g1b[0], g1b[1], row, QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
        descs[b + 9] = _ar_desc(
            g2b[0], g2b[1], row, QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
        descs[b + 10] = _ar_desc(
            lsb[0], lsb[1], UInt64(elem_bytes), QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
        descs[b + 15] = _ar_desc(
            data_buf,
            UInt64(0),
            _AR_DATA_BUF_BYTES,
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
        descs[b + 16] = _ar_desc(
            tcm_buf, UInt64(0), _AR_TCM_BUF_BYTES, QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
        descs[b + 17] = _ar_desc(
            signal_buf, UInt64(0), UInt64(4096), QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
    qaic_launch[kernel](
        ctx,
        descs.unsafe_ptr(),
        _NARGS,
        num_cores,
        UInt32(NPU_ALL_THREADS),
        scalar_args=scalars,
    )
    # The launch reads these lists only through their addresses; keep them
    # alive past the launch.
    _ = ints^
    _ = eps^


def ffn_mxfp6_batch_allreduce_rank[
    gelu_scale: Float64,
    with_norm: Bool,
    num_cores: Int = DRAGONFLY_NUM_CORES,
](
    out_ptr: MutPointer[NoneType, MutAnyOrigin],
    gu_ptr: MutPointer[NoneType, MutAnyOrigin],
    x_ptr: MutPointer[NoneType, MutAnyOrigin],
    w_gu_ptr: MutPointer[NoneType, MutAnyOrigin],
    w_dn_ptr: MutPointer[NoneType, MutAnyOrigin],
    residual_out: MutPointer[NoneType, MutAnyOrigin],
    normed_out: MutPointer[NoneType, MutAnyOrigin],
    residual_in: MutPointer[NoneType, MutAnyOrigin],
    gamma1: MutPointer[NoneType, MutAnyOrigin],
    gamma2: MutPointer[NoneType, MutAnyOrigin],
    layer_scalar: MutPointer[NoneType, MutAnyOrigin],
    hidden: Int,
    ffl: Int,
    w_gu_bytes: Int,
    w_dn_bytes: Int,
    epsilon1: Float32,
    epsilon2: Float32,
    rank: UInt32,
    n_ranks: UInt32,
    ctx: DeviceContext,
    rows: Int,
    workspace: MutPointer[NoneType, MutAnyOrigin],
) raises:
    """Enqueues one rank's batched single-launch FFN and allreduce (fp16).

    Without `with_norm` the six norm operands are placeholders the kernel
    never reads.
    """
    _ar_require_ranks["ffn_mxfp6_batch_allreduce_rank"](Int(n_ranks))
    if rows <= 1 or rows > BATCH_CROUTON_ROWS:
        raise Error(
            "batch FFN supports multiple rows up to ",
            BATCH_CROUTON_ROWS,
            ", got ",
            rows,
        )
    _check_mxfp6_ffn_weights(w_gu_bytes, w_dn_bytes, hidden, ffl)
    comptime kernel = ffn_mxfp6_batch_allreduce_kernel[
        num_cores=num_cores,
        gelu_scale=gelu_scale,
        with_norm=with_norm,
    ]
    var index = Int(rank)
    var set = _qshmem_allreduce_state_for_rank(ctx, rank, n_ranks)
    var data_buf = set[].data_bufs[index]
    var tcm_buf = set[].tcm_bufs[index]
    var signal_buf = set[].signal_bufs[index]
    comptime elem_bytes = size_of[Float16]()
    var payload_elements = min(rows * hidden, QSHMEM_ALLREDUCE_MAX_ELEMS)
    _ar_sync_header_nbytes(
        ctx,
        data_buf,
        Pointer(to=set[].header_nbytes[index]),
        UInt32(payload_elements * elem_bytes),
        already_drained=False,
        site="ffn_batch_ar_size",
        rank=index,
        drains=Pointer(to=set[].drains[index]),
    )
    var ob = qaic_get_jit_buffer(ctx, out_ptr)
    var gb = qaic_get_jit_buffer(ctx, gu_ptr)
    var xb = qaic_get_jit_buffer(ctx, x_ptr)
    var wgb = qaic_get_jit_buffer(ctx, w_gu_ptr)
    var wdb = qaic_get_jit_buffer(ctx, w_dn_ptr)
    var rob = qaic_get_jit_buffer(ctx, residual_out)
    var nob = qaic_get_jit_buffer(ctx, normed_out)
    var rib = qaic_get_jit_buffer(ctx, residual_in)
    var g1b = qaic_get_jit_buffer(ctx, gamma1)
    var g2b = qaic_get_jit_buffer(ctx, gamma2)
    var lsb = qaic_get_jit_buffer(ctx, layer_scalar)

    # Kernel-signature order: C, GU, X, W_gu, W_dn, 6 norm tensors, hidden,
    # ffl, eps1, eps2, three symmetric regions, rows and workspace.
    comptime _NARGS = 20
    var ints: List[Int] = [hidden, ffl, rows]
    var eps: List[Float32] = [epsilon1, epsilon2]
    var scalars = List(length=_NARGS, fill=QAicJitScalarArg(0, 0))
    scalars[11] = QAicJitScalarArg(
        UInt64(Int(ints.unsafe_ptr())), UInt32(size_of[Int]())
    )
    scalars[12] = QAicJitScalarArg(
        UInt64(Int(ints.unsafe_ptr().unsafe_offset(1))), UInt32(size_of[Int]())
    )
    scalars[13] = QAicJitScalarArg(
        UInt64(Int(eps.unsafe_ptr())), UInt32(size_of[Float32]())
    )
    scalars[14] = QAicJitScalarArg(
        UInt64(Int(eps.unsafe_ptr().unsafe_offset(1))),
        UInt32(size_of[Float32]()),
    )
    scalars[18] = QAicJitScalarArg(
        UInt64(Int(ints.unsafe_ptr().unsafe_offset(2))), UInt32(size_of[Int]())
    )
    var wb = qaic_get_jit_buffer(ctx, workspace)
    var row = UInt64(rows * hidden * elem_bytes)
    var descs = List(
        length=_NARGS * num_cores,
        fill=_ar_desc(
            data_buf, UInt64(0), UInt64(0), QAIC_DEV_BUF_RESIDENT_CMD_BUF
        ),
    )
    for c in range(num_cores):
        var b = c * _NARGS
        descs[b + 0] = _ar_desc(
            ob[0], ob[1], row, QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
        descs[b + 1] = _ar_desc(
            gb[0],
            gb[1],
            UInt64(rows * 2 * ffl * elem_bytes),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
        descs[b + 2] = _ar_desc(
            xb[0], xb[1], row, QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
        descs[b + 3] = _ar_desc(
            wgb[0], wgb[1], UInt64(w_gu_bytes), QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
        descs[b + 4] = _ar_desc(
            wdb[0], wdb[1], UInt64(w_dn_bytes), QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
        descs[b + 5] = _ar_desc(
            rob[0], rob[1], row, QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
        descs[b + 6] = _ar_desc(
            nob[0], nob[1], row, QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
        descs[b + 7] = _ar_desc(
            rib[0], rib[1], row, QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
        descs[b + 8] = _ar_desc(
            g1b[0],
            g1b[1],
            UInt64(hidden * elem_bytes),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
        descs[b + 9] = _ar_desc(
            g2b[0],
            g2b[1],
            UInt64(hidden * elem_bytes),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
        descs[b + 10] = _ar_desc(
            lsb[0], lsb[1], UInt64(elem_bytes), QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
        descs[b + 15] = _ar_desc(
            data_buf, UInt64(0), _AR_DATA_BUF_BYTES, QAIC_DEV_BUF_RESIDENT_KEEP
        )
        descs[b + 16] = _ar_desc(
            tcm_buf, UInt64(0), _AR_TCM_BUF_BYTES, QAIC_DEV_BUF_RESIDENT_KEEP
        )
        descs[b + 17] = _ar_desc(
            signal_buf, UInt64(0), UInt64(4096), QAIC_DEV_BUF_RESIDENT_KEEP
        )
        descs[b + 19] = _ar_desc(
            wb[0],
            wb[1],
            UInt64(
                BATCH_CROUTON_ROWS
                * (max(hidden, ffl) + max(2 * ffl, hidden) + hidden)
                * 2
            ),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
    qaic_launch[kernel](
        ctx,
        descs.unsafe_ptr(),
        _NARGS,
        num_cores,
        UInt32(NPU_ALL_THREADS),
        scalar_args=scalars,
    )
    # The launch reads these lists only through their addresses; keep them
    # alive past the launch.
    _ = ints^
    _ = eps^


def _mxfp6_grid_bytes(n: Int, k: Int) -> Int:
    """Bytes of the fixed MXFP6 grid for an `[n, k]` weight."""
    return (
        ceildiv(n, MXFP6_BLOCK_SIZE)
        * ceildiv(k, MXFP6_NUM_ELEMENTS_PER_CHUNK // MXFP6_BLOCK_SIZE)
        * MXFP6_NUM_BYTES_PER_CHUNK
    )


def _check_mxfp6_ffn_weights(
    w_gu_bytes: Int, w_dn_bytes: Int, hidden: Int, ffl: Int
) raises:
    """Raises unless both FFN weights are the fixed MXFP6 grid for
    `[2*ffl, hidden]` and `[hidden, ffl]` and both reductions are whole HVX
    vectors: the checks `matmul.mxfp6` and `_execute` make before their
    dispatches, which the single-launch kernels cannot make themselves."""
    if hidden % 64 != 0 or ffl % 64 != 0:
        raise Error(
            "MXFP6 FFN: hidden and ffl must be multiples of 64, got ",
            hidden,
            " and ",
            ffl,
        )
    var gu_expected = _mxfp6_grid_bytes(2 * ffl, hidden)
    var dn_expected = _mxfp6_grid_bytes(hidden, ffl)
    if w_gu_bytes != gu_expected or w_dn_bytes != dn_expected:
        raise Error(
            (
                "MXFP6 FFN: weights must be ceildiv(N, 32) * ceildiv(K, 128) *"
                " 3200 bytes; gate|up got "
            ),
            w_gu_bytes,
            " expected ",
            gu_expected,
            ", down got ",
            w_dn_bytes,
            " expected ",
            dn_expected,
        )


def _ffn_single_launch_fits(hidden: Int, ffl: Int) -> Bool:
    """Checks whether both decode GEMVs fit the generic VTCM budget."""
    comptime budget = GENERIC_VTCM_TOTAL - GENERIC_VTCM_SLACK
    return (
        gemv_mxfp6_vtcm_bytes[MXFP6_GEMV_WIN_CHUNKS](hidden) <= budget
        and gemv_mxfp6_vtcm_bytes[
            MXFP6_GEMV_WIN_CHUNKS, fold_gelu_gate_up=True
        ](ffl)
        <= budget
    )


def _mxfp6_gate_up_prefill(
    gu: Pointer[Float16, MutUnsafeAnyOrigin],
    x: Pointer[Float16, MutUnsafeAnyOrigin],
    w_gu: Pointer[UInt8, MutUnsafeAnyOrigin],
    m: Int,
    hidden: Int,
    ffl: Int,
    ctx: DeviceContext,
) raises:
    """`GU = X @ W_gu.T` outside the single launch, as `matmul.mxfp6` runs
    it."""
    matmul[
        num_cores=DRAGONFLY_NUM_CORES,
        tile_mode=1,
        b_transposed=True,
        b_mxfp6=True,
    ](
        gu,
        x,
        w_gu.unsafe_bitcast[Scalar[.float16]](),
        Int32(m),
        Int32(hidden),
        Int32(2 * ffl),
        ctx,
    )


def _mxfp6_gelu_down[
    gelu_scale: Float64
](
    c: Pointer[Float16, MutUnsafeAnyOrigin],
    gu: Pointer[Float16, MutUnsafeAnyOrigin],
    w_dn: Pointer[UInt8, MutUnsafeAnyOrigin],
    m: Int,
    hidden: Int,
    ffl: Int,
    ctx: DeviceContext,
) raises:
    """`C = (gelu(gate) * up) @ W_dn.T` outside the single launch.

    Routes as `matmul.mxfp6.gelu_gate_up` does (in
    `matmul/registrations.mojo`): one row to the folded gemv, the few-row
    band to the batched folded gemv, more rows through `prod` and the
    prefill matmul. Keep the two in step.
    """
    if m == 1:
        gemv_mxfp6_gelu_gate_up[
            num_cores=DRAGONFLY_NUM_CORES, gelu_scale=gelu_scale
        ](c, gu, w_dn, ffl, hidden, ctx)
        return
    if gemv_mxfp6_batch_band_applies[fold_gelu_gate_up=True](m, ffl, hidden):
        dispatch_gemv_mxfp6_batched_gelu_gate_up[
            num_cores=DRAGONFLY_NUM_CORES, gelu_scale=gelu_scale
        ](c, gu, w_dn, m, ffl, hidden, ctx)
        return
    var prod = ctx.enqueue_create_buffer[.float16](m * ffl)
    gelu_gate_up_prod[num_cores=DRAGONFLY_NUM_CORES, gelu_scale=gelu_scale](
        prod.unsafe_ptr().as_unsafe_any_origin(), gu, m, ffl, ctx
    )
    matmul[
        num_cores=DRAGONFLY_NUM_CORES,
        tile_mode=1,
        b_transposed=True,
        b_mxfp6=True,
    ](
        c,
        prod.unsafe_ptr().as_unsafe_any_origin(),
        w_dn.unsafe_bitcast[Scalar[.float16]](),
        Int32(m),
        Int32(ffl),
        Int32(hidden),
        ctx,
    )
    _ = prod^


@extensibility.register("matmul.mxfp6_ffn", DRAGONFLY)
struct Mxfp6Ffn:
    """The MXFP6 FFN without a collective: gate|up and the gelu-folded down
    projection, one launch at decode. `gate_up` is the graph-owned scratch
    row the two projections hand off through."""

    @staticmethod
    def execute[
        format: Int,
        loss_scale_recip: Int = 256,
    ](
        output: Some[Output & Tensor],
        gate_up: Some[Output & Tensor],
        x: Some[Input & Tensor],
        w_gu: Some[Input & Tensor],
        w_dn: Some[Input & Tensor],
        b_scale: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(gate_up), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert conforms_to(type_of(w_gu), TileTensorable)
        comptime assert conforms_to(type_of(w_dn), TileTensorable)
        comptime assert conforms_to(type_of(b_scale), TileTensorable)
        comptime assert format == 0, "matmul.mxfp6_ffn: only E2M3"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "matmul.mxfp6_ffn: unsupported target ",
                ctx.target.device_kind_label(),
            )
        _ = b_scale
        comptime gelu_scale = 1.0 / Float64(loss_scale_recip)
        var m = Int(x.shape()[0].value())
        var hidden = Int(x.shape()[1].value())
        var ffl = Int(gate_up.shape()[1].value()) // 2
        var cp = (
            output.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
        )
        var gp = (
            gate_up.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
        )
        var xp = (
            x.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var wgp = (
            w_gu.to_tile_tensor[DType.uint16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[Scalar[.uint8]]()
        )
        var wdp = (
            w_dn.to_tile_tensor[DType.uint16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[Scalar[.uint8]]()
        )
        _check_mxfp6_ffn_weights(
            Int(w_gu.shape()[0].value()) * Int(w_gu.shape()[1].value()) * 2,
            Int(w_dn.shape()[0].value()) * Int(w_dn.shape()[1].value()) * 2,
            hidden,
            ffl,
        )
        # The batch kernel's Crouton workspace holds one fixed-height tile.
        if m > 1 and m <= BATCH_CROUTON_ROWS:
            var workspace = ctx.enqueue_create_buffer[.float16](
                BATCH_CROUTON_ROWS
                * (max(hidden, ffl) + max(2 * ffl, hidden) + hidden)
            )
            comptime batch_func = ffn_mxfp6_batch_allreduce_kernel[
                num_cores=DRAGONFLY_NUM_CORES,
                gelu_scale=gelu_scale,
                with_norm=False,
                with_allreduce=False,
            ]
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
                ctx.compile_function[batch_func](),
                cp,
                gp,
                xp,
                wgp,
                wdp,
                cp,
                cp,
                cp,
                cp,
                cp,
                cp,
                hidden,
                ffl,
                Float32(0),
                Float32(0),
                cp.unsafe_bitcast[UInt8](),
                cp.unsafe_bitcast[UInt8](),
                cp.unsafe_bitcast[UInt32](),
                m,
                workspace.unsafe_ptr().as_unsafe_any_origin(),
            )
            _ = workspace^
            return
        if m == 1 and _ffn_single_launch_fits(hidden, ffl):
            comptime func = ffn_mxfp6_kernel[
                num_cores=DRAGONFLY_NUM_CORES, gelu_scale=gelu_scale
            ]
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
                ctx.compile_function[func](),
                cp,
                gp,
                xp,
                wgp,
                wdp,
                hidden,
                ffl,
            )
            return
        _mxfp6_gate_up_prefill(gp, xp, wgp, m, hidden, ffl, ctx)
        _mxfp6_gelu_down[gelu_scale](cp, gp, wdp, m, hidden, ffl, ctx)


def _ffn_allreduce_execute[
    gelu_scale: Float64, with_norm: Bool
](
    output: TileTensor[mut=True, DType.float16, address_space=.generic, ...],
    gate_up: TileTensor[mut=True, DType.float16, address_space=.generic, ...],
    x: TileTensor[DType.float16, address_space=.generic, ...],
    w_gu: TileTensor[DType.uint16, address_space=.generic, ...],
    w_dn: TileTensor[DType.uint16, address_space=.generic, ...],
    residual_out: Pointer[Float16, MutUnsafeAnyOrigin],
    normed_out: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_in: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma1: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma2: Pointer[Float16, MutUnsafeAnyOrigin],
    layer_scalar: Pointer[Float16, MutUnsafeAnyOrigin],
    epsilon1: Float32,
    epsilon2: Float32,
    rank_id: Int,
    num_ranks: Int,
    ctx: DeviceContext,
) raises:
    """Dispatches the qshmem FFN through the batch kernel for multi-row inputs
    that fit its Crouton tile; other shapes use separate projections,
    collective and optional norm."""
    var m = Int(x.dim[0]())
    var hidden = Int(x.dim[1]())
    var ffl = Int(gate_up.dim[1]()) // 2
    var cp = output.as_unsafe_any_origin().unsafe_ptr()
    var gp = gate_up.as_unsafe_any_origin().unsafe_ptr()
    var xp = x.as_unsafe_any_origin().unsafe_ptr().unsafe_mut_cast[True]()
    var wgp = (
        w_gu.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[Scalar[.uint8]]()
    )
    var wdp = (
        w_dn.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[Scalar[.uint8]]()
    )
    var w_gu_bytes = Int(w_gu.dim[0]()) * Int(w_gu.dim[1]()) * 2
    var w_dn_bytes = Int(w_dn.dim[0]()) * Int(w_dn.dim[1]()) * 2
    _check_mxfp6_ffn_weights(w_gu_bytes, w_dn_bytes, hidden, ffl)
    # The batch kernel's Crouton workspace holds one fixed-height tile.
    if m > 1 and m <= BATCH_CROUTON_ROWS:
        var workspace = ctx.enqueue_create_buffer[.float16](
            BATCH_CROUTON_ROWS
            * (max(hidden, ffl) + max(2 * ffl, hidden) + hidden)
        )
        ffn_mxfp6_batch_allreduce_rank[
            gelu_scale=gelu_scale,
            with_norm=with_norm,
        ](
            cp.unsafe_bitcast[NoneType](),
            gp.unsafe_bitcast[NoneType](),
            xp.unsafe_bitcast[NoneType](),
            wgp.unsafe_bitcast[NoneType](),
            wdp.unsafe_bitcast[NoneType](),
            residual_out.unsafe_bitcast[NoneType](),
            normed_out.unsafe_bitcast[NoneType](),
            residual_in.unsafe_bitcast[NoneType](),
            gamma1.unsafe_bitcast[NoneType](),
            gamma2.unsafe_bitcast[NoneType](),
            layer_scalar.unsafe_bitcast[NoneType](),
            hidden,
            ffl,
            w_gu_bytes,
            w_dn_bytes,
            epsilon1,
            epsilon2,
            UInt32(rank_id),
            UInt32(num_ranks),
            ctx,
            m,
            workspace.unsafe_ptr().unsafe_bitcast[NoneType](),
        )
        _ = workspace^
        return
    if m == 1 and _ffn_single_launch_fits(hidden, ffl):
        ffn_mxfp6_allreduce_rank[gelu_scale=gelu_scale, with_norm=with_norm](
            cp.unsafe_bitcast[NoneType](),
            gp.unsafe_bitcast[NoneType](),
            xp.unsafe_bitcast[NoneType](),
            wgp.unsafe_bitcast[NoneType](),
            wdp.unsafe_bitcast[NoneType](),
            residual_out.unsafe_bitcast[NoneType](),
            normed_out.unsafe_bitcast[NoneType](),
            residual_in.unsafe_bitcast[NoneType](),
            gamma1.unsafe_bitcast[NoneType](),
            gamma2.unsafe_bitcast[NoneType](),
            layer_scalar.unsafe_bitcast[NoneType](),
            hidden,
            ffl,
            w_gu_bytes,
            w_dn_bytes,
            epsilon1,
            epsilon2,
            UInt32(rank_id),
            UInt32(num_ranks),
            ctx,
        )
        return
    _mxfp6_gate_up_prefill(gp, xp, wgp, m, hidden, ffl, ctx)
    _execute[fold_gelu=True, gelu_scale=gelu_scale, w_mxfp6=True](
        output, gate_up, w_dn, rank_id, num_ranks, ctx
    )
    comptime if with_norm:
        gemv_allreduce_norm_tail(
            normed_out,
            residual_out,
            cp,
            residual_in,
            gamma1,
            gamma2,
            layer_scalar,
            m,
            hidden,
            epsilon1,
            epsilon2,
            ctx,
        )


@extensibility.register("matmul.mxfp6_ffn_allreduce", DRAGONFLY)
struct Mxfp6FfnAllreduce:
    """Runs the MXFP6 FFN and allreduce in one launch for multi-row inputs
    that fit the Crouton tile."""

    @staticmethod
    def execute[
        format: Int,
        rank_id: Int,
        num_ranks: Int,
        loss_scale_recip: Int = 256,
    ](
        output: Some[Output & Tensor],
        gate_up: Some[Output & Tensor],
        x: Some[Input & Tensor],
        w_gu: Some[Input & Tensor],
        w_dn: Some[Input & Tensor],
        b_scale: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(gate_up), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert conforms_to(type_of(w_gu), TileTensorable)
        comptime assert conforms_to(type_of(w_dn), TileTensorable)
        comptime assert conforms_to(type_of(b_scale), TileTensorable)
        comptime assert format == 0, "matmul.mxfp6_ffn_allreduce: only E2M3"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "matmul.mxfp6_ffn_allreduce: unsupported target ",
                ctx.target.device_kind_label(),
            )
        _ = b_scale
        var cp = (
            output.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
        )
        _ffn_allreduce_execute[
            gelu_scale=1.0 / Float64(loss_scale_recip),
            with_norm=False,
        ](
            output.to_tile_tensor[DType.float16](),
            gate_up.to_tile_tensor[DType.float16](),
            x.to_tile_tensor[DType.float16](),
            w_gu.to_tile_tensor[DType.uint16](),
            w_dn.to_tile_tensor[DType.uint16](),
            cp,
            cp,
            cp,
            cp,
            cp,
            cp,
            Float32(0),
            Float32(0),
            rank_id,
            num_ranks,
            ctx,
        )


@extensibility.register("matmul.mxfp6_ffn_allreduce_norm", DRAGONFLY)
struct Mxfp6FfnAllreduceNorm:
    """`matmul.mxfp6_ffn_allreduce` with the layer-boundary norm chain after
    the collective; outputs the next layer's residual and normed input."""

    @staticmethod
    def execute[
        format: Int,
        rank_id: Int,
        num_ranks: Int,
        eps1_recip: Int,
        eps2_recip: Int,
        loss_scale_recip: Int = 256,
    ](
        residual_out: Some[Output & Tensor],
        normed_out: Some[Output & Tensor],
        output: Some[Output & Tensor],
        gate_up: Some[Output & Tensor],
        x: Some[Input & Tensor],
        w_gu: Some[Input & Tensor],
        w_dn: Some[Input & Tensor],
        b_scale: Some[Input & Tensor],
        residual_in: Some[Input & Tensor],
        gamma1: Some[Input & Tensor],
        gamma2: Some[Input & Tensor],
        layer_scalar: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(residual_out), TileTensorable)
        comptime assert conforms_to(type_of(normed_out), TileTensorable)
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(gate_up), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert conforms_to(type_of(w_gu), TileTensorable)
        comptime assert conforms_to(type_of(w_dn), TileTensorable)
        comptime assert conforms_to(type_of(b_scale), TileTensorable)
        comptime assert conforms_to(type_of(residual_in), TileTensorable)
        comptime assert conforms_to(type_of(gamma1), TileTensorable)
        comptime assert conforms_to(type_of(gamma2), TileTensorable)
        comptime assert conforms_to(type_of(layer_scalar), TileTensorable)
        comptime assert (
            format == 0
        ), "matmul.mxfp6_ffn_allreduce_norm: only E2M3"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "matmul.mxfp6_ffn_allreduce_norm: unsupported target ",
                ctx.target.device_kind_label(),
            )
        _ = b_scale
        _ffn_allreduce_execute[
            gelu_scale=1.0 / Float64(loss_scale_recip),
            with_norm=True,
        ](
            output.to_tile_tensor[DType.float16](),
            gate_up.to_tile_tensor[DType.float16](),
            x.to_tile_tensor[DType.float16](),
            w_gu.to_tile_tensor[DType.uint16](),
            w_dn.to_tile_tensor[DType.uint16](),
            residual_out.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            normed_out.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            residual_in.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            gamma1.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            gamma2.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            layer_scalar.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            Float32(1) / Float32(eps1_recip),
            Float32(1) / Float32(eps2_recip),
            rank_id,
            num_ranks,
            ctx,
        )
