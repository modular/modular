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
"""Dragonfly arms of the two sandwich-norm collectives.

The graph compiler fuses
`allreduce.sum -> rms_norm -> add(residual, .) [-> mul(scale)] -> rms_norm`
into `mo.composite.distributed.allreduce_rms_norm_fused_residual_add`,
or its `_scaled_` form, wherever a kernel for the composite resolves.
Gemma 4 runs one after each attention and each MLP.

With qshmem on and a payload within the 1-stage cap of `allreduce_sum`,
each rank runs one kernel:
core 0 allreduces `inputs` into `outputs_residual`,
and after a barrier every core runs the row-local norm chain on the sum.
Otherwise each rank runs the two steps as separate launches:
the allreduce through the same path as `mo.distributed.allreduce.sum`,
then the row-local kernel.

The row-local kernel stages each tile in VTCM before writing it back,
so it reads and writes `outputs_residual` in place.
"""

import extensibility
from max.gpu.host import DeviceContext, DeviceContextArray
from qaic_max.host.qaic import (
    QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    QAicJitScalarArg,
    qaic_launch,
)
from qaic_max.target import (
    NPU_ALL_THREADS,
    npu_core_idx,
    npu_thread_idx,
)
from std.sys import size_of

from extensibility import (
    Input,
    MutableInput,
    Output,
    Tensor,
    TensorTuple,
    TileTensorable,
)

from ._device import DRAGONFLY
from .allreduce import _allreduce_takes_mesh, allreduce_sum
from .fused_attn_mxfp6 import _tensor_desc
from .qccl_comms import (
    _QCCL_MAX_RANKS,
    _collective_group_stride,
    _launch_per_device,
    _launch_per_rank,
)
from .qshmem_allreduce import (
    _AR_DATA_BUF_BYTES,
    _AR_NUM_COMPUTE_THREADS,
    _AR_TCM_BUF_BYTES,
    _ar_desc,
    _ar_sync_header_nbytes,
    _qshmem_allreduce_state_for_rank,
    qshmem_allreduce_1stage_kernel,
)
from .rms_norm import (
    rms_norm_fused_residual_add,
    rms_norm_fused_residual_add_kernel,
    rms_norm_fused_residual_scale_norm,
    rms_norm_fused_residual_scale_norm_kernel,
)
from .utils import DRAGONFLY_NUM_CORES, global_barrier, memcopy


# TODO(HWB-505): Use untracked origins, immutable for the read-only operands,
# once the norm kernels and `_tensor_desc` take them.
comptime _ElemPtr[dtype: DType] = Pointer[Scalar[dtype], MutUnsafeAnyOrigin]


@inline(.always)
def _elem_ptr[dtype: DType](t: Some[Tensor]) -> _ElemPtr[dtype]:
    comptime assert conforms_to(type_of(t), TileTensorable)
    return (
        t.to_tile_tensor[dtype]()
        .as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
    )


@inline(.always)
def _norm_chain_kernel[
    dtype: DType,
    //,
    has_scale: Bool,
    num_cores: Int,
    multiply_before_cast: Bool,
](
    output: _ElemPtr[dtype],
    residual_output: _ElemPtr[dtype],
    residual: _ElemPtr[dtype],
    gamma1: _ElemPtr[dtype],
    gamma2: _ElemPtr[dtype],
    scale: _ElemPtr[dtype],
    rows: Int,
    cols: Int,
    epsilon1: Float32,
    epsilon2: Float32,
    weight_offset: Scalar[dtype],
):
    """Runs the row-local norm chain over the sum in `residual_output`."""
    comptime if has_scale:
        rms_norm_fused_residual_scale_norm_kernel[
            num_cores=num_cores, multiply_before_cast=multiply_before_cast
        ](
            output,
            residual_output,
            residual_output,
            residual,
            gamma1,
            gamma2,
            scale,
            rows,
            cols,
            epsilon1,
            epsilon2,
            weight_offset,
            weight_offset,
        )
    else:
        rms_norm_fused_residual_add_kernel[
            num_cores=num_cores, multiply_before_cast=multiply_before_cast
        ](
            output,
            residual_output,
            residual_output,
            residual,
            gamma1,
            gamma2,
            rows,
            cols,
            epsilon1,
            epsilon2,
            weight_offset,
            weight_offset,
        )


@inline(.never)
def _allreduce_norm_chain_kernel[
    dtype: DType,
    //,
    has_scale: Bool,
    num_cores: Int,
    epsilon1: Float32,
    epsilon2: Float32,
    weight_offset: Float32,
    multiply_before_cast: Bool,
    level: Int,
](
    input: _ElemPtr[dtype],
    output: _ElemPtr[dtype],
    residual_output: _ElemPtr[dtype],
    residual: _ElemPtr[dtype],
    gamma1: _ElemPtr[dtype],
    gamma2: _ElemPtr[dtype],
    scale: _ElemPtr[dtype],
    rows: Int,
    cols: Int,
    data: MutPointer[UInt8, MutUnsafeAnyOrigin],
    tcm: MutPointer[UInt8, MutUnsafeAnyOrigin],
    signals: MutPointer[UInt32, MutUnsafeAnyOrigin],
):
    """Allreduces `input` into `residual_output`, then runs the norm chain.

    Core 0 runs the allreduce, and every core runs the norm chain.

    The collective takes its payload size from the rank state's header,
    and its `sync_hvx_threads` needs exactly core 0's HVX threads.
    The norm chain needs every thread, the DMA thread among them.
    """
    if npu_core_idx() == 0 and npu_thread_idx() < _AR_NUM_COMPUTE_THREADS:
        qshmem_allreduce_1stage_kernel[dtype, level=level](
            input, residual_output, data, tcm, signals
        )
    global_barrier[num_cores]()
    _norm_chain_kernel[
        has_scale=has_scale,
        num_cores=num_cores,
        multiply_before_cast=multiply_before_cast,
    ](
        output,
        residual_output,
        residual,
        gamma1,
        gamma2,
        scale,
        rows,
        cols,
        epsilon1,
        epsilon2,
        weight_offset.cast[dtype](),
    )


def _allreduce_norm_chain_rank[
    dtype: DType,
    //,
    has_scale: Bool,
    epsilon1: Float32,
    epsilon2: Float32,
    weight_offset: Float32,
    multiply_before_cast: Bool,
](
    input: _ElemPtr[dtype],
    output: _ElemPtr[dtype],
    residual_output: _ElemPtr[dtype],
    residual: _ElemPtr[dtype],
    gamma1: _ElemPtr[dtype],
    gamma2: _ElemPtr[dtype],
    scale: _ElemPtr[dtype],
    rows: Int,
    cols: Int,
    rank: UInt32,
    n_ranks: UInt32,
    stride: Int,
    ctx: DeviceContext,
) raises:
    """Enqueues one rank's `_allreduce_norm_chain_kernel`.

    It launches through `qaic_launch`, as `gemv_allreduce_rank` does,
    since the collective's symmetric regions are raw buffers
    outside the JIT buffer map, which only that dispatch can name.
    """
    comptime num_cores = DRAGONFLY_NUM_CORES
    comptime kernel[level: Int] = _allreduce_norm_chain_kernel[
        dtype=dtype,
        has_scale=has_scale,
        num_cores=num_cores,
        epsilon1=epsilon1,
        epsilon2=epsilon2,
        weight_offset=weight_offset,
        multiply_before_cast=multiply_before_cast,
        level=level,
    ]
    var index = Int(rank)
    var set = _qshmem_allreduce_state_for_rank(ctx, rank, n_ranks, stride)
    var data_buf = set[].data_bufs[index]
    var tcm_buf = set[].tcm_bufs[index]
    var signal_buf = set[].signal_bufs[index]
    _ar_sync_header_nbytes(
        ctx,
        data_buf,
        Pointer(to=set[].header_nbytes[index]),
        UInt32(rows * cols * size_of[dtype]()),
        already_drained=False,
        site="ar_norm_size",
        rank=index,
        drains=Pointer(to=set[].drains[index]),
    )

    # Argument slots in kernel-signature order: seven tensors, two scalars,
    # then the three symmetric regions.
    # The scalars ride inline,
    # and their descriptor slots are placeholders the recorder never reads.
    comptime _NPTR = 7
    comptime _NSCALAR = 2
    comptime _NARGS = _NPTR + _NSCALAR + 3
    var dims: List[Int] = [rows, cols]
    var scalars = List(length=_NARGS, fill=QAicJitScalarArg(0, 0))
    for i in range(_NSCALAR):
        scalars[_NPTR + i] = QAicJitScalarArg(
            UInt64(Int(dims.unsafe_ptr().unsafe_offset(i))),
            UInt32(size_of[Int]()),
        )

    var core_descs = List(
        length=_NARGS,
        fill=_ar_desc(
            data_buf, UInt64(0), UInt64(0), QAIC_DEV_BUF_RESIDENT_CMD_BUF
        ),
    )
    core_descs[0] = _tensor_desc(ctx, input)
    core_descs[1] = _tensor_desc(ctx, output)
    core_descs[2] = _tensor_desc(ctx, residual_output)
    core_descs[3] = _tensor_desc(ctx, residual)
    core_descs[4] = _tensor_desc(ctx, gamma1)
    core_descs[5] = _tensor_desc(ctx, gamma2)
    core_descs[6] = _tensor_desc(ctx, scale)
    core_descs[_NPTR + _NSCALAR + 0] = _ar_desc(
        data_buf, UInt64(0), _AR_DATA_BUF_BYTES, QAIC_DEV_BUF_RESIDENT_CMD_BUF
    )
    core_descs[_NPTR + _NSCALAR + 1] = _ar_desc(
        tcm_buf, UInt64(0), _AR_TCM_BUF_BYTES, QAIC_DEV_BUF_RESIDENT_CMD_BUF
    )
    core_descs[_NPTR + _NSCALAR + 2] = _ar_desc(
        signal_buf, UInt64(0), UInt64(4096), QAIC_DEV_BUF_RESIDENT_CMD_BUF
    )
    # The recorder builds a command buffer per core
    # and reads a full descriptor set for each.
    var descs = List(length=_NARGS * num_cores, fill=core_descs[0])
    for core in range(num_cores):
        for i in range(_NARGS):
            descs[core * _NARGS + i] = core_descs[i]
    if set[].signal_level == 0:
        qaic_launch[kernel[0]](
            ctx,
            descs.unsafe_ptr(),
            _NARGS,
            num_cores,
            UInt32(NPU_ALL_THREADS),
            scalar_args=scalars,
        )
    else:
        qaic_launch[kernel[1]](
            ctx,
            descs.unsafe_ptr(),
            _NARGS,
            num_cores,
            UInt32(NPU_ALL_THREADS),
            scalar_args=scalars,
        )
    # The launch reads `dims` only through the addresses in `scalars`.
    _ = dims^


@__allow_legacy_any_origin_fields
def _allreduce_norm_chain[
    num_devices: Int,
    //,
    dtype: DType,
    has_scale: Bool,
    epsilon1: Float32,
    epsilon2: Float32,
    weight_offset: Float32,
    multiply_before_cast: Bool,
    trace_name: StaticString,
](
    in_ptrs: Array[_ElemPtr[dtype], num_devices],
    out_ptrs: Array[_ElemPtr[dtype], num_devices],
    residual_out_ptrs: Array[_ElemPtr[dtype], num_devices],
    residual_ptrs: Array[_ElemPtr[dtype], num_devices],
    gamma1_ptrs: Array[_ElemPtr[dtype], num_devices],
    gamma2_ptrs: Array[_ElemPtr[dtype], num_devices],
    scale_ptrs: Array[_ElemPtr[dtype], num_devices],
    rows: Int,
    cols: Int,
    dev_ctxs: DeviceContextArray,
) raises:
    """Runs the composite that `has_scale` selects on every rank.

    A payload that fits the 1-stage collective takes one launch,
    and a larger one takes an allreduce and a norm launch.
    """
    comptime assert (
        num_devices <= _QCCL_MAX_RANKS
    ), "allreduce_rms_norm on dragonfly: more ranks than the collectives take"
    var count = rows * cols
    comptime if num_devices >= 2:
        if _allreduce_takes_mesh[num_devices](dev_ctxs, count):
            var stride = _collective_group_stride[num_devices](dev_ctxs)

            @inline(.always)
            @__allow_legacy_any_origin_fields
            def launch_fused[
                index: Int
            ]() raises {
                imm in_ptrs,
                imm out_ptrs,
                imm residual_out_ptrs,
                imm residual_ptrs,
                imm gamma1_ptrs,
                imm gamma2_ptrs,
                imm scale_ptrs,
                imm rows,
                imm cols,
                imm stride,
                imm dev_ctxs,
            }:
                _allreduce_norm_chain_rank[
                    has_scale=has_scale,
                    epsilon1=epsilon1,
                    epsilon2=epsilon2,
                    weight_offset=weight_offset,
                    multiply_before_cast=multiply_before_cast,
                ](
                    in_ptrs[index],
                    out_ptrs[index],
                    residual_out_ptrs[index],
                    residual_ptrs[index],
                    gamma1_ptrs[index],
                    gamma2_ptrs[index],
                    scale_ptrs[index],
                    rows,
                    cols,
                    UInt32(index),
                    UInt32(num_devices),
                    stride,
                    dev_ctxs[index],
                )

            # The first call creates the shared qshmem state
            # with a cross-rank rendezvous,
            # so every rank launches from its own thread.
            _launch_per_rank[num_devices, strided=True](
                launch_fused, dev_ctxs, trace_name
            )
            return

    comptime if num_devices == 1:
        memcopy(in_ptrs[0], residual_out_ptrs[0], count, dev_ctxs[0])
    else:
        comptime RawPtr = Pointer[NoneType, MutAnyOrigin]
        var ar_in = Array[RawPtr, num_devices](
            fill_with_unrolled=lambda [i](): (
                in_ptrs[i].unsafe_bitcast[NoneType]()
            )
        )
        var ar_out = Array[RawPtr, num_devices](
            fill_with_unrolled=lambda [i](): (
                residual_out_ptrs[i].unsafe_bitcast[NoneType]()
            )
        )
        var counts = Array[Int, num_devices](fill=count)
        allreduce_sum[dtype](ar_in, ar_out, counts, dev_ctxs)

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def launch_norm[
        index: Int
    ]() raises {
        imm out_ptrs,
        imm residual_out_ptrs,
        imm residual_ptrs,
        imm gamma1_ptrs,
        imm gamma2_ptrs,
        imm scale_ptrs,
        imm rows,
        imm cols,
        imm dev_ctxs,
    }:
        comptime if has_scale:
            rms_norm_fused_residual_scale_norm[
                num_cores=DRAGONFLY_NUM_CORES,
                multiply_before_cast=multiply_before_cast,
            ](
                out_ptrs[index],
                residual_out_ptrs[index],
                residual_out_ptrs[index],
                residual_ptrs[index],
                gamma1_ptrs[index],
                gamma2_ptrs[index],
                scale_ptrs[index],
                rows,
                cols,
                epsilon1,
                epsilon2,
                weight_offset.cast[dtype](),
                weight_offset.cast[dtype](),
                dev_ctxs[index],
            )
        else:
            rms_norm_fused_residual_add[
                num_cores=DRAGONFLY_NUM_CORES,
                multiply_before_cast=multiply_before_cast,
            ](
                out_ptrs[index],
                residual_out_ptrs[index],
                residual_out_ptrs[index],
                residual_ptrs[index],
                gamma1_ptrs[index],
                gamma2_ptrs[index],
                rows,
                cols,
                epsilon1,
                epsilon2,
                weight_offset.cast[dtype](),
                weight_offset.cast[dtype](),
                dev_ctxs[index],
            )

    _launch_per_device[num_devices](launch_norm, dev_ctxs, trace_name)


def _execute[
    Outs: TypeList[Trait=Output & Tensor, ...],
    OutResiduals: TypeList[Trait=Output & Tensor, ...],
    Ins: TypeList[Trait=Input & Tensor, ...],
    Sigs: TypeList[Trait=MutableInput & Tensor, ...],
    Residuals: TypeList[Trait=Input & Tensor, ...],
    Gammas1: TypeList[Trait=Input & Tensor, ...],
    Gammas2: TypeList[Trait=Input & Tensor, ...],
    Scales: TypeList[Trait=Input & Tensor, ...],
    //,
    has_scale: Bool,
    epsilon1: Float32,
    epsilon2: Float32,
    weight_offset: Float32,
    multiply_before_cast: Bool,
    trace_name: StaticString,
](
    outputs: TensorTuple[*Outs],
    outputs_residual: TensorTuple[*OutResiduals],
    inputs: TensorTuple[*Ins],
    signal_buffers: TensorTuple[*Sigs],
    residuals: TensorTuple[*Residuals],
    gammas1: TensorTuple[*Gammas1],
    gammas2: TensorTuple[*Gammas2],
    scales: TensorTuple[*Scales],
    dev_ctxs_input: DeviceContextArray[_, _],
) raises:
    """Checks the operands of either composite and runs it on every rank."""
    comptime dtype = Ins[0].dtype
    comptime rank = Ins[0].rank
    comptime num_devices = len(Ins)
    comptime assert (
        dtype == .float16 or dtype == .bfloat16
    ), "allreduce_rms_norm on dragonfly: only float16/bfloat16 are supported"
    comptime assert len(Sigs) == num_devices, (
        "expected allreduce inputs and signal buffers to have the same number"
        " of elements"
    )
    comptime for i in range(num_devices):
        comptime assert Outs[i].dtype == dtype, "unexpected outputs dtype"
        comptime assert Outs[i].rank == rank, "unexpected outputs rank"
        comptime assert (
            OutResiduals[i].dtype == dtype
        ), "unexpected outputs_residual dtype"
        comptime assert (
            OutResiduals[i].rank == rank
        ), "unexpected outputs_residual rank"
        comptime assert Ins[i].dtype == dtype, "unexpected inputs dtype"
        comptime assert Ins[i].rank == rank, "unexpected inputs rank"
        comptime assert (
            Sigs[i].dtype == DType.uint8
        ), "unexpected signal_buffers dtype"
        comptime assert Sigs[i].rank == 1, "unexpected signal_buffers rank"
        comptime assert (
            Residuals[i].dtype == dtype
        ), "unexpected residuals dtype"
        comptime assert Residuals[i].rank == rank, "unexpected residuals rank"
        comptime assert Gammas1[i].dtype == dtype, "unexpected gamma dtype"
        comptime assert Gammas1[i].rank == 1, "unexpected gamma rank"
        comptime assert Gammas2[i].dtype == dtype, "unexpected gamma dtype"
        comptime assert Gammas2[i].rank == 1, "unexpected gamma rank"
        comptime if has_scale:
            comptime assert Scales[i].dtype == dtype, "unexpected scale dtype"

    var dev_ctxs = DeviceContextArray(
        dev_ctxs_input.filter_gpu_contexts[num_devices]()
    )
    var cols = Int(inputs[0].shape()[rank - 1].value())
    var rows = Int(inputs[0].shape().product()) // cols
    # Every rank's operands are addressed with the rows and cols of rank 0.
    comptime for i in range(num_devices):
        if (
            inputs[i].shape() != inputs[0].shape()
            or outputs[i].shape() != inputs[0].shape()
            or outputs_residual[i].shape() != inputs[0].shape()
            or residuals[i].shape() != inputs[0].shape()
        ):
            raise Error(
                t"{trace_name} on dragonfly: every input, output, and residual"
                t" must have the shape of the first input"
            )
        if (
            Int(gammas1[i].shape()[0].value()) != cols
            or Int(gammas2[i].shape()[0].value()) != cols
        ):
            raise Error(
                t"{trace_name} on dragonfly: each gamma must hold one element"
                t" per column"
            )

    comptime Ptrs = Array[_ElemPtr[dtype], num_devices]
    var in_ptrs = Ptrs(
        fill_with_unrolled=lambda [i](): _elem_ptr[dtype](inputs[i])
    )
    var out_ptrs = Ptrs(
        fill_with_unrolled=lambda [i](): _elem_ptr[dtype](outputs[i])
    )
    var residual_out_ptrs = Ptrs(
        fill_with_unrolled=lambda [i](): _elem_ptr[dtype](outputs_residual[i])
    )
    var residual_ptrs = Ptrs(
        fill_with_unrolled=lambda [i](): _elem_ptr[dtype](residuals[i])
    )
    var gamma1_ptrs = Ptrs(
        fill_with_unrolled=lambda [i](): _elem_ptr[dtype](gammas1[i])
    )
    var gamma2_ptrs = Ptrs(
        fill_with_unrolled=lambda [i](): _elem_ptr[dtype](gammas2[i])
    )
    # Without a scale, the kernels never read the scale operand.
    var scale_ptrs = gamma1_ptrs.copy()
    comptime if has_scale:
        comptime for i in range(num_devices):
            if Int(scales[i].shape().product()) != 1:
                raise Error(
                    t"{trace_name} on dragonfly:"
                    t" the scale must hold one element"
                )
            scale_ptrs[i] = _elem_ptr[dtype](scales[i])

    # An empty tensor has no device memory for the kernels to use, and no row
    # to normalize.
    if rows == 0:
        return

    _allreduce_norm_chain[
        dtype,
        has_scale=has_scale,
        epsilon1=epsilon1,
        epsilon2=epsilon2,
        weight_offset=weight_offset,
        multiply_before_cast=multiply_before_cast,
        trace_name=trace_name,
    ](
        in_ptrs,
        out_ptrs,
        residual_out_ptrs,
        residual_ptrs,
        gamma1_ptrs,
        gamma2_ptrs,
        scale_ptrs,
        rows,
        cols,
        dev_ctxs,
    )


@extensibility.register(
    "mo.composite.distributed.allreduce_rms_norm_fused_residual_add", DRAGONFLY
)
struct DistributedAllReduceRMSNormFusedResidualAdd:
    @staticmethod
    def execute[
        Outs: TypeList[Trait=Output & Tensor, ...],
        OutResiduals: TypeList[Trait=Output & Tensor, ...],
        Ins: TypeList[Trait=Input & Tensor, ...],
        Sigs: TypeList[Trait=MutableInput & Tensor, ...],
        Residuals: TypeList[Trait=Input & Tensor, ...],
        Gammas1: TypeList[Trait=Input & Tensor, ...],
        Gammas2: TypeList[Trait=Input & Tensor, ...],
        //,
        _trace_name: StaticString,
        epsilon1: Float32,
        epsilon2: Float32,
        weight_offset: Float32,
        multiply_before_cast: Bool = True,
    ](
        outputs: TensorTuple[*Outs],
        outputs_residual: TensorTuple[*OutResiduals],
        inputs: TensorTuple[*Ins],
        signal_buffers: TensorTuple[*Sigs],
        residuals: TensorTuple[*Residuals],
        gammas1: TensorTuple[*Gammas1],
        gammas2: TensorTuple[*Gammas2],
        dev_ctxs_input: DeviceContextArray[_, _],
    ) raises:
        """Allreduces, then runs the sandwich norm on each rank.

        Parameters:
            _trace_name: The trace name, unused.
            epsilon1: Epsilon of the norm after the reduction.
            epsilon2: Epsilon of the norm of the residual stream.
            weight_offset: Weight offset of both norms.
            multiply_before_cast: Whether gamma is applied before the cast to
                the activation dtype, as in `mo.composite.reduce.rms_norm`.

        Args:
            outputs: Per-device `rms_norm(outputs_residual, gammas2)`.
            outputs_residual: Per-device
                `rms_norm(allreduce(inputs), gammas1) + residuals`.
            inputs: Per-device partial sums to reduce.
            signal_buffers: GPU peer-to-peer scratch, unused on dragonfly.
            residuals: Per-device residual stream.
            gammas1: Per-device weights of the norm after the reduction.
            gammas2: Per-device weights of the norm of the residual stream.
            dev_ctxs_input: Device contexts for the participating devices.
        """
        _execute[
            has_scale=False,
            epsilon1=epsilon1,
            epsilon2=epsilon2,
            weight_offset=weight_offset,
            multiply_before_cast=multiply_before_cast,
            trace_name="allreduce_rms_norm_fused_residual_add",
        ](
            outputs,
            outputs_residual,
            inputs,
            signal_buffers,
            residuals,
            gammas1,
            gammas2,
            gammas1,
            dev_ctxs_input,
        )


@extensibility.register(
    "mo.composite.distributed.allreduce_rms_norm_fused_scaled_residual_add",
    DRAGONFLY,
)
struct DistributedAllReduceRMSNormFusedScaledResidualAdd:
    @staticmethod
    def execute[
        Outs: TypeList[Trait=Output & Tensor, ...],
        OutResiduals: TypeList[Trait=Output & Tensor, ...],
        Ins: TypeList[Trait=Input & Tensor, ...],
        Sigs: TypeList[Trait=MutableInput & Tensor, ...],
        Residuals: TypeList[Trait=Input & Tensor, ...],
        Gammas1: TypeList[Trait=Input & Tensor, ...],
        Gammas2: TypeList[Trait=Input & Tensor, ...],
        Scales: TypeList[Trait=Input & Tensor, ...],
        //,
        _trace_name: StaticString,
        epsilon1: Float32,
        epsilon2: Float32,
        weight_offset: Float32,
        multiply_before_cast: Bool = True,
    ](
        outputs: TensorTuple[*Outs],
        outputs_residual: TensorTuple[*OutResiduals],
        inputs: TensorTuple[*Ins],
        signal_buffers: TensorTuple[*Sigs],
        residuals: TensorTuple[*Residuals],
        gammas1: TensorTuple[*Gammas1],
        gammas2: TensorTuple[*Gammas2],
        scales: TensorTuple[*Scales],
        dev_ctxs_input: DeviceContextArray[_, _],
    ) raises:
        """Allreduces, then runs the scaled sandwich norm on each rank.

        Parameters:
            _trace_name: The trace name, unused.
            epsilon1: Epsilon of the norm after the reduction.
            epsilon2: Epsilon of the norm of the residual stream.
            weight_offset: Weight offset of both norms.
            multiply_before_cast: Whether gamma is applied before the cast to
                the activation dtype, as in `mo.composite.reduce.rms_norm`.

        Args:
            outputs: Per-device `rms_norm(outputs_residual, gammas2)`.
            outputs_residual: Per-device
                `(rms_norm(allreduce(inputs), gammas1) + residuals) * scales`.
            inputs: Per-device partial sums to reduce.
            signal_buffers: GPU peer-to-peer scratch, unused on dragonfly.
            residuals: Per-device residual stream.
            gammas1: Per-device weights of the norm after the reduction.
            gammas2: Per-device weights of the norm of the residual stream.
            scales: Per-device one-element scales.
            dev_ctxs_input: Device contexts for the participating devices.
        """
        _execute[
            has_scale=True,
            epsilon1=epsilon1,
            epsilon2=epsilon2,
            weight_offset=weight_offset,
            multiply_before_cast=multiply_before_cast,
            trace_name="allreduce_rms_norm_fused_scaled_residual_add",
        ](
            outputs,
            outputs_residual,
            inputs,
            signal_buffers,
            residuals,
            gammas1,
            gammas2,
            scales,
            dev_ctxs_input,
        )
