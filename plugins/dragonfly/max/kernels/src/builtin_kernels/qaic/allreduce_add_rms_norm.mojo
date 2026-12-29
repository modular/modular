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
"""Dragonfly `mo.composite.distributed.allreduce_add_rms_norm_quant_fp8`.

The graph compiler fuses `allreduce.sum -> add(residual, .) -> rms_norm` into
this composite on every GPU-labelled target, so Dragonfly must register it whenever
a model feeds an allreduce into a residual add and a norm. The builtin lowers
to a GPU peer-to-peer Signal kernel; here it is two steps per rank:

1. Allreduce `inputs` into `outputs_residual` through the same QCCL/qshmem path
   as `mo.distributed.allreduce.sum`.
2. One row-local kernel computes `outputs_residual += residuals` in place and
   writes `outputs = rms_norm(outputs_residual)`.

Only the no-quantize form (`output_type == dtype`) is supported. The fusion
emits it when no `mo.composite.quantize_dynamic_scaled_fp8` follows the norm, and
`outputs_scales` is then a placeholder the op contract never reads.
"""

import extensibility
from max.gpu.host import DeviceContextArray

from extensibility import (
    Input,
    MutableInput,
    Output,
    Tensor,
    TensorTuple,
    TileTensorable,
)

from ._device import DRAGONFLY
from .allreduce import allreduce_sum
from .qccl_comms import _graph_collective_fits, _launch_per_device
from .rms_norm import residual_add_rms_norm
from .utils import DRAGONFLY_NUM_CORES, memcopy


@extensibility.register(
    "mo.composite.distributed.allreduce_add_rms_norm_quant_fp8", DRAGONFLY
)
struct DistributedAllReduceAddRMSNormQuantFP8:
    @staticmethod
    def execute[
        Outs: TypeList[Trait=Output & Tensor, ...],
        OutScales: TypeList[Trait=Output & Tensor, ...],
        OutResiduals: TypeList[Trait=Output & Tensor, ...],
        Ins: TypeList[Trait=Input & Tensor, ...],
        Sigs: TypeList[Trait=MutableInput & Tensor, ...],
        Residuals: TypeList[Trait=Input & Tensor, ...],
        Gammas: TypeList[Trait=Input & Tensor, ...],
        ScalesUb: TypeList[Trait=Input & Tensor, ...],
        //,
        _trace_name: StaticString,
        epsilon: Float32,
        weight_offset: Float32,
        multiply_before_cast: Bool,
    ](
        outputs: TensorTuple[*Outs],
        outputs_scales: TensorTuple[*OutScales],
        outputs_residual: TensorTuple[*OutResiduals],
        inputs: TensorTuple[*Ins],
        signal_buffers: TensorTuple[*Sigs],
        residuals: TensorTuple[*Residuals],
        gammas: TensorTuple[*Gammas],
        scales_ub: TensorTuple[*ScalesUb],
        dev_ctxs_input: DeviceContextArray[_, _],
    ) raises:
        """Allreduces, adds the residual, and RMS-normalizes on each rank.

        Parameters:
            _trace_name: Trace name for profiling.
            epsilon: RMSNorm epsilon, shared by every rank.
            weight_offset: RMSNorm weight offset, shared by every rank.
            multiply_before_cast: Whether gamma is applied before the cast to
                `dtype`, as in `mo.composite.reduce.rms_norm`.

        Args:
            outputs: Per-device normalized output.
            outputs_scales: Per-device FP8 scales (unwritten: no-quantize only).
            outputs_residual: Per-device `allreduce(inputs) + residuals`.
            inputs: Per-device partial sums to reduce.
            signal_buffers: GPU-P2P scratch (unused on Dragonfly).
            residuals: Per-device residual stream added after the reduction.
            gammas: Per-device RMSNorm weights.
            scales_ub: Per-device FP8 scale upper bounds (unused).
            dev_ctxs_input: Device contexts, including the host contexts of
                the scalar operands.
        """
        comptime dtype = Ins[0].dtype
        comptime output_type = Outs[0].dtype
        comptime rank = Ins[0].rank
        comptime for i in range(len(Outs)):
            comptime assert (
                Outs[i].dtype == output_type
            ), "unexpected outputs dtype"
            comptime assert Outs[i].rank == rank, "unexpected outputs rank"
        comptime for i in range(len(OutScales)):
            comptime assert (
                OutScales[i].dtype == OutScales[0].dtype
            ), "unexpected outputs_scales dtype"
            comptime assert (
                OutScales[i].rank == rank
            ), "unexpected outputs_scales rank"
        comptime for i in range(len(OutResiduals)):
            comptime assert (
                OutResiduals[i].dtype == dtype
            ), "unexpected outputs_residual dtype"
            comptime assert (
                OutResiduals[i].rank == rank
            ), "unexpected outputs_residual rank"
        comptime for i in range(len(Ins)):
            comptime assert Ins[i].dtype == dtype, "unexpected inputs dtype"
            comptime assert Ins[i].rank == rank, "unexpected inputs rank"
        comptime for i in range(len(Sigs)):
            comptime assert (
                Sigs[i].dtype == DType.uint8
            ), "unexpected signal_buffers dtype"
            comptime assert Sigs[i].rank == 1, "unexpected signal_buffers rank"
        comptime for i in range(len(Residuals)):
            comptime assert (
                Residuals[i].dtype == dtype
            ), "unexpected residuals dtype"
            comptime assert (
                Residuals[i].rank == rank
            ), "unexpected residuals rank"
        comptime for i in range(len(Gammas)):
            comptime assert Gammas[i].dtype == dtype, "unexpected gammas dtype"
            comptime assert Gammas[i].rank == 1, "unexpected gammas rank"
        comptime for i in range(len(ScalesUb)):
            comptime assert (
                ScalesUb[i].dtype == DType.float32
            ), "unexpected scales_ub dtype"
        comptime num_devices = len(Ins)
        comptime assert len(Sigs) == num_devices, (
            "expected allreduce inputs and signal buffers to have"
            " the same number of elements"
        )
        comptime assert _graph_collective_fits(num_devices), (
            "allreduce_add_rms_norm on dragonfly: at most 8 ranks on aic100 and"
            " 16 on aic200, or a rank count that splits into two levels of at"
            " most that many"
        )
        comptime assert dtype == .float16 or dtype == .bfloat16, (
            "allreduce_add_rms_norm on dragonfly: only float16/bfloat16 are"
            " supported"
        )
        comptime assert output_type == dtype, (
            "allreduce_add_rms_norm on dragonfly: the FP8-quantizing form is"
            " not implemented"
        )

        # The host-resident `scales_ub` operands bring CPU contexts along; every
        # per-rank step below indexes contexts by rank.
        var dev_ctxs = DeviceContextArray(
            dev_ctxs_input.filter_gpu_contexts[num_devices]()
        )

        var cols = Int(inputs[0].shape()[rank - 1].value())
        var rows = Int(inputs[0].shape().product()) // cols
        # An empty tensor has no device memory for the kernels to use, and no
        # row to normalize.
        if rows == 0:
            return

        comptime ElemPtr = Pointer[Scalar[dtype], MutUnsafeAnyOrigin]
        comptime RawPtr = Pointer[NoneType, MutAnyOrigin]

        def make_in_ptr[i: Int]() {imm inputs} -> RawPtr:
            comptime assert conforms_to(type_of(inputs[i]), TileTensorable)
            return (
                inputs[i]
                .to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_bitcast[NoneType]()
            )

        def make_reduced_ptr[i: Int]() {imm outputs_residual} -> RawPtr:
            comptime assert conforms_to(
                type_of(outputs_residual[i]), TileTensorable
            )
            return (
                outputs_residual[i]
                .to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_bitcast[NoneType]()
            )

        def make_out_ptr[i: Int]() {imm outputs} -> ElemPtr:
            comptime assert conforms_to(type_of(outputs[i]), TileTensorable)
            return (
                outputs[i]
                .to_tile_tensor[output_type]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_bitcast[Scalar[dtype]]()
            )

        def make_residual_out_ptr[i: Int]() {imm outputs_residual} -> ElemPtr:
            comptime assert conforms_to(
                type_of(outputs_residual[i]), TileTensorable
            )
            return (
                outputs_residual[i]
                .to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
            )

        def make_residual_ptr[i: Int]() {imm residuals} -> ElemPtr:
            comptime assert conforms_to(type_of(residuals[i]), TileTensorable)
            return (
                residuals[i]
                .to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
            )

        def make_gamma_ptr[i: Int]() {imm gammas} -> ElemPtr:
            comptime assert conforms_to(type_of(gammas[i]), TileTensorable)
            return (
                gammas[i]
                .to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
            )

        var in_ptrs = Array[RawPtr, num_devices](fill_with_unrolled=make_in_ptr)
        var reduced_ptrs = Array[RawPtr, num_devices](
            fill_with_unrolled=make_reduced_ptr
        )
        var counts = Array[Int, num_devices](
            fill_with_unrolled=lambda [i](): Int(inputs[i].shape().product())
        )
        var out_ptrs = Array[ElemPtr, num_devices](
            fill_with_unrolled=make_out_ptr
        )
        var residual_out_ptrs = Array[ElemPtr, num_devices](
            fill_with_unrolled=make_residual_out_ptr
        )
        var residual_ptrs = Array[ElemPtr, num_devices](
            fill_with_unrolled=make_residual_ptr
        )
        var gamma_ptrs = Array[ElemPtr, num_devices](
            fill_with_unrolled=make_gamma_ptr
        )

        comptime if num_devices == 1:
            comptime assert conforms_to(type_of(inputs[0]), TileTensorable)
            memcopy(
                inputs[0]
                .to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                residual_out_ptrs[0],
                counts[0],
                dev_ctxs[0],
            )
        else:
            allreduce_sum[dtype](in_ptrs, reduced_ptrs, counts, dev_ctxs)

        @inline(.always)
        @__allow_legacy_any_origin_fields
        def launch_norm[
            index: Int
        ]() raises {
            imm out_ptrs,
            imm residual_out_ptrs,
            imm residual_ptrs,
            imm gamma_ptrs,
            imm rows,
            imm cols,
            imm dev_ctxs,
        }:
            residual_add_rms_norm[
                num_cores=DRAGONFLY_NUM_CORES,
                multiply_before_cast=multiply_before_cast,
            ](
                out_ptrs[index],
                residual_out_ptrs[index],
                residual_out_ptrs[index],
                residual_ptrs[index],
                gamma_ptrs[index],
                rows,
                cols,
                epsilon,
                weight_offset.cast[dtype](),
                dev_ctxs[index],
            )

        _launch_per_device[num_devices](
            launch_norm, dev_ctxs, "allreduce_add_rms_norm"
        )
