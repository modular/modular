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
"""Dragonfly `mo.distributed.broadcast` registration backed by QCCL.

The builtin broadcast lowers to a GPU peer-to-peer kernel that doesn't run on
QAIC. Registering the same op name here makes the overlay win for the QAIC
target and routes the broadcast through `qccl_broadcast`: the `root` rank sends
its single `input`, every rank receives a copy into its own output.

Unlike allreduce there's one `input` tensor (it lives on the `root` device), not
one per device. `qccl_broadcast` still takes a per-rank `src_buf`, but only the
root's is read -- peers pass their own (already-registered) output buffer as the
ignored source. The shared per-process communicator cache (`qccl_comms`) is
reused, so an allreduce and a broadcast over the same devices share comms.
"""

import extensibility
from max.gpu.host import DeviceContextArray
from max._driver.max_license.device_context_dispatch.backend_selection import (
    HAL_DEVICE_CONTEXT,
)
from std.sys.info import size_of

from extensibility import (
    Input,
    MutableInput,
    Output,
    Tensor,
    TensorTuple,
    TileTensorable,
)

from qaic_max.host.qccl import (
    QAIC_SEM_CHK_GE,
    QAIC_SEM_OP_INC,
    QCCL_DTYPE_BFLOAT16,
    QCCL_DTYPE_FLOAT16,
    QCCL_DTYPE_INT32_I,
    QCCL_DTYPE_INT64_I,
    QAicSemaphoreSignal,
    QAicSemaphoreSignalList,
    QAicSemaphoreWaitList,
    qaic_jit_semaphore_create,
    qaic_jit_semaphore_free,
    qaic_jit_semaphore_wait,
    qccl_broadcast,
)
from qaic_max.host.qaic import (
    qaic_create_jit_stream,
    qaic_get_jit_buffer,
    qaic_get_jit_device,
    qaic_release_jit_stream,
)

from ._device import DRAGONFLY
from .hal_collectives import hal_broadcast
from .qccl_comms import _QCCL_MAX_RANKS, _launch_per_rank, _qccl_comm_for_rank
from .utils import memcopy


# ===-----------------------------------------------------------------------===#
# Registration
# ===-----------------------------------------------------------------------===#


@extensibility.register("mo.distributed.broadcast", DRAGONFLY)
struct DistributedBroadcast:
    @staticmethod
    def execute[
        Outs: TypeList[Trait=Output & Tensor, ...],
        Sigs: TypeList[Trait=MutableInput & Tensor, ...],
        //,
        root: Int,
        _trace_name: StaticString,
    ](
        outputs: TensorTuple[*Outs],
        input: Some[Input & Tensor],
        signal_buffers: TensorTuple[*Sigs],
        dev_ctxs_input: DeviceContextArray[_, _],
    ) raises:
        """Broadcasts `input` from the `root` rank to every rank's output.

        Args:
            outputs: Per-device output tensors (each receives the root's data).
            input: Source tensor; resides on the `root` device.
            signal_buffers: GPU-P2P scratch (unused on QAIC; QCCL has its own
                JIT semaphores).
            dev_ctxs_input: Device contexts for the participating devices.
        """
        comptime dtype = Outs[0].dtype
        comptime rank = Outs[0].rank
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert type_of(input).rank == rank
        comptime assert type_of(input).dtype == dtype
        comptime for i in range(len(Outs)):
            comptime assert Outs[i].dtype == dtype, "unexpected outputs dtype"
            comptime assert Outs[i].rank == rank, "unexpected outputs rank"
        comptime for i in range(len(Sigs)):
            comptime assert (
                Sigs[i].dtype == DType.uint8
            ), "unexpected signal_buffers dtype"
            comptime assert Sigs[i].rank == 1, "unexpected signal_buffers rank"
        comptime num_devices = len(Outs)
        comptime assert (
            num_devices <= _QCCL_MAX_RANKS
        ), "mo.distributed.broadcast on QAIC: more ranks than _QCCL_MAX_RANKS"
        comptime assert (
            root >= 0 and root < num_devices
        ), "mo.distributed.broadcast on QAIC: root must be in [0, num_devices)"
        comptime assert (
            dtype == .float16
            or dtype == .bfloat16
            or dtype == .int32
            or dtype == .uint32
            or dtype == .int64
        ), (
            "mo.distributed.broadcast on QAIC: only float16/bfloat16/int32/"
            "uint32/int64 are supported (qccl FLOAT32 bricks the device)"
        )
        comptime qccl_dt: UInt32 = (
            QCCL_DTYPE_FLOAT16 if dtype
            == .float16 else QCCL_DTYPE_BFLOAT16 if dtype
            == .bfloat16 else QCCL_DTYPE_INT32_I if (
                dtype == .int32 or dtype == .uint32
            ) else QCCL_DTYPE_INT64_I
        )
        comptime elem_bytes = size_of[dtype]()

        var count = Int(input.shape().product())

        # An empty tensor has no device allocation for the collective to
        # resolve.
        if count == 0:
            return

        comptime if num_devices == 1:
            # Single-rank broadcast is identity: copy input -> output.
            comptime assert conforms_to(type_of(outputs[0]), TileTensorable)
            memcopy(
                input.to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                outputs[0]
                .to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                count,
                dev_ctxs_input[0],
            )
            return

        # Marshal raw pointers so the per-rank closure captures plain arrays
        # rather than the tensor packs.
        var in_ptr = (
            input.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[NoneType]()
        )
        comptime RawPtr = Pointer[NoneType, MutUnsafeAnyOrigin]

        def make_out_ptr[i: Int]() {imm outputs} -> RawPtr:
            comptime assert conforms_to(type_of(outputs[i]), TileTensorable)
            return (
                outputs[i]
                .to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_bitcast[NoneType]()
            )

        var out_ptrs = Array[RawPtr, num_devices](
            fill_with_unrolled=make_out_ptr
        )

        comptime if HAL_DEVICE_CONTEXT:
            hal_broadcast[dtype, root](in_ptr, out_ptrs, count, dev_ctxs_input)
        else:

            @inline(.always)
            @__allow_legacy_any_origin_fields
            def launch[
                index: Int
            ]() raises {
                imm in_ptr,
                imm out_ptrs,
                imm count,
                imm dev_ctxs_input,
            }:
                var ctx = dev_ctxs_input[index]
                var jit_device = qaic_get_jit_device(ctx)
                var comm = _qccl_comm_for_rank(
                    ctx, jit_device, UInt32(index), UInt32(num_devices)
                )

                var dst_buf, dst_off, _ = qaic_get_jit_buffer(
                    ctx, out_ptrs[index]
                )

                # Only the root's source holds real data; the SDK ignores non-root
                # sources but still wants a registered buffer, so peers reuse their
                # own output buffer (already registered on their context).
                var src_buf = dst_buf
                var src_off = dst_off
                comptime if index == root:
                    var root_buf, root_off, _ = qaic_get_jit_buffer(ctx, in_ptr)
                    src_buf = root_buf
                    src_off = root_off

                # Fence prior work on ctx's main stream before QCCL reads.
                ctx.synchronize()

                var stream = qaic_create_jit_stream(jit_device)
                var done = qaic_jit_semaphore_create(0)
                var signal = QAicSemaphoreSignal(done, QAIC_SEM_OP_INC, 1)
                var signal_list = QAicSemaphoreSignalList(
                    1, Pointer(to=signal).as_unsafe_any_origin()
                )
                var null_wait = Optional[
                    Pointer[QAicSemaphoreWaitList, ImmUnsafeAnyOrigin]
                ]()

                qccl_broadcast(
                    stream,
                    src_buf,
                    src_off // UInt64(elem_bytes),
                    dst_buf,
                    dst_off // UInt64(elem_bytes),
                    qccl_dt,
                    UInt64(count),
                    comm,
                    UInt32(root),
                    null_wait,
                    Pointer(to=signal_list).as_imm().as_unsafe_any_origin(),
                )
                qaic_jit_semaphore_wait(done, QAIC_SEM_CHK_GE, 1)
                qaic_jit_semaphore_free(done)
                qaic_release_jit_stream(stream)

            _launch_per_rank[num_devices](launch, dev_ctxs_input, "broadcast")
