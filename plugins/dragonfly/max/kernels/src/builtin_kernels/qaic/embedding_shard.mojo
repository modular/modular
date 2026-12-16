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
"""One vocab shard's rows of a scaled word embedding, gathered on device.

`dragonfly.scaled_embedding_shard` gives every token inside this device's shard of
the table its row times the embedding scale, and every other token zeros, so a
sum over the devices' outputs is the embedding, as the masked lookup of
`max.nn.VocabParallelEmbedding` gives. Done on the host instead, the lookup
put a device-to-host copy of the token ids, which waits for the previous
step, between every two decode steps.

A shard is hundreds of MB to over a GB. Mapped at launch, it crowds the layer
launches' weights out of the cores' address windows, and remapping it costs
far more than the lookup. The launch defers its mapping instead: for a few
tokens, as in decode, the core a token falls to maps just that token's row;
for more, each core maps the shard once.
"""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable

from max.gpu.host import DeviceContext

from qaic_max.host.qaic import (
    QAIC_DEV_BUF_DEFERRED_MAP,
    QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    QAicJitScalarArg,
    qaic_get_jit_buffer,
    qaic_launch,
)

from qaic_std.qshim import qshim_mmap, qshim_unmap
from qaic_std.sync import sync_hvx_threads
from qaic_std.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
    num_hvx_threads,
)
from qaic_max.target import NPU_ALL_THREADS
from qaic_std.vtcm import VTCMAllocator
from std.memory import bitcast
from std.os import abort
from std.sys import size_of

from ._device import DRAGONFLY
from .qshmem_allreduce import _ar_desc
from .utils import DRAGONFLY_NUM_CORES

comptime _THREADS: Int = num_hvx_threads()
comptime _VEC: Int = HVX_VECTOR_SIZE // size_of[Float16]()
comptime _NPTR: Int = 3
comptime _NINTS: Int = 4
comptime _NARGS: Int = _NPTR + _NINTS + 1


comptime _MAP_ALIGN: Int = 1 << 16
"""Granule a mapping starts on, within the descriptor's range (`qshim_mmap`
offsets count from the descriptor's start)."""
comptime _ROW_MAP_MAX_TOKENS: Int = 16
"""Up to this many tokens, each row is mapped on its own; past it, mapping the
whole shard once per core is cheaper than a mapping per token."""


@always_inline
def _map(
    handle: Pointer[UInt8, MutUnsafeAnyOrigin], start: Int, length: Int
) -> Optional[Pointer[UInt8, MutAnyOrigin]]:
    """Maps `[start, start + length)` of the buffer `handle` names, from an
    aligned offset; the bytes at `start` sit `start % _MAP_ALIGN` in. Returns
    `None` if the mapping fails."""
    var base = start // _MAP_ALIGN * _MAP_ALIGN
    var status: UInt32 = 0
    var mapped = qshim_mmap(
        handle,
        UInt64(base),
        UInt32(start + length - base),
        0,
        Pointer(to=status),
    )
    if status != 0:
        return None
    return mapped


@always_inline
def _rows_one_by_one(
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    tokens: Pointer[Int64, MutUnsafeAnyOrigin],
    handle: Pointer[UInt8, MutUnsafeAnyOrigin],
    n_tokens: Int,
    vocab_start: Int,
    shard_rows: Int,
    hidden: Int,
    scale: Float32,
    core: Int,
    cores: Int,
):
    """The core's tokens, each row mapped on its own. A row is a few KB, so
    one thread copies it."""
    var row_bytes = hidden * size_of[Float16]()
    for i in range(core, n_tokens, cores):
        var dst = output.unsafe_offset(i * hidden)
        var local = Int(tokens[i]) - vocab_start
        if local < 0 or local >= shard_rows:
            _zero_row(dst, hidden, 0, _VEC)
            continue
        var start = local * row_bytes
        guard case .some(mapped) = _map(handle, start, row_bytes) else:
            abort("embedding row mapping failed")
        _scale_row(
            dst,
            mapped.unsafe_offset(start % _MAP_ALIGN).unsafe_bitcast[Float16](),
            hidden,
            scale,
            0,
            _VEC,
        )
        qshim_unmap(mapped)


@always_inline
def _scale_row(
    dst: Pointer[Float16, MutUnsafeAnyOrigin],
    src: Pointer[Float16, MutAnyOrigin],
    hidden: Int,
    scale: Float32,
    first: Int,
    stride: Int,
):
    for k in range(first, hidden, stride):
        var v = src.unsafe_load[width=_VEC](k).cast[DType.float32]() * scale
        dst.unsafe_store[width=_VEC](k, v.cast[DType.float16]())


@always_inline
def _zero_row(
    dst: Pointer[Float16, MutUnsafeAnyOrigin],
    hidden: Int,
    first: Int,
    stride: Int,
):
    for k in range(first, hidden, stride):
        dst.unsafe_store[width=_VEC](k, SIMD[DType.float16, _VEC](0))


@inline(.never)
def scaled_embedding_shard_kernel(
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    tokens: Pointer[Int64, MutUnsafeAnyOrigin],
    table: Pointer[Float16, MutUnsafeAnyOrigin],
    n_tokens: Int,
    vocab_start: Int,
    shard_rows: Int,
    hidden: Int,
    scale: Float32,
):
    """Writes each token's row, scaled in fp32 and rounded once to fp16 (the
    fp16 product), or zeros for a token outside the shard. Token `i` falls to
    core `i % cores`. `table` is the shard's buffer handle, not an address:
    the launch defers its mapping. `hidden` is a vector multiple."""
    var thread_id = Int(npu_thread_idx())
    if thread_id >= _THREADS:
        return
    var core = Int(npu_core_idx())
    var cores = Int(npu_num_cores())
    var row_bytes = hidden * size_of[Float16]()
    var handle = table.unsafe_bitcast[UInt8]()

    if n_tokens <= _ROW_MAP_MAX_TOKENS:
        if thread_id == 0:
            _rows_one_by_one(
                output,
                tokens,
                handle,
                n_tokens,
                vocab_start,
                shard_rows,
                hidden,
                scale,
                core,
                cores,
            )
        return

    # Thread 0 maps the shard and hands the address to the core's other
    # threads through VTCM; if the shard does not map, it maps row by row.
    var vtcm = VTCMAllocator()
    var slot = vtcm.alloc(HVX_VECTOR_SIZE).unsafe_bitcast[UInt64]()
    if thread_id == 0:
        match _map(handle, 0, shard_rows * row_bytes):
            case .some(mapped):
                slot[0] = UInt64(Int(mapped))
            case .none:
                slot[0] = 0
    sync_hvx_threads(UInt32(thread_id))
    if slot[0] == 0:
        if thread_id == 0:
            _rows_one_by_one(
                output,
                tokens,
                handle,
                n_tokens,
                vocab_start,
                shard_rows,
                hidden,
                scale,
                core,
                cores,
            )
        return
    var mapped = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(slot[0]))
    for i in range(core, n_tokens, cores):
        var dst = output.unsafe_offset(i * hidden)
        var local = Int(tokens[i]) - vocab_start
        if local < 0 or local >= shard_rows:
            _zero_row(dst, hidden, thread_id * _VEC, _THREADS * _VEC)
        else:
            _scale_row(
                dst,
                mapped.unsafe_offset(local * row_bytes).unsafe_bitcast[
                    Float16
                ](),
                hidden,
                scale,
                thread_id * _VEC,
                _THREADS * _VEC,
            )
    sync_hvx_threads(UInt32(thread_id))
    if thread_id == 0:
        qshim_unmap(mapped)


def scaled_embedding_shard_launch(
    ctx: DeviceContext,
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    tokens: Pointer[Int64, MutUnsafeAnyOrigin],
    table: Pointer[Float16, MutUnsafeAnyOrigin],
    n_tokens: Int,
    vocab_start: Int,
    shard_rows: Int,
    hidden: Int,
    scale: Float32,
) raises:
    """Enqueues `scaled_embedding_shard_kernel` on every core, with `table`
    (a `[shard_rows, hidden]` fp16 shard) passed unmapped."""
    if n_tokens == 0:
        return
    if hidden % _VEC != 0:
        raise Error(
            "dragonfly.scaled_embedding_shard: hidden must be a multiple of "
            + String(_VEC)
        )
    var ob = qaic_get_jit_buffer(ctx, output.unsafe_bitcast[NoneType]())
    var tb = qaic_get_jit_buffer(ctx, tokens.unsafe_bitcast[NoneType]())
    var wb = qaic_get_jit_buffer(ctx, table.unsafe_bitcast[NoneType]())
    var row_bytes = hidden * size_of[Float16]()
    # Byte offsets into the shard are device `Int`s, which are 32-bit.
    if shard_rows * row_bytes >= 1 << 31:
        raise Error(
            "dragonfly.scaled_embedding_shard: the shard exceeds what one"
            " mapping covers"
        )

    # The ints and the scale ride inline: the recorder bakes their bytes into
    # the command buffer, and their descriptor slots are placeholders it never
    # reads.
    var ints: List[Int] = [n_tokens, vocab_start, shard_rows, hidden]
    var scale_h: List[Float32] = [scale]
    var scalars = List(length=_NARGS, fill=QAicJitScalarArg(0, 0))
    for i in range(_NINTS):
        scalars[_NPTR + i] = QAicJitScalarArg(
            UInt64(Int(ints.unsafe_ptr().unsafe_offset(i))),
            UInt32(size_of[Int]()),
        )
    scalars[_NARGS - 1] = QAicJitScalarArg(
        UInt64(Int(scale_h.unsafe_ptr())), UInt32(size_of[Float32]())
    )
    var table_desc = _ar_desc(
        wb[0],
        wb[1],
        UInt64(shard_rows * row_bytes),
        QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    )
    table_desc.map_rule = QAIC_DEV_BUF_DEFERRED_MAP
    var descs = List(
        length=_NARGS * DRAGONFLY_NUM_CORES,
        fill=_ar_desc(
            ob[0], UInt64(0), UInt64(0), QAIC_DEV_BUF_RESIDENT_CMD_BUF
        ),
    )
    for c in range(DRAGONFLY_NUM_CORES):
        var b = c * _NARGS
        descs[b + 0] = _ar_desc(
            ob[0],
            ob[1],
            UInt64(n_tokens * row_bytes),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
        descs[b + 1] = _ar_desc(
            tb[0],
            tb[1],
            UInt64(n_tokens * size_of[Int64]()),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
        descs[b + 2] = table_desc
    qaic_launch[scaled_embedding_shard_kernel](
        ctx,
        descs.unsafe_ptr(),
        _NARGS,
        DRAGONFLY_NUM_CORES,
        UInt32(NPU_ALL_THREADS),
        scalar_args=scalars,
    )
    # The launch reads these lists only through their addresses; keep them
    # alive past the launch.
    _ = scale_h^
    _ = ints^


@extensibility.register("dragonfly.scaled_embedding_shard", DRAGONFLY)
struct ScaledEmbeddingShard:
    """`output[i] = scale * table[tokens[i] - vocab_start]` for a token in
    `[vocab_start, vocab_start + rows(table))`, zeros otherwise. `scale_bits`
    is the scale's fp16 bit pattern, since an op parameter cannot be a
    float."""

    @staticmethod
    def execute[
        vocab_start: Int,
        scale_bits: Int,
    ](
        output: Some[Output & Tensor],
        tokens: Some[Input & Tensor],
        table: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(tokens), TileTensorable)
        comptime assert conforms_to(type_of(table), TileTensorable)
        comptime assert type_of(output).dtype == DType.float16
        comptime assert type_of(output).rank == 2
        comptime assert type_of(tokens).dtype == DType.int64
        comptime assert type_of(tokens).rank == 1
        comptime assert type_of(table).dtype == DType.float16
        comptime assert type_of(table).rank == 2
        if Int(output.shape()[1].value()) != Int(table.shape()[1].value()):
            raise Error(
                "dragonfly.scaled_embedding_shard: output and table widths"
                " differ"
            )
        scaled_embedding_shard_launch(
            ctx,
            output.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            tokens.to_tile_tensor[DType.int64]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            table.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            Int(tokens.shape()[0].value()),
            vocab_start,
            Int(table.shape()[0].value()),
            Int(table.shape()[1].value()),
            bitcast[DType.float16](UInt16(scale_bits)).cast[DType.float32](),
        )
