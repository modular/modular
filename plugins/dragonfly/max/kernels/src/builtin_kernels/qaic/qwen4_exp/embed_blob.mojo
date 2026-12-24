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
"""The scaled word embedding of a step's tokens from a whole replicated table,
the token ids read out of the device's packed PLE input."""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable

from max.gpu.host import DeviceContext

from qaic_max.host.qaic import (
    QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    QAicJitScalarArg,
    qaic_launch,
    qaic_get_jit_buffer,
)

from qaic_max.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_thread_idx,
    num_hvx_threads,
    NPU_ALL_THREADS,
)
from std.math import ceildiv
from std.memory import bitcast
from std.sys import size_of

from .._device import DRAGONFLY
from ..qshmem_allreduce import _ar_desc
from ..utils import DRAGONFLY_NUM_CORES

comptime _THREADS: Int = num_hvx_threads()
comptime _VEC: Int = HVX_VECTOR_SIZE // size_of[Float16]()
comptime _ID_BYTES: Int = 4
comptime _NARGS: Int = 10
comptime _SCALAR_ARGS: Int = 3
comptime _NINTS: Int = 6
# `embed_blob_stack_ext_kernel`: the three buffers above, `extra`, and one
# more int (`extra_rows`).
comptime _EXT_NARGS: Int = 12
comptime _EXT_SCALAR_ARGS: Int = 4
comptime _EXT_NINTS: Int = 7


def blob_token_byte(
    blob_rows: Int, row_bytes: Int, n_tokens: Int, heads: Int
) raises -> Int:
    """Byte offset of the first token id in a packed PLE blob of
    `blob_rows x row_bytes` carrying `heads` row ids per token (the layout of
    `pack_ple_inputs(..., tokens=...)`)."""
    var rows_per_token = ceildiv((heads + 1) * _ID_BYTES, row_bytes)
    var id_rows = n_tokens * rows_per_token
    if id_rows > blob_rows:
        raise Error(
            "qwen4_exp.embed_blob_rows: the blob has "
            + String(blob_rows)
            + " rows, fewer than the "
            + String(id_rows)
            + " id rows of "
            + String(n_tokens)
            + " tokens"
        )
    return (blob_rows - id_rows) * row_bytes + n_tokens * heads * _ID_BYTES


@inline(.never)
def embed_blob_rows_kernel(
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    blob: Pointer[UInt8, MutUnsafeAnyOrigin],
    table: Pointer[Float16, MutUnsafeAnyOrigin],
    n_tokens: Int,
    token_byte: Int,
    vocab: Int,
    slice_rows: Int,
    hidden: Int,
    copies: Int,
    scale: Float32,
):
    """Each core's HVX threads copy the rows of the `n_tokens` ids at
    `blob[token_byte:]` that fall in the core's slice of the table, `table`
    mapping only that slice (rows `[core * slice_rows, ...)`)."""
    var thread_id = Int(npu_thread_idx())
    if thread_id >= _THREADS:
        return
    var core = Int(npu_core_idx())
    for i in range(n_tokens):
        # Byte loads: the ids follow the table rows at no particular
        # alignment.
        var p = blob.unsafe_offset(token_byte + i * _ID_BYTES)
        var token = (
            Int(p.unsafe_load())
            | (Int(p.unsafe_offset(1).unsafe_load()) << 8)
            | (Int(p.unsafe_offset(2).unsafe_load()) << 16)
            | (Int(p.unsafe_offset(3).unsafe_load()) << 24)
        )
        var inside = token < vocab
        if (token // slice_rows if inside else 0) != core:
            continue
        var dst = output.unsafe_offset(i * copies * hidden)
        var src = table.unsafe_offset((token - core * slice_rows) * hidden)
        for k in range(thread_id * _VEC, hidden, _THREADS * _VEC):
            var v = SIMD[DType.float32, _VEC](0)
            if inside:
                v = src.unsafe_load[width=_VEC](k).cast[DType.float32]() * scale
            var h = v.cast[DType.float16]()
            for c in range(copies):
                dst.unsafe_store[width=_VEC](c * hidden + k, h)


def embed_blob_rows_launch(
    ctx: DeviceContext,
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    blob: Pointer[UInt8, MutUnsafeAnyOrigin],
    table: Pointer[Float16, MutUnsafeAnyOrigin],
    n_tokens: Int,
    blob_rows: Int,
    row_bytes: Int,
    heads: Int,
    vocab: Int,
    hidden: Int,
    scale: Float32,
    copies: Int = 1,
) raises:
    """Enqueues `embed_blob_rows_kernel` on every core, each core's descriptor
    for `table` (`[vocab, hidden]` fp16) mapping only that core's slice of it
    and every core's for `blob` the whole blob."""
    if n_tokens == 0:
        return
    if copies < 1:
        raise Error("qwen4_exp.embed_blob_rows: copies must be at least 1")
    if hidden % _VEC != 0:
        raise Error(
            "qwen4_exp.embed_blob_rows: hidden must be a multiple of "
            + String(_VEC)
        )
    var token_byte = blob_token_byte(blob_rows, row_bytes, n_tokens, heads)
    var ob = qaic_get_jit_buffer(ctx, output.unsafe_bitcast[NoneType]())
    var bb = qaic_get_jit_buffer(ctx, blob.unsafe_bitcast[NoneType]())
    var wb = qaic_get_jit_buffer(ctx, table.unsafe_bitcast[NoneType]())
    var slice_rows = ceildiv(vocab, DRAGONFLY_NUM_CORES)
    var table_row_bytes = hidden * size_of[Float16]()

    # The ints and the scale ride inline, as in `embedding_shard.mojo`: the
    # recorder bakes their bytes into the command buffer.
    var ints: List[Int] = [
        n_tokens,
        token_byte,
        vocab,
        slice_rows,
        hidden,
        copies,
    ]
    var scale_h: List[Float32] = [scale]
    var scalars = List(length=_NARGS, fill=QAicJitScalarArg(0, 0))
    for i in range(_NINTS):
        scalars[_SCALAR_ARGS + i] = QAicJitScalarArg(
            UInt64(Int(ints.unsafe_ptr().unsafe_offset(i))),
            UInt32(size_of[Int]()),
        )
    scalars[_NARGS - 1] = QAicJitScalarArg(
        UInt64(Int(scale_h.unsafe_ptr())), UInt32(size_of[Float32]())
    )
    var descs = List(
        length=_NARGS * DRAGONFLY_NUM_CORES,
        fill=_ar_desc(
            ob[0], UInt64(0), UInt64(0), QAIC_DEV_BUF_RESIDENT_CMD_BUF
        ),
    )
    for c in range(DRAGONFLY_NUM_CORES):
        var b = c * _NARGS
        var rows = max(min(slice_rows, vocab - c * slice_rows), 0)
        descs[b + 0] = _ar_desc(
            ob[0],
            ob[1],
            UInt64(n_tokens * copies * table_row_bytes),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
        descs[b + 1] = _ar_desc(
            bb[0],
            bb[1],
            UInt64(blob_rows * row_bytes),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
        descs[b + 2] = _ar_desc(
            wb[0],
            wb[1] + UInt64(c * slice_rows * table_row_bytes),
            UInt64(rows * table_row_bytes),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
    qaic_launch[embed_blob_rows_kernel](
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


@extensibility.register("qwen4_exp.embed_blob_rows", DRAGONFLY)
struct EmbedBlobRows:
    """`output[i] = scale * table[token_i]`, `token_i` the `i`-th token id of
    the packed PLE `blob` (`heads` row ids per token ahead of the token ids),
    zeros for an id outside the table."""

    @staticmethod
    def execute[
        heads: Int,
        scale_bits: Int,
    ](
        output: Some[Output & Tensor],
        blob: Some[Input & Tensor],
        table: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(blob), TileTensorable)
        comptime assert conforms_to(type_of(table), TileTensorable)
        comptime assert type_of(output).dtype == DType.float16
        comptime assert type_of(output).rank == 2
        comptime assert type_of(blob).dtype == DType.uint8
        comptime assert type_of(blob).rank == 2
        comptime assert type_of(table).dtype == DType.float16
        comptime assert type_of(table).rank == 2
        comptime assert (
            heads >= 0
        ), "heads is the row ids ahead of the token ids"
        # Zero rows (idle data-parallel replica): nothing to write.
        if Int(output.shape()[0].value()) == 0:
            return
        if Int(output.shape()[1].value()) != Int(table.shape()[1].value()):
            raise Error(
                "qwen4_exp.embed_blob_rows: output and table widths differ"
            )
        embed_blob_rows_launch(
            ctx,
            output.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            blob.to_tile_tensor[DType.uint8]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            table.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            Int(output.shape()[0].value()),
            Int(blob.shape()[0].value()),
            Int(blob.shape()[1].value()),
            heads,
            Int(table.shape()[0].value()),
            Int(table.shape()[1].value()),
            bitcast[DType.float16](UInt16(scale_bits)).cast[DType.float32](),
        )


@extensibility.register("qwen4_exp.embed_blob_stack", DRAGONFLY)
struct EmbedBlobStack:
    """`output[i, c * hidden : (c + 1) * hidden] = scale * table[token_i]` for
    every `c < copies`: `qwen4_exp.embed_blob_rows` writing the decoder's
    stream-major stack of the row directly."""

    @staticmethod
    def execute[
        heads: Int,
        scale_bits: Int,
        copies: Int,
    ](
        output: Some[Output & Tensor],
        blob: Some[Input & Tensor],
        table: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(blob), TileTensorable)
        comptime assert conforms_to(type_of(table), TileTensorable)
        comptime assert type_of(output).dtype == DType.float16
        comptime assert type_of(output).rank == 2
        comptime assert type_of(blob).dtype == DType.uint8
        comptime assert type_of(blob).rank == 2
        comptime assert type_of(table).dtype == DType.float16
        comptime assert type_of(table).rank == 2
        comptime assert (
            heads >= 0
        ), "heads is the row ids ahead of the token ids"
        # Zero rows (idle data-parallel replica): nothing to write.
        if Int(output.shape()[0].value()) == 0:
            return
        comptime assert copies >= 1, "at least one copy of each row"
        if Int(output.shape()[1].value()) != copies * Int(
            table.shape()[1].value()
        ):
            raise Error(
                "qwen4_exp.embed_blob_stack: output width is not copies x"
                " the table width"
            )
        embed_blob_rows_launch(
            ctx,
            output.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            blob.to_tile_tensor[DType.uint8]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            table.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            Int(output.shape()[0].value()),
            Int(blob.shape()[0].value()),
            Int(blob.shape()[1].value()),
            heads,
            Int(table.shape()[0].value()),
            Int(table.shape()[1].value()),
            bitcast[DType.float16](UInt16(scale_bits)).cast[DType.float32](),
            copies,
        )


@inline(.never)
def embed_blob_stack_ext_kernel(
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    blob: Pointer[UInt8, MutUnsafeAnyOrigin],
    table: Pointer[Float16, MutUnsafeAnyOrigin],
    extra: Pointer[Float16, MutUnsafeAnyOrigin],
    n_tokens: Int,
    token_byte: Int,
    vocab: Int,
    slice_rows: Int,
    hidden: Int,
    copies: Int,
    extra_rows: Int,
    scale: Float32,
):
    """`embed_blob_rows_kernel` with the step's image rows as one more operand:
    an id below `vocab` reads its scaled table row from the core that owns
    it."""
    var thread_id = Int(npu_thread_idx())
    if thread_id >= _THREADS:
        return
    var core = Int(npu_core_idx())
    var extra_end = vocab + extra_rows
    for i in range(n_tokens):
        var p = blob.unsafe_offset(token_byte + i * _ID_BYTES)
        var token = (
            Int(p.unsafe_load())
            | (Int(p.unsafe_offset(1).unsafe_load()) << 8)
            | (Int(p.unsafe_offset(2).unsafe_load()) << 16)
            | (Int(p.unsafe_offset(3).unsafe_load()) << 24)
        )
        var in_table = token < vocab
        var in_extra = token >= vocab and token < extra_end
        # The core that writes the row: its table slice's owner, a spread of
        # the extra rows, and core 0 for the zeros.
        var owner = Int(0)
        var offset = Int(0)
        if in_table:
            owner = token // slice_rows
            offset = (token - owner * slice_rows) * hidden
        elif in_extra:
            owner = (token - vocab) % DRAGONFLY_NUM_CORES
            offset = (token - vocab) * hidden
        if owner != core:
            continue
        var dst = output.unsafe_offset(i * copies * hidden)
        for k in range(thread_id * _VEC, hidden, _THREADS * _VEC):
            var v = SIMD[DType.float32, _VEC](0)
            if in_table:
                v = (
                    table.unsafe_load[width=_VEC](offset + k).cast[
                        DType.float32
                    ]()
                    * scale
                )
            elif in_extra:
                v = extra.unsafe_load[width=_VEC](offset + k).cast[
                    DType.float32
                ]()
            var h = v.cast[DType.float16]()
            for c in range(copies):
                dst.unsafe_store[width=_VEC](c * hidden + k, h)


def embed_blob_stack_ext_launch(
    ctx: DeviceContext,
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    blob: Pointer[UInt8, MutUnsafeAnyOrigin],
    table: Pointer[Float16, MutUnsafeAnyOrigin],
    extra: Pointer[Float16, MutUnsafeAnyOrigin],
    n_tokens: Int,
    blob_rows: Int,
    row_bytes: Int,
    heads: Int,
    vocab: Int,
    hidden: Int,
    extra_rows: Int,
    scale: Float32,
    copies: Int,
) raises:
    """Enqueues `embed_blob_stack_ext_kernel` on every core: each core's
    descriptor for `table` (`[vocab, hidden]` fp16) maps only that core's
    slice of it, its descriptors for `blob` and `extra`."""
    if n_tokens == 0:
        return
    if copies < 1:
        raise Error("qwen4_exp.embed_blob_stack_ext: copies must be at least 1")
    if extra_rows < 1:
        raise Error("qwen4_exp.embed_blob_stack_ext: extra has no rows")
    if hidden % _VEC != 0:
        raise Error(
            "qwen4_exp.embed_blob_stack_ext: hidden must be a multiple of "
            + String(_VEC)
        )
    var token_byte = blob_token_byte(blob_rows, row_bytes, n_tokens, heads)
    var ob = qaic_get_jit_buffer(ctx, output.unsafe_bitcast[NoneType]())
    var bb = qaic_get_jit_buffer(ctx, blob.unsafe_bitcast[NoneType]())
    var wb = qaic_get_jit_buffer(ctx, table.unsafe_bitcast[NoneType]())
    var eb = qaic_get_jit_buffer(ctx, extra.unsafe_bitcast[NoneType]())
    var slice_rows = ceildiv(vocab, DRAGONFLY_NUM_CORES)
    var table_row_bytes = hidden * size_of[Float16]()

    var ints: List[Int] = [
        n_tokens,
        token_byte,
        vocab,
        slice_rows,
        hidden,
        copies,
        extra_rows,
    ]
    var scale_h: List[Float32] = [scale]
    var scalars = List(length=_EXT_NARGS, fill=QAicJitScalarArg(0, 0))
    for i in range(_EXT_NINTS):
        scalars[_EXT_SCALAR_ARGS + i] = QAicJitScalarArg(
            UInt64(Int(ints.unsafe_ptr().unsafe_offset(i))),
            UInt32(size_of[Int]()),
        )
    scalars[_EXT_NARGS - 1] = QAicJitScalarArg(
        UInt64(Int(scale_h.unsafe_ptr())), UInt32(size_of[Float32]())
    )
    var descs = List(
        length=_EXT_NARGS * DRAGONFLY_NUM_CORES,
        fill=_ar_desc(
            ob[0], UInt64(0), UInt64(0), QAIC_DEV_BUF_RESIDENT_CMD_BUF
        ),
    )
    for c in range(DRAGONFLY_NUM_CORES):
        var b = c * _EXT_NARGS
        var rows = max(min(slice_rows, vocab - c * slice_rows), 0)
        descs[b + 0] = _ar_desc(
            ob[0],
            ob[1],
            UInt64(n_tokens * copies * table_row_bytes),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
        descs[b + 1] = _ar_desc(
            bb[0],
            bb[1],
            UInt64(blob_rows * row_bytes),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
        descs[b + 2] = _ar_desc(
            wb[0],
            wb[1] + UInt64(c * slice_rows * table_row_bytes),
            UInt64(rows * table_row_bytes),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
        descs[b + 3] = _ar_desc(
            eb[0],
            eb[1],
            UInt64(extra_rows * table_row_bytes),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
    qaic_launch[embed_blob_stack_ext_kernel](
        ctx,
        descs.unsafe_ptr(),
        _EXT_NARGS,
        DRAGONFLY_NUM_CORES,
        UInt32(NPU_ALL_THREADS),
        scalar_args=scalars,
    )
    # The launch reads these lists only through their addresses; keep them
    # alive past the launch.
    _ = scale_h^
    _ = ints^


@extensibility.register("qwen4_exp.embed_blob_stack_ext", DRAGONFLY)
struct EmbedBlobStackExt:
    """`qwen4_exp.embed_blob_stack` with the step's image rows as one more
    operand: `output[i, c * hidden : (c + 1) * hidden]` is `scale *
    table[token_i]` for a token id below the table's row count."""

    @staticmethod
    def execute[
        heads: Int,
        scale_bits: Int,
        copies: Int,
    ](
        output: Some[Output & Tensor],
        blob: Some[Input & Tensor],
        table: Some[Input & Tensor],
        extra: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(blob), TileTensorable)
        comptime assert conforms_to(type_of(table), TileTensorable)
        comptime assert conforms_to(type_of(extra), TileTensorable)
        comptime assert type_of(output).dtype == DType.float16
        comptime assert type_of(output).rank == 2
        comptime assert type_of(blob).dtype == DType.uint8
        comptime assert type_of(blob).rank == 2
        comptime assert type_of(table).dtype == DType.float16
        comptime assert type_of(table).rank == 2
        comptime assert type_of(extra).dtype == DType.float16
        comptime assert type_of(extra).rank == 2
        comptime assert (
            heads >= 0
        ), "heads is the row ids ahead of the token ids"
        # Zero rows (idle data-parallel replica): nothing to write.
        if Int(output.shape()[0].value()) == 0:
            return
        comptime assert copies >= 1, "at least one copy of each row"
        if Int(output.shape()[1].value()) != copies * Int(
            table.shape()[1].value()
        ):
            raise Error(
                "qwen4_exp.embed_blob_stack_ext: output width is not copies x"
                " the table width"
            )
        if Int(extra.shape()[1].value()) != Int(table.shape()[1].value()):
            raise Error(
                "qwen4_exp.embed_blob_stack_ext: extra and table widths differ"
            )
        if Int(extra.shape()[0].value()) < 1:
            raise Error(
                "qwen4_exp.embed_blob_stack_ext: extra has no rows to read"
            )
        embed_blob_stack_ext_launch(
            ctx,
            output.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            blob.to_tile_tensor[DType.uint8]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            table.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            extra.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            Int(output.shape()[0].value()),
            Int(blob.shape()[0].value()),
            Int(blob.shape()[1].value()),
            heads,
            Int(table.shape()[0].value()),
            Int(table.shape()[1].value()),
            Int(extra.shape()[0].value()),
            bitcast[DType.float16](UInt16(scale_bits)).cast[DType.float32](),
            copies,
        )
