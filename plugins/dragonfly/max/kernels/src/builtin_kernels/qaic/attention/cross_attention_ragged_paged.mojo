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
"""Registers `attention.cross.ragged.paged`, the stock cross attention, on
Dragonfly.

The Gemma 4 assistant attends with queries of its own over the target model's
paged KV cache through this op. Sequence `b` has `q_len_b` queries, from
`q_input_row_offsets`, and `kv_len_b` keys after its cached ones, from
`kv_input_row_offsets`. The stock CPU kernel lets query `t` of the sequence see
the key at position `k` when `k < cache_lengths[b] + kv_len_b` and
`k <= cache_lengths[b] + t`, and, under the sliding window,
`cache_lengths[b] + t - k < window`.

Dragonfly's self-attention bodies apply the same rule with `kv_len_b = q_len_b`.
Since `t < q_len_b`, the bound `k <= cache_lengths[b] + t` is the tighter one
whenever `q_len_b <= kv_len_b`, so there the bodies compute the stock result
from `cache_lengths` as they are. The assistant calls with
`q_len_b == kv_len_b` in prefill and `q_len_b == 1` in a draft step. A sequence
with more queries than keys would see keys the stock op leaves out. Its lengths
live on the device, so that case is unsupported rather than checked.

The GPU kernel differs in one case, and this op follows it there: when
`q_max_seq_len` is 1 and the cache holds keys, each lone query sits at its
sequence's last key, `cache_lengths[b] + kv_len_b - 1`. A draft step is that
case, with `kv_len_b` the verify window. The op hands the bodies cached lengths
shifted to that position, so each query sees all its keys and the window ends
at the last one.
"""

import extensibility
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable
from layout import Coord, TileTensor
from max.gpu.host import DeviceContext
from nn.attention.mha_mask import MaskName
from qaic_max.target import (
    npu_core_idx,
    npu_thread_idx,
    NPU_ALL_THREADS,
)
from qaic_max import NPUExecutionConfiguration

from .._device import DRAGONFLY
from ..utils import pointer_tile, require_packed_pages
from ._mha_per_tile import FA_NUM_CORES
from .mha_ragged_paged import (
    _FA_PAGED_MAX_BATCH,
    _FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
    _MC_PREFILL_ENABLED,
    flash_attention_ragged_paged_dispatch,
)

comptime _OP = "attention.cross.ragged.paged on dragonfly"


def _require_packed(
    tile: TileTensor[address_space=.generic, ...], name: StaticString
) raises:
    """Raises unless `tile` is row-major with no gaps.

    The attention bodies read every operand through a bare pointer, so a view
    with any other strides would be read at the wrong offsets.
    """
    comptime rank = type_of(tile).rank
    var packed_stride = 1
    comptime for k in range(rank):
        comptime i = rank - 1 - k
        var extent = Int(tile.dim[i]())
        var stride = Int(tile.dynamic_stride(i))
        # The stride of an extent-1 dimension never moves the pointer.
        if extent > 1 and stride != packed_stride:
            raise Error(
                t"{_OP}: {name} must be packed, but dimension {i} has stride"
                t" {stride} in place of {packed_stride}"
            )
        packed_stride *= extent


@inline(.never)
def _last_key_cache_lengths_kernel(
    shifted: MutPointer[UInt32, MutUnsafeUntrackedOrigin],
    cache_lengths: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    kv_input_row_offsets: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    batch_size: Int,
    num_lengths: Int,
):
    """Writes the cached lengths that put each sequence's lone query at its
    last key. Entries past the batch are copied unchanged."""
    if npu_core_idx() != 0 or npu_thread_idx() != 0:
        return
    for b in range(num_lengths):
        var length = cache_lengths.unsafe_offset(b)[]
        if b < batch_size:
            var keys = (
                length
                + kv_input_row_offsets.unsafe_offset(b + 1)[]
                - kv_input_row_offsets.unsafe_offset(b)[]
            )
            # A sequence with no keys has no query either.
            length = max(keys, 1) - 1
        shifted.unsafe_offset(b)[] = length


def _attend[
    *, num_cores: Int, local_window: Int
](
    output: TileTensor[mut=True, address_space=.generic, ...],
    q: TileTensor[mut=False, address_space=.generic, ...],
    kv_blocks: TileTensor[mut=False, address_space=.generic, ...],
    q_input_row_offsets: TileTensor[.uint32, address_space=.generic, ...],
    cache_lengths: TileTensor[.uint32, address_space=.generic, ...],
    kv_lookup_table: TileTensor[.uint32, address_space=.generic, ...],
    layer_idx: UInt32,
    scale: Float32,
    ctx: DeviceContext,
) raises:
    flash_attention_ragged_paged_dispatch[
        num_cores=num_cores,
        local_window=local_window,
        multicast_kv=_MC_PREFILL_ENABLED,
    ](
        pointer_tile(output),
        pointer_tile(q),
        pointer_tile(kv_blocks),
        pointer_tile(q_input_row_offsets),
        pointer_tile(cache_lengths),
        pointer_tile(kv_lookup_table),
        layer_idx,
        scale.cast[.float16](),
        ctx,
    )


def cross_attention_ragged_paged[
    *, num_cores: Int, local_window: Int
](
    output: TileTensor[mut=True, address_space=.generic, ...],
    q: TileTensor[mut=False, address_space=.generic, ...],
    q_input_row_offsets: TileTensor[
        mut=False, .uint32, address_space=.generic, ...
    ],
    q_max_seq_len: Int,
    kv_input_row_offsets: TileTensor[
        mut=False, .uint32, address_space=.generic, ...
    ],
    kv_blocks: TileTensor[mut=False, address_space=.generic, ...],
    cache_lengths: TileTensor[mut=False, .uint32, address_space=.generic, ...],
    kv_lookup_table: TileTensor[
        mut=False, .uint32, address_space=.generic, ...
    ],
    max_cache_length: Int,
    layer_idx: UInt32,
    scale: Float32,
    ctx: DeviceContext,
) raises:
    """Computes cross attention of ragged queries over the paged fp16 KV
    cache, as `attention.cross.ragged.paged` does on the GPU, on Dragonfly.

    Returns without a launch when there are no queries, as the stock op does
    for a skipped draft step.

    Parameters:
        num_cores: The number of cores the attention bodies run on.
        local_window: The sliding-window width, or 0 for causal attention.

    Args:
        output: The attention output, shaped as `q`.
        q: The queries, `[total_q_len, n_heads, head_dim]`.
        q_input_row_offsets: The `batch_size + 1` offsets of each sequence's
            queries.
        q_max_seq_len: The longest query sequence.
        kv_input_row_offsets: The offsets of each sequence's keys after its
            cached ones. Read only when each query sits at its last key; see
            the module docstring.
        kv_blocks: The paged KV cache,
            `[blocks, 2, num_layers, page_size, n_kv_heads, head_dim]`.
        cache_lengths: Each sequence's cached length.
        kv_lookup_table: Each sequence's pages,
            `[batch_size, max_pages_per_seq]`.
        max_cache_length: The longest cached length in the batch. Zero means
            the cache is empty and every query keeps the CPU kernel's position.
        layer_idx: The layer to attend over.
        scale: The scale applied to the attention scores.
        ctx: The device context to launch on.

    Raises:
        If an operand isn't fp16 or isn't packed, if the batch, the page table
        or the layer index exceeds what the cache and the bodies hold, if an
        offset or length operand is shorter than the batch, or if every
        sequence has one query on average but not each.
    """
    comptime if not (
        q.dtype == .float16
        and output.dtype == .float16
        and kv_blocks.dtype == .float16
    ):
        raise Error(
            t"{_OP}: the queries, the KV cache and the output must be float16,"
            t" got {q.dtype}, {kv_blocks.dtype} and {output.dtype}. Pass"
            t" output_dtype=float16, the model's activation dtype."
        )
    else:
        comptime assert (
            q.rank == 3
            and output.rank == 3
            and q_input_row_offsets.rank == 1
            and kv_input_row_offsets.rank == 1
            and kv_blocks.rank == 6
            and cache_lengths.rank == 1
            and kv_lookup_table.rank == 2
        ), "attention.cross.ragged.paged: operand rank mismatch"
        comptime n_heads = q.static_shape[1]
        comptime head_dim = q.static_shape[2]
        comptime n_kv_heads = kv_blocks.static_shape[4]
        comptime assert (
            n_kv_heads > 0 and n_heads % n_kv_heads == 0
        ), "attention.cross.ragged.paged: KV heads must divide the query heads"
        comptime assert (
            kv_blocks.static_shape[5] == head_dim
        ), "attention.cross.ragged.paged: KV and query head sizes differ"

        var batch_size = Int(q_input_row_offsets.dim[0]()) - 1
        var total_q = Int(q.dim[0]())
        if batch_size < 0:
            raise Error(t"{_OP}: q_input_row_offsets is empty")
        if total_q == 0:
            return

        if Int(output.dim[0]()) != total_q:
            raise Error(t"{_OP}: the output and the queries differ in rows")
        if batch_size > _FA_PAGED_MAX_BATCH:
            raise Error(
                t"{_OP}: batch {batch_size} exceeds {_FA_PAGED_MAX_BATCH}"
                t" sequences"
            )
        if (
            Int(kv_input_row_offsets.dim[0]()) < batch_size + 1
            or Int(cache_lengths.dim[0]()) < batch_size
            or Int(kv_lookup_table.dim[0]()) < batch_size
        ):
            raise Error(
                t"{_OP}: kv_input_row_offsets, cache_lengths and"
                t" kv_lookup_table must cover all {batch_size} query sequences"
            )
        var pages_per_seq = Int(kv_lookup_table.dim[1]())
        if pages_per_seq > _FA_PAGED_MAX_LUT_PAGES_PER_SEQ:
            raise Error(
                t"{_OP}: {pages_per_seq} pages per sequence exceed"
                t" {_FA_PAGED_MAX_LUT_PAGES_PER_SEQ}"
            )
        var num_layers = Int(kv_blocks.dim[2]())
        if Int(layer_idx) >= num_layers:
            raise Error(
                t"{_OP}: layer {layer_idx} is past the cache's {num_layers}"
                t" layers"
            )
        # The dispatcher runs the one-query-per-sequence decode body whenever
        # the query count equals the sequence count and the shapes suit it,
        # which also holds for lengths such as [2, 0].
        comptime page_size = kv_blocks.static_shape[3]
        comptime decode_body = (
            head_dim % 64 == 0 and page_size >= 128 and page_size % 128 == 0
        )
        if decode_body and total_q == batch_size and q_max_seq_len != 1:
            raise Error(
                t"{_OP}: {total_q} queries over {batch_size} sequences must be"
                t" one per sequence, but q_max_seq_len is {q_max_seq_len}"
            )
        _require_packed(output, "output")
        _require_packed(q, "q")
        _require_packed(q_input_row_offsets, "q_input_row_offsets")
        _require_packed(kv_input_row_offsets, "kv_input_row_offsets")
        _require_packed(kv_blocks, "kv_blocks")
        _require_packed(cache_lengths, "cache_lengths")
        _require_packed(kv_lookup_table, "kv_lookup_table")

        # TODO(HWB-974): A sequence with more queries than keys attends to
        # cache slots the stock op leaves out, and nothing rejects it because
        # the lengths live on the device. No caller sends one today; check it
        # on the device before one does.
        if q_max_seq_len != 1 or max_cache_length == 0:
            _attend[num_cores=num_cores, local_window=local_window](
                output,
                q,
                kv_blocks,
                q_input_row_offsets,
                cache_lengths,
                kv_lookup_table,
                layer_idx,
                scale,
                ctx,
            )
            return

        var num_lengths = Int(cache_lengths.dim[0]())
        var shifted = ctx.enqueue_create_buffer[.uint32](num_lengths)
        ctx.enqueue_function(
            NPUExecutionConfiguration(
                num_cores=1, core_thread_mask=UInt32(NPU_ALL_THREADS)
            ),
            ctx.compile_function[_last_key_cache_lengths_kernel](),
            shifted.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            cache_lengths.unsafe_ptr().unsafe_origin_cast[
                ImmUnsafeUntrackedOrigin
            ](),
            kv_input_row_offsets.unsafe_ptr().unsafe_origin_cast[
                ImmUnsafeUntrackedOrigin
            ](),
            batch_size,
            num_lengths,
        )
        _attend[num_cores=num_cores, local_window=local_window](
            output,
            q,
            kv_blocks,
            q_input_row_offsets,
            TileTensor[
                .uint32, cache_lengths.LayoutType, MutUnsafeUntrackedOrigin
            ](
                ptr=shifted.unsafe_ptr().unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ](),
                layout=cache_lengths.layout,
            ),
            kv_lookup_table,
            layer_idx,
            scale,
            ctx,
        )
        _ = shifted^


@extensibility.register("attention.cross.ragged.paged", DRAGONFLY)
struct QaicCrossAttentionRaggedPaged:
    """Dragonfly overlay of `attention.cross.ragged.paged` for an fp16 KV cache.

    The operand list must track the stock `Struct_cross_attention_ragged_paged`
    (`max/kernels/src/graph_compiler/builtin_kernels/attention/__init__.mojo`)
    exactly, because the graph compiler matches an overlay against the stock
    registration by arity. It launches from the host because the stock op's
    `q_max_seq_len`, `page_stride`, `max_prompt_length` and
    `max_cache_length` live on the host, which a declarative Dragonfly launch
    can't read.
    """

    @staticmethod
    def execute[
        mask_str: StaticString,
        local_window_size: Int = -1,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        q_input_row_offsets: Some[Input & Tensor],
        q_max_seq_len: Some[Input & Tensor],
        kv_input_row_offsets: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        scale: Float32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(
            type_of(q_input_row_offsets), TileTensorable
        )
        comptime assert conforms_to(type_of(q_max_seq_len), TileTensorable)
        comptime assert conforms_to(
            type_of(kv_input_row_offsets), TileTensorable
        )
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime if not context.target.is_accelerator():
            raise Error(
                t"{_OP}: unsupported target"
                t" {context.target.device_kind_label()}"
            )
        comptime is_sliding = mask_str == MaskName.SLIDING_WINDOW_CAUSAL.name
        comptime if not (is_sliding or mask_str == MaskName.CAUSAL.name):
            raise Error(
                t"{_OP}: supports the causal and sliding_window_causal masks,"
                t" got {mask_str}"
            )
        comptime if is_sliding and local_window_size <= 0:
            raise Error(
                t"{_OP}: a sliding-window mask needs a positive window, got"
                t" {local_window_size}"
            )
        require_packed_pages(page_stride.to_tile_tensor[.int64](), _OP)
        var q_max = q_max_seq_len.to_tile_tensor[.uint32]()
        if q_max.num_elements() != 1:
            raise Error(t"{_OP}: q_max_seq_len must hold exactly one element")
        var max_cache = max_cache_length.to_tile_tensor[.uint32]()
        if max_cache.num_elements() != 1:
            raise Error(
                t"{_OP}: max_cache_length must hold exactly one element"
            )
        # The bodies scan the whole batch in one launch, so the GPU's
        # partition hint has nothing to choose.
        _ = max_prompt_length
        cross_attention_ragged_paged[
            num_cores=FA_NUM_CORES,
            local_window=local_window_size if is_sliding else 0,
        ](
            output.to_tile_tensor(),
            q.to_tile_tensor(),
            q_input_row_offsets.to_tile_tensor[.uint32](),
            Int(q_max.load[width=1](Coord(0))),
            kv_input_row_offsets.to_tile_tensor[.uint32](),
            kv_blocks.to_tile_tensor().as_imm(),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            Int(max_cache.load[width=1](Coord(0))),
            layer_idx,
            scale,
            context,
        )
