# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

"""Registers log-probability computation graph ops used by sampling pipelines."""

from std.math import ceildiv, exp, inf, log

from max.algorithm.functional import parallelize
from extensibility import register, register_shape_function
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from max.gpu.host.info import is_cpu, is_gpu
from nn._ragged_utils import get_batch_from_row_offsets

from extensibility import Input, Output, Tensor, TileTensorable
from layout import Coord, TileTensor

from std.utils.coord import DynamicCoord


struct FixedHeightMinHeap[k_dtype: DType, v_dtype: DType, levels: Int]:
    """Maintains a fixed-capacity min-heap of key/value pairs used to track top-k logits.

    Parameters:
        k_dtype: Element type of the heap keys, the token id dtype.
        v_dtype: Element type of the heap values, the logit dtype.
        levels: Number of heap levels; the heap stores `2**levels - 1` entries.
    """

    comptime num_elements = 2**Self.levels - 1
    """Maximum number of entries the heap can hold."""

    var k_array: Array[Scalar[Self.k_dtype], Self.num_elements]
    """Inline array of heap keys, storing token ids."""

    var v_array: Array[Scalar[Self.v_dtype], Self.num_elements]
    """Inline array of heap values, storing logits."""

    def __init__(
        out self, *, fill_k: Scalar[Self.k_dtype], fill_v: Scalar[Self.v_dtype]
    ):
        """Initializes the heap with fill values for all slots.

        Args:
            fill_k: Key value to fill every heap slot with.
            fill_v: Value to fill every heap slot with.
        """
        self.k_array = Array[length=Self.num_elements](fill=fill_k)
        self.v_array = Array[length=Self.num_elements](fill=fill_v)

    @inline(.always)
    def swap(mut self, a: Int, b: Int) -> None:
        """Swaps the key/value pairs at two heap positions.

        Args:
            a: Index of the first element to swap.
            b: Index of the second element to swap.
        """
        self.k_array[a], self.k_array[b] = self.k_array[b], self.k_array[a]
        self.v_array[a], self.v_array[b] = self.v_array[b], self.v_array[a]

    def heap_down(mut self) -> None:
        """Restores the min-heap property by sifting the root down."""
        var current_index = 0

        comptime for level in range(Self.levels - 1):
            # Must ensure:
            # arr[cur] < arr[left] && arr[cur] < arr[right]
            var left_index = current_index * 2 + 1
            var right_index = current_index * 2 + 2
            var smaller_index = left_index
            if self.v_array[right_index] < self.v_array[left_index]:
                smaller_index = right_index
            if self.v_array[current_index] < self.v_array[smaller_index]:
                # Full heap property is satisfied. We could stop here,
                # but this is an unrolled loop, so just continue on.
                # (Useless but harmless work.)
                pass
            else:
                self.swap(current_index, smaller_index)
                current_index = smaller_index


comptime logit_dtype = DType.float32
"""Element type of the log probabilities, and of the math that computes them.
The input logits may be narrower."""
comptime token_dtype = DType.uint32
"""Element type of token id tensors used by log-probability ops."""
comptime offset_dtype = DType.uint32
"""Element type of row offset tensors used by log-probability ops."""


def compute_log_probabilities_1tok[
    in_dtype: DType, //, levels: Int
](
    output_token_index: Int,
    lp_logits: TileTensor[mut=True, logit_dtype, ...],
    lp_tokens: TileTensor[mut=True, token_dtype, ...],
    logits: TileTensor[mut=False, in_dtype, ...],
    tokens: TileTensor[mut=False, token_dtype, ...],
    sampled_tokens: TileTensor[mut=False, token_dtype, ...],
    logit_row_offsets: TileTensor[mut=False, offset_dtype, ...],
    token_row_offsets: TileTensor[mut=False, offset_dtype, ...],
    lp_output_offsets: TileTensor[mut=False, offset_dtype, ...],
) -> None:
    """Computes log probabilities for a single token position from its logits row.

    Parameters:
        in_dtype: Element type of `logits` (inferred). Each logit is read as
            `logit_dtype`.
        levels: Number of heap levels controlling the top-k width; the output
            stores `2**levels` entries per token. When `levels <= 0`, only
            the sampled token's log probability is emitted.

    Args:
        output_token_index: Global row index into `lp_logits` and `lp_tokens`
            for this output position.
        lp_logits: Output tensor of shape `[num_output_tokens, 2**levels]`
            receiving the log probabilities.
        lp_tokens: Output tensor of shape `[num_output_tokens, 2**levels]`
            receiving the token ids paired with `lp_logits`.
        logits: Input logits ragged by batch, shape
            `[total_rows, vocab_size]`.
        tokens: Previously generated tokens across all batches, ragged.
        sampled_tokens: Most recently sampled token for each batch, used when
            this position is the last token in its sequence.
        logit_row_offsets: Per-batch start offsets into the first axis of
            `logits`.
        token_row_offsets: Per-batch start offsets into `tokens`.
        lp_output_offsets: Per-batch start offsets into the output row axis,
            mapping each output index to its batch.
    """
    comptime assert lp_logits.rank == 2
    comptime assert lp_tokens.rank == 2
    comptime assert logits.rank == 2
    comptime assert tokens.rank == 1
    comptime assert sampled_tokens.rank == 1
    comptime assert logit_row_offsets.rank == 1
    comptime assert token_row_offsets.rank == 1
    comptime assert lp_output_offsets.rank == 1
    var vocab_size = Int(logits.dim[1]())
    var batch_index = get_batch_from_row_offsets(
        lp_output_offsets, output_token_index
    )
    var reverse_index_in_seq = (
        lp_output_offsets.load[width=1](Coord(batch_index + 1))
        - UInt32(output_token_index)
        - 1
    )
    var token_end_index = token_row_offsets.load[width=1](
        Coord(batch_index + 1)
    )
    var sampled_token: Scalar[token_dtype]
    if reverse_index_in_seq == 0:
        sampled_token = sampled_tokens.load[width=1](Coord(batch_index))
    else:
        sampled_token = tokens.load[width=1](
            Coord(Int(token_end_index - reverse_index_in_seq))
        )

    var logit_end_index = logit_row_offsets.load[width=1](
        Coord(batch_index + 1)
    )
    var logit_index = Int(logit_end_index - reverse_index_in_seq - 1)

    @always_inline
    def logit_at(
        token_value: Int,
    ) {var logits, var logit_index} -> Scalar[logit_dtype]:
        return logits.load[width=1](Coord(logit_index, token_value)).cast[
            logit_dtype
        ]()

    var x_max = logit_at(0)
    for token_value in range(1, vocab_size):
        x_max = max(x_max, logit_at(token_value))
    var sum_exp = Scalar[logit_dtype](0.0)
    for token_value in range(vocab_size):
        sum_exp += exp(logit_at(token_value) - x_max)
    var log_sum_exp = log(sum_exp)
    var normalizer = -(x_max + log_sum_exp)

    var post_heap_idx: Int

    comptime if levels <= 0:
        post_heap_idx = 0
    else:
        var heap = FixedHeightMinHeap[token_dtype, logit_dtype, levels](
            fill_k=UInt32(vocab_size), fill_v=-inf[logit_dtype]()
        )
        for token_value in range(vocab_size):
            var logit_value = logit_at(token_value)
            if logit_value > heap.v_array[0]:
                heap.k_array[0] = UInt32(token_value)
                heap.v_array[0] = logit_value
                heap.heap_down()
        for i in range(heap.num_elements):
            lp_tokens.store[width=1](
                Coord(output_token_index, i), heap.k_array[i]
            )
            lp_logits.store[width=1](
                Coord(output_token_index, i), heap.v_array[i] + normalizer
            )
        post_heap_idx = heap.num_elements
    lp_tokens.store[width=1](
        Coord(output_token_index, post_heap_idx), sampled_token
    )
    lp_logits.store[width=1](
        Coord(output_token_index, post_heap_idx),
        logit_at(Int(sampled_token)) + normalizer,
    )


@register("compute_log_probabilities_ragged")
struct LogProbabilitiesRagged:
    """Registers the `compute_log_probabilities_ragged` graph op computing per-token log probabilities over ragged batches.
    """

    @staticmethod
    def execute[
        levels: Int
    ](
        lp_logits: Some[Output & Tensor],
        lp_tokens: Some[Output & Tensor],
        logits: Some[Input & Tensor],
        tokens: Some[Input & Tensor],
        sampled_tokens: Some[Input & Tensor],
        logit_row_offsets: Some[Input & Tensor],
        token_row_offsets: Some[Input & Tensor],
        lp_output_offsets: Some[Input & Tensor],
        lp_output_offsets_host: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises -> None:
        """Executes the ragged log-probabilities computation across all batches.

        Parameters:
            levels: Number of heap levels controlling the top-k width; the
                output stores `2**levels` entries per token.

        Args:
            lp_logits: Output tensor of shape `[num_output_tokens, 2**levels]`
                receiving the log probabilities.
            lp_tokens: Output tensor of shape `[num_output_tokens, 2**levels]`
                receiving the token ids paired with `lp_logits`.
            logits: Input logits ragged by batch, shape
                `[total_rows, vocab_size]`.
            tokens: Previously generated tokens across all batches, ragged.
            sampled_tokens: Most recently sampled token for each batch.
            logit_row_offsets: Per-batch start offsets into the first axis
                of `logits`.
            token_row_offsets: Per-batch start offsets into `tokens`.
            lp_output_offsets: Per-batch start offsets into the output row
                axis.
            lp_output_offsets_host: Host-resident copy of `lp_output_offsets`
                whose last element gives the total number of output tokens.
            ctx: Device context used to enqueue the computation.

        Raises:
            Error: If `lp_logits` and `lp_tokens` disagree on axis 0, or if
                either output's axis 1 does not match `2**levels`.
        """
        comptime assert conforms_to(type_of(lp_logits), TileTensorable)
        comptime assert conforms_to(type_of(lp_tokens), TileTensorable)
        comptime assert conforms_to(type_of(logits), TileTensorable)
        comptime assert conforms_to(type_of(tokens), TileTensorable)
        comptime assert conforms_to(type_of(sampled_tokens), TileTensorable)
        comptime assert conforms_to(type_of(logit_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(token_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(lp_output_offsets), TileTensorable)
        comptime assert type_of(lp_logits).rank == 2
        comptime assert type_of(lp_tokens).rank == 2
        comptime assert type_of(logits).rank == 2
        comptime assert type_of(tokens).rank == 1
        comptime assert type_of(sampled_tokens).rank == 1
        comptime assert type_of(logit_row_offsets).rank == 1
        comptime assert type_of(token_row_offsets).rank == 1
        comptime assert type_of(lp_output_offsets).rank == 1
        comptime assert type_of(lp_output_offsets_host).rank == 1
        var num_output_tokens = Int(lp_logits.shape()[0].value())
        if Int(lp_tokens.shape()[0].value()) != num_output_tokens:
            raise Error("Mismatch in axis 0 of lp_logits and lp_tokens")
        if Int(lp_logits.shape()[1].value()) != 2**levels:
            raise Error("Axis 1 of lp_logits inconsistent with level setting")
        if Int(lp_tokens.shape()[1].value()) != 2**levels:
            raise Error("Axis 1 of lp_tokens inconsistent with level setting")

        var lp_logits_tt = lp_logits.to_tile_tensor[logit_dtype]()
        var lp_tokens_tt = lp_tokens.to_tile_tensor[token_dtype]()
        var logits_tt = logits.to_tile_tensor()
        var tokens_tt = tokens.to_tile_tensor[token_dtype]()
        var sampled_tokens_tt = sampled_tokens.to_tile_tensor[token_dtype]()
        var logit_row_offsets_tt = logit_row_offsets.to_tile_tensor[
            offset_dtype
        ]()
        var token_row_offsets_tt = token_row_offsets.to_tile_tensor[
            offset_dtype
        ]()
        var lp_output_offsets_tt = lp_output_offsets.to_tile_tensor[
            offset_dtype
        ]()

        comptime if ctx.target.is_cpu():

            def lp_idx_kernel(output_token_index: Int) {imm} -> None:
                compute_log_probabilities_1tok[levels](
                    output_token_index=output_token_index,
                    lp_logits=lp_logits_tt,
                    lp_tokens=lp_tokens_tt,
                    logits=logits_tt,
                    tokens=tokens_tt,
                    sampled_tokens=sampled_tokens_tt,
                    logit_row_offsets=logit_row_offsets_tt,
                    token_row_offsets=token_row_offsets_tt,
                    lp_output_offsets=lp_output_offsets_tt,
                )

            parallelize(
                lp_idx_kernel,
                num_output_tokens,
                ctx=Optional(ctx.assert_cpu_target()),
            )
        elif ctx.target.is_gpu():
            # `Int` is not device-passable; the closure carries a fixed-width
            # copy of the token count.
            var num_output_tokens_dev = Int32(num_output_tokens)

            @__name(t"log_probabilities_l{levels}")
            def raw_lp_kernel() {
                var num_output_tokens_dev,
                var lp_logits_tt,
                var lp_tokens_tt,
                var logits_tt,
                var tokens_tt,
                var sampled_tokens_tt,
                var logit_row_offsets_tt,
                var token_row_offsets_tt,
                var lp_output_offsets_tt,
            }:
                var output_token_index = global_idx.x
                if output_token_index < Int(num_output_tokens_dev):
                    compute_log_probabilities_1tok[levels](
                        output_token_index=output_token_index,
                        lp_logits=lp_logits_tt,
                        lp_tokens=lp_tokens_tt,
                        logits=logits_tt,
                        tokens=tokens_tt,
                        sampled_tokens=sampled_tokens_tt,
                        logit_row_offsets=logit_row_offsets_tt,
                        token_row_offsets=token_row_offsets_tt,
                        lp_output_offsets=lp_output_offsets_tt,
                    )

            comptime block_size = 64
            ctx.enqueue_closure(
                raw_lp_kernel,
                grid_dim=ceildiv(num_output_tokens, block_size),
                block_dim=block_size,
            )
        else:
            comptime assert False, "unsupported target"


@register_shape_function("compute_log_probabilities_ragged")
def compute_log_probabilities_ragged_shape[
    levels: Int,
](
    logits: Some[Tensor],
    tokens: Some[Tensor],
    sampled_tokens: Some[Tensor],
    logit_row_offsets: Some[Tensor],
    token_row_offsets: Some[Tensor],
    lp_output_offsets: Some[Tensor],
    lp_output_offsets_host: Some[TileTensorable],
) -> DynamicCoord[.int, 2]:
    """Computes the output shapes for the ragged log-probabilities op.

    Parameters:
        levels: Number of heap levels; the output second dimension is
            `2**levels`.

    Args:
        logits: Input logits ragged by batch, shape
            `[total_rows, vocab_size]`.
        tokens: Previously generated tokens across all batches, ragged.
        sampled_tokens: Most recently sampled token for each batch.
        logit_row_offsets: Per-batch start offsets into the first axis of
            `logits`.
        token_row_offsets: Per-batch start offsets into `tokens`.
        lp_output_offsets: Per-batch start offsets into the output row axis.
        lp_output_offsets_host: Host-resident copy of `lp_output_offsets`
            whose last element gives the total number of output tokens.

    Returns:
        The output shape `[num_output_tokens, 2**levels]`.
    """
    comptime assert type_of(
        logits
    ).dtype.is_floating_point(), "logits must be floating point"
    comptime assert type_of(logits).rank == 2, "logits must be rank 2"
    comptime assert (
        type_of(tokens).dtype == token_dtype
    ), "tokens dtype must be token_dtype"
    comptime assert type_of(tokens).rank == 1, "tokens must be rank 1"
    comptime assert (
        type_of(sampled_tokens).dtype == token_dtype
    ), "sampled_tokens dtype must be token_dtype"
    comptime assert (
        type_of(sampled_tokens).rank == 1
    ), "sampled_tokens must be rank 1"
    comptime assert (
        type_of(logit_row_offsets).dtype == offset_dtype
    ), "logit_row_offsets dtype must be offset_dtype"
    comptime assert (
        type_of(logit_row_offsets).rank == 1
    ), "logit_row_offsets must be rank 1"
    comptime assert (
        type_of(token_row_offsets).dtype == offset_dtype
    ), "token_row_offsets dtype must be offset_dtype"
    comptime assert (
        type_of(token_row_offsets).rank == 1
    ), "token_row_offsets must be rank 1"
    comptime assert (
        type_of(lp_output_offsets).dtype == offset_dtype
    ), "lp_output_offsets dtype must be offset_dtype"
    comptime assert (
        type_of(lp_output_offsets).rank == 1
    ), "lp_output_offsets must be rank 1"
    comptime assert (
        type_of(lp_output_offsets_host).dtype == offset_dtype
    ), "lp_output_offsets_host dtype must be offset_dtype"
    comptime assert (
        type_of(lp_output_offsets_host).rank == 1
    ), "lp_output_offsets_host must be rank 1"
    var num_offsets = Int(lp_output_offsets_host.shape().product())
    return DynamicCoord[.int, 2](
        Int(lp_output_offsets_host.to_tile_tensor()[num_offsets - 1]),
        2**levels,
    )
