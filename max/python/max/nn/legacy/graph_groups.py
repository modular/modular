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
"""Defines graph groups, the named graph inputs or outputs of one feature.

A graph's input tree holds groups such as the ragged token batch, the
allreduce signal buffers, and the vision encoder inputs. Its output tree holds
groups such as the logits. Each group class sets a ``kind`` string, and the
serving engine looks up how to feed or read a group by that kind, so one rule
covers the group in every model. Most kinds take a fixed set of field names.
The vision encoder input groups and :class:`StaticBuffers` take fields of any
name, and their kind sets how the engine packs or binds each field.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from max.graph import BufferType, TensorType, TensorValue
from max.nn._graph_group import (
    CollectiveRegions,
    DebugOutputs,
    EPPayload,
    GraphGroup,
)
from typing_extensions import TypeVar

__all__ = [
    "BatchContext",
    "BlockDiffusionGraphInputs",
    "CollectiveRegions",
    "ConvStates",
    "DebugOutputs",
    "DecoderGraphInputs",
    "DecoderGraphScratch",
    "DecoderOutputs",
    "EPPayload",
    "GraphGroup",
    "HiSparseTables",
    "HiddenStates",
    "ItemPositions",
    "Logits",
    "LogitsName",
    "MRoPEPositions",
    "RaggedBatch",
    "SparseIndices",
    "SpecDecode",
    "SpecDecodeOutputs",
    "StageBoundary",
    "StaticBuffers",
    "TPSignals",
    "TokenBitmask",
    "VisionEmbeddings",
    "VisionHostMax",
    "VisionMerge",
    "VisionRowIndex",
    "VisionRows",
    "VisionSegments",
    "VisionSelfIndex",
    "Watermark",
    "group_fields",
    "vision_outputs",
]

_V = TypeVar("_V")
# A ModuleV3 graph's groups hold tensor layouts and tensors in place of
# graph-API types and values, and a step packs some groups with its buffers.
_TensorT = TypeVar("_TensorT", default=TensorValue)
_MergeT = TypeVar(
    "_MergeT",
    default=tuple[TensorType, ...] | tuple[tuple[TensorType, ...], ...],
)
_SignalsT = TypeVar("_SignalsT", default=tuple[BufferType, ...])
_ScratchT = TypeVar("_ScratchT", default=tuple[BufferType, ...])
_ContextT = TypeVar("_ContextT", default=tuple[TensorType, ...])
_SpecT = TypeVar("_SpecT", default=TensorType | tuple[TensorType, ...])
_InputLeafT = TypeVar("_InputLeafT", default=TensorType | BufferType)


class RaggedBatch(GraphGroup[str, TensorType | tuple[TensorType, ...]]):
    """The step's ragged token stream and the offsets that split it into rows.

    A graph takes its fields in the order it declares them, drawn from:

    - ``tokens``: the step's token ids, ``int64`` ``[total_seq_len]``.
    - ``row_offsets``: each row's start in ``tokens``, then the total,
      ``uint32``.
    - ``host_row_offsets``: the same offsets on the host.
    - ``return_n_logits``: how many logits each row returns, ``int64`` on
      the host.
    - ``data_parallel_splits``: each replica's first row, then the total,
      ``int64`` ``[data_parallel_degree + 1]`` on the host.
    - ``hidden_states``: an EAGLE draft's input hidden states,
      ``[total_seq_len, hidden_size]``.

    A model whose devices each take their own row offsets holds
    ``row_offsets`` as a tuple with one tensor per device.
    """

    kind = "ragged_batch"


class TPSignals(GraphGroup[str, _SignalsT]):
    """The allreduce signal buffers, one per device.

    ``signal`` holds one buffer per device that takes part in the allreduce,
    in device order.
    """

    kind = "tp_signals"


class VisionMerge(GraphGroup[str, _MergeT]):
    """Image embeddings per device and the token positions they replace.

    ``image_embeddings`` holds one ``[rows, hidden_size]`` embeddings tensor
    per device. ``image_token_indices`` holds one ``int32`` tensor per device
    with the position in the ragged token stream that each embedding row
    replaces. The group's type parameter also admits a tuple of per-device
    tuples for each field.
    """

    kind = "vision_merge"


_VisionInput = TensorType | tuple[TensorType, ...]


class VisionRows(GraphGroup[str, _VisionInput]):
    """Vision encoder inputs with a row per patch, grid, or position.

    Each field has at least one symbolic dim. The serving engine packs
    several media items into one launch by concatenating each field along its
    first symbolic dim; the items' other dims must match. The first field of
    a vision encoder's input tree must be a :class:`VisionRows` field, and its
    rows along that dim are the rows that :class:`VisionSegments` and
    :class:`VisionRowIndex` count.
    """

    kind = "vision_rows"


class VisionSegments(GraphGroup[str, _VisionInput]):
    """Vision encoder attention segment boundaries, as ``cu_seqlens``.

    Each field is a rank-1 integer tensor that runs from ``0`` to the item's
    rows in the encoder's first :class:`VisionRows` field. Packing writes one
    leading ``0``, then each item's boundaries after its leading ``0``, offset
    by the rows of the items packed before it.
    """

    kind = "vision_segments"


class VisionRowIndex(GraphGroup[str, _VisionInput]):
    """Vision encoder indices into the encoder's rows, such as a pooling gather.

    Each field is a rank-1 or rank-2 integer tensor of indices into the rows
    of the encoder's first :class:`VisionRows` field. An index equal to the
    item's row count marks padding. Packing concatenates the items' indices
    along the first dim, offsets each index by the rows of the items packed
    before it, and rewrites padding to the launch's total row count. A rank-2
    index pads each item's columns to the widest item's with that padding
    value.
    """

    kind = "vision_row_index"


class VisionSelfIndex(GraphGroup[str, _VisionInput]):
    """Vision encoder indices into the field's own entries.

    For example, a permutation of merged tokens. Each field is a rank-1
    integer tensor. Packing concatenates the items' indices and offsets each
    index by the entries of the items packed before it.
    """

    kind = "vision_self_index"


class VisionHostMax(GraphGroup[str, _VisionInput]):
    """Vision encoder host scalars that bound the launch.

    For example, the longest segment. Each field is an integer host tensor of
    rank 0 or rank 1 that holds one value. Packing keeps the largest of the
    items' values.
    """

    kind = "vision_host_max"


class VisionEmbeddings(GraphGroup[str, tuple[_TensorT, ...]]):
    """A vision encoder's ``image_embeddings``, one per device.

    ``image_embeddings`` holds one embeddings tensor per device, in device
    order. The serving engine reads them as ``bfloat16`` and feeds them to the
    decoder's :class:`VisionMerge` group.
    """

    kind = "vision_embeddings"


def vision_outputs(
    image_embeddings: Sequence[_TensorT],
) -> OrderedDict[str, VisionEmbeddings[_TensorT]]:
    """Returns a vision encoder graph's named outputs.

    The serving engine reads group kinds only below the root of an output
    tree, so the :class:`VisionEmbeddings` group sits one level down, under a
    plain ``OrderedDict``.

    Args:
        image_embeddings: The encoder's output embeddings, one tensor per
            device, in device order.

    Returns:
        An ``OrderedDict`` whose one entry, ``embeddings``, is a
        :class:`VisionEmbeddings` group that holds ``image_embeddings`` as a
        tuple.
    """
    return OrderedDict(
        embeddings=VisionEmbeddings(image_embeddings=tuple(image_embeddings))
    )


class MRoPEPositions(GraphGroup[str, TensorType]):
    """The M-RoPE position ids of each token in the step.

    ``position_ids`` is a rank-2 tensor with one row per M-RoPE axis and one
    column per token of the ragged batch, such as ``int64``
    ``[3, total_seq_len]``.
    """

    kind = "mrope_positions"


class ItemPositions(GraphGroup[str, TensorValue]):
    """One media item's decoder positions, which its preprocessing graph returns.

    ``position_ids`` is an ``int64`` ``[3, tokens]`` host tensor: one row per
    M-RoPE axis (temporal, height, width) and one column per placeholder token
    of the item, relative to the running text position at the item's first
    placeholder. ``position_advance`` is an ``int64`` host scalar: how far the
    item moves the running text position. The serving engine adds the running
    position to each of the item's ``position_ids``, then advances it by
    ``position_advance``.
    """

    kind = "item_positions"


class BatchContext(GraphGroup[str, _ContextT]):
    """Host-planned context lengths, token bounds and row selection for a step.

    The engine stages each entry by its name. Host entries, each a tuple of
    ``[1]`` host tensors with one per replica, or one per device of each
    replica with a replica's devices consecutive:

    - ``length``, ``int32``: the replica's rows' cached and new tokens, each
      row rounded up to a page, summed. MLA prefill sizes its buffers from
      it.
    - ``total_length``, ``uint32``: a bound on the KV positions the step
      writes: at least the replica's rows' cached and new tokens, summed,
      plus each decode row's drafts and later steps. A sparse-attention
      prefill plan sizes its buffers from it with no bounds check.

    Device entries, on the first device unless noted:

    - ``window_start`` and ``write_floor``, ``int32 [rows]``: per-request
      token bounds. No request resumes below a window restart, so both are
      zero, as MAX Serve stages them.
    - ``window_rows``, ``uint8``: extent only. Its length is each row's new
      tokens capped at the shared cache window, summed; its bytes are zero.
    - ``lookback_tokens``, ``int64 [rows, depth]``: each row's ``depth``
      tokens before its first new token, newest first, ``-1`` before the
      sequence start. ``depth`` is static, 1 to 3.
    - ``lookback_mask``, ``uint8 [rows, depth]``: 1 where that predecessor
      must not feed token-history features (an image placeholder). It needs
      ``lookback_tokens``.
    - ``lookback_source``, ``int64 [rows]``: ``-1`` reads
      ``lookback_tokens``; a nonnegative value is the row the request sat
      at in the step still in flight, whose history the graph recorded
      there. It needs ``lookback_tokens``.
    - ``image_token_mask``, ``uint8 [merged rows]``: 1 where a token of a
      row's new tokens, then its verify drafts, sits in an image span.
    - ``replay_skip``, ``int32 [rows]``: the merged rows dropped from each
      row's front; none.
    - ``replay_row_indices``, ``int32``, and ``replay_offsets``,
      ``uint32``: one per replica, on its first device: its kept rows'
      merged rows, counted from its first merged row, and the cumulative
      kept rows over its rows, from 0.
    - ``replay_longest``, ``uint8``: one per replica, on its first device,
      extent only: its length is the replica's longest kept span.
    """

    kind = "batch_context"


class DecoderGraphScratch(GraphGroup[str, _ScratchT]):
    """A decoder's workspace buffers, each at a static size.

    Its one entry, ``buffers``, holds them in the order the decoder declares
    them. The engine allocates each one once and passes it every step:
    nothing in them outlives a step.
    """

    kind = "decoder_scratch"


class HiSparseTables(GraphGroup[str, Any]):
    """Holds the inputs of Hybrid HiSparse.

    Hybrid HiSparse serves a sparse latent cache's older pages from a pinned
    host mirror.

    ``host_table`` holds one ``int32`` table per device, the host mirror page
    of each logical latent page, and ``hot_table`` one ``uint32`` table per
    device, each request's hot pages then its state page. The engine stages
    both each step like the latent cache's lookup table. ``host_mirror`` is
    the one ``uint8`` CPU mirror the engine binds once at boot. Flattened,
    the group keeps the order the graph declares them in.
    """

    kind = "hisparse"

    @classmethod
    def of(cls, values: Sequence[Any]) -> HiSparseTables:
        """Groups the inputs in graph order.

        Args:
            values: The host tables, then the hot tables, then the host mirror.

        Raises:
            ValueError: If there is not one host and one hot table per device
                and one mirror.
        """
        if len(values) < 3 or len(values) % 2 == 0:
            raise ValueError(
                "HiSparse takes one host table and one hot table per device"
                f" and one host mirror; got {len(values)} inputs"
            )
        n = (len(values) - 1) // 2
        return cls(
            host_table=tuple(values[:n]),
            hot_table=tuple(values[n : 2 * n]),
            host_mirror=values[-1],
        )


class StaticBuffers(GraphGroup[str, Any]):
    """Named host buffers that a static initializer graph fills at startup.

    Each entry maps a buffer name, such as ``engram_table_0_weight``, to a CPU
    tensor or buffer with positive static dims. The initializer graph and every
    serving graph declare the same names, shapes and dtypes. The buffers are
    allocated in pinned host memory, and the serving engine keeps them
    allocated until every launch that reads them has finished.
    """

    kind = "static_buffers"


LogitsName = Literal["next_token_logits", "logits", "logit_offsets"]
"""The keys a :class:`Logits` group can hold."""


class Logits(GraphGroup[LogitsName, _TensorT]):
    """The decoder's logits: the next token's, and any others requested.

    The group holds the entries passed to it, always in the order
    ``next_token_logits``, ``logits``, ``logit_offsets``. A decoder whose
    :class:`~max.nn.legacy.ReturnLogits` is ``VARIABLE`` or ``ALL`` returns
    ``logits`` and ``logit_offsets``; one set to ``LAST_TOKEN`` returns only
    ``next_token_logits``.

    Args:
        next_token_logits: Each sequence's last-token logits, or ``None`` to
            leave the entry out.
        logits: The requested logits beyond each sequence's last token, or
            ``None`` to leave the entry out.
        logit_offsets: Where each sequence's rows start in ``logits``, or
            ``None`` to leave the entry out.
    """

    kind = "logits"

    def __init__(
        self,
        *,
        next_token_logits: _TensorT | None = None,
        logits: _TensorT | None = None,
        logit_offsets: _TensorT | None = None,
    ) -> None:
        super().__init__()
        if next_token_logits is not None:
            self["next_token_logits"] = next_token_logits
        if logits is not None:
            self["logits"] = logits
        if logit_offsets is not None:
            self["logit_offsets"] = logit_offsets


class HiddenStates(GraphGroup[str, tuple[_TensorT, ...]]):
    """Hidden states a decoder returns.

    A unified tail keys each entry by its tap's declaration, such as
    ``"tap:layers=31:final_norm=1:rows=last:per_device=1"``, so a serving
    engine reads a tap by what it carries rather than by a mode. A legacy
    decoder keys its one entry by the mode's value, such as ``"last"`` or
    ``"all"``. On a pipeline stage before the last,
    :func:`~max.pipelines.lib.pipeline_parallel.stage_outputs` keys the
    entry ``"stage_boundary"``, with the leaves of what the stage's decoder
    returned as its value.
    """

    kind = "hidden_states"

    def tensors(self) -> tuple[_TensorT, ...]:
        """Returns the hidden states of a group with one entry.

        Returns:
            The tuple of tensors stored under the group's one key.

        Raises:
            ValueError: If the group holds no entry or more than one.
        """
        (states,) = self.values()
        return states


class StageBoundary(GraphGroup[str, tuple[_TensorT, ...]]):
    """What the previous pipeline stage's decoder returned, on a later stage.

    ``values`` holds the tensors the previous stage returns under
    :class:`HiddenStates`'s ``"stage_boundary"`` entry, in that order. They
    are the stage's last graph inputs.
    """

    kind = "stage_boundary"


class ConvStates(GraphGroup[str, tuple[TensorValue, ...]]):
    """The short-convolution states a decoder writes back for the next step."""

    kind = "conv_states"


class SparseIndices(GraphGroup[str, tuple[TensorValue, ...]]):
    """The rows a sparse-attention indexer selected, for a drafter to reuse.

    ``rows`` holds one index tensor per device. A multi-token-prediction draft
    reads them back with :meth:`DecoderOutputs.group`.
    """

    kind = "sparse_indices"


class SpecDecode(GraphGroup[str, _SpecT]):
    """A speculative-decoding step's drafts and per-row sampling inputs.

    The drafts to verify, any distributions the draft sampled them from, and
    the seed, temperature, top-k and top-p each row samples with, as a fused
    speculative-decoding graph takes them.
    """

    kind = "spec_decode"


class TokenBitmask(GraphGroup[str, _InputLeafT]):
    """The structured-output token bitmask and the handshake it arrives by.

    The host writes each row's allowed tokens to ``pinned_bitmask`` and sets
    the flag ``wait_payload`` points at; the graph waits on the flag, then
    copies the bitmask to ``device_bitmask_scratch``.
    """

    kind = "token_bitmask"


class Watermark(GraphGroup[str, tuple[_InputLeafT, ...]]):
    """A text watermark's inputs, which a serving engine feeds every step.

    Each field holds one entry per data-parallel replica, on the replica's
    first device, over the replica's rows; a graph without data parallelism
    holds one, over every row.

    The profile declares its own field names, shapes and dtypes, and the
    export records which profile it is. A request's state goes from step to
    step as the draft distributions do: the graph returns it as
    ``next_watermark_state``, and the engine feeds each request's row back on
    the request's next step. On a restart the engine restores the state from
    the committed tokens instead.
    """

    kind = "watermark"


class SpecDecodeOutputs(GraphGroup[str, _TensorT | tuple[_TensorT, ...]]):
    """A speculative-decoding step's verdicts and the next step's drafts.

    How many drafts each row accepted, the token that follows them, the next
    step's drafts, any distributions the draft sampled those from, and under
    a per-row verify the next step's draft scores (`next_draft_scores`) and
    each row's verified draft count (`verify_lengths`). A watermarked graph
    also returns each replica's watermark state (`next_watermark_state`).
    """

    kind = "spec_decode_outputs"


class BlockDiffusionGraphInputs(GraphGroup[str, Any]):
    """A block-diffusion denoiser graph's named inputs, keyed by its fields.

    The keys are the
    :class:`~max.pipelines.lib.role_contracts.BlockDiffusionInputs` fields,
    in their order, so a serving engine finds each input by name.
    """

    kind = "block_diffusion_inputs"


class DecoderGraphInputs(GraphGroup[str, Any]):
    """A decoder graph's named inputs, keyed by the decoder's input fields.

    A decoder registered by role takes its fields in an order it may choose,
    so a serving engine finds each one by name. A field that is one input is
    a direct leaf, such as ``tokens``; the rest are groups or trees of them,
    such as the ``kv`` tree.
    """

    kind = "decoder_inputs"


_G = TypeVar("_G", Logits, HiddenStates, ConvStates, SparseIndices)


class DecoderOutputs(
    GraphGroup[
        str,
        Logits[_TensorT] | HiddenStates[_TensorT] | ConvStates | SparseIndices,
    ]
):
    """A decoder graph's named outputs.

    ``logits`` holds a :class:`Logits` group. ``hidden_states``, when the
    decoder returns any, holds a :class:`HiddenStates` group. Further
    entries hold the :class:`ConvStates` or :class:`SparseIndices` groups the
    decoder returns, such as a ``topk_indices`` :class:`SparseIndices` group.
    """

    kind = "decoder_outputs"

    def group(self, name: str, cls: type[_G]) -> _G:
        """Returns the output group named ``name``, checked to be a ``cls``.

        Args:
            name: The output's key, such as ``"topk_indices"``.
            cls: The group class the entry must be an instance of.

        Returns:
            The group stored under ``name``.

        Raises:
            KeyError: If the outputs hold no entry named ``name``.
            AssertionError: If the entry is not a ``cls``.
        """
        group = self[name]
        assert isinstance(group, cls), f"{name} is a {type(group).__name__}"
        return group

    @property
    def logits(self) -> Logits[_TensorT]:
        """The decoder's :class:`Logits` group, stored under ``logits``.

        Raises:
            KeyError: If the outputs hold no ``logits`` entry.
            AssertionError: If the entry is not a :class:`Logits` group.
        """
        logits = self["logits"]
        assert isinstance(logits, Logits), (
            f"logits is a {type(logits).__name__}"
        )
        return logits

    @property
    def hidden_states(self) -> HiddenStates[_TensorT]:
        """The decoder's :class:`HiddenStates` group, under ``hidden_states``.

        Raises:
            KeyError: If the outputs hold no ``hidden_states`` entry.
            AssertionError: If the entry is not a :class:`HiddenStates` group.
        """
        states = self["hidden_states"]
        assert isinstance(states, HiddenStates), (
            f"hidden_states is a {type(states).__name__}"
        )
        return states


def group_fields(groups: Mapping[str, Mapping[str, _V]]) -> dict[str, _V]:
    """Returns the fields of a mapping of groups, merged under their own names.

    The function walks the groups in the mapping's order and copies each
    group's entries into one dict, one level deep: a group nested inside a
    group stays a single value. When two groups hold a field of the same name,
    the later group's value wins. A graph whose inputs are grouped by kind
    passes the result as keyword arguments, one per field.

    Args:
        groups: The groups, keyed by group name.

    Returns:
        A dict from each field name to its value.
    """
    fields: dict[str, _V] = {}
    for group in groups.values():
        fields.update(group)
    return fields
