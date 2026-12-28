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
"""The inputs and outputs of each role a registered module fills.

An architecture registers a module class per role in
:attr:`~max.pipelines.lib.arch_lookup.SupportedArchitecture.modules`: a
:class:`~max.nn.Module` (ModuleV3) or a graph-API
:class:`~max.nn.legacy.Module`. The framework builds the role's graph and
batches from the contract here, so the module's ``forward`` (``__call__`` for
a graph-API module) takes the role's inputs and returns its outputs. A
ModuleV3 module sees :class:`~max.tensor.Tensor` fields, and a graph-API
module :class:`~max.graph.TensorValue` fields.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Generic

from max import tree
from max.graph import BufferValue
from max.tensor import Tensor
from typing_extensions import TypeVar

from .interfaces.pipeline_model import ModuleV3Outputs
from .output_tail import AllRows, LastRows, VerifyRows

__all__ = [
    "BlockDiffusionInputs",
    "BlockDiffusionOutputs",
    "BroadcastsVerifyRange",
    "DecoderInputs",
    "DecoderOutputs",
    "RowDecoderInputs",
    "StageOutputs",
    "VisionInputs",
]


TensorT = TypeVar("TensorT", default=Tensor)
"""The tensor type a decoder's fields hold: a ModuleV3
:class:`~max.tensor.Tensor` or a graph-API :class:`~max.graph.TensorValue`.
"""

_LeafT = TypeVar("_LeafT")
_SignalT = TypeVar("_SignalT", default=BufferValue)


@tree.dataclass(frozen=True, kw_only=True)
class VisionInputs(Generic[_LeafT]):
    """The image embeddings a ``DECODER`` merges into its token stream.

    The framework passes them when a ``VISION`` module is registered. On a
    batch without new images both are empty.
    """

    embeddings: _LeafT
    """The encoded images, shape ``[num_image_tokens, hidden_size]``,
    replicated on every device of the decoder's mesh."""

    scatter_indices: _LeafT
    """Each embedding row's position in the decoder's tokens, shape
    ``[num_image_tokens]``, replicated like :attr:`embeddings`."""


@tree.dataclass(frozen=True, kw_only=True)
class DecoderInputs(Generic[TensorT, _SignalT]):
    """The inputs of a ``DECODER`` module's ``forward``.

    The decoder graph takes the fields in this order, which is the canonical
    order of the design's role contract. A field that is ``None`` is not a
    graph input: the framework sets each optional field only when the
    deployment needs it.
    """

    tokens: TensorT
    """The batch's ragged tokens, shape ``[total_seq_len]``."""

    vision: VisionInputs[TensorT] | None = None
    """The batch's image embeddings, when a ``VISION`` module is registered."""

    input_row_offsets: TensorT
    """Each sequence's start in :attr:`tokens`, shape ``[batch_size + 1]``."""

    token_positions: TensorT | None = None
    """Each ragged token's absolute sequence position, when declared."""

    host_input_row_offsets: TensorT | None = None
    """A CPU copy of :attr:`input_row_offsets`, under data parallelism.

    It bounds each replica's slice of the batch without a device-to-host
    copy inside the graph.
    """

    return_n_logits: TensorT | None = None
    """How many logits per sequence to return, a CPU tensor of shape ``[1]``,
    for a graph that takes the count rather than the host's rows."""

    logit_rows: TensorT | LastRows | VerifyRows | AllRows | None = None
    """The rows of the batch's hidden states the head projects, a flat
    rank-1 integer tensor (``int32``, or the offsets' dtype for derived
    trailing rows) on the decoder's first device.

    The host builds and uploads it each step, except for ``LAST`` rows, which
    the graph builds from ``input_row_offsets`` and takes no input for. A
    graph-API decoder that takes a count instead leaves it ``None``; a
    ModuleV3 decoder reads :class:`RowDecoderInputs`, where it is always
    set. Under data parallelism the graph takes no rows: each replica
    derives its frame from its own offsets or hidden rows.
    """

    data_parallel_splits: TensorT | None = None
    """Each replica's first sequence, a CPU ``int64`` tensor of shape
    ``[data_parallel_degree + 1]``, under data parallelism.

    Replica ``i`` serves sequences ``data_parallel_splits[i]`` up to
    ``data_parallel_splits[i + 1]``.
    """

    signals: tuple[_SignalT, ...] | None = None
    """The allreduce signal buffers, one per device, of a graph-API decoder.

    A multi-device graph-API decoder takes them, and so does one that sets
    ``always_signal_buffers``, unless it sets ``supports_pure_collectives``
    and ``MODULAR_MAX_ENABLE_PURE_DISTRIBUTED_OPS`` is ``1``. A ModuleV3
    decoder never sees them: its compiled graph adds its own, where its
    ``input_layout`` names them. Runtime inputs hold driver buffers;
    graph-API inputs hold buffer values by default.
    """

    kv: Any
    """The KV cache inputs, in the tree the config's KV params declare with
    ``get_symbolic_inputs()``."""

    batch_context_lengths: tuple[TensorT, ...] | None = None
    """Each data-parallel replica's page-aligned KV context length, a CPU
    ``int32`` tensor of shape ``[1]`` per replica. A decoder that sets
    ``takes_total_context_length`` takes each replica's total context length
    instead, a CPU ``uint32`` per device. The graph takes them as the
    ``length`` or ``total_length`` of a
    :class:`~max.nn.legacy.graph_groups.BatchContext` group.

    Set when the config sets
    :attr:`~max.pipelines.lib.registration_runtime.DeploymentConfig.takes_batch_context_lengths`,
    as the MLA family does to size its prefill buffers without a
    device-to-host copy.
    """

    ep: Any = None
    """The expert-parallel exchange's buffers, under expert parallelism. A
    ModuleV3 decoder gets them as :class:`~max.nn.ep.EPBuffers` and passes
    them to its MoE layers. The graph takes them as the per-device inputs of
    :func:`~max.nn.ep.init.payload_types`, which a graph-API decoder reads
    itself."""

    hisparse: tuple[TensorT, ...] | None = None
    """Host and hot page tables per device, followed by the host mirror."""

    lora: tuple[TensorT, ...] | None = None
    """The LoRA routing and adapter inputs, when serving LoRA adapters.

    The framework binds them into the decoder's LoRA layers before it calls
    the decoder, so a decoder doesn't read them.
    """

    constants: Any = None
    """The checkpoint-backed deployment inputs, held for the model lifetime."""

    state: tuple[Any, ...] | None = None
    """The decoder's per-request state, in the order its
    :class:`~max.pipelines.lib.request_state.RequestStateStore` declares:
    tensors, or buffers for state the graph updates in place. The
    architecture defines what each one holds.
    """

    scratch: tuple[Any, ...] | None = None
    """The workspace buffers the decoder declares with ``scratch_types``, in
    its order (see :mod:`~max.pipelines.lib.decoder_scratch`). The same
    buffers come every step, and nothing in them outlives one."""

    stage_boundary: Any = None
    """What the previous pipeline stage's decoder returned, in the tree it
    returned it, on a stage after the first (see
    :attr:`~max.pipelines.lib.pipeline_stage.PipelineStage.boundary_types`).
    A stage before the last returns such a tree in place of
    :class:`DecoderOutputs`. A stage that also returns captures returns this
    tree in a :class:`StageOutputs`."""


@tree.dataclass(frozen=True, kw_only=True)
@dataclass(frozen=True, kw_only=True)
class RowDecoderInputs(DecoderInputs[TensorT, _SignalT]):
    """The inputs of a ModuleV3 ``DECODER`` module's ``forward``.

    The same fields as :class:`DecoderInputs`, with ``logit_rows`` always
    set to a row tensor or a :class:`~max.pipelines.lib.output_tail.LastRows`,
    :class:`~max.pipelines.lib.output_tail.VerifyRows` or
    :class:`~max.pipelines.lib.output_tail.AllRows` marker that the decoder
    or tail materialises from the graph's offsets, count or hidden rows, so
    a decoder reads it without a ``None`` check. The exported graph's inputs
    are the same as for :class:`DecoderInputs`.
    """

    # field() drops the parent's ``None`` default, which a bare annotation
    # would inherit.
    logit_rows: TensorT | LastRows | VerifyRows | AllRows = field()
    """The rows of the batch's hidden states the head projects, or
    :class:`~max.pipelines.lib.output_tail.LastRows` for each request's last
    or :class:`~max.pipelines.lib.output_tail.VerifyRows` for a verify's, or
    :class:`~max.pipelines.lib.output_tail.AllRows` for an ``ALL`` step."""


class BroadcastsVerifyRange:
    """Marks a decoder whose plain ``VERIFY`` broadcasts one range.

    Such a decoder keeps the single range its gather built before the tail
    owned the rows, which avoids a cross-device rebind of the shared
    symbolic length.
    """


DecoderOutputs = ModuleV3Outputs
"""The outputs of a ``DECODER`` module's ``forward``.

Generic over the same tensor type as :class:`DecoderInputs`.
"""


@dataclass(frozen=True, kw_only=True)
class StageOutputs(Generic[TensorT]):
    """The outputs of a ``DECODER`` on a pipeline stage before the last.

    A decoder returns them when it also returns the captures of its
    layer taps. The captures are never a graph output.
    """

    handoff: tree.Tree[TensorT]
    """What the stage gives the next stage, as its
    :attr:`DecoderInputs.stage_boundary`."""

    captures: TensorT
    """The captures of the selected layers that the stage holds."""


@tree.dataclass(frozen=True, kw_only=True)
class BlockDiffusionInputs(Generic[TensorT]):
    """The inputs of a ``BLOCK_DIFFUSION`` module's ``forward``.

    One denoise step over the batch's canvases. The framework builds every
    field, and the graph takes them in this order, named by a
    :class:`~max.nn.legacy.graph_groups.BlockDiffusionGraphInputs`. The
    ``DECODER`` has already committed each request's context into the KV
    cache. The step reads that context and writes the canvas's keys and
    values into the slots after it, without advancing the committed length.
    """

    tokens: TensorT
    """The canvases' token ids, shape ``[total_seq_len]``, concatenated in
    batch order."""

    input_row_offsets: TensorT
    """Each canvas's start in :attr:`tokens`, shape ``[batch_size + 1]``."""

    sc_logits: TensorT
    """The self-conditioning signal: the previous step's
    :attr:`BlockDiffusionOutputs.logits`, a ``bfloat16`` tensor of shape
    ``[total_seq_len, vocab_size]``."""

    sc_enabled: TensorT
    """Whether :attr:`sc_logits` holds a previous step's logits, a
    ``float32`` tensor of shape ``[1]`` shared by the whole batch: zero on
    the batch's first denoise step and one on every later step."""

    temperature: TensorT
    """The step's sampling temperature, a ``float32`` tensor of shape
    ``[1]`` that the denoiser divides the logits by."""

    kv: Any
    """The KV cache inputs, in the tree the config's KV params declare with
    ``get_symbolic_inputs()``."""


@tree.kind("block_diffusion_outputs")
@tree.dataclass(frozen=True, kw_only=True)
class BlockDiffusionOutputs(Generic[TensorT]):
    """The outputs of a ``BLOCK_DIFFUSION`` module's ``forward``.

    The graph returns them in this order. :attr:`logits` feeds the next
    step's :attr:`BlockDiffusionInputs.sc_logits`. The block-diffusion
    pipeline samples each token from :attr:`top_k_probs` and
    :attr:`top_k_indices`, accepts tokens by :attr:`entropy`, and stops a
    canvas once :attr:`argmax` is stable and its mean entropy is low.
    """

    logits: TensorT
    """The logits divided by :attr:`BlockDiffusionInputs.temperature`,
    ``bfloat16`` of shape ``[total_seq_len, vocab_size]``."""

    argmax: TensorT
    """Each token's highest-scoring id under :attr:`logits`, ``int64`` of
    shape ``[total_seq_len]``."""

    top_k_probs: TensorT
    """Each token's ``k`` largest probabilities under the softmax of
    :attr:`logits`, ``float32`` of shape ``[total_seq_len, k]``, where the
    module sets ``k``."""

    top_k_indices: TensorT
    """The ids of :attr:`top_k_probs`, ``int64`` of shape
    ``[total_seq_len, k]``."""

    entropy: TensorT
    """Each token's entropy over the full vocabulary under the softmax of
    :attr:`logits`, ``float32`` of shape ``[total_seq_len]``."""
