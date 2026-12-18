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
"""The call a spec-decode driver makes of one kind of target."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, TypeVar, runtime_checkable

from max.driver import Buffer, Device
from max.graph import BufferType, TensorType, Value
from max.nn.legacy.layer import Module
from max.nn.outputs import ReturnHiddenStates
from max.pipelines.context import TextContext

if TYPE_CHECKING:
    from ..block_driver import BlockProposer, SpecWatermark
    from ..config import SpeculativeConfig
    from ..driver import SequentialProposer
    from . import VerifyFn


STAGE_BOUNDARY = "stage_boundary"
"""The key of a driver batch's ``extra`` that holds a later pipeline stage's
boundary: the previous stage's hidden states per device, over the merged
verify window."""


def _default_ep_input_types(target: Any) -> Sequence[TensorType | BufferType]:
    """Returns no expert-parallel inputs."""
    del target
    return ()


def _default_ep_input_tree(target: Any) -> object | None:
    """Names no expert-parallel inputs."""
    del target
    return None


def _default_ep_tail(target: Any) -> bool:
    """Returns whether the target declares its collective buffers undivided."""
    del target
    return False


def _default_batch_distributed_buffers(
    target_inputs: Any,
) -> tuple[Sequence[Buffer] | None, Sequence[Buffer]]:
    """Returns the context lengths and EP buffers the target's batching made.

    It reads them under the names DeepseekV3's batch inputs carry them.
    """
    return (
        getattr(target_inputs, "batch_context_lengths", None),
        tuple(getattr(target_inputs, "ep_inputs", None) or ()),
    )


def _default_check(
    speculative: SpeculativeConfig, structured_output: bool
) -> None:
    """Accepts every speculative config."""
    del speculative, structured_output


def _default_trailing_input_types(target_config: Any) -> list[TensorType]:
    """Returns no inputs past the canonical tail."""
    del target_config
    return []


def _default_takes_vision_inputs(target_config: Any) -> bool:
    """Preserves architecture-declared vision inputs by default."""
    del target_config
    return True


def _default_trailing_input_tree(
    target_config: Any,
) -> Mapping[str, object] | None:
    """Names no inputs past the canonical tail."""
    del target_config
    return None


def _default_hisparse_input_types(
    target_config: Any,
) -> Sequence[TensorType | BufferType]:
    """Returns no HiSparse inputs when latent pages stay resident."""
    del target_config
    return ()


def _default_trailing_buffers(
    target_config: Any,
    contexts: Sequence[TextContext],
    devices: Sequence[Device],
) -> list[Buffer]:
    """Returns no batch inputs past the canonical tail."""
    del target_config, contexts, devices
    return []


def _default_batch_trailing_buffers(target_inputs: object) -> list[Buffer]:
    """Returns no batch inputs from the target's own batch processor."""
    del target_inputs
    return []


def _default_extra(
    target_config: Any, trailing: Sequence[Value[Any]]
) -> dict[str, Any]:
    """Returns nothing for a driver batch's ``extra``."""
    del target_config, trailing
    return {}


def _default_replay_enabled(pipeline_config: Any, target_config: Any) -> bool:
    """Compiles no replay graph."""
    del pipeline_config, target_config
    return False


def _default_replay_input_types(
    target_config: Any,
) -> Sequence[TensorType | BufferType]:
    """Returns no inputs only a replay graph takes."""
    del target_config
    return []


def _default_batch_replay_buffers(target_inputs: object) -> list[Buffer]:
    """Returns no replay inputs from the target's own batch processor."""
    del target_inputs
    return []


def _default_takes_prefill_rows(target_config: Any) -> bool:
    del target_config
    return False


def always_takes_prefill_rows(target_config: Any) -> bool:
    """Returns that every method of this adapter commits a prefill row."""
    del target_config
    return True


def _default_block_proposer(
    verify: VerifyFn,
    draft: Module,
    draft_config: Any,
    speculative: SpeculativeConfig,
) -> BlockProposer[Any, Any] | None:
    """Returns ``None``: the method's own proposer runs the draft."""
    del verify, draft, draft_config, speculative
    return None


def _default_sequential_proposer(
    verify: VerifyFn,
    draft: Module,
    draft_config: Any,
    speculative: SpeculativeConfig,
) -> SequentialProposer[Any] | None:
    """Returns ``None``: the method's own proposer runs the draft."""
    del verify, draft, draft_config, speculative
    return None


def verify_lengths(contexts: Sequence[TextContext]) -> list[int]:
    """Returns each request's verify-forward length.

    That is its tokens and the drafts it verifies, which the pipeline stages
    on the context first.
    """
    return [
        ctx.tokens.active_length
        + len(ctx.spec_decoding_state.draft_tokens_to_verify)
        for ctx in contexts
    ]


@runtime_checkable
class ReplayBatching(Protocol):
    """The hooks of a target's batch processor once replay is enabled.

    These hooks keep per-batch state (the planned rows and the KV writes a
    submission covers), which an adapter's stateless fields cannot, so the
    pipeline calls them on the target's own batch processor.
    """

    def bind_kv_params(self, kv_params: Any) -> None:
        """Binds the KV tree the pipeline serves.

        Its leaf ids carry the pairing's child names, which are the keys the
        block manager registers write ranges under.
        """
        ...

    def settle_replay(self, inputs: Any, draft_width: int | None) -> bool:
        """Returns whether the replay graph runs a batch about to execute.

        A batch it declines runs the full graph and carries no replay inputs
        afterwards.
        """
        ...

    def record_submission(self, inputs: Any) -> None:
        """Records the KV writes of the graph that just returned normally."""
        ...

    def begin_captured_submission(self, inputs: Any) -> None:
        """Resets before a captured submission refreshes its buffers."""
        ...

    def on_captured_submission_success(
        self, inputs: Any, draft_width: int | None
    ) -> None:
        """Records the KV writes of a captured submission that returned."""
        ...

    def finalize_kv_cache_writes(self, contexts: Sequence[TextContext]) -> None:
        """Publishes the recorded KV writes before the pipeline's cache step."""
        ...


@dataclass(frozen=True)
class TracedSpecGraph:
    """The module a fused ModuleV3 spec graph compiles from, as traced."""

    module: Any
    """The module to compile. It takes the fused module's named input tree
    as its one argument, and returns the spec outputs by group."""
    input_tree: Mapping[str, object]
    """The graph's input types, in the fused module's named tree."""
    step_limits: object | None = None
    """The steps the graph runs, for an engine to schedule within, or
    ``None`` when it runs any step."""
    host_inputs: frozenset[int] = frozenset()
    """The inputs the graph takes on the host, by leaf position."""
    dim_names: Mapping[str, str] = field(default_factory=dict)
    """The driver's dim each symbolic dim of the graph stands for, where the
    trace renamed it. An export bounds the dim as that one."""


@dataclass(frozen=True)
class SpecGraphTrace:
    """How a target traces the fused ModuleV3 spec graph itself.

    For example, a static-shape backend traces it once per step shape, as
    the branches of one shape dispatch.
    """

    context: Callable[[], AbstractContextManager[object]]
    """Entered while the graph's inputs are declared, traced and compiled."""
    trace: Callable[[Any, Mapping[str, object]], TracedSpecGraph]
    """Takes the fused module and its named input tree, and returns the
    module to compile in its place."""
    tile_based_fusion: bool = False
    """Whether the graph compiles under the tile-based programming model."""
    k_major_matmul_weights: bool = True
    """Whether fusion may store the graph's constant matmul weights as
    ``[N, K]``."""


def _default_graph_trace(
    pipeline_config: Any, max_batch_size: int
) -> SpecGraphTrace | None:
    """Traces the graph once, over symbolic dims."""
    del pipeline_config, max_batch_size
    return None


@dataclass(frozen=True, kw_only=True)
class TargetAdapter:
    """How a spec-decode driver calls a target architecture's module.

    A field a target leaves out takes a default: one KV leaf, no
    expert-parallel inputs, nothing past the canonical tail, and the
    method's own proposer. ``verify`` has none.
    """

    primary_kv: str = ""
    """The KV leaf a driver dispatches the target over; ``""`` for a target
    with one leaf."""

    verify: Callable[[Module, Any, ReturnHiddenStates, Any], VerifyFn]
    """Returns how a built target module verifies under a driver."""

    ep_input_tree: Callable[[Any], object | None] = _default_ep_input_tree
    """Returns the group that names a built target module's expert-parallel
    inputs, such as its ``EPBatchManager``'s ``input_tree()``, or ``None``
    when expert parallelism is off. Its leaves are the inputs, and an export
    names them by it."""

    ep_input_types: Callable[[Any], Sequence[TensorType | BufferType]] = (
        _default_ep_input_types
    )
    """Returns a built target module's expert-parallel inputs when no group
    names them, as for a target whose expert-parallel slot also carries
    other state. Its fused graph's inputs then stay unnamed."""

    ep_tail: Callable[[Any], bool] = _default_ep_tail
    """Returns whether the target declares its expert-parallel buffers on a
    signature that is not distributed.

    The canonical spec signature declares them beside data parallelism, which
    is where every pairing that runs EP today puts it. An EP target at one
    attention replica -- one expert rank per device, no replica axis -- has no
    data-parallel inputs to declare them beside, so it names the tail here
    instead: its expert-parallel inputs are then declared after the KV tree
    and nothing else of the distributed group is. ``False`` for every target that
    keeps them on the distributed signature."""

    hisparse_input_types: Callable[[Any], Sequence[TensorType | BufferType]] = (
        _default_hisparse_input_types
    )
    """Returns the target's HiSparse input types from its config."""

    batch_distributed_buffers: Callable[
        [Any], tuple[Sequence[Buffer] | None, Sequence[Buffer]]
    ] = _default_batch_distributed_buffers
    """Returns the per-device context lengths and the expert-parallel
    buffers the target's batch processor prepared."""

    check: Callable[[SpeculativeConfig, bool], None] = _default_check
    """Raises if the target can't verify under the speculative config."""

    relaxed_thinking_acceptance: bool = True
    """Whether a reasoning model's drafts may be accepted under the relaxed
    in-thinking rule, which adds the ``in_thinking_phase`` input."""

    fold_index_glue: bool = False
    """Whether the accept path answers its per-step index glue in one
    launch, the folded ops a target opts into; the default keeps the
    whole-tensor op chains."""

    prepares_every_batch: bool = False
    """Whether the target's own batch processor prepares every batch of the
    pairing, as it does a distributed one."""

    host_token_domain: bool = False
    """Whether the fused graph takes its tokens, drafts and sampling
    parameters on the host, for a target whose backend has no kernels for
    the token bookkeeping between the verify and the draft."""

    verify_commits_long_rows: bool = False
    """Whether the target's verify commits a row longer than one token and
    its drafts, at the row's last real token, in every recurrent leaf it
    keeps. An engine may then mix a prompt row into a verify step."""

    verify_takes_prefill_rows: Callable[[Any], bool] = (
        _default_takes_prefill_rows
    )
    """Returns whether the verify commits a prefill row that rides a verify
    step. An engine may then mix a prompt row into the step."""

    successor_replay: bool = False
    """Whether an engine replays a cached prompt row's boundary token
    for the draft head."""

    per_row_verify_methods: frozenset[str] = frozenset()
    """The speculative methods whose verify path wires per-row prefix
    selection into the graph; an export may ask for per-row verify only
    under one of them."""

    merged_rows_marker_methods: frozenset[str] = frozenset()
    """The speculative methods whose per-row block verify needs the
    ``merged_rows`` host-marker input, which pins ``merged_seq_len`` for
    the block driver's width read: the DSV4.1 ``image_token_mask``
    pattern, for a route that does not already carry a pin. A route that
    already pins the dim, as DSV4.1's own does, must not opt in: its
    engine contract validates the input list strictly, and a second pin
    would fail it. The driver declares the marker only under one of
    these methods and per-row verify together."""

    per_row_verify_layout_error: (
        (Callable[[int, bool, int, int], str | None]) | None
    ) = None
    """Returns why an export layout cannot serve the per-row verify its
    method wires, or ``None`` when it can. The arguments are the export's
    data-parallel degree, HiSparse flag, decode-context-parallel degree
    and device count. ``None`` (unset) serves every layout the method
    does, the behavior of every adapter that has not checked layouts
    apart."""

    head_score_methods: frozenset[str] = frozenset()
    """The speculative methods whose drafter wires a checkpoint confidence
    head into its graph; an export may ask for the ``head`` score source
    only under one of them."""

    signal_buffer_index: int | None = None
    """Where a ModuleV3 target's fused graph takes its signal buffers, on
    every device count, for an engine that binds them there. It counts the
    inputs of an undistributed, text-only signature; the distributed inputs
    and the image rows come ahead of it. ``None`` takes them after every
    other input, and none on one device."""

    takes_vision_inputs: Callable[[Any], bool] = _default_takes_vision_inputs
    """Whether the deployment takes the architecture's cached vision inputs."""

    trailing_input_types: Callable[[Any], Sequence[TensorType | BufferType]] = (
        _default_trailing_input_types
    )
    """Returns the inputs the target's call takes past the canonical tail."""

    trailing_input_tree: Callable[[Any], Mapping[str, object] | None] = (
        _default_trailing_input_tree
    )
    """Returns the groups an exported graph names :attr:`trailing_input_types`
    by, in order; ``None`` leaves the graph's inputs unnamed."""

    trailing_buffers: Callable[
        [Any, Sequence[TextContext], Sequence[Device]], list[Buffer]
    ] = _default_trailing_buffers
    """Returns a batch's trailing values that no KV child holds."""

    batch_trailing_buffers: Callable[[object], list[Buffer]] = (
        _default_batch_trailing_buffers
    )
    """Returns the trailing values the target's batch processor prepared."""

    extra: Callable[[Any, Sequence[Value[Any]]], dict[str, Any]] = (
        _default_extra
    )
    """Returns what the target's call reads of the trailing graph inputs."""

    replay_enabled: Callable[[Any, Any], bool] = _default_replay_enabled
    """Returns whether the pairing compiles a second, replay graph beside the
    full one, given the pipeline config and the target's config.

    The replay graph takes :attr:`replay_input_types` after every input of the
    full graph, and runs the batches whose target batch processor prepared
    those inputs. The target's batch processor must then implement
    :class:`ReplayBatching`."""

    replay_input_types: Callable[[Any], Sequence[TensorType | BufferType]] = (
        _default_replay_input_types
    )
    """Returns the inputs only the replay graph takes, last of all."""

    batch_replay_buffers: Callable[[object], list[Buffer]] = (
        _default_batch_replay_buffers
    )
    """Returns the values of :attr:`replay_input_types` the target's batch
    processor prepared; empty for a batch that runs the full graph."""

    replay_extra: Callable[[Any, Sequence[Value[Any]]], dict[str, Any]] = (
        _default_extra
    )
    """Returns what the target's call reads of the replay graph's inputs,
    added to a driver batch's ``extra``."""

    block_proposer: Callable[
        [VerifyFn, Module, Any, SpeculativeConfig],
        BlockProposer[Any, Any] | None,
    ] = _default_block_proposer
    """Returns the proposer of a draft that runs on the target's own state,
    or ``None`` for a draft its method's proposer runs."""

    sequential_proposer: Callable[
        [VerifyFn, Module, Any, SpeculativeConfig],
        SequentialProposer[Any] | None,
    ] = _default_sequential_proposer
    """Returns the proposer of a one-token-per-step draft that runs on the
    target's own module, or ``None``."""

    speculates_on_last_stage: bool = False
    """Whether the fused graph builds as the last of several pipeline
    stages: the verify starts the stage's layers from the previous stage's
    hidden states, which reach it in a driver batch's ``extra`` under
    :data:`STAGE_BOUNDARY`, and the draft reads only what the last stage
    holds."""

    graph_trace: Callable[[Any, int], SpecGraphTrace | None] = (
        _default_graph_trace
    )
    """Returns how the target traces the fused ModuleV3 graph, given the
    pipeline config and the largest batch, or ``None`` for one trace over
    symbolic dims."""

    watermark: SpecWatermark | None = None
    """The text watermark a ``speculative.watermark`` export builds into the
    target's block draft, or ``None`` for a target that provides none."""

    by_method: Mapping[str, TargetAdapter] = field(default_factory=dict)
    """The adapter to use under a speculative method, where it differs.

    A field is read from here only where its accessor resolves the
    adapter under the method, through ``_adapter(target_arch, method)``.
    Every other field comes from the trunk adapter, even where its
    accessor takes the method."""
    served_spec_methods: frozenset[str] = frozenset()
    """The speculative methods this target serves. Read by a target's
    own config when it sizes caches or refuses a method, so the answer
    comes from the adapter the registry holds, not a second list."""


_AdapterT = TypeVar("_AdapterT")


class LazyByMethod(Mapping[str, _AdapterT]):
    """One method's adapter, loaded on first lookup.

    A model registers the class with a loader that imports its own
    method adapter, which imports the registering module back, so the
    import waits for a pairing to ask for the method.
    """

    def __init__(self, method: str, load: Callable[[], _AdapterT]) -> None:
        self._method = method
        self._load = load
        self._adapter: _AdapterT | None = None

    def __getitem__(self, key: str) -> _AdapterT:
        if key != self._method:
            raise KeyError(key)
        if self._adapter is None:
            self._adapter = self._load()
        return self._adapter

    def __iter__(self) -> Iterator[str]:
        yield self._method

    def __len__(self) -> int:
        return 1
