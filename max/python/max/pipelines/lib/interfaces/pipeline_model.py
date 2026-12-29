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
"""MAX pipeline model base classes for model execution."""

from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Generic

from max import functional as F
from max import tree
from max._artifact.vision import VisionMetadata
from max.driver import Buffer, Device
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, Value
from max.graph.ops._pure_collectives import use_pure_collectives
from max.graph.weights import WeightData, Weights, WeightsAdapter
from max.nn._weight_utils import (
    _SAFE_CAST_DTYPES,
    declaring_parameters,
    log_casts,
)
from max.nn.ep_config import EPConfig
from max.nn.kv_cache import (
    CacheLeafParamInterface,
    KVCacheInputs,
    KVCacheInputsPerDevice,
    KVCacheParamInterface,
    PagedCacheValues,
)
from max.nn.legacy.comm.ep import EPCommInitializer
from max.nn.legacy.layer import Module as LayerModule
from max.nn.module import Module as _ModuleV3
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.context import BaseContextType, LogProbabilities
from max.pipelines.kv_cache.config import (
    KVCacheConfig,
    cache_dtype_for_encoding,
)
from max.pipelines.lib.config.model_config import (
    _select_quantization_encoding,
)
from max.pipelines.lib.decode_buckets import (
    DecodeBuckets,
    default_decode_buckets,
)
from max.pipelines.lib.ep_initializer import EPInitializerLike
from max.pipelines.lib.graph_specs import (
    GraphRole,
    GraphSpec,
    _EagerCallable,
    compile_and_init_graphs,
)
from max.pipelines.lib.interfaces.arch_config import ArchConfig
from max.pipelines.lib.output_tail import (
    TailOutputs,
    without_last_rows_input,
)
from max.pipelines.lib.shape_dispatch import StepLimits
from max.pipelines.lib.utils import (
    CompilationTimer,
    parse_state_dict_from_weights,
    start_checkpoint_prefetch,
)
from max.pipelines.lib.weight_transform import WeightEntry
from max.pipelines.lora import (
    LoRAManagerV3,
    LoRATargetModule,
)
from max.pipelines.modeling.config_enums import (
    SupportedEncoding,
    supported_encoding_dtype,
)
from max.pipelines.speculative.spec_input_types import (
    SpecDecodeGraphInputs,
    SpecDecodeInputTypeSpec,
    spec_decode_input_tree,
    spec_decode_tail_groups,
)
from max.pipelines.weights.weight_loading import auto_cast_weights_from_env
from max.profiler import traced
from max.tensor import Tensor, default_dtype
from max.tensor.compilation import CompiledCallable
from transformers import PreTrainedConfig
from typing_extensions import TypeVar

if TYPE_CHECKING:
    from max.pipelines.lib.arch_lookup import SupportedArchitecture
    from max.pipelines.lib.config import PipelineConfig
    from max.pipelines.lib.memory_plan import MemoryPlan

    from .batch_processor import BatchProcessor

logger = logging.getLogger("max.pipelines")


def _cast_to_parameter_dtypes(
    module: Any, state_dict: dict[str, Any]
) -> dict[str, Any]:
    """Casts float checkpoint weights to their parameter's dtype.

    ModuleV3 models have strict dtype checks: a weight's dtype must match its
    parameter's, so a float32 checkpoint can't load into a bfloat16 module
    without a cast. This function converts each ``WeightData`` value whose
    dtype and parameter dtype are both float32, bfloat16 or float16, and returns
    every other value unchanged. The conversion runs in the current process
    through ``WeightData.astype()``. That lets it work inside a daemonic
    serve worker, which can't start the child process that
    ``compile(auto_cast=True)`` compiles in. Setting
    ``MODULAR_AUTO_CAST_WEIGHTS=false`` turns the cast off. ``log_casts()``
    reports all the casts in one warning.

    Args:
        module: The ModuleV3 module whose parameters set the target dtypes.
        state_dict: The checkpoint weights, keyed by parameter name.

    Returns:
        A copy of ``state_dict`` with the cast weights, or ``state_dict``
        itself when the cast is off.
    """
    if not auto_cast_weights_from_env():
        return state_dict
    dtypes = {name: param.dtype for name, param in module.parameters}
    adapted = dict(state_dict)
    casts: dict[tuple[DType, DType], int] = {}
    for name, value in state_dict.items():
        dtype = dtypes.get(name)
        if (
            isinstance(value, WeightData)
            and dtype is not None
            and value.dtype != dtype
            and {value.dtype, dtype} <= _SAFE_CAST_DTYPES
        ):
            adapted[name] = value.astype(dtype)
            cast = (value.dtype, dtype)
            casts[cast] = casts.get(cast, 0) + 1
    log_casts(casts)
    return adapted


_EPInitT = TypeVar("_EPInitT", bound=EPInitializerLike)


def compile_ep_init(
    session: InferenceSession,
    ep_config: EPConfig,
    initializer_cls: Callable[[EPConfig], _EPInitT],
) -> tuple[_EPInitT, dict[str, CompiledCallable[..., Any]]]:
    """Compiles the expert-parallel handshake as the ``ep_init`` graph role.

    It touches no device, so a build on virtual devices, which can't run the
    handshake, still records the graph its serving engine runs.

    Args:
        session: The session that compiles the handshake graph.
        ep_config: The EP configuration.
        initializer_cls: Makes the initializer: the one of the model's module
            API.

    Returns:
        The EP communication initializer, whose ``run_init`` does the device
        work, and the compiled handshake graph keyed by
        :attr:`GraphRole.EP_INIT`.
    """
    initializer = initializer_cls(ep_config)
    # "graph", because the handshake these lines would otherwise seem to cover
    # runs in `run_init` afterwards. It is a collective, so its wall clock
    # includes waiting for the slowest rank, which does not belong in a
    # compile-time number.
    with CompilationTimer("ep_init graph") as timer:
        init = initializer.init_module()
        timer.mark_build_complete()
        modules = compile_and_init_graphs(
            session,
            {GraphRole.EP_INIT: GraphSpec(init, "ep_init", init.input_types())},
        )
    return initializer, modules


def init_ep_comm(
    session: InferenceSession,
    ep_config: EPConfig,
    initializer_cls: Callable[[EPConfig], _EPInitT],
) -> tuple[_EPInitT, dict[str, CompiledCallable[..., Any]]]:
    """Runs the expert-parallel handshake as the ``ep_init`` graph role.

    A pipeline keeps the returned graph in its ``compiled_modules``, so that
    ``max export`` records the handshake its serving engine runs.

    Args:
        session: The session that compiles and runs the handshake graph.
        ep_config: The EP configuration. The handshake sets its node ID.
        initializer_cls: Makes the initializer: the one of the model's module
            API.

    Returns:
        The initialized EP communication buffers, and the compiled handshake
        graph keyed by :attr:`GraphRole.EP_INIT`.
    """
    initializer, modules = compile_ep_init(session, ep_config, initializer_cls)
    initializer.run_init(modules[GraphRole.EP_INIT].engine_model)
    return initializer, modules


ArchConfigT = TypeVar("ArchConfigT")
_ModelConfigT = TypeVar("_ModelConfigT", default=Any)
_CompiledModelT = TypeVar("_CompiledModelT", default=Any)


class AlwaysSignalBuffersMixin:
    """Mixin for models that always require signal buffers.

    Use this for models that use VocabParallelEmbedding or other distributed
    components that always perform allreduce, even on single-device setups.

    Models using this mixin build graphs that always include signal buffer
    inputs, regardless of device count. This is typically because they use
    distributed embedding layers or other components that call allreduce
    operations unconditionally.
    """

    devices: list[Device]
    """Device list that must be provided by the model class."""

    pipeline_config: PipelineConfig
    """Pipeline config that must be provided by the model class."""

    supports_pure_collectives: ClassVar[bool] = False
    """Whether every collective the model builds has a pure form, so it takes
    no signal buffers while ``MODULAR_MAX_ENABLE_PURE_DISTRIBUTED_OPS`` is
    ``1``. Its graph must then declare no signal-buffer inputs."""

    @cached_property
    def signal_buffers(self) -> list[Buffer]:
        """Override to always create signal buffers.

        Models using this mixin have distributed components that always
        perform allreduce, even for single-device setups. Therefore,
        signal buffers are always required to match the graph inputs.

        In compile-only mode (virtual device mode), returns an empty list
        to avoid GPU memory allocation which is not supported.

        Returns:
            List of signal buffer tensors, one per device, or empty list
            in compile-only mode or when the graph compiler supplies them.
        """
        # The graph compiler allocates the buffers for the pure collectives, so a
        # second set would only take memory from the KV cache.
        # TODO(GEX-4624): Skipping the buffers also skips the NVLS multicast pool,
        # which is allocated with them. Allocate it on its own before a kernel
        # reads it (MulticastPool.ENABLED).
        if self.supports_pure_collectives and use_pure_collectives():
            return []
        # Import here to avoid circular dependency
        from max.nn.legacy.comm import MulticastPool, Signals

        # Signals.allocate initializes the signal buffers and enables p2p access
        buffers = Signals.allocate(self.devices)
        # The memory estimate charges the pool for these models too.
        MulticastPool.allocate(
            self.devices, self.pipeline_config.multicast_pool_bytes()
        )
        return buffers


@dataclass
class ModelOutputs:
    """Pipeline model outputs.

    Shape conventions below are for text-generation pipelines:

    - ``B``: batch size
    - ``V``: vocabulary size
    - ``H``: hidden-state width
    - ``T``: number of returned logit rows (depends on the row request)

    The shape depends on the :class:`~max.nn.outputs.LogitRows` a pipeline
    asks for. Unless we are running with spec decoding or echo, rows are the
    last token of every request: ``T = B``.
    """

    logits: Buffer
    """Primary logits buffer, shape ``[T, V]``.

    For text generation ``T`` is:
    - last rows: ``T = B`` (default)
    - verify rows: ``T = B * return_n_logits``
    - all rows: ``T = total_input_tokens``
    """

    next_token_logits: Buffer | None = None
    """Last-token logits, shape ``[B, V]``.

    A decoder that returns one ``logits`` tensor supplies none; the mapping
    that builds this sets it with :func:`next_token_logits_for`, which
    reuses :attr:`logits` under last rows. Otherwise the consumers read
    the last row of every request from :attr:`logits`.
    """

    next_tokens: Buffer | None = None
    """Next tokens the model sampled itself, int32 of shape ``[B]``.

    Set only for a batch where ``greedy_argmax_suffices`` holds, or where
    ``top_k_sampling_suffices`` holds and the model samples each row as the
    sampler would; the pipeline then uses these tokens instead of running
    the sampler and does not read :attr:`logits`, which a model may fill
    with any buffer of the right dtype (a vocab shard, say) rather than the
    full logits.
    """

    hidden_states: Sequence[Buffer] = ()
    """The declared taps' hidden-state buffers, in declaration order.

    A tap returns one ``[T_h, H]`` buffer on the first device, or one per
    device, in device order, when it is per-device.
    """


def next_token_logits_for(
    logits: Buffer,
    next_token_logits: Buffer | None,
    logit_row_kind: LogitRows,
) -> Buffer | None:
    """Returns the :attr:`ModelOutputs.next_token_logits` a mapping sets.

    Under last rows a one-logits decoder's tensor already holds each
    request's last row in request order, so the sampler reads it in place
    and the step pays no copy. Other rows leave the field unset, and the
    consumers gather the last rows from ``logits``.

    Args:
        logits: The step's row logits.
        next_token_logits: The decoder's own last-token logits, if any.
        logit_row_kind: The rows the decoder projected.

    Returns:
        ``next_token_logits`` when the decoder returned them, else
        ``logits`` under last rows, else ``None``.
    """
    if next_token_logits is None and logit_row_kind is LogitRows.LAST:
        return logits
    return next_token_logits


_OutputTensorT = TypeVar("_OutputTensorT", default=Tensor)


@tree.dataclass
class ModuleV3Outputs(Generic[_OutputTensorT]):
    """The outputs a ModuleV3 text model's ``forward`` returns.

    :class:`ModuleV3PipelineModelWithKVCache` maps these by name to
    :class:`ModelOutputs`; a field left ``None`` is not a graph output. The
    one logits tensor a converted decoder returns is
    :class:`~max.pipelines.lib.output_tail.TailOutputs`, which the same
    method maps. A registered graph-API decoder returns these fields as
    :class:`~max.graph.TensorValue`. Mach plans only the shared ``logits``
    entry, so a decoder that returns ``next_token_logits`` and
    ``logit_offsets`` does not serve there.
    """

    next_token_logits: _OutputTensorT | None = None
    """Last-token logits, shape ``[B, V]``, when the decoder returns them.

    Only graph-API decoders return it. A unified tail has none: its one logits tensor carries every projected
    row, and the consumers select each request's last row from it.
    """

    logits: _OutputTensorT | None = None
    """All or variable logits, shape ``[T, V]``, when the model returns them.

    When ``None``, :attr:`next_token_logits` also serves as
    :attr:`ModelOutputs.logits`.
    """

    logit_offsets: _OutputTensorT | None = None
    """Row offsets into :attr:`logits`, shape ``[B + 1]``; set with it.

    Only graph-API decoders return it.
    """

    hidden_states: _OutputTensorT | tuple[_OutputTensorT, ...] | None = None
    """Hidden states, when the model returns them.

    A graph-API decoder returns one tensor. The registered path returns one
    per declared tap, in declaration order.
    """

    state: tuple[_OutputTensorT, ...] | None = None
    """The per-request state a registered decoder returns for its next step,
    in the order its store declares (see
    :mod:`~max.pipelines.lib.request_state`). A decoder whose state the graph
    updates in place returns none."""


@dataclass(kw_only=True)
class ModelInputs:
    """Base class for model inputs.

    Use this class to encapsulate inputs for your model; you may store any
    number of dataclass fields.

    The following example demonstrates how to create a custom inputs class:

    .. code-block:: python

        from dataclasses import dataclass

        from max.driver import Buffer
        from max.dtype import DType
        from max.pipelines.lib.interfaces.pipeline_model import ModelInputs

        @dataclass
        class ReplitInputs(ModelInputs):
            tokens: Buffer
            input_row_offsets: Buffer

        # Create tensors
        tokens = Buffer.zeros((1, 2, 3), DType.int64)
        input_row_offsets = Buffer.zeros((1, 1, 1), DType.int64)

        # Initialize inputs
        inputs = ReplitInputs(tokens=tokens, input_row_offsets=input_row_offsets)

        # Access tensors
        assert inputs.tokens is tokens
        assert inputs.input_row_offsets is input_row_offsets
    """

    kv_cache_inputs: KVCacheInputs[Buffer, Buffer] | None = None
    """KV cache graph inputs holding every (DP replica x TP shard) device's
    inputs: a ``KVCacheInputs`` pytree (a per-device tuple leaf, or a dict
    of named subtrees for multi-cache models). ``max.tree.leaves``
    yields the full positional input list."""

    lora_buffers: tuple[Buffer, ...] = ()
    """ModuleV3 LoRA graph inputs (routing triple + per-slot adapter stacks)
    in ``LoRAManagerV3.symbolic_inputs`` order, set by the ModuleV3 batch
    processor; empty when ModuleV3 LoRA is off. The arch's ``buffers``
    property splices these onto the positional ABI tail."""

    vision_embeddings: list[Buffer] = field(default_factory=list)
    """Per-device vision-merge embedding inputs for the language graph, set
    by the pipeline's vision seam (``finalize_vision_inputs``) on every
    prepared batch of a vision-capable model: the assembled embeddings when
    this step encoded images, the model's cached zero-row empties otherwise.
    Stays empty for text-only architectures."""

    vision_scatter_indices: list[Buffer] = field(default_factory=list)
    """Per-device merge (scatter) indices for :attr:`vision_embeddings`,
    with the same lifecycle."""

    hidden_states: Buffer | list[Buffer] | None = None
    """Hidden states for a variable number of tokens per sequence.

    For data parallel models, this can be a list of Buffers where each Buffer
    contains hidden states for the sequences assigned to that device.
    """

    def update(self, **kwargs) -> None:
        """Updates attributes from keyword arguments (only existing, non-None)."""
        key: str
        value: Any
        for key, value in kwargs.items():
            if hasattr(self, key) and value is not None:
                setattr(self, key, value)

    @property
    def buffers(self) -> tuple[Buffer, ...]:
        """Returns positional Buffer inputs for model ABI calls."""
        raise NotImplementedError(
            f"{type(self).__name__} does not define model ABI buffers."
        )


@dataclass(kw_only=True)
class UnifiedEagleOutputs(ModelOutputs):
    """Outputs from a unified EAGLE graph execution."""

    num_accepted_draft_tokens: Buffer
    next_tokens: Buffer
    next_draft_tokens: Buffer
    next_draft_probs_full: Buffer | None = None
    """The distribution each next-step draft token was sampled from,
    ``[batch_size, num_speculative_tokens, vocab_size]``. Only populated when
    the graph was built with ``draft_proposal="sampled"``."""
    next_draft_probs_replicas: list[Buffer] | None = None
    """The same distributions for a block draft under data parallelism: one
    tensor per replica, holding its rows on its own device."""

    # HACK: These are required to inherit from ModelOutputs but are unused
    # for UnifiedEagleOutputs!
    logits: Buffer | None = None  # type: ignore[assignment]
    next_token_logits: None = None
    # No taps: the spec-decode graph returns no hidden states.
    hidden_states: Sequence[Buffer] = ()

    @classmethod
    def from_buffers(
        cls, buffers: Sequence[Buffer], skip: int = 0
    ) -> UnifiedEagleOutputs:
        """Reads a unified graph's outputs.

        ``(num_accepted_draft_tokens, next_tokens, next_draft_tokens)``,
        then ``skip`` confidence outputs a score-on export emits, then
        under ``draft_proposal="sampled"`` the distributions: one tensor,
        or one per replica (always more than one) for a block draft under
        data parallelism.

        Raises:
            RuntimeError: If there are fewer than three buffers.
        """
        if len(buffers) < 3:
            raise RuntimeError(
                f"unified spec-decode graph returned {len(buffers)} outputs;"
                " expected num_accepted_draft_tokens, next_tokens,"
                " next_draft_tokens and any draft distributions"
            )
        dists = list(buffers[3 + skip :])
        return cls(
            num_accepted_draft_tokens=buffers[0],
            next_tokens=buffers[1],
            next_draft_tokens=buffers[2],
            next_draft_probs_full=dists[0] if len(dists) == 1 else None,
            next_draft_probs_replicas=dists if len(dists) > 1 else None,
        )


@dataclass(kw_only=True)
class UnifiedSpecDecodeInputs(ModelInputs):
    """Shared spec-decode fields, packed in the order the graph takes them.

    :meth:`_spec_decode_buffers` packs a step as the leaves of
    :func:`~max.pipelines.speculative.spec_input_types.spec_decode_input_tree`,
    the tree whose leaves are the graph's signature. A model that packs the
    inputs ahead of the tail itself appends :meth:`_spec_decode_tail_buffers`.
    """

    spec: SpecDecodeInputTypeSpec | None = None
    """The signature the graph was built from, which
    :meth:`_spec_decode_buffers` packs by."""
    draft_tokens: Buffer | None = None
    draft_probs_full: Buffer | None = None
    """The distribution each ``draft_tokens`` entry was sampled from,
    ``[batch_size, num_speculative_tokens, vocab_size]``. The pipeline sets it
    exactly when the compiled graph declares it (``draft_proposal="sampled"``),
    so the tail packs it whenever it is present."""
    draft_probs_replicas: list[Buffer] | None = None
    """``draft_probs_full`` for a block draft under data parallelism: each
    replica's rows on its own device, packed in its place."""
    seed: Buffer | None = None
    temperature: Buffer | None = None
    top_k: Buffer | None = None
    max_k: Buffer | None = None
    top_p: Buffer | None = None
    min_top_p: Buffer | None = None
    in_thinking_phase: Buffer | None = None
    draft_slot_ids: Buffer | None = None
    """Which drafter rows this step computes, as the buffer's extent:
    ``arange(batch_size * rows_per_seq)`` to draft, empty to skip. Set by the
    pipeline from the verify-width schedule, alongside ``draft_tokens``."""
    draft_block_offsets: Buffer | None = None
    """The draft block's ragged row offsets: ``[0, K, 2K, ...]`` to draft, all
    zeros to skip."""
    draft_scores: Buffer | None = None
    """The previous step's per-draft scores, which a per-row verify graph
    declares. MAX Serve feeds none, so :meth:`_spec_decode_buffers` refuses
    that graph."""
    draft_score_coeffs: Buffer | None = None
    """The host-fitted calibrator coefficients over the draft positions,
    declared beside :attr:`draft_scores`."""
    pinned_bitmask: Buffer | None = None
    wait_payload: Buffer | None = None
    device_bitmask_scratch: Buffer | None = None

    structured_output: bool = False
    """Whether this graph was compiled with constrained-decoding bitmask
    inputs, for :meth:`_spec_decode_tail_buffers`. Mirrors
    ``pipeline_config.needs_bitmask_constraints``, which sets the signature's
    ``enable_structured_output``. Set by each capable module's
    ``prepare_initial_token_inputs``."""

    def _spec_decode_buffers(
        self,
        *,
        tokens: Buffer,
        input_row_offsets: Buffer,
        return_n_logits: Buffer,
        host_input_row_offsets: Buffer | None = None,
        data_parallel_splits: Buffer | None = None,
        signal_buffers: Sequence[Buffer] = (),
        batch_context_lengths: Sequence[Buffer] = (),
        ep_inputs: Sequence[Buffer] = (),
        trailing: Sequence[Buffer] = (),
    ) -> tuple[Buffer, ...]:
        """Packs a step's buffers in the order :attr:`spec` declares them.

        Takes the inputs ahead of the tail from the caller, which holds them,
        and passes over any group :attr:`spec` leaves out.

        Raises:
            ValueError: If :attr:`spec` declares request-pool or per-row
                verify inputs, which this pipeline never feeds.
        """
        spec = self.spec
        assert spec is not None, "the batch processor sets the graph's spec"
        if spec.request_pools is not None:
            raise ValueError(
                "an export's graph is not served by MAX Serve's speculative"
                " pipeline: it does not own the pools of the request state"
            )
        if spec.include_per_row_verify:
            raise ValueError(
                "per_row_verify is not served by MAX Serve's speculative"
                " pipeline: it does not feed the draft scores and calibrator"
                " coefficients the graph declares"
            )
        assert self.draft_tokens is not None
        assert self.seed is not None
        assert self.temperature is not None
        assert self.top_k is not None
        assert self.max_k is not None
        assert self.top_p is not None
        assert self.min_top_p is not None
        inputs = SpecDecodeGraphInputs(
            tokens=tokens,
            input_row_offsets=input_row_offsets,
            return_n_logits=return_n_logits,
            kv_tree=self.kv_cache_inputs or (),
            draft_tokens=self.draft_tokens,
            seed=self.seed,
            temperature=self.temperature,
            top_k=self.top_k,
            max_k=self.max_k,
            top_p=self.top_p,
            min_top_p=self.min_top_p,
            host_input_row_offsets=host_input_row_offsets,
            data_parallel_splits=data_parallel_splits,
            draft_probs_full=self.draft_probs_full,
            draft_probs_replicas=self.draft_probs_replicas,
            in_thinking_phase=self.in_thinking_phase,
            draft_slot_ids=self.draft_slot_ids,
            draft_block_offsets=self.draft_block_offsets,
            pinned_bitmask=self.pinned_bitmask,
            wait_payload=self.wait_payload,
            device_bitmask_scratch=self.device_bitmask_scratch,
            vision_embeddings=self.vision_embeddings,
            vision_scatter_indices=self.vision_scatter_indices,
            signal_buffers=list(signal_buffers),
            batch_context_lengths=list(batch_context_lengths),
            ep_inputs=list(ep_inputs),
            trailing=list(trailing),
        )
        return tuple(tree.leaves(spec_decode_input_tree(spec, inputs)))

    def _spec_decode_tail_buffers(
        self,
        *,
        include_in_thinking_phase: bool,
        supports_structured_output: bool = True,
    ) -> tuple[Buffer, ...]:
        """Packs the canonical tail for a model that packs its head itself.

        Groups the tail as
        :func:`~max.pipelines.speculative.spec_input_types.spec_decode_tail_groups`
        does for the signature. ``supports_structured_output`` is ``False``
        for a graph that declares no bitmask inputs although the pipeline may
        set the bitmask.
        """
        return tuple(
            tree.leaves(
                spec_decode_tail_groups(
                    self,
                    thinking=include_in_thinking_phase,
                    bitmask=supports_structured_output
                    and self.structured_output,
                )
            )
        )


@dataclass(frozen=True)
class WeightLoad:
    """A host-side weight load that runs once a module's graph is built."""

    load: Callable[[dict[str, Any]], None]
    """Fills the weights registry the graph initializes with."""
    overlaps_compile: bool


@dataclass(frozen=True)
class ModelLoadContext:
    """What a pipeline model reads to build its module from a checkpoint."""

    pipeline_config: PipelineConfig
    weights: Weights
    adapter: WeightsAdapter | None
    memory_plan: MemoryPlan
    logit_row_kind: LogitRows
    taps: tuple[TapSpec, ...]
    target_layer_ids: tuple[int, ...] = ()
    """Layers whose outputs a graph-API config's selected-layer mode returns."""
    kv_params: CacheLeafParamInterface | None = None
    """The KV params the module runs on, when the caller sized its cache.

    ``None`` derives them from the config, as serving does.
    """
    ep_runtime: Callable[[EPConfig], EPConfig] | None = None
    """Starts expert parallelism's runtime and returns the config with its
    node ID, for a caller that shares the runtime across the modules it
    builds."""
    encodes_images: bool = True
    """Whether the module encodes images. ``False`` builds a multimodal
    checkpoint's language model alone."""
    weight_loads: list[WeightLoad] | None = None
    """The queue :meth:`defer_weight_load` adds to, for a caller that runs
    host-side weight loads once the module's graph is built."""
    target_config: ArchConfig | None = None
    """The finalized config of the target that a draft runs beside. A draft that
    takes its layer settings from its target reads it."""

    @classmethod
    def from_pipeline_model(cls, model: PipelineModel[Any]) -> ModelLoadContext:
        """Returns the context a pipeline model was constructed with."""
        return cls(
            pipeline_config=model.pipeline_config,
            weights=model.weights,
            adapter=model.adapter,
            memory_plan=model.memory_plan,
            logit_row_kind=model.logit_row_kind,
            taps=model.taps,
        )

    def start_ep(self, ep_config: EPConfig | None) -> EPConfig | None:
        """Starts expert parallelism's runtime for ``ep_config``.

        Starting it finds the node ID ``MoE.shard`` picks each device's
        experts by, so a module calls this before it shards them, and
        builds them with the config it returns. Without expert parallelism,
        or for a caller that starts the runtime itself, it returns
        ``ep_config``.
        """
        if ep_config is not None and self.ep_runtime is not None:
            return self.ep_runtime(ep_config)
        return ep_config

    def defer_weight_load(
        self,
        load: Callable[[dict[str, Any]], None],
        *,
        overlaps_compile: bool,
    ) -> None:
        """Queues ``load`` to run once the module's graph is built.

        ``load`` fills the weights registry the graph initializes with. One
        that ``overlaps_compile`` runs during the compile, so it must not
        hold the GIL; the compile waits for the others.

        Raises:
            ValueError: If the caller runs no deferred weight loads.
        """
        if self.weight_loads is None:
            raise ValueError(
                "This module defers weight loads, which its caller doesn't run."
            )
        self.weight_loads.append(WeightLoad(load, overlaps_compile))

    @property
    def max_seq_len(self) -> int:
        """The memory plan's maximum sequence length."""
        max_length = self.memory_plan.planned_max_length
        assert max_length is not None, (
            "building a module requires a memory plan with a max length"
        )
        return max_length

    @property
    def max_batch_total_tokens(self) -> int | None:
        """The batch token budget that sizes expert-parallel buffers."""
        return self.memory_plan.planned_max_batch_total_tokens

    @property
    def huggingface_config(self) -> PreTrainedConfig:
        """Returns the main model's HuggingFace config."""
        config = self.pipeline_config.model.huggingface_config
        if config is None:
            raise ValueError(
                "HuggingFace config is required but could not be loaded for"
                f" '{self.pipeline_config.model.model_path}'."
            )
        return config


class PipelineModel(
    ABC, Generic[BaseContextType, _ModelConfigT, _CompiledModelT]
):
    """A pipeline model with setup, input preparation and execution methods.

    Parameterized by the context type, the model config that
    ``_create_model_config()`` builds, and the model that ``load_model()``
    hands :meth:`_wire_batch_processor`.
    """

    #: Optional batch processor class for input/output handling.
    batch_processor_cls: ClassVar[type[BatchProcessor[Any, Any]] | None] = None
    #: Config class used to build the arch config and delegate KV params.
    model_config_cls: ClassVar[type[Any] | None] = None
    #: Whether this arch serves LoRA via the ModuleV3 adapters-as-inputs path
    #: (``LoRAManagerV3``). Non-ModuleV3 archs cannot serve LoRA.
    lora_modulev3: ClassVar[bool] = False
    #: The ModuleV3 LoRA target projections this arch wraps. Read by the base
    #: to construct ``LoRAManagerV3``; empty for non-ModuleV3-LoRA archs.
    lora_targets: ClassVar[tuple[LoRATargetModule, ...]] = ()
    #: Whether every collective the model builds has a pure form, so it takes
    #: no signal buffers while ``MODULAR_MAX_ENABLE_PURE_DISTRIBUTED_OPS`` is
    #: ``1``. Its graph must then declare no signal-buffer inputs.
    supports_pure_collectives: ClassVar[bool] = False
    #: The graphs this model runs, by role. Empty for a model that compiles
    #: its graphs without registering them (see
    #: :func:`~max.pipelines.lib.graph_specs.compile_and_init_graphs`). With
    #: ``runtime.eager`` set, the decoder is an eager callable, not compiled.
    compiled_modules: Mapping[
        str, CompiledCallable[..., Any] | _EagerCallable
    ] = MappingProxyType({})
    #: Whether :meth:`load_graphs` keeps the decoder eager, from
    #: ``runtime.eager``. A class default, since test models built with
    #: ``__new__`` call :meth:`load_graphs` without a config.
    _runs_eagerly: bool = False
    #: The entries that name each graph's weights, by role. Empty for a
    #: model whose naming isn't rules, which exports no ``weight_loader``.
    weight_naming: Mapping[str, Sequence[WeightEntry]] = MappingProxyType({})
    #: The steps this model's graphs run, for graphs that pad to static
    #: shapes. ``None`` for graphs that run any step within the batch limits.
    step_limits: StepLimits | None = None
    #: The rows of the batch's hidden states the head projects.
    logit_row_kind: LogitRows
    #: The hidden-state taps the model returns, one output each.
    taps: tuple[TapSpec, ...]

    def __init__(
        self,
        pipeline_config: PipelineConfig,
        session: InferenceSession,
        devices: list[Device],
        kv_cache_config: KVCacheConfig,
        weights: Weights,
        adapter: WeightsAdapter | None,
        logit_row_kind: LogitRows,
        *,
        memory_plan: MemoryPlan,
        taps: tuple[TapSpec, ...] = (),
        max_batch_size: int = 1,
    ) -> None:
        self.pipeline_config = pipeline_config
        self._runs_eagerly = pipeline_config.runtime.eager
        self.memory_plan = memory_plan
        self.max_batch_size = max_batch_size
        self.devices = devices
        self.device_refs = [DeviceRef.from_device(d) for d in devices]
        self.kv_cache_config = kv_cache_config
        self.weights = weights
        self.adapter = adapter
        self.logit_row_kind = logit_row_kind
        self.taps = taps

        # Graph modules read the length off this config.
        model_config_cls = type(self).model_config_cls
        self.arch_config: Any = (
            model_config_cls.initialize(
                pipeline_config, max_seq_len=self.max_seq_len
            )
            if model_config_cls is not None
            else None
        )

        if pipeline_config.lora and kv_cache_config.enable_prefix_caching:
            raise ValueError(
                "LoRA is incompatible with prefix caching; serve with "
                "prefix caching disabled (`--no-enable-prefix-caching`)."
            )

        self._lora_manager: LoRAManagerV3 | None
        if not pipeline_config.lora:
            self._lora_manager = None
        else:
            if not type(self).lora_modulev3:
                raise ValueError(
                    f"{type(self).__qualname__} does not support LoRA serving. "
                    "LoRA requires a ModuleV3 architecture; relaunch the "
                    "ModuleV3 variant of this model (e.g. `--prefer-module-v3`) "
                    "or serve without `--lora-paths`."
                )
            common_args = (
                pipeline_config.lora,
                pipeline_config.model.model_name,
                self.dtype,
                self.huggingface_config.num_attention_heads,
                self.huggingface_config.num_key_value_heads,
                self.huggingface_config.head_dim,
                self.max_seq_len * max_batch_size,
            )
            self._lora_manager = LoRAManagerV3(
                *common_args, targets=type(self).lora_targets
            )

        if isinstance(self._lora_manager, LoRAManagerV3):
            assert self.adapter is not None, (
                "ModuleV3 LoRA requires a base weight adapter to wrap"
            )
            self.adapter = self._lora_manager.lora_weight_adapter(self.adapter)

        self._batch_processor: BatchProcessor[Any, Any] | None = None
        batch_processor_cls = type(self).batch_processor_cls
        if batch_processor_cls is not None:
            from .batch_processor import BatchProcessorRuntime

            if self.arch_config is None:
                raise ValueError(
                    f"{type(self).__qualname__} sets batch_processor_cls but "
                    "does not define model_config_cls."
                )
            pad_token_id = getattr(self.huggingface_config, "pad_token_id", 0)
            self._batch_processor = batch_processor_cls(
                self.arch_config,
                BatchProcessorRuntime(
                    pipeline_config=pipeline_config,
                    devices=devices,
                    logit_row_kind=logit_row_kind,
                    max_batch_size=self.max_batch_size,
                    max_seq_len=self.max_seq_len,
                    max_batch_input_tokens=pipeline_config.runtime.max_batch_input_tokens,
                    enable_chunked_prefill=pipeline_config.runtime.enable_chunked_prefill,
                    data_parallel_degree=pipeline_config.model.data_parallel_degree,
                    taps=taps,
                    signal_buffers=self.signal_buffers,
                    lora_manager=self._lora_manager,
                    pad_token_id=pad_token_id or 0,
                ),
            )

    @property
    def batch_processor(self) -> BatchProcessor[Any, Any] | None:
        """Returns the batch processor when configured."""
        return self._batch_processor

    def _bind_graph_inputs(
        self, input_tree: OrderedDict[str, object]
    ) -> OrderedDict[str, object]:
        """Binds a graph's named inputs to the batch processor.

        Args:
            input_tree: The named inputs the graph is about to be built from.

        Returns:
            ``input_tree``, to pass on as the graph's
            :attr:`~max.pipelines.lib.graph_specs.GraphSpec.input_types`.
        """
        if self._batch_processor is not None:
            self._batch_processor.bind_input_tree(input_tree)
        return input_tree

    def arch_config_as(self, cls: type[ArchConfigT]) -> ArchConfigT:
        """Returns the built-once arch config, narrowed to ``cls``."""
        assert isinstance(self.arch_config, cls), (
            f"{type(self).__qualname__} built "
            f"{type(self.arch_config).__name__}, expected {cls.__name__}"
        )
        return self.arch_config

    @property
    def max_seq_len(self) -> int:
        """The effective maximum sequence length, read from the memory plan.

        A view of the plan's ``planned_max_length`` — the model stores no
        copy of it.
        """
        max_length = self.memory_plan.planned_max_length
        assert max_length is not None, (
            f"{type(self).__qualname__} requires a memory plan with a max "
            "length; only multi-component plans carry none"
        )
        return max_length

    @property
    def planned_max_batch_total_tokens(self) -> int | None:
        """The plan's batch token budget."""
        return self.memory_plan.planned_max_batch_total_tokens

    def _maybe_release_host_weights(self, *models: Any) -> None:
        """Releases the host copies of the weights after the model is loaded.

        Gated on ``MODULAR_MAX_RELEASE_HOST_WEIGHTS=1``. Once the compiled
        model holds its device copy, drops the references that pin host
        weight memory: the engine registry (:meth:`Model.release_weights`),
        the retained state dicts, and the weight loader's file mappings.

        GPU deployments only: a CPU-resident weight is read in place on
        every execution, and releasing it is undefined behavior. ModuleV3
        compiled callables do not support the release.
        """
        if os.environ.get("MODULAR_MAX_RELEASE_HOST_WEIGHTS") != "1":
            return
        for model in models:
            release_weights = getattr(model, "release_weights", None)
            if release_weights is not None:
                release_weights()
        for attr in (
            "state_dict",
            "_vision_weights_dict",
            "_language_weights_dict",
        ):
            if hasattr(self, attr):
                setattr(self, attr, {})
        close = getattr(self.weights, "close", None)
        if close is not None:
            close()
        logger.info("Released host weight memory after model load.")

    @property
    def huggingface_config(self) -> PreTrainedConfig:
        """Returns the HuggingFace config from pipeline config.

        For multimodal models (such as Pixtral, Gemma3 multimodal), this
        returns the top-level config which contains both text_config and
        vision_config. Models should explicitly access .text_config or
        .vision_config as needed.

        Returns:
            The HuggingFace PreTrainedConfig for this model.

        Raises:
            ValueError: If HuggingFace config could not be loaded.
        """
        config = self.pipeline_config.model.huggingface_config
        if config is None:
            raise ValueError(
                f"HuggingFace config is required but could not be loaded for "
                f"model '{self.pipeline_config.model.model_path}'. "
                "Ensure the model repository contains a valid config.json."
            )
        return config

    @property
    def lora_manager(self) -> LoRAManagerV3 | None:
        """Returns the LoRA manager if LoRA is enabled, otherwise None."""
        return self._lora_manager

    @cached_property
    def signal_buffers(self) -> list[Buffer]:
        """Lazily initialize signal buffers for multi-GPU communication collectives.

        Signal buffers are only needed during model execution, not during compilation.
        By deferring their allocation, we avoid memory allocation in compile-only mode.

        Returns:
            List of signal buffer tensors, one per device for multi-device setups,
            or an empty list for single-device setups, compile-only mode, or
            when the graph compiler supplies them.
        """
        if len(self.devices) <= 1:
            return []
        # TODO(GEX-4624): As in AlwaysSignalBuffersMixin, this also skips the
        # NVLS multicast pool.
        if self.supports_pure_collectives and use_pure_collectives():
            return []

        # Import here to avoid circular dependency
        from max.nn.legacy.comm import MulticastPool, Signals

        # Signals.allocate initializes the signal buffers and enables p2p access
        buffers = Signals.allocate(self.devices)
        # The allreduce kernel finds the pool through the driver registry, so
        # registering it here is the whole wiring.
        MulticastPool.allocate(
            self.devices, self.pipeline_config.multicast_pool_bytes()
        )
        return buffers

    @property
    def _resolved_encoding(self) -> SupportedEncoding:
        """The effective quantization encoding for this model.

        The config holds only the raw user value (possibly ``None``); encoding
        resolution lives in the consumer. Resolve here against the
        architecture's ``DEFAULT_ENCODING`` (the same value
        ``ArchConfig.initialize`` uses), for the generic consumers that hold
        only the config class rather than a built ``ArchConfig``.
        """
        model_config = self.pipeline_config.model
        default = getattr(
            getattr(type(self), "model_config_cls", None),
            "DEFAULT_ENCODING",
            None,
        )
        if default is not None:
            return _select_quantization_encoding(model_config, default)
        encoding = model_config.quantization_encoding
        if encoding is None:
            raise ValueError(
                "quantization_encoding could not be resolved for "
                f"'{model_config.model_path}'."
            )
        return encoding

    @property
    def dtype(self) -> DType:
        """Returns the model data type."""
        return supported_encoding_dtype(self._resolved_encoding)

    @property
    def sampler_custom_extensions(self) -> Sequence[Path]:
        """Custom-op extension paths to compile the sampler graph with."""
        return ()

    @classmethod
    def build_module(
        cls, context: ModelLoadContext
    ) -> tuple[LayerModule | _ModuleV3[..., Any], Any]:
        """Builds this architecture's module and config, compiling no graph.

        Both come from the checkpoint ``context`` names, with the config
        finalized against it. A caller that builds one graph from several
        modules builds each this way. An architecture that supports it
        builds its own graph through the same steps, so the two load the
        checkpoint alike.

        Raises:
            NotImplementedError: If the architecture builds its module only
                inside its own graph.
        """
        del context
        raise NotImplementedError(
            f"{cls.__qualname__} builds its module only inside its own graph."
        )

    @classmethod
    def build_vision_spec(cls, context: ModelLoadContext) -> GraphSpec | None:
        """Returns the vision encoder's graph spec, whose inputs it names.

        ``None`` for an architecture whose vision graph
        :meth:`build_vision_graph` builds without one.
        """
        del context
        return None

    @classmethod
    def build_vision_graph(
        cls, context: ModelLoadContext
    ) -> tuple[Graph, dict[str, Any]]:
        """Builds the vision encoder's graph and the weights it loads.

        A caller that runs the module :meth:`build_module` builds compiles it
        beside its own graph, and the architecture's batch processor runs it
        on each batch's new images.

        Raises:
            NotImplementedError: If the architecture encodes no images, or
                only inside its own pipeline model.
        """
        del context
        raise NotImplementedError(
            f"{cls.__qualname__} builds no vision graph of its own."
        )

    @abstractmethod
    def execute(
        self,
        model_inputs: ModelInputs,
    ) -> ModelOutputs:
        """Executes the graph with the given inputs.

        Args:
            model_inputs: The model inputs to execute, containing tensors and any other
                required data for model execution.

        Returns:
            ModelOutputs containing the pipeline's output tensors.

        This is an abstract method that must be implemented by concrete PipelineModels
        to define their specific execution logic.
        """

    def begin_captured_submission(self, model_inputs: ModelInputs) -> None:
        """Prepares association for the selected captured submission.

        Called with the original live inputs before captured buffers refresh.
        Warmup and debug verification do not invoke this hook.
        """

    def on_captured_submission_success(self, model_inputs: ModelInputs) -> None:
        """Associates a normally returned selected captured submission.

        Receives the original live inputs, not reused captured buffers. This
        is a host submission witness and does not imply device completion.
        """

    def finalize_kv_cache_writes(
        self, contexts: Sequence[BaseContextType]
    ) -> None:
        """Publishes model-specific submitted write coverage before cache step.

        The pipeline invokes this on its normal submission path before the
        next batch is prepared. It retains existing stream-order guarantees
        and does not imply device synchronization.
        """

    def prepare_initial_token_inputs(
        self,
        replica_batches: Sequence[Sequence[BaseContextType]],
        kv_cache_inputs: KVCacheInputs[Buffer, Buffer] | None = None,
        return_n_logits: int = 1,
    ) -> ModelInputs:
        """Prepares the initial inputs to be passed to ``execute()``.

        The inputs and functionality can vary per model. For example, model
        inputs could include encoded tensors, unique IDs per tensor when using
        a KV cache manager, and ``kv_cache_inputs`` (or None if the model does
        not use KV cache). This method typically batches encoded tensors,
        claims a KV cache slot if needed, and returns the inputs and caches.

        When :attr:`batch_processor_cls` is set, delegates to the batch processor.
        """
        if self._batch_processor is not None:
            return self._batch_processor.prepare_initial_token_inputs(
                replica_batches,
                kv_cache_inputs=kv_cache_inputs,
                return_n_logits=return_n_logits,
            )
        return self._prepare_initial_token_inputs(
            replica_batches, kv_cache_inputs, return_n_logits
        )

    def _prepare_initial_token_inputs(
        self,
        replica_batches: Sequence[Sequence[BaseContextType]],
        kv_cache_inputs: KVCacheInputs[Buffer, Buffer] | None = None,
        return_n_logits: int = 1,
    ) -> ModelInputs:
        raise NotImplementedError(
            f"{type(self).__qualname__} must implement prepare_initial_token_inputs "
            "or set batch_processor_cls."
        )

    def _load_state_dict(self) -> dict[str, Any]:
        """Loads the weights, through the weight adapter if there is one."""
        if self.adapter:
            return self.adapter(dict(self.weights.items()))
        return {key: value.data() for key, value in self.weights.items()}

    def _create_model_config(self, state_dict: dict[str, Any]) -> _ModelConfigT:
        """Builds the model config from ``state_dict``."""
        raise NotImplementedError(
            f"{type(self).__qualname__} must implement `_create_model_config`."
        )

    def graph_specs(
        self, model_config: _ModelConfigT
    ) -> Mapping[str, GraphSpec]:
        """Returns the graphs this model runs, keyed by role.

        Implement this to load the model with :meth:`load_graphs`.

        Args:
            model_config: The config :meth:`_create_model_config` returned.
        """
        raise NotImplementedError(
            f"{type(self).__qualname__} must implement `graph_specs`."
        )

    @classmethod
    def registers_decoder_graph(cls) -> bool:
        """Returns whether loading registers a decoder graph by role.

        ``max export`` reads the decoder from :attr:`compiled_modules`, which
        :meth:`load_graphs` fills from :meth:`graph_specs`, so it can't
        export a model that compiles its graphs any other way.
        """
        return cls.graph_specs is not PipelineModel.graph_specs

    @classmethod
    def names_decoder_weights(
        cls, config: PipelineConfig, arch: SupportedArchitecture
    ) -> bool:
        """Returns whether loading *config* names the decoder's weights.

        ``max export`` records the names in :attr:`weight_naming`, and the
        Mach engine loads the decoder's checkpoint weights by them. A model
        whose loading fills :attr:`weight_naming` overrides this.

        Args:
            config: The resolved config.
            arch: The architecture *config* runs, whose pipeline model this
                is.
        """
        del config, arch
        return False

    @classmethod
    def deployment_architecture(
        cls, config: PipelineConfig, arch: SupportedArchitecture
    ) -> SupportedArchitecture:
        """Returns the architecture whose deployment config *config* runs.

        A model that fuses another's graphs overrides this with the one that
        sets its parallelism, such as speculative decoding's target.

        Args:
            config: The resolved config.
            arch: The architecture *config* runs, whose pipeline model this
                is.
        """
        del config
        return arch

    def vision_metadata(self) -> VisionMetadata | None:
        """Returns this model's media layout and prompt-run tokens.

        A serving engine lays out the model's media and splices its vision
        embeddings into the prompt by them. ``None`` for a model whose
        artifact serves no media.
        """
        return self.vision_metadata_for(self.pipeline_config, self.arch_config)

    def block_diffusion_metadata(self) -> Any | None:
        """Returns this model's canvas geometry and denoise schedule.

        ``max export`` records them beside the ``block_diffusion`` graph,
        so a serving engine runs the same denoise loop the Python pipeline
        does. ``None`` for a model whose artifact serves no block-diffusion
        denoiser; a pipeline that registers a ``BLOCK_DIFFUSION`` module
        overrides this.
        """
        return None

    def vision_preprocess_spec(self) -> GraphSpec | None:
        """Returns the graph that preprocesses one image for the vision encoder.

        The graph runs on the CPU. ``None`` for a model without one. Only
        ``max export`` compiles it, as the ``vision_preprocess`` role, for a
        serving engine to run per image. Its outputs are the vision graph's
        named inputs for that image, path for path.
        """
        return self.vision_preprocess_spec_for(
            self.pipeline_config, self.arch_config
        )

    def vision_preprocess_video_spec(self) -> GraphSpec | None:
        """Returns the graph that preprocesses one segment of a video clip.

        A segment is the frames the vision encoder attends over together.
        The graph runs on the CPU. ``None`` for a model that serves no video,
        or whose segment is one frame that :meth:`vision_preprocess_spec`
        preprocesses as an image. Only ``max export`` compiles it, as the
        ``vision_preprocess_video`` role. Its outputs are the vision graph's
        named inputs for that segment, path for path.
        """
        return self.vision_preprocess_video_spec_for(
            self.pipeline_config, self.arch_config
        )

    @classmethod
    def vision_metadata_for(
        cls, pipeline_config: PipelineConfig, config: object
    ) -> VisionMetadata | None:
        """Returns the :meth:`vision_metadata` for ``config``.

        A pipeline that serves this model's media without building the
        model, as a fused speculative-decoding one does its target's, reads
        it here.

        Args:
            pipeline_config: The pipeline's configuration.
            config: The model config the model is built with.
        """
        del pipeline_config, config
        return None

    @classmethod
    def vision_preprocess_spec_for(
        cls, pipeline_config: PipelineConfig, config: object
    ) -> GraphSpec | None:
        """Returns the :meth:`vision_preprocess_spec` for ``config``.

        Args:
            pipeline_config: The pipeline's configuration.
            config: The model config the model is built with.
        """
        del pipeline_config, config
        return None

    @classmethod
    def vision_preprocess_video_spec_for(
        cls, pipeline_config: PipelineConfig, config: object
    ) -> GraphSpec | None:
        """Returns the :meth:`vision_preprocess_video_spec` for ``config``.

        Args:
            pipeline_config: The pipeline's configuration.
            config: The model config the model is built with.
        """
        del pipeline_config, config
        return None

    @property
    def compiled_graphs(self) -> dict[str, CompiledCallable[..., Any]]:
        """Returns :attr:`compiled_modules` without an eager decoder.

        What reads a compiled graph, such as its engine model or MEF, reads
        these.
        """
        return {
            role: module
            for role, module in self.compiled_modules.items()
            if isinstance(module, CompiledCallable)
        }

    @property
    def logits_dtype(self) -> DType:
        """The dtype of the logits the decoder hands the sampler.

        It is the dtype of the decoder graph's first output, which holds those
        logits, so the samplers compile for what the graph returns. A model
        that compiles its decoder without registering it overrides this.

        Raises:
            ValueError: If no decoder graph is registered.
        """
        decoder = self.compiled_modules.get(GraphRole.DECODER)
        if decoder is None:
            raise ValueError(
                f"{type(self).__qualname__} registers no decoder graph, so it"
                " must override logits_dtype"
            )
        return decoder.signature.outputs.layouts[0].dtype

    @traced
    def load_graphs(self, session: InferenceSession) -> dict[str, Model]:
        """Compiles and initializes the graphs :meth:`graph_specs` returns.

        Adds each role's compiled graph to :attr:`compiled_modules`, which
        keeps a role compiled before, such as the ``ep_init`` graph of
        :meth:`_init_ep_comm`. With ``runtime.eager`` set, the decoder isn't
        compiled, and :attr:`compiled_modules` holds an eager callable for it.

        Args:
            session: The session that compiles and initializes the graphs.

        Returns:
            The initialized models, keyed by role.
        """
        state_dict = self._load_state_dict()
        model_config = self._create_model_config(state_dict)
        with CompilationTimer("model") as timer:
            specs = dict(self.graph_specs(model_config))
            timer.mark_build_complete()
            eager: dict[str, _EagerCallable] = {}
            if self._runs_eagerly and GraphRole.DECODER in specs:
                eager[GraphRole.DECODER] = _EagerCallable(
                    specs.pop(GraphRole.DECODER)
                )
            compiled = compile_and_init_graphs(session, specs)
            self.compiled_modules = {
                **self.compiled_modules,
                **compiled,
                **eager,
            }
        models = {
            role: module.engine_model for role, module in compiled.items()
        }
        self._maybe_release_host_weights(*models.values())
        return models

    def _init_ep_comm(
        self, session: InferenceSession, ep_config: EPConfig
    ) -> EPCommInitializer:
        """Runs a ModuleV2 model's expert-parallel handshake.

        It runs the legacy exchange's handshake through
        :meth:`_init_ep_exchange`.

        Args:
            session: The session that compiles and runs the handshake graph.
            ep_config: The EP configuration. The handshake sets its node ID.

        Returns:
            The initialized EP communication buffers.
        """
        return self._init_ep_exchange(session, ep_config, EPCommInitializer)

    def _init_ep_exchange(
        self,
        session: InferenceSession,
        ep_config: EPConfig,
        initializer_cls: Callable[[EPConfig], _EPInitT],
    ) -> _EPInitT:
        """Runs the expert-parallel handshake as the ``ep_init`` graph role.

        Keeps the graph in :attr:`compiled_modules`, so that an export
        records the handshake its serving engine runs.

        Args:
            session: The session that compiles and runs the handshake graph.
            ep_config: The EP configuration. The handshake sets its node ID.
            initializer_cls: Makes the initializer: the one of the model's
                module API.

        Returns:
            The initialized EP communication buffers.
        """
        initializer, modules = init_ep_comm(session, ep_config, initializer_cls)
        self.compiled_modules = {**self.compiled_modules, **modules}
        return initializer

    def _wire_batch_processor(
        self, model: _CompiledModelT, model_config: _ModelConfigT
    ) -> None:
        """Hands the batch processor what only exists once the model is built.

        Args:
            model: What ``load_model()`` built: the loaded graph for a graph
                model, the vision tower for a vision-language model, or the
                module before it compiles for a ModuleV3 model.
            model_config: The config ``_create_model_config()`` returned.
        """
        del model, model_config

    def compute_log_probabilities(
        self,
        session: InferenceSession,
        model_inputs: ModelInputs,
        model_outputs: ModelOutputs,
        next_tokens: Buffer,
        batch_top_n: list[int],
        batch_echo: list[bool],
    ) -> list[LogProbabilities | None]:
        """Optional method that can be overridden to compute log probabilities.

        Args:
            session: Inference session to compute log probabilities within.
            model_inputs: Inputs to the model returned by
                ``prepare_initial_token_inputs()``.
            model_outputs: Outputs returned by `execute()`.
            next_tokens: Sampled tokens. Should have shape=[batch size]
            batch_top_n: Number of top log probabilities to return per input in
                the batch. For any element where `top_n == 0`, the
                LogProbabilities is skipped.
            batch_echo: Whether to include input tokens in the returned log
                probabilities.

        Returns:
            List of log probabilities.
        """
        raise NotImplementedError(
            f"Log probabilities not implemented for {type(self)}."
        )


def _deployment_config(
    config: PipelineConfig, arch: SupportedArchitecture
) -> object:
    """Returns the config class that sets *arch*'s parallelism under *config*.

    A pipeline model that fuses another's graphs, such as speculative
    decoding, names the architecture that owns the parallelism through
    :meth:`PipelineModel.deployment_architecture`. Serving and export both
    read the expert-parallel policy from the class this returns, so they
    agree on it.

    Args:
        config: The resolved config.
        arch: The architecture *config* runs.
    """
    model = arch.pipeline_model
    if isinstance(model, type) and issubclass(model, PipelineModel):
        return model.deployment_architecture(config, arch).config
    return arch.config


class PipelineModelWithKVCache(
    PipelineModel[BaseContextType, _ModelConfigT, _CompiledModelT]
):
    """A pipeline model that supports KV cache."""

    kv_params: KVCacheParamInterface

    def __init__(
        self,
        pipeline_config: PipelineConfig,
        session: InferenceSession,
        devices: list[Device],
        kv_cache_config: KVCacheConfig,
        weights: Weights,
        adapter: WeightsAdapter | None,
        logit_row_kind: LogitRows,
        *,
        memory_plan: MemoryPlan,
        taps: tuple[TapSpec, ...] = (),
        max_batch_size: int = 1,
    ) -> None:
        super().__init__(
            pipeline_config=pipeline_config,
            session=session,
            devices=devices,
            kv_cache_config=kv_cache_config,
            weights=weights,
            adapter=adapter,
            logit_row_kind=logit_row_kind,
            taps=taps,
            max_batch_size=max_batch_size,
            memory_plan=memory_plan,
        )
        self.kv_params = type(self).get_kv_params(
            huggingface_config=self.huggingface_config,
            pipeline_config=self.pipeline_config,
            devices=self.device_refs,
            kv_cache_config=self.kv_cache_config,
            cache_dtype=cache_dtype_for_encoding(
                self._resolved_encoding,
                self.pipeline_config.model.kv_cache.kv_cache_format,
            ),
        )

    def _unflatten_kv_inputs(
        self, kv_inputs_flat: Sequence[Value[Any]]
    ) -> list[PagedCacheValues]:
        # This helper supports single-cache (leaf) models; multi-cache trees
        # are unflattened by the architecture itself.
        kv_inputs = self.kv_params.unflatten_kv_inputs(iter(kv_inputs_flat))
        return tree.leaves(kv_inputs, leaf=KVCacheInputsPerDevice)

    @classmethod
    def get_kv_params(
        cls,
        huggingface_config: PreTrainedConfig,
        pipeline_config: PipelineConfig,
        devices: list[DeviceRef],
        kv_cache_config: KVCacheConfig,
        cache_dtype: DType,
    ) -> KVCacheParamInterface:
        """Returns the KV cache params for the pipeline model.

        Delegates to ``model_config_cls.construct_kv_params(...)``.
        Subclasses with custom KV behavior should override this method.
        """
        model_config_cls = cls.model_config_cls
        if model_config_cls is None:
            raise NotImplementedError(
                f"{cls.__qualname__} must set `model_config_cls` "
                "or override `get_kv_params()`."
            )
        return model_config_cls.construct_kv_params(
            huggingface_config,
            pipeline_config,
            devices,
            kv_cache_config,
            cache_dtype,
        )

    def _load_state_dict(self) -> dict[str, Any]:
        """Loads weights via :func:`~max.pipelines.lib.utils.parse_state_dict_from_weights`."""
        return parse_state_dict_from_weights(
            self.pipeline_config,
            self.weights,
            self.adapter,
            hf_config=self._hf_config_for_weights(),
        )

    def _hf_config_for_weights(self) -> PreTrainedConfig | None:
        """HuggingFace config passed to the weight adapter, if any."""
        return None

    def _wire_batch_processor(
        self, model: _CompiledModelT, model_config: _ModelConfigT
    ) -> None:
        """Post-compile wiring into the batch processor (EP bind, vision and so on)."""
        del model, model_config
        self._bind_ep_comm_initializer()

    def _bind_ep_comm_initializer(self) -> None:
        batch_processor = self.batch_processor
        if batch_processor is None:
            return
        bind_ep = getattr(batch_processor, "bind_ep_comm_initializer", None)
        if bind_ep is not None:
            bind_ep(getattr(self, "ep_comm_initializer", None))

    def load_graphs(self, session: InferenceSession) -> dict[str, Model]:
        """Loads the graphs, then binds the EP comm initializer.

        Args:
            session: The session that compiles and initializes the graphs.

        Returns:
            The initialized models, keyed by role.
        """
        models = super().load_graphs(session)
        self._bind_ep_comm_initializer()
        return models


class GraphPipelineModelWithKVCache(
    PipelineModelWithKVCache[BaseContextType, _ModelConfigT, Model]
):
    """Graph-API pipeline model with shared compile-and-load template.

    Subclasses override :meth:`_build_graph_for_compile` (and optionally
    :meth:`_create_model_config`, :meth:`_init_distributed_runtime`) rather than
    duplicating weight loading, timing, and EP batch-processor wiring.
    """

    @traced
    def load_model(self, session: InferenceSession) -> Model:
        """Build, compile, and load the model graph into ``session``."""
        state_dict = self._load_state_dict()
        model_config = self._create_model_config(state_dict)
        self._init_distributed_runtime(session, model_config)

        with CompilationTimer("model") as timer:
            graph, weights_registry = self._build_graph_for_compile(
                session,
                state_dict,
                model_config,
            )
            timer.mark_build_complete()
            self.state_dict = weights_registry
            model = self._compile_and_load(session, graph, weights_registry)

        self._maybe_release_host_weights(model)
        self._wire_batch_processor(model, model_config)
        return model

    def _compile_and_load(
        self,
        session: InferenceSession,
        graph: Graph,
        weights_registry: dict[str, Any],
    ) -> Model:
        """Compiles ``graph`` and initializes it with ``weights_registry``."""
        return session.load(graph, weights_registry=weights_registry)

    def _create_model_config(self, state_dict: dict[str, Any]) -> _ModelConfigT:
        """Builds model config from ``state_dict``.

        Subclasses implement ``initialize`` / ``finalize`` (or heavier setup)
        here. There is no separate finalize hook.
        """
        raise NotImplementedError(
            f"{type(self).__qualname__} must implement `_create_model_config`."
        )

    def _init_distributed_runtime(
        self,
        session: InferenceSession,
        model_config: _ModelConfigT,
    ) -> None:
        """Initializes EP/NVSHMEM or other distributed runtime (no-op by default)."""
        del session, model_config

    @classmethod
    def registers_decoder_graph(cls) -> bool:
        """Returns whether loading registers a decoder graph by role.

        A subclass that overrides :meth:`_build_graph_for_compile` loads
        through :meth:`load_model`, which registers nothing.
        """
        return (
            super().registers_decoder_graph()
            and cls._build_graph_for_compile
            is GraphPipelineModelWithKVCache._build_graph_for_compile
        )

    def _build_graph_for_compile(
        self,
        session: InferenceSession,
        state_dict: dict[str, Any],
        model_config: _ModelConfigT,
    ) -> tuple[Graph, dict[str, Any]]:
        """Instantiates the nn module, captures the graph, returns the registry."""
        raise NotImplementedError(
            f"{type(self).__qualname__} must implement `_build_graph_for_compile`."
        )


class ModuleV3PipelineModelWithKVCache(
    PipelineModelWithKVCache[
        BaseContextType, _ModelConfigT, _ModuleV3[..., Any]
    ]
):
    """The base class for a ModuleV3 model architecture that uses a KV cache.

    A subclass implements ``_create_model_config()``, which builds the
    architecture's config, and ``_instantiate_module()``, which constructs the
    root module and places it on a device or device mesh. :meth:`graph_specs`
    builds the module under ``F.lazy()`` and registers it, with the adapted
    checkpoint weights, as the decoder. A subclass can also override
    ``_prepare_state_dict()``, ``_init_distributed_runtime()``,
    ``_module_default_dtype()``, or ``_get_compile_input_types()``.

    A vision-language model that compiles several modules subclasses
    :class:`ModuleV3MultiGraphPipelineModelWithKVCache`.

    The constructor compiles the decoder through :meth:`load_graphs` on the
    pipeline's session into :attr:`model`, and the default :meth:`execute`
    passes it ``model_inputs.buffers``.

    Args:
        pipeline_config: The pipeline configuration, including the model path
            and its Hugging Face config.
        session: The inference session the pipeline runs in.
        devices: The devices to run the model on.
        kv_cache_config: The KV cache configuration.
        weights: The checkpoint weights to load.
        memory_plan: The memory plan that sizes the KV cache.
        adapter: The weight adapter that renames checkpoint keys to the root
            module's parameter names. Defaults to ``None``, which loads the
            checkpoint keys unchanged.
        logit_row_kind: The rows of the batch's hidden states the head
            projects. Defaults to :obj:`LogitRows.LAST`.
        taps: The hidden-state taps the model returns, one output each.
        max_batch_size: The maximum number of requests in one batch. Defaults
            to ``1``.

    Raises:
        ValueError: If the pipeline config enables LoRA while the KV cache
            config enables prefix caching, or enables LoRA for a subclass
            that doesn't set ``lora_modulev3``.
    """

    model: Callable[..., ModuleV3Outputs | TailOutputs]
    _session: InferenceSession
    _modulev3_extra_input_types: list[Any]
    _checkpoint: dict[str, Any]

    def __init__(
        self,
        pipeline_config: PipelineConfig,
        session: InferenceSession,
        devices: list[Device],
        kv_cache_config: KVCacheConfig,
        weights: Weights,
        *,
        memory_plan: MemoryPlan,
        adapter: WeightsAdapter | None = None,
        logit_row_kind: LogitRows = LogitRows.LAST,
        taps: tuple[TapSpec, ...] = (),
        max_batch_size: int = 1,
    ) -> None:
        super().__init__(
            pipeline_config,
            session,
            devices,
            kv_cache_config,
            weights,
            adapter=adapter,
            logit_row_kind=logit_row_kind,
            taps=taps,
            max_batch_size=max_batch_size,
            memory_plan=memory_plan,
        )
        if (
            logit_row_kind is LogitRows.VERIFY
            and pipeline_config.model.data_parallel_degree > 1
        ):
            # Only a fused speculative target builds each replica's verify
            # frames; an ordinary decoder, registered or positional, has none.
            raise NotImplementedError(
                "an ordinary decoder serves no verify rows under data "
                "parallelism"
            )
        # Expert parallelism starts its exchange while the decoder builds.
        self._session = session
        self.model = self._load_decoder(session)

    def execute(self, model_inputs: ModelInputs) -> ModelOutputs:
        """Runs :attr:`model` on ``model_inputs.buffers``.

        Args:
            model_inputs: The prepared inputs, whose
                :attr:`~ModelInputs.buffers` match the compiled input order.

        Returns:
            The outputs mapped by :meth:`_to_model_outputs`.
        """
        return self._to_model_outputs(self.model(*model_inputs.buffers))

    def _to_model_outputs(
        self, outputs: ModuleV3Outputs | TailOutputs
    ) -> ModelOutputs:
        """Maps the compiled model's outputs to :class:`ModelOutputs`.

        A converted decoder's :class:`TailOutputs` maps its one logits
        tensor and its taps; any other tree maps its fields by name. A
        decoder with one logits tensor gets the next-token field from
        :func:`next_token_logits_for`. A per-device tap gives one buffer per
        device, in mesh order, as a captured graph returns it.

        Args:
            outputs: The outputs returned by :attr:`model`.

        Returns:
            The outputs as driver buffers.
        """
        taps: tuple[Tensor, ...]
        logits: Tensor | None
        next_token_logits: Tensor | None = None
        if isinstance(outputs, TailOutputs):
            logits = outputs.logits
            taps = tuple(outputs.hidden_states)
        else:
            next_token_logits = outputs.next_token_logits
            if outputs.logits is None:
                logits = next_token_logits
            else:
                logits = outputs.logits
                if next_token_logits is logits:
                    next_token_logits = None
            assert logits is not None, "a decoder returns no logits"
            if outputs.hidden_states is None:
                taps = ()
            elif isinstance(outputs.hidden_states, tuple):
                taps = outputs.hidden_states
            else:
                taps = (outputs.hidden_states,)
        logits_buffer = logits.driver_tensor
        return ModelOutputs(
            logits=logits_buffer,
            next_token_logits=next_token_logits_for(
                logits_buffer,
                None
                if next_token_logits is None
                else next_token_logits.driver_tensor,
                self.logit_row_kind,
            ),
            # A per-device tap adds one buffer per device, in device order.
            hidden_states=tuple(
                buffer for tap in taps for buffer in tap.buffers
            ),
        )

    def graph_specs(self, model_config: _ModelConfigT) -> dict[str, GraphSpec]:
        """Returns the decoder, built from the checkpoint weights.

        Prepares the weights, initializes the distributed runtime, and
        constructs the root module under ``F.lazy()``, wrapping it for LoRA
        when serving adapters.

        Args:
            model_config: The config :meth:`_create_model_config` returned.
        """
        state_dict = self._prepare_state_dict(self._checkpoint, model_config)
        self._init_distributed_runtime(model_config)
        module_default_dtype = self._module_default_dtype(
            state_dict, model_config
        )
        # ``construct_module`` declares the module's own parameters. This
        # covers the layers built on top of it here, which quantizing a
        # checkpoint on load and wrapping for LoRA both add.
        with (
            F.lazy(),
            declaring_parameters(),
            default_dtype(module_default_dtype),
        ):
            nn_model = self._instantiate_module(model_config)
            if isinstance(self._lora_manager, LoRAManagerV3):
                nn_model = self._lora_manager.wrap(nn_model)
                self._modulev3_extra_input_types = (
                    self._lora_manager.symbolic_inputs(self.device_refs[0])
                )
        state_dict = _cast_to_parameter_dtypes(nn_model, state_dict)
        module, input_types = without_last_rows_input(
            nn_model,
            self._get_compile_input_types(model_config),
            self.logit_row_kind,
        )
        spec = GraphSpec(
            module,
            self._graph_name(nn_model),
            input_types,
            weights=state_dict,
        )
        return {GraphRole.DECODER: self._bucket_decode(spec)}

    def _bucket_decode(self, spec: GraphSpec) -> GraphSpec:
        """Returns the decoder spec, with static decode shapes when bucketed.

        With shape bucketing on and no prefill buckets,
        a compiled decoder runs static shapes on a decode step of a bucket's
        rows, and an eager one keeps its symbolic shapes.

        Raises:
            ValueError: If a compiled decoder has shape bucketing on
                with no prefill buckets,
                and the config sets data parallelism or a pipeline stage.
        """
        runtime = self.pipeline_config.runtime
        if (
            self._runs_eagerly
            or not runtime.enable_shape_bucketing
            or runtime.prefill_seq_len_buckets
        ):
            return spec
        model = self.pipeline_config.model
        if model.pipeline_stage is not None or model.data_parallel_degree > 1:
            raise ValueError(
                "enable_shape_bucketing with no prefill_seq_len_buckets needs"
                " one replica and no pipeline stages, so set"
                " prefill_seq_len_buckets or turn off enable_shape_bucketing"
            )
        assert isinstance(spec.module, _ModuleV3)
        return replace(
            spec,
            module=DecodeBuckets(
                spec.module,
                runtime.decode_batch_buckets
                or default_decode_buckets(self.max_batch_size),
            ),
        )

    def _graph_name(self, nn_model: _ModuleV3[..., Any]) -> str:
        """Returns the decoder graph's name, part of its precompiled MEF key."""
        return type(nn_model).__qualname__

    def _load_decoder(
        self, session: InferenceSession
    ) -> Callable[..., ModuleV3Outputs]:
        """Compiles the decoder through :meth:`load_graphs`.

        A daemon thread reads the checkpoint into the page cache meanwhile,
        so the init that copies the weights to the devices reads memory --
        unless no weight bytes reach the devices.
        """
        start_checkpoint_prefetch(self.pipeline_config.model)
        self.load_graphs(session)
        # The callable keeps the weight registry; drop the other reference
        # to the checkpoint.
        del self._checkpoint
        return self.compiled_modules[GraphRole.DECODER]

    def _load_state_dict(self) -> dict[str, Any]:
        """Loads the checkpoint, and keeps it for :meth:`graph_specs`."""
        self._checkpoint = super()._load_state_dict()
        return self._checkpoint

    @classmethod
    def checkpoint_weights(
        cls, context: ModelLoadContext, config: Any
    ) -> dict[str, Any]:
        """Returns the weights :meth:`build_module`'s module compiles with.

        They come from the checkpoint ``context`` names, laid out as
        ``Module.compile`` loads them.

        Raises:
            NotImplementedError: If the architecture builds its module only
                inside its own graph.
        """
        del context, config
        raise NotImplementedError(
            f"{cls.__qualname__} builds its module only inside its own graph."
        )

    def _create_model_config(self, state_dict: dict[str, Any]) -> _ModelConfigT:
        """Builds model config from ``state_dict``."""
        raise NotImplementedError(
            f"{type(self).__qualname__} must implement `_create_model_config`."
        )

    def _prepare_state_dict(
        self, state_dict: dict[str, Any], model_config: _ModelConfigT
    ) -> dict[str, Any]:
        """Optional hook to cast or rewrite weights before ``nn.compile``."""
        del model_config
        return state_dict

    def _init_distributed_runtime(self, model_config: _ModelConfigT) -> None:
        """Initializes EP/NVSHMEM or other distributed runtime (no-op by default)."""
        del model_config
        self._modulev3_extra_input_types = []

    def _module_default_dtype(
        self, state_dict: dict[str, Any], model_config: Any
    ) -> DType:
        """Default dtype for the module build context."""
        del state_dict
        return model_config.dtype

    def _instantiate_module(self, model_config: _ModelConfigT) -> Any:
        """Constructs and places the nn module under ``F.lazy()``."""
        raise NotImplementedError(
            f"{type(self).__qualname__} must implement `_instantiate_module`."
        )

    def _get_compile_input_types(
        self, model_config: _ModelConfigT
    ) -> tuple[Any, ...]:
        """Symbolic inputs passed to ``nn_model.compile``."""
        del model_config
        batch_processor = self.batch_processor
        assert batch_processor is not None
        input_types = list(
            batch_processor.get_symbolic_inputs(
                kv_params=self.kv_params,
                device_refs=self.device_refs,
            )
        )
        input_types.extend(self._modulev3_extra_input_types)
        return tuple(input_types)


class ModuleV3MultiGraphPipelineModelWithKVCache(
    PipelineModelWithKVCache[BaseContextType, _ModelConfigT, Callable[..., Any]]
):
    """ModuleV3 VLM with separate vision and language compiled callables.

    Subclasses implement :meth:`_load_state_dict` (tower weight prep),
    :meth:`_create_model_config`, and :meth:`_vision_spec` /
    :meth:`_language_spec`. :meth:`graph_specs` passes each tower's
    ``WeightData`` dict into the matching spec hook (the vision or language
    slice of :attr:`_vision_weights_dict` / :attr:`_language_weights_dict`,
    not the raw checkpoint returned from :meth:`_load_state_dict`) and
    registers the towers under the vision and decoder roles.
    :meth:`_load_towers` compiles each tower on its own through
    :meth:`load_graphs`.
    """

    _vision_weights_dict: dict[str, Any]
    _language_weights_dict: dict[str, Any]

    def graph_specs(self, model_config: _ModelConfigT) -> dict[str, GraphSpec]:
        """Returns the vision tower and the language tower as the decoder.

        Initializes the distributed runtime first. A checkpoint without a
        vision tower registers the decoder alone.

        Args:
            model_config: The config :meth:`_create_model_config` returned.
        """
        self._init_distributed_runtime(model_config)
        specs: dict[str, GraphSpec] = {}
        vision = self._vision_spec(model_config, self._vision_weights_dict)
        if vision is not None:
            specs[GraphRole.VISION] = vision
        specs[GraphRole.DECODER] = self._language_spec(
            model_config, self._language_weights_dict
        )
        return specs

    def _load_towers(
        self, session: InferenceSession
    ) -> tuple[Callable[..., Any] | None, Callable[..., Any]]:
        """Compiles the towers through :meth:`load_graphs`.

        Args:
            session: The session that compiles and initializes the towers.

        Returns:
            The vision tower, or ``None`` when the checkpoint has none, and
            the language tower.
        """
        self.load_graphs(session)
        return (
            self.compiled_modules.get(GraphRole.VISION),
            self.compiled_modules[GraphRole.DECODER],
        )

    def _create_model_config(self, state_dict: dict[str, Any]) -> _ModelConfigT:
        """Builds model config from ``state_dict``."""
        raise NotImplementedError(
            f"{type(self).__qualname__} must implement `_create_model_config`."
        )

    def _init_distributed_runtime(self, model_config: _ModelConfigT) -> None:
        """Initializes EP/NVSHMEM or other distributed runtime (no-op by default)."""
        del model_config

    def _vision_spec(
        self, model_config: _ModelConfigT, state_dict: dict[str, Any]
    ) -> GraphSpec | None:
        """Builds the vision tower, or returns ``None`` without one."""
        raise NotImplementedError(
            f"{type(self).__qualname__} must implement `_vision_spec`."
        )

    def _language_spec(
        self, model_config: _ModelConfigT, state_dict: dict[str, Any]
    ) -> GraphSpec:
        """Builds the language tower."""
        raise NotImplementedError(
            f"{type(self).__qualname__} must implement `_language_spec`."
        )
