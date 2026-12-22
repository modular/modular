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
"""Serves architectures that register their modules by role.

An architecture that sets
:attr:`~max.pipelines.lib.arch_lookup.SupportedArchitecture.modules` writes
no pipeline model. :func:`module_pipeline_model` builds one from the
registration, and it owns what a per-architecture pipeline model used to:
finalizing the config, constructing each module as ``module_cls(config)``,
the graph signature, batching and execution.

A registered module class can also set:

- ``graph_name``, the name its graph compiles under (:func:`graph_name`);
- ``input_layout``, the role field names in a graph's existing input order.
  Naming ``signals`` places the allreduce signal buffers there, on one device
  too, as the graph-API graph that keeps the layout takes them;
- ``takes_total_context_length``, when its graph takes
  :attr:`~max.pipelines.lib.role_contracts.DecoderInputs.batch_context_lengths`
  as the ``total_length`` of a
  :class:`~max.nn.legacy.graph_groups.BatchContext` group: one ``uint32``
  per device, each replica's on every device of the replica, rather than one
  page-aligned ``int32`` ``length`` per replica. A speculative pairing's
  fused graph takes them so too;
- ``lora_targets``, the projections it serves LoRA adapters on
  (:func:`lora_targets`);
- ``supports_data_parallel``, when it runs one replica per device
  (:func:`supports_data_parallel`);
- ``supports_multi_device_replicas``, when each of its data-parallel
  replicas may also span several devices
  (:func:`supports_multi_device_replicas`);
- ``consumes_vision``, when it reads
  :attr:`~max.pipelines.lib.role_contracts.DecoderInputs.vision`
  (:func:`consumes_vision`);
- ``supports_device_graph_synthesis``, when its graph compiles as a device
  graph under ``experimental_device_graph_synthesis``;
- ``supports_pipeline_stages``, when its config builds one pipeline
  stage's layers (:func:`supports_pipeline_stages`);
- :class:`BroadcastsVerifyRange`, when its plain ``VERIFY`` builds the width's
  range once and broadcasts it (:func:`broadcasts_verify_range`);
- ``stage_layer_prefix``, the name its layers' weights start with, when a
  pipeline stage names its layers from zero rather than by their index in the
  whole decoder. Stages that hold the same kinds of layers then build the
  same graph (:func:`_stage_layer_adapter`);
- ``scratch_types(config, *, max_batch_size, devices)``, a classmethod that
  returns the buffer types of the workspace its kernels write each step (see
  :mod:`~max.pipelines.lib.decoder_scratch`). Its batch processor must be a
  :class:`DecoderBatchProcessor`, which passes the buffers;
- ``state_store(config, *, max_batch_size, devices)``, a classmethod that
  returns the store of the per-request state it carries between steps (see
  :mod:`~max.pipelines.lib.request_state`). Its batch processor must be a
  :class:`DecoderBatchProcessor`, which feeds the state.

A registration can add a ``VISION`` module beside the ``DECODER``. The
pipeline model then compiles the vision graph with the decoder's, and the
pipeline encodes each batch's new images through its vision cache and passes
the embeddings to the decoder's
:attr:`~max.pipelines.lib.role_contracts.DecoderInputs.vision` input. The
registered batch processor packs the images and runs the vision graph, since
pixel layouts differ by architecture: it implements
:class:`VisionBatchProcessor`. A registered ``VISION`` class constructs from
the config like any role, and also has ``input_types()``, the vision graph's
inputs, and ``embedding_dtype`` and ``embedding_dim``, the type of each
embedding row it produces. ``input_types()`` returns one type per argument of
its ``forward``, or, so that an exported graph names its inputs and outputs
for a serving engine, a named tree of vision groups (such as
:class:`~max.nn.legacy.graph_groups.VisionRows`) whose fields are those
arguments' names. It can also have the classmethods
``vision_metadata(pipeline_config, config)``,
``vision_preprocess_spec(pipeline_config, config)`` and
``vision_preprocess_video_spec(pipeline_config, config)``, which take the
config the module is constructed with. The pipeline model's
``vision_metadata_for``, ``vision_preprocess_spec_for`` and
``vision_preprocess_video_spec_for`` return them, so that ``max export``
records the media layout and the image and video preprocessing graphs a
serving engine needs, both for the registration alone and for a fused
speculative-decoding graph whose target it is. Registration checks the
combination up front: a ``VISION`` module needs a decoder that consumes the
embeddings and a batch processor that prepares them, and a decoder that
consumes them needs a ``VISION`` module.

A registration can also add a ``BLOCK_DIFFUSION`` module, one denoise step
over a canvas, beside the ``DECODER``, which then commits tokens into the KV
cache. It serves through :class:`BlockDiffusionPipelineModel`.

:mod:`~max.pipelines.lib.registration_runtime` lists what a registered
config can declare about its deployment.
"""

from __future__ import annotations

import copy
import copyreg
import dataclasses
import inspect
import itertools
import re
from abc import ABCMeta
from collections import OrderedDict
from collections.abc import Iterable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Generic,
    Protocol,
    TypeAlias,
    TypeVar,
    cast,
    runtime_checkable,
)

import numpy as np
import numpy.typing as npt
from max import functional as F
from max import tree
from max._artifact.vision import VisionMetadata
from max.driver import Buffer, Device
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import BufferType, DeviceRef, StaticDim, TensorType, Type
from max.graph.weights import (
    WeightData,
    Weights,
    WeightsAdapter,
    load_weights,
    weights_format,
)
from max.nn import Module
from max.nn._weight_utils import declaring_parameters
from max.nn.common_layers.mesh_axis import DP, TP
from max.nn.ep import init as ep_init
from max.nn.kv_cache import (
    KVCacheInputs,
    KVCacheParamInterface,
    MultiKVCacheParams,
)
from max.nn.legacy.graph_groups import (
    BatchContext,
    BlockDiffusionGraphInputs,
    DecoderGraphInputs,
    DecoderGraphScratch,
    HiddenStates,
    HiSparseTables,
    Logits,
    MRoPEPositions,
    VisionEmbeddings,
    VisionMerge,
    group_fields,
    vision_outputs,
)
from max.nn.legacy.graph_groups import DecoderOutputs as GroupedDecoderOutputs
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.context import TextContext
from max.pipelines.lora import LoRAManagerV3, LoRATargetModule
from max.pipelines.modeling.types import RequestID
from max.tensor import Tensor, default_device, default_dtype
from max.tensor.compilation import CompiledCallable
from max.tensor.sharding import (
    DeviceMapping,
    DeviceMesh,
    Replicated,
    TensorLayout,
)
from transformers import PreTrainedConfig

from .decoder_scratch import DecoderScratch, build_decoder_scratch
from .graph_specs import GraphRole, GraphSpec, _EagerCallable
from .input_binding import _flatten_role_inputs
from .interfaces.arch_config import (
    ArchConfig,
    ModelOutputConfig,
    check_taps,
)
from .interfaces.batch_processor import (
    BatchProcessor,
    RaggableContext,
    build_single_replica_ragged_token_arrays,
    process_ragged_kv_outputs,
    ragged_batch_inputs,
    single_replica_context_batch,
)
from .interfaces.pipeline_model import (
    ModelInputs,
    ModelLoadContext,
    ModelOutputs,
    ModuleV3PipelineModelWithKVCache,
    PipelineModel,
    _cast_to_parameter_dtypes,
)
from .log_probabilities import LogProbabilitiesMixin
from .output_tail import TailOutputs, build_logit_rows, derived_rows_marker
from .pipeline_parallel import (
    PipelinedModel,
    PipelineStage,
    raise_stage_traced,
    stage_input_types,
    stage_outputs,
)
from .registration_runtime import (
    BatchContextLengths,
    ConstantInputs,
    DeploymentConfig,
    ExpertParallelDeploymentConfig,
    ExpertParallelExchange,
    ModuleRuntime,
    batch_context_length_types,
    ep_input_tree,
    prepare_weights,
    role_weights,
    uses_expert_parallel_exchange,
)
from .request_state import (
    RequestStateGroup,
    RequestStateMixin,
    RequestStateStore,
    build_state_store,
)
from .role_contracts import (
    BlockDiffusionInputs,
    BlockDiffusionOutputs,
    BroadcastsVerifyRange,
    DecoderInputs,
    DecoderOutputs,
    RowDecoderInputs,
    StageOutputs,
    VisionInputs,
)
from .utils import (
    compute_data_parallel_splits,
    parse_state_dict_from_weights,
)
from .vision_encoder_cache import (
    SupportsPooledVisionMetrics,
    SupportsVisionEncoding,
    VideoEncoderMetrics,
    VisionEncoderMetrics,
)
from .weight_transform import (
    CheckpointRole,
    Ignore,
    WeightEntry,
    WeightRenaming,
    WeightTransform,
)

if TYPE_CHECKING:
    from max.pipelines.kv_cache.config import KVCacheConfig

    from .arch_lookup import SupportedArchitecture
    from .config import PipelineConfig
    from .memory_plan import MemoryPlan
    from .registration_draft import RegisteredDraftBuilder, _ContextStage

__all__ = [
    "DecoderBatchProcessor",
    "DecoderModelInputs",
    "ModuleV3DecoderPipelineModel",
    "RegisteredDecoderBuilder",
    "VisionBatchProcessor",
    "VisionGraph",
    "apply_deployment",
    "bind_decoder_scratch",
    "bind_state_store",
    "broadcasts_verify_range",
    "construct_module",
    "decoder_input_types",
    "decoder_vision_input_types",
    "device_mesh",
    "graph_name",
    "module_pipeline_model",
    "module_runtime",
    "supports_pipeline_stages",
    "token_position_type",
    "writes_draft_context",
]

# Roles that the framework builds, never an architecture.
_FRAMEWORK_ROLES = frozenset(
    {
        GraphRole.SAMPLER,
        GraphRole.SAMPLER_BITMASK,
        GraphRole.EP_INIT,
        GraphRole.SPEC_DECODER,
    }
)


# The roles a registration can fill.
_SERVED_ROLES = frozenset(
    {GraphRole.DECODER, GraphRole.VISION, GraphRole.BLOCK_DIFFUSION}
)

# The ragged batch inputs each DecoderInputs field takes its type from.
_BATCH_FIELDS = {
    "tokens": "tokens",
    "input_row_offsets": "row_offsets",
    "host_input_row_offsets": "host_row_offsets",
    "return_n_logits": "return_n_logits",
    "data_parallel_splits": "data_parallel_splits",
    "logit_rows": "logit_rows",
}


_FIELD_ORDER = tuple(field.name for field in dataclasses.fields(DecoderInputs))


def graph_name(module_cls: type[Module[..., Any]]) -> str:
    """Returns the name a registered module's graph compiles under.

    The name is part of the precompiled MEF key, so a module whose graph
    predates registration sets ``graph_name`` to keep it.
    """
    return getattr(module_cls, "graph_name", module_cls.__qualname__)


def device_mesh(
    devices: Sequence[Device], data_parallel_degree: int
) -> DeviceMesh:
    """Returns the mesh registered modules are constructed on.

    It is a ``tp`` axis without data parallelism and a ``dp`` axis with one
    replica per device. Replicas that span several devices split each
    replica's share of the devices along a ``tp`` axis. Every module of a
    deployment, a draft as well as its target, is constructed on this mesh.

    Raises:
        ValueError: If the replicas don't split the devices evenly.
    """
    replicas, count = data_parallel_degree, len(devices)
    if replicas <= 1:
        return DeviceMesh(tuple(devices), (count,), (TP,))
    if count % replicas:
        raise ValueError(
            f"{replicas} replicas don't split {count} devices evenly"
        )
    if replicas == count:
        return DeviceMesh(tuple(devices), (count,), (DP,))
    return DeviceMesh(tuple(devices), (replicas, count // replicas), (DP, TP))


_ConfigT = TypeVar("_ConfigT")


def module_runtime(context: ModelLoadContext) -> ModuleRuntime:
    """Returns the deployment's runtime for a module built from ``context``.

    The runtime holds no expert-parallel config yet: :func:`apply_deployment`
    starts expert parallelism.

    Args:
        context: The context the module is built from. Its KV params name
            the module's devices.
    """
    assert context.kv_params is not None
    pipeline_config = context.pipeline_config
    data_parallel_degree = pipeline_config.model.data_parallel_degree
    settings = pipeline_config.runtime
    return ModuleRuntime(
        mesh=device_mesh(
            [ref.to_device() for ref in context.kv_params.devices],
            data_parallel_degree,
        ),
        data_parallel_degree=data_parallel_degree,
        max_batch_input_tokens=settings.max_batch_input_tokens,
        max_batch_total_tokens=context.max_batch_total_tokens,
        ep_size=settings.ep_size,
        ep_use_allreduce=settings.ep_use_allreduce,
        ep_backend=settings.ep_backend,
        ep_node_id=settings.ep_node_id,
        max_batch_size=context.memory_plan.planned_max_batch_size,
    )


def apply_deployment(
    config: _ConfigT, context: ModelLoadContext
) -> tuple[_ConfigT, ModuleRuntime]:
    """Completes ``config`` with the deployment, as serving completes it.

    Under expert parallelism, a config that exchanges experts first starts
    the exchange through ``context``, which the caller may share with other
    modules.

    Args:
        config: The finalized config.
        context: The context the module is built from.

    Returns:
        The completed config, and the runtime it was completed with.

    Raises:
        ValueError: If the deployment asks for expert parallelism and the
            config doesn't support it.
    """
    runtime = module_runtime(context)
    if runtime.ep_size > 1 and uses_expert_parallel_exchange(config):
        if not isinstance(config, ExpertParallelDeploymentConfig):
            raise ValueError(
                f"{type(config).__qualname__} doesn't support expert "
                "parallelism"
            )
        ep = context.start_ep(config.expert_parallel_config(runtime))
        runtime = dataclasses.replace(runtime, ep=ep)
    if isinstance(config, DeploymentConfig):
        config = config.apply_runtime(runtime)
    return config, runtime


def construct_module(
    module_cls: type[Module[..., Any]], config: object, mesh: DeviceMesh
) -> Module[..., Any]:
    """Constructs a registered module as ``module_cls(config)`` on ``mesh``.

    The caller enters ``F.lazy()``, so the module holds no weights until it
    compiles. Its parameters are declared rather than valued for the same
    reason: this module exists to be compiled, and ``Module.compile``
    discards whatever value a parameter was built with.
    """
    # A registered module takes its config, which type[Module] can't say.
    constructor: Any = module_cls
    with default_device(mesh), declaring_parameters():
        module = constructor(config)
    assert isinstance(module, Module)
    return module


def lora_targets(
    module_cls: type[Module[..., Any]],
) -> tuple[LoRATargetModule, ...]:
    """Returns the projections a registered module serves LoRA adapters on.

    A module that sets no ``lora_targets`` can't serve LoRA.
    """
    return tuple(getattr(module_cls, "lora_targets", ()))


def supports_data_parallel(module_cls: type[Module[..., Any]]) -> bool:
    """Returns whether a registered module splits a batch across replicas.

    A module that sets ``supports_data_parallel`` reads
    :attr:`~max.pipelines.lib.role_contracts.DecoderInputs.data_parallel_splits`
    and runs one replica per device of its mesh's ``dp`` axis.
    """
    return bool(getattr(module_cls, "supports_data_parallel", False))


def supports_multi_device_replicas(module_cls: type[Module[..., Any]]) -> bool:
    """Returns whether a registered decoder's replicas may span devices.

    A decoder that sets ``supports_multi_device_replicas`` as well as
    ``supports_data_parallel`` serves fewer replicas than devices, each on
    an equal share of them: it is constructed on a ``dp`` by ``tp`` mesh.
    """
    return bool(getattr(module_cls, "supports_multi_device_replicas", False))


def token_position_type(
    module_cls: type[Module[..., Any]], config: object, device_ref: DeviceRef
) -> TensorType | None:
    """Returns a registered decoder's ``token_positions`` input type.

    The type describes
    :attr:`~max.pipelines.lib.role_contracts.DecoderInputs.token_positions`,
    which the decoder's batch processor fills. A
    ``token_position_type(config, device_ref)`` classmethod on the decoder
    takes precedence and returns the type itself, such as M-RoPE's
    ``[3, total_seq_len]`` positions, or ``None`` for a config that takes
    none. Otherwise a ``token_position_dtype`` attribute declares each
    ragged token's absolute position, a ``[total_seq_len]`` tensor of that
    dtype on ``device_ref``.

    Args:
        module_cls: The registered decoder class.
        config: The decoder's config, passed to its ``token_position_type``
            classmethod.
        device_ref: The device of a ``token_position_dtype`` declaration.
            The ``token_position_type`` classmethod receives it too and can
            declare another device.

    Returns:
        The tensor type of the ``token_positions`` input, or ``None`` when
        the decoder declares neither attribute or its classmethod returns
        ``None``.
    """
    declared = getattr(module_cls, "token_position_type", None)
    if declared is not None:
        return declared(config, device_ref)
    dtype = getattr(module_cls, "token_position_dtype", None)
    if dtype is None:
        return None
    return TensorType(dtype, ["total_seq_len"], device=device_ref)


def consumes_vision(module_cls: type[Module[..., Any]]) -> bool:
    """Returns whether a registered decoder reads image embeddings.

    A decoder that sets ``consumes_vision`` reads
    :attr:`~max.pipelines.lib.role_contracts.DecoderInputs.vision`, so it
    registers beside a ``VISION`` module.
    """
    return bool(getattr(module_cls, "consumes_vision", False))


def _max_canvas_batch(module_cls: type[Module[..., Any]]) -> int | None:
    """Returns how many canvases a registered denoiser takes in one step.

    A ``BLOCK_DIFFUSION`` module that sets ``max_canvas_batch`` bounds the
    canvases the block-diffusion pipeline denoises in one step. ``None``
    leaves the pipeline's own bound.
    """
    cap = getattr(module_cls, "max_canvas_batch", None)
    return None if cap is None else int(cap)


def _block_diffusion_input_types(
    kv_params: KVCacheParamInterface, device_ref: DeviceRef, vocab_size: int
) -> BlockDiffusionGraphInputs:
    """Returns a ``BLOCK_DIFFUSION`` graph's input types, keyed by field.

    The graph takes the tree as its one argument, so an exported graph names
    its inputs.

    Args:
        kv_params: The KV cache parameters that supply the ``kv`` subtree.
        device_ref: The device that holds the canvas tensors.
        vocab_size: The width of the self-conditioning logits.
    """
    batch = ragged_batch_inputs(device_ref, ("tokens", "row_offsets"))
    tokens, row_offsets = batch["tokens"], batch["row_offsets"]
    assert isinstance(tokens, TensorType)
    assert isinstance(row_offsets, TensorType)
    return _block_diffusion_graph_inputs(
        BlockDiffusionInputs(
            tokens=tokens,
            input_row_offsets=row_offsets,
            sc_logits=TensorType(
                DType.bfloat16,
                ["total_seq_len", vocab_size],
                device=device_ref,
            ),
            sc_enabled=TensorType(DType.float32, [1], device=device_ref),
            temperature=TensorType(DType.float32, [1], device=device_ref),
            kv=kv_params.get_symbolic_inputs(),
        )
    )


def _block_diffusion_graph_inputs(
    inputs: BlockDiffusionInputs[Any],
) -> BlockDiffusionGraphInputs:
    """Returns a denoiser's inputs as its graph takes them: keyed, in order."""
    return BlockDiffusionGraphInputs(
        (entry.name, getattr(inputs, entry.name))
        for entry in dataclasses.fields(inputs)
    )


def supports_pipeline_stages(module_cls: type[Module[..., Any]]) -> bool:
    """Returns whether a registered decoder builds as pipeline stages.

    A decoder that sets ``supports_pipeline_stages`` builds the layers of the
    stage its config carries. On a stage after the first it starts from
    :attr:`~max.pipelines.lib.role_contracts.DecoderInputs.stage_boundary`,
    and on a stage before the last it returns the tree it hands the next
    stage in place of its outputs.
    """
    return bool(getattr(module_cls, "supports_pipeline_stages", False))


def broadcasts_verify_range(module_cls: type[Module[..., Any]]) -> bool:
    """Whether a decoder's plain ``VERIFY`` broadcasts one range.

    A decoder that derives :class:`BroadcastsVerifyRange` keeps the single
    range its gather built before the tail owned the rows, which avoids a
    cross-device rebind of the shared symbolic length.
    """
    return issubclass(module_cls, BroadcastsVerifyRange)


def _layout_takes_rows(input_layout: Sequence[str] | None) -> bool:
    """Whether a layout names ``logit_rows`` in place of ``return_n_logits``."""
    return (
        input_layout is not None
        and "logit_rows" in input_layout
        and "return_n_logits" not in input_layout
    )


def decoder_input_types(
    kv_params: KVCacheParamInterface,
    device_ref: DeviceRef,
    *,
    data_parallel_degree: int = 1,
    vision: VisionInputs[TensorLayout] | VisionInputs[TensorType] | None = None,
    token_positions: TensorType | None = None,
    batch_context_lengths: BatchContext[tuple[TensorType, ...]] | None = None,
    ep: object | None = None,
    hisparse: Sequence[TensorType] = (),
    lora: Sequence[TensorType] = (),
    constants: object | None = None,
    state: Sequence[Any] = (),
    scratch: Sequence[BufferType] = (),
    logit_rows: bool = False,
    derived_rows: LogitRows | None = None,
    input_layout: Sequence[str] | None = None,
) -> DecoderGraphInputs:
    """Returns a ``DECODER`` graph's input types, keyed by field.

    The keys are the :class:`~max.pipelines.lib.role_contracts.DecoderInputs`
    fields the deployment sets, in its order, and the leaves are the graph's
    inputs. The graph takes the tree as its one argument, so an exported
    graph names its inputs. It takes ``vision`` as a
    :class:`~max.nn.legacy.graph_groups.VisionMerge` group, the kind a
    serving engine feeds image embeddings by, ``scratch`` as a
    :class:`~max.nn.legacy.graph_groups.DecoderGraphScratch` group, and
    ``token_positions`` of more than one axis, M-RoPE's
    ``[3, total_seq_len]``, as a
    :class:`~max.nn.legacy.graph_groups.MRoPEPositions` group.

    Args:
        kv_params: The KV cache parameters that supply the ``kv`` subtree.
        device_ref: The device that holds the token and row-offset tensors.
        data_parallel_degree: The number of replicas. Above one, the graph
            also takes ``host_input_row_offsets`` and
            ``data_parallel_splits``.
        vision: The image embeddings' input types, when the graph is built
            with a ``VISION`` module. A graph built with them takes them on
            every batch, empty when the batch has no images.
        token_positions: The absolute position of each ragged token.
        batch_context_lengths: The context-length input types, when the
            decoder reads them, under the field of the length it reads.
        ep: The expert-parallel input types, when serving with expert
            parallelism, in the layout of the config's
            :attr:`~max.pipelines.lib.registration_runtime.ExpertParallelDeploymentConfig.expert_parallel_inputs`.
        hisparse: The per-device host and hot tables, followed by the CPU
            mirror, when the decoder enables HiSparse. The graph takes them
            as a :class:`~max.nn.legacy.graph_groups.HiSparseTables` group.
        lora: The LoRA input types, when serving LoRA adapters.
        constants: The checkpoint-backed deployment input types.
        state: The input types of the decoder's per-request state.
        scratch: The decoder's workspace buffer types.
        logit_rows: Whether the graph takes the head's row indices, which
            the batch processor builds on the host and uploads to
            ``device_ref`` each step. A ``input_layout`` that names
            ``logit_rows`` and not ``return_n_logits`` declares them too.
            Either way the batch group appends them after its own fields, in
            the count's slot only when an ``input_layout`` names it.
        derived_rows: The rows the graph builds from its own inputs, in
            place of an upload. The graph then takes ``logit_rows`` and
            ``return_n_logits`` only when the kind is ``VERIFY``, which
            takes the width, so a step stages no rows. The decoder gets
            :class:`LastRows`, :class:`AllRows` or :class:`VerifyRows`, and
            the tail turns it into rows from what each device holds.
        input_layout: The semantic fields in an existing graph's input
            order. Defaults to the role's canonical order.
    """
    takes_rows = (
        logit_rows or _layout_takes_rows(input_layout)
    ) and derived_rows is None
    data_parallel = data_parallel_degree > 1
    fields = [
        name
        for name in _BATCH_FIELDS
        if (
            data_parallel
            or name not in ("host_input_row_offsets", "data_parallel_splits")
        )
        and (
            name not in ("return_n_logits", "logit_rows")
            if derived_rows in (LogitRows.LAST, LogitRows.ALL)
            else name != ("return_n_logits" if takes_rows else "logit_rows")
        )
    ]
    batch = ragged_batch_inputs(
        device_ref,
        [_BATCH_FIELDS[name] for name in fields],
        data_parallel_degree=data_parallel_degree,
    )
    types: OrderedDict[str, object] = OrderedDict(
        (name, batch[_BATCH_FIELDS[name]]) for name in fields
    )
    types["kv"] = kv_params.get_symbolic_inputs()
    if token_positions is not None:
        types["token_positions"] = (
            MRoPEPositions(position_ids=token_positions)
            if token_positions.rank > 1
            else token_positions
        )
    if vision is not None:
        types["vision"] = VisionMerge(
            image_embeddings=vision.embeddings,
            image_token_indices=vision.scatter_indices,
        )
    if batch_context_lengths is not None:
        types["batch_context_lengths"] = batch_context_lengths
    if ep is not None:
        types["ep"] = ep
    if hisparse:
        types["hisparse"] = HiSparseTables.of(hisparse)
    if lora:
        types["lora"] = tuple(lora)
    if constants is not None:
        types["constants"] = constants
    if state:
        types["state"] = tuple(state)
    if scratch:
        types["scratch"] = DecoderGraphScratch(buffers=tuple(scratch))
    order = _FIELD_ORDER if input_layout is None else tuple(input_layout)
    if input_layout is not None:
        duplicates = sorted({name for name in order if order.count(name) > 1})
        unknown = sorted(set(order) - set(_FIELD_ORDER))
        missing = sorted(set(types) - set(order))
        if duplicates or unknown or missing:
            raise ValueError(
                f"invalid decoder input_layout: duplicate fields {duplicates}, "
                f"unknown fields {unknown}, missing fields {missing}"
            )
    return DecoderGraphInputs(
        (name, types[name]) for name in order if name in types
    )


def _decoder_fields(
    inputs: Mapping[str, Any], ep_mesh: DeviceMesh | None = None
) -> OrderedDict[str, Any]:
    """Returns a decoder graph's named inputs as its role's fields.

    The graph takes ``vision`` as a ``vision_merge`` group, which the decoder
    reads as :class:`~max.pipelines.lib.role_contracts.VisionInputs`.
    It takes ``batch_context_lengths``, ``scratch`` and multi-axis
    ``token_positions`` as ``batch_context``, ``decoder_scratch`` and
    ``mrope_positions`` groups, which it reads as their tensors alone.
    Given ``ep_mesh``, the decoder reads ``ep`` as
    :class:`~max.nn.ep.EPBuffers` over it.
    """
    fields = OrderedDict(inputs)
    if (ep := fields.get("ep")) is not None and ep_mesh is not None:
        fields["ep"] = ep_init.payload_buffers(ep, ep_mesh)
    if isinstance(positions := fields.get("token_positions"), MRoPEPositions):
        fields["token_positions"] = positions["position_ids"]
    if (vision := fields.get("vision")) is not None:
        fields["vision"] = VisionInputs(
            embeddings=vision["image_embeddings"],
            scatter_indices=vision["image_token_indices"],
        )
    if (lengths := fields.get("batch_context_lengths")) is not None:
        fields["batch_context_lengths"] = tuple(tree.leaves(lengths))
    if (scratch := fields.get("scratch")) is not None:
        fields["scratch"] = tuple(scratch["buffers"])
    return fields


def _signal_buffer_index(
    input_types: Mapping[str, object], input_layout: Sequence[str] | None
) -> int | None:
    """Returns where a ModuleV3 decoder's graph takes its signal buffers.

    A decoder whose ``input_layout`` names ``signals`` takes them there:
    after the graph inputs of every field before it, a distributed field
    taking one input per device. Otherwise its compiled graph adds them after
    the last input, and only on several devices.

    Args:
        input_types: The graph's input types, keyed by field.
        input_layout: The decoder's ``input_layout``, if it declares one.
    """
    if input_layout is None or "signals" not in input_layout:
        return None
    before = input_layout[: list(input_layout).index("signals")]
    return sum(
        leaf.mesh.num_devices if isinstance(leaf, TensorLayout) else 1
        for name in before
        if name in input_types
        for leaf in tree.leaves(input_types[name])
    )


def decoder_vision_input_types(
    mesh: DeviceMesh, dtype: DType, hidden_size: int
) -> VisionInputs[TensorLayout]:
    """Returns the decoder's ``vision`` input types, replicated on ``mesh``."""
    replicated = DeviceMapping(mesh, (Replicated(),) * len(mesh.mesh_shape))
    return VisionInputs(
        embeddings=TensorLayout(
            dtype, ["vision_merged_seq_len", hidden_size], replicated
        ),
        scatter_indices=TensorLayout(
            DType.int32, ["total_image_tokens"], replicated
        ),
    )


@runtime_checkable
class VisionBatchProcessor(SupportsVisionEncoding[Any], Protocol):
    """The batch processor of a registration with a ``VISION`` module.

    It packs and encodes the images, through the vision graph the pipeline
    model compiles and binds to it.
    """

    def bind_vision_encoder(
        self,
        *,
        vision_model: CompiledCallable[Any, Any],
        session: InferenceSession,
    ) -> None:
        """Binds the compiled vision graph and the session that runs it."""


@dataclass(kw_only=True)
class DecoderModelInputs(ModelInputs):
    """The prepared inputs of a registered ``DECODER``."""

    tokens: Buffer
    """The batch's ragged tokens."""

    input_row_offsets: Buffer
    """Each sequence's start in :attr:`tokens`."""

    return_n_logits: Buffer | None = None
    """How many logits per sequence to return, when the graph takes the
    count rather than the host's rows."""

    logit_rows: Buffer | None = None
    """The head's row indices, when the decoder's graph takes them."""

    token_positions: Buffer | None = None
    """Each ragged token's absolute sequence position, when declared."""

    host_input_row_offsets: Buffer | None = None
    """A CPU copy of :attr:`input_row_offsets`, under data parallelism."""

    data_parallel_splits: Buffer | None = None
    """Each replica's first sequence, under data parallelism."""

    batch_context_lengths: list[Buffer] | None = None
    """Each replica's page-aligned KV context length, when the graph takes
    them."""

    ep_inputs: tuple[Buffer, ...] = ()
    """The expert-parallel communication buffers, under expert parallelism."""

    hisparse_inputs: tuple[Buffer, ...] = ()
    """The HiSparse tables and host mirror, when declared."""

    signal_buffers: tuple[Buffer, ...] = ()
    """The graph-API decoder's allreduce signal buffers, when required."""

    constants: tree.Tree[Buffer] | None = None
    """The checkpoint-backed inputs, retained across steps."""

    state: tuple[tree.Tree[Buffer], ...] = ()
    """The decoder's per-request state inputs, when it declares any."""

    scratch: tuple[Buffer, ...] = ()
    """The decoder's workspace buffers, when it declares any."""
    stage_boundary: tree.Tree[Buffer] | None = None
    """The preceding stage's forwarded tensors, in a
    :class:`~max.nn.legacy.graph_groups.StageBoundary` group, since the batch
    processor binds the graph's input tree."""

    request_ids: tuple[RequestID, ...] = ()
    """The step's requests in batch order, when the decoder keeps state for
    them."""

    input_tree_def: tree.TreeDef | None = None
    """The graph's semantic input order, bound by its batch processor."""

    def input_fields(self) -> DecoderInputs[tree.Tree[Buffer], Buffer]:
        """Returns the step's buffers as the shared role tree dataclass."""
        return DecoderInputs[tree.Tree[Buffer], Buffer](
            tokens=self.tokens,
            vision=VisionInputs[tree.Tree[Buffer]](
                embeddings=tuple(self.vision_embeddings),
                scatter_indices=tuple(self.vision_scatter_indices),
            ),
            input_row_offsets=self.input_row_offsets,
            token_positions=self.token_positions,
            host_input_row_offsets=self.host_input_row_offsets,
            return_n_logits=self.return_n_logits,
            logit_rows=self.logit_rows,
            data_parallel_splits=self.data_parallel_splits,
            signals=self.signal_buffers,
            kv=self.kv_cache_inputs,
            batch_context_lengths=(
                tuple(self.batch_context_lengths)
                if self.batch_context_lengths is not None
                else None
            ),
            ep=self.ep_inputs,
            hisparse=self.hisparse_inputs,
            lora=tuple(self.lora_buffers),
            constants=self.constants,
            state=self.state,
            scratch=self.scratch,
            stage_boundary=self.stage_boundary,
        )

    @property
    def buffers(self) -> tuple[Buffer, ...]:
        """The step's buffers, in the graph's input order."""
        fields = self.input_fields()
        structure = self.input_tree_def
        if structure is None:
            _, structure = tree.flatten(fields)
        return cast(
            tuple[Buffer, ...],
            _flatten_role_inputs(structure, fields, flat_fields=("ep",)),
        )


class DecoderBatchProcessor(BatchProcessor[TextContext, DecoderModelInputs]):
    """Batches ragged text for a registered ``DECODER``.

    Under data parallelism it concatenates every replica's batch, in replica
    order, and records where each replica's sequences start. It also fills
    the optional inputs the bound graph takes: each replica's context length
    and the expert-parallel buffers.
    """

    _batch_context_lengths: BatchContextLengths | None = None
    _ep_comm_initializer: ExpertParallelExchange | None = None
    _input_tree_def: tree.TreeDef | None = None

    def bind_input_tree(self, input_tree: OrderedDict[str, object]) -> None:
        """Binds the graph's inputs, and sizes the ones this fills."""
        super().bind_input_tree(input_tree)
        _, self._input_tree_def = tree.flatten(_decoder_fields(input_tree))
        # One per replica, or one per device of each replica, as declared.
        lengths = tree.leaves(input_tree.get("batch_context_lengths", ()))
        self._batch_context_lengths = None
        if lengths:
            assert isinstance(lengths[0], TensorType)
            replicas = self.runtime.data_parallel_degree
            self._batch_context_lengths = BatchContextLengths(
                replicas,
                self.runtime.pipeline_config.model.kv_cache.kv_cache_page_size,
                devices_per_replica=len(lengths) // max(1, replicas),
                dtype=lengths[0].dtype,
            )

    def bind_ep_comm_initializer(
        self, initializer: ExpertParallelExchange | None
    ) -> None:
        """Binds the expert-parallel buffers each batch passes the graph."""
        self._ep_comm_initializer = initializer

    constant_inputs: ConstantInputs | None = None
    """The deployment's constant input trees, owned for its lifetime."""

    state_store: RequestStateStore | None = None
    """The decoder's per-request state store, which fills the batch's state
    inputs. The pipeline model sets it once it builds the store."""

    scratch: DecoderScratch | None = None
    """The decoder's workspace, which every batch passes. The pipeline model
    sets it once it allocates the buffers."""

    def max_dims(
        self, dims: Iterable[str], kv_params: KVCacheParamInterface
    ) -> dict[str, int]:
        """Returns the largest size each per-step input dim can take.

        The state store bounds the dims its inputs introduce, and the runtime
        the rest.

        Raises:
            ValueError: If neither bounds a dim.
        """
        dims = list(dims)
        state_bounds = (
            self.state_store.max_dims() if self.state_store is not None else {}
        )
        bounds = self.runtime.max_dims(
            [dim for dim in dims if dim not in state_bounds], kv_params
        )
        return {
            dim: state_bounds[dim] if dim in state_bounds else bounds[dim]
            for dim in dims
        }

    def get_symbolic_inputs(
        self,
        *,
        kv_params: KVCacheParamInterface,
        device_refs: list[DeviceRef],
    ) -> list[Any]:
        """Returns the bound graph's inputs, or its defaults before binding."""
        if self.input_tree is not None:
            return tree.leaves(self.input_tree)
        return tree.leaves(
            decoder_input_types(
                kv_params,
                device_refs[0],
                data_parallel_degree=self.runtime.data_parallel_degree,
                state=(
                    self.state_store.input_types()
                    if self.state_store is not None
                    else ()
                ),
                scratch=(
                    self.scratch.input_types if self.scratch is not None else ()
                ),
            )
        )

    def prepare_initial_token_inputs(
        self,
        replica_batches: Sequence[Sequence[TextContext]],
        kv_cache_inputs: KVCacheInputs[Buffer, Buffer] | None = None,
        return_n_logits: int = 1,
    ) -> DecoderModelInputs:
        """Packs the replicas' contexts into one ragged batch.

        Raises:
            ValueError: If there is a batch for other than one replica per
                data-parallel rank.
        """
        assert kv_cache_inputs is not None
        data_parallel_degree = self.runtime.data_parallel_degree
        context_batch: Sequence[TextContext]
        if data_parallel_degree == 1:
            context_batch = single_replica_context_batch(
                replica_batches, processor_name=type(self).__qualname__
            )
        elif len(replica_batches) != data_parallel_degree:
            raise ValueError(
                f"data parallelism expects {data_parallel_degree} replica "
                f"batches, got {len(replica_batches)}"
            )
        else:
            context_batch = [ctx for batch in replica_batches for ctx in batch]
        if context_batch:
            tokens, input_row_offsets = (
                build_single_replica_ragged_token_arrays(
                    cast(Sequence[RaggableContext], context_batch)
                )
            )
        else:
            # Under expert parallelism a replica with no requests still runs,
            # since the others' experts wait on it.
            tokens = np.empty(0, dtype=np.int64)
            input_row_offsets = np.zeros(1, dtype=np.uint32)
        device = self.runtime.devices[0]
        splits = (
            compute_data_parallel_splits(replica_batches)
            if data_parallel_degree > 1
            else None
        )
        # A ModuleV3 tree names its batch inputs at its top level; a
        # graph-API tree nests them in its ``batch`` group.
        input_tree = self.input_tree
        batch_group = {} if input_tree is None else input_tree.get("batch", {})
        assert isinstance(batch_group, Mapping)
        batch_names = (
            set() if input_tree is None else {*input_tree, *batch_group}
        )
        takes_count = input_tree is None or "return_n_logits" in batch_names
        inputs = DecoderModelInputs(
            tokens=Buffer.from_numpy(tokens).to(device),
            input_row_offsets=Buffer.from_numpy(input_row_offsets).to(device),
            return_n_logits=Buffer.from_numpy(
                np.array([return_n_logits], dtype=np.int64)
            )
            if takes_count
            else None,
            kv_cache_inputs=kv_cache_inputs,
            input_tree_def=self._input_tree_def,
        )
        if self.input_tree is not None and "token_positions" in self.input_tree:
            position_type = _decoder_fields(self.input_tree)["token_positions"]
            assert isinstance(position_type, TensorType)
            inputs.token_positions = Buffer.from_numpy(
                self.token_positions(context_batch, position_type)
            ).to(position_type.device.to_device())
        if "logit_rows" in batch_names:
            logit_rows = build_logit_rows(
                input_row_offsets,
                self.runtime.logit_row_kind,
                count=return_n_logits,
            )
            # The graph takes the rows on the decoder's device, so a captured
            # step copies nothing from the host.
            inputs.logit_rows = Buffer.from_numpy(logit_rows).to(device)
        if data_parallel_degree > 1:
            assert splits is not None
            inputs.host_input_row_offsets = Buffer.from_numpy(input_row_offsets)
            inputs.data_parallel_splits = Buffer.from_numpy(splits)
        if self._batch_context_lengths is not None:
            inputs.batch_context_lengths = self._batch_context_lengths.update(
                replica_batches
            )
        if self._ep_comm_initializer is not None:
            inputs.ep_inputs = tuple(self._ep_comm_initializer.model_inputs())
        if isinstance(self.runtime.lora_manager, LoRAManagerV3):
            inputs.lora_buffers = self.runtime.lora_manager.input_buffers(
                context_batch, input_row_offsets, device
            )
        if self.constant_inputs is not None:
            inputs.constants = self.constant_inputs.buffers
        if self.state_store is not None:
            inputs.state = self.state_store.prepare(context_batch)
            inputs.request_ids = tuple(ctx.request_id for ctx in context_batch)
        if self.scratch is not None:
            inputs.scratch = self.scratch.buffers
        return inputs

    def token_positions(
        self, context_batch: Sequence[TextContext], position_type: TensorType
    ) -> npt.NDArray[np.integer[Any]]:
        """Returns each ragged token's absolute position in its sequence.

        A decoder that declares positions of another shape overrides this
        in its batch processor.
        """
        dtype = position_type.dtype.to_numpy()
        if not context_batch:
            return np.empty(0, dtype=dtype)
        return np.concatenate(
            [
                np.arange(
                    ctx.tokens.current_position - ctx.tokens.active_length,
                    ctx.tokens.current_position,
                    dtype=dtype,
                )
                for ctx in context_batch
            ]
        )

    def process_outputs(
        self, outputs: Sequence[Buffer | object]
    ) -> ModelOutputs:
        """Maps raw execution buffers to :class:`ModelOutputs`."""
        return process_ragged_kv_outputs(
            outputs,
            logit_row_kind=self.runtime.logit_row_kind,
            taps=self.runtime.taps,
        )


_GroupedOutputs: TypeAlias = (
    GroupedDecoderOutputs[Tensor]
    | tuple[GroupedDecoderOutputs[Tensor], RequestStateGroup]
)
"""A decoder graph's outputs, named by group as :func:`_grouped_outputs`
names them."""


_Decoder: TypeAlias = (
    Module[[DecoderInputs], DecoderOutputs]
    | Module[[DecoderInputs], TailOutputs]
    | Module[[DecoderInputs], DecoderOutputs | TailOutputs]
    | Module[[DecoderInputs], DecoderOutputs | tuple[Tensor, ...]]
    | Module[[DecoderInputs], TailOutputs | tuple[Tensor, ...]]
    | Module[[DecoderInputs], DecoderOutputs | TailOutputs | tuple[Tensor, ...]]
    | Module[[RowDecoderInputs], DecoderOutputs]
    | Module[[RowDecoderInputs], TailOutputs]
    | Module[[RowDecoderInputs], DecoderOutputs | TailOutputs]
    | Module[[RowDecoderInputs], DecoderOutputs | tuple[Tensor, ...]]
    | Module[[RowDecoderInputs], TailOutputs | tuple[Tensor, ...]]
    | Module[
        [RowDecoderInputs], DecoderOutputs | TailOutputs | tuple[Tensor, ...]
    ]
)
"""A decoder module. One that builds pipeline stages returns a tuple in place
of its outputs on a stage before the last."""


_LeafT = TypeVar("_LeafT")


@dataclass(frozen=True)
class _DraftBoundary(Generic[_LeafT]):
    """What crosses a cut between stages that write a draft's context.

    Mach hands a ``stage_boundary`` group's leaves on in flatten order: the
    handoff's leaves, then the running sum. Each is ``[tokens, width]``.
    """

    handoff: tree.Tree[_LeafT]
    running_sum: tree.Tree[_LeafT]

    def __tree_flatten__(
        self,
    ) -> tuple[tuple[tree.Tree[_LeafT], tree.Tree[_LeafT]], None]:
        return (self.handoff, self.running_sum), None

    @classmethod
    def __tree_unflatten__(
        cls, meta: None, children: Sequence[tree.Tree[_LeafT]]
    ) -> _DraftBoundary[_LeafT]:
        handoff, running_sum = children
        return cls(handoff, running_sum)


class _DecoderGraph(Module[[DecoderGraphInputs], object]):
    """Calls a decoder with :class:`RowDecoderInputs` built from its inputs.

    The graph takes the :func:`decoder_input_types` tree as its one argument
    and returns the decoder's outputs named by group, so an exported graph
    names both. A pipeline stage before the last returns what it hands the
    next stage in a ``hidden_states`` group, under ``stage_boundary``, and a
    trace-only stage returns the decoder's own tree. The graph binds the LoRA
    inputs into the decoder's LoRA layers before calling it. It is
    name-transparent to the decoder, so the weight names are the decoder's
    own. With ``derived_rows`` it hands the decoder a :class:`LastRows`,
    :class:`AllRows` or :class:`VerifyRows` marker in place of an input.
    """

    def __init__(
        self,
        decoder: _Decoder,
        *,
        lora_manager: LoRAManagerV3 | None = None,
        taps: tuple[TapSpec, ...] = (),
        stage: PipelineStage | None = None,
        ep_mesh: DeviceMesh | None = None,
        draft: _ContextStage | None = None,
        derived_rows: LogitRows | None = None,
        broadcast_verify_range: bool = False,
    ) -> None:
        super().__init__()
        # The LoRA weight adapter nests every checkpoint key under `model.`.
        decoder.name_transparent = lora_manager is None
        self.model = decoder
        self.lora_manager = lora_manager
        self.taps = taps
        # Not ``stage``: that name is ``Module``'s own method.
        self.pipeline_stage = stage
        self.last_stage = stage is None or stage.is_last
        self.ep_mesh = ep_mesh
        self.draft = draft
        self.derived_rows = derived_rows
        self.broadcast_verify_range = broadcast_verify_range

    def forward(self, inputs: DecoderGraphInputs) -> object:
        """Groups the graph's inputs into fields and runs the decoder.

        Args:
            inputs: The graph's inputs, as :func:`decoder_input_types` built
                them.

        Returns:
            The last stage's grouped outputs, or what an earlier stage hands
            to the next one (see :meth:`_handed_on`).
        """
        named = _decoder_fields(inputs, self.ep_mesh)
        if self.derived_rows is not None:
            named["logit_rows"] = derived_rows_marker(
                self.derived_rows,
                named.get("input_row_offsets"),
                named.get("return_n_logits"),
                broadcast_range=self.broadcast_verify_range,
            )
        fields = RowDecoderInputs(**named)
        if (boundary := fields.stage_boundary) is not None:
            # The decoder starts from the tree the previous stage returned.
            stage = self.pipeline_stage
            assert stage is not None and stage.boundary_types is not None
            fields = dataclasses.replace(
                fields,
                stage_boundary=tree.unflatten(
                    tree.flatten(stage.boundary_types)[1],
                    list(boundary["values"]),
                ),
            )
        if fields.lora is not None:
            assert self.lora_manager is not None
            self.lora_manager.bind_inputs(self.model, fields.lora)
        if self.draft is not None:
            return self._writing_draft_context(fields)
        outputs: object = self.model(fields)
        if not self.last_stage:
            if isinstance(outputs, StageOutputs):
                outputs = outputs.handoff
            return self._handed_on(outputs)
        assert isinstance(outputs, (DecoderOutputs, TailOutputs))
        return _grouped_outputs(outputs, self.taps)

    def _handed_on(self, outputs: object) -> object:
        """Returns what a stage before the last hands to the next stage.

        A trace-only stage returns ``outputs`` as they are, any tree. Any
        other stage returns their leaves in a ``hidden_states`` group.
        """
        stage = self.pipeline_stage
        assert stage is not None
        if stage.trace_only:
            # The next stage's boundary types are read off this tree.
            return outputs
        handed = stage_outputs(stage, outputs)
        assert isinstance(handed, GroupedDecoderOutputs)
        return handed

    def _writing_draft_context(self, fields: RowDecoderInputs) -> object:
        """Runs the decoder on a stage that writes a draft's context.

        Each stage adds the terms of its taps to the running sum, which a first
        stage without a tap starts at zero. The last stage writes the draft's
        KV from the sum.
        """
        assert self.draft is not None
        running: Tensor | None = None
        if (boundary := fields.stage_boundary) is not None:
            assert isinstance(boundary, _DraftBoundary)
            assert isinstance(boundary.running_sum, Tensor)
            running = boundary.running_sum
            fields = dataclasses.replace(
                fields, stage_boundary=boundary.handoff
            )
        kv = fields.kv
        if self.last_stage:
            fields = dataclasses.replace(fields, kv=kv["target"])
        outputs: (
            tree.Tree[Tensor] | DecoderOutputs | TailOutputs | StageOutputs
        ) = self.model(fields)
        if self.draft.columns:
            if isinstance(outputs, TailOutputs):
                (captures,) = outputs.hidden_states
                outputs = outputs._replace(hidden_states=())
            elif isinstance(outputs, DecoderOutputs):
                hidden = outputs.hidden_states
                # A graph-API decoder returns one hidden state, not a tap list.
                assert isinstance(hidden, Tensor)
                captures = hidden
                outputs = dataclasses.replace(outputs, hidden_states=None)
            else:
                assert isinstance(outputs, StageOutputs)
                captures = outputs.captures
                outputs = outputs.handoff
            assert isinstance(captures, Tensor)
            terms = self.draft.terms(captures)
            running = terms if running is None else _added(running, terms)
        elif running is None:
            # Mach moves the same tensors across every cut.
            assert not self.last_stage
            first = tree.leaves(outputs, leaf=Tensor)[0]
            running = self.draft.zeros(first.shape[0])
        assert running is not None
        if not self.last_stage:
            assert not isinstance(
                outputs, (DecoderOutputs, TailOutputs, StageOutputs)
            )
            return self._handed_on(
                _DraftBoundary(outputs, _first_shard(running))
            )
        self.draft.write(running, kv["draft"], fields.input_row_offsets)
        assert isinstance(outputs, (DecoderOutputs, TailOutputs))
        return _grouped_outputs(outputs, self.taps)


def _added(received: Tensor, terms: Tensor) -> Tensor:
    """Returns ``received`` plus ``terms``, added in float32.

    The result has the dtype and placement of ``terms``.
    """
    mesh = terms.mesh
    if mesh.num_devices == 1:
        whole = Tensor.from_shard_values(received.local_shards, terms.mapping)
    else:
        whole = F.distributed_broadcast(received, mesh).to(terms.mapping)
    return (whole.cast(DType.float32) + terms.cast(DType.float32)).cast(
        terms.dtype
    )


def _first_shard(running: Tensor) -> Tensor:
    """Returns the running sum on the first device of its mesh.

    The sum crosses a cut as this one tensor.
    """
    mesh = running.mesh
    if mesh.num_devices == 1:
        return running.local_shards[0]
    replicated = DeviceMapping(mesh, (Replicated(),) * len(mesh.mesh_shape))
    return running.to(replicated).local_shards[0]


def _grouped_outputs(
    outputs: DecoderOutputs | TailOutputs,
    taps: tuple[TapSpec, ...] = (),
) -> _GroupedOutputs:
    """Names a decoder's outputs by group, as a graph's outputs are.

    A graph-API decoder's fields go in a ``logits`` group and a unified
    tail's one logits tensor in its own. The hidden states follow in a
    ``hidden_states`` group, one entry per declared tap keyed by its
    declaration, and the per-request ``state`` in a
    :class:`~max.pipelines.lib.request_state.RequestStateGroup`. The leaves
    keep the role's order, so the graph's outputs do too.
    """
    grouped: GroupedDecoderOutputs[Tensor]
    hidden_states: Sequence[Tensor]
    if isinstance(outputs, TailOutputs):
        grouped = GroupedDecoderOutputs(logits=Logits(logits=outputs.logits))
        hidden_states = outputs.hidden_states
    else:
        grouped = GroupedDecoderOutputs(
            logits=Logits(
                next_token_logits=outputs.next_token_logits,
                logits=outputs.logits,
                logit_offsets=outputs.logit_offsets,
            )
        )
        if outputs.hidden_states is None:
            hidden_states = ()
        elif isinstance(outputs.hidden_states, tuple):
            hidden_states = outputs.hidden_states
        else:
            hidden_states = (outputs.hidden_states,)
    if hidden_states:
        # The engine reads a tap by the declaration it exports.
        tapped = zip(taps, hidden_states, strict=True)
        grouped["hidden_states"] = HiddenStates(
            {tap.name: (tensor,) for tap, tensor in tapped}
        )
    if not outputs.state:
        return grouped
    return grouped, RequestStateGroup(state=tuple(outputs.state))


def _role_outputs(outputs: _GroupedOutputs) -> DecoderOutputs:
    """Returns what :func:`_grouped_outputs` named as the role's outputs."""
    state: tuple[Tensor, ...] | None = None
    if isinstance(outputs, tuple):
        outputs, state_group = outputs
        state = state_group["state"]
    logits = outputs.logits
    # A unified tail returns one logits tensor and no next-token entry; the
    # pipeline model's ``_to_model_outputs`` sets that field.
    next_token_logits = logits.get("next_token_logits")
    hidden_states: tuple[Tensor, ...] | None = None
    if "hidden_states" in outputs:
        # One entry per declared tap, in tap order, each holding one tensor.
        hidden_states = tuple(
            tensor
            for states in outputs.hidden_states.values()
            for tensor in states
        )
    return DecoderOutputs(
        next_token_logits=next_token_logits,
        logits=logits.get("logits"),
        logit_offsets=logits.get("logit_offsets"),
        hidden_states=hidden_states,
        state=state,
    )


class _DenoiserGraph(
    Module[[BlockDiffusionGraphInputs], BlockDiffusionOutputs]
):
    """Calls a denoiser with its graph inputs as :class:`BlockDiffusionInputs`.

    It is name-transparent to the denoiser, so the weight names are the
    denoiser's own.
    """

    def __init__(
        self, denoiser: Module[[BlockDiffusionInputs], BlockDiffusionOutputs]
    ) -> None:
        super().__init__()
        denoiser.name_transparent = True
        self.model = denoiser

    def forward(
        self, inputs: BlockDiffusionGraphInputs
    ) -> BlockDiffusionOutputs:
        """Groups the graph's inputs into fields and runs the denoiser."""
        return self.model(BlockDiffusionInputs(**inputs))


def _returned_types(spec: GraphSpec) -> tree.Tree[Type[Any]]:
    """Returns the types of what a ModuleV3 graph returns, in its tree.

    Raises:
        ValueError: If it returns a tensor on several devices, which one
            tensor type can't describe.
    """
    staged, _ = spec._staged
    # The graph outputs every shard of a distributed tensor.
    types = staged.graph.output_types
    if len(types) != len(staged.out_layouts):
        raise ValueError(
            f"{spec.name} returns a tensor on several devices, which can't"
            " cross a pipeline cut"
        )
    return tree.unflatten(staged.out_tree, types)


def finalize_config(
    config: ArchConfig,
    huggingface_config: PreTrainedConfig,
    state_dict: MutableMapping[str, Any],
    outputs: ModelOutputConfig,
) -> ArchConfig:
    """Returns ``config`` finalized against the checkpoint.

    A config without ``finalize`` needs nothing from the checkpoint. A config
    whose ``finalize`` completes it in place and returns ``None`` finalizes a
    copy, so ``config`` itself never changes.

    Raises:
        TypeError: If ``finalize`` returns another type of config.
        ValueError: If the config's decoder can't fill a declared tap.
    """
    check_taps(type(config), outputs.taps)
    finalized_copy = copy.copy(config)
    finalize = getattr(finalized_copy, "finalize", None)
    if finalize is None:
        return config
    finalized = finalize(huggingface_config, state_dict, outputs)
    if finalized is None:
        return finalized_copy
    if not isinstance(finalized, type(config)):
        raise TypeError(
            f"{type(config).__qualname__}.finalize() returned "
            f"{type(finalized).__qualname__}, not the config"
        )
    return finalized


def _check_data_parallel(
    decoder_cls: type[Module[..., Any]],
    data_parallel_degree: int,
    num_devices: int,
) -> None:
    """Raises if a decoder can't run ``data_parallel_degree`` replicas.

    Raises:
        ValueError: If data parallelism is on and the decoder doesn't
            support it, or the replicas don't split the devices evenly into
            shares the decoder supports.
    """
    if data_parallel_degree <= 1:
        return
    if not supports_data_parallel(decoder_cls):
        raise ValueError(
            f"{decoder_cls.__qualname__} doesn't support data parallelism"
        )
    if data_parallel_degree != num_devices and not (
        supports_multi_device_replicas(decoder_cls)
        and num_devices % data_parallel_degree == 0
    ):
        raise ValueError(
            f"data parallelism needs one replica per device, got "
            f"{data_parallel_degree} replicas over {num_devices} devices"
        )


def writes_draft_context(pipeline_config: PipelineConfig) -> bool:
    """Returns whether a pipeline stage writes its draft's context.

    It does when it has a draft model and no speculative config.
    """
    return (
        pipeline_config.model.pipeline_stage is not None
        and pipeline_config.draft_model is not None
        and pipeline_config.speculative is None
    )


@dataclass(frozen=True)
class _DraftContext:
    """What a pipeline stage builds to write its share of a draft's context."""

    config: ArchConfig
    """The decoder config that captures the stage's taps."""
    module: _ContextStage
    """The stage's part of the draft."""
    weights: dict[str, WeightData]
    """The draft weights that the part declares, by graph name."""
    entries: tuple[WeightEntry, ...]
    """Names those weights from the draft checkpoint."""


class _ModulePipelineModelMeta(ABCMeta):
    """Pickles a pipeline model class that a registration builds.

    The class pickles as the call that rebuilds it, because it has no importable
    name.
    """


def _reduce_module_pipeline_model(
    cls: _ModulePipelineModelMeta,
) -> str | tuple[Any, ...]:
    # A derived builder names its own rebuild.
    if (rebuild := cls.__dict__.get("_rebuild")) is not None:
        return rebuild
    registration = cls.__dict__.get("_registration")
    if registration is None:
        return cls.__qualname__
    return module_pipeline_model, registration


copyreg.pickle(_ModulePipelineModelMeta, _reduce_module_pipeline_model)


class ModuleV3DecoderPipelineModel(
    LogProbabilitiesMixin,
    ModuleV3PipelineModelWithKVCache[TextContext, Any],
    metaclass=_ModulePipelineModelMeta,
):
    """Serves a registered text-generation ``DECODER``, and its ``VISION``.

    :func:`module_pipeline_model` subclasses it for each registration. The
    decoder is constructed as ``decoder_cls(config)`` on a mesh over the
    pipeline's devices: a ``dp`` axis under data parallelism, else a ``tp``
    axis. A ``VISION`` module runs on the first device; the vision cache
    copies its embeddings to every device.
    """

    decoder_cls: ClassVar[type[Module[..., Any]]]
    """The registered ``DECODER`` class."""

    vision_cls: ClassVar[type[Module[..., Any]] | None] = None
    """The registered ``VISION`` class, when the registration has one."""

    ep_comm_initializer: ExpertParallelExchange | None = None
    """The expert-parallel buffers the decoder takes, under expert
    parallelism."""

    _session: InferenceSession
    _runtime: ModuleRuntime
    _vision_module: Any = None
    _vision_config: object | None = None
    _unencoded_vision: (
        VisionInputs[TensorLayout] | VisionInputs[TensorType] | None
    ) = None
    _empty_vision: tuple[list[Buffer], list[Buffer]] | None = None

    batch_processor_cls: ClassVar[type[BatchProcessor[Any, Any]] | None] = (
        DecoderBatchProcessor
    )

    _state_store: RequestStateStore | None = None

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
            memory_plan=memory_plan,
            adapter=_stage_layer_adapter(
                type(self), adapter, pipeline_config.model.pipeline_stage
            ),
            logit_row_kind=logit_row_kind,
            taps=taps,
            max_batch_size=max_batch_size,
        )

    @property
    def _data_parallel_degree(self) -> int:
        return self.pipeline_config.model.data_parallel_degree

    def _device_mesh(self) -> DeviceMesh:
        """Returns the mesh the modules are constructed on.

        Raises:
            ValueError: If data parallelism is on and the decoder doesn't
                support it, or the replicas don't split the devices evenly
                into shares the decoder supports.
        """
        _check_data_parallel(
            type(self).decoder_cls,
            self._data_parallel_degree,
            len(self.devices),
        )
        return device_mesh(self.devices, self._data_parallel_degree)

    @property
    def vision_encoding(self) -> VisionBatchProcessor | None:
        """What encodes the batch's images, when ``VISION`` is registered.

        It is the registered batch processor.

        Raises:
            TypeError: If the registered batch processor can't encode images.
        """
        if self._vision_module is None:
            return None
        batching = self._batch_processor
        if not isinstance(batching, VisionBatchProcessor):
            raise TypeError(
                f"{type(batching).__qualname__} must encode images: "
                "implement VisionBatchProcessor"
            )
        return batching

    def pop_vision_metrics(self) -> VisionEncoderMetrics | None:
        """Returns and clears the batch processor's image encoder metrics."""
        batching = self._batch_processor
        if isinstance(batching, SupportsPooledVisionMetrics):
            return batching.pop_vision_metrics()
        return None

    def pop_video_metrics(self) -> VideoEncoderMetrics | None:
        """Returns and clears the batch processor's video encoder metrics.

        The pipeline reads video metrics only from the pipeline model, and
        a registered batch processor that encodes videos counts them.
        """
        batching = self._batch_processor
        if isinstance(batching, SupportsPooledVisionMetrics):
            return batching.pop_video_metrics()
        return None

    def load_graphs(self, session: InferenceSession) -> dict[str, Model]:
        """Compiles the graphs and binds the vision one to the batching.

        It keeps ``session`` for expert parallelism, which initializes while
        the config is completed.
        """
        self._session = session
        models = super().load_graphs(session)
        constants = getattr(self.batch_processor, "constant_inputs", None)
        if (
            isinstance(constants, ConstantInputs)
            and constants.initializer is not None
        ):
            initializer = self.compiled_modules[GraphRole.STATIC_INIT]
            assert isinstance(initializer, CompiledCallable)
            constants.initialize(initializer, session)
        # A pipeline stage after the first compiles no VISION graph.
        vision_model = self.compiled_graphs.get(GraphRole.VISION)
        if (
            vision_model is not None
            and (vision := self.vision_encoding) is not None
        ):
            vision.bind_vision_encoder(
                vision_model=vision_model, session=session
            )
        return models

    @classmethod
    def names_decoder_weights(
        cls, config: PipelineConfig, arch: SupportedArchitecture
    ) -> bool:
        """Returns whether :meth:`_load_state_dict` names the decoder.

        Its naming is :func:`_registered_weight_naming`'s.
        """
        adapter = arch.artifact_adapter(config.model.huggingface_config)
        return bool(
            _registered_weight_naming(cls, adapter).get(GraphRole.DECODER)
        )

    def _load_state_dict(self) -> dict[str, Any]:
        """Loads raw keys when config finalization precedes weight transforms.

        A checkpoint that loads through rules names each module's weights.
        """
        if naming := _registered_weight_naming(type(self), self.adapter):
            self.weight_naming = naming
        if getattr(
            type(self).model_config_cls, "preserve_checkpoint_keys", False
        ):
            self._checkpoint = {
                name: weight.data() for name, weight in self.weights.items()
            }
            return self._checkpoint
        return super()._load_state_dict()

    @classmethod
    def draft_context_builder(
        cls, pipeline_config: PipelineConfig
    ) -> RegisteredDraftBuilder | None:
        """Returns the builder of the draft whose context a stage writes.

        It returns ``None`` when the class resolves no draft. The registry
        serves such a stage through a subclass that resolves the draft.
        """
        del pipeline_config
        return None

    def _create_model_config(self, state_dict: dict[str, Any]) -> Any:
        """Finalizes the config, then completes it with the deployment.

        The expert-parallel buffers initialize in between, since they depend
        on the finalized config and the modules read their node ID.

        Raises:
            ValueError: If the deployment asks for expert parallelism and the
                config doesn't support it.
        """
        config = finalize_config(
            self.arch_config,
            self.huggingface_config,
            state_dict,
            ModelOutputConfig(
                logit_row_kind=self.logit_row_kind, taps=self.taps
            ),
        )
        settings = self.pipeline_config.runtime
        runtime = ModuleRuntime(
            mesh=self._device_mesh(),
            data_parallel_degree=self._data_parallel_degree,
            max_batch_input_tokens=settings.max_batch_input_tokens,
            max_batch_total_tokens=self.planned_max_batch_total_tokens,
            ep_size=settings.ep_size,
            ep_use_allreduce=settings.ep_use_allreduce,
            ep_backend=settings.ep_backend,
            ep_node_id=settings.ep_node_id,
            max_batch_size=self.max_batch_size,
        )
        if runtime.ep_size > 1 and uses_expert_parallel_exchange(config):
            if not isinstance(config, ExpertParallelDeploymentConfig):
                raise ValueError(
                    f"{type(config).__qualname__} doesn't support expert "
                    "parallelism"
                )
            ep, self.ep_comm_initializer, modules = (
                config.expert_parallel_inputs.initialize(
                    self._session,
                    config.expert_parallel_config(runtime),
                    runtime.mesh,
                )
            )
            runtime = dataclasses.replace(runtime, ep=ep)
            self.compiled_modules = {**self.compiled_modules, **modules}
        self._runtime = runtime
        if isinstance(config, DeploymentConfig):
            config = config.apply_runtime(runtime)
        return config

    def _decoder_ep_inputs(self, model_config: Any) -> object | None:
        """Returns the decoder's ``ep`` input types, under expert parallelism."""
        if self._runtime.ep is None:
            return None
        assert isinstance(model_config, ExpertParallelDeploymentConfig)
        return ep_input_tree(model_config, self._runtime.ep)

    def _derived_rows(
        self, input_layout: Sequence[str] | None
    ) -> LogitRows | None:
        """Returns the rows the graph builds itself, none when it takes them.

        ``LAST`` and ``ALL`` always derive their rows. A plain ``VERIFY`` on
        a mesh whose layout has a count derives them from the verify width
        and the offsets. Deriving :class:`BroadcastsVerifyRange` picks
        whether the width's range is built once and broadcast, as main's
        gather did, or on every device.
        """
        kind = self.logit_row_kind
        if kind is LogitRows.LAST or kind is LogitRows.ALL:
            return kind
        if (
            kind is LogitRows.VERIFY
            and len(self.device_refs) > 1
            and (input_layout is None or "return_n_logits" in input_layout)
        ):
            return LogitRows.VERIFY
        return None

    def _batch_context_length_types(
        self, model_config: Any
    ) -> BatchContext[tuple[TensorType, ...]] | None:
        """Returns the decoder's ``batch_context_lengths`` input types.

        One ``int32`` ``length`` per replica. Replicas that span several
        devices of a ``(dp, tp)`` mesh take one per device, each device its
        replica's. A decoder that sets ``takes_total_context_length`` takes
        one ``uint32`` ``total_length`` per device instead. ``None`` when its
        config doesn't take them.
        """
        if not (
            isinstance(model_config, DeploymentConfig)
            and model_config.takes_batch_context_lengths
        ):
            return None
        replicas = self._data_parallel_degree
        devices_per_replica = len(self.devices) // max(1, replicas)
        if getattr(type(self).decoder_cls, "takes_total_context_length", False):
            return BatchContext(
                total_length=batch_context_length_types(
                    replicas,
                    devices_per_replica=devices_per_replica,
                    dtype=DType.uint32,
                )
            )
        mesh = self._device_mesh()
        if not (DP in mesh.axis_names and TP in mesh.axis_names):
            devices_per_replica = 1
        return BatchContext(
            length=batch_context_length_types(
                replicas, devices_per_replica=devices_per_replica
            )
        )

    def _decoder_vision_inputs(
        self, model_config: Any
    ) -> VisionInputs[TensorLayout] | VisionInputs[TensorType] | None:
        """Returns the decoder's ``vision`` input types, with ``VISION``."""
        declared_types = getattr(
            type(self).decoder_cls, "vision_input_types", None
        )
        if declared_types is not None:
            return declared_types(model_config, self._device_mesh())
        if self._vision_module is None:
            return None
        return decoder_vision_input_types(
            self._device_mesh(),
            self._vision_module.embedding_dtype,
            self._vision_module.embedding_dim,
        )

    def _instantiate_module(self, model_config: Any) -> Any:
        """Constructs the registered decoder on the pipeline's mesh.

        Raises:
            ValueError: If data parallelism is on and the decoder doesn't
                support it, or the replicas don't split the devices evenly
                into shares the decoder supports.
        """
        return construct_module(
            type(self).decoder_cls, model_config, self._device_mesh()
        )

    def _vision_graph_spec(
        self, model_config: Any, checkpoint: Mapping[str, Any] | None = None
    ) -> GraphSpec | None:
        """Constructs the ``VISION`` module, and returns its graph.

        Only the first pipeline stage embeds tokens, so only it encodes
        images.
        """
        vision_cls = type(self).vision_cls
        stage = self.pipeline_config.model.pipeline_stage
        if vision_cls is None or (stage is not None and not stage.is_first):
            return None
        if not _vision_enabled(vision_cls, model_config):
            self._vision_module = self._vision_config = None
            return None
        vision = _build_vision(vision_cls, model_config, self.devices[0])
        self._vision_module = vision
        self._vision_config = model_config
        return _vision_spec(
            vision,
            model_config,
            self._checkpoint if checkpoint is None else checkpoint,
        )

    def vision_metadata(self) -> VisionMetadata | None:
        """Returns the built ``VISION`` module's media layout.

        It reads :meth:`vision_metadata_for` with the config the module is
        built with. ``None`` before the module is built, or when it isn't.
        """
        if self._vision_config is None:
            return None
        return self.vision_metadata_for(
            self.pipeline_config, self._vision_config
        )

    def vision_preprocess_spec(self) -> GraphSpec | None:
        """Returns the built ``VISION`` module's image preprocessing graph.

        It reads :meth:`vision_preprocess_spec_for` with the config the
        module is built with. ``None`` before the module is built, or when
        it isn't.
        """
        if self._vision_config is None:
            return None
        return self.vision_preprocess_spec_for(
            self.pipeline_config, self._vision_config
        )

    def vision_preprocess_video_spec(self) -> GraphSpec | None:
        """Returns the built ``VISION`` module's video preprocessing graph.

        It reads :meth:`vision_preprocess_video_spec_for` with the config
        the module is built with. ``None`` before the module is built, or
        when it isn't.
        """
        if self._vision_config is None:
            return None
        return self.vision_preprocess_video_spec_for(
            self.pipeline_config, self._vision_config
        )

    @classmethod
    def vision_metadata_for(
        cls, pipeline_config: PipelineConfig, config: object
    ) -> VisionMetadata | None:
        """Returns the ``VISION`` module's ``vision_metadata`` for ``config``.

        A fused speculative-decoding pipeline, which never builds this
        pipeline model, reads its target's metadata here.

        Args:
            pipeline_config: The pipeline's configuration.
            config: The finalized config the ``VISION`` module is built with.

        Returns:
            The media layout, or ``None`` when no ``VISION`` module serves
            ``config`` or it declares no ``vision_metadata``.
        """
        hook = cls._vision_hook("vision_metadata", config)
        return None if hook is None else hook(pipeline_config, config)

    @classmethod
    def vision_preprocess_spec_for(
        cls, pipeline_config: PipelineConfig, config: object
    ) -> GraphSpec | None:
        """Returns the ``VISION`` module's ``vision_preprocess_spec``.

        Args:
            pipeline_config: The pipeline's configuration.
            config: The finalized config the ``VISION`` module is built with.

        Returns:
            The image preprocessing graph, or ``None`` when no ``VISION``
            module serves ``config`` or it declares no
            ``vision_preprocess_spec``.
        """
        hook = cls._vision_hook("vision_preprocess_spec", config)
        return None if hook is None else hook(pipeline_config, config)

    @classmethod
    def vision_preprocess_video_spec_for(
        cls, pipeline_config: PipelineConfig, config: object
    ) -> GraphSpec | None:
        """Returns the ``VISION`` module's ``vision_preprocess_video_spec``.

        Args:
            pipeline_config: The pipeline's configuration.
            config: The finalized config the ``VISION`` module is built with.

        Returns:
            The graph that preprocesses one segment of a video clip, or
            ``None`` when no ``VISION`` module serves ``config`` or it
            declares no ``vision_preprocess_video_spec``.
        """
        hook = cls._vision_hook("vision_preprocess_video_spec", config)
        return None if hook is None else hook(pipeline_config, config)

    @classmethod
    def _vision_hook(cls, name: str, config: object) -> Any:
        """Returns the ``VISION`` class's hook ``name`` that serves ``config``.

        ``None`` without a ``VISION`` class, when its ``is_enabled`` turns it
        off for ``config``, or when it declares no such hook.
        """
        vision_cls = cls.vision_cls
        if vision_cls is None or not _vision_enabled(vision_cls, config):
            return None
        return getattr(vision_cls, name, None)

    def _draft_context(
        self, model_config: ArchConfig, stage: PipelineStage
    ) -> _DraftContext | None:
        """Builds what this pipeline stage writes of a draft's context.

        A stage that holds no tap passes the running sum on unchanged, or
        starts it at zero on the first stage.

        Raises:
            ValueError: If the class resolves no draft, if the stage runs
                data-parallel replicas, or if the decoder config can't capture
                the taps.
        """
        builder = type(self).draft_context_builder(self.pipeline_config)
        if builder is None:
            if writes_draft_context(self.pipeline_config):
                raise ValueError(
                    f"{type(self).__qualname__} resolves no draft, so it can't"
                    " write the draft model's context on a pipeline stage."
                    " Resolve the architecture with"
                    " PIPELINE_REGISTRY.architecture_for_config."
                )
            return None
        if self._data_parallel_degree > 1:
            raise ValueError(
                "A pipeline stage can't write a draft's context under data"
                " parallelism, which would sum one replica's rows into every"
                " replica"
            )
        draft = self.pipeline_config.draft_model
        assert draft is not None
        paths = draft.resolved_weight_paths()
        loaded = ModelLoadContext.from_pipeline_model(self)
        kv_params = self.kv_params
        context = dataclasses.replace(
            loaded,
            weights=load_weights(paths),
            adapter=builder.architecture.checkpoint_adapters(
                draft.huggingface_config,
                artifact_export=self.pipeline_config.artifact_export,
            ).get(weights_format(paths)),
            kv_params=kv_params.children["draft"]
            if isinstance(kv_params, MultiKVCacheParams) and stage.is_last
            else None,
            target_config=model_config,
        )
        module, held = builder.build_context_stage(
            context, stage.layers, stage.is_last, self._device_mesh()
        )
        if held:
            if not isinstance(model_config, DeploymentConfig):
                raise ValueError(
                    f"{type(model_config).__qualname__} can't capture the"
                    " draft's taps"
                )
            model_config = model_config.apply_model_load_context(
                dataclasses.replace(
                    loaded,
                    taps=(TapSpec(tuple(held), rows=LogitRows.ALL),),
                    target_layer_ids=held,
                )
            )
        return _DraftContext(
            config=model_config,
            module=module,
            weights={
                f"draft.{name}": value
                for name, value in builder.checkpoint_weights(
                    context, None
                ).items()
            },
            entries=tuple(
                entry.with_prefix("draft.")
                for entry in builder.weight_entries(context, None)
            ),
        )

    def graph_specs(self, model_config: Any) -> dict[str, GraphSpec]:
        """Returns the decoder graph, and the vision graph when registered.

        On a pipeline stage, the decoder graph is the stage's graph. A stage
        after the first also takes what the previous stage returned. A stage
        binds only the weights of its own layers. A stage that writes a draft's
        context also builds its share (:meth:`_draft_context`).

        Raises:
            NotImplementedError: If it serves LoRA adapters under data
                parallelism.
            ValueError: If the config has a pipeline stage that the decoder
                doesn't build. Also if a traced stage gives the next stage a
                tensor on several devices.
            StageTraced: On a stage that only traces. It carries the types of
                what the stage gives the next stage, in the tree that the stage
                returns them in.
        """
        stage = self.pipeline_config.model.pipeline_stage
        decoder_cls = type(self).decoder_cls
        if stage is not None and not supports_pipeline_stages(decoder_cls):
            raise ValueError(
                f"{decoder_cls.__qualname__} doesn't build pipeline stages"
            )
        draft = (
            None if stage is None else self._draft_context(model_config, stage)
        )
        if draft is not None:
            model_config = draft.config
        lora_manager = (
            self._lora_manager
            if isinstance(self._lora_manager, LoRAManagerV3)
            else None
        )
        if lora_manager is not None and self._data_parallel_degree > 1:
            raise NotImplementedError(
                "LoRA adapters can't be served under data parallelism yet"
            )
        processor = self.batch_processor
        if processor is not None:
            processor.config = model_config
        checkpoint = prepare_weights(self._checkpoint, model_config)
        vision_spec = self._vision_graph_spec(model_config, checkpoint)
        state_dict = role_weights(
            self._prepare_state_dict(checkpoint, model_config),
            model_config,
            GraphRole.DECODER,
        )
        if draft is not None:
            state_dict |= draft.weights
            self.weight_naming = {
                **self.weight_naming,
                GraphRole.DECODER: (
                    *self.weight_naming.get(GraphRole.DECODER, ()),
                    *draft.entries,
                ),
            }
        self._init_distributed_runtime(model_config)
        constant_provider = getattr(decoder_cls, "constant_inputs", None)
        constants = (
            constant_provider(model_config, devices=self.devices)
            if constant_provider is not None
            else None
        )
        if constants is not None:
            assert isinstance(constants, ConstantInputs)
            assert isinstance(processor, DecoderBatchProcessor)
            processor.constant_inputs = constants
        self._state_store = bind_state_store(
            type(self).decoder_cls,
            model_config,
            self.batch_processor,
            max_batch_size=self.max_batch_size,
            devices=self.devices,
        )
        scratch = bind_decoder_scratch(
            type(self).decoder_cls,
            model_config,
            self.batch_processor,
            max_batch_size=self.max_batch_size,
            devices=self.devices,
        )
        module_default_dtype = self._module_default_dtype(
            state_dict, model_config
        )
        lora_types: list[TensorType] = []
        input_layout = getattr(decoder_cls, "input_layout", None)
        vision_types = self._decoder_vision_inputs(model_config)
        # A decoder can declare image inputs that no VISION module fills.
        self._unencoded_vision = (
            vision_types if self._vision_module is None else None
        )
        self._empty_vision = None
        with F.lazy(), default_dtype(module_default_dtype):
            decoder = self._instantiate_module(model_config)
            if lora_manager is not None:
                # wrap() puts the adapters on the decoder's projections. The
                # graph binds the LoRA inputs itself, so the wrapper wrap()
                # returns isn't the graph's root.
                lora_manager.wrap(decoder)
                lora_types = lora_manager.symbolic_inputs(self.device_refs[0])
        derived_rows = self._derived_rows(input_layout)
        decoder_inputs = decoder_input_types(
            self.kv_params,
            self.device_refs[0],
            data_parallel_degree=self._data_parallel_degree,
            vision=vision_types,
            token_positions=token_position_type(
                decoder_cls, model_config, self.device_refs[0]
            ),
            batch_context_lengths=self._batch_context_length_types(
                model_config
            ),
            ep=self._decoder_ep_inputs(model_config),
            hisparse=(
                model_config.hisparse_input_types()
                if getattr(model_config, "hisparse", None) is not None
                else ()
            ),
            lora=lora_types,
            constants=constants.input_types if constants is not None else None,
            state=(
                self._state_store.input_types()
                if self._state_store is not None
                else ()
            ),
            scratch=scratch.input_types if scratch is not None else (),
            logit_rows=True,
            derived_rows=derived_rows,
            input_layout=input_layout,
        )
        # A stage after the first takes the previous stage's return last.
        (decoder_inputs,) = stage_input_types(stage, (decoder_inputs,))
        self._bind_graph_inputs(decoder_inputs)
        graph = _DecoderGraph(
            decoder,
            lora_manager=lora_manager,
            taps=self.taps,
            stage=stage,
            ep_mesh=self._runtime.mesh,
            draft=None if draft is None else draft.module,
            derived_rows=derived_rows,
            broadcast_verify_range=broadcasts_verify_range(self.decoder_cls),
        )
        # Compile the decoder's own kernel packages into its graph.
        custom_extensions = getattr(decoder, "custom_extensions", ())
        if stage is not None:
            # A stage holds only its own layers.
            declared = dict(graph.parameters)
            state_dict = {
                name: value
                for name, value in state_dict.items()
                if name in declared
            }
        device_graph = getattr(
            decoder_cls, "supports_device_graph_synthesis", False
        ) and (self.pipeline_config.runtime.experimental_device_graph_synthesis)
        spec = GraphSpec(
            graph,
            graph_name(decoder_cls),
            (decoder_inputs,),
            weights=_cast_to_parameter_dtypes(graph, state_dict),
            custom_extensions=list(custom_extensions),
            is_device_graph=device_graph,
            signal_buffer_index=_signal_buffer_index(
                decoder_inputs, input_layout
            ),
        )
        spec = self._bucket_decode(spec)
        if stage is not None and not stage.is_last and stage.trace_only:
            raise_stage_traced(_returned_types(spec))
        specs: dict[str, GraphSpec] = {GraphRole.DECODER: spec}
        if constants is not None and constants.initializer is not None:
            specs[GraphRole.STATIC_INIT] = constants.initializer
            if entries := self.weight_naming.get(GraphRole.DECODER):
                self.weight_naming = {
                    **self.weight_naming,
                    GraphRole.STATIC_INIT: entries,
                }
        if vision_spec is not None:
            specs[GraphRole.VISION] = vision_spec
        return specs

    def prepare_initial_token_inputs(
        self,
        replica_batches: Sequence[Sequence[TextContext]],
        kv_cache_inputs: KVCacheInputs[Buffer, Buffer] | None = None,
        return_n_logits: int = 1,
    ) -> ModelInputs:
        """Prepares the batch through the batch processor.

        A decoder graph that declares image inputs takes them on every
        batch. Without a ``VISION`` module the pipeline's vision cache never
        sets them, so each batch gets empty ones here.
        """
        inputs = super().prepare_initial_token_inputs(
            replica_batches, kv_cache_inputs, return_n_logits
        )
        if self._unencoded_vision is not None:
            if self._empty_vision is None:
                self._empty_vision = _empty_vision_buffers(
                    self._unencoded_vision
                )
            inputs.vision_embeddings, inputs.vision_scatter_indices = (
                self._empty_vision
            )
        return inputs

    def execute(self, model_inputs: ModelInputs) -> ModelOutputs:
        """Runs the decoder on the prepared batch.

        The batch holds one buffer per device for a distributed input, such
        as the replicated image embeddings, which is how a captured device
        graph replays it too, so the decoder runs on the raw buffers.
        """
        assert isinstance(model_inputs, DecoderModelInputs)
        compiled = self.model
        assert isinstance(compiled, (CompiledCallable, _EagerCallable))
        raw_outputs = iter(compiled.execute_raw(*model_inputs.buffers))
        outputs = _role_outputs(
            tree.unflatten(
                compiled.out_tree,
                [
                    Tensor._from_shards(
                        tuple(
                            itertools.islice(
                                raw_outputs, layout.mesh.num_devices
                            )
                        ),
                        layout.mapping,
                    )
                    for layout in compiled.out_layouts
                ],
            )
        )
        if self._state_store is not None:
            self._state_store.update(
                model_inputs.request_ids,
                [state.driver_tensor for state in outputs.state or ()],
            )
        return self._to_model_outputs(outputs)


class BlockDiffusionPipelineModel(ModuleV3DecoderPipelineModel):
    """Serves a registered block-diffusion text-generation architecture.

    :func:`module_pipeline_model` subclasses it for a registration with a
    ``BLOCK_DIFFUSION`` module. The registered ``DECODER`` is the causal
    encoder the block-diffusion pipeline runs through :meth:`execute` to
    commit tokens into the KV cache; the registered ``BLOCK_DIFFUSION``
    module is one denoise step, compiled as a second text graph and driven
    through :meth:`execute_denoise_step`. The ``BLOCK_DIFFUSION`` role also
    selects the
    :class:`~max.pipelines.lib.pipeline_variants.block_diffusion_text_generation.BlockDiffusionTextGenerationPipeline`
    that drives it.
    """

    denoiser_cls: ClassVar[type[Module[..., Any]]]
    """The registered ``BLOCK_DIFFUSION`` module class."""

    max_canvas_batch: ClassVar[int | None] = None
    """How many canvases one denoise step takes, when the registered
    ``BLOCK_DIFFUSION`` module bounds it (see :func:`_max_canvas_batch`).
    ``None`` leaves the block-diffusion pipeline's own bound."""

    # The denoise loop computes no per-token logits. The capability check
    # compares against the base stub, so rebinding it reports none.
    compute_log_probabilities = PipelineModel.compute_log_probabilities

    @property
    def config(self) -> Any:
        """The finalized config, with the canvas geometry the pipeline reads.

        It is the config the graphs were built with, which
        :meth:`graph_specs` binds to the batch processor.
        """
        processor = self.batch_processor
        assert processor is not None and processor.config is not None, (
            f"{type(self).__qualname__} reads its config before the model is"
            " built"
        )
        return processor.config

    def graph_specs(self, model_config: Any) -> dict[str, GraphSpec]:
        """Adds the denoiser's graph to the registered decoder's.

        Raises:
            TypeError: If the denoiser doesn't have ``vocab_size``.
        """
        specs = super().graph_specs(model_config)
        denoiser_cls = type(self).denoiser_cls
        checkpoint = prepare_weights(self._checkpoint, model_config)
        state_dict = role_weights(
            self._prepare_state_dict(checkpoint, model_config),
            model_config,
            GraphRole.BLOCK_DIFFUSION,
        )
        module_default_dtype = self._module_default_dtype(
            state_dict, model_config
        )
        with F.lazy(), default_dtype(module_default_dtype):
            denoiser = construct_module(
                denoiser_cls, model_config, self._device_mesh()
            )
        vocab_size = getattr(denoiser, "vocab_size", None)
        if not isinstance(vocab_size, int):
            raise TypeError(
                f"the BLOCK_DIFFUSION module {denoiser_cls.__qualname__} "
                "needs vocab_size, the width of its self-conditioning logits"
            )
        graph = _DenoiserGraph(denoiser)
        specs[GraphRole.BLOCK_DIFFUSION] = GraphSpec(
            graph,
            graph_name(denoiser_cls),
            (
                _block_diffusion_input_types(
                    self.kv_params, self.device_refs[0], vocab_size
                ),
            ),
            weights=_cast_to_parameter_dtypes(graph, state_dict),
        )
        return specs

    def block_diffusion_metadata(self) -> Any:
        """Returns the canvas geometry and denoise schedule of the export.

        The geometry comes from the finalized config the graphs were built
        with; the schedule from the pipeline's own generation config —
        loaded once at construction, the same object MAX Serve's sampling
        resolution reads — with the HF defaults the block-diffusion
        pipeline applies. ``max export`` records them beside the
        ``block_diffusion`` graph, so a serving engine runs the same
        denoise loop the Python pipeline does.
        """
        # TODO(MXSERV-917): sync this section's fields with that ticket's
        # denoise-schedule contract once it merges.
        from max.pipelines.lib.pipeline_variants.block_diffusion_text_generation import (
            _DEFAULT_GENERATION_PARAMS,
        )

        config = self.config
        params: dict[str, Any] = dict(_DEFAULT_GENERATION_PARAMS)
        # The pipeline's generation config keeps the checkpoint's unknown
        # keys as attributes, so the diffusion schedule rides it without a
        # second load.
        gc = self.pipeline_config.model.generation_config
        for key in params:
            value = getattr(gc, key, None)
            if value is not None:
                params[key] = value
        sampler_cfg = getattr(gc, "sampler_config", None)
        if isinstance(sampler_cfg, dict):
            params["entropy_bound"] = sampler_cfg.get(
                "entropy_bound", params["entropy_bound"]
            )
        return {
            "canvas_length": config.canvas_length,
            "top_k": config.top_k,
            # The Python pipeline caps a denoise step at
            # `_MAX_CANVAS_BATCH` (16) canvases whatever the module
            # declares; the contract records the same cap so the engine
            # plans the same sub-batches.
            "max_canvas_batch": min(
                _max_canvas_batch(type(self).denoiser_cls) or 16, 16
            ),
            **params,
        }

    def execute_denoise_step(
        self,
        canvas_tokens: Buffer,
        input_row_offsets: Buffer,
        sc_logits: Buffer,
        sc_enabled: Buffer,
        temperature: Buffer,
        kv_cache_inputs: KVCacheInputs[Buffer, Buffer],
    ) -> tuple[Buffer, Buffer, Buffer, Buffer, Buffer]:
        """Runs one denoise step over the canvas.

        Args:
            canvas_tokens: The canvas token ids, ``[total_seq_len]`` int64.
            input_row_offsets: Each canvas's start in ``canvas_tokens``.
            sc_logits: The previous step's processed logits, bf16
                ``[total_seq_len, vocab]``.
            sc_enabled: ``[1]`` float32; zero on the first step.
            temperature: ``[1]`` float32; the step's schedule temperature.
            kv_cache_inputs: The batch's paged KV cache inputs, as the KV
                manager's ``runtime_inputs`` returns them.

        Returns:
            The fields of
            :class:`~max.pipelines.lib.role_contracts.BlockDiffusionOutputs`,
            in its order.
        """
        compiled = self.compiled_modules[GraphRole.BLOCK_DIFFUSION]
        assert isinstance(compiled, CompiledCallable)
        inputs = _block_diffusion_graph_inputs(
            BlockDiffusionInputs[Buffer](
                tokens=canvas_tokens,
                input_row_offsets=input_row_offsets,
                sc_logits=sc_logits,
                sc_enabled=sc_enabled,
                temperature=temperature,
                kv=kv_cache_inputs,
            )
        )
        outputs = tree.unflatten(
            compiled.out_tree, compiled.execute_raw(*tree.leaves(inputs))
        )
        assert isinstance(outputs, BlockDiffusionOutputs)
        return (
            outputs.logits,
            outputs.argmax,
            outputs.top_k_probs,
            outputs.top_k_indices,
            outputs.entropy,
        )


def _empty_vision_buffers(
    vision: VisionInputs[TensorLayout] | VisionInputs[TensorType],
) -> tuple[list[Buffer], list[Buffer]]:
    """Returns zero-row image inputs, a buffer per device each type names."""

    def empty(leaf: TensorLayout | TensorType) -> list[Buffer]:
        local = leaf.local_types if isinstance(leaf, TensorLayout) else [leaf]
        return [
            Buffer.zeros(
                shape=[
                    int(dim) if isinstance(dim, StaticDim) else 0
                    for dim in local_type.shape
                ],
                dtype=local_type.dtype,
            ).to(local_type.device.to_device())
            for local_type in local
        ]

    return empty(vision.embeddings), empty(vision.scatter_indices)


def _vision_enabled(
    vision_cls: type[Module[..., Any]], model_config: object
) -> bool:
    """Returns whether a registered ``VISION`` module serves ``model_config``.

    It does unless its ``is_enabled`` turns it off.
    """
    enabled = getattr(vision_cls, "is_enabled", None)
    return enabled is None or bool(enabled(model_config))


class VisionGraph(
    Module[
        [Mapping[str, Mapping[str, Tensor]]],
        OrderedDict[str, VisionEmbeddings[Tensor]],
    ]
):
    """Calls a vision encoder with the fields of its named input tree.

    The graph takes the tree as its one argument and returns the embeddings
    in a ``vision_embeddings`` group, so an exported graph names both, as a
    graph-API encoder's does. It is name-transparent to the encoder, so the
    weight names are the encoder's own.
    """

    def __init__(
        self, encoder: Module[..., Tensor] | Module[..., tuple[Tensor, ...]]
    ) -> None:
        super().__init__()
        encoder.name_transparent = True
        self.model = encoder

    def forward(
        self, inputs: Mapping[str, Mapping[str, Tensor]]
    ) -> OrderedDict[str, VisionEmbeddings[Tensor]]:
        """Passes each field as the encoder's argument of that name.

        An encoder that copies its embeddings to each device returns them in
        device order, and the group holds each copy.
        """
        out = self.model(**group_fields(inputs))
        return vision_outputs((out,) if isinstance(out, Tensor) else out)


def _build_vision(
    vision_cls: type[Module[..., Any]], model_config: Any, device: Device
) -> Any:
    """Constructs a registered ``VISION`` module on ``device``."""
    # A registered module takes its config, which type[Module] can't say.
    constructor: Any = vision_cls
    with F.lazy():
        vision = constructor(model_config)
        vision.to(device)
    return vision


def _vision_spec(
    vision: Any,
    model_config: Any,
    checkpoint: Mapping[str, Any],
) -> GraphSpec:
    """Returns a registered ``VISION`` module's graph.

    An encoder whose ``input_types()`` is a named tree takes it through a
    :class:`VisionGraph`, which names the graph's outputs too.
    """
    input_types = vision.input_types()
    graph: Module[..., Any] = vision
    if isinstance(input_types, Mapping):
        graph = VisionGraph(vision)
        input_types = (input_types,)
    return GraphSpec(
        graph,
        graph_name(type(vision)),
        tuple(input_types),
        weights=_cast_to_parameter_dtypes(
            graph, role_weights(checkpoint, model_config, GraphRole.VISION)
        ),
    )


def _stage_layer_adapter(
    pipeline_model: type[ModuleV3DecoderPipelineModel],
    adapter: WeightsAdapter | None,
    stage: PipelineStage | None,
) -> WeightsAdapter | None:
    """Returns ``adapter`` with the rules that name a stage's layers from zero.

    For a decoder that sets ``stage_layer_prefix``, on a pipeline stage. Each
    weight of a layer the stage holds moves from its index in the whole
    decoder to its index in the stage, and the other stages' layers are
    dropped, so that two stages that hold the same kinds of layers build the
    same graph and compile it once. The rules follow the adapter's, so they
    see the names the decoder's role takes its weights under.

    Raises:
        ValueError: If the checkpoint doesn't load through weight rules.
    """
    decoder_cls = pipeline_model.decoder_cls
    layers = getattr(decoder_cls, "stage_layer_prefix", None)
    if layers is None or stage is None:
        return adapter
    if not isinstance(adapter, WeightTransform):
        raise ValueError(
            f"{decoder_cls.__qualname__} names a pipeline stage's layers from"
            " zero, which needs a checkpoint that loads through weight rules"
        )
    prefixes = getattr(pipeline_model.model_config_cls, "weight_prefixes", {})
    prefix = prefixes.get(GraphRole.DECODER, "") + layers
    # Through a name no checkpoint uses, so that a layer renamed to its index
    # in the stage cannot meet the checkpoint's own layer of that index.
    staged = "pipeline_stage_layers."
    rules: list[WeightRenaming | Ignore] = [
        WeightRenaming(f"^{re.escape(prefix)}{layer}\\.", f"{staged}{index}.")
        for index, layer in enumerate(stage.layers)
    ]
    rules.append(
        Ignore(
            f"^{re.escape(prefix)}\\d+\\.", "a layer of another pipeline stage"
        )
    )
    rules.append(WeightRenaming(f"^{re.escape(staged)}", prefix))
    return WeightTransform([*adapter.rules, *rules])


def _registered_weight_naming(
    pipeline_model: type[ModuleV3DecoderPipelineModel],
    adapter: WeightsAdapter | None,
) -> dict[str, tuple[WeightEntry, ...]]:
    """Returns the entry that names each registered module's weights, by role.

    A config that keeps the checkpoint's keys or prepares the weights names
    them itself, in its :meth:`~DeploymentConfig.weight_entries`. Otherwise
    the checkpoint loads through the rules into the modules' names, or is
    named by none. A module that takes its weights from under a prefix gets
    them with the prefix stripped.
    """
    config_cls = pipeline_model.model_config_cls
    if (
        isinstance(config_cls, type)
        and issubclass(config_cls, DeploymentConfig)
        and (
            config_cls.preserve_checkpoint_keys
            or config_cls.prepare_weights
            is not DeploymentConfig.prepare_weights
        )
    ):
        return {
            role: tuple(entries)
            for role, entries in config_cls.weight_entries().items()
        }
    if not isinstance(adapter, WeightTransform):
        return {}
    roles = [GraphRole.DECODER]
    if pipeline_model.vision_cls is not None:
        roles.append(GraphRole.VISION)
    if issubclass(pipeline_model, BlockDiffusionPipelineModel):
        # The denoiser reads the same text weights as the encoder: one
        # checkpoint, two graphs over it.
        roles.append(GraphRole.BLOCK_DIFFUSION)
    prefixes = getattr(config_cls, "weight_prefixes", {})
    naming: dict[str, tuple[WeightEntry, ...]] = {}
    for role in roles:
        rules = list(adapter.rules)
        if prefix := prefixes.get(role):
            rules.append(WeightRenaming(f"^{re.escape(prefix)}", ""))
        naming[role] = (
            WeightEntry(CheckpointRole.TARGET, WeightTransform(rules)),
        )
    return naming


@dataclass
class RegisteredDecoderBuilder:
    """Constructs a registered ``DECODER`` for a caller that composes modules.

    A speculative pairing builds its target this way and compiles it beside
    its draft as one module, so the decoder holds no weights: it compiles
    with those :meth:`checkpoint_weights` returns. The caller passes the
    decoder its image embeddings, which the registration's ``VISION``
    module, built by :meth:`build_vision`, encodes.
    """

    pipeline_model: type[ModuleV3DecoderPipelineModel]
    """The pipeline model that serves the registration alone."""
    _weights: dict[str, Any] = field(default_factory=dict, init=False)

    def build_module(
        self, context: ModelLoadContext
    ) -> tuple[Module[..., Any], Any]:
        """Constructs the decoder from the checkpoint ``context`` names.

        The config is finalized and completed with the deployment as serving
        completes it, on the caller's KV params, and expert parallelism
        starts through ``context``, which the caller may share with other
        modules.

        Raises:
            NotImplementedError: If the decoder keeps per-request state,
                which a composed module doesn't pass it.
            ValueError: If the deployment asks for expert or data
                parallelism the decoder doesn't support.
        """
        decoder_cls = self.pipeline_model.decoder_cls
        state_requires_host = hasattr(
            decoder_cls, "state_store"
        ) and not getattr(decoder_cls, "composes_request_state", False)
        if state_requires_host:
            raise NotImplementedError(
                f"{decoder_cls.__qualname__} keeps per-request state, which "
                "a composed module doesn't pass it"
            )
        assert context.kv_params is not None
        pipeline_config = context.pipeline_config
        config_cls: Any = self.pipeline_model.model_config_cls
        state_dict = self._state_dict(context)
        config: Any = finalize_config(
            dataclasses.replace(
                config_cls.initialize(
                    pipeline_config, max_seq_len=context.max_seq_len
                ),
                kv_params=context.kv_params,
            ),
            context.huggingface_config,
            state_dict,
            ModelOutputConfig(
                logit_row_kind=context.logit_row_kind,
                taps=context.taps,
                target_layer_ids=context.target_layer_ids or None,
            ),
        )
        if isinstance(config, DeploymentConfig):
            config = config.apply_model_load_context(context)
        _check_data_parallel(
            decoder_cls,
            pipeline_config.model.data_parallel_degree,
            len(context.kv_params.devices),
        )
        config, runtime = apply_deployment(config, context)
        with F.lazy(), default_dtype(config.dtype):
            module = construct_module(decoder_cls, config, runtime.mesh)
        self._weights = _cast_to_parameter_dtypes(
            module,
            role_weights(
                prepare_weights(state_dict, config), config, GraphRole.DECODER
            ),
        )
        return module, config

    def build_vision(
        self, context: ModelLoadContext, config: object, device: Device
    ) -> GraphSpec | None:
        """Constructs the registration's ``VISION`` module on ``device``.

        It is built as serving builds it, from ``config``, the one
        :meth:`build_module` returned, and the checkpoint ``context`` names.

        Returns:
            The ``VISION`` graph, or ``None`` when the registration has no
            ``VISION`` module or its ``is_enabled`` turns it off.
        """
        vision_cls = self.pipeline_model.vision_cls
        if vision_cls is None or not _vision_enabled(vision_cls, config):
            return None
        checkpoint = prepare_weights(self._state_dict(context), config)
        return _vision_spec(
            _build_vision(vision_cls, config, device), config, checkpoint
        )

    def checkpoint_weights(
        self, context: ModelLoadContext, config: object
    ) -> dict[str, Any]:
        """Returns the weights the built decoder compiles with.

        They are the checkpoint's ``DECODER`` weights, named as the module
        names them.
        """
        del context, config
        weights, self._weights = self._weights, {}
        return weights

    def weight_entries(
        self, context: ModelLoadContext, config: object
    ) -> list[WeightEntry]:
        """Returns the entry that names the built decoder's weights.

        Empty when the checkpoint doesn't load through rules into the
        decoder's names; the decoder then compiles with
        :meth:`checkpoint_weights`.
        """
        del config
        naming = _registered_weight_naming(self.pipeline_model, context.adapter)
        return list(naming.get(GraphRole.DECODER, ()))

    def vision_weight_entries(
        self, context: ModelLoadContext
    ) -> list[WeightEntry]:
        """Returns the entry that names the ``VISION`` module's weights.

        Empty when the registration has no ``VISION`` module, or the
        checkpoint doesn't load through rules into its names.
        """
        naming = _registered_weight_naming(self.pipeline_model, context.adapter)
        return list(naming.get(GraphRole.VISION, ()))

    def _state_dict(self, context: ModelLoadContext) -> dict[str, Any]:
        """Returns the checkpoint ``context`` names, as serving loads it."""
        if getattr(
            self.pipeline_model.model_config_cls,
            "preserve_checkpoint_keys",
            False,
        ):
            return {
                name: weight.data() for name, weight in context.weights.items()
            }
        return parse_state_dict_from_weights(
            context.pipeline_config, context.weights, context.adapter
        )


def bind_decoder_scratch(
    decoder_cls: type[Any],
    model_config: Any,
    batch_processor: object,
    *,
    max_batch_size: int,
    devices: Sequence[Device],
) -> DecoderScratch | None:
    """Allocates a registered decoder's workspace and gives it to the batcher.

    Args:
        decoder_cls: The registered ``DECODER`` class.
        model_config: The finalized config the decoder is built from.
        batch_processor: The pipeline model's batch processor.
        max_batch_size: The most requests a step holds.
        devices: The devices the decoder runs on.

    Returns:
        The workspace, or ``None`` when the decoder declares none.

    Raises:
        TypeError: If the decoder declares workspace and the batch processor
            isn't a :class:`DecoderBatchProcessor`, which passes it.
    """
    scratch = build_decoder_scratch(
        decoder_cls,
        model_config,
        max_batch_size=max_batch_size,
        devices=devices,
    )
    if scratch is None:
        return None
    if not isinstance(batch_processor, DecoderBatchProcessor):
        raise TypeError(
            f"{decoder_cls.__qualname__} declares workspace, which only a "
            f"DecoderBatchProcessor passes, not "
            f"{type(batch_processor).__qualname__}"
        )
    batch_processor.scratch = scratch
    return scratch


def bind_state_store(
    decoder_cls: type[Any],
    model_config: Any,
    batch_processor: object,
    *,
    max_batch_size: int,
    devices: Sequence[Device],
) -> RequestStateStore | None:
    """Builds a registered decoder's state store and gives it to the batcher.

    Args:
        decoder_cls: The registered ``DECODER`` class.
        model_config: The finalized config the decoder is built from.
        batch_processor: The pipeline model's batch processor.
        max_batch_size: The most requests a step holds.
        devices: The devices the decoder runs on.

    Returns:
        The store, or ``None`` when the decoder declares no state.

    Raises:
        TypeError: If the decoder declares state and the batch processor
            isn't a :class:`DecoderBatchProcessor`, which feeds it.
    """
    store = build_state_store(
        decoder_cls,
        model_config,
        max_batch_size=max_batch_size,
        devices=devices,
    )
    if store is None:
        return None
    if not isinstance(batch_processor, DecoderBatchProcessor):
        raise TypeError(
            f"{decoder_cls.__qualname__} declares per-request state, which "
            f"only a DecoderBatchProcessor feeds, not "
            f"{type(batch_processor).__qualname__}"
        )
    batch_processor.state_store = store
    return store


_PIPELINE_MODELS: dict[
    tuple[
        type[ArchConfig], tuple[tuple[str, type[Module[..., Any]]], ...], Any
    ],
    type[ModuleV3DecoderPipelineModel],
] = {}


def _check_vision_registration(
    decoder_cls: type[Module[..., Any]],
    vision_cls: type[Module[..., Any]] | None,
    batching: type[Any] | None,
) -> None:
    """Checks that a registration's image path is complete, or absent.

    Raises:
        TypeError: If a ``VISION`` module lacks ``input_types()``, sets a
            ``vision_metadata``, ``vision_preprocess_spec`` or
            ``vision_preprocess_video_spec`` that isn't a classmethod or a
            staticmethod, its decoder doesn't consume image embeddings, or its
            batch processor doesn't implement :class:`VisionBatchProcessor`;
            or if the decoder consumes image embeddings with no ``VISION``
            module.
    """
    if vision_cls is None:
        if consumes_vision(decoder_cls):
            raise TypeError(
                f"{decoder_cls.__qualname__} consumes image embeddings, so "
                "its registration needs a VISION module"
            )
        return
    if not callable(getattr(vision_cls, "input_types", None)):
        raise TypeError(
            f"the VISION module {vision_cls.__qualname__} needs input_types()"
        )
    # The pipeline model calls each hook on the class, with no instance, so
    # an instance method would fail only at export.
    for hook in (
        "vision_metadata",
        "vision_preprocess_spec",
        "vision_preprocess_video_spec",
    ):
        declared = inspect.getattr_static(vision_cls, hook, None)
        if declared is not None and not isinstance(
            declared, (classmethod, staticmethod)
        ):
            raise TypeError(
                f"the VISION module {vision_cls.__qualname__}'s {hook} must"
                " be a classmethod or a staticmethod"
            )
    if not consumes_vision(decoder_cls):
        raise TypeError(
            f"{decoder_cls.__qualname__} doesn't consume image embeddings, "
            "so it can't register beside a VISION module"
        )
    if batching is None or not issubclass(batching, VisionBatchProcessor):
        raise TypeError(
            "a registration with a VISION module needs a batch processor "
            "that implements VisionBatchProcessor"
        )


def _check_block_diffusion_registration(
    denoiser_cls: type[Module[..., Any]] | None,
) -> None:
    """Checks a registration's denoiser bounds its canvases sensibly.

    Raises:
        ValueError: If the ``BLOCK_DIFFUSION`` module sets a
            ``max_canvas_batch`` below one.
    """
    if denoiser_cls is None:
        return
    cap = _max_canvas_batch(denoiser_cls)
    if cap is not None and cap < 1:
        raise ValueError(
            f"the BLOCK_DIFFUSION module {denoiser_cls.__qualname__} sets "
            f"max_canvas_batch={cap}; it must be at least 1"
        )


def module_pipeline_model(
    config: type[ArchConfig],
    modules: tuple[tuple[str, type[Module[..., Any]]], ...],
    batching: type[Any] | None,
) -> type[ModuleV3DecoderPipelineModel]:
    """Returns the pipeline model that serves a module registration.

    One registration always returns the same class.

    Args:
        config: The registered config class.
        modules: The registered module class of each role, as items.
        batching: The registered batch processor, or ``None`` for
            :class:`DecoderBatchProcessor`.

    Raises:
        ValueError: If the registration names a framework-owned role, has no
            ``DECODER``.
        NotImplementedError: If it registers a role other than ``DECODER``,
            ``VISION`` and ``BLOCK_DIFFUSION``.
        TypeError: If a registered class isn't a :class:`~max.nn.Module`,
            or the registration's ``VISION`` module, decoder and batch
            processor don't fit together.
    """
    registration = (config, modules, batching)
    if (cached := _PIPELINE_MODELS.get(registration)) is not None:
        return cached
    by_role = dict(modules)
    for role, module_cls in by_role.items():
        if role in _FRAMEWORK_ROLES:
            raise ValueError(f"the framework builds the {role} role")
        if not isinstance(module_cls, type) or not issubclass(
            module_cls, Module
        ):
            raise TypeError(f"the {role} module must be a max.nn.Module class")
    if GraphRole.DECODER not in by_role:
        raise ValueError("a module registration needs a DECODER module")
    if unsupported := sorted(set(by_role) - _SERVED_ROLES):
        raise NotImplementedError(
            f"registered modules can't fill {unsupported} yet"
        )
    decoder_cls = by_role[GraphRole.DECODER]
    _check_vision_registration(
        decoder_cls, by_role.get(GraphRole.VISION), batching
    )
    _check_block_diffusion_registration(by_role.get(GraphRole.BLOCK_DIFFUSION))
    name = f"{decoder_cls.__name__}PipelineModel"
    denoiser_cls = by_role.get(GraphRole.BLOCK_DIFFUSION)
    bases: tuple[type, ...] = (ModuleV3DecoderPipelineModel,)
    denoiser_attrs: dict[str, object] = {}
    if denoiser_cls is not None:
        bases = (BlockDiffusionPipelineModel,)
        denoiser_attrs = {
            "denoiser_cls": denoiser_cls,
            "max_canvas_batch": _max_canvas_batch(denoiser_cls),
        }
    # Only a decoder with state gets the release hooks, which serving
    # detects by their presence.
    if hasattr(decoder_cls, "state_store"):
        bases = (RequestStateMixin, *bases)
    # Exporters build the stages of a pipelined model only.
    if supports_pipeline_stages(decoder_cls):
        bases = (*bases, PipelinedModel)
    model = _ModulePipelineModelMeta(
        name,
        bases,
        {
            "__module__": __name__,
            "__qualname__": name,
            "_registration": registration,
            "decoder_cls": decoder_cls,
            "vision_cls": by_role.get(GraphRole.VISION),
            **denoiser_attrs,
            "model_config_cls": config,
            "batch_processor_cls": batching or DecoderBatchProcessor,
            "lora_modulev3": bool(lora_targets(decoder_cls)),
            "lora_targets": lora_targets(decoder_cls),
            "checkpoints_recurrent_state": bool(
                getattr(decoder_cls, "checkpoints_recurrent_state", False)
            ),
        },
    )
    assert issubclass(model, ModuleV3DecoderPipelineModel)
    _PIPELINE_MODELS[registration] = model
    return model
