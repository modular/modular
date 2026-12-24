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
"""Tests for exporting a pipeline's graphs to a pipeline artifact."""

from __future__ import annotations

import itertools
import json
import math
import multiprocessing
import os
import signal
import struct
import subprocess
import sys
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, Literal, cast
from unittest.mock import MagicMock, Mock, NonCallableMock, PropertyMock, patch

import huggingface_hub
import pytest
from click.testing import CliRunner
from max import tree
from max._artifact import ArtifactError, HuggingFaceRef, overlap_helpers
from max._artifact import export as export_module
from max._artifact.batch_processor import BatchProcessorDims
from max._artifact.engine_config import (
    CapturedHostInput,
    EngineCaptureConfig,
    EngineConfig,
    EngineParallelConfig,
    EnginePrefillContextParallel,
    EngineSamplingConfig,
    EngineSpeculativeConfig,
    EngineStepLimits,
    EngineWatermarkConfig,
    SpecGraphFacts,
)
from max._artifact.export import (
    SupportsCompiledModules,
    _check_batch_context_window,
    _check_hisparse_offload,
    _check_label_scoring,
    _compiling_stages_alongside,
    _prefill_context_parallel,
    _takes_mrope_positions,
    _verify_facts,
    _warn_unhonored_context_parallel,
    batch_processor_dims,
    captured_host_inputs,
    checkpoint_tokenizer,
    engine_step_limits,
    exchanges_experts,
    model_artifact,
    pipeline_engine_config,
    pipeline_kv_cache,
    pipeline_modules,
    pipeline_overlap_helpers,
    pipeline_sampling_defaults,
    pipeline_weight_census,
    serves_prefix_caching,
    ships_overlap_helpers,
    verify_step_prefill_budget,
    vision_preprocess_modules,
)
from max._artifact.kv_cache import (
    CacheDispatch,
    CheckpointNone,
    ContextParallel,
    KVCacheLayout,
    KVCacheQuantization,
    KVPoolLeaf,
    MHAKVCache,
    MLAKVCache,
    MSAIndexKVCache,
    MSAKVCache,
    RecurrentStateCache,
    StateRegion,
)
from max._artifact.model_artifact import ModelArtifact
from max._artifact.overlap_helpers import (
    HelperRole,
    spec_realize_mixed_inplace_graph_name,
)
from max._artifact.pipeline_modules import PipelineModules
from max._artifact.sampling_defaults import SamplingDefaults
from max._artifact.serialization import deserialize, serialize
from max._artifact.tokenizer import Tokenizer
from max._artifact.vision import (
    AspectRatioPreserving,
    ModalityLayout,
    PromptText,
    Span,
    VisionMetadata,
)
from max._artifact.weight_census import TensorRecord
from max._entrypoints.pipelines import cli_export
from max.driver import CPU, Buffer, Device, DeviceSpec
from max.dtype import DType
from max.engine import InferenceSession, MefStore, Model
from max.graph import BufferType, DeviceRef, Graph, TensorType, TensorValue
from max.nn import Module as ModuleV3
from max.nn._graph_ops.state_space import kimi_delta
from max.nn.kv_cache import (
    KVCacheContextParallel,
    KVCacheQuantizationConfig,
    MHAKVCacheParams,
    MLAKVCacheParams,
    MSAIndexKVCacheParams,
    MSAKVCacheParams,
    MultiKVCacheParams,
    RecurrentStateParams,
    RecurrentStateRegion,
)
from max.nn.legacy import Module
from max.nn.legacy.graph_groups import Logits, MRoPEPositions, RaggedBatch
from max.nn.legacy.transformer import DecoderOutputs
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines import lib as pipelines_lib
from max.pipelines.architectures.gemma4_modulev3.arch import (
    gemma4_modulev3_arch,
)
from max.pipelines.architectures.llama3.arch import llama_arch
from max.pipelines.context import SamplingParamsGenerationConfigDefaults
from max.pipelines.lib import (
    GraphRole,
    GraphSpec,
    KVCacheConfig,
    MAXModelConfig,
    MemoryPlan,
    ModelInputs,
    ModelOutputs,
    ModuleV3Outputs,
    PipelineArgs,
    PipelineConfig,
    PipelineModelWithKVCache,
    PipelineRuntimeConfig,
    SupportedArchitecture,
    compile_and_init_graphs,
)
from max.pipelines.lib.arch_lookup import checkpoint_format_spec
from max.pipelines.lib.graph_specs import compile_roles_separately
from max.pipelines.lib.interfaces import BatchProcessorRuntime, PipelineModel
from max.pipelines.lib.model_manifest import ModelManifest
from max.pipelines.lib.module_registration import (
    DecoderBatchProcessor,
    _grouped_outputs,
    decoder_input_types,
)
from max.pipelines.lib.output_tail import TailOutputs
from max.pipelines.lib.pipeline_stage import PipelineStage
from max.pipelines.lib.pipeline_variants import (
    spec_decode_pipeline_model as spec_decode_module,
)
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    SpecDecodePipelineModel,
    _BatchProcessor,
    _DriverCall,
    _Inputs,
    _Modules,
    _SpecDecodeModuleV3PipelineModel,
)
from max.pipelines.lib.pipeline_variants.text_generation import (
    TextGenerationPipelineInterface,
    scores_labels,
)
from max.pipelines.lib.registration_graph_api import _graph_outputs
from max.pipelines.lib.registration_runtime import DeploymentConfig
from max.pipelines.lib.shape_dispatch import StepLimits
from max.pipelines.lib.weight_transform import (
    CheckpointRole,
    WeightEntry,
    WeightNaming,
    WeightRenaming,
    WeightTransform,
)
from max.pipelines.modeling.types import PipelineTask
from max.pipelines.sampling import SamplingConfig
from max.pipelines.speculative import SpeculativeConfig, spec_adapters
from max.pipelines.speculative.config import VerifyWidthRange
from max.pipelines.speculative.spec_input_types import SpecDecodeInputTypeSpec
from max.tensor import Tensor
from max.tensor.compilation import CompiledCallable
from max.tensor.compile_pool import _CompileTarget
from max.tensor.sharding.types import as_layout
from typing_extensions import TypedDict, Unpack

X = TensorType(DType.float32, ["batch", 4], device=DeviceRef.CPU())


class _SpecConfigFields(TypedDict, total=False):
    """The SpeculativeConfig keys the tests' model_construct splats name."""

    speculative_method: Literal["mtp", "dflash2"]
    num_speculative_tokens: int | str
    per_row_verify: bool
    adaptive_speculative_min_batch_size: int
    num_speculative_tokens_per_batch_size: list[VerifyWidthRange] | None
    num_speculative_tokens_mixed_batch: int | None
    draft_proposal: Literal["sampled"]


class _LadderExpect(TypedDict):
    """The ladder keys the export records for the recipe's fields."""

    k: int
    widths: tuple[int, ...]
    min_batch_size: int | None
    per_row: bool


class _Scale(Module):
    def __init__(self, factor: int) -> None:
        super().__init__()
        self.factor = factor

    def __call__(self, x: TensorValue) -> DecoderOutputs:
        return DecoderOutputs(logits=Logits(next_token_logits=x * self.factor))


_factors = itertools.count(2)


def _specs(groups: Mapping[GraphRole, str | None]) -> dict[str, GraphSpec]:
    # Distinct factors keep the compile cache from handing one graph's
    # artifact to an identical graph of another name.
    return {
        role: GraphSpec(
            _Scale(next(_factors)),
            f"{role.value}_graph",
            [X],
            weights={},
            group=group,
        )
        for role, group in groups.items()
    }


def _compile(
    specs: Mapping[str, GraphSpec],
) -> dict[str, CompiledCallable[..., Any]]:
    return compile_and_init_graphs(InferenceSession(devices=[CPU()]), specs)


_TAP = TapSpec(layers=(31,), final_norm=True)


@dataclass
class _Pipeline:
    compiled_modules: Mapping[str, CompiledCallable[..., Any]]


def test_each_role_becomes_one_mef(tmp_path: Path) -> None:
    pipeline = _Pipeline(
        _compile(_specs({GraphRole.DECODER: None, GraphRole.SAMPLER: None}))
    )
    graphs = pipeline_modules(pipeline, "Fake")
    assert set(graphs.roles) == {"decoder", "sampler"}

    dest = serialize(ModelArtifact(model=graphs), tmp_path / "a")
    section = json.loads((dest / "artifact.json").read_text())["model"]
    assert set(section) == {"decoder", "sampler"}
    decoder = section["decoder"]
    assert decoder["mef"] == {"$file": "decoder/model.mef"}
    assert decoder["in_layouts"] == [
        {
            "buffer": False,
            "dtype": "float32",
            "shape": ["batch", 4],
            "mesh": {
                "devices": [{"type": "cpu", "id": 0}],
                "shape": [1],
                "axis_names": ["_"],
            },
            "placements": [{"type": "replicated"}],
        }
    ]
    assert sorted(str(p.relative_to(dest)) for p in dest.glob("*/*.mef")) == [
        "decoder/model.mef",
        "sampler/model.mef",
    ]

    loaded = deserialize(dest).model
    assert loaded is not None
    for role, compiled in graphs.roles.items():
        assert loaded.roles[role].in_layouts == compiled.in_layouts
        assert loaded.roles[role].in_tree == compiled.in_tree
        assert loaded.roles[role].out_layouts == compiled.out_layouts
        assert loaded.roles[role].out_tree == compiled.out_tree
    with pytest.raises(RuntimeError, match="not initialized"):
        _ = loaded.roles["decoder"].engine_model


def test_the_exported_tree_is_logits_and_one_leaf_per_tap() -> None:
    x = Tensor.from_dlpack(Buffer.zeros([2, 3], DType.float32))
    graph = Graph(
        "outputs",
        input_types=[TensorType(DType.float32, [2, 3], device=DeviceRef.CPU())],
    )
    value = graph.inputs[0].tensor
    expected = ("logits.logits", f"hidden_states.{_TAP.name}.0")
    # A ModuleV3 decoder's tail and a graph-API decoder's outputs export the
    # same tree, which is what the engine reads a tap by.
    tail = _grouped_outputs(TailOutputs(logits=x, hidden_states=(x,)), (_TAP,))
    assert tree.flatten(tail)[1].leaf_paths == expected
    graph_api = _graph_outputs(
        ModuleV3Outputs(next_token_logits=value, hidden_states=value), (_TAP,)
    )
    assert tree.flatten(graph_api)[1].leaf_paths == expected


def test_a_stage_graph_is_one_mef_per_stage(tmp_path: Path) -> None:
    compiled = _compile(
        _specs(
            {
                GraphRole.DECODER: None,
                GraphRole.SPEC_DECODER: None,
                GraphRole.SAMPLER: None,
            }
        )
    )
    graphs = PipelineModules(
        {GraphRole.SAMPLER.value: compiled[GraphRole.SAMPLER]},
        {
            GraphRole.DECODER.value: (compiled[GraphRole.DECODER], None),
            GraphRole.SPEC_DECODER.value: (
                None,
                compiled[GraphRole.SPEC_DECODER],
            ),
        },
    )
    dest = serialize(ModelArtifact(model=graphs), tmp_path / "a")
    section = json.loads((dest / "artifact.json").read_text())["model"]
    assert section["decoder"][1] is None
    assert sorted(str(p.relative_to(dest)) for p in dest.rglob("*.mef")) == [
        "decoder/stage-0/model.mef",
        "sampler/model.mef",
        "spec_decoder/stage-1/model.mef",
    ]
    loaded = deserialize(dest).model
    assert loaded is not None
    assert loaded.roles.keys() == {"sampler"}
    assert [graph is None for graph in loaded.stage_graphs["decoder"]] == [
        False,
        True,
    ]


def test_stages_holding_one_program_share_its_mef(tmp_path: Path) -> None:
    # A caching store hands every graph that compiles to one program the
    # same compiled artifact, as it does across an export's stages.
    specs = _specs({GraphRole.DECODER: None})
    previous = InferenceSession.default_mef_store
    InferenceSession.default_mef_store = MefStore.for_cache(tmp_path / "cache")
    try:
        shared = [_compile(specs)[GraphRole.DECODER] for _ in range(2)]
    finally:
        InferenceSession.default_mef_store = previous
    own = _compile(_specs({GraphRole.DECODER: None}))[GraphRole.DECODER]
    graphs = PipelineModules({}, {GraphRole.DECODER.value: (own, *shared)})

    dest = serialize(ModelArtifact(model=graphs), tmp_path / "a")
    section = json.loads((dest / "artifact.json").read_text())["model"]
    assert [stage["mef"]["$file"] for stage in section["decoder"]] == [
        "decoder/stage-0/model.mef",
        "decoder/stage-1/model.mef",
        "decoder/stage-1/model.mef",
    ]
    assert sorted(str(p.relative_to(dest)) for p in dest.rglob("*.mef")) == [
        "decoder/stage-0/model.mef",
        "decoder/stage-1/model.mef",
    ]
    loaded = deserialize(dest).model
    assert loaded is not None
    assert [graph is None for graph in loaded.stage_graphs["decoder"]] == [
        False,
        False,
        False,
    ]


def test_export_compiles_a_group_as_one_mef_per_role(tmp_path: Path) -> None:
    specs = _specs({GraphRole.DECODER: "model", GraphRole.VISION: "model"})
    with compile_roles_separately():
        graphs = _compile(specs)
    assert graphs[GraphRole.DECODER]._artifact is not (
        graphs[GraphRole.VISION]._artifact
    )
    dest = serialize(
        ModelArtifact(model=pipeline_modules(_Pipeline(graphs), "Fake")),
        tmp_path / "a",
    )
    assert sorted(str(p.relative_to(dest)) for p in dest.glob("*/*.mef")) == [
        "decoder/model.mef",
        "vision/model.mef",
    ]


class _LoadsItsOwnGraphs(PipelineModelWithKVCache[Any, Any, Any]):
    """A model that compiles its graphs itself, as several ModuleV3 and
    unified spec-decode models do, and so registers none by role."""

    def load_graphs(self, session: InferenceSession) -> dict[str, Model]:
        graph = _Scale(next(_factors)).trace(X, name="own")
        return {GraphRole.DECODER: session.load(graph)}

    def execute(self, model_inputs: ModelInputs) -> ModelOutputs:
        raise NotImplementedError


def test_only_an_accelerator_export_ships_the_overlap_helpers() -> None:
    accelerator = Mock(spec=Device)
    accelerator.is_host = False
    assert not ships_overlap_helpers([CPU()], None)
    assert ships_overlap_helpers([accelerator], None)
    assert ships_overlap_helpers([CPU(), accelerator], None)


def test_an_export_with_step_limits_ships_no_overlap_helpers() -> None:
    accelerator = Mock(spec=Device)
    accelerator.is_host = False
    limits = StepLimits(one_row_tokens=128, rows_by_row_tokens={1: 4})
    assert not ships_overlap_helpers([accelerator], limits)


def test_export_asks_about_overlap_helpers_with_the_models_step_limits() -> (
    None
):
    accelerator = Mock(spec=Device)
    accelerator.is_host = False
    limits = StepLimits(one_row_tokens=128, rows_by_row_tokens={1: 4})
    pipeline = NonCallableMock(spec=TextGenerationPipelineInterface)
    pipeline.compiled_modules = {}
    pipeline._pipeline_model = _fake(devices=[accelerator], step_limits=limits)
    asked: list[StepLimits | None] = []

    class _Asked(Exception):
        pass

    def ships(
        devices: Sequence[Device], step_limits: StepLimits | None
    ) -> bool:
        asked.append(step_limits)
        raise _Asked

    registry = export_module.PIPELINE_REGISTRY
    with (
        patch.object(
            ModelManifest,
            "main_architecture_name",
            new_callable=PropertyMock,
            return_value="LlamaForCausalLM",
        ),
        patch.object(registry, "retrieve_pipeline_task"),
        patch.object(registry, "architecture_for_config"),
        patch.object(registry, "retrieve_architecture", return_value=None),
        patch.object(
            registry,
            "retrieve_factory",
            return_value=_fake(factory=lambda: pipeline, memory_plan=None),
        ),
        patch.object(export_module, "_check_batch_context_window"),
        patch.object(
            export_module, "pipeline_modules", return_value=_fake(roles={})
        ),
        patch.object(export_module, "ships_overlap_helpers", ships),
        pytest.raises(_Asked),
    ):
        export_module._build(
            _pipeline_config(sampling=SamplingConfig.model_construct())
        )
    assert asked == [limits]


def _export_helpers(
    per_row_verify: bool | None,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[dict[str, CompiledCallable[..., object]], list[str]]:
    """Compiles the overlap helpers an export of the pipeline ships.

    Builds the helpers of a speculative pipeline whose config asks for
    ``per_row_verify`` when it is not ``None``, and whose spec decoder
    returns int32 next drafts over two attention caches on two devices.

    Returns:
        The compiled helpers, keyed by role, and the name of each graph
        they hold.
    """
    fields: _SpecConfigFields = {
        "speculative_method": "mtp",
        "num_speculative_tokens": 3,
    }
    if per_row_verify is not None:
        fields["per_row_verify"] = per_row_verify
    config = _pipeline_config(
        sampling=SamplingConfig.model_construct(),
        speculative=SpeculativeConfig(**fields),
    )
    return _export_helpers_for(config, monkeypatch)


def _export_helpers_for(
    config: PipelineConfig,
    monkeypatch: pytest.MonkeyPatch,
    out_dtypes: tuple[DType, ...] = (DType.int64, DType.int32, DType.int32),
) -> tuple[dict[str, CompiledCallable[..., object]], list[str]]:
    """Compiles the overlap helpers an export of ``config`` ships.

    The spec decoder returns ``out_dtypes`` (by default int64 accepted
    counts, int32 next tokens and int32 next drafts) over two attention
    caches on two devices.

    Returns:
        The compiled helpers, keyed by role, and the name of each graph
        they hold.
    """
    signature: tuple[list[object], tree.TreeDef] = ([], tree.flatten({})[1])
    # The fake stands in for a compiled callable the helpers only introspect.
    spec_decoder: CompiledCallable[..., object] = _fake(
        out_layouts=[_fake(dtype=dtype) for dtype in out_dtypes],
        graph_signature=lambda: signature,
    )
    kv_params = MagicMock(spec=MultiKVCacheParams)
    kv_params.children = {
        "mha": MagicMock(spec=MHAKVCacheParams),
        "mla": MagicMock(spec=MLAKVCacheParams),
    }
    names: list[str] = []

    class FakeSession:
        def __init__(self, devices: list[CPU]) -> None:
            pass

        def compile(self, graph: Graph) -> object:
            names.append(graph.name)
            return Mock(export_mef=lambda path: None)

    monkeypatch.setattr(overlap_helpers, "InferenceSession", FakeSession)
    helpers = pipeline_overlap_helpers(
        config,
        _fake(devices=[CPU(), CPU()]),
        PipelineModules({GraphRole.SPEC_DECODER.value: spec_decoder}),
        kv_params,
    )
    return helpers, names


def test_a_per_row_export_ships_the_scores_feed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A per-row verify export ships the ``_scores`` build of its one feed,
    two inputs more than today's build, so a build without them fails at
    startup rather than in the feed."""
    scored, scored_names = _export_helpers(True, monkeypatch)
    plain, _ = _export_helpers(False, monkeypatch)
    role = HelperRole.OVERLAP_FEED.value
    assert scored_names == [
        spec_realize_mixed_inplace_graph_name(2, 2, draft_scores=True)
    ]
    assert len(scored[role].in_layouts) == len(plain[role].in_layouts) + 2


@pytest.mark.parametrize("per_row_verify", [None, False])
def test_a_non_per_row_export_keeps_today_s_feed(
    per_row_verify: bool | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An overlapped export without per-row verify ships today's build.

    An unconditional flip would ship the +2-input ``_scores`` build that
    the boot refuses by name, breaking every re-exported non-per-row
    overlapped artifact, so only a per-row export scores."""
    _, names = _export_helpers(per_row_verify, monkeypatch)
    assert names == [spec_realize_mixed_inplace_graph_name(2, 2)]


@pytest.mark.parametrize(
    ("out_dtypes", "name"),
    [
        ((DType.int64, DType.int64, DType.int32), "next_tokens as int64"),
        ((DType.int64, DType.int32, DType.int64), "next_draft_tokens as int64"),
        ((DType.int32, DType.int32, DType.int32), "num_accepted as int32"),
    ],
)
def test_a_spec_decoder_whose_outputs_the_feeds_cannot_read_is_refused(
    out_dtypes: tuple[DType, ...],
    name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The export refuses the feed sources the engine's boot would refuse."""
    config = _pipeline_config(
        sampling=SamplingConfig.model_construct(),
        speculative=SpeculativeConfig(
            speculative_method="mtp", num_speculative_tokens=3
        ),
    )
    with pytest.raises(ArtifactError, match=name):
        _export_helpers_for(config, monkeypatch, out_dtypes)


def test_a_sampled_export_ships_the_token_feed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pipeline with no speculative graph ships the token feed under the
    same role, on its first device."""
    signature: tuple[list[object], tree.TreeDef] = ([], tree.flatten({})[1])
    decoder: CompiledCallable[..., object] = _fake(
        out_layouts=[_fake(dtype=DType.float32)],
        graph_signature=lambda: signature,
    )
    kv_params = MagicMock(spec=MultiKVCacheParams)
    kv_params.children = {"mha": MagicMock(spec=MHAKVCacheParams)}
    names: list[str] = []

    class FakeSession:
        def __init__(self, devices: list[CPU]) -> None:
            pass

        def compile(self, graph: Graph) -> object:
            names.append(graph.name)
            return Mock(export_mef=lambda path: None)

    monkeypatch.setattr(overlap_helpers, "InferenceSession", FakeSession)
    helpers = pipeline_overlap_helpers(
        _pipeline_config(sampling=SamplingConfig.model_construct()),
        _fake(devices=[CPU(), CPU()]),
        PipelineModules({GraphRole.DECODER.value: decoder}),
        kv_params,
    )
    assert list(helpers) == [HelperRole.OVERLAP_FEED.value]
    assert names == ["realize_future_tokens_inplace"]


def test_only_a_graph_with_mrope_positions_takes_the_positions_feed() -> None:
    # The serving engine stages M-RoPE positions by this group's kind, so the
    # export ships the positions feed exactly when the signature holds it.
    tokens = TensorType(DType.int64, ["total_seq_len"], device=DeviceRef.CPU())
    positions = TensorType(
        DType.int64, [3, "total_seq_len"], device=DeviceRef.CPU()
    )

    def graph(inputs: object) -> CompiledCallable[..., Any]:
        signature: tuple[list[Any], tree.TreeDef] = (
            [],
            tree.flatten(inputs)[1],
        )
        return cast(
            CompiledCallable[..., Any], _fake(graph_signature=lambda: signature)
        )

    plain = OrderedDict(batch=RaggedBatch(tokens=tokens))
    assert not _takes_mrope_positions(graph(plain))
    # How a replay gets each host input is recorded for the group kinds the
    # graphs take, and only those.
    recorded = captured_host_inputs([graph(plain)])
    assert recorded["ragged_batch.return_n_logits"] == CapturedHostInput(
        "shape"
    )
    assert not any(
        name.startswith(("spec_decode.", "paged_kv.")) for name in recorded
    )
    nested = OrderedDict(
        batch=RaggedBatch(tokens=tokens),
        rope=OrderedDict(positions=MRoPEPositions(position_ids=positions)),
    )
    assert _takes_mrope_positions(graph(nested))


@pytest.mark.parametrize(
    ("takes_rows", "count_or_rows"),
    [(False, "return_n_logits"), (True, "logit_rows")],
)
def test_a_decoder_taking_decoder_inputs_records_its_host_batch_fields(
    takes_rows: bool, count_or_rows: str
) -> None:
    # A decoder registered by role (Llama's, for one) takes its batch fields
    # as direct leaves of its decoder_inputs root, which the serving engine
    # reads as ragged_batch fields. Each one it reads on the host needs a
    # replay mode, or the engine refuses device graph capture at boot.
    types = decoder_input_types(
        NonCallableMock(get_symbolic_inputs=lambda: (X,)),
        DeviceRef.CPU(),
        data_parallel_degree=2,
        logit_rows=takes_rows,
    )
    signature: tuple[list[Any], tree.TreeDef] = (
        [],
        tree.flatten(((types,), {}))[1],
    )
    decoder = cast(
        CompiledCallable[..., Any], _fake(graph_signature=lambda: signature)
    )
    assert (count_or_rows == "return_n_logits") == ("return_n_logits" in types)
    recorded = captured_host_inputs([decoder])
    for name in (
        count_or_rows,
        "host_input_row_offsets",
        "data_parallel_splits",
    ):
        assert name in types
        assert recorded[f"ragged_batch.{name}"] == CapturedHostInput("shape")


def test_a_model_that_loads_its_own_graphs_is_refused() -> None:
    model = _LoadsItsOwnGraphs.__new__(_LoadsItsOwnGraphs)
    model.load_graphs(InferenceSession(devices=[CPU()]))
    pipeline = _Pipeline(
        {
            **model.compiled_graphs,
            **_compile(_specs({GraphRole.SAMPLER: None})),
        }
    )
    with pytest.raises(
        ArtifactError, match="OwnGraphs registers no decoder graph by role"
    ):
        pipeline_modules(pipeline, "OwnGraphs")


def test_a_pipeline_without_compiled_modules_is_not_exportable() -> None:
    assert isinstance(_Pipeline({}), SupportsCompiledModules)
    assert not isinstance(object(), SupportsCompiledModules)


_VISION = VisionMetadata.from_layouts(
    image=ModalityLayout(
        patch_size=16,
        merge_size=3,
        strategy=AspectRatioPreserving(max_patches=2520),
        span=Span(image_token_id=1, begin_marker=2, end_marker=3),
    ),
    video=None,
    max_image_bytes=0,
    max_video_bytes=0,
    prompt=PromptText(),
)


def test_export_adds_the_vision_preprocess_roles(tmp_path: Path) -> None:
    """A pipeline with a vision graph exports the graphs its model returns
    for preprocessing images and video beside the roles it serves, and its
    vision metadata."""
    image, video = _specs(
        {
            GraphRole.VISION_PREPROCESS: None,
            GraphRole.VISION_PREPROCESS_VIDEO: None,
        }
    ).values()
    model = _fake(
        vision_preprocess_spec=lambda: image,
        vision_preprocess_video_spec=lambda: video,
        vision_metadata=lambda: _VISION,
    )
    graphs = pipeline_modules(
        _Pipeline(
            _compile(_specs({GraphRole.DECODER: None, GraphRole.VISION: None}))
        ),
        "Fake",
    )

    dest = serialize(model_artifact(graphs, model, None), tmp_path / "a")
    written = json.loads((dest / "artifact.json").read_text())
    assert set(written["model"]) == {
        "decoder",
        "vision",
        "vision_preprocess",
        "vision_preprocess_video",
    }
    for role in ("vision_preprocess", "vision_preprocess_video"):
        assert written["model"][role]["mef"] == {"$file": f"{role}/model.mef"}
    assert deserialize(dest).vision == _VISION

    text_only = pipeline_modules(
        _Pipeline(_compile(_specs({GraphRole.DECODER: None}))), "Fake"
    )
    artifact = model_artifact(text_only, model, None)
    assert artifact.model is not None
    assert set(artifact.model.roles) == {"decoder"}
    assert artifact.vision is None
    assert model_artifact(graphs, None, None).vision is None

    assert set(
        vision_preprocess_modules(
            _fake(
                vision_preprocess_spec=lambda: image,
                vision_preprocess_video_spec=lambda: None,
            )
        )
    ) == {"vision_preprocess"}
    assert (
        vision_preprocess_modules(
            _fake(
                vision_preprocess_spec=lambda: None,
                vision_preprocess_video_spec=lambda: None,
            )
        )
        == {}
    )


def test_a_vision_graph_needs_its_metadata_and_preprocessing_together(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A serving engine needs both the media layout and the image
    preprocessing graph to serve a vision graph, so a model that declares
    only one of them is refused. A model that declares neither exports its
    vision graph alone."""
    graphs = PipelineModules({"decoder": _fake(), "vision": _fake()})
    no_preprocessing = _fake(
        vision_preprocess_spec=lambda: None,
        vision_preprocess_video_spec=lambda: None,
        vision_metadata=lambda: _VISION,
    )
    with pytest.raises(ArtifactError, match="no vision_preprocess graph"):
        model_artifact(graphs, no_preprocessing, None)

    no_metadata = _fake(vision_metadata=lambda: None)
    monkeypatch.setattr(
        export_module,
        "vision_preprocess_modules",
        lambda model: {"vision_preprocess": _fake()},
    )
    with pytest.raises(ArtifactError, match="no vision metadata"):
        model_artifact(graphs, no_metadata, None)

    monkeypatch.setattr(
        export_module, "vision_preprocess_modules", lambda model: {}
    )
    artifact = model_artifact(graphs, no_metadata, None)
    assert artifact.vision is None
    assert artifact.model is not None
    assert set(artifact.model.roles) == {"decoder", "vision"}


def test_spec_decoder_pipeline_is_exported() -> None:
    pipeline = _Pipeline(_compile(_specs({GraphRole.SPEC_DECODER: None})))
    assert set(pipeline_modules(pipeline, "Fake").roles) == {"spec_decoder"}


def test_no_roles_are_refused() -> None:
    with pytest.raises(ArtifactError, match="no graphs"):
        PipelineModules({})


def _fake(**attrs: object) -> Any:
    """Stands in for an object that exposes only ``attrs``."""
    return SimpleNamespace(**attrs)


@pytest.mark.parametrize(
    ("published", "server", "expected"),
    [
        # Nemotron: sampled, with MAX's default top-k (none).
        (
            {"do_sample": True, "temperature": 1.0, "top_p": 0.95},
            {},
            SamplingDefaults(
                temperature=1.0,
                top_k=None,
                top_p=0.95,
                repetition_penalty=1.0,
                top_k_synthesized=False,
            ),
        ),
        # Gemma 4: no do_sample, each value applies.
        (
            {"temperature": 1.0, "top_k": 64, "top_p": 0.95},
            {},
            SamplingDefaults(
                temperature=1.0,
                top_k=64,
                top_p=0.95,
                repetition_penalty=1.0,
                top_k_synthesized=False,
            ),
        ),
        # do_sample false is greedy whatever else the file sets, and records
        # no top-k of its own, so a request that sets a temperature samples.
        (
            {"do_sample": False, "temperature": 0.6},
            {},
            SamplingDefaults(
                temperature=0.0,
                top_k=None,
                top_p=1.0,
                repetition_penalty=1.0,
                top_k_synthesized=False,
            ),
        ),
        # A published top-k survives the greedy default.
        (
            {"do_sample": False, "top_k": 20},
            {},
            SamplingDefaults(
                temperature=0.0,
                top_k=20,
                top_p=1.0,
                repetition_penalty=1.0,
                top_k_synthesized=False,
            ),
        ),
        # A published repetition penalty carries through.
        (
            {"repetition_penalty": 1.05},
            {},
            SamplingDefaults(
                temperature=1.0,
                top_k=None,
                top_p=1.0,
                repetition_penalty=1.05,
                top_k_synthesized=False,
            ),
        ),
        # Nothing published: MAX's own defaults.
        (
            {},
            {},
            SamplingDefaults(
                temperature=1.0,
                top_k=None,
                top_p=1.0,
                repetition_penalty=1.0,
                top_k_synthesized=False,
            ),
        ),
        # A published minimum carries through.
        (
            {"min_new_tokens": 4},
            {},
            SamplingDefaults(
                temperature=1.0,
                top_k=None,
                top_p=1.0,
                repetition_penalty=1.0,
                min_new_tokens=4,
                top_k_synthesized=False,
            ),
        ),
        # An explicit --top-k 1 beside --temperature 0 is the operator's, and
        # is recorded as not synthesized, so the engine keeps it.
        (
            {"do_sample": False},
            {"temperature": 0.0, "top_k": 1},
            SamplingDefaults(
                temperature=0.0,
                top_k=1,
                top_p=1.0,
                repetition_penalty=1.0,
                top_k_synthesized=False,
            ),
        ),
        # The server's --temperature and --top-k override the checkpoint.
        (
            {"temperature": 1.0, "top_k": 64},
            {"temperature": 0.3, "top_k": 8},
            SamplingDefaults(
                temperature=0.3,
                top_k=8,
                top_p=1.0,
                repetition_penalty=1.0,
                top_k_synthesized=False,
            ),
        ),
    ],
)
def test_pipeline_sampling_defaults_resolve_as_max_serve_does(
    published: dict[str, Any],
    server: dict[str, Any],
    expected: SamplingDefaults,
) -> None:
    config = _fake(
        runtime=_fake(
            temperature=server.get("temperature"), top_k=server.get("top_k")
        ),
        model=_fake(
            sampling_params_defaults=SamplingParamsGenerationConfigDefaults(
                **published
            )
        ),
    )
    assert pipeline_sampling_defaults(config) == expected


def test_checkpoint_format_spec_is_the_architectures_document() -> None:
    repo = _fake(repo_id="org/model")
    assert checkpoint_format_spec(None, repo) is None
    assert checkpoint_format_spec(_fake(format_spec=None), repo) is None
    document = Path("spec.json")
    assert checkpoint_format_spec(_fake(format_spec=document), repo) == document


def test_checkpoint_format_spec_is_picked_per_checkpoint() -> None:
    document = Path("spec.json")
    arch = _fake(
        format_spec=lambda repo: document if repo.repo_id == "org/new" else None
    )
    assert checkpoint_format_spec(arch, _fake(repo_id="org/new")) == document
    assert checkpoint_format_spec(arch, _fake(repo_id="org/old")) is None


def test_checkpoint_tokenizer_is_the_checkpoints_own(tmp_path: Path) -> None:
    (tmp_path / "tokenizer.json").write_text("{}")
    (tmp_path / "tokenizer_config.json").write_text("{}")
    (tmp_path / "chat_template.jinja").write_text("{{ checkpoint }}")
    repo = _fake(
        repo_type="local",
        local_path=str(tmp_path),
        repo_id=str(tmp_path),
        revision="main",
    )
    named = {"default": "{{ messages }}", "tool_use": "{{ tools }}"}
    tokenizer = _fake(
        delegate=_fake(get_vocab=lambda: {"a": 0, "b": 9}, chat_template=named),
        eos_token_ids={9, 3},
    )
    config = _fake(model=_fake(huggingface_config=_fake(vocab_size=16)))
    arch = _fake(tokenizer_family=lambda repo: ("gemma4", "thinking"))

    assert checkpoint_tokenizer(arch, repo, tokenizer, config) == Tokenizer(
        family="gemma4",
        flavor="thinking",
        files={
            name: HuggingFaceRef(str(tmp_path), "main", name)
            for name in ("tokenizer.json", "tokenizer_config.json")
        },
        chat_templates=named,
        vocab_size=16,
        sampleable_vocab_size=10,
        eos_token_ids=(3, 9),
    )

    served = _fake(
        delegate=_fake(
            get_vocab=lambda: {"a": 0}, chat_template="{{ served }}"
        ),
        eos_token_ids={0},
    )
    unnamed = checkpoint_tokenizer(None, repo, served, config)
    assert unnamed is not None
    assert (unnamed.family, unnamed.flavor) == (None, None)
    assert unnamed.reasoning_token_ids is None
    reasoning = _fake(
        delegate=served.delegate,
        eos_token_ids={0},
        reasoning_start_token_id=5,
        reasoning_end_token_id=6,
    )
    result = checkpoint_tokenizer(None, repo, reasoning, config)
    assert result is not None and result.reasoning_token_ids == (5, 6)
    sentinel = _fake(
        delegate=served.delegate,
        eos_token_ids={0},
        reasoning_start_token_id=-1,
        reasoning_end_token_id=-1,
    )
    result = checkpoint_tokenizer(None, repo, sentinel, config)
    assert result is not None and result.reasoning_token_ids is None
    for start, end in ((5, -1), (-1, 6), (5, None), (None, 6)):
        partial = _fake(
            delegate=served.delegate,
            eos_token_ids={0},
            reasoning_start_token_id=start,
            reasoning_end_token_id=end,
        )
        result = checkpoint_tokenizer(None, repo, partial, config)
        assert result is not None and result.reasoning_token_ids is None
    assert unnamed.chat_templates == {"default": "{{ served }}"}
    untemplated = _fake(
        delegate=_fake(get_vocab=lambda: {"a": 0}, chat_template=None),
        eos_token_ids={0},
    )
    result = checkpoint_tokenizer(None, repo, untemplated, config)
    assert result is not None and result.chat_templates == {}
    assert checkpoint_tokenizer(arch, repo, _fake(), config) is None


def test_an_offline_hub_snapshot_keeps_its_repo_id_at_its_commit(
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / "snapshots" / "0123abcd"
    snapshot.mkdir(parents=True)
    (snapshot / "tokenizer.json").write_text("{}")
    repo = _fake(
        repo_type="local",
        local_path=str(snapshot),
        repo_id="org/model",
        revision="main",
    )
    tokenizer = _fake(
        delegate=_fake(get_vocab=lambda: {"a": 0}, chat_template=None),
        eos_token_ids={0},
    )
    config = _fake(model=_fake(huggingface_config=_fake(vocab_size=4)))
    result = checkpoint_tokenizer(None, repo, tokenizer, config)
    assert result is not None
    assert result.files == {
        "tokenizer.json": HuggingFaceRef(
            "org/model", "0123abcd", "tokenizer.json"
        )
    }


def test_checkpoint_tokenizer_files_are_referenced_at_the_cached_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cached = "a" * 40
    downloaded = "b" * 40
    fetched: list[str] = []

    def from_cache(repo_id: str, name: str, revision: str) -> str | None:
        assert (repo_id, revision) == ("org/model", "main")
        if name != "tokenizer.json":
            return None
        return str(tmp_path / "snapshots" / cached / name)

    def download(repo_id: str, name: str, revision: str) -> str:
        fetched.append(name)
        if name == "tiktoken.model":
            raise huggingface_hub.errors.EntryNotFoundError(name)
        return str(tmp_path / "snapshots" / downloaded / name)

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", from_cache)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    repo = _fake(repo_type="online", repo_id="org/model", revision="main")
    tokenizer = _fake(
        delegate=_fake(get_vocab=lambda: {"a": 0}, chat_template=None),
        eos_token_ids={0},
    )
    config = _fake(model=_fake(huggingface_config=_fake(vocab_size=1)))

    result = checkpoint_tokenizer(None, repo, tokenizer, config)

    assert result is not None
    assert result.files == {
        "tokenizer.json": HuggingFaceRef("org/model", cached, "tokenizer.json"),
        "tokenizer_config.json": HuggingFaceRef(
            "org/model", downloaded, "tokenizer_config.json"
        ),
    }
    assert fetched == ["tokenizer_config.json", "tiktoken.model"]


@pytest.mark.parametrize(
    ("arch", "repo_id", "family"),
    [
        (gemma4_modulev3_arch, "google/gemma-4-31B-it", ("gemma4", "thinking")),
        (
            gemma4_modulev3_arch,
            "google/gemma-4-E4B-it",
            ("gemma4", "nonthinking"),
        ),
        (
            llama_arch,
            "meta-llama/Llama-3.1-8B-Instruct",
            ("llama3", "standard"),
        ),
        (llama_arch, "meta-llama/Llama-3.2-1B-Instruct", ("llama3", "lite")),
        (llama_arch, "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", None),
        (
            llama_arch,
            "myorg/Llama-3.1-8B-Instruct-v3.2",
            ("llama3", "standard"),
        ),
        (llama_arch, "mlabonne/Meta-Llama-3-120B-Instruct", None),
        (
            gemma4_modulev3_arch,
            "/hub/models--google--gemma-4-31B-it/snapshots/0e2b4e4b",
            ("gemma4", "thinking"),
        ),
        (
            gemma4_modulev3_arch,
            "/hub/models--google--gemma-4-E2B-it/snapshots/0e2b4e4b",
            ("gemma4", "nonthinking"),
        ),
    ],
)
def test_architecture_names_the_checkpoints_tokenizer_family(
    arch: SupportedArchitecture,
    repo_id: str,
    family: tuple[str, str | None] | None,
) -> None:
    assert callable(arch.tokenizer_family)
    assert arch.tokenizer_family(_fake(repo_id=repo_id)) == family


@pytest.mark.parametrize(
    "architecture",
    [
        "beam_modulev3",
        "deepseekV41",
        "ergo_modulev3",
        "gemma4_modulev3",
        "glm5_1_modulev3",
        "inkling",
        "laguna_modulev3",
        "lfm3",
        "mimo_v2_modulev3",
        "muse_glimmer",
        "nemotron_h_modulev3",
        "qwen3_5",
    ],
)
def test_shipped_format_specs_are_packaged(architecture: str) -> None:
    architectures = Path(pipelines_lib.__file__).parent.parent / "architectures"
    assert (architectures / architecture / "formatspec.json").is_file()


def test_batch_processor_dims_bound_a_bound_decoders_per_step_dims() -> None:
    runtime = BatchProcessorRuntime(
        pipeline_config=_fake(),
        devices=[],
        logit_row_kind=LogitRows.LAST,
        taps=(),
        max_batch_size=4,
        max_seq_len=256,
        max_batch_input_tokens=64,
    )
    processor = DecoderBatchProcessor(_fake(), runtime)
    processor.bind_input_tree(OrderedDict())
    model = _fake(
        batch_processor=processor,
        kv_params=_fake(page_size=128, num_draft_tokens=0),
    )
    tokens = TensorType(DType.int64, ["total_seq_len"], device=DeviceRef.CPU())
    # Pages are sized by the KV cache, so their dim gets no bound here.
    pages = BufferType(
        DType.bfloat16, ["total_num_pages", 2], device=DeviceRef.CPU()
    )
    decoder = _fake(in_layouts=[as_layout(tokens), as_layout(pages)])

    dims = batch_processor_dims(model, decoder)
    assert dims == BatchProcessorDims(
        {"total_seq_len": runtime.max_batch_active_tokens}, LogitRows.LAST
    )
    assert dims.__serialize__()["logit_row_kind"] == "last"

    processor.input_tree = None
    assert batch_processor_dims(model, decoder) is None
    model.batch_processor = None
    assert batch_processor_dims(model, decoder) is None


_DEVICES = (DeviceSpec.accelerator(0), DeviceSpec.accelerator(1))
_PLAN = MemoryPlan(
    planned_max_batch_size=8,
    footprint=0,
    planned_max_length=4096,
    device_specs=_DEVICES,
    planned_max_batch_total_tokens=4096,
)


def _pipeline_config(
    *,
    sampling: SamplingConfig,
    speculative: SpeculativeConfig | None = None,
    reasoning_parser: str | None = None,
    ep_size: int = 2,
    max_batch_input_tokens: int = 2048,
    **model_fields: Any,
) -> PipelineConfig:
    model = MAXModelConfig.model_construct(
        **{
            "model_path": "org/model",
            "device_specs": list(_DEVICES),
            "data_parallel_degree": 2,
            "kv_cache": KVCacheConfig(),
            **model_fields,
        }
    )
    runtime: dict[str, Any] = {
        # The configuration's, which the plan's values replace.
        "max_batch_size": None,
        "max_batch_input_tokens": max_batch_input_tokens,
        "ep_size": ep_size,
        "reasoning_parser": reasoning_parser,
    }
    return PipelineConfig.model_construct(
        runtime=PipelineRuntimeConfig.model_construct(**runtime),
        models=ModelManifest({"main": model}),
        sampling=sampling,
        speculative=speculative,
    )


def test_export_builds_the_pipeline_for_an_artifact(tmp_path: Path) -> None:
    """The export builds with ``artifact_export`` set, on a copy."""
    config = _pipeline_config(sampling=SamplingConfig.model_construct())
    built: list[bool] = []

    class _Stop(Exception):
        pass

    def retrieve_factory(pipeline_config: PipelineConfig, **_: Any) -> None:
        built.append(pipeline_config.artifact_export)
        raise _Stop

    registry = export_module.PIPELINE_REGISTRY
    with (
        patch.object(
            ModelManifest,
            "main_architecture_name",
            new_callable=PropertyMock,
            return_value="LlamaForCausalLM",
        ),
        patch.object(registry, "retrieve_pipeline_task"),
        patch.object(registry, "architecture_for_config"),
        patch.object(registry, "retrieve_factory", retrieve_factory),
        pytest.raises(_Stop),
    ):
        export_module.export_pipeline(config, tmp_path / "pipeline")
    assert built == [True]
    assert not config.artifact_export


@pytest.mark.parametrize(("token_ids", "masked"), [(16, False), (13, True)])
def test_a_padded_vocabulary_is_exported_with_the_bitmask(
    tmp_path: Path, token_ids: int, masked: bool
) -> None:
    """Mach refuses a padded artifact whose sampler takes no bitmask."""
    config = _pipeline_config(sampling=SamplingConfig.model_construct())
    config.model._huggingface_config = _fake(vocab_size=16)
    vocab = {str(i): i for i in range(token_ids)}
    tokenizer = _fake(delegate=_fake(get_vocab=lambda: vocab))
    built: list[bool] = []

    class _Stop(Exception):
        pass

    def retrieve_factory(pipeline_config: PipelineConfig, **_: object) -> None:
        built.append(pipeline_config.needs_bitmask_constraints)
        raise _Stop

    registry = export_module.PIPELINE_REGISTRY
    with (
        patch.object(
            ModelManifest,
            "main_architecture_name",
            new_callable=PropertyMock,
            return_value="LlamaForCausalLM",
        ),
        patch.object(
            registry,
            "retrieve_pipeline_task",
            return_value=PipelineTask.TEXT_GENERATION,
        ),
        patch.object(registry, "retrieve_tokenizer", return_value=tokenizer),
        patch.object(registry, "architecture_for_config"),
        patch.object(registry, "retrieve_factory", retrieve_factory),
        pytest.raises(_Stop),
    ):
        export_module.export_pipeline(config, tmp_path / "pipeline")
    assert built == [masked]
    assert not config.needs_bitmask_constraints


def test_export_refuses_a_window_that_holds_no_max_length_request() -> None:
    """The window's page-aligned floor must hold one request at max length."""
    plan = replace(_PLAN, planned_max_length=4100)
    for short in (0, 4096, 4100):
        with pytest.raises(ArtifactError, match="at least 4224"):
            _check_batch_context_window(
                replace(plan, planned_max_batch_total_tokens=short), 128
            )
    for fits in (None, 4224):
        _check_batch_context_window(
            replace(plan, planned_max_batch_total_tokens=fits), 128
        )


def test_engine_config_copies_the_planned_settings() -> None:
    config = _pipeline_config(
        sampling=SamplingConfig.model_construct(
            enable_structured_output=True,
            enable_penalties=True,
            enable_min_tokens=True,
        )
    )
    assert pipeline_engine_config(config, _PLAN) == EngineConfig(
        max_batch_size=8,
        max_length=4096,
        max_batch_input_tokens=2048,
        prefill_token_budget=None,
        max_batch_total_tokens=4096,
        devices=_DEVICES,
        parallel=EngineParallelConfig(
            dp=2, tp=1, ep=2, dcp=1, pcp=1, dcp_interleave=1
        ),
        capture=EngineCaptureConfig(prefill_max_tokens=0),
        sampling=EngineSamplingConfig(
            needs_bitmask_constraints=True,
            enable_variable_logits=False,
            enable_penalties=True,
            enable_min_tokens=True,
        ),
        speculative=None,
        prefix_caching=True,
    )
    off = pipeline_engine_config(config, _PLAN, prefix_caching=False)
    assert not off.prefix_caching


def test_a_published_minimum_turns_on_the_min_tokens_mask() -> None:
    """MAX Serve compiles the mask in when the checkpoint sets a minimum."""
    sampling = SamplingConfig.from_generation_config_sampling_defaults(
        SamplingParamsGenerationConfigDefaults(min_new_tokens=4)
    )
    config = _pipeline_config(sampling=sampling)
    assert pipeline_engine_config(config, _PLAN).sampling.enable_min_tokens
    none = SamplingConfig.from_generation_config_sampling_defaults(
        SamplingParamsGenerationConfigDefaults()
    )
    config = _pipeline_config(sampling=none)
    assert not pipeline_engine_config(config, _PLAN).sampling.enable_min_tokens


def test_prefix_caching_follows_the_checkpoint_architecture() -> None:
    """The record is false only where the architecture requires prefix
    caching off; a speculative pairing's own requirement, which MAX Serve
    adds for recurrent targets, is read from the checkpoint's architecture
    instead and so stays on."""
    assert serves_prefix_caching(None)
    assert serves_prefix_caching(replace(llama_arch, required_arguments={}))
    assert serves_prefix_caching(
        replace(llama_arch, required_arguments={"enable_prefix_caching": True})
    )
    assert not serves_prefix_caching(
        replace(llama_arch, required_arguments={"enable_prefix_caching": False})
    )
    # An architecture whose window caches only the artifact's engine
    # rebuilds on a hit serves prefix caching there alone.
    assert serves_prefix_caching(
        replace(
            llama_arch,
            required_arguments={"enable_prefix_caching": False},
            prefix_caching_in_artifacts=True,
        )
    )


def test_a_speculative_expert_parallel_export_leaves_room_for_verify_rows() -> (
    None
):
    speculative = SpeculativeConfig.model_construct(
        speculative_method="dflash2",
        verify_widths=7,
        num_speculative_tokens_per_batch_size=None,
        adaptive_speculative_min_batch_size=1,
        num_speculative_tokens_mixed_batch=None,
    )
    config = _pipeline_config(
        sampling=SamplingConfig.model_construct(), speculative=speculative
    )
    # Eight rows of an anchor and seven drafts each beside the budget.
    assert pipeline_engine_config(config, _PLAN).prefill_token_budget == (
        2048 - 8 * 8
    )
    assert verify_step_prefill_budget(8448, 32, 7) == 8192
    named = pipeline_engine_config(config, _PLAN, prefill_token_budget=1024)
    assert named.prefill_token_budget == 1024
    # Without expert parallelism the capacity stands in, as before.
    unsharded = _pipeline_config(
        sampling=SamplingConfig.model_construct(),
        speculative=speculative,
        ep_size=1,
    )
    assert pipeline_engine_config(unsharded, _PLAN).prefill_token_budget is None
    # Expert parallelism without an exchange dispatches nothing at capacity.
    local = pipeline_engine_config(config, _PLAN, expert_exchange=False)
    assert local.prefill_token_budget is None
    with pytest.raises(ArtifactError, match="does not hold 8 verify rows"):
        verify_step_prefill_budget(64, 8, 7)


def _config_with_capacity(capacity: int) -> PipelineConfig:
    config = _pipeline_config(sampling=SamplingConfig.model_construct())
    return config.model_copy(
        update={
            "runtime": config.runtime.model_copy(
                update={"max_batch_input_tokens": capacity}
            )
        }
    )


@pytest.mark.parametrize(
    ("budget", "capacity", "recorded"),
    [
        (1000, 2048, 896),
        (None, 2000, 1920),
        (256, 2048, 256),
        (None, 2048, None),
    ],
)
def test_a_paged_prefill_chunk_is_rounded_to_whole_pages(
    budget: int | None,
    capacity: int,
    recorded: int | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A chunk off the 128-token pages is rounded down, and a whole one kept."""
    engine = pipeline_engine_config(
        _config_with_capacity(capacity),
        _PLAN,
        prefill_token_budget=budget,
        prefill_capture_tokens=8192,
        prefill_chunks_start_on_pages=True,
    )
    assert engine.prefill_token_budget == recorded
    assert engine.max_batch_input_tokens == capacity
    assert engine.capture.prefill_max_tokens == engine.prefill_tokens
    rounded = f"from {budget or capacity} down to {recorded}"
    assert (rounded in caplog.text) == (recorded != budget)


def test_a_paged_verify_step_budget_is_rounded_to_whole_pages() -> None:
    speculative = SpeculativeConfig.model_construct(
        speculative_method="dflash2",
        verify_widths=3,
        num_speculative_tokens_per_batch_size=None,
        adaptive_speculative_min_batch_size=1,
        num_speculative_tokens_mixed_batch=None,
    )
    config = _pipeline_config(
        sampling=SamplingConfig.model_construct(), speculative=speculative
    )
    plan = replace(_PLAN, planned_max_batch_size=4)
    assert pipeline_engine_config(config, plan).prefill_token_budget == 2032
    paged = pipeline_engine_config(
        config, plan, prefill_chunks_start_on_pages=True
    )
    assert paged.prefill_token_budget == 1920


def test_a_paged_prefill_chunk_under_one_page_is_refused() -> None:
    with pytest.raises(
        ArtifactError,
        match="at least one 128-token KV page of prefill tokens, not 64",
    ):
        pipeline_engine_config(
            _config_with_capacity(2048),
            _PLAN,
            prefill_token_budget=64,
            prefill_chunks_start_on_pages=True,
        )


def test_an_unpaged_prefill_chunk_is_recorded_as_given() -> None:
    assert (
        pipeline_engine_config(
            _config_with_capacity(2048), _PLAN, prefill_token_budget=1000
        ).prefill_token_budget
        == 1000
    )
    unbudgeted = pipeline_engine_config(_config_with_capacity(2000), _PLAN)
    assert unbudgeted.prefill_token_budget is None


@pytest.mark.parametrize("paged_stage", [None, 0, 1])
def test_any_paged_stage_rounds_the_prefill_chunk(
    monkeypatch: pytest.MonkeyPatch, paged_stage: int | None
) -> None:
    """The engine config learns the flag from every build's architecture."""
    paged = replace(llama_arch, prefill_chunks_start_on_pages=True)
    config = SimpleNamespace(
        model=SimpleNamespace(
            huggingface_model_repo=None, prefill_context_parallel=False
        )
    )
    builds: Any = [
        SimpleNamespace(
            arch=paged if stage == paged_stage else llama_arch,
            checkpoint_arch=None,
            config=config,
            memory_plan=_PLAN,
            graphs=SimpleNamespace(roles={}),
            kv_cache=None,
            dims=None,
            naming={},
            verify_facts=None,
            pipeline_model=None,
            label_scores=False,
        )
        for stage in range(2)
    ]

    class _Recorded(Exception):
        pass

    def record(
        *_: object, prefill_chunks_start_on_pages: bool, **__: object
    ) -> None:
        raise _Recorded(prefill_chunks_start_on_pages)

    monkeypatch.setattr(export_module, "pipeline_engine_config", record)
    with pytest.raises(_Recorded) as recorded:
        export_module._assemble(
            builds,
            Path("format_spec.json"),
            prefill_token_budget=None,
            prefill_capture_tokens=0,
        )
    assert recorded.value.args == (paged_stage is not None,)


class _LocalExperts(DeploymentConfig):
    """Holds whole experts on every device and exchanges no tokens."""

    expert_parallel_communication: ClassVar[bool] = False


class _ExchangedExperts(DeploymentConfig):
    """Exchanges tokens between devices at run time."""


def _arch(config: object, pipeline_model: object = None) -> Any:
    return SimpleNamespace(
        config=config,
        pipeline_model=pipeline_model,
        prefill_chunks_start_on_pages=False,
    )


def _speculative_wrapper(target: Any) -> type[PipelineModel[Any, Any, Any]]:
    """Returns a fused pipeline model whose parallelism *target* sets."""

    class _Wrapper(PipelineModel[Any, Any, Any]):
        @classmethod
        def deployment_architecture(
            cls, config: PipelineConfig, arch: Any
        ) -> Any:
            return target

    return _Wrapper


@pytest.mark.parametrize(
    ("arch", "exchanges"),
    [
        (_arch(_LocalExperts), False),
        (_arch(_ExchangedExperts), True),
        # A config that is not a DeploymentConfig keeps the exchange.
        (_arch(object), True),
        (None, True),
        # A speculative pairing runs its target's expert parallelism, not
        # the wrapper's.
        (
            _arch(
                _ExchangedExperts,
                _speculative_wrapper(_arch(_LocalExperts)),
            ),
            False,
        ),
        (
            _arch(
                _LocalExperts, _speculative_wrapper(_arch(_ExchangedExperts))
            ),
            True,
        ),
    ],
)
def test_exchanges_experts_reads_the_deployment_config(
    arch: Any, exchanges: bool
) -> None:
    config = _pipeline_config(sampling=SamplingConfig.model_construct())
    assert exchanges_experts(config, arch) is exchanges


@pytest.mark.parametrize(
    ("target_config", "budget"),
    [(_LocalExperts, None), (_ExchangedExperts, 116)],
)
def test_assembly_budgets_verify_rows_only_for_an_exchanging_target(
    target_config: type[DeploymentConfig],
    budget: int | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Trainium Gemma 4 + MTP at EP=4: a capacity of 128 beside 4 rows of an
    # anchor and 2 drafts each leaves 128 - 4 * 3 = 116 prefill tokens when
    # the target exchanges experts.
    speculative = SpeculativeConfig.model_construct(
        speculative_method="mtp",
        verify_widths=2,
        num_speculative_tokens_per_batch_size=None,
        adaptive_speculative_min_batch_size=1,
        num_speculative_tokens_mixed_batch=None,
    )
    config = _pipeline_config(
        sampling=SamplingConfig.model_construct(),
        speculative=speculative,
        max_batch_input_tokens=128,
    )
    plan = MemoryPlan(
        planned_max_batch_size=4,
        footprint=0,
        planned_max_length=4096,
        device_specs=_DEVICES,
        planned_max_batch_total_tokens=4096,
    )
    wrapper = _speculative_wrapper(_arch(target_config))
    build: Any = SimpleNamespace(
        config=config,
        arch=_arch(_ExchangedExperts, wrapper),
        checkpoint_arch=None,
        memory_plan=plan,
        verify_facts=None,
        graphs=SimpleNamespace(roles={}),
        kv_cache=None,
        dims=None,
        naming={},
        pipeline_model=None,
        label_scores=False,
        tokenizer=None,
    )
    captured: dict[str, Any] = {}

    def capture(*args: Any, **kwargs: Any) -> Any:
        captured.update(kwargs)
        return None

    # The artifact's tokenizer and format spec read the checkpoint's repo,
    # which this config doesn't name.
    monkeypatch.setattr(
        type(config.model), "huggingface_model_repo", property(lambda _: None)
    )
    monkeypatch.setattr(export_module, "model_artifact", capture)
    monkeypatch.setattr(export_module, "checkpoint_tokenizer", Mock())
    monkeypatch.setattr(export_module, "pipeline_sampling_defaults", Mock())
    export_module._assemble(
        [build],
        Path("spec"),
        prefill_token_budget=None,
        prefill_capture_tokens=0,
    )
    assert captured["engine_config"].prefill_token_budget == budget


def _plan(n_devices: int) -> MemoryPlan:
    return MemoryPlan(
        planned_max_batch_size=8,
        footprint=0,
        planned_max_length=4096,
        device_specs=tuple(DeviceSpec.accelerator(i) for i in range(n_devices)),
        planned_max_batch_total_tokens=4096,
    )


@pytest.mark.parametrize(
    "n_devices, dp, ep, split, pcp, expected",
    [
        (4, 1, 4, None, False, (1, 4, 4, 1, 1, 1)),
        (4, 4, 4, None, False, (4, 1, 4, 1, 1, 1)),
        (8, 8, 8, None, False, (8, 1, 8, 1, 1, 1)),
        (8, 1, 1, (8, 128), False, (1, 8, 1, 8, 1, 128)),
        (8, 2, 8, (4, 1), False, (2, 4, 8, 4, 1, 1)),
        # PCP4 x DCP4 inside one TP8 replica.
        (8, 1, 8, (4, 1), True, (1, 8, 8, 4, 4, 1)),
    ],
)
def test_engine_config_records_the_parallel_layout(
    n_devices: int,
    dp: int,
    ep: int,
    split: tuple[int, int] | None,
    pcp: bool,
    expected: tuple[int, ...],
) -> None:
    # The decode context degree is the caches' split, not the flags'.
    config = _pipeline_config(
        sampling=SamplingConfig.model_construct(),
        ep_size=ep,
        data_parallel_degree=dp,
        decode_context_parallel_degree=split[0] if split else 1,
        decode_context_parallel_interleave=split[1] if split else 1,
        prefill_context_parallel=pcp,
    )
    parallel = pipeline_engine_config(
        config,
        _plan(n_devices),
        context_parallel=None
        if split is None
        else ContextParallel(degree=split[0], interleave=split[1]),
        prefill_context_parallel=EnginePrefillContextParallel(
            min_step_tokens=7168, min_rows_per_request=8, max_batch_context=1
        )
        if pcp
        else None,
    ).parallel
    assert (
        parallel.dp,
        parallel.tp,
        parallel.ep,
        parallel.dcp,
        parallel.pcp,
        parallel.dcp_interleave,
    ) == expected


def test_context_parallel_flags_without_split_caches_record_no_split() -> None:
    # An architecture that builds no DCP caches serves every position on
    # every rank, so its artifact records no decode context degree.
    config = _pipeline_config(
        sampling=SamplingConfig.model_construct(),
        decode_context_parallel_degree=2,
        prefill_context_parallel=True,
    )
    parallel = pipeline_engine_config(config, _plan(2)).parallel
    assert (parallel.dcp, parallel.pcp, parallel.dcp_interleave) == (1, 1, 1)


def test_engine_config_refuses_replicas_that_do_not_divide_the_devices() -> (
    None
):
    config = _pipeline_config(
        sampling=SamplingConfig.model_construct(), data_parallel_degree=3
    )
    with pytest.raises(ArtifactError, match="do not divide 2 devices"):
        pipeline_engine_config(config, _PLAN)


def test_engine_config_records_the_capture_limits() -> None:
    config = _pipeline_config(sampling=SamplingConfig.model_construct())
    assert pipeline_engine_config(config, _PLAN).capture == (
        EngineCaptureConfig(prefill_max_tokens=0)
    )
    # Prefill capture is capped at the prefill tokens a step takes: the
    # budget, or the compiled input capacity without one.
    assert pipeline_engine_config(
        config, _PLAN, prefill_capture_tokens=8192
    ).capture == EngineCaptureConfig(prefill_max_tokens=2048)
    capped = pipeline_engine_config(
        config,
        _PLAN,
        prefill_token_budget=1024,
        prefill_capture_tokens=8192,
    )
    assert capped.prefill_token_budget == 1024
    assert capped.max_batch_input_tokens == 2048
    assert capped.capture.prefill_max_tokens == 1024


def test_engine_config_records_the_host_inputs() -> None:
    config = _pipeline_config(sampling=SamplingConfig.model_construct())
    pinned = {"spec_decode.max_k": CapturedHostInput("pinned", -1)}
    assert pipeline_engine_config(
        config, _PLAN, host_inputs=pinned
    ).capture == EngineCaptureConfig(prefill_max_tokens=0, host_inputs=pinned)


def test_a_prefill_budget_past_the_input_capacity_is_refused() -> None:
    config = _pipeline_config(sampling=SamplingConfig.model_construct())
    with pytest.raises(ArtifactError, match="compiled input capacity 2048"):
        pipeline_engine_config(config, _PLAN, prefill_token_budget=4096)


def test_engine_config_records_the_step_limits_a_model_declares() -> None:
    config = _pipeline_config(sampling=SamplingConfig.model_construct())
    assert pipeline_engine_config(config, _PLAN).step_limits is None
    limits = StepLimits(one_row_tokens=128, rows_by_row_tokens={1: 4})
    limited = pipeline_engine_config(
        config, _PLAN, prefill_capture_tokens=8192, step_limits=limits
    )
    assert limited.step_limits == EngineStepLimits(
        one_row_tokens=128,
        rows_by_row_tokens={1: 4},
        max_batch_size=4,
        max_batch_input_tokens=128,
    )
    assert limited.capture == EngineCaptureConfig(prefill_max_tokens=0)


@pytest.mark.parametrize(
    ("limits", "rows", "tokens"),
    [
        # Decode rows past the largest prefill chunk.
        (StepLimits(32, {1: 64}), 64, 64),
        # Prefill only.
        (StepLimits(256, {}), 1, 256),
        # Decode only.
        (StepLimits(0, {1: 8}), 8, 8),
    ],
)
def test_step_limits_cap_the_batch_at_the_largest_step(
    limits: StepLimits, rows: int, tokens: int
) -> None:
    recorded = engine_step_limits(limits)
    assert recorded.max_batch_size == rows
    assert recorded.max_batch_input_tokens == tokens


def test_step_limits_that_hold_no_step_are_refused() -> None:
    with pytest.raises(ArtifactError, match="hold no step"):
        engine_step_limits(StepLimits(0, {}))


@pytest.mark.parametrize(
    "limits", [StepLimits(0, {4: 4}), StepLimits(128, {1: 4, 3: 2})]
)
def test_step_limits_with_rows_wider_than_one_token_are_refused(
    limits: StepLimits,
) -> None:
    with pytest.raises(ArtifactError, match="must hold only one-token rows"):
        engine_step_limits(limits)


def _mach_accepts_step_limits(record: Mapping[str, object]) -> bool:
    """Mirrors Mach's ``StepLimits::validate`` on a serialized record."""
    by_tokens = record["rows_by_row_tokens"]
    one_row_tokens = record["one_row_tokens"]
    assert isinstance(by_tokens, dict)
    assert isinstance(one_row_tokens, int)
    if any(key != "1" for key in by_tokens):
        return False
    rows = max(by_tokens.get("1", 0), int(one_row_tokens > 0))
    tokens = max(rows, one_row_tokens)
    return rows > 0 and (
        record["max_batch_size"],
        record["max_batch_input_tokens"],
    ) == (rows, tokens)


@pytest.mark.parametrize(
    "limits",
    [StepLimits(32, {1: 64}), StepLimits(256, {}), StepLimits(0, {1: 8})],
)
def test_recorded_step_limits_pass_mach_validation(
    limits: StepLimits,
) -> None:
    config = _pipeline_config(sampling=SamplingConfig.model_construct())
    recorded = pipeline_engine_config(
        config, _PLAN, prefill_capture_tokens=8192, step_limits=limits
    )
    raw = json.loads(json.dumps(recorded.__serialize__()))
    assert _mach_accepts_step_limits(raw["step_limits"])


@pytest.mark.parametrize("greedy", [False, True])
def test_engine_config_copies_the_speculative_settings(greedy: bool) -> None:
    config = _pipeline_config(
        sampling=SamplingConfig.model_construct(),
        speculative=SpeculativeConfig.model_construct(
            speculative_method="mtp",
            verify_widths=3,
            use_greedy_acceptance=greedy,
        ),
        reasoning_parser="gemma4",
    )
    assert pipeline_engine_config(config, _PLAN).speculative == (
        EngineSpeculativeConfig(
            speculative_method="mtp",
            num_speculative_tokens=3,
            draft_proposal="argmax",
            acceptance_mode="greedy" if greedy else "stochastic",
            reasoning_parser="gemma4",
            draft_query_len=1,
            proposer="sequential",
            verify_widths=(3,),
            mixed_verify_width=None,
        )
    )


@pytest.mark.parametrize(
    "method, proposer, draft_query_len",
    [
        ("mtp", "sequential", 1),
        ("eagle", "sequential", 1),
        ("dflash", "block", 7),
        ("dflash2", "block", 7),
        ("dspark", "block", 7),
    ],
)
def test_engine_config_records_the_proposer_facts(
    method: Any, proposer: str, draft_query_len: int
) -> None:
    config = _pipeline_config(
        sampling=SamplingConfig.model_construct(),
        speculative=SpeculativeConfig.model_construct(
            speculative_method=method, verify_widths=7
        ),
    )
    speculative = pipeline_engine_config(config, _PLAN).speculative
    assert speculative is not None
    assert speculative.speculative_method == method
    assert speculative.proposer == proposer
    assert speculative.draft_query_len == draft_query_len


def _ranges(small: int, large: int) -> list[VerifyWidthRange]:
    """Verifies ``small`` drafts up to batch size 4 and ``large`` past it."""
    return [
        VerifyWidthRange(batch_start=1, batch_end=4, num_tokens=small),
        VerifyWidthRange(batch_start=5, batch_end=8, num_tokens=large),
    ]


@pytest.mark.parametrize(
    "fields, takes_prefill_rows, widths, mixed",
    [
        # Every step verifies the whole draft; no prefill rides a verify.
        ({}, False, (7,), None),
        # A graph that verifies beside prefill rows records the full mixed
        # width: the serving engine decides whether to serve mixed steps.
        ({}, True, (7,), 7),
        # The schedule narrows larger batches; a mixed step verifies up to
        # the depth.
        (
            {"num_speculative_tokens_per_batch_size": _ranges(7, 3)},
            True,
            (3, 7),
            7,
        ),
        # A mixed step that verifies its own width adds it.
        (
            {
                "num_speculative_tokens_per_batch_size": _ranges(7, 3),
                "num_speculative_tokens_mixed_batch": 2,
            },
            True,
            (2, 3, 7),
            2,
        ),
        # A schedule that skips the drafter reaches width 0, which the
        # executor captures too.
        (
            {"num_speculative_tokens_per_batch_size": _ranges(5, 0)},
            False,
            (0, 5),
            None,
        ),
        # Adaptive widths are each reachable.
        (
            {"num_speculative_tokens": "2,4,7"},
            False,
            (2, 4, 7),
            None,
        ),
    ],
)
def test_engine_config_records_the_verify_widths_of_the_width_policy(
    fields: _SpecConfigFields,
    takes_prefill_rows: bool,
    widths: tuple[int, ...],
    mixed: int | None,
) -> None:
    speculative_fields: _SpecConfigFields = {
        "speculative_method": "dflash2",
        "num_speculative_tokens": 7,
        "num_speculative_tokens_per_batch_size": None,
        "adaptive_speculative_min_batch_size": 1,
        "num_speculative_tokens_mixed_batch": None,
        **fields,
    }
    config = _pipeline_config(
        sampling=SamplingConfig.model_construct(),
        speculative=SpeculativeConfig.model_validate(speculative_fields),
    )
    facts = SpecGraphFacts(
        verify_takes_prefill_rows=takes_prefill_rows,
        verify_commits_long_rows=False,
        successor_replay=False,
    )
    speculative = pipeline_engine_config(
        config, _PLAN, verify_facts=facts
    ).speculative
    assert speculative is not None
    assert speculative.verify_widths == widths
    assert speculative.mixed_verify_width == mixed


@pytest.mark.parametrize("dcp", [2, 4, 8])
def test_a_glm_dcp_mtp_export_records_the_prefill_row(dcp: int) -> None:
    """A GLM DCP export records the prefill row its adapter declares.

    The engine config builder reads the verify facts off the GLM adapter,
    as the spec-decode pipeline model does, so a GLM MTP export at any
    decode context degree records the prefill row the DCP `.cp` MLA ops
    commit, with the mixed verify width a mixed step serves.
    """
    config = _pipeline_config(
        sampling=SamplingConfig.model_construct(),
        speculative=SpeculativeConfig.model_construct(
            speculative_method="mtp",
            verify_widths=3,
        ),
        data_parallel_degree=1,
        decode_context_parallel_degree=dcp,
    )
    facts = SpecGraphFacts(
        verify_takes_prefill_rows=spec_adapters.verify_takes_prefill_rows(
            "GlmMoeDsaForCausalLM", "mtp", config.model
        ),
        verify_commits_long_rows=spec_adapters.verify_commits_long_rows(
            "GlmMoeDsaForCausalLM", "mtp"
        ),
        successor_replay=spec_adapters.successor_replay(
            "GlmMoeDsaForCausalLM", "mtp"
        ),
    )
    engine = pipeline_engine_config(
        config,
        _plan(dcp),
        context_parallel=ContextParallel(degree=dcp, interleave=1),
        verify_facts=facts,
    )
    assert engine.parallel.dcp == dcp
    speculative = engine.speculative
    assert speculative is not None
    assert speculative.verify_takes_prefill_rows is True
    assert speculative.mixed_verify_width is not None
    assert speculative.mixed_verify_width > 0


@pytest.mark.parametrize(
    ("api", "gpu", "method", "takes", "commits"),
    [
        # gfx950's chunk pipeline commits the prompt rows the MTP adapter
        # declares, as the SM100 prefill does.
        ("hip", "gfx950", "mtp", True, True),
        # DFly's target declares neither, so its mixed step verifies nothing.
        ("hip", "gfx950", "dfly", False, False),
        ("hip", "gfx942", "mtp", False, True),
    ],
)
def test_a_glm_5_3_flash_export_records_the_prompt_rows(
    monkeypatch: pytest.MonkeyPatch,
    api: str,
    gpu: str,
    method: Literal["mtp", "dfly"],
    takes: bool,
    commits: bool,
) -> None:
    """The GLM-5.3-Flash export records the verify facts its adapter declares.

    The engine config builder reads them off the adapter, as the spec-decode
    pipeline model does. A target that takes no prefill row records no mixed
    verify width, which rules mixed steps out at boot.
    """
    monkeypatch.setattr(kimi_delta, "accelerator_api", lambda: api)
    monkeypatch.setattr(
        kimi_delta, "accelerator_architecture_name", lambda: gpu
    )
    monkeypatch.setattr(kimi_delta, "accelerator_count", lambda: 1)
    target = SimpleNamespace(
        devices_per_replica=2,
        linear_num_heads=64,
        linear_head_dim=128,
        linear_lower_bound=-5.0,
        state_pool_dtype=DType.float32,
    )
    arch = "Glm5NextForConditionalGeneration_ModuleV3"
    config = _pipeline_config(
        sampling=SamplingConfig.model_construct(),
        speculative=SpeculativeConfig.model_construct(
            speculative_method=method,
            verify_widths=5,
        ),
    )
    facts = SpecGraphFacts(
        verify_takes_prefill_rows=spec_adapters.verify_takes_prefill_rows(
            arch, method, target
        ),
        verify_commits_long_rows=spec_adapters.verify_commits_long_rows(
            arch, method
        ),
        successor_replay=spec_adapters.successor_replay(arch, method),
    )
    speculative = pipeline_engine_config(
        config, _PLAN, verify_facts=facts
    ).speculative
    assert speculative is not None
    assert speculative.verify_takes_prefill_rows is takes
    assert speculative.verify_commits_long_rows is commits
    if takes:
        assert speculative.mixed_verify_width is not None
        assert speculative.mixed_verify_width > 0
    else:
        assert speculative.mixed_verify_width is None


@pytest.mark.parametrize(
    "spec_fields, expect",
    [
        pytest.param(
            dict(
                speculative_method="mtp",
                num_speculative_tokens="1,3",
                adaptive_speculative_min_batch_size=2,
            ),
            dict(k=3, widths=(1, 3), min_batch_size=2, per_row=False),
            id="plain-ladder",
        ),
        # A ladder with no floor records no floor key, not a floor of 1.
        pytest.param(
            dict(
                speculative_method="mtp",
                num_speculative_tokens="1,3",
            ),
            dict(k=3, widths=(1, 3), min_batch_size=None, per_row=False),
            id="ladder-without-floor",
        ),
        # A per-row + adaptive MTP K=5 recipe: the sidecar records
        # ``per_row_verify`` beside the ladder keys.
        pytest.param(
            dict(
                speculative_method="mtp",
                per_row_verify=True,
                num_speculative_tokens="1,5",
                adaptive_speculative_min_batch_size=2,
                draft_proposal="sampled",
            ),
            dict(k=5, widths=(1, 5), min_batch_size=2, per_row=True),
            id="glm-5-3-mtp-per-row-recipe",
        ),
    ],
)
def test_engine_config_records_the_adaptive_verify_ladder(
    spec_fields: _SpecConfigFields, expect: _LadderExpect
) -> None:
    """The export fills the ladder keys from the pipeline's width policy,
    with or without the per-row recipe's marker beside them."""
    config = _pipeline_config(
        sampling=SamplingConfig.model_construct(),
        speculative=SpeculativeConfig(**spec_fields),
    )
    engine_config = pipeline_engine_config(config, _PLAN)
    speculative = engine_config.speculative
    assert speculative is not None
    # The recipe's MTP depth.
    assert speculative.num_speculative_tokens == expect["k"]
    assert speculative.adaptive_verify_widths == expect["widths"]
    assert (
        speculative.adaptive_verify_min_batch_size == expect["min_batch_size"]
    )
    if expect["per_row"]:
        # The per-row marker, and the ladder ends at K and stays within
        # the captured widths.
        assert speculative.per_row_verify
        assert speculative.verify_widths == expect["widths"]
    # The keys are export-time facts pinned against the Rust reader's fixture;
    # compare parsed structures, as formatting and key order carry no contract.
    section = engine_config.__serialize__()["speculative"]
    assert isinstance(section, dict)
    if expect["per_row"]:
        assert section["per_row_verify"] is True
        assert section["adaptive_verify_widths"] == list(expect["widths"])
        assert (
            section["adaptive_verify_min_batch_size"]
            == expect["min_batch_size"]
        )
    elif expect["min_batch_size"] is None:
        assert "adaptive_verify_min_batch_size" not in section
    else:
        fixture = json.loads(
            (
                Path(__file__).parent.parent
                / "testdata"
                / "adaptive_verify_sidecar.json"
            ).read_text()
        )
        assert section == fixture


def test_engine_config_records_no_ladder_without_adaptive_widths() -> None:
    """A static width policy leaves both ladder keys unset."""
    config = _pipeline_config(
        sampling=SamplingConfig.model_construct(),
        speculative=SpeculativeConfig.model_construct(
            speculative_method="mtp",
            verify_widths=3,
        ),
    )
    speculative = pipeline_engine_config(config, _PLAN).speculative
    assert speculative is not None
    assert speculative.adaptive_verify_widths is None
    assert speculative.adaptive_verify_min_batch_size is None


@dataclass
class _CliExport:
    result: Any
    pipeline_args: list[Any]
    exports: list[dict[str, Any]]


def _run_cli_export(
    output: Path, monkeypatch: pytest.MonkeyPatch, flags: Sequence[str] = ()
) -> _CliExport:
    run = _CliExport(result=None, pipeline_args=[], exports=[])

    def from_args(pipeline_args: Any) -> Any:
        run.pipeline_args.append(pipeline_args)
        return pipeline_args

    def export_pipeline(
        config: Any, path: Path, *_: Any, **kwargs: Any
    ) -> Path:
        run.exports.append(kwargs)
        return path

    monkeypatch.setattr(PipelineConfig, "from_args", staticmethod(from_args))
    monkeypatch.setattr(export_module, "export_pipeline", export_pipeline)
    # The placeholder repo is never fetched.
    with (
        patch.object(ModelManifest, "_load_model_index", return_value=None),
        patch("max.pipelines.lib.config.model_config.validate_hf_repo_access"),
        patch("max.pipelines.weights.hf_utils.validate_hf_repo_access"),
        patch(
            "max.pipelines.weights.hf_utils.generate_local_model_path",
            side_effect=lambda repo_id, revision=None: f"/fake/{repo_id}",
        ),
        patch("huggingface_hub.file_exists", return_value=False),
        patch(
            "max.pipelines.lib.config.model_config.GenerationConfig.from_pretrained",
            side_effect=OSError("placeholder repo"),
        ),
        patch(
            "max.pipelines.lib.config.model_config.load_huggingface_config",
            return_value=MagicMock(architectures=None),
        ),
    ):
        run.result = CliRunner().invoke(
            cli_export,
            ["--model-path", "org/model", "--output", str(output), *flags],
        )
    return run


def test_a_cli_export_records_its_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run_cli_export(
        tmp_path / "pipeline",
        monkeypatch,
        [
            "--max-batch-size",
            "16",
            "--prefill-graph-max-tokens",
            "32",
            "--served-model-name",
            "chat",
        ],
    )
    assert run.result.exit_code == 0, run.result.output
    (export,) = run.exports
    inputs = export["inputs"]
    assert inputs["pipeline"]["model_path"] == "org/model"
    assert "served_model_name" not in inputs["pipeline"]
    assert inputs["pipeline"]["runtime"]["max_batch_size"] == 16
    assert inputs["prefill_graph_max_tokens"] == 32
    assert inputs["target"] is None
    assert inputs["format_spec_sha256"] is None
    assert json.loads(json.dumps(inputs)) == inputs


def test_a_cli_export_forwards_and_records_the_served_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    served = tmp_path / "converted"
    served.mkdir()
    run = _run_cli_export(
        tmp_path / "pipeline",
        monkeypatch,
        ["--served-checkpoint", str(served)],
    )
    assert run.result.exit_code == 0, run.result.output
    (export,) = run.exports
    assert export["served_checkpoint"] == served
    assert export["inputs"]["served_checkpoint"] == str(served.resolve())


def test_a_hisparse_cli_export_records_the_offload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run_cli_export(
        tmp_path / "pipeline", monkeypatch, ["--hisparse-offload"]
    )
    assert run.result.exit_code == 0, run.result.output
    (args,) = run.pipeline_args
    assert args.kv_cache.hisparse_offload
    (export,) = run.exports
    assert export["inputs"]["pipeline"]["kv_cache"]["hisparse_offload"] is True


def _exported(
    output: Path, monkeypatch: pytest.MonkeyPatch, flags: Sequence[str]
) -> Path:
    run = _run_cli_export(output, monkeypatch, flags)
    (export,) = run.exports
    return serialize(ModelArtifact(), output, export_inputs=export["inputs"])


@pytest.mark.parametrize(
    "unrecorded", [[], ["--served-model-name", "chat", "--verbose"]]
)
def test_a_cli_export_with_the_recorded_settings_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unrecorded: list[str]
) -> None:
    flags = ["--max-batch-size", "16"]
    dest = _exported(tmp_path / "lfm3", monkeypatch, flags)
    run = _run_cli_export(tmp_path / "lfm3", monkeypatch, [*flags, *unrecorded])
    assert run.result.exit_code == 0, run.result.output
    assert f"{dest} is already exported with these settings" in (
        run.result.output
    )
    assert not run.pipeline_args
    assert not run.exports


def test_a_cli_export_with_other_settings_needs_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = _exported(tmp_path / "lfm3", monkeypatch, ["--max-batch-size", "16"])
    run = _run_cli_export(
        tmp_path / "lfm3", monkeypatch, ["--max-batch-size", "15"]
    )
    assert run.result.exit_code == 1
    assert "runtime.max_batch_size: 16 -> 15" in run.result.output
    assert f"add --overwrite to replace {dest}" in run.result.output
    assert not run.exports

    run = _run_cli_export(
        tmp_path / "lfm3",
        monkeypatch,
        ["--max-batch-size", "15", "--overwrite"],
    )
    assert run.result.exit_code == 0, run.result.output
    (export,) = run.exports
    assert export["overwrite"] is True


@pytest.mark.parametrize(
    "key, value, change",
    [
        ("max_version", "older-build", "MAX version: older-build -> "),
        ("export_inputs", None, "it has no record of its settings"),
    ],
)
def test_a_cli_export_refuses_an_artifact_it_cannot_match(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    value: str | None,
    change: str,
) -> None:
    flags = ["--max-batch-size", "16"]
    dest = _exported(tmp_path / "lfm3", monkeypatch, flags)
    metadata_file = dest / "metadata.json"
    metadata = json.loads(metadata_file.read_text())
    metadata[key] = value
    metadata_file.write_text(json.dumps(metadata))
    run = _run_cli_export(tmp_path / "lfm3", monkeypatch, flags)
    assert run.result.exit_code == 1
    assert change in run.result.output
    assert "add --overwrite" in run.result.output


def test_the_export_record_ignores_only_pipeline_flags() -> None:
    from max._entrypoints.pipelines import _EXPORT_IGNORED_ARGS

    assert _EXPORT_IGNORED_ARGS <= PipelineArgs.model_fields.keys()


@pytest.mark.parametrize(
    "flags, mixed",
    [
        # The graph's mixed verify width.
        ([], 7),
        # Still the graph's width, which the engine serves or not by its own
        # flag.
        (["--enable-in-flight-batching"], 7),
    ],
)
def test_a_cli_export_records_the_graphs_mixed_width(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: list[str],
    mixed: int,
) -> None:
    run = _run_cli_export(tmp_path / "pipeline", monkeypatch, flags)
    assert run.result.exit_code == 0, run.result.output
    (pipeline_args,) = run.pipeline_args
    config = PipelineConfig.model_construct(
        runtime=pipeline_args.runtime,
        models=ModelManifest(
            {
                "main": MAXModelConfig.model_construct(
                    model_path="org/model",
                    device_specs=list(_DEVICES),
                    data_parallel_degree=2,
                    kv_cache=KVCacheConfig(),
                )
            }
        ),
        sampling=SamplingConfig.model_construct(),
        speculative=SpeculativeConfig.model_construct(
            speculative_method="dflash2",
            verify_widths=7,
            num_speculative_tokens_per_batch_size=None,
            adaptive_speculative_min_batch_size=1,
            num_speculative_tokens_mixed_batch=None,
        ),
    )
    facts = SpecGraphFacts(
        verify_takes_prefill_rows=True,
        verify_commits_long_rows=False,
        successor_replay=False,
    )
    speculative = pipeline_engine_config(
        config, _PLAN, verify_facts=facts
    ).speculative
    assert speculative is not None
    assert speculative.mixed_verify_width == mixed


def test_a_cli_export_for_a_target_needs_a_batch_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import max.driver
    from max._entrypoints.pipelines import cli_export

    # Parsing --target switches the process to virtual devices.
    for name in (
        "set_virtual_device_api",
        "set_virtual_device_target_arch",
        "set_virtual_device_count",
    ):
        monkeypatch.setattr(max.driver, name, lambda *_: None)
    exported: list[Any] = []
    monkeypatch.setattr(
        export_module,
        "export_pipeline",
        lambda *args, **_: exported.append(args),
    )
    from max.pipelines import PipelineArgs

    # The check reads the merged args, so the stub returns them and fails
    # only once the export goes on past the check.
    def reached(**kwargs: Any) -> Any:
        batch = kwargs.get("max_batch_size")

        def model_dump(**_: Any) -> Any:
            raise RuntimeError(f"built with batch {batch}")

        return SimpleNamespace(
            runtime=SimpleNamespace(eager=None, max_batch_size=batch),
            quantization_format=None,
            targets=[],
            error_report_dir=None,
            model_dump=model_dump,
        )

    monkeypatch.setattr(PipelineArgs, "from_flat_kwargs", staticmethod(reached))
    args = [
        "--model-path",
        "org/model",
        "--output",
        str(tmp_path / "pipeline"),
        "--target",
        "cuda:sm_100a",
    ]
    result = CliRunner().invoke(cli_export, args)
    assert result.exit_code != 0
    assert "--max-batch-size" in result.output
    # With a batch size the export goes on to build the pipeline.
    result = CliRunner().invoke(cli_export, [*args, "--max-batch-size", "8"])
    assert str(result.exception) == "built with batch 8", result.output
    assert not exported


def test_an_artifact_export_lifts_a_per_row_verify_to_the_build(
    tmp_path: Path,
) -> None:
    """A pipeline declaring ``per_row_verify`` exports: the launch-side
    wiring serves the per-row verify a paired boot pairs, so the export
    refusal is lifted and the pipeline proceeds to the build that
    records the ``_scores`` realize builds 5.1a's conditional flag
    emits. The Llama architecture plans no replay, so its plain
    checkpoint serves the per-row export, over a route that wires the
    per-row verify, with nothing to refuse."""

    class _Built(Exception):
        pass

    def config(per_row_verify: bool) -> PipelineConfig:
        return _pipeline_config(
            sampling=SamplingConfig.model_construct(),
            speculative=SpeculativeConfig(
                speculative_method="mtp",
                per_row_verify=per_row_verify,
                # A per-row boot pairs only under a width that narrows.
                num_speculative_tokens="1,3",
            ),
        )

    registry = export_module.PIPELINE_REGISTRY
    with (
        patch.object(
            ModelManifest,
            "main_architecture_name",
            new_callable=PropertyMock,
            return_value="LlamaForCausalLM",
        ),
        patch.object(
            MAXModelConfig,
            "huggingface_config",
            new_callable=PropertyMock,
            return_value=SimpleNamespace(),
        ),
        patch.object(registry, "retrieve_pipeline_task", side_effect=_Built),
        patch.object(
            export_module, "route_verifies_per_row", return_value=True
        ),
    ):
        # A per-row export reaches the build: the refusal is lifted.
        with pytest.raises(_Built):
            export_module.export_pipeline(config(True), tmp_path / "per-row")
        # Without per-row verify the same export goes on to the build.
        with pytest.raises(_Built):
            export_module.export_pipeline(config(False), tmp_path / "plain")


def test_export_refuses_the_per_row_combinations_no_boot_serves(
    tmp_path: Path,
) -> None:
    """The per-row combinations no boot serves refuse at export, before
    the build: a per-row export on a layout the target's adapter refuses,
    on a route whose verify wires no per-row prefix selection, over the
    decoder-replay kept-row inputs its checkpoint resolves, named or
    omitted, and with no width below its drafts in effect (the boot's
    narrowing refusal). The replay refusal is the planning
    architecture's own: Llama plans no replay, so its per-row exports
    refuse on no replay ground. Past the route rule, each case runs over
    a route that wires the per-row verify. The servable shapes keep
    reaching the build."""

    class _Built(Exception):
        pass

    class _SpecFields(TypedDict, total=False):
        speculative_method: Literal["mtp", "dspark"]
        num_speculative_tokens: int | str
        per_row_verify: bool
        num_speculative_tokens_per_batch_size: list[VerifyWidthRange]
        draft_score_source: Literal["head"]

    def config(**speculative_fields: Unpack[_SpecFields]) -> PipelineConfig:
        fields: _SpecFields = {
            "speculative_method": "mtp",
            "num_speculative_tokens": 5,
            "per_row_verify": True,
        }
        fields.update(speculative_fields)
        return _pipeline_config(
            sampling=SamplingConfig.model_construct(),
            speculative=SpeculativeConfig(**fields),
        )

    def replay_checkpoint(decoder_replay: bool | None = None) -> object:
        text_config = (
            SimpleNamespace()
            if decoder_replay is None
            else SimpleNamespace(decoder_replay=decoder_replay)
        )
        return SimpleNamespace(text_config=text_config)

    def hf_config(config_object: object) -> AbstractContextManager[object]:
        return patch.object(
            MAXModelConfig,
            "huggingface_config",
            new_callable=PropertyMock,
            return_value=config_object,
        )

    def arch_name(name: str) -> AbstractContextManager[object]:
        return patch.object(
            ModelManifest,
            "main_architecture_name",
            new_callable=PropertyMock,
            return_value=name,
        )

    # The target adapter's layout rule refuses a HiSparse build.
    glm = "GlmMoeDsaForCausalLM"
    with (
        arch_name(glm),
        hf_config(replay_checkpoint()),
        pytest.raises(ArtifactError, match="not exported for this layout"),
    ):
        export_module.export_pipeline(
            _pipeline_config(
                sampling=SamplingConfig.model_construct(),
                speculative=SpeculativeConfig(
                    speculative_method="mtp",
                    num_speculative_tokens="1,5",
                    per_row_verify=True,
                ),
                kv_cache=KVCacheConfig.model_construct(hisparse_offload=True),
            ),
            tmp_path / "layout",
        )

    # Llama's MTP verify wires no per-row prefix selection.
    with (
        arch_name("LlamaForCausalLM"),
        hf_config(replay_checkpoint()),
        pytest.raises(ArtifactError, match="not exported for this route"),
    ):
        export_module.export_pipeline(
            config(num_speculative_tokens="1,3,5"), tmp_path / "route"
        )
    # The head score source needs a drafter that wires a confidence head,
    # which GLM's MTP does not.
    with (
        arch_name(glm),
        hf_config(replay_checkpoint()),
        pytest.raises(ArtifactError, match="no drafter of this export wires"),
    ):
        export_module.export_pipeline(
            config(num_speculative_tokens="1,3,5", draft_score_source="head"),
            tmp_path / "headless",
        )

    # The one architecture that plans a replay: its registry entry
    # reports the plan the export refusal reads.
    v41 = "DeepseekV41ForCausalLM"
    registry = export_module.PIPELINE_REGISTRY
    with (
        patch.object(registry, "retrieve_pipeline_task", side_effect=_Built),
        patch.object(
            export_module, "route_verifies_per_row", return_value=True
        ),
    ):
        # Replicas of several devices serve the per-row verify: the export
        # reaches the build.
        with (
            arch_name(glm),
            hf_config(replay_checkpoint()),
            pytest.raises(_Built),
        ):
            export_module.export_pipeline(
                _pipeline_config(
                    sampling=SamplingConfig.model_construct(),
                    speculative=SpeculativeConfig(
                        speculative_method="mtp",
                        num_speculative_tokens="1,5",
                        per_row_verify=True,
                    ),
                    device_specs=list(_DEVICES) * 2,
                    data_parallel_degree=2,
                ),
                tmp_path / "replicas",
            )
        # DeepSeek-V4.1's DSpark drafter wires the head, so its head score
        # source reaches the build over a checkpoint without the replay.
        with (
            arch_name(v41),
            hf_config(replay_checkpoint(False)),
            pytest.raises(_Built),
        ):
            export_module.export_pipeline(
                config(
                    speculative_method="dspark",
                    num_speculative_tokens="1,3,5",
                    draft_score_source="head",
                ),
                tmp_path / "head",
            )
        # A per-row export over a decoder-replay checkpoint refuses,
        # whatever its widths: the engine refuses the export at boot.
        with (
            arch_name(v41),
            hf_config(replay_checkpoint(True)),
            pytest.raises(
                ArtifactError, match="decoder-replay kept-row inputs"
            ),
        ):
            export_module.export_pipeline(
                config(num_speculative_tokens="1,3,5"),
                tmp_path / "replay",
            )
        # A checkpoint that omits the key refuses the same way: the planning
        # architecture's export resolves replay on, as the boot would.
        with (
            arch_name(v41),
            hf_config(replay_checkpoint()),
            pytest.raises(
                ArtifactError, match="decoder-replay kept-row inputs"
            ),
        ):
            export_module.export_pipeline(
                config(num_speculative_tokens="1,3,5"),
                tmp_path / "replay-defaulted",
            )
        # A per-row export with no width below its drafts refuses; each case
        # runs under an architecture that plans no replay.
        for refused in (
            config(),
            config(num_speculative_tokens="5"),
            config(
                num_speculative_tokens_per_batch_size=[
                    VerifyWidthRange(batch_start=1, batch_end=8, num_tokens=5)
                ]
            ),
        ):
            with (
                arch_name("LlamaForCausalLM"),
                hf_config(replay_checkpoint()),
                pytest.raises(ArtifactError, match="no width below"),
            ):
                export_module.export_pipeline(refused, tmp_path / "narrowing")
        # The servable shapes reach the build: a narrowing ladder, a narrowing
        # schedule, and a non-per-row export over the replay checkpoint.
        with (
            arch_name("LlamaForCausalLM"),
            hf_config(replay_checkpoint()),
            pytest.raises(_Built),
        ):
            export_module.export_pipeline(
                config(num_speculative_tokens="1,3,5"),
                tmp_path / "ladder",
            )
        with (
            arch_name("LlamaForCausalLM"),
            hf_config(replay_checkpoint()),
            pytest.raises(_Built),
        ):
            export_module.export_pipeline(
                config(
                    num_speculative_tokens_per_batch_size=[
                        VerifyWidthRange(
                            batch_start=1, batch_end=8, num_tokens=3
                        )
                    ]
                ),
                tmp_path / "schedule",
            )
        with (
            arch_name(v41),
            hf_config(replay_checkpoint(True)),
            pytest.raises(_Built),
        ):
            export_module.export_pipeline(
                _pipeline_config(
                    sampling=SamplingConfig.model_construct(),
                    speculative=SpeculativeConfig.model_construct(
                        speculative_method="mtp",
                        verify_widths=5,
                        per_row_verify=False,
                    ),
                ),
                tmp_path / "plain",
            )


def test_a_per_row_dspark_cli_export_reaches_the_build(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``max export`` expresses the DSpark per-row + adaptive recipe: the
    flags parse into the speculative section the export derives its
    ``_scores`` builds and its sidecar from, and the export reaches the
    build 5.1b's lift opened."""
    parsed: list[PipelineConfig] = []

    def from_args(pipeline_args: PipelineConfig) -> PipelineConfig:
        parsed.append(pipeline_args)
        return pipeline_args

    monkeypatch.setattr(PipelineConfig, "from_args", staticmethod(from_args))
    built: list[bool] = []

    def reached_build(
        config: object, output: object, *args: object, **kwargs: object
    ) -> object:
        built.append(True)
        return output

    monkeypatch.setattr(export_module, "export_pipeline", reached_build)
    # The placeholder repo is never fetched.
    with (
        patch("max.pipelines.lib.config.model_config.validate_hf_repo_access"),
        patch("max.pipelines.weights.hf_utils.validate_hf_repo_access"),
        patch(
            "max.pipelines.weights.hf_utils.generate_local_model_path",
            side_effect=lambda repo_id, revision=None: f"/fake/{repo_id}",
        ),
        patch("huggingface_hub.file_exists", return_value=False),
        patch(
            "max.pipelines.lib.config.model_config.GenerationConfig.from_pretrained",
            side_effect=OSError("placeholder repo"),
        ),
        patch(
            "max.pipelines.lib.config.model_config.load_huggingface_config",
            return_value=MagicMock(architectures=None),
        ),
    ):
        result = CliRunner().invoke(
            cli_export,
            [
                "--model-path",
                "org/model",
                "--output",
                str(tmp_path / "dspark"),
                "--speculative-method",
                "dspark",
                "--num-speculative-tokens",
                "1,3,5",
                "--per-row-verify",
                "--adaptive-speculative-min-batch-size",
                "2",
            ],
        )
    assert result.exit_code == 0, result.output
    assert built, "the per-row DSpark export reaches the build"
    (pipeline_args,) = parsed
    speculative = pipeline_args.speculative
    assert speculative is not None
    assert speculative.speculative_method == "dspark"
    assert speculative.num_speculative_tokens == 5
    assert speculative.per_row_verify is True
    assert speculative.adaptive_verify_widths == (1, 3, 5)
    assert speculative.adaptive_speculative_min_batch_size == 2


def test_engine_config_records_the_verify_facts() -> None:
    config = _pipeline_config(
        sampling=SamplingConfig.model_construct(),
        speculative=SpeculativeConfig.model_construct(
            speculative_method="mtp",
            verify_widths=3,
            per_row_verify=True,
        ),
    )
    # Mixed values, so a swapped field cannot pass.
    facts = SpecGraphFacts(
        verify_takes_prefill_rows=True,
        verify_commits_long_rows=False,
        successor_replay=True,
        watermark_profile="synthid_dual_key",
    )
    engine = pipeline_engine_config(config, _PLAN, verify_facts=facts)
    speculative = engine.speculative
    assert speculative is not None
    assert speculative.verify_takes_prefill_rows
    assert not speculative.verify_commits_long_rows
    assert speculative.successor_replay
    assert speculative.per_row_verify
    assert engine.watermark == EngineWatermarkConfig(profile="synthid_dual_key")


def test_engine_config_records_the_reversed_verify_facts() -> None:
    config = _pipeline_config(
        sampling=SamplingConfig.model_construct(),
        speculative=SpeculativeConfig.model_construct(
            speculative_method="mtp",
            verify_widths=3,
            per_row_verify=False,
        ),
    )
    # The reverse mix, so the two keys cannot be swapped anywhere.
    facts = SpecGraphFacts(
        verify_takes_prefill_rows=False,
        verify_commits_long_rows=True,
        successor_replay=True,
    )
    speculative = pipeline_engine_config(
        config, _PLAN, verify_facts=facts
    ).speculative
    assert speculative is not None
    assert not speculative.verify_takes_prefill_rows
    assert speculative.verify_commits_long_rows
    assert speculative.successor_replay
    assert not speculative.per_row_verify


def test_engine_config_without_verify_facts_reads_all_false() -> None:
    config = _pipeline_config(
        sampling=SamplingConfig.model_construct(),
        speculative=SpeculativeConfig.model_construct(
            speculative_method="mtp", verify_widths=3
        ),
    )
    speculative = pipeline_engine_config(config, _PLAN).speculative
    assert speculative is not None
    assert not speculative.verify_takes_prefill_rows
    assert not speculative.verify_commits_long_rows
    assert not speculative.successor_replay
    assert not speculative.per_row_verify
    assert speculative.synthetic_acceptance_length is None


def _synthetic_config(rate: float | None) -> PipelineConfig:
    return _pipeline_config(
        sampling=SamplingConfig.model_construct(),
        speculative=SpeculativeConfig.model_construct(
            speculative_method="dspark",
            verify_widths=4,
            synthetic_acceptance_rate=rate,
            synthetic_acceptance_schedule="minimum_variance",
        ),
    )


def test_engine_config_records_the_built_synthetic_acceptance_length() -> None:
    facts = SpecGraphFacts(
        verify_takes_prefill_rows=False,
        verify_commits_long_rows=False,
        successor_replay=False,
        synthetic_acceptance_length=3.0,
    )
    speculative = pipeline_engine_config(
        _synthetic_config(0.5), _PLAN, verify_facts=facts
    ).speculative
    assert speculative is not None
    assert speculative.synthetic_acceptance_length == 3.0


@pytest.mark.parametrize(
    "rate, built", [(0.5, None), (None, 3.0)], ids=["unbuilt", "unasked"]
)
def test_a_synthetic_verdict_the_graph_does_not_record_is_refused(
    rate: float | None, built: float | None
) -> None:
    facts = SpecGraphFacts(
        verify_takes_prefill_rows=False,
        verify_commits_long_rows=False,
        successor_replay=False,
        synthetic_acceptance_length=built,
    )
    with pytest.raises(ArtifactError, match="synthetic acceptance length"):
        pipeline_engine_config(
            _synthetic_config(rate), _PLAN, verify_facts=facts
        )


def test_an_artifact_export_refuses_a_synthetic_verdict_beside_a_grammar(
    tmp_path: Path,
) -> None:
    class _Built(Exception):
        pass

    def config(
        structured_output: bool, widths: int | str = 4
    ) -> PipelineConfig:
        return _pipeline_config(
            sampling=SamplingConfig.model_construct(
                enable_structured_output=structured_output
            ),
            speculative=SpeculativeConfig.model_construct(
                speculative_method="dspark",
                verify_widths=widths,
                synthetic_acceptance_rate=0.5,
            ),
        )

    def mask_padding(
        pipeline_config: PipelineConfig, task: PipelineTask
    ) -> PipelineConfig:
        sampling = SamplingConfig.model_construct(enable_structured_output=True)
        return pipeline_config.model_copy(update={"sampling": sampling})

    registry = export_module.PIPELINE_REGISTRY
    with (
        patch.object(
            ModelManifest,
            "main_architecture_name",
            new_callable=PropertyMock,
            return_value="LlamaForCausalLM",
        ),
        patch.object(
            registry,
            "retrieve_pipeline_task",
            return_value=PipelineTask.TEXT_GENERATION,
        ),
        patch.object(export_module, "_with_padding_masked", lambda c, t: c),
        patch.object(registry, "architecture_for_config", side_effect=_Built),
    ):
        with pytest.raises(ArtifactError, match="grammar bitmask"):
            export_module.export_pipeline(config(True), tmp_path / "pipeline")
        # Without a grammar the same export goes on to the build.
        with pytest.raises(_Built):
            export_module.export_pipeline(config(False), tmp_path / "pipeline")
        with pytest.raises(ArtifactError, match="adaptive"):
            export_module.export_pipeline(
                config(False, widths="1,3,4"), tmp_path / "pipeline"
            )
        # A padded lm_head turns the bitmask on before the build.
        with (
            patch.object(export_module, "_with_padding_masked", mask_padding),
            pytest.raises(ArtifactError, match="padding rows"),
        ):
            export_module.export_pipeline(config(False), tmp_path / "pipeline")


def _serialized_speculative(per_row_verify: bool | None) -> dict[str, object]:
    """Serializes the engine config's speculative section of a pipeline.

    The config asks for ``per_row_verify`` when it is not ``None``; ``None``
    leaves the flag at its default, not set by name.
    """
    fields: _SpecConfigFields = {
        "speculative_method": "mtp",
        "num_speculative_tokens": 3,
    }
    if per_row_verify is not None:
        fields["per_row_verify"] = per_row_verify
    config = _pipeline_config(
        sampling=SamplingConfig.model_construct(),
        speculative=SpeculativeConfig(**fields),
    )
    section = pipeline_engine_config(config, _PLAN).__serialize__()[
        "speculative"
    ]
    assert isinstance(section, dict)
    return section


def test_the_engine_config_ships_the_per_row_marker_only_when_set() -> None:
    """The marker ships when the pipeline verifies a per-row prefix. Older
    strict readers reject an unknown key, so the key stays absent when the
    flag is unset or merely off."""
    assert _serialized_speculative(True)["per_row_verify"] is True
    assert "per_row_verify" not in _serialized_speculative(None)
    assert _serialized_speculative(False) == _serialized_speculative(None)


def test_the_engine_config_demands_a_separate_drafter_checkpoint() -> None:
    """The sidecar records a drafter that ships as its own checkpoint, so
    the engine refuses to boot the artifact without that checkpoint."""
    config = _pipeline_config(
        sampling=SamplingConfig.model_construct(),
        speculative=SpeculativeConfig.model_construct(
            speculative_method="dspine", verify_widths=3
        ),
    )
    facts = SpecGraphFacts(False, False, False, drafter_checkpoint=True)
    engine = pipeline_engine_config(config, _PLAN, verify_facts=facts)
    serialized = engine.__serialize__()["speculative"]
    assert isinstance(serialized, dict)
    assert serialized["drafter_checkpoint"] is True


def test_the_engine_config_leaves_the_drafter_key_out_by_default() -> None:
    """The drafter key ships only when the drafter has its own checkpoint:
    older strict readers reject an unknown key, so a default export's JSON
    stays byte-identical."""
    assert "drafter_checkpoint" not in _serialized_speculative(None)


def test_verify_facts_read_the_spec_pipeline_model() -> None:
    class _SpecModel(SpecDecodePipelineModel):
        export_synthetic_acceptance_length = 3.0

        def __init__(self, watermark: bool = False) -> None:
            self.pipeline_config = _pipeline_config(
                sampling=SamplingConfig.model_construct(),
                speculative=SpeculativeConfig.model_construct(
                    speculative_method="dspine", watermark=watermark
                ),
            )

        @property
        def verify_takes_prefill_rows(self) -> bool:
            return True

        @property
        def verify_commits_long_rows(self) -> bool:
            return False

        @property
        def successor_replay(self) -> bool:
            return True

    class _SpecPipeline(TextGenerationPipelineInterface[Any]):
        _pipeline_model = _SpecModel()

        @property
        def max_batch_size(self) -> int:
            return 1

        @property
        def kv_manager(self) -> Any:
            raise NotImplementedError

        @property
        def pipeline_config(self) -> Any:
            raise NotImplementedError

        @property
        def tokenizer(self) -> Any:
            raise NotImplementedError

        def execute(self, inputs: Any) -> Any:
            raise NotImplementedError

        def release(self, request_id: Any) -> None:
            raise NotImplementedError

    class _PlainPipeline(TextGenerationPipelineInterface[Any]):
        _pipeline_model = cast(PipelineModelWithKVCache[Any], object())

        @property
        def max_batch_size(self) -> int:
            return 1

        @property
        def kv_manager(self) -> Any:
            raise NotImplementedError

        @property
        def pipeline_config(self) -> Any:
            raise NotImplementedError

        @property
        def tokenizer(self) -> Any:
            raise NotImplementedError

        def execute(self, inputs: Any) -> Any:
            raise NotImplementedError

        def release(self, request_id: Any) -> None:
            raise NotImplementedError

    with patch.object(
        export_module,
        "method_has_separate_checkpoint_drafter",
        return_value=True,
    ) as separate:
        assert _verify_facts(_SpecPipeline()) == SpecGraphFacts(
            verify_takes_prefill_rows=True,
            verify_commits_long_rows=False,
            successor_replay=True,
            drafter_checkpoint=True,
            synthetic_acceptance_length=3.0,
        )
    separate.assert_called_once_with("dspine")
    # A watermarked export records the profile its target's adapter names.
    watermarked = _SpecModel(watermark=True)
    watermarked.__dict__["pairing"] = _fake(adapter_arch="target")
    with patch.object(
        spec_adapters, "watermark", return_value=_fake(profile="test")
    ) as lookup:
        assert watermarked.watermark_profile == "test"
    lookup.assert_called_once_with("target", "dspine")
    # A pipeline whose model is not a fused spec-decode one has no facts.
    assert _verify_facts(_PlainPipeline()) is None

    # A fused model built outside SpecDecodePipelineModel states its own.
    stated = SpecGraphFacts(
        verify_takes_prefill_rows=True,
        verify_commits_long_rows=False,
        successor_replay=False,
    )

    class _StatedModel:
        export_verify_facts = stated

    class _StatedPipeline(_PlainPipeline):
        _pipeline_model = cast(PipelineModelWithKVCache[Any], _StatedModel())

    assert _verify_facts(_StatedPipeline()) == stated


def _mha(num_layers: int, window_size: int | None = None) -> MHAKVCacheParams:
    return MHAKVCacheParams(
        dtype=DType.bfloat16,
        n_kv_heads=4,
        head_dim=64,
        num_layers=num_layers,
        devices=[DeviceRef.CPU()],
        window_size=window_size,
    )


def test_a_rebuilt_window_records_how_a_hit_rebuilds_it(
    tmp_path: Path,
) -> None:
    window = replace(_mha(2, window_size=256), request_private=True)
    draft = replace(_mha(1, window_size=256), replayed_window=True)
    layout = pipeline_kv_cache(
        MultiKVCacheParams.from_params(
            {"swa": window, "full": _mha(2), "draft": draft}
        )
    )
    assert [
        (leaf.group, leaf.request_private, leaf.replayed_window)
        for cache in layout.caches
        for leaf in cache.leaves
    ] == [
        ("sliding_window", True, False),
        ("full", False, False),
        ("sliding_window", False, True),
    ]
    dest = serialize(ModelArtifact(kv_cache=layout), tmp_path / "a")
    caches = json.loads((dest / "artifact.json").read_text())["kv_cache"][
        "caches"
    ]
    flags = [
        (leaf.get("request_private"), leaf.get("replayed_window"))
        for leaf in (cache["leaves"][0] for cache in caches)
    ]
    assert flags == [(True, None), (None, None), (None, True)]
    assert deserialize(dest).kv_cache == layout


def test_a_spec_tree_names_its_target_leaves_as_the_target_does() -> None:
    target = MultiKVCacheParams.from_params(
        {"swa": _mha(2, window_size=256), "full": _mha(2)}
    )
    spec = MultiKVCacheParams.from_params({"target": target, "draft": _mha(1)})

    def leaf_ids(layout: KVCacheLayout) -> list[str]:
        return [
            leaf.leaf_id for cache in layout.caches for leaf in cache.leaves
        ]

    layout = pipeline_kv_cache(spec)
    assert [cache.name for cache in layout.caches] == [
        "target.swa",
        "target.full",
        "draft",
    ]
    draft = MultiKVCacheParams.from_params({"draft": _mha(1)})
    assert leaf_ids(layout) == [
        *leaf_ids(pipeline_kv_cache(target)),
        *leaf_ids(pipeline_kv_cache(draft)),
    ]


def test_only_a_window_cache_is_request_private() -> None:
    with pytest.raises(ValueError, match="Only a window cache"):
        replace(_mha(2), request_private=True)


def test_mha_graph_geometry_survives_export(tmp_path: Path) -> None:
    legacy = _mha(1)
    draft = replace(legacy, num_q_heads=128, attention_mask_window=2048)
    layout = pipeline_kv_cache(
        MultiKVCacheParams.from_params({"draft": draft, "legacy": legacy})
    )
    dest = serialize(ModelArtifact(kv_cache=layout), tmp_path / "a")
    opted, old = json.loads((dest / "artifact.json").read_text())["kv_cache"][
        "caches"
    ]
    assert (opted["num_q_heads"], opted["attention_mask_window"]) == (128, 2048)
    assert opted["window_size"] is None
    assert "num_q_heads" not in old and "attention_mask_window" not in old
    decoded = deserialize(dest).kv_cache
    assert decoded is not None
    masked, plain = decoded.caches
    assert isinstance(masked, MHAKVCache) and isinstance(plain, MHAKVCache)
    assert (masked.num_q_heads, masked.attention_mask_window) == (128, 2048)
    assert masked.window_size is None
    assert plain.num_q_heads is None and plain.attention_mask_window is None


@pytest.mark.parametrize(
    "kind,field,value",
    [("msa", "num_q_heads", 128), ("msa_index", "attention_mask_window", None)],
)
def test_sparse_records_reject_mha_fields(
    kind: str, field: str, value: int | None
) -> None:
    layout = pipeline_kv_cache(_mha(1))
    raw = json.loads(json.dumps(layout.__serialize__()))
    record = raw["caches"][0]
    record["kind"] = kind
    assert KVCacheLayout.__deserialize__(raw).caches[0].kind == kind
    record[field] = value
    with pytest.raises(ArtifactError, match=field):
        KVCacheLayout.__deserialize__(raw)


@pytest.mark.parametrize("cls", [MSAKVCache, MSAIndexKVCache])
def test_sparse_writer_rejects_mha_geometry(cls: type[MHAKVCache]) -> None:
    leaf = pipeline_kv_cache(_mha(1)).caches[0]
    assert isinstance(leaf, MHAKVCache)
    sparse = cls(**(vars(leaf) | {"num_q_heads": 128}))
    with pytest.raises(ArtifactError, match="num_q_heads"):
        KVCacheLayout(page_size=128, caches=(sparse,)).__serialize__()


def test_kv_cache_records_every_cache_in_graph_order() -> None:
    quantized = MHAKVCacheParams(
        dtype=DType.float8_e4m3fn,
        n_kv_heads=4,
        head_dim=64,
        num_layers=1,
        devices=[DeviceRef.CPU()],
        kvcache_quant_config=KVCacheQuantizationConfig(
            scale_dtype=DType.float8_e8m0fnu, quantization_granularity=32
        ),
    )
    sparse = MSAKVCacheParams(
        dtype=DType.bfloat16,
        n_kv_heads=4,
        head_dim=64,
        num_layers=1,
        devices=[DeviceRef.CPU()],
    )
    index = MSAIndexKVCacheParams(
        dtype=DType.bfloat16,
        n_kv_heads=1,
        head_dim=128,
        num_layers=1,
        devices=[DeviceRef.CPU()],
        allow_kv_head_replication=True,
        stride_alignment=512,
    )
    mla = MLAKVCacheParams(
        dtype=DType.bfloat16,
        head_dim=576,
        num_layers=1,
        devices=[DeviceRef.CPU()],
        num_q_heads=16,
        sparse_indices_stride=64,
    )
    state = RecurrentStateParams(
        devices=[DeviceRef.CPU()],
        regions=(
            RecurrentStateRegion(
                leaf_id="conv",
                num_layers=2,
                row_shape=(64, 3),
                dtype=DType.bfloat16,
            ),
        ),
    )
    params = MultiKVCacheParams.from_params(
        {
            "attention": MultiKVCacheParams.from_params(
                {
                    "sliding_attention": _mha(5, window_size=1024),
                    "full_attention": quantized,
                }
            ),
            "sparse": sparse,
            "indexer": index,
            "latent": mla,
            "state": state,
        }
    )
    layout = pipeline_kv_cache(params)
    assert layout.page_size == 128
    assert [(cache.name, cache.kind) for cache in layout.caches] == [
        ("attention.sliding_attention", "mha"),
        ("attention.full_attention", "mha"),
        ("sparse", "msa"),
        ("indexer", "msa_index"),
        ("latent", "mla"),
        ("state", "recurrent"),
    ]
    sliding_id = "attention.sliding_attention.sliding_window_group(1024)"
    assert layout.caches[0] == MHAKVCache(
        name="attention.sliding_attention",
        dtype=DType.bfloat16,
        num_layers=5,
        n_kv_heads=4,
        head_dim=64,
        v_head_dim=None,
        window_size=1024,
        allow_kv_head_replication=False,
        slots_per_page=128,
        stride_alignment=None,
        scratch=False,
        kvcache_quant_config=None,
        speculative_method=None,
        num_draft_tokens=0,
        leaves=(
            KVPoolLeaf(
                leaf_id=sliding_id,
                group="sliding_window",
                window_size=1024,
                bytes_per_page=params.leaves()[sliding_id].bytes_per_page,
                stride_alignment=None,
            ),
        ),
        # What the params' own descriptor sets, and nothing else.
        dispatch=CacheDispatch(
            kind="mha",
            num_kv_heads=4,
            head_dim=64,
            page_size=128,
            window_size=1024,
            # A BF16 cache.
            kv_dtype=0,
        ),
    )
    full = layout.caches[1]
    assert isinstance(full, MHAKVCache)
    assert (full.dtype, full.kvcache_quant_config) == (
        DType.float8_e4m3fn,
        KVCacheQuantization(
            scale_dtype=DType.float8_e8m0fnu,
            quantization_granularity=32,
            fp8_tail_dim=0,
        ),
    )

    def full_leaf(path: str) -> KVPoolLeaf:
        leaf_id = f"{path}.full_group"
        region = params.leaves()[leaf_id]
        return KVPoolLeaf(
            leaf_id=leaf_id,
            group="full",
            window_size=None,
            bytes_per_page=region.bytes_per_page,
            stride_alignment=region.stride_alignment,
        )

    assert layout.caches[3] == MSAIndexKVCache(
        name="indexer",
        dtype=DType.bfloat16,
        num_layers=1,
        n_kv_heads=1,
        head_dim=128,
        v_head_dim=None,
        window_size=None,
        allow_kv_head_replication=True,
        slots_per_page=128,
        stride_alignment=512,
        scratch=False,
        kvcache_quant_config=None,
        speculative_method=None,
        num_draft_tokens=0,
        leaves=(full_leaf("indexer"),),
        dispatch=CacheDispatch(kind="msa_index"),
    )
    assert layout.caches[4] == MLAKVCache(
        name="latent",
        dtype=DType.bfloat16,
        num_layers=1,
        num_q_heads=16,
        head_dim=576,
        v_head_dim=None,
        window_size=None,
        slots_per_page=128,
        sparse_indices_stride=64,
        stride_alignment=None,
        scratch=False,
        kvcache_quant_config=None,
        speculative_method=None,
        num_draft_tokens=0,
        leaves=(full_leaf("latent"),),
        # An unscaled BF16 latent.
        sparse_kv_form="plain",
        dispatch=CacheDispatch(
            kind="mla",
            num_q_heads=16,
            head_dim=576,
            page_size=128,
            sparse_indices_stride=64,
            # Not FP8, the plain sparse form, and a fixed top-k.
            kv_dtype=0,
            kv_form=0,
            flags=2,
        ),
    )
    assert layout.caches[5] == RecurrentStateCache(
        name="state",
        regions=(
            StateRegion(
                leaf_id="conv",
                num_layers=2,
                row_shape=(64, 3),
                dtype=DType.bfloat16,
                scratch=False,
                checkpoint=CheckpointNone(),
            ),
        ),
        leaves=(
            KVPoolLeaf(
                leaf_id="conv",
                group="recurrent",
                window_size=None,
                bytes_per_page=2 * 64 * 3 * 2,
                stride_alignment=None,
            ),
        ),
        checkpoint_slots=0,
    )


class _CustomKVCacheParams(MHAKVCacheParams):
    pass


def test_kv_cache_refuses_a_cache_type_it_does_not_record() -> None:
    custom = _CustomKVCacheParams(
        dtype=DType.bfloat16,
        n_kv_heads=4,
        head_dim=64,
        num_layers=1,
        devices=[DeviceRef.CPU()],
    )
    params = MultiKVCacheParams.from_params({"custom": custom})
    with pytest.raises(ArtifactError, match="_CustomKVCacheParams"):
        pipeline_kv_cache(params)


def _dcp_latent(degree: int = 4) -> MLAKVCacheParams:
    return MLAKVCacheParams(
        dtype=DType.bfloat16,
        head_dim=576,
        num_layers=1,
        devices=[DeviceRef.GPU(i) for i in range(8)],
        num_q_heads=64,
        context_parallel=KVCacheContextParallel(degree=degree, interleave=128),
    )


def test_kv_cache_records_how_a_cache_splits_positions() -> None:
    unsplit = MHAKVCacheParams(
        dtype=DType.bfloat16,
        n_kv_heads=8,
        head_dim=64,
        num_layers=1,
        devices=[DeviceRef.GPU(i) for i in range(8)],
    )
    params = MultiKVCacheParams.from_params(
        {"latent": _dcp_latent(), "plain": unsplit}
    )
    latent, plain = pipeline_kv_cache(params).caches
    assert isinstance(latent, MLAKVCache) and isinstance(plain, MHAKVCache)
    assert latent.context_parallel == ContextParallel(degree=4, interleave=128)
    assert plain.context_parallel is None


@pytest.mark.parametrize("degree", [1, 3])
def test_a_context_parallel_degree_must_split_a_replica(degree: int) -> None:
    with pytest.raises(ValueError, match="context parallel degree"):
        _dcp_latent(degree)


def _pcp_config(
    prefill_context_parallel: bool, decode_context_parallel_degree: int = 1
) -> PipelineConfig:
    config = _pipeline_config(sampling=SamplingConfig.model_construct())
    model = config.model.model_copy(
        update={
            "prefill_context_parallel": prefill_context_parallel,
            "decode_context_parallel_degree": decode_context_parallel_degree,
        }
    )
    return config.model_copy(update={"models": ModelManifest({"main": model})})


def test_engine_config_records_prefill_context_parallel_over_split_caches() -> (
    None
):
    split = pipeline_kv_cache(_dcp_latent())
    unsplit = KVCacheLayout(page_size=128, caches=())
    assert _prefill_context_parallel(
        _pcp_config(True), split
    ) == EnginePrefillContextParallel(
        min_step_tokens=7168, min_rows_per_request=8, max_batch_context=262144
    )
    # An architecture that splits no cache builds no PCP path.
    assert _prefill_context_parallel(_pcp_config(True), unsplit) is None
    assert _prefill_context_parallel(_pcp_config(False), split) is None
    assert _prefill_context_parallel(_pcp_config(True), None) is None


@pytest.mark.parametrize(
    ("config", "warns"),
    [
        (_pcp_config(False, decode_context_parallel_degree=4), True),
        (_pcp_config(True), True),
        (_pcp_config(False), False),
    ],
)
def test_export_warns_when_no_cache_splits_the_positions_asked_for(
    config: PipelineConfig, warns: bool, caplog: pytest.LogCaptureFixture
) -> None:
    unsplit = KVCacheLayout(page_size=128, caches=())
    _warn_unhonored_context_parallel(config, "LlamaForCausalLM", unsplit)
    assert ("ignores the context parallel flags" in caplog.text) == warns
    caplog.clear()
    _warn_unhonored_context_parallel(
        config, "GlmMoeDsaForCausalLM", pipeline_kv_cache(_dcp_latent())
    )
    assert "ignores the context parallel flags" not in caplog.text


def _sparse_latent(**changes: Any) -> MLAKVCacheParams:
    latent = MLAKVCacheParams(
        dtype=DType.float8_e4m3fn,
        head_dim=576,
        num_layers=2,
        devices=[DeviceRef.GPU(i) for i in range(8)],
        num_q_heads=64,
        sparse_indices_stride=2048,
    )
    return replace(latent, **changes)


def test_a_sparse_offload_latent_marks_only_its_value_leaf(
    tmp_path: Path,
) -> None:
    indexer = _sparse_latent(head_dim=128)
    layout = pipeline_kv_cache(
        MultiKVCacheParams.from_params(
            {"mla": _sparse_latent(sparse_offload=True), "indexer": indexer}
        )
    )
    assert [
        (cache.name, leaf.sparse_offload)
        for cache in layout.caches
        for leaf in cache.leaves
    ] == [("mla", True), ("indexer", False)]
    dest = serialize(ModelArtifact(kv_cache=layout), tmp_path / "a")
    caches = json.loads((dest / "artifact.json").read_text())["kv_cache"][
        "caches"
    ]
    flags = [cache["leaves"][0].get("sparse_offload") for cache in caches]
    assert flags == [True, None]
    assert deserialize(dest).kv_cache == layout


@pytest.mark.parametrize(
    "changes",
    [
        {"sparse_indices_stride": None},
        {"context_parallel": KVCacheContextParallel(degree=8, interleave=128)},
    ],
)
def test_only_a_sparse_unsplit_latent_offloads(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="offload pages to a host mirror"):
        _sparse_latent(sparse_offload=True, **changes)


def _decider_export(
    checkpoint: Path,
    *,
    speculative: SpeculativeConfig | None = None,
    enable_variable_logits: bool = False,
    sample_on_host: bool = False,
    pipeline_stage: PipelineStage | None = None,
) -> PipelineConfig:
    """An export's config for a checkpoint that ships decider_config.json."""
    (checkpoint / "decider_config.json").write_text("{}")
    config = _pipeline_config(
        sampling=SamplingConfig.model_construct(
            enable_variable_logits=enable_variable_logits,
            sample_on_host=sample_on_host,
        ),
        speculative=speculative,
        model_path=str(checkpoint),
    )
    # As the partition sets each stage's on its copy of the model config.
    config.model._pipeline_stage = pipeline_stage
    return config.model_copy(update={"artifact_export": True})


def test_a_decider_export_records_a_label_scoring_sampler(
    tmp_path: Path,
) -> None:
    config = _decider_export(tmp_path)
    assert scores_labels(config)
    _check_label_scoring(config)
    engine = pipeline_engine_config(config, _PLAN, label_scores=True)
    assert engine.sampling == EngineSamplingConfig(
        needs_bitmask_constraints=False,
        enable_variable_logits=False,
        enable_penalties=False,
        enable_min_tokens=False,
        label_scores=True,
    )


@pytest.mark.parametrize(
    "refused",
    [
        {
            "speculative": SpeculativeConfig.model_construct(
                speculative_method="mtp"
            )
        },
        {"pipeline_stage": PipelineStage(1, 2, range(2, 4))},
        {"enable_variable_logits": True},
        {"sample_on_host": True},
    ],
    ids=["speculative", "pipeline_stage", "variable_logits", "host"],
)
def test_a_decider_export_without_a_last_logits_row_is_refused(
    tmp_path: Path, refused: dict[str, Any]
) -> None:
    with pytest.raises(ArtifactError, match="sampling on the host does not"):
        _check_label_scoring(_decider_export(tmp_path, **refused))


def _hisparse_config(hisparse_offload: bool) -> PipelineConfig:
    config = _pipeline_config(sampling=SamplingConfig.model_construct())
    model = config.model.model_copy(
        update={
            "kv_cache": config.model.kv_cache.model_copy(
                update={"hisparse_offload": hisparse_offload}
            )
        }
    )
    return config.model_copy(update={"models": ModelManifest({"main": model})})


def test_a_hisparse_export_refuses_an_architecture_without_a_mirror() -> None:
    resident = pipeline_kv_cache(_sparse_latent())
    offloaded = pipeline_kv_cache(_sparse_latent(sparse_offload=True))
    with pytest.raises(
        ArtifactError, match="--hisparse-offload asks for a host"
    ):
        _check_hisparse_offload(
            _hisparse_config(True), "LlamaForCausalLM", resident
        )
    with pytest.raises(
        ArtifactError, match="--hisparse-offload asks for a host"
    ):
        _check_hisparse_offload(
            _hisparse_config(True), "LlamaForCausalLM", None
        )
    _check_hisparse_offload(
        _hisparse_config(True), "GlmMoeDsaForCausalLM", offloaded
    )
    _check_hisparse_offload(
        _hisparse_config(False), "GlmMoeDsaForCausalLM", resident
    )


def _fused_bounds_processor(
    target: SimpleNamespace, *, per_row_verify: bool = False
) -> _BatchProcessor:
    config = _fake(
        speculative=SpeculativeConfig.model_construct(
            speculative_method="mtp",
            verify_widths=3,
            per_row_verify=per_row_verify,
        ),
        model=_fake(
            data_parallel_degree=1,
            huggingface_config=_fake(
                get_text_config=lambda: _fake(vocab_size=64)
            ),
        ),
    )
    runtime = BatchProcessorRuntime(
        pipeline_config=config,
        devices=[],
        logit_row_kind=LogitRows.VERIFY,
        taps=(),
        max_batch_size=4,
        max_seq_len=256,
        max_batch_input_tokens=64,
    )
    processor = object.__new__(_BatchProcessor)
    processor.runtime = runtime
    processor.__dict__["_target_batching"] = target
    processor.bind_input_tree(OrderedDict())
    return processor


def test_fused_export_bounds_include_the_targets_model_specific_dims() -> None:
    target = _fake(max_dims=Mock(return_value={"model_rows": 37}))
    processor = _fused_bounds_processor(target)
    kv = _fake(page_size=128, num_draft_tokens=3)
    model = _fake(batch_processor=processor, kv_params=kv)
    layout = as_layout(
        TensorType(
            DType.float32,
            ["merged_total_seq_len", "model_rows"],
            device=DeviceRef.CPU(),
        )
    )
    decoder = _fake(in_layouts=[layout])
    assert batch_processor_dims(model, decoder) == BatchProcessorDims(
        {"merged_total_seq_len": 76, "model_rows": 37}, LogitRows.VERIFY
    )
    target.max_dims.assert_called_once_with(["model_rows"], kv)


@pytest.mark.parametrize(
    ("per_row_verify", "expected"), [(False, 76), (True, 80)]
)
def test_spec_decode_max_dims_bounds_merged_rows_marker(
    per_row_verify: bool, expected: int
) -> None:
    processor = _fused_bounds_processor(_fake(), per_row_verify=per_row_verify)
    kv = _fake(page_size=128, num_draft_tokens=3)
    model = _fake(batch_processor=processor, kv_params=kv)
    decoder = _fake(
        in_layouts=[
            as_layout(TensorType(DType.uint8, [dim], device=DeviceRef.CPU()))
            for dim in ("merged_seq_len", "merged_total_seq_len")
        ]
    )
    assert batch_processor_dims(model, decoder) == BatchProcessorDims(
        {"merged_seq_len": expected, "merged_total_seq_len": expected},
        LogitRows.VERIFY,
    )


def test_fused_export_bounds_a_renamed_dim_as_the_drivers_dim() -> None:
    target = _fake(max_dims=Mock(side_effect=AssertionError("not asked")))
    processor = _fused_bounds_processor(target)
    processor.dim_names = {"traced_seq_len": "merged_total_seq_len"}
    kv = _fake(page_size=128, num_draft_tokens=3)
    model = _fake(batch_processor=processor, kv_params=kv)
    layout = as_layout(
        TensorType(DType.float32, ["traced_seq_len"], device=DeviceRef.CPU())
    )
    decoder = _fake(in_layouts=[layout])
    assert batch_processor_dims(model, decoder) == BatchProcessorDims(
        {"traced_seq_len": 76}, LogitRows.VERIFY
    )


def test_fused_export_preserves_the_targets_unbounded_dim_error() -> None:
    target = _fake(
        max_dims=Mock(side_effect=ValueError("target cannot bound model_rows"))
    )
    processor = _fused_bounds_processor(target)
    model = _fake(batch_processor=processor, kv_params=_fake(page_size=128))
    decoder = _fake(
        in_layouts=[
            as_layout(
                TensorType(
                    DType.float32, ["model_rows"], device=DeviceRef.CPU()
                )
            )
        ]
    )
    with pytest.raises(ValueError, match="target cannot bound model_rows"):
        batch_processor_dims(model, decoder)


class _NamedInputs(ModuleV3[[Mapping[str, Tensor]], Tensor]):
    """Returns its named tokens, as a graph that takes one input tree."""

    def forward(self, inputs: Mapping[str, Tensor]) -> Tensor:
        return inputs["tokens"]


def _traced_driver_call(
    input_tree: Mapping[str, object] | None, signal_index: int
) -> _DriverCall:
    call = _DriverCall(
        driver=_fake(input_spec=_fake(signal_buffer_index=signal_index)),
        target_arch="target",
        method="mtp",
        target_config=None,
        kv_params=Mock(),
        primary="",
        penalties=(),
        input_types=(),
        boundary_types=(),
    )
    call.__dict__["input_tree"] = input_tree
    return call


def _traced_modules() -> _Modules:
    return _Modules(
        target=_fake(),
        target_config=None,
        draft=_fake(),
        draft_config=None,
        tap=_TAP,
        weights={},
    )


def _traced_spec_model(
    monkeypatch: pytest.MonkeyPatch, config: object
) -> _SpecDecodeModuleV3PipelineModel:
    model = object.__new__(_SpecDecodeModuleV3PipelineModel)
    monkeypatch.setattr(model, "arch_config_as", Mock(return_value=config))
    model.__dict__["pairing"] = _fake(adapter_arch="target")
    model.compiled_modules = {}
    return model


def test_a_traced_spec_graph_records_what_an_export_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    signal_index = 1
    call = _traced_driver_call(OrderedDict(tokens=Mock()), signal_index)
    rows = TensorType(DType.int64, ["rows"], device=DeviceRef.CPU())
    limits = StepLimits(one_row_tokens=128, rows_by_row_tokens={1: 4})
    traced = _fake(
        module=_NamedInputs(),
        input_tree=OrderedDict(tokens=rows),
        step_limits=limits,
        host_inputs=frozenset({0}),
        dim_names={"rows": "batch_size"},
    )
    trace = spec_adapters.SpecGraphTrace(
        context=nullcontext,
        trace=Mock(return_value=traced),
        tile_based_fusion=True,
        k_major_matmul_weights=False,
    )
    engine_model = Mock()
    staged: dict[str, Graph] = {}
    options: list[dict[str, object]] = []

    def stage(
        session: object, specs: Mapping[str, GraphSpec], **kwargs: object
    ) -> dict[str, object]:
        # Stages each graph as a compile would, without compiling it.
        staged.update({role: spec.trace() for role, spec in specs.items()})
        options.append(kwargs)
        return {GraphRole.SPEC_DECODER: _fake(engine_model=engine_model)}

    monkeypatch.setattr(spec_decode_module, "compile_and_init_graphs", stage)
    monkeypatch.setattr(
        spec_decode_module, "_cast_to_parameter_dtypes", Mock(return_value={})
    )
    monkeypatch.setattr(
        spec_decode_module, "_graph_name", Mock(return_value="traced")
    )
    config = _fake(input_spec=None)
    model = _traced_spec_model(monkeypatch, config)
    batching = Mock(spec=_BatchProcessor)
    model._batch_processor = batching
    module = _fake(driver_call=Mock(return_value=call))

    modules = _traced_modules()
    assert model._load_traced(Mock(), modules, module, trace) is engine_model
    assert options == [
        {"tile_based_fusion": True, "k_major_matmul_weights": False}
    ]
    assert [value.type for value in staged[GraphRole.SPEC_DECODER].inputs] == [
        rows
    ]
    assert model.step_limits is limits
    assert config.input_spec.signal_buffer_index == signal_index
    assert batching.dim_names == {"rows": "batch_size"}
    assert model._host_inputs == frozenset({0})


def test_a_traced_spec_graph_needs_named_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trace = spec_adapters.SpecGraphTrace(
        context=nullcontext,
        trace=Mock(side_effect=AssertionError("not traced")),
    )
    model = _traced_spec_model(monkeypatch, _fake(input_spec=None))
    call = _traced_driver_call(None, signal_index=0)
    module = _fake(driver_call=Mock(return_value=call))
    modules = _traced_modules()
    with pytest.raises(ValueError, match="every input named by group"):
        model._load_traced(Mock(), modules, module, trace)


@pytest.mark.parametrize(
    ("owns", "index", "expected"),
    [
        (True, 2, frozenset({0, 1, 4, 5})),
        (False, 2, frozenset({0, 1, 2, 3})),
        (True, None, frozenset({0, 1, 2, 3})),
    ],
)
def test_spec_inputs_map_declared_positions_past_signal_buffers(
    owns: bool, index: int | None, expected: frozenset[int]
) -> None:
    spec = SpecDecodeInputTypeSpec(
        devices=[DeviceRef.CPU()],
        distributed=False,
        trace_owns_signal_buffers=owns,
        signal_buffer_index=index,
    )
    inputs = _Inputs(
        tokens=Mock(),
        input_row_offsets=Mock(),
        return_n_logits=Mock(),
        signal_buffers=[Mock(), Mock()],
        spec=spec,
    )
    assert inputs.buffer_positions(frozenset({0, 1, 2, 3})) == expected


def _safetensors(
    path: Path, tensors: Mapping[str, tuple[str, list[int]]]
) -> Path:
    """Writes a safetensors file of one-byte zero-filled tensors."""
    header: dict[str, Any] = {}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        size = math.prod(shape)
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + size],
        }
        offset += size
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(offset))
    return path


def _census_config(
    target: list[Path], draft: list[Path] | None = None
) -> PipelineConfig:
    def model(paths: list[Path]) -> SimpleNamespace:
        return SimpleNamespace(resolved_weight_paths=lambda: paths)

    return cast(
        PipelineConfig,
        SimpleNamespace(
            model=model(target),
            draft_model=model(draft) if draft is not None else None,
        ),
    )


def _naming(*roles: CheckpointRole) -> WeightNaming:
    return WeightNaming(
        {"decoder": [WeightEntry(role, WeightTransform([])) for role in roles]}
    )


def _layer_named(layer: int) -> WeightEntry:
    return WeightEntry(
        CheckpointRole.TARGET,
        WeightTransform([WeightRenaming(rf"^layers\.{layer}\.", "layers.0.")]),
    )


def test_the_last_stage_gives_the_artifact_its_row_kind() -> None:
    """A self-drafting last stage verifies while the stages before it keep
    the default kind."""
    builds: Any = [
        SimpleNamespace(dims=BatchProcessorDims({"rows": rows}, kind))
        for rows, kind in ((8, LogitRows.LAST), (4, LogitRows.VERIFY))
    ]
    assert export_module._merged_dims(builds) == BatchProcessorDims(
        {"rows": 8}, LogitRows.VERIFY
    )


def test_builds_without_dims_record_none() -> None:
    builds: Any = [SimpleNamespace(dims=None), SimpleNamespace(dims=None)]
    assert export_module._merged_dims(builds) is None


def test_stages_that_name_a_role_their_own_way_name_it_per_stage() -> None:
    sampler = WeightEntry(CheckpointRole.TARGET, WeightTransform([]))
    builds: Any = [
        SimpleNamespace(naming={"decoder": [_layer_named(0)]}),
        SimpleNamespace(
            naming={"decoder": [_layer_named(4)], "sampler": [sampler]}
        ),
    ]
    assert export_module._weight_naming(builds) == WeightNaming(
        {"sampler": [sampler]},
        {"decoder": [[_layer_named(0)], [_layer_named(4)]]},
    )


def test_stages_that_name_a_role_one_way_name_it_once() -> None:
    builds: Any = [SimpleNamespace(naming={"decoder": [_layer_named(0)]})] * 2
    assert export_module._weight_naming(builds) == WeightNaming(
        {"decoder": [_layer_named(0)]}
    )
    nothing: Any = [SimpleNamespace(naming={})]
    assert export_module._weight_naming(nothing) is None


def test_weight_census_records_the_targets_headers(tmp_path: Path) -> None:
    """The census holds every tensor of the target's files, by header."""
    files = [
        _safetensors(tmp_path / "a.safetensors", {"w": ("BF16", [4, 2])}),
        _safetensors(tmp_path / "b.safetensors", {"b": ("F32", [2])}),
    ]
    census = pipeline_weight_census(
        _census_config(files), _naming(CheckpointRole.TARGET)
    )
    assert census is not None
    assert list(census.checkpoints) == [CheckpointRole.TARGET]
    assert census.checkpoints[CheckpointRole.TARGET].tensors == {
        "w": TensorRecord("BF16", (4, 2)),
        "b": TensorRecord("F32", (2,)),
    }


def test_weight_census_leaves_out_the_files_in_subdirectories(
    tmp_path: Path,
) -> None:
    """Files below the checkpoint's directory are not the target's.

    A repo can ship a drafter and an audio tokenizer in subdirectories, which
    the weight discovery returns with the target's files. A serving engine
    reads only the directory's own files, so the census holds only those.
    """
    (tmp_path / "dflash").mkdir()
    (tmp_path / "audio_tokenizer").mkdir()
    files = [
        _safetensors(tmp_path / "model.safetensors", {"w": ("BF16", [4])}),
        _safetensors(
            tmp_path / "dflash" / "model.safetensors", {"fc": ("BF16", [2])}
        ),
        _safetensors(
            tmp_path / "audio_tokenizer" / "model.safetensors",
            {"decoder.conv.weight": ("F32", [2])},
        ),
    ]
    census = pipeline_weight_census(
        _census_config(files), _naming(CheckpointRole.TARGET)
    )
    assert census is not None
    assert census.checkpoints[CheckpointRole.TARGET].tensors == {
        "w": TensorRecord("BF16", (4,))
    }


def test_weight_census_records_a_named_draft_of_its_own(tmp_path: Path) -> None:
    """A draft is recorded when an entry names it and its files are its own."""
    target = [_safetensors(tmp_path / "t.safetensors", {"w": ("BF16", [4])})]
    draft = [_safetensors(tmp_path / "d.safetensors", {"fc": ("BF16", [2])})]
    both = _naming(CheckpointRole.TARGET, CheckpointRole.DRAFT)
    census = pipeline_weight_census(_census_config(target, draft), both)
    assert census is not None
    assert census.checkpoints[CheckpointRole.DRAFT].tensors == {
        "fc": TensorRecord("BF16", (2,))
    }
    # Unnamed, or read from the target's own files: no draft census.
    for config, naming in [
        (_census_config(target, draft), _naming(CheckpointRole.TARGET)),
        (_census_config(target, target), both),
    ]:
        census = pipeline_weight_census(config, naming)
        assert census is not None
        assert list(census.checkpoints) == [CheckpointRole.TARGET]


def test_weight_census_records_the_served_checkpoint_in_place_of_the_built_one(
    tmp_path: Path,
) -> None:
    """The target census is the served checkpoint's, not the built one's.

    A pipeline whose weights a converter renames, slices or splits offline is
    built from the source checkpoint, but a serving engine loads the
    converter's output, so the census must name the converted tensors.
    """
    (tmp_path / "source").mkdir()
    (tmp_path / "converted").mkdir()
    source = [
        _safetensors(
            tmp_path / "source" / "model.safetensors", {"w": ("BF16", [4, 2])}
        )
    ]
    _safetensors(
        tmp_path / "converted" / "model-0.safetensors",
        {"w.shard0": ("F16", [2, 2])},
    )
    _safetensors(
        tmp_path / "converted" / "model-1.safetensors",
        {"w.shard1": ("F16", [2, 2])},
    )
    census = pipeline_weight_census(
        _census_config(source),
        _naming(CheckpointRole.TARGET),
        tmp_path / "converted",
    )
    assert census is not None
    assert census.checkpoints[CheckpointRole.TARGET].tensors == {
        "w.shard0": TensorRecord("F16", (2, 2)),
        "w.shard1": TensorRecord("F16", (2, 2)),
    }


def test_weight_census_keeps_a_drafter_in_the_built_files_unrecorded(
    tmp_path: Path,
) -> None:
    """A served checkpoint doesn't make the built files' drafter its own."""
    (tmp_path / "converted").mkdir()
    target = [_safetensors(tmp_path / "t.safetensors", {"w": ("BF16", [4])})]
    _safetensors(
        tmp_path / "converted" / "model.safetensors", {"v": ("F16", [4])}
    )
    census = pipeline_weight_census(
        _census_config(target, target),
        _naming(CheckpointRole.TARGET, CheckpointRole.DRAFT),
        tmp_path / "converted",
    )
    assert census is not None
    assert list(census.checkpoints) == [CheckpointRole.TARGET]


def test_weight_census_refuses_a_served_checkpoint_it_cannot_record(
    tmp_path: Path,
) -> None:
    """A served checkpoint is refused when no entry names the target, or
    when it holds no safetensors file, rather than silently ignored."""
    target = [_safetensors(tmp_path / "t.safetensors", {"w": ("BF16", [4])})]
    (tmp_path / "empty").mkdir()
    with pytest.raises(ArtifactError, match="no weight entry names the target"):
        pipeline_weight_census(
            _census_config(target),
            _naming(CheckpointRole.DRAFT),
            tmp_path / "empty",
        )
    with pytest.raises(ArtifactError, match="holds no safetensors file"):
        pipeline_weight_census(
            _census_config(target),
            _naming(CheckpointRole.TARGET),
            tmp_path / "empty",
        )


def test_weight_census_skips_a_checkpoint_that_is_not_safetensors(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A GGUF checkpoint is not recorded, and the artifact has no census."""
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"GGUF")
    census = pipeline_weight_census(
        _census_config([gguf]), _naming(CheckpointRole.TARGET)
    )
    assert census is None
    assert "records no census" in caplog.text


@pytest.mark.parametrize(
    "missing", ["max.serve.fast_tokenizer", "max.serve", "max"]
)
def test_the_fast_tokenizer_is_absent_when_its_package_is_missing(
    monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    def import_module(name: str) -> object:
        raise ModuleNotFoundError(f"No module named {missing!r}", name=missing)

    monkeypatch.setattr(export_module.importlib, "import_module", import_module)
    assert export_module._fast_tokenizer_function("compile_tables") is None


def test_a_missing_dependency_of_the_fast_tokenizer_propagates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def import_module(name: str) -> object:
        raise ModuleNotFoundError("No module named 'numpy'", name="numpy")

    monkeypatch.setattr(export_module.importlib, "import_module", import_module)
    with pytest.raises(ModuleNotFoundError):
        export_module._fast_tokenizer_function("compile_tables")


def test_stages_build_in_this_process_without_a_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        _CompileTarget, "of_this_process", staticmethod(lambda: None)
    )
    previous = InferenceSession.default_mef_store
    configs = [Mock(), Mock()]
    with (
        pytest.raises(RuntimeError, match="a stage failed"),
        _compiling_stages_alongside(configs) as (staged, _),
    ):
        assert staged == configs
        assert InferenceSession.default_mef_store is previous
        assert not [
            child
            for child in multiprocessing.active_children()
            if child.name.startswith("max-export-stage-")
        ]
        raise RuntimeError("a stage failed")
    assert InferenceSession.default_mef_store is previous


@pytest.mark.parametrize("store", ["export_mefs", "precompiled_mefs"])
def test_a_stage_with_its_own_mef_store_starts_no_helper(
    monkeypatch: pytest.MonkeyPatch, store: str
) -> None:
    target = _CompileTarget(api="cuda", arch="sm_100a", count=1, cpu_target="")
    monkeypatch.setattr(
        _CompileTarget, "of_this_process", staticmethod(lambda: target)
    )
    runtime = SimpleNamespace(export_mefs=None, precompiled_mefs=None)
    setattr(runtime, store, "mefs")
    previous = InferenceSession.default_mef_store
    # A Mock doesn't pickle, so a helper that started would raise here.
    with _compiling_stages_alongside([Mock(runtime=runtime)]) as (_, cache):
        installed = InferenceSession.default_mef_store
        assert installed is not None and installed.caching
        assert installed.directories == (cache,)
        assert not [
            child
            for child in multiprocessing.active_children()
            if child.name.startswith("max-export-stage-")
        ]
    assert InferenceSession.default_mef_store is previous


# An exporter for a --target, whose two stages' helpers import `architecture`
# as their custom architecture. It prints the helpers' pids, then waits for
# them to exit ("join"), or for them to start building and then ends the
# block ("finish") or dies without unwinding ("die").
_EXPORTING = """
import logging
import multiprocessing
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from max import driver
from max._artifact.export import _compiling_stages_alongside

logging.basicConfig()
architecture, ending = sys.argv[1:]
driver.set_virtual_device_api("cuda")
driver.set_virtual_device_target_arch("sm_100a")
driver.set_virtual_device_count(1)
runtime = SimpleNamespace(
    custom_architectures=[architecture], export_mefs=None, precompiled_mefs=None
)
stage = SimpleNamespace(runtime=runtime)
with _compiling_stages_alongside([stage, stage]):
    helpers = multiprocessing.active_children()
    print(*(helper.pid for helper in helpers), flush=True)
    if ending == "join":
        for helper in helpers:
            helper.join()
    else:
        started = Path(architecture.partition(":")[0]) / "started"
        while len(os.listdir(started)) < len(helpers):
            assert all(helper.is_alive() for helper in helpers)
            time.sleep(0.1)
        if ending == "die":
            os._exit(0)
"""

# A custom architecture whose import stands in for a long stage build.
_BUILDING = """
import os
import time
from pathlib import Path

(Path(__file__).parent / "started" / str(os.getpid())).touch()
time.sleep(600)
"""


def _exporter(architecture: str, ending: str) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, "-c", _EXPORTING, architecture, ending],
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(p for p in sys.path if p),
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def test_a_failed_stage_helper_leaves_the_export_to_compile(
    tmp_path: Path,
) -> None:
    exporter = _exporter(f"{tmp_path}:no_such_stage_module", "join")
    _, stderr = exporter.communicate(timeout=600)
    assert exporter.returncode == 0, stderr
    assert "max-export-stage-0 exited with code 1" in stderr
    assert "max-export-stage-1 exited with code 1" in stderr


@pytest.mark.parametrize("ending", ["finish", "die"])
def test_stage_helpers_end_with_the_export(tmp_path: Path, ending: str) -> None:
    (tmp_path / "started").mkdir()
    (tmp_path / "slow_stage_build.py").write_text(_BUILDING)
    exporter = _exporter(f"{tmp_path}:slow_stage_build", ending)
    assert exporter.stdout is not None and exporter.stderr is not None
    helpers = [int(pid) for pid in exporter.stdout.readline().split()]
    assert len(helpers) == 2
    assert exporter.wait(timeout=600) == 0

    deadline = time.monotonic() + 60
    while (running := [pid for pid in helpers if _running(pid)]) and (
        time.monotonic() < deadline
    ):
        time.sleep(0.5)
    for pid in running:
        os.kill(pid, signal.SIGKILL)
    assert not running, f"stage helpers {running} outlived the export"
    assert "exited with code" not in exporter.stderr.read()


def _running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True
