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
"""Tests serving architectures that register their modules by role."""

from __future__ import annotations

import pickle
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from functools import cached_property
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import Mock, NonCallableMock, patch

import numpy as np
import pytest
from max import functional as F
from max import tree
from max._artifact.value_types import treedef_to_json
from max._artifact.vision import VisionMetadata
from max.driver import CPU, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, DeviceRef, TensorType
from max.graph.weights import WeightData, WeightsFormat
from max.nn import Module
from max.nn.ep_config import EPConfig
from max.nn.kv_cache import KVCacheInputs, KVCacheInputsPerDevice
from max.nn.legacy.graph_groups import (
    BatchContext,
    DecoderGraphInputs,
    DecoderGraphScratch,
    HiddenStates,
    HiSparseTables,
    MRoPEPositions,
    StageBoundary,
    VisionMerge,
)
from max.nn.legacy.graph_groups import (
    DecoderOutputs as GroupedDecoderOutputs,
)
from max.nn.legacy.outputs import (
    ReturnHiddenStates,
    ReturnLogits,
    legacy_modes,
)
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.architectures.d1.model import D1Model, D1Outputs
from max.pipelines.architectures.flint.model_config import FlintConfig
from max.pipelines.architectures.lfm2_vl.model_config import Lfm2VlConfig
from max.pipelines.architectures.muse_glimmer.model_config import (
    MuseGlimmerConfig,
)
from max.pipelines.architectures.muse_spark.model_config import MuseSparkConfig
from max.pipelines.architectures.qwen3vl_moe.model_config import Qwen3VLConfig
from max.pipelines.context import TextContext
from max.pipelines.lib import (
    GraphRole,
    ModelInputs,
    SupportedArchitecture,
    TextTokenizer,
    WeightRenaming,
    WeightTransform,
)
from max.pipelines.lib.decode_buckets import (
    DecodeBuckets,
    default_decode_buckets,
)
from max.pipelines.lib.decoder_scratch import build_decoder_scratch
from max.pipelines.lib.graph_specs import GraphSpec, _EagerCallable
from max.pipelines.lib.interfaces.arch_config import (
    ModelOutputConfig,
    TapLayers,
    check_taps,
)
from max.pipelines.lib.interfaces.batch_processor import (
    BatchProcessorRuntime,
    ModuleV3SingleReplicaBatchProcessor,
)
from max.pipelines.lib.interfaces.pipeline_model import (
    ModuleV3Outputs,
    ModuleV3PipelineModelWithKVCache,
    PipelineModel,
    PipelineModelWithKVCache,
)
from max.pipelines.lib.module_registration import (
    BlockDiffusionPipelineModel,
    DecoderBatchProcessor,
    DecoderModelInputs,
    ModuleV3DecoderPipelineModel,
    RegisteredDecoderBuilder,
    _block_diffusion_input_types,
    _decoder_fields,
    _DecoderGraph,
    _grouped_outputs,
    _max_canvas_batch,
    _registered_weight_naming,
    _returned_types,
    _role_outputs,
    _stage_layer_adapter,
    bind_decoder_scratch,
    broadcasts_verify_range,
    consumes_vision,
    decoder_input_types,
    decoder_vision_input_types,
    device_mesh,
    finalize_config,
    graph_name,
    lora_targets,
    module_pipeline_model,
    supports_data_parallel,
    supports_multi_device_replicas,
    supports_pipeline_stages,
)
from max.pipelines.lib.output_tail import TailOutputs
from max.pipelines.lib.pipeline_parallel import PipelinedModel, StageTraced
from max.pipelines.lib.pipeline_runtime_config import PipelineRuntimeConfig
from max.pipelines.lib.pipeline_stage import PipelineStage
from max.pipelines.lib.pipeline_variants.block_diffusion_text_generation import (
    BlockDiffusionTextGenerationPipeline,
)
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    _config_cls,
    _declared_target_taps,
)
from max.pipelines.lib.registration_draft import (
    draft_context_architecture,
    draft_context_pipeline_model,
)
from max.pipelines.lib.registration_graph_api import registered_pipeline_model
from max.pipelines.lib.registration_runtime import (
    ConstantInputs,
    DeploymentConfig,
    ExpertParallelDeploymentConfig,
    ExpertParallelInputs,
    ModuleRuntime,
    batch_context_length_types,
    prepare_weights,
    role_weights,
)
from max.pipelines.lib.registry import architecture_pipeline
from max.pipelines.lib.role_contracts import (
    BlockDiffusionInputs,
    BlockDiffusionOutputs,
    BroadcastsVerifyRange,
    DecoderInputs,
    DecoderOutputs,
    VisionInputs,
)
from max.pipelines.lib.vision_encoder_cache import (
    SupportsPooledVisionMetrics,
    VideoEncoderMetrics,
    vision_encoding,
)
from max.pipelines.lora import LoRAManagerV3, LoRATargetModule
from max.pipelines.modeling.types import PipelineTask
from max.tensor import Tensor, defaults
from max.tensor.sharding import DeviceMesh, TensorLayout
from transformers import AutoConfig, PreTrainedConfig
from typing_extensions import Self

X = TensorType(DType.float32, [2], device=DeviceRef.CPU())
_KV_BLOCKS = BufferType(DType.float32, [2], device=DeviceRef.CPU())
_HF_CONFIG = NonCallableMock(spec=AutoConfig)


@dataclass(frozen=True)
class ToyConfig:
    finalized: bool = False

    @classmethod
    def initialize(
        cls,
        pipeline_config: Any,
        model_config: Any = None,
        *,
        max_seq_len: int,
    ) -> Self:
        return cls()

    def get_max_seq_len(self) -> int:
        return 16

    @classmethod
    def calculate_max_seq_len(
        cls, huggingface_config: PreTrainedConfig, model_config: Any
    ) -> int:
        return 16

    def finalize(
        self,
        huggingface_config: PreTrainedConfig,
        state_dict: Mapping[str, Any],
        outputs: ModelOutputConfig,
    ) -> ToyConfig:
        return replace(self, finalized=True)


class Scale(Module[[Tensor], Tensor]):
    def __init__(self) -> None:
        super().__init__()
        self.weight = Tensor.zeros([2], dtype=DType.float32, device=CPU())

    def forward(self, x: Tensor) -> Tensor:
        return x * self.weight


class ToyDecoder(Module[[DecoderInputs], DecoderOutputs]):
    """Weighs each input differently, so a misplaced input changes the output."""

    graph_name: ClassVar[str] = "toy"

    def __init__(self, config: ToyConfig) -> None:
        super().__init__()
        self.scale = Scale()

    def forward(self, inputs: DecoderInputs) -> DecoderOutputs:
        assert inputs.return_n_logits is not None
        logits = (
            self.scale(inputs.tokens)
            + inputs.input_row_offsets * 10
            + inputs.return_n_logits * 100
            + inputs.kv["a"] * 1000
            - inputs.kv["b"]
        )
        return DecoderOutputs(next_token_logits=logits)


class PlainDecoder(Module[[DecoderInputs], DecoderOutputs]):
    def __init__(self, config: ToyConfig) -> None:
        super().__init__()

    def forward(self, inputs: DecoderInputs) -> DecoderOutputs:
        return DecoderOutputs(next_token_logits=inputs.tokens)


class VisionDecoder(PlainDecoder):
    consumes_vision: ClassVar[bool] = True


class StatefulDecoder(PlainDecoder):
    @classmethod
    def state_store(cls, *args: Any, **kwargs: Any) -> None:
        return None


class ToyVision(PlainDecoder):
    def input_types(self) -> tuple[TensorType, ...]:
        return (X,)


_LAYOUT = VisionMetadata({"image": None})


class LayoutVision(ToyVision):
    """Gives a media layout while its config serves images."""

    @classmethod
    def is_enabled(cls, config: Any) -> bool:
        return bool(getattr(config, "serves_images", True))

    @classmethod
    def vision_metadata(
        cls, pipeline_config: Any, config: Any
    ) -> VisionMetadata:
        return _LAYOUT


class UncallableLayoutVision(ToyVision):
    vision_metadata: ClassVar[str] = "not a classmethod"


class InstanceLayoutVision(ToyVision):
    """Gives its layout from an instance, which no caller has."""

    def vision_metadata(
        self, pipeline_config: Any, config: Any
    ) -> VisionMetadata:
        return _LAYOUT


class InstancePreprocessVision(ToyVision):
    """Gives its preprocessing graph from an instance."""

    def vision_preprocess_spec(self, pipeline_config: Any, config: Any) -> None:
        return None


class InstanceVideoPreprocessVision(ToyVision):
    """Gives its video preprocessing graph from an instance."""

    def vision_preprocess_video_spec(
        self, pipeline_config: Any, config: Any
    ) -> None:
        return None


class StaticLayoutVision(ToyVision):
    """Gives its layout from a staticmethod, which a class call reaches."""

    @staticmethod
    def vision_metadata(pipeline_config: Any, config: Any) -> VisionMetadata:
        return _LAYOUT


class ToyDenoiser(Module[[BlockDiffusionInputs], BlockDiffusionOutputs]):
    """One denoise step that weighs each input, so a misplaced input shows."""

    graph_name: ClassVar[str] = "toy_denoiser"

    def __init__(self, config: ToyConfig) -> None:
        super().__init__()
        self.gain = Tensor.zeros([1], dtype=DType.float32, device=CPU())
        self.vocab_size = 3

    def forward(self, inputs: BlockDiffusionInputs) -> BlockDiffusionOutputs:
        return BlockDiffusionOutputs(
            logits=inputs.sc_logits,
            argmax=inputs.tokens * 2,
            top_k_probs=inputs.sc_enabled * self.gain,
            top_k_indices=inputs.input_row_offsets.cast(DType.int64) * 3,
            entropy=inputs.temperature * 5 + inputs.kv[0] * 7,
        )


class BoundedDenoiser(ToyDenoiser):
    max_canvas_batch: ClassVar[int] = 3


class UnboundedDenoiser(ToyDenoiser):
    max_canvas_batch: ClassVar[int] = 0


class ToyVisionBatchProcessor(DecoderBatchProcessor):
    def pack_vision_inputs(self, *args: Any, **kwargs: Any) -> None:
        return None

    def vision_execute(self, *args: Any, **kwargs: Any) -> list[Buffer]:
        return []

    def empty_vision_embeddings(self, devices: Any) -> list[Buffer]:
        return []

    def bind_vision_encoder(self, *, vision_model: Any, session: Any) -> None:
        return None


def _arch(**kwargs: Any) -> SupportedArchitecture:
    return SupportedArchitecture(
        name="ToyForCausalLM",
        example_repo_ids=[],
        default_encoding="float32",
        supported_encodings={"float32"},
        task=PipelineTask.TEXT_GENERATION,
        tokenizer=TextTokenizer,
        context_type=TextContext,
        default_weights_format=WeightsFormat.safetensors,
        config=ToyConfig,
        **kwargs,
    )


def _toy_input_types(**extra: Any) -> DecoderGraphInputs:
    return DecoderGraphInputs(
        tokens=X,
        input_row_offsets=X,
        return_n_logits=X,
        kv={"a": X, "b": X},
        **extra,
    )


def test_the_graph_feeds_each_field_and_keeps_weight_names() -> None:
    decoder = ToyDecoder(ToyConfig())
    names = [name for name, _ in decoder.parameters]
    adapter = _DecoderGraph(decoder, derived_rows=LogitRows.LAST)

    assert [name for name, _ in adapter.parameters] == names == ["scale.weight"]

    run = adapter.compile(
        _toy_input_types(), weights={"scale.weight": np.full(2, 2, np.float32)}
    )
    tokens, offsets, n_logits, kv_a, kv_b = (
        Buffer.from_numpy(np.full(2, value, np.float32))
        for value in (1, 2, 3, 4, 5)
    )
    (logits,) = run.execute_raw(tokens, offsets, n_logits, kv_a, kv_b)
    np.testing.assert_array_equal(
        np.from_dlpack(logits),
        np.full(2, 1 * 2 + 2 * 10 + 3 * 100 + 4 * 1000 - 5, np.float32),
    )


def test_the_graph_binds_lora_inputs_rather_than_reading_them_as_kv() -> None:
    decoder = ToyDecoder(ToyConfig())
    manager = NonCallableMock(spec=LoRAManagerV3)
    adapter = _DecoderGraph(
        decoder, lora_manager=manager, derived_rows=LogitRows.LAST
    )

    # The LoRA weight adapter nests the checkpoint's keys under `model.`.
    assert [name for name, _ in adapter.parameters] == ["model.scale.weight"]
    run = adapter.compile(
        _toy_input_types(lora=(X, X)),
        weights={"model.scale.weight": np.full(2, 2, np.float32)},
    )
    tokens, offsets, n_logits, kv_a, kv_b, lora_a, lora_b = (
        Buffer.from_numpy(np.full(2, value, np.float32))
        for value in (1, 2, 3, 4, 5, 6, 7)
    )
    (logits,) = run.execute_raw(
        tokens, offsets, n_logits, kv_a, kv_b, lora_a, lora_b
    )
    np.testing.assert_array_equal(
        np.from_dlpack(logits),
        np.full(2, 1 * 2 + 2 * 10 + 3 * 100 + 4 * 1000 - 5, np.float32),
    )
    (bound_model, lora_inputs), _ = manager.bind_inputs.call_args
    # Compiling traces a copy of the module, so the bound decoder is the copy.
    assert type(bound_model) is ToyDecoder
    assert len(lora_inputs) == 2


class Factor(Module[[], Tensor]):
    """Stands in for a RoPE module, whose table the first branch caches."""

    @cached_property
    def value(self) -> Tensor:
        return F.constant(2.0, DType.float32, device=CPU())

    def forward(self) -> Tensor:
        return self.value


class RowsDecoder(Module[[DecoderInputs], DecoderOutputs]):
    """Returns an output per token, per row offset, and per KV row."""

    def __init__(self, config: ToyConfig) -> None:
        super().__init__()
        self.scale = Scale()
        # Held in a dict, as some decoders hold their RoPE modules.
        self.factors = {"a": Factor()}

    def forward(self, inputs: DecoderInputs) -> DecoderOutputs:
        return DecoderOutputs(
            next_token_logits=self.scale(inputs.tokens) * self.factors["a"](),
            logits=inputs.kv["a"],
            logit_offsets=inputs.input_row_offsets,
        )


def test_decode_buckets_run_static_steps_beside_the_symbolic_graph() -> None:
    cpu = DeviceRef.CPU()
    types = DecoderGraphInputs(
        tokens=TensorType(DType.float32, ["total_seq_len", 2], device=cpu),
        input_row_offsets=TensorType(
            DType.uint32, ["input_row_offsets_len"], device=cpu
        ),
        return_n_logits=X,
        kv={"a": TensorType(DType.float32, ["batch_size"], device=cpu)},
    )
    wrapped = DecodeBuckets(
        _DecoderGraph(RowsDecoder(ToyConfig()), derived_rows=LogitRows.LAST),
        [1, 4],
    )

    assert [name for name, _ in wrapped.parameters] == ["scale.weight"]
    staged = str(wrapped.trace(types))
    # One `mo.if` per bucket, and the innermost runs the symbolic graph.
    assert staged.count("mo.if") == 2
    for rows in (1, 4):
        assert f"!mo.tensor<[{rows}, 2], f32>" in staged
        assert f"!mo.tensor<[{rows + 1}], ui32>" in staged
        assert f"!mo.tensor<[{rows}], f32>" in staged


def test_decode_buckets_wrap_the_decoder_only_without_prefill_buckets() -> None:
    spec = GraphSpec(_DecoderGraph(RowsDecoder(ToyConfig())), "decoder", ())

    def bucketed(
        prefill: list[int],
        data_parallel_degree: int,
        decode: list[int],
        stage: PipelineStage | None = None,
        eager: bool = False,
    ) -> GraphSpec:
        owner: Any = SimpleNamespace(
            _runs_eagerly=eager,
            max_batch_size=6,
            pipeline_config=SimpleNamespace(
                model=SimpleNamespace(
                    pipeline_stage=stage,
                    data_parallel_degree=data_parallel_degree,
                ),
                runtime=SimpleNamespace(
                    enable_shape_bucketing=True,
                    prefill_seq_len_buckets=prefill,
                    decode_batch_buckets=decode,
                ),
            ),
        )
        return ModuleV3PipelineModelWithKVCache._bucket_decode(owner, spec)

    def buckets(module: object) -> tuple[int, ...]:
        assert isinstance(module, DecodeBuckets)
        return module.buckets

    assert buckets(bucketed([], 1, [1, 4]).module) == (1, 4)
    assert buckets(bucketed([], 1, []).module) == (1, 2, 3, 4)
    assert bucketed([512], 1, [1, 4]) is spec
    assert bucketed([], 1, [1, 4], eager=True) is spec
    refusal = "enable_shape_bucketing with no prefill_seq_len_buckets needs"
    with pytest.raises(ValueError, match=refusal):
        bucketed([], 2, [1, 4])
    with pytest.raises(ValueError, match=refusal):
        bucketed([], 1, [1, 4], PipelineStage(0, 2, range(1)))


@pytest.mark.parametrize(
    ("max_batch_size", "expected"),
    [
        (1, [1]),
        (3, [1, 2, 3]),
        (32, [1, 2, 3, 4]),
    ],
)
def test_default_decode_buckets_are_each_size_up_to_4(
    max_batch_size: int, expected: list[int]
) -> None:
    assert default_decode_buckets(max_batch_size) == expected


class EchoDecoder(PlainDecoder):
    """Returns its inputs, so each output shows which input fed it."""

    def forward(self, inputs: DecoderInputs) -> DecoderOutputs:
        assert inputs.vision is not None
        return DecoderOutputs(
            next_token_logits=inputs.tokens,
            logits=inputs.vision.embeddings,
            logit_offsets=inputs.input_row_offsets,
            hidden_states=inputs.vision.scatter_indices,
            state=inputs.state,
        )


def test_the_graph_names_its_inputs_and_outputs_in_buffer_order() -> None:
    types = decoder_input_types(
        NonCallableMock(
            get_symbolic_inputs=lambda: (
                KVCacheInputsPerDevice(_KV_BLOCKS, X, X, X, X, X),
            )
        ),
        DeviceRef.CPU(),
        vision=VisionInputs(embeddings=X, scatter_indices=X),
        state=(X,),
    )
    tap = TapSpec((-1,))
    run = _DecoderGraph(
        EchoDecoder(ToyConfig()), taps=(tap,), derived_rows=LogitRows.LAST
    ).compile(types)

    # An exported graph records both trees, which name every buffer.
    treedef_to_json(run.in_tree)
    (root,) = run.in_tree.children[0].children
    assert root.meta == (DecoderGraphInputs, None)
    assert root.child_keys == (
        "tokens",
        "vision",
        "input_row_offsets",
        "return_n_logits",
        "kv",
        "state",
    )
    vision = root.children[1]
    assert vision.meta == (VisionMerge, None)
    assert vision.child_keys == ("image_embeddings", "image_token_indices")
    leaf = {"kind": "leaf"}
    assert treedef_to_json(run.out_tree) == {
        "kind": "tuple",
        "children": [
            {
                "kind": "node",
                "type": "decoder_outputs",
                "keys": ["logits", "hidden_states"],
                "children": [
                    {
                        "kind": "node",
                        "type": "logits",
                        "keys": [
                            "next_token_logits",
                            "logits",
                            "logit_offsets",
                        ],
                        "children": [leaf, leaf, leaf],
                    },
                    {
                        "kind": "node",
                        "type": "hidden_states",
                        "keys": [tap.name],
                        "children": [{"kind": "tuple", "children": [leaf]}],
                    },
                ],
            },
            {
                "kind": "node",
                "type": "request_state",
                "keys": ["state"],
                "children": [{"kind": "tuple", "children": [leaf]}],
            },
        ],
    }

    # The batch's buffers and the graph's outputs keep the role's order.
    tokens = Buffer.from_numpy(np.array([0], np.int64))
    offsets = Buffer.from_numpy(np.array([3, 4], np.uint32))
    n_logits = Buffer.from_numpy(np.array([4], np.int64))
    embeddings, indices, kv_buffer, state = (
        Buffer.from_numpy(np.full(2, value, np.float32))
        for value in (1, 2, 5, 6)
    )
    kv = KVCacheInputsPerDevice(
        kv_buffer, kv_buffer, kv_buffer, kv_buffer, kv_buffer, kv_buffer
    )
    processor = _batch_processor(1)
    processor.bind_input_tree(types)
    inputs = processor.prepare_initial_token_inputs(
        [[_context(1)]], kv_cache_inputs=(kv,)
    )
    inputs.tokens, inputs.input_row_offsets = tokens, offsets
    inputs.return_n_logits, inputs.state = n_logits, (state,)
    inputs.vision_embeddings = [embeddings]
    inputs.vision_scatter_indices = [indices]
    assert inputs.buffers == (
        tokens,
        embeddings,
        indices,
        offsets,
        n_logits,
        *tree.leaves(kv),
        state,
    )
    assert [
        int(np.from_dlpack(output)[0])
        for output in run.execute_raw(*inputs.buffers)
    ] == [0, 1, 3, 2, 6]


class TwoTapTailDecoder(Module[[DecoderInputs], DecoderOutputs | TailOutputs]):
    """Returns a unified tail over the batch's rows, one state per tap."""

    def __init__(self, config: ToyConfig) -> None:
        super().__init__()

    def forward(self, inputs: DecoderInputs) -> TailOutputs:
        assert inputs.logit_rows is not None
        (kv,) = inputs.kv
        return TailOutputs(logits=kv, hidden_states=(kv, kv))


def test_a_two_tap_modulev3_build_skips_the_legacy_modes() -> None:
    """The legacy one-tap mode keys only a graph-API decoder's group, so a
    unified tail may declare two taps."""
    taps = (
        TapSpec((-1,), rows=LogitRows.ALL),
        TapSpec((0,), rows=LogitRows.ALL),
    )
    model = _staged_model(TwoTapTailDecoder, None)
    model.taps = taps
    spec = model.graph_specs(StagedConfig())[GraphRole.DECODER]
    outputs = _returned_types(spec)
    assert isinstance(outputs, GroupedDecoderOutputs)
    hidden = outputs["hidden_states"]
    assert isinstance(hidden, HiddenStates)
    assert list(hidden) == [tap.name for tap in taps]


def test_a_tail_outputs_decoder_is_grouped_and_mapped_by_name() -> None:
    tap = TapSpec((0,), rows=LogitRows.LAST)
    logits = Tensor.from_dlpack(np.ones((2, 4), np.float32))
    hidden = Tensor.from_dlpack(np.zeros((2, 8), np.float32))
    grouped = _grouped_outputs(TailOutputs(logits, (hidden,)), (tap,))

    # The tail's single logits tensor and its taps are named by group, so
    # serve maps them back by name.
    assert isinstance(grouped, GroupedDecoderOutputs)
    assert list(grouped) == ["logits", "hidden_states"]
    assert list(grouped["hidden_states"]) == [tap.name]

    # The role's outputs come back by name: the tail's one logits tensor
    # keeps the logits slot, and ``_to_model_outputs`` sets the other.
    role = _role_outputs(grouped)
    assert role.logits is logits
    assert role.next_token_logits is None
    hidden_states = role.hidden_states
    assert isinstance(hidden_states, tuple)
    assert len(hidden_states) == 1
    assert hidden_states[0] is hidden


@pytest.mark.parametrize("kind", [LogitRows.LAST, LogitRows.ALL])
def test_a_tail_role_output_maps_to_model_outputs(kind: LogitRows) -> None:
    """Under last rows the sampler reads the tail's logits in place, so a
    decode step pays no copy; other rows leave the consumers to slice."""
    logits = Tensor.from_dlpack(np.ones((2, 4), np.float32))
    grouped = _grouped_outputs(TailOutputs(logits))
    model = object.__new__(ModuleV3PipelineModelWithKVCache)
    model.logit_row_kind = kind
    outputs = model._to_model_outputs(_role_outputs(grouped))
    assert outputs.logits is logits.driver_tensor
    if kind is LogitRows.LAST:
        assert outputs.next_token_logits is outputs.logits
    else:
        assert outputs.next_token_logits is None


class _PlainDecoder(Module[..., object]):
    pass


class _BroadcastingDecoder(Module[..., object], BroadcastsVerifyRange):
    pass


def test_a_decoder_names_whether_its_verify_range_is_broadcast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The four decoders whose gather built one range and broadcast it on
    main say so; every other decoder builds its range on each device."""
    model = object.__new__(ModuleV3DecoderPipelineModel)
    model.logit_row_kind = LogitRows.VERIFY
    model.device_refs = [DeviceRef.CPU()] * 2
    model.pipeline_config = NonCallableMock(
        model=NonCallableMock(data_parallel_degree=1)
    )
    monkeypatch.setattr(
        model, "decoder_cls", _BroadcastingDecoder, raising=False
    )
    assert model._derived_rows(None) is LogitRows.VERIFY
    assert broadcasts_verify_range(_BroadcastingDecoder)
    assert not broadcasts_verify_range(_PlainDecoder)


@pytest.mark.parametrize(
    ("kind", "dp", "devices", "layout", "expected"),
    [
        (LogitRows.LAST, 1, 1, None, LogitRows.LAST),
        (LogitRows.LAST, 2, 2, None, LogitRows.LAST),
        (LogitRows.ALL, 1, 2, None, LogitRows.ALL),
        (LogitRows.ALL, 2, 2, None, LogitRows.ALL),
        (LogitRows.VERIFY, 1, 1, None, None),
        (LogitRows.VERIFY, 1, 2, None, LogitRows.VERIFY),
        (
            LogitRows.VERIFY,
            1,
            2,
            ("tokens", "return_n_logits"),
            LogitRows.VERIFY,
        ),
        # A layout with no count has nothing to build the rows from.
        (LogitRows.VERIFY, 1, 2, ("tokens", "logit_rows"), None),
    ],
)
def test_one_decision_names_the_rows_the_graph_builds(
    kind: LogitRows,
    dp: int,
    devices: int,
    layout: tuple[str, ...] | None,
    expected: LogitRows | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = object.__new__(ModuleV3DecoderPipelineModel)
    monkeypatch.setattr(model, "decoder_cls", _PlainDecoder, raising=False)
    model.logit_row_kind = kind
    model.device_refs = [DeviceRef.CPU()] * devices
    model.pipeline_config = NonCallableMock(
        model=NonCallableMock(data_parallel_degree=dp)
    )
    assert model._derived_rows(layout) is expected


@pytest.mark.parametrize(
    ("derived", "has_count"),
    [
        (LogitRows.LAST, False),
        (LogitRows.ALL, False),
        (LogitRows.VERIFY, True),
    ],
)
def test_the_derived_rows_fix_the_graphs_inputs(
    derived: LogitRows, has_count: bool
) -> None:
    """A derived source uploads no rows. Only a verify keeps its width, so an
    ``ALL`` step derives its rows in every layout."""
    types = decoder_input_types(
        NonCallableMock(get_symbolic_inputs=lambda: (X,)),
        DeviceRef.CPU(),
        logit_rows=True,
        derived_rows=derived,
    )
    assert "logit_rows" not in types
    assert ("return_n_logits" in types) is has_count


def test_a_positional_data_parallel_verify_decoder_is_refused() -> None:
    """An ordinary decoder, registered or positional, has no replica verify
    frames, so its constructor refuses before it loads anything."""
    config = NonCallableMock()
    config.model.data_parallel_degree = 2
    with patch.object(PipelineModelWithKVCache, "__init__", return_value=None):
        with pytest.raises(NotImplementedError, match="no verify rows"):
            ModuleV3PipelineModelWithKVCache.__init__(
                object.__new__(ModuleV3PipelineModelWithKVCache),
                config,
                NonCallableMock(),
                [],
                NonCallableMock(),
                NonCallableMock(),
                memory_plan=NonCallableMock(),
                logit_row_kind=LogitRows.VERIFY,
            )


def test_a_role_output_without_logits_is_refused() -> None:
    # Neither slot holds a tensor, so no consumer can read one.
    model = object.__new__(ModuleV3PipelineModelWithKVCache)
    with pytest.raises(AssertionError, match="a decoder returns no logits"):
        model._to_model_outputs(ModuleV3Outputs())


def test_legacy_modes_maps_the_neutral_request() -> None:
    # Every legacy mode the tree requests today maps from a neutral
    # request, and the two a legacy model cannot express raise.
    last = TapSpec((-1,), rows=LogitRows.LAST)
    assert legacy_modes(LogitRows.LAST, ()) == (
        ReturnLogits.LAST_TOKEN,
        ReturnHiddenStates.NONE,
    )
    assert legacy_modes(LogitRows.VERIFY, ()) == (
        ReturnLogits.VARIABLE,
        ReturnHiddenStates.NONE,
    )
    assert legacy_modes(LogitRows.ALL, ()) == (
        ReturnLogits.ALL,
        ReturnHiddenStates.NONE,
    )
    assert legacy_modes(LogitRows.LAST, (last,)) == (
        ReturnLogits.LAST_TOKEN,
        ReturnHiddenStates.LAST,
    )
    assert legacy_modes(LogitRows.LAST, (replace(last, per_device=True),)) == (
        ReturnLogits.LAST_TOKEN,
        ReturnHiddenStates.LAST_PER_DEVICE,
    )
    assert legacy_modes(
        LogitRows.LAST,
        (TapSpec((-1,), rows=LogitRows.ALL, per_device=True),),
    ) == (ReturnLogits.LAST_TOKEN, ReturnHiddenStates.ALL)
    assert legacy_modes(
        LogitRows.LAST,
        (TapSpec((-1,), final_norm=True, rows=LogitRows.ALL, per_device=True),),
    ) == (ReturnLogits.LAST_TOKEN, ReturnHiddenStates.ALL_NORMALIZED)
    assert legacy_modes(
        LogitRows.LAST,
        (TapSpec((1, 2), rows=LogitRows.ALL, per_device=True),),
    ) == (ReturnLogits.LAST_TOKEN, ReturnHiddenStates.SELECTED_LAYERS)

    with pytest.raises(ValueError, match="verify rows"):
        legacy_modes(LogitRows.LAST, (replace(last, rows=LogitRows.VERIFY),))
    with pytest.raises(ValueError, match="selected layers take every row"):
        legacy_modes(LogitRows.LAST, (TapSpec((1, 2), rows=LogitRows.LAST),))
    with pytest.raises(ValueError, match="one hidden state"):
        legacy_modes(LogitRows.LAST, (last, last))
    with pytest.raises(ValueError, match="not normalized"):
        legacy_modes(LogitRows.LAST, (replace(last, final_norm=True),))
    with pytest.raises(ValueError, match="not normalized"):
        legacy_modes(
            LogitRows.LAST,
            (
                TapSpec(
                    (1,),
                    final_norm=True,
                    rows=LogitRows.ALL,
                    per_device=True,
                ),
            ),
        )
    for tap in (
        TapSpec((-1,), rows=LogitRows.ALL),
        TapSpec((-1,), final_norm=True, rows=LogitRows.ALL),
        TapSpec((1, 2), rows=LogitRows.ALL),
    ):
        with pytest.raises(ValueError, match="come from every device"):
            legacy_modes(LogitRows.LAST, (tap,))


def test_decoder_inputs_take_the_canonical_order() -> None:
    assert [field.name for field in fields(DecoderInputs)] == [
        "tokens",
        "vision",
        "input_row_offsets",
        "token_positions",
        "host_input_row_offsets",
        "return_n_logits",
        "logit_rows",
        "data_parallel_splits",
        "signals",
        "kv",
        "batch_context_lengths",
        "ep",
        "hisparse",
        "lora",
        "constants",
        "state",
        "scratch",
        "stage_boundary",
    ]


def test_optional_decoder_inputs_take_their_canonical_place() -> None:
    kv_params = NonCallableMock(get_symbolic_inputs=lambda: (X,))
    types = decoder_input_types(
        kv_params,
        DeviceRef.CPU(),
        vision=VisionInputs(embeddings=X, scatter_indices=X),
        batch_context_lengths=BatchContext(length=(X,)),
        ep=NonCallableMock(),
        lora=(X,),
        state=(X,),
    )
    assert list(types) == [
        "tokens",
        "vision",
        "input_row_offsets",
        "return_n_logits",
        "kv",
        "batch_context_lengths",
        "ep",
        "lora",
        "state",
    ]


def test_decoder_takes_hisparse_as_a_kinded_group_in_graph_order() -> None:
    kv_params = NonCallableMock(get_symbolic_inputs=lambda: (X,))
    gpus = [DeviceRef.GPU(i) for i in range(2)]
    host = [TensorType(DType.int32, ["batch", 12], device=d) for d in gpus]
    hot = [TensorType(DType.uint32, ["batch", 113], device=d) for d in gpus]
    mirror = TensorType(DType.uint8, ["mirror_bytes"], device=DeviceRef.CPU())
    types = decoder_input_types(
        kv_params, DeviceRef.CPU(), hisparse=(*host, *hot, mirror)
    )
    group = types["hisparse"]
    assert isinstance(group, HiSparseTables)
    # The leaves keep the order the graph declares, so the model reads them
    # as it did before they were grouped.
    assert tree.leaves(group) == [*host, *hot, mirror]
    _, treedef = tree.flatten(group)
    encoded = treedef_to_json(treedef)
    assert (encoded["type"], encoded["keys"]) == (
        "hisparse",
        ["host_table", "hot_table", "host_mirror"],
    )


def test_hisparse_tables_refuse_a_count_with_no_mirror() -> None:
    with pytest.raises(ValueError, match="one host mirror"):
        HiSparseTables.of([X, X])


def test_a_decoder_keeps_its_existing_input_layout() -> None:
    layout = (
        "tokens",
        "return_n_logits",
        "input_row_offsets",
        "batch_context_lengths",
        "kv",
    )
    types = decoder_input_types(
        NonCallableMock(
            get_symbolic_inputs=lambda: (
                KVCacheInputsPerDevice(_KV_BLOCKS, X, X, X, X, X),
            )
        ),
        DeviceRef.CPU(),
        batch_context_lengths=BatchContext(length=(X,)),
        input_layout=layout,
    )
    assert tuple(types) == layout
    processor = _batch_processor(1)
    processor.bind_input_tree(types)
    assert processor.get_symbolic_inputs(
        kv_params=NonCallableMock(), device_refs=[DeviceRef.CPU()]
    ) == [
        leaf
        for field_types in types.values()
        for leaf in tree.leaves(field_types)
    ]
    kv_buffer = Buffer.from_numpy(np.zeros(1, np.float32))
    kv = KVCacheInputsPerDevice(
        kv_buffer, kv_buffer, kv_buffer, kv_buffer, kv_buffer, kv_buffer
    )
    inputs = processor.prepare_initial_token_inputs(
        [[_context(1, position=1)]], kv_cache_inputs=(kv,)
    )
    assert inputs.batch_context_lengths is not None
    assert inputs.buffers == (
        inputs.tokens,
        inputs.return_n_logits,
        inputs.input_row_offsets,
        *inputs.batch_context_lengths,
        *tree.leaves(kv),
    )


@pytest.mark.parametrize(
    ("layout", "error"),
    [
        (
            ("tokens", "tokens", "input_row_offsets", "return_n_logits", "kv"),
            "duplicate",
        ),
        (
            ("tokens", "input_row_offsets", "return_n_logits", "other", "kv"),
            "unknown",
        ),
        (("tokens", "input_row_offsets", "return_n_logits"), "missing"),
    ],
)
def test_input_layout_rejects_invalid_fields(
    layout: tuple[str, ...], error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        decoder_input_types(
            NonCallableMock(get_symbolic_inputs=lambda: (X,)),
            DeviceRef.CPU(),
            input_layout=layout,
        )


@pytest.mark.parametrize(
    ("data_parallel_degree", "lora", "expected"),
    [
        (1, (), ["tokens", "input_row_offsets", "return_n_logits", "kv"]),
        (
            2,
            (),
            [
                "tokens",
                "input_row_offsets",
                "host_input_row_offsets",
                "return_n_logits",
                "data_parallel_splits",
                "kv",
            ],
        ),
        (
            1,
            (X,),
            ["tokens", "input_row_offsets", "return_n_logits", "kv", "lora"],
        ),
    ],
)
def test_decoder_input_types_follow_the_deployment(
    data_parallel_degree: int, lora: tuple[TensorType, ...], expected: list[str]
) -> None:
    kv_params = NonCallableMock(get_symbolic_inputs=lambda: (X,))
    types = decoder_input_types(
        kv_params,
        DeviceRef.CPU(),
        data_parallel_degree=data_parallel_degree,
        lora=lora,
    )
    assert list(types) == expected
    if data_parallel_degree > 1:
        splits = types["data_parallel_splits"]
        assert isinstance(splits, TensorType)
        assert splits.shape == [data_parallel_degree + 1]


def _context(*tokens: int, position: int = 0) -> TextContext:
    active = np.array(tokens, dtype=np.int64)
    return NonCallableMock(
        spec=TextContext,
        tokens=SimpleNamespace(
            active=active,
            active_length=len(active),
            current_position=position,
        ),
    )


def _batch_processor(
    data_parallel_degree: int,
    page_size: int = 128,
    cls: type[DecoderBatchProcessor] = DecoderBatchProcessor,
) -> DecoderBatchProcessor:
    pipeline_config = NonCallableMock()
    pipeline_config.model.kv_cache.kv_cache_page_size = page_size
    return cls(
        ToyConfig(),
        BatchProcessorRuntime(
            pipeline_config=pipeline_config,
            devices=[CPU()],
            logit_row_kind=LogitRows.LAST,
            taps=(),
            max_batch_size=4,
            max_seq_len=16,
            max_batch_input_tokens=16,
            data_parallel_degree=data_parallel_degree,
        ),
    )


def test_the_batch_processor_joins_replicas_and_marks_their_splits() -> None:
    kv = NonCallableMock(spec=KVCacheInputsPerDevice)
    inputs = _batch_processor(2).prepare_initial_token_inputs(
        [[_context(1, 2), _context(3)], [_context(4, 5, 6)]],
        kv_cache_inputs=kv,
    )

    np.testing.assert_array_equal(inputs.tokens.to_numpy(), [1, 2, 3, 4, 5, 6])
    np.testing.assert_array_equal(
        inputs.input_row_offsets.to_numpy(), [0, 2, 3, 6]
    )
    assert inputs.host_input_row_offsets is not None
    np.testing.assert_array_equal(
        inputs.host_input_row_offsets.to_numpy(), [0, 2, 3, 6]
    )
    assert inputs.data_parallel_splits is not None
    np.testing.assert_array_equal(
        inputs.data_parallel_splits.to_numpy(), [0, 2, 3]
    )
    assert inputs.buffers == (
        inputs.tokens,
        inputs.input_row_offsets,
        inputs.host_input_row_offsets,
        inputs.return_n_logits,
        inputs.data_parallel_splits,
        kv,
    )


def test_the_batch_processor_omits_data_parallel_inputs_on_one_replica() -> (
    None
):
    kv = NonCallableMock(spec=KVCacheInputsPerDevice)
    inputs = _batch_processor(1).prepare_initial_token_inputs(
        [[_context(1, 2)]], kv_cache_inputs=kv
    )
    assert isinstance(inputs, DecoderModelInputs)
    assert inputs.host_input_row_offsets is None
    assert inputs.data_parallel_splits is None
    assert inputs.buffers == (
        inputs.tokens,
        inputs.input_row_offsets,
        inputs.return_n_logits,
        kv,
    )


def test_the_host_batch_format_fills_the_optional_inputs_its_graph_takes() -> (
    None
):
    """Tests the host batch format for a decoder that refuses data-parallel
    verify rows."""
    kv = NonCallableMock(spec=KVCacheInputsPerDevice)
    processor = _batch_processor(2, page_size=4)
    processor.runtime.logit_row_kind = LogitRows.VERIFY
    processor.bind_input_tree(
        decoder_input_types(
            NonCallableMock(get_symbolic_inputs=lambda: (X,)),
            DeviceRef.CPU(),
            data_parallel_degree=2,
            batch_context_lengths=BatchContext(length=(X, X)),
            ep=NonCallableMock(),
            logit_rows=True,
        )
    )
    ep_buffer = Buffer.zeros((1,), dtype=DType.int32)
    processor.bind_ep_comm_initializer(
        NonCallableMock(model_inputs=lambda: [ep_buffer])
    )
    inputs = processor.prepare_initial_token_inputs(
        [[_context(1, 2, position=5), _context(3, position=1)], []],
        kv_cache_inputs=(kv,),
        return_n_logits=2,
    )
    # The host builds one frame for the batch; the empty frame adds no rows.
    assert inputs.logit_rows is not None
    np.testing.assert_array_equal(inputs.logit_rows.to_numpy(), [0, 1, 2, 2])
    assert inputs.batch_context_lengths is not None
    assert [b.to_numpy()[0] for b in inputs.batch_context_lengths] == [12, 0]
    assert inputs.ep_inputs == (ep_buffer,)
    assert inputs.buffers[-3:] == (*inputs.batch_context_lengths, ep_buffer)


def test_the_batch_processor_fills_each_devices_context_length() -> None:
    lengths = batch_context_length_types(
        2, devices_per_replica=2, dtype=DType.uint32
    )
    assert (
        lengths == (TensorType(DType.uint32, [1], device=DeviceRef.CPU()),) * 4
    )
    processor = _batch_processor(2, page_size=4)
    processor.bind_input_tree(
        decoder_input_types(
            NonCallableMock(get_symbolic_inputs=lambda: (X,)),
            DeviceRef.CPU(),
            data_parallel_degree=2,
            batch_context_lengths=BatchContext(total_length=lengths),
        )
    )
    inputs = processor.prepare_initial_token_inputs(
        [[_context(1, 2, position=5), _context(3, position=1)], [_context(4)]],
        kv_cache_inputs=(NonCallableMock(spec=KVCacheInputsPerDevice),),
    )
    assert inputs.batch_context_lengths is not None
    assert [b.dtype for b in inputs.batch_context_lengths] == [DType.uint32] * 4
    # Each replica's length, on each of its two devices.
    assert [b.to_numpy()[0] for b in inputs.batch_context_lengths] == [
        12,
        12,
        0,
        0,
    ]


def test_the_batch_processor_runs_an_empty_batch() -> None:
    inputs = _batch_processor(1).prepare_initial_token_inputs(
        [[]], kv_cache_inputs=NonCallableMock(spec=KVCacheInputsPerDevice)
    )
    assert inputs.tokens.to_numpy().shape == (0,)
    np.testing.assert_array_equal(inputs.input_row_offsets.to_numpy(), [0])


@dataclass
class _RowsInputs(ModelInputs):
    tokens: Buffer
    input_row_offsets: Buffer
    logit_rows: Buffer | None


class _RowsProcessor(
    ModuleV3SingleReplicaBatchProcessor[TextContext, _RowsInputs]
):
    def _make_inputs(
        self,
        *,
        tokens: Buffer,
        input_row_offsets: Buffer,
        return_n_logits: Buffer,
        kv_cache_inputs: KVCacheInputs[Buffer, Buffer],
    ) -> _RowsInputs:
        return _RowsInputs(
            tokens=tokens,
            input_row_offsets=input_row_offsets,
            logit_rows=None,
            kv_cache_inputs=kv_cache_inputs,
        )


@pytest.mark.parametrize(
    ("kind", "rows"),
    [
        (LogitRows.LAST, None),
        (LogitRows.VERIFY, [1, 2, 3, 3]),
        (LogitRows.ALL, None),
    ],
)
def test_a_single_replica_processor_backfills_the_rows_its_inputs_leave_unset(
    kind: LogitRows, rows: list[int] | None
) -> None:
    runtime = _batch_processor(1).runtime
    runtime.logit_row_kind = kind
    inputs = _RowsProcessor(ToyConfig(), runtime).prepare_initial_token_inputs(
        [[_context(1, 2, 3), _context(4)]],
        kv_cache_inputs=NonCallableMock(spec=KVCacheInputsPerDevice),
        return_n_logits=2,
    )
    if rows is None:
        assert inputs.logit_rows is None
    else:
        assert inputs.logit_rows is not None
        np.testing.assert_array_equal(inputs.logit_rows.to_numpy(), rows)


def test_a_rows_decoder_stages_without_the_logit_count() -> None:
    """A rows decoder builds its ``DecoderInputs`` with no
    count: the graph's input tree drops ``return_n_logits`` and the role
    tree the ``_DecoderGraph`` forward builds still constructs."""
    types = decoder_input_types(
        NonCallableMock(get_symbolic_inputs=lambda: (X,)),
        DeviceRef.CPU(),
        logit_rows=True,
    )
    assert "return_n_logits" not in types
    assert isinstance(types["logit_rows"], TensorType)
    # The _DecoderGraph forward's own path: the graph's named inputs
    # become the role's fields, with the count left at its default.
    fields = DecoderInputs(**_decoder_fields(types))
    assert fields.return_n_logits is None
    assert fields.logit_rows is not None


def test_a_derived_last_rows_graph_takes_neither_rows_nor_count() -> None:
    """The graph builds LAST rows from the row offsets, so a decode step
    uploads nothing for them."""
    types = decoder_input_types(
        NonCallableMock(get_symbolic_inputs=lambda: (X,)),
        DeviceRef.CPU(),
        logit_rows=True,
        derived_rows=LogitRows.LAST,
    )
    assert "return_n_logits" not in types
    assert "logit_rows" not in types


@dataclass(frozen=True)
class SplitCheckpointConfig(ToyConfig, DeploymentConfig):
    weight_prefixes: ClassVar[Mapping[str, str]] = {
        GraphRole.DECODER: "language_model."
    }


def test_a_role_takes_the_weights_under_its_prefix() -> None:
    state = {"language_model.a": 1, "vision_encoder.b": 2}
    config = SplitCheckpointConfig()
    assert role_weights(state, config, GraphRole.DECODER) == {"a": 1}
    assert role_weights(state, config, GraphRole.VISION) == state
    assert role_weights(state, ToyConfig(), GraphRole.DECODER) == state


@dataclass(frozen=True)
class SplitVisionCheckpointConfig(ToyConfig, DeploymentConfig):
    weight_prefixes: ClassVar[Mapping[str, str]] = {
        GraphRole.DECODER: "language_model.",
        GraphRole.VISION: "vision_encoder.",
    }


@dataclass(frozen=True)
class PreparedCheckpointConfig(SplitVisionCheckpointConfig):
    def prepare_weights(
        self, state_dict: Mapping[str, WeightData]
    ) -> dict[str, WeightData]:
        return dict(state_dict)


def test_rules_name_each_role_as_it_takes_its_weights() -> None:
    modules = (
        (GraphRole.DECODER, VisionDecoder),
        (GraphRole.VISION, ToyVision),
    )
    rules = WeightTransform([WeightRenaming(r"^lm\.", "language_model.")])
    checkpoint = {
        name: WeightData.from_numpy(np.zeros(1, np.float32), name)
        for name in ("lm.a", "vision_encoder.b")
    }
    cls = module_pipeline_model(
        SplitVisionCheckpointConfig, modules, ToyVisionBatchProcessor
    )
    naming = _registered_weight_naming(cls, rules)
    adapted = rules.apply_data(checkpoint)
    for role in (GraphRole.DECODER, GraphRole.VISION):
        (entry,) = naming[role]
        named = entry.transform.apply_data(checkpoint)
        taken = role_weights(adapted, SplitVisionCheckpointConfig(), role)
        assert taken and {name: named[name] for name in taken} == taken
    # Speculative decoding builds the modules alone, and names them the same.
    builder = RegisteredDecoderBuilder(cls)
    context: Any = SimpleNamespace(adapter=rules)
    assert builder.weight_entries(context, None) == [*naming[GraphRole.DECODER]]
    assert builder.vision_weight_entries(context) == [*naming[GraphRole.VISION]]

    prepared = module_pipeline_model(
        PreparedCheckpointConfig, modules, ToyVisionBatchProcessor
    )
    assert _registered_weight_naming(prepared, rules) == {}


class StageNamedDecoder(PlainDecoder):
    stage_layer_prefix: ClassVar[str] = "layers."


def test_a_stage_names_its_layers_from_zero() -> None:
    rules = WeightTransform([WeightRenaming(r"^lm\.", "language_model.")])
    cls = module_pipeline_model(
        SplitCheckpointConfig, ((GraphRole.DECODER, StageNamedDecoder),), None
    )
    stage = PipelineStage(1, 3, range(4, 6))
    adapter = _stage_layer_adapter(cls, rules, stage)
    assert isinstance(adapter, WeightTransform)
    names = (
        "lm.layers.4.w",
        "lm.layers.5.w",
        "lm.layers.0.w",
        "lm.layers.10.w",
        "lm.norm.w",
    )
    checkpoint = {
        name: WeightData.from_numpy(np.zeros(1, np.float32), name)
        for name in names
    }
    # The checkpoint's own layer 0 belongs to another stage, so the stage's
    # layer 4 takes its name without a collision.
    assert sorted(adapter.apply_data(checkpoint)) == [
        "language_model.layers.0.w",
        "language_model.layers.1.w",
        "language_model.norm.w",
    ]
    # The export names the stage's weights with the same rules.
    (entry,) = _registered_weight_naming(cls, adapter)[GraphRole.DECODER]
    assert sorted(entry.transform.apply_data(checkpoint)) == [
        "layers.0.w",
        "layers.1.w",
        "norm.w",
    ]


def test_only_a_stage_of_a_decoder_that_asks_renames_its_layers() -> None:
    rules = WeightTransform([WeightRenaming(r"^lm\.", "language_model.")])
    named = module_pipeline_model(
        SplitCheckpointConfig, ((GraphRole.DECODER, StageNamedDecoder),), None
    )
    plain = module_pipeline_model(
        SplitCheckpointConfig, ((GraphRole.DECODER, PlainDecoder),), None
    )
    stage = PipelineStage(1, 3, range(4, 6))
    assert _stage_layer_adapter(named, rules, None) is rules
    assert _stage_layer_adapter(plain, rules, stage) is rules
    with pytest.raises(ValueError, match="loads through weight rules"):
        _stage_layer_adapter(named, None, stage)


def test_a_deployment_config_applies_no_runtime_by_default() -> None:
    config = SplitCheckpointConfig()
    assert config.apply_runtime(NonCallableMock(spec=ModuleRuntime)) is config
    assert not config.takes_batch_context_lengths


def test_one_pipeline_model_serves_text_generation_with_or_without_vision() -> (
    None
):
    model = _arch(
        modules={GraphRole.DECODER: VisionDecoder, GraphRole.VISION: ToyVision},
        batching=ToyVisionBatchProcessor,
    ).pipeline_model
    plain = _arch(modules={GraphRole.DECODER: ToyDecoder}).pipeline_model
    assert isinstance(model, type) and isinstance(plain, type)
    assert issubclass(model, ModuleV3DecoderPipelineModel)
    assert issubclass(plain, ModuleV3DecoderPipelineModel)
    assert model.__mro__[1:] == plain.__mro__[1:]
    assert model.vision_cls is ToyVision
    assert plain.vision_cls is None
    assert pickle.loads(pickle.dumps(model)) is model


def test_registered_modules_serve_no_pixel_generation() -> None:
    with pytest.raises(NotImplementedError, match="pixel_generation"):
        registered_pipeline_model(
            PipelineTask.PIXEL_GENERATION,
            ToyConfig,
            ((GraphRole.DECODER, PlainDecoder),),
            None,
        )


def test_a_pipeline_model_without_vision_encodes_no_images() -> None:
    delegating = NonCallableMock(spec=["vision_encoding"], vision_encoding=None)
    assert vision_encoding(delegating) is None
    assert vision_encoding(object()) is None


@pytest.mark.parametrize("enabled", [False, True])
def test_registered_vision_encoding_requires_a_built_module(
    enabled: bool,
) -> None:
    cls = module_pipeline_model(
        ToyConfig,
        ((GraphRole.DECODER, VisionDecoder), (GraphRole.VISION, ToyVision)),
        ToyVisionBatchProcessor,
    )
    model = cls.__new__(cls)
    processor = ToyVisionBatchProcessor.__new__(ToyVisionBatchProcessor)
    model._batch_processor = processor
    if enabled:
        model._vision_module = ToyVision(ToyConfig())
    assert vision_encoding(model) is (processor if enabled else None)


class VideoCountingBatchProcessor(ToyVisionBatchProcessor):
    def pop_vision_metrics(self) -> None:
        return None

    def pop_video_metrics(self) -> VideoEncoderMetrics:
        return VideoEncoderMetrics(num_clips_total=3)


def test_a_pipeline_model_reports_its_batch_processors_video_metrics() -> None:
    cls = module_pipeline_model(
        ToyConfig,
        ((GraphRole.DECODER, VisionDecoder), (GraphRole.VISION, ToyVision)),
        VideoCountingBatchProcessor,
    )
    model = cls.__new__(cls)
    assert isinstance(model, SupportsPooledVisionMetrics)
    model._batch_processor = NonCallableMock(spec=DecoderBatchProcessor)
    assert model.pop_video_metrics() is None
    assert model.pop_vision_metrics() is None
    model._batch_processor = VideoCountingBatchProcessor.__new__(
        VideoCountingBatchProcessor
    )
    assert model.pop_video_metrics() == VideoEncoderMetrics(num_clips_total=3)


def test_the_batch_processor_needs_a_batch_per_replica() -> None:
    with pytest.raises(ValueError, match="expects 2 replica batches"):
        _batch_processor(2).prepare_initial_token_inputs(
            [[_context(1)]],
            kv_cache_inputs=NonCallableMock(spec=KVCacheInputsPerDevice),
        )


class DataParallelDecoder(PlainDecoder):
    supports_data_parallel: ClassVar[bool] = True


class SharedReplicaDecoder(DataParallelDecoder):
    supports_multi_device_replicas: ClassVar[bool] = True


def _data_parallel_model(
    decoder: type[Module[..., Any]], replicas: int, devices: int
) -> Any:
    cls = module_pipeline_model(
        ToyConfig, ((GraphRole.DECODER, decoder),), None
    )
    model = cls.__new__(cls)
    pipeline_config: Any = SimpleNamespace(
        model=SimpleNamespace(
            data_parallel_degree=replicas, pipeline_stage=None
        )
    )
    model.pipeline_config = pipeline_config
    model.devices = [CPU()] * devices
    return model


def test_replicas_span_devices_only_where_the_decoder_supports_it() -> None:
    assert supports_multi_device_replicas(SharedReplicaDecoder)
    assert not supports_multi_device_replicas(DataParallelDecoder)
    with pytest.raises(ValueError, match="one replica per device"):
        _data_parallel_model(DataParallelDecoder, 2, 4)._instantiate_module(
            ToyConfig()
        )
    with pytest.raises(ValueError, match="one replica per device"):
        _data_parallel_model(SharedReplicaDecoder, 2, 3)._instantiate_module(
            ToyConfig()
        )
    shared = _data_parallel_model(SharedReplicaDecoder, 2, 4)
    assert isinstance(shared._instantiate_module(ToyConfig()), Module)
    mesh = shared._device_mesh()
    assert mesh.mesh_shape == (2, 2)
    assert mesh.axis_names == ("dp", "tp")
    # A draft, which knows only the devices and the replicas, lands on its
    # target's mesh.
    assert device_mesh([CPU()] * 4, 2) == mesh
    assert device_mesh([CPU()] * 4, 1).axis_names == ("tp",)
    with pytest.raises(ValueError, match="don't split 3 devices"):
        device_mesh([CPU()] * 3, 2)
    # One replica per device keeps the one-axis mesh.
    assert _data_parallel_model(
        SharedReplicaDecoder, 4, 4
    )._device_mesh().mesh_shape == (4,)


class _TakesContextLengths(DeploymentConfig):
    takes_batch_context_lengths: ClassVar[bool] = True


def test_multi_device_replicas_take_a_context_length_per_device() -> None:
    config = _TakesContextLengths()
    # Two replicas of four: one int32 per device, each its replica's.
    shared = _data_parallel_model(
        SharedReplicaDecoder, 2, 8
    )._batch_context_length_types(config)
    assert shared is not None
    assert len(shared["length"]) == 8
    assert {(t.dtype, t.device) for t in shared["length"]} == {
        (DType.int32, DeviceRef.CPU())
    }
    # One replica per device: one per replica.
    per_replica = _data_parallel_model(
        SharedReplicaDecoder, 4, 4
    )._batch_context_length_types(config)
    assert per_replica is not None
    assert len(per_replica["length"]) == 4


def test_graph_name_defaults_to_the_class_name() -> None:
    assert graph_name(PlainDecoder) == "PlainDecoder"
    assert graph_name(ToyDecoder) == "toy"


def test_a_registration_builds_its_pipeline_model() -> None:
    arch = _arch(modules={GraphRole.DECODER: ToyDecoder})

    model = arch.pipeline_model
    assert isinstance(model, type)
    assert issubclass(model, ModuleV3DecoderPipelineModel)
    assert model.decoder_cls is ToyDecoder
    assert model.model_config_cls is ToyConfig
    assert model.batch_processor_cls is DecoderBatchProcessor
    # One registration is one class, so re-registering doesn't fork it.
    assert _arch(modules={GraphRole.DECODER: ToyDecoder}).pipeline_model is (
        model
    )


def test_a_registration_reads_lora_and_data_parallel_support() -> None:
    targets = (LoRATargetModule("self_attn.o_proj", ("o_proj",)),)

    class LoRADecoder(PlainDecoder):
        lora_targets: ClassVar[tuple[LoRATargetModule, ...]] = targets
        supports_data_parallel: ClassVar[bool] = True

    assert lora_targets(LoRADecoder) == targets
    assert supports_data_parallel(LoRADecoder)
    assert lora_targets(PlainDecoder) == ()
    assert not supports_data_parallel(PlainDecoder)

    model = _arch(modules={GraphRole.DECODER: LoRADecoder}).pipeline_model
    assert isinstance(model, type)
    assert issubclass(model, ModuleV3DecoderPipelineModel)
    assert model.lora_modulev3
    assert model.lora_targets == targets
    plain = _arch(modules={GraphRole.DECODER: PlainDecoder}).pipeline_model
    assert isinstance(plain, type)
    assert issubclass(plain, ModuleV3DecoderPipelineModel)
    assert not plain.lora_modulev3


def test_a_registered_pipeline_model_pickles_as_its_registration() -> None:
    model = _arch(modules={GraphRole.DECODER: ToyDecoder}).pipeline_model
    assert pickle.loads(pickle.dumps(model)) is model


def test_a_draft_context_pipeline_model_pickles_as_its_rebuild() -> None:
    model = _arch(modules={GraphRole.DECODER: ToyDecoder}).pipeline_model
    assert isinstance(model, type)
    assert issubclass(model, ModuleV3DecoderPipelineModel)
    writing = draft_context_pipeline_model(model)
    assert writing is draft_context_pipeline_model(model)
    assert issubclass(writing, model)
    assert writing.__qualname__ == model.__qualname__
    assert pickle.loads(pickle.dumps(writing)) is writing


def test_a_config_with_no_main_model_keeps_its_architecture() -> None:
    """A diffusion manifest has no main model, so the architecture stays what
    the registry resolved."""

    class DiffusionConfig:
        @property
        def model(self) -> Any:
            raise ValueError(
                "No main model configured. For diffusion pipelines, access "
                "component models via pipeline_config.models[<role>]."
            )

    class DiffusionPipelineModel(PipelineModel[Any]):
        pass

    arch = _arch(pipeline_model=DiffusionPipelineModel)
    pipeline_config: Any = DiffusionConfig()
    assert draft_context_architecture(arch, pipeline_config) is arch


@pytest.mark.parametrize(
    "module",
    ["module_registration", "registration_draft", "arch_lookup", "registry"],
)
def test_each_registration_module_imports_first(module: str) -> None:
    """The framework modules import in any order."""
    subprocess.run(
        [sys.executable, "-c", f"import max.pipelines.lib.{module}"],
        check=True,
    )


def test_a_derived_architecture_keeps_its_own_pipeline_model() -> None:
    arch = _arch(modules={GraphRole.DECODER: ToyDecoder})

    class Derived(PipelineModel[Any]):
        pass

    assert replace(arch, pipeline_model=Derived).pipeline_model is Derived


@pytest.mark.parametrize(
    ("modules", "error", "match"),
    [
        ({}, ValueError, "needs a DECODER"),
        ({GraphRole.SAMPLER: PlainDecoder}, ValueError, "framework builds"),
        (
            {GraphRole.DECODER: PlainDecoder, GraphRole.ENCODER: PlainDecoder},
            NotImplementedError,
            "encoder",
        ),
        ({GraphRole.DECODER: ToyConfig}, TypeError, "max.nn.Module"),
        ({GraphRole.DECODER: VisionDecoder}, TypeError, "needs a VISION"),
        (
            {GraphRole.DECODER: VisionDecoder, GraphRole.VISION: PlainDecoder},
            TypeError,
            "needs input_types",
        ),
        (
            {
                GraphRole.DECODER: VisionDecoder,
                GraphRole.VISION: UncallableLayoutVision,
            },
            TypeError,
            "vision_metadata must be a classmethod or a staticmethod",
        ),
        (
            {
                GraphRole.DECODER: VisionDecoder,
                GraphRole.VISION: InstanceLayoutVision,
            },
            TypeError,
            "vision_metadata must be a classmethod or a staticmethod",
        ),
        (
            {
                GraphRole.DECODER: VisionDecoder,
                GraphRole.VISION: InstancePreprocessVision,
            },
            TypeError,
            "vision_preprocess_spec must be a classmethod or a staticmethod",
        ),
        (
            {
                GraphRole.DECODER: VisionDecoder,
                GraphRole.VISION: InstanceVideoPreprocessVision,
            },
            TypeError,
            "vision_preprocess_video_spec must be a classmethod or a"
            " staticmethod",
        ),
        (
            {GraphRole.DECODER: PlainDecoder, GraphRole.VISION: ToyVision},
            TypeError,
            "doesn't consume image embeddings",
        ),
        (
            {GraphRole.DECODER: VisionDecoder, GraphRole.VISION: ToyVision},
            TypeError,
            "implements VisionBatchProcessor",
        ),
        (
            {GraphRole.BLOCK_DIFFUSION: ToyDenoiser},
            ValueError,
            "needs a DECODER",
        ),
        (
            {
                GraphRole.DECODER: PlainDecoder,
                GraphRole.BLOCK_DIFFUSION: ToyConfig,
            },
            TypeError,
            "max.nn.Module",
        ),
        (
            {
                GraphRole.DECODER: PlainDecoder,
                GraphRole.BLOCK_DIFFUSION: UnboundedDenoiser,
            },
            ValueError,
            "max_canvas_batch=0",
        ),
    ],
)
def test_a_malformed_registration_fails(
    modules: dict[str, Any], error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        module_pipeline_model(ToyConfig, tuple(modules.items()), None)


def test_a_registered_vision_module_gives_its_media_layout() -> None:
    """``max export`` reads the layout through the registration, only while
    the ``VISION`` module serves the config."""
    model = module_pipeline_model(
        ToyConfig,
        ((GraphRole.DECODER, VisionDecoder), (GraphRole.VISION, LayoutVision)),
        ToyVisionBatchProcessor,
    )
    pipeline_config: Any = SimpleNamespace()
    assert model.vision_metadata_for(pipeline_config, ToyConfig()) is _LAYOUT
    assert (
        model.vision_metadata_for(
            pipeline_config, SimpleNamespace(serves_images=False)
        )
        is None
    )
    static = module_pipeline_model(
        ToyConfig,
        (
            (GraphRole.DECODER, VisionDecoder),
            (GraphRole.VISION, StaticLayoutVision),
        ),
        ToyVisionBatchProcessor,
    )
    assert static.vision_metadata_for(pipeline_config, ToyConfig()) is _LAYOUT
    without_hook = module_pipeline_model(
        ToyConfig,
        ((GraphRole.DECODER, VisionDecoder), (GraphRole.VISION, ToyVision)),
        ToyVisionBatchProcessor,
    )
    assert (
        without_hook.vision_metadata_for(pipeline_config, ToyConfig()) is None
    )


def test_a_vision_registration_rejects_a_text_batch_processor() -> None:
    modules = {GraphRole.DECODER: VisionDecoder, GraphRole.VISION: ToyVision}
    with pytest.raises(TypeError, match="VisionBatchProcessor"):
        module_pipeline_model(
            ToyConfig, tuple(modules.items()), DecoderBatchProcessor
        )
    assert consumes_vision(VisionDecoder)
    assert not consumes_vision(PlainDecoder)


def test_one_pipeline_model_serves_with_or_without_a_denoiser() -> None:
    denoised = _arch(
        modules={
            GraphRole.DECODER: PlainDecoder,
            GraphRole.BLOCK_DIFFUSION: ToyDenoiser,
        },
    ).pipeline_model
    plain = _arch(modules={GraphRole.DECODER: PlainDecoder}).pipeline_model
    assert isinstance(denoised, type) and isinstance(plain, type)
    assert issubclass(denoised, BlockDiffusionPipelineModel)
    assert issubclass(plain, ModuleV3DecoderPipelineModel)
    assert not issubclass(plain, BlockDiffusionPipelineModel)
    assert denoised.denoiser_cls is ToyDenoiser
    assert pickle.loads(pickle.dumps(denoised)) is denoised


def test_a_block_diffusion_model_reports_no_log_probabilities() -> None:
    # The mixin enters the block-diffusion model's MRO through the decoder
    # pipeline model, but the denoise loop never scores tokens; the OpenAI
    # route and ``generate`` read the claim by identity with the base stub.
    denoised = _arch(
        modules={
            GraphRole.DECODER: PlainDecoder,
            GraphRole.BLOCK_DIFFUSION: ToyDenoiser,
        },
    ).pipeline_model
    plain = _arch(modules={GraphRole.DECODER: PlainDecoder}).pipeline_model
    assert isinstance(denoised, type) and isinstance(plain, type)
    assert issubclass(denoised, PipelineModel)
    assert issubclass(plain, PipelineModel)
    base = PipelineModel.compute_log_probabilities
    assert plain.compute_log_probabilities is not base
    assert denoised.compute_log_probabilities is base


def test_the_denoiser_declares_its_canvas_bound() -> None:
    assert _max_canvas_batch(ToyDenoiser) is None
    assert _max_canvas_batch(BoundedDenoiser) == 3
    bounded = _arch(
        modules={
            GraphRole.DECODER: PlainDecoder,
            GraphRole.BLOCK_DIFFUSION: BoundedDenoiser,
        },
    ).pipeline_model
    unbounded = _arch(
        modules={
            GraphRole.DECODER: PlainDecoder,
            GraphRole.BLOCK_DIFFUSION: ToyDenoiser,
        },
    ).pipeline_model
    assert isinstance(bounded, type) and isinstance(unbounded, type)
    assert issubclass(bounded, BlockDiffusionPipelineModel)
    assert issubclass(unbounded, BlockDiffusionPipelineModel)
    assert bounded.max_canvas_batch == 3
    assert unbounded.max_canvas_batch is None


def test_the_block_diffusion_inputs_are_the_role_contract() -> None:
    kv_params = NonCallableMock(get_symbolic_inputs=lambda: (X,))
    types = _block_diffusion_input_types(kv_params, DeviceRef.CPU(), 7)
    # The graph takes the contract's fields in order, named.
    assert list(types) == [field.name for field in fields(BlockDiffusionInputs)]
    assert list(types) == [
        "tokens",
        "input_row_offsets",
        "sc_logits",
        "sc_enabled",
        "temperature",
        "kv",
    ]
    assert types["tokens"].dtype == DType.int64
    assert types["input_row_offsets"].dtype == DType.uint32
    assert types["sc_logits"].dtype == DType.bfloat16
    assert types["sc_logits"].shape[1] == 7
    assert types["kv"] == (X,)
    # An exported denoiser graph names its inputs and outputs.
    _, inputs_def = tree.flatten(types)
    assert treedef_to_json(inputs_def)["type"] == "block_diffusion_inputs"
    outputs = BlockDiffusionOutputs(
        logits=X, argmax=X, top_k_probs=X, top_k_indices=X, entropy=X
    )
    _, outputs_def = tree.flatten(outputs)
    assert treedef_to_json(outputs_def)["type"] == "block_diffusion_outputs"


def test_a_registration_serves_block_diffusion_beside_vision() -> None:
    """The role combination the DiffusionGemma ModuleV3 port registers."""
    model = module_pipeline_model(
        ToyConfig,
        (
            (GraphRole.DECODER, VisionDecoder),
            (GraphRole.VISION, ToyVision),
            (GraphRole.BLOCK_DIFFUSION, ToyDenoiser),
        ),
        ToyVisionBatchProcessor,
    )
    assert isinstance(model, type)
    assert issubclass(model, BlockDiffusionPipelineModel)
    assert model.decoder_cls is VisionDecoder
    assert model.vision_cls is ToyVision
    assert model.denoiser_cls is ToyDenoiser
    assert pickle.loads(pickle.dumps(model)) is model


def test_a_block_diffusion_registration_selects_its_pipeline() -> None:
    arch = _arch(
        modules={
            GraphRole.DECODER: PlainDecoder,
            GraphRole.BLOCK_DIFFUSION: ToyDenoiser,
        }
    )
    assert architecture_pipeline(arch) is BlockDiffusionTextGenerationPipeline
    plain = _arch(modules={GraphRole.DECODER: PlainDecoder})
    assert architecture_pipeline(plain) is None


@dataclass(frozen=True)
class DenoisedConfig(ToyConfig):
    dtype: DType = DType.float32


def _denoised_model(
    roles: tuple[tuple[str, type[Module[..., Any]]], ...] = (
        (GraphRole.DECODER, PlainDecoder),
        (GraphRole.BLOCK_DIFFUSION, ToyDenoiser),
    ),
) -> Any:
    cls = module_pipeline_model(DenoisedConfig, roles, None)
    model: Any = cls.__new__(cls)
    model.pipeline_config = SimpleNamespace(
        model=SimpleNamespace(pipeline_stage=None, data_parallel_degree=1),
        runtime=PipelineRuntimeConfig(),
    )
    model.logit_row_kind = LogitRows.LAST
    model.taps = ()
    model._lora_manager = None
    model._batch_processor = None
    model.max_batch_size = 1
    model.devices = [CPU()]
    model.device_refs = [DeviceRef.CPU()]
    model.kv_params = NonCallableMock(get_symbolic_inputs=lambda: (X,))
    model._runtime = NonCallableMock(spec=ModuleRuntime, ep=None, mesh=None)
    model._checkpoint = {"gain": np.full(1, 2, dtype=np.float32)}
    return model


def test_the_denoiser_compiles_beside_the_encoder_and_runs_one_step() -> None:
    model = _denoised_model()
    model._load_state_dict = dict
    model._create_model_config = lambda state_dict: DenoisedConfig()
    models = model.load_graphs(InferenceSession(devices=[CPU()]))
    assert set(models) == {GraphRole.DECODER, GraphRole.BLOCK_DIFFUSION}

    canvas = Buffer.from_numpy(np.array([1, 2], np.int64))
    offsets = Buffer.from_numpy(np.array([0, 2], np.uint32))
    sc_logits = Buffer.from_numpy(np.zeros(6, np.uint16)).view(
        DType.bfloat16, [2, 3]
    )
    sc_enabled = Buffer.from_numpy(np.array([1], np.float32))
    temperature = Buffer.from_numpy(np.array([2], np.float32))
    kv = (Buffer.from_numpy(np.full(2, 3, np.float32)),)
    logits, argmax, probs, indices, entropy = model.execute_denoise_step(
        canvas, offsets, sc_logits, sc_enabled, temperature, kv
    )
    # Each output names the input it was fed from, in the contract's order.
    assert logits.shape == (2, 3) and logits.dtype == DType.bfloat16
    np.testing.assert_array_equal(np.from_dlpack(argmax), [2, 4])
    np.testing.assert_array_equal(np.from_dlpack(probs), [2])
    np.testing.assert_array_equal(np.from_dlpack(indices), [0, 6])
    np.testing.assert_array_equal(np.from_dlpack(entropy), [31, 31])


def test_an_eager_decoder_stays_out_of_compilation() -> None:
    model = _denoised_model(((GraphRole.DECODER, PlainDecoder),))
    model._runs_eagerly = True
    model._load_state_dict = dict
    model._create_model_config = lambda state_dict: DenoisedConfig()

    models = model.load_graphs(InferenceSession(devices=[CPU()]))

    assert models == {}
    decoder = model.compiled_modules[GraphRole.DECODER]
    assert isinstance(decoder, _EagerCallable)
    assert isinstance(decoder.module, _DecoderGraph)
    assert isinstance(decoder.module.model, PlainDecoder)


def test_the_block_diffusion_model_reads_the_finalized_config() -> None:
    model = _denoised_model()
    with pytest.raises(AssertionError, match="before the model is built"):
        _ = model.config
    config = DenoisedConfig(finalized=True)
    model._batch_processor = NonCallableMock(config=config)
    assert model.config is config


def test_finalize_config_returns_the_finalized_config() -> None:
    config = ToyConfig()
    finalized = finalize_config(config, _HF_CONFIG, {}, ModelOutputConfig())
    assert isinstance(finalized, ToyConfig)
    assert finalized.finalized
    assert not config.finalized


def test_finalize_config_finalizes_an_in_place_config_on_a_copy() -> None:
    @dataclass
    class InPlace:
        finalized: bool = False

        @classmethod
        def initialize(
            cls,
            pipeline_config: Any,
            model_config: Any = None,
            *,
            max_seq_len: int,
        ) -> Self:
            return cls()

        def get_max_seq_len(self) -> int:
            return 16

        @classmethod
        def calculate_max_seq_len(
            cls, huggingface_config: PreTrainedConfig, model_config: Any
        ) -> int:
            return 16

        def finalize(
            self,
            huggingface_config: PreTrainedConfig,
            state_dict: Mapping[str, Any],
            outputs: ModelOutputConfig,
        ) -> None:
            self.finalized = True

    config = InPlace()
    finalized = finalize_config(config, _HF_CONFIG, {}, ModelOutputConfig())
    assert isinstance(finalized, InPlace)
    assert finalized.finalized
    assert not config.finalized


def test_finalize_config_rejects_another_config_type() -> None:
    @dataclass(frozen=True)
    class Wrong(ToyConfig):
        def finalize(
            self,
            huggingface_config: PreTrainedConfig,
            state_dict: Mapping[str, Any],
            outputs: ModelOutputConfig,
        ) -> Any:
            return object()

    with pytest.raises(TypeError, match="not the config"):
        finalize_config(Wrong(), _HF_CONFIG, {}, ModelOutputConfig())


@pytest.mark.parametrize(
    "config_cls",
    [
        FlintConfig,
        Lfm2VlConfig,
        MuseGlimmerConfig,
        MuseSparkConfig,
        Qwen3VLConfig,
    ],
)
def test_a_decoder_without_a_hidden_state_refuses_a_declared_tap(
    config_cls: type[
        FlintConfig
        | Lfm2VlConfig
        | MuseGlimmerConfig
        | MuseSparkConfig
        | Qwen3VLConfig
    ],
) -> None:
    """The decoder's one logits output serves no tap, so the load stops
    before an export records a leaf nothing fills.
    """
    tap = TapSpec((0,), rows=LogitRows.ALL)
    assert config_cls.tap_layers is TapLayers.NONE
    assert _declared_target_taps(config_cls, tap) == ()
    with pytest.raises(ValueError, match="serves no hidden-state tap"):
        check_taps(config_cls, (tap,))


@pytest.mark.parametrize(
    ("served", "refused", "match"),
    [
        (
            TapLayers.NONE,
            TapSpec((-1,), rows=LogitRows.ALL),
            "serves no hidden",
        ),
        (TapLayers.FINAL, TapSpec((0, 3), rows=LogitRows.ALL), "over layers"),
    ],
)
def test_finalize_config_refuses_a_tap_the_decoder_cannot_fill(
    served: TapLayers, refused: TapSpec, match: str
) -> None:
    """The config's ``tap_layers`` is checked before its ``finalize`` runs,
    and the pairing reads the same declaration."""

    class Declared:
        tap_layers: ClassVar[TapLayers] = served

        def finalize(self, *args: object) -> None:
            raise AssertionError("the check runs first")

    config: Any = Declared()
    with pytest.raises(ValueError, match=match):
        finalize_config(
            config,
            _HF_CONFIG,
            {},
            ModelOutputConfig(taps=(refused,)),
        )
    final = TapSpec((-1,), rows=LogitRows.ALL)
    expected = () if served is TapLayers.NONE else (final,)
    assert _declared_target_taps(Declared, final) == expected
    if served is TapLayers.FINAL:
        check_taps(Declared, (final,))


def test_check_taps_refuses_a_repeated_tap() -> None:
    """Two equal taps would share one named output."""
    tap = TapSpec((-1,), rows=LogitRows.ALL)
    with pytest.raises(ValueError, match="repeated tap"):
        check_taps(ToyConfig, (tap, tap))


@pytest.mark.parametrize(
    ("layers", "final_norm", "match"),
    [
        ((-2,), False, "below -1"),
        ((0, -1), True, "not to several"),
    ],
)
def test_a_tap_cannot_name_no_single_layer(
    layers: tuple[int, ...], final_norm: bool, match: str
) -> None:
    """The declaration refuses at construction, outside any registration."""
    with pytest.raises(ValueError, match=match):
        TapSpec(layers, final_norm=final_norm)


def test_a_tap_names_a_layer() -> None:
    with pytest.raises(ValueError, match="at least one layer"):
        TapSpec(())


def test_a_tap_takes_the_rows_the_deployment_stages() -> None:
    """Only a verify deployment builds each request's trailing rows, so any
    other row kind would hand a verify-rows tap its last-row buffer.
    """
    verify = TapSpec((-1,), rows=LogitRows.VERIFY)
    for kind in (LogitRows.LAST, LogitRows.ALL):
        with pytest.raises(ValueError, match="serves no tap with verify"):
            ModelOutputConfig(logit_row_kind=kind, taps=(verify,))
    ModelOutputConfig(logit_row_kind=LogitRows.VERIFY, taps=(verify,))


def test_a_pairing_declares_no_tap_its_target_does_not_serve() -> None:
    """A draft's read tap reaches only a target built to return it.

    Muse-Spark's DSpark draft reads the target's layers through its own
    adapter, so the pairing declares no tap there. A tap-serving target
    keeps the draft's tap.
    """
    tap = TapSpec((0,), rows=LogitRows.ALL)
    assert _declared_target_taps(MuseSparkConfig, tap) == ()
    assert _declared_target_taps(ToyConfig, tap) == (tap,)


def test_a_pairing_declares_no_inner_tap_to_a_final_only_target() -> None:
    """A final-only target would refuse the draft's inner-layer tap in
    ``finalize_config``, so the pairing leaves the adapter to read it."""

    class FinalOnly:
        tap_layers: ClassVar[TapLayers] = TapLayers.FINAL

    inner = TapSpec((0, 3), rows=LogitRows.ALL)
    final = TapSpec((-1,), rows=LogitRows.ALL)
    assert _declared_target_taps(FinalOnly, inner) == ()
    assert _declared_target_taps(FinalOnly, final) == (final,)


def test_a_legacy_pairing_declares_the_tap_its_target_serves() -> None:
    """A legacy target builds through its ``PipelineModel`` class, which has
    no builder, so the pairing reads the tap off the class's config."""
    tap = TapSpec((0,), rows=LogitRows.ALL)

    class LegacyToyModel(PipelineModel[TextContext]):
        model_config_cls: ClassVar[type[ToyConfig]] = ToyConfig

    arch = _arch(pipeline_model=LegacyToyModel)
    assert _declared_target_taps(_config_cls(arch), tap) == (tap,)


_EP = NonCallableMock(spec=EPConfig)


@dataclass(frozen=True)
class TargetConfig(ToyConfig, ExpertParallelDeploymentConfig):
    """Records what the target builder completes it with."""

    kv_params: object = None
    dtype: DType = DType.float32
    outputs: ModelOutputConfig | None = None
    runtime: ModuleRuntime | None = None

    def finalize(
        self,
        huggingface_config: PreTrainedConfig,
        state_dict: Mapping[str, Any],
        outputs: ModelOutputConfig,
    ) -> TargetConfig:
        return replace(self, finalized=True, outputs=outputs)

    def expert_parallel_config(self, runtime: ModuleRuntime) -> EPConfig:
        return _EP

    def apply_runtime(self, runtime: ModuleRuntime) -> Self:
        return replace(self, runtime=runtime)


class MeshDecoder(ToyDecoder):
    """Records the config and mesh it was constructed with."""

    def __init__(self, config: ToyConfig) -> None:
        super().__init__(config)
        self.config = config
        self.mesh = defaults()[1]


def _target_context(started: list[EPConfig], *, ep_size: int) -> Any:
    def start(ep: EPConfig) -> EPConfig:
        started.append(ep)
        return ep

    return SimpleNamespace(
        pipeline_config=SimpleNamespace(
            model=SimpleNamespace(data_parallel_degree=1),
            runtime=SimpleNamespace(
                max_batch_input_tokens=8,
                ep_size=ep_size,
                ep_use_allreduce=False,
                ep_backend="nvshmem",
                ep_node_id=-1,
            ),
        ),
        weights=object(),
        adapter=None,
        kv_params=SimpleNamespace(devices=[DeviceRef.CPU()]),
        max_seq_len=16,
        max_batch_total_tokens=32,
        memory_plan=SimpleNamespace(planned_max_batch_size=5),
        huggingface_config=_HF_CONFIG,
        logit_row_kind=LogitRows.VERIFY,
        taps=(TapSpec((-1,), final_norm=True, rows=LogitRows.ALL),),
        target_layer_ids=(3, 7),
        start_ep=start,
    )


def test_a_composed_decoder_completes_its_config_as_serving_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weight = np.zeros(2, dtype=np.float32)
    monkeypatch.setattr(
        "max.pipelines.lib.module_registration.parse_state_dict_from_weights",
        lambda *args, **kwargs: {"scale.weight": weight},
    )
    model = module_pipeline_model(
        TargetConfig, ((GraphRole.DECODER, MeshDecoder),), None
    )
    started: list[EPConfig] = []
    context = _target_context(started, ep_size=2)
    builder = RegisteredDecoderBuilder(model)
    module, config = builder.build_module(context)
    assert isinstance(module, MeshDecoder) and module.config is config
    assert module.mesh.axis_names == ("tp",)
    assert module.mesh.devices == (CPU(),)
    assert isinstance(config, TargetConfig) and config.finalized
    assert config.kv_params is context.kv_params
    assert config.outputs == ModelOutputConfig(
        logit_row_kind=LogitRows.VERIFY,
        taps=(TapSpec((-1,), final_norm=True, rows=LogitRows.ALL),),
        target_layer_ids=(3, 7),
    )
    # Expert parallelism starts through the caller, which shares it.
    assert started == [_EP]
    assert config.runtime is not None
    assert config.runtime.ep is _EP
    assert config.runtime.max_batch_total_tokens == 32
    assert config.runtime.max_batch_size == 5
    assert builder.checkpoint_weights(context, config) == {
        "scale.weight": weight
    }
    assert builder.checkpoint_weights(context, config) == {}


def test_a_modulev3_model_initializes_expert_parallelism_with_max_nn_ep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cls = module_pipeline_model(
        TargetConfig, ((GraphRole.DECODER, MeshDecoder),), None
    )
    model: Any = cls.__new__(cls)
    model.pipeline_config = SimpleNamespace(
        model=SimpleNamespace(
            data_parallel_degree=1, huggingface_config=_HF_CONFIG
        ),
        runtime=SimpleNamespace(
            enable_shape_bucketing=False,
            max_batch_input_tokens=8,
            ep_size=2,
            ep_use_allreduce=False,
            ep_backend="nvshmem",
            ep_node_id=-1,
        ),
    )
    model.arch_config = TargetConfig()
    model.logit_row_kind = LogitRows.LAST
    model.taps = ()
    model.memory_plan = SimpleNamespace(planned_max_batch_total_tokens=32)
    model.devices = [CPU(), CPU()]
    model.max_batch_size = 4
    model._session = NonCallableMock(spec=InferenceSession)
    started: list[object] = []

    def initialize(
        self: object, session: object, ep: object, mesh: object
    ) -> tuple[object, None, dict[str, object]]:
        started.append(ep)
        return ep, None, {}

    monkeypatch.setattr(ExpertParallelInputs, "initialize", initialize)
    config = model._create_model_config({})
    assert started == [_EP]
    assert config.runtime.ep is _EP


def test_a_composed_decoder_takes_no_expert_parallelism_unasked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "max.pipelines.lib.module_registration.parse_state_dict_from_weights",
        lambda *args, **kwargs: {},
    )
    model = module_pipeline_model(
        TargetConfig, ((GraphRole.DECODER, MeshDecoder),), None
    )
    started: list[EPConfig] = []
    _, config = RegisteredDecoderBuilder(model).build_module(
        _target_context(started, ep_size=1)
    )
    assert started == []
    assert config.runtime is not None and config.runtime.ep is None


def test_a_composed_decoder_refuses_state_it_would_not_get() -> None:
    model: Any = SimpleNamespace(decoder_cls=StatefulDecoder)
    with pytest.raises(NotImplementedError, match="composed module"):
        RegisteredDecoderBuilder(model).build_module(
            _target_context([], ep_size=1)
        )


@dataclass(frozen=True)
class VisionTargetConfig(TargetConfig):
    weight_prefixes: ClassVar[Mapping[str, str]] = {
        GraphRole.DECODER: "decoder.",
        GraphRole.VISION: "vision.",
    }


class VisionMeshDecoder(MeshDecoder):
    consumes_vision: ClassVar[bool] = True


class ScaleVision(Module[[Tensor], Tensor]):
    graph_name: ClassVar[str] = "toy_vision"

    def __init__(self, config: VisionTargetConfig) -> None:
        super().__init__()
        self.scale = Scale()

    def input_types(self) -> tuple[TensorType, ...]:
        return (X,)

    def forward(self, pixels: Tensor) -> Tensor:
        return self.scale(pixels)


class DisabledVision(ScaleVision):
    @classmethod
    def is_enabled(cls, config: VisionTargetConfig) -> bool:
        return False


@pytest.mark.parametrize(
    ("vision", "builds"),
    [(ScaleVision, True), (DisabledVision, False), (None, False)],
)
def test_a_composed_decoder_builds_its_registered_vision_graph(
    monkeypatch: pytest.MonkeyPatch,
    vision: type[ScaleVision] | None,
    builds: bool,
) -> None:
    """A speculative pairing builds the target's VISION module beside it,
    from the config and checkpoint the decoder is built from."""
    vision_weight = np.full(2, 3, dtype=np.float32)
    monkeypatch.setattr(
        "max.pipelines.lib.module_registration.parse_state_dict_from_weights",
        lambda *args, **kwargs: {
            "decoder.scale.weight": np.zeros(2, dtype=np.float32),
            "vision.scale.weight": vision_weight,
        },
    )
    modules: tuple[tuple[str, type[Module[..., Any]]], ...] = (
        (GraphRole.DECODER, VisionMeshDecoder if vision else MeshDecoder),
    )
    if vision is not None:
        modules += ((GraphRole.VISION, vision),)
    model = module_pipeline_model(
        VisionTargetConfig,
        modules,
        ToyVisionBatchProcessor if vision is not None else None,
    )
    context = _target_context([], ep_size=1)
    builder = RegisteredDecoderBuilder(model)
    decoder, config = builder.build_module(context)
    assert isinstance(decoder, MeshDecoder)
    spec = builder.build_vision(context, config, CPU())
    assert (spec is not None) is builds
    if spec is not None:
        assert isinstance(spec.module, ScaleVision)
        assert spec.name == "toy_vision"
        assert tuple(spec.input_types) == (X,)
        assert spec.weights is not None
        assert list(spec.weights) == ["scale.weight"]
        np.testing.assert_array_equal(
            np.from_dlpack(spec.weights["scale.weight"]), vision_weight
        )


@dataclass(frozen=True)
class StagedConfig(ToyConfig):
    """Builds the layers of the stage the pipeline config carries."""

    layers: range = range(2)
    dtype: DType = DType.float32

    @classmethod
    def initialize(
        cls,
        pipeline_config: Any,
        model_config: Any = None,
        *,
        max_seq_len: int,
    ) -> Self:
        stage = pipeline_config.model.pipeline_stage
        return cls() if stage is None else cls(layers=stage.layers)


class StagedDecoder(Module[[DecoderInputs], Any]):
    """Scales its input once per layer, each layer under its global name."""

    supports_pipeline_stages: ClassVar[bool] = True

    def __init__(self, config: StagedConfig) -> None:
        super().__init__()
        self.config = config
        for i in config.layers:
            setattr(self, f"layer_{i}", Scale())

    def forward(self, inputs: DecoderInputs) -> Any:
        h = (
            inputs.kv[0]
            if inputs.stage_boundary is None
            else inputs.stage_boundary[0]
        )
        for i in self.config.layers:
            h = getattr(self, f"layer_{i}")(h)
        if self.config.layers.stop < 2:
            return (h,)
        return DecoderOutputs(next_token_logits=h)


class StagedVisionDecoder(StagedDecoder):
    consumes_vision: ClassVar[bool] = True


def _staged_model(
    decoder: type[Module[..., Any]],
    stage: PipelineStage | None,
    *,
    vision: type[Module[..., Any]] | None = None,
) -> Any:
    modules: tuple[tuple[str, type[Module[..., Any]]], ...] = (
        (GraphRole.DECODER, decoder),
    )
    if vision is not None:
        modules += ((GraphRole.VISION, vision),)
    cls = module_pipeline_model(
        StagedConfig,
        modules,
        ToyVisionBatchProcessor if vision is not None else None,
    )
    model: Any = cls.__new__(cls)
    pipeline_config: Any = SimpleNamespace(
        model=SimpleNamespace(pipeline_stage=stage, data_parallel_degree=1),
        runtime=PipelineRuntimeConfig(),
        draft_model=None,
        speculative=None,
    )
    model.pipeline_config = pipeline_config
    model.logit_row_kind = LogitRows.LAST
    model.taps = ()
    model._lora_manager = None
    model._batch_processor = None
    model.max_batch_size = 1
    model.devices = [CPU()]
    model.device_refs = [DeviceRef.CPU()]
    model.kv_params = NonCallableMock(get_symbolic_inputs=lambda: (X,))
    model._runtime = NonCallableMock(spec=ModuleRuntime, ep=None, mesh=None)
    model._checkpoint = {
        f"layer_{i}.weight": np.full(2, i + 2, dtype=np.float32)
        for i in range(2)
    }
    return model


def test_a_staged_decoder_is_a_pipelined_model() -> None:
    assert supports_pipeline_stages(StagedDecoder)
    assert not supports_pipeline_stages(PlainDecoder)
    staged = module_pipeline_model(
        StagedConfig, ((GraphRole.DECODER, StagedDecoder),), None
    )
    plain = module_pipeline_model(
        StagedConfig, ((GraphRole.DECODER, PlainDecoder),), None
    )
    assert issubclass(staged, PipelinedModel)
    assert not issubclass(plain, PipelinedModel)


def test_a_stage_before_the_last_traces_what_it_hands_on() -> None:
    stage = PipelineStage(0, 2, range(1), trace_only=True)
    model = _staged_model(StagedDecoder, stage)
    with pytest.raises(StageTraced) as traced:
        model.graph_specs(StagedConfig(layers=stage.layers))
    assert traced.value.boundary_types == (X,)


def test_a_stage_whose_class_resolves_no_draft_refuses_its_draft_model() -> (
    None
):
    stage = PipelineStage(1, 2, range(1, 2), boundary_types=(X,))
    model = _staged_model(StagedDecoder, stage)
    model.pipeline_config.draft_model = SimpleNamespace()
    with pytest.raises(ValueError, match="architecture_for_config"):
        model.graph_specs(StagedConfig(layers=stage.layers))


def test_a_data_parallel_stage_refuses_to_write_a_draft_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stage that runs replicas can't write a draft's context."""
    stage = PipelineStage(1, 2, range(1, 2), boundary_types=(X,))
    model = _staged_model(StagedDecoder, stage)
    model.pipeline_config.draft_model = SimpleNamespace()
    model.pipeline_config.model.data_parallel_degree = 2
    monkeypatch.setattr(
        type(model),
        "draft_context_builder",
        classmethod(lambda cls, pipeline_config: object()),
    )
    with pytest.raises(ValueError, match="data parallelism"):
        model.graph_specs(StagedConfig(layers=stage.layers))


def test_a_later_stage_starts_from_the_boundary_with_its_own_weights() -> None:
    stage = PipelineStage(1, 2, range(1, 2), boundary_types=(X,))
    model = _staged_model(StagedDecoder, stage)
    spec = model.graph_specs(StagedConfig(layers=stage.layers))[
        GraphRole.DECODER
    ]
    (inputs,) = spec.input_types
    assert isinstance(inputs, DecoderGraphInputs)
    # The boundary comes after every other input.
    assert list(inputs)[-1] == "stage_boundary"
    assert isinstance(inputs["stage_boundary"], StageBoundary)
    assert inputs["stage_boundary"] == StageBoundary(values=(X,))
    assert set(spec.weights) == {"layer_1.weight"}
    run = spec.module.compile(*spec.input_types, weights=spec.weights)
    (logits,) = run.execute_raw(
        Buffer.from_numpy(np.zeros(1, np.int64)),
        Buffer.from_numpy(np.array([0, 1], np.uint32)),
        Buffer.from_numpy(np.full(2, 4, np.float32)),
        Buffer.from_numpy(np.full(2, 5, np.float32)),
    )
    np.testing.assert_array_equal(np.from_dlpack(logits), np.full(2, 15))


def test_the_bound_inputs_keep_a_nested_stage_boundary_last() -> None:
    types = decoder_input_types(
        NonCallableMock(
            get_symbolic_inputs=lambda: (
                KVCacheInputsPerDevice(_KV_BLOCKS, X, X, X, X, X),
            )
        ),
        DeviceRef.CPU(),
    )
    types["stage_boundary"] = StageBoundary(values=(X, X))
    processor = _batch_processor(1)
    processor.bind_input_tree(types)
    kv_buffer, h, skip = (
        Buffer.from_numpy(np.full(2, value, np.float32)) for value in (1, 2, 3)
    )
    kv = KVCacheInputsPerDevice(
        kv_buffer, kv_buffer, kv_buffer, kv_buffer, kv_buffer, kv_buffer
    )
    inputs = processor.prepare_initial_token_inputs(
        [[_context(1)]], kv_cache_inputs=(kv,)
    )
    inputs.stage_boundary = StageBoundary(values=(h, skip))
    assert inputs.buffers[-2:] == (h, skip)


def test_an_exported_stage_before_the_last_hands_on_a_hidden_states_group() -> (
    None
):
    stage = PipelineStage(0, 2, range(1))
    model = _staged_model(StagedDecoder, stage)
    spec = model.graph_specs(StagedConfig(layers=stage.layers))[
        GraphRole.DECODER
    ]
    outputs = _returned_types(spec)
    assert isinstance(outputs, GroupedDecoderOutputs)
    assert isinstance(outputs["hidden_states"], HiddenStates)
    assert outputs["hidden_states"]["stage_boundary"] == (X,)


class DeclaredVisionDecoder(StagedVisionDecoder):
    """Declares image inputs on device zero whether or not images are served."""

    @classmethod
    def vision_input_types(
        cls, config: StagedConfig, mesh: DeviceMesh
    ) -> VisionInputs[TensorType]:
        return VisionInputs(
            embeddings=TensorType(
                DType.float32, ["num_image_tokens", 2], device=DeviceRef.CPU()
            ),
            scatter_indices=TensorType(
                DType.int32, ["total_image_tokens"], device=DeviceRef.CPU()
            ),
        )


class DeclaredVisionLayoutDecoder(StagedVisionDecoder):
    """Declares image inputs replicated on its mesh."""

    @classmethod
    def vision_input_types(
        cls, config: StagedConfig, mesh: DeviceMesh
    ) -> VisionInputs[TensorLayout]:
        return decoder_vision_input_types(mesh, DType.float32, 2)


@pytest.mark.parametrize(
    "decoder", [DeclaredVisionDecoder, DeclaredVisionLayoutDecoder]
)
def test_declared_vision_inputs_are_fed_while_the_vision_module_is_off(
    decoder: type[StagedVisionDecoder],
) -> None:
    model = _staged_model(decoder, None, vision=DisabledVision)
    model._batch_processor = _batch_processor(1)
    specs = model.graph_specs(StagedConfig())
    assert GraphRole.VISION not in specs
    assert vision_encoding(model) is None
    (input_types,) = specs[GraphRole.DECODER].input_types
    assert "vision" in input_types
    declared = sum(
        leaf.mesh.num_devices if isinstance(leaf, TensorLayout) else 1
        for leaf in tree.leaves(input_types)
    )
    inputs = model.prepare_initial_token_inputs(
        [[_context(1)]],
        kv_cache_inputs=(Buffer.zeros((2,), dtype=DType.float32),),
    )
    assert len(inputs.buffers) == declared
    assert [tuple(b.shape) for b in inputs.vision_embeddings] == [(0, 2)]
    assert [tuple(b.shape) for b in inputs.vision_scatter_indices] == [(0,)]


class NestedStagedDecoder(StagedDecoder):
    """Hands the next stage a dictionary that nests a tuple."""

    def forward(self, inputs: DecoderInputs) -> Any:
        if inputs.stage_boundary is None:
            h, skip = inputs.kv[0], inputs.kv[0]
        else:
            h, (skip,) = (
                inputs.stage_boundary["h"],
                inputs.stage_boundary["skip"],
            )
        for i in self.config.layers:
            h = getattr(self, f"layer_{i}")(h)
        if self.config.layers.stop < 2:
            return {"h": h, "skip": (skip,)}
        return DecoderOutputs(next_token_logits=h + skip)


def test_the_next_stage_takes_the_tree_the_last_one_returned() -> None:
    first = PipelineStage(0, 2, range(1), trace_only=True)
    with pytest.raises(StageTraced) as traced:
        _staged_model(NestedStagedDecoder, first).graph_specs(
            StagedConfig(layers=first.layers)
        )
    boundary = traced.value.boundary_types
    assert boundary == {"h": X, "skip": (X,)}
    stage = PipelineStage(1, 2, range(1, 2), boundary_types=boundary)
    spec = _staged_model(NestedStagedDecoder, stage).graph_specs(
        StagedConfig(layers=stage.layers)
    )[GraphRole.DECODER]
    run = spec.module.compile(*spec.input_types, weights=spec.weights)
    (logits,) = run.execute_raw(
        Buffer.from_numpy(np.zeros(1, np.int64)),
        Buffer.from_numpy(np.array([0, 1], np.uint32)),
        Buffer.from_numpy(np.full(2, 4, np.float32)),
        Buffer.from_numpy(np.full(2, 5, np.float32)),
        Buffer.from_numpy(np.full(2, 7, np.float32)),
    )
    np.testing.assert_array_equal(np.from_dlpack(logits), np.full(2, 22))


def test_only_the_first_stage_encodes_images() -> None:
    stage = PipelineStage(1, 2, range(1, 2), boundary_types=(X,))
    model = _staged_model(StagedVisionDecoder, stage, vision=ToyVision)
    model._batch_processor = NonCallableMock(spec=ToyVisionBatchProcessor)
    model._load_state_dict = dict
    model._create_model_config = lambda state_dict: StagedConfig(
        layers=stage.layers
    )
    models = model.load_graphs(InferenceSession(devices=[CPU()]))
    assert list(models) == [GraphRole.DECODER]
    model._batch_processor.bind_vision_encoder.assert_not_called()


class SignalLayoutDecoder(PlainDecoder):
    """Takes the signal buffers after the batch, as a graph-API graph does."""

    input_layout: ClassVar[tuple[str, ...]] = (
        "tokens",
        "input_row_offsets",
        "signals",
        "kv",
    )


def test_a_decoder_places_its_signal_buffers_by_its_input_layout() -> None:
    spec = _staged_model(SignalLayoutDecoder, None).graph_specs(StagedConfig())[
        GraphRole.DECODER
    ]
    assert spec.signal_buffer_index == 2
    plain = _staged_model(PlainDecoder, None).graph_specs(StagedConfig())[
        GraphRole.DECODER
    ]
    assert plain.signal_buffer_index is None


class DeviceGraphDecoder(PlainDecoder):
    supports_device_graph_synthesis: ClassVar[bool] = True


@pytest.mark.parametrize(
    ("decoder", "synthesis", "expected"),
    [
        (DeviceGraphDecoder, True, True),
        (DeviceGraphDecoder, False, False),
        (PlainDecoder, True, False),
    ],
)
def test_only_an_opted_in_decoder_compiles_as_a_device_graph(
    decoder: type[Module[..., Any]], synthesis: bool, expected: bool
) -> None:
    model = _staged_model(decoder, None)
    model.pipeline_config.runtime = PipelineRuntimeConfig(
        experimental_device_graph_synthesis=synthesis
    )
    spec = model.graph_specs(StagedConfig())[GraphRole.DECODER]
    assert spec.is_device_graph is expected


@dataclass(frozen=True)
class ContextLengthConfig(StagedConfig, DeploymentConfig):
    takes_batch_context_lengths: ClassVar[bool] = True


class TotalContextLengthDecoder(PlainDecoder):
    takes_total_context_length: ClassVar[bool] = True


def test_a_decoder_can_take_the_total_context_length() -> None:
    def lengths(decoder: type[Module[..., Any]]) -> dict[str, list[object]]:
        spec = _staged_model(decoder, None).graph_specs(ContextLengthConfig())[
            GraphRole.DECODER
        ]
        (inputs,) = spec.input_types
        assert isinstance(inputs, DecoderGraphInputs)
        group = inputs["batch_context_lengths"]
        assert isinstance(group, BatchContext)
        return {field: list(types) for field, types in group.items()}

    cpu = DeviceRef.CPU()
    assert lengths(PlainDecoder) == {
        "length": [TensorType(DType.int32, [1], device=cpu)]
    }
    assert lengths(TotalContextLengthDecoder) == {
        "total_length": [TensorType(DType.uint32, [1], device=cpu)]
    }


def test_a_decoder_without_stages_refuses_one() -> None:
    stage = PipelineStage(0, 2, range(1))
    with pytest.raises(ValueError, match="doesn't build pipeline stages"):
        _staged_model(PlainDecoder, stage).graph_specs(StagedConfig())


def test_shape_bucketing_wraps_the_decoder_before_a_stage_traces() -> None:
    bucketing = PipelineRuntimeConfig(enable_shape_bucketing=True)
    model = _staged_model(PlainDecoder, None)
    model.pipeline_config.runtime = bucketing
    spec = model.graph_specs(StagedConfig())[GraphRole.DECODER]
    assert isinstance(spec.module, DecodeBuckets)

    stage = PipelineStage(0, 2, range(1), trace_only=True)
    staged = _staged_model(StagedDecoder, stage)
    staged.pipeline_config.runtime = bucketing
    with pytest.raises(ValueError, match="enable_shape_bucketing"):
        staged.graph_specs(StagedConfig(layers=stage.layers))


_SCRATCH = BufferType(DType.float32, [2, 3], device=DeviceRef.CPU())


class ScratchDecoder(PlainDecoder):
    """Declares one workspace buffer, sized from the largest batch."""

    @classmethod
    def scratch_types(
        cls, config: ToyConfig, *, max_batch_size: int, devices: Any
    ) -> tuple[BufferType, ...]:
        del config
        return tuple(
            BufferType(DType.float32, [2, max_batch_size], device=device)
            for device in (DeviceRef.from_device(d) for d in devices)
        )


def test_a_decoder_without_workspace_gets_none() -> None:
    assert (
        build_decoder_scratch(
            PlainDecoder, ToyConfig(), max_batch_size=3, devices=[CPU()]
        )
        is None
    )


def test_workspace_is_allocated_once_at_its_declared_size() -> None:
    scratch = build_decoder_scratch(
        ScratchDecoder, ToyConfig(), max_batch_size=3, devices=[CPU()]
    )
    assert scratch is not None
    assert scratch.input_types == (_SCRATCH,)
    (buffer,) = scratch.buffers
    assert buffer.shape == (2, 3)
    assert buffer.dtype == DType.float32


@pytest.mark.parametrize(
    ("declared", "error"),
    [
        (X, TypeError),
        (
            BufferType(DType.float32, ["rows"], device=DeviceRef.CPU()),
            ValueError,
        ),
    ],
)
def test_workspace_must_be_static_buffers(
    declared: Any, error: type[Exception]
) -> None:
    class Declares(PlainDecoder):
        @classmethod
        def scratch_types(cls, config: Any, **kwargs: Any) -> tuple[Any, ...]:
            return (declared,)

    with pytest.raises(error):
        build_decoder_scratch(
            Declares, ToyConfig(), max_batch_size=3, devices=[CPU()]
        )


def test_workspace_follows_the_state_inputs() -> None:
    kv_params = NonCallableMock(get_symbolic_inputs=lambda: (X,))
    types = decoder_input_types(
        kv_params, DeviceRef.CPU(), state=(X,), scratch=(_SCRATCH,)
    )
    assert list(types)[-2:] == ["state", "scratch"]
    scratch = types["scratch"]
    assert isinstance(scratch, DecoderGraphScratch)
    assert scratch == {"buffers": (_SCRATCH,)}


def test_every_batch_passes_the_same_workspace_last() -> None:
    processor = _batch_processor(1)
    scratch = bind_decoder_scratch(
        ScratchDecoder,
        ToyConfig(),
        processor,
        max_batch_size=3,
        devices=[CPU()],
    )
    assert scratch is not None
    kv = NonCallableMock(spec=KVCacheInputsPerDevice)
    first, second = (
        processor.prepare_initial_token_inputs(
            [[_context(1, 2)]], kv_cache_inputs=kv
        )
        for _ in range(2)
    )
    assert first.scratch == second.scratch == scratch.buffers
    assert first.buffers[-1] is scratch.buffers[0]
    symbolic = processor.get_symbolic_inputs(
        kv_params=NonCallableMock(get_symbolic_inputs=lambda: (X,)),
        device_refs=[DeviceRef.CPU()],
    )
    assert symbolic[-1] == _SCRATCH


def test_only_the_decoder_batch_processor_passes_workspace() -> None:
    with pytest.raises(TypeError, match="DecoderBatchProcessor"):
        bind_decoder_scratch(
            ScratchDecoder,
            ToyConfig(),
            object(),
            max_batch_size=3,
            devices=[CPU()],
        )


class ScratchReader(Module[[DecoderInputs], DecoderOutputs]):
    def __init__(self, config: ToyConfig) -> None:
        super().__init__()

    def forward(self, inputs: DecoderInputs) -> DecoderOutputs:
        assert inputs.scratch is not None
        (scratch,) = inputs.scratch
        return DecoderOutputs(next_token_logits=inputs.kv[0] + scratch[0])


def test_the_graph_hands_the_decoder_its_workspace() -> None:
    workspace = BufferType(DType.float32, [1, 2], device=DeviceRef.CPU())
    types = _toy_input_types(scratch=DecoderGraphScratch(buffers=(workspace,)))
    types["kv"] = (X,)
    run = _DecoderGraph(
        ScratchReader(ToyConfig()), derived_rows=LogitRows.LAST
    ).compile(types)
    (logits,) = run.execute_raw(
        *(Buffer.from_numpy(np.full(2, 1, np.float32)) for _ in range(4)),
        Buffer.from_numpy(np.full((1, 2), 2, np.float32)),
    )
    np.testing.assert_array_equal(np.from_dlpack(logits), np.full(2, 3))


@dataclass(frozen=True)
class RuntimeRecordingConfig(ToyConfig, DeploymentConfig):
    runtime: ModuleRuntime | None = None

    def apply_runtime(self, runtime: ModuleRuntime) -> Self:
        return replace(self, runtime=runtime)


def _deployed_model(config: RuntimeRecordingConfig) -> Any:
    cls = module_pipeline_model(
        type(config), ((GraphRole.DECODER, PlainDecoder),), None
    )
    model: Any = cls.__new__(cls)
    pipeline_config: Any = SimpleNamespace(
        model=SimpleNamespace(
            data_parallel_degree=1, huggingface_config=_HF_CONFIG
        ),
        runtime=SimpleNamespace(
            enable_shape_bucketing=False,
            max_batch_input_tokens=8,
            ep_size=1,
            ep_use_allreduce=False,
            ep_backend="nvshmem",
            ep_node_id=-1,
        ),
    )
    model.pipeline_config = pipeline_config
    model.arch_config = config
    model.logit_row_kind = LogitRows.LAST
    model.taps = ()
    model.devices = [CPU()]
    model.max_batch_size = 7
    model.memory_plan = SimpleNamespace(planned_max_batch_total_tokens=64)
    return model


def test_the_deployment_carries_the_planned_batch_size() -> None:
    config = _deployed_model(RuntimeRecordingConfig())._create_model_config({})
    assert isinstance(config, RuntimeRecordingConfig)
    assert config.runtime is not None
    assert config.runtime.max_batch_size == 7
    assert config.runtime.max_batch_total_tokens == 64


def test_bound_token_positions_follow_each_context() -> None:
    position_type = TensorType(
        DType.uint32, ["total_seq_len"], device=DeviceRef.CPU()
    )
    types = decoder_input_types(
        NonCallableMock(get_symbolic_inputs=lambda: (X,)),
        DeviceRef.CPU(),
        token_positions=position_type,
    )
    processor = _batch_processor(1)
    processor.bind_input_tree(types)
    inputs = processor.prepare_initial_token_inputs(
        [[_context(1, 2, position=5), _context(3, position=9)]],
        kv_cache_inputs=NonCallableMock(spec=KVCacheInputsPerDevice),
    )
    assert inputs.token_positions is not None
    np.testing.assert_array_equal(inputs.token_positions.to_numpy(), [3, 4, 8])
    assert inputs.input_fields().token_positions is inputs.token_positions


class _MRoPEBatchProcessor(DecoderBatchProcessor):
    """Fills each token's three axes with its absolute position."""

    def token_positions(
        self, context_batch: Sequence[TextContext], position_type: TensorType
    ) -> np.ndarray:
        flat = super().token_positions(context_batch, position_type)
        return np.stack([flat, flat + 10, flat + 20])


def test_multi_axis_token_positions_are_an_mrope_positions_group() -> None:
    position_type = TensorType(
        DType.int64, [3, "total_seq_len"], device=DeviceRef.CPU()
    )
    types = decoder_input_types(
        NonCallableMock(get_symbolic_inputs=lambda: (X,)),
        DeviceRef.CPU(),
        token_positions=position_type,
    )
    # A serving engine feeds M-RoPE positions by the group's kind.
    group = types["token_positions"]
    assert isinstance(group, MRoPEPositions)
    assert dict(group) == {"position_ids": position_type}

    processor = _batch_processor(1, cls=_MRoPEBatchProcessor)
    processor.bind_input_tree(types)
    inputs = processor.prepare_initial_token_inputs(
        [[_context(1, 2, position=5), _context(3, position=9)]],
        kv_cache_inputs=NonCallableMock(spec=KVCacheInputsPerDevice),
    )
    assert inputs.token_positions is not None
    np.testing.assert_array_equal(
        inputs.token_positions.to_numpy(),
        [[3, 4, 8], [13, 14, 18], [23, 24, 28]],
    )
    # The decoder reads them as one tensor.
    assert _decoder_fields(types)["token_positions"] is position_type
    assert inputs.input_fields().token_positions is inputs.token_positions


def test_constant_input_buffers_share_the_declared_tree() -> None:
    buffer = Buffer.from_numpy(np.zeros(2, np.float32))
    constants = ConstantInputs(
        input_types={"table": (X,)}, buffers={"table": (buffer,)}
    )
    assert constants.buffers == {"table": (buffer,)}
    with pytest.raises(ValueError):
        ConstantInputs(
            input_types={"table": (X,)}, buffers={"other": (buffer,)}
        )


def test_constant_inputs_need_no_buffers_under_virtual_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError):
        ConstantInputs(input_types={"table": (X,)}, buffers={})

    # A virtual device cannot allocate, and only execution reads the buffers,
    # so a compile-only run declares the inputs without backing them.
    monkeypatch.setattr(
        "max.pipelines.lib.registration_runtime.is_virtual_device_mode",
        lambda: True,
    )
    constants = ConstantInputs(input_types={"table": (X,)}, buffers={})
    assert constants.buffers == {}


def test_a_disabled_vision_role_is_not_constructed() -> None:
    class DisabledVision(ToyVision):
        @classmethod
        def is_enabled(cls, config: ToyConfig) -> bool:
            return False

    cls = module_pipeline_model(
        ToyConfig,
        (
            (GraphRole.DECODER, VisionDecoder),
            (GraphRole.VISION, DisabledVision),
        ),
        ToyVisionBatchProcessor,
    )
    model: Any = cls.__new__(cls)
    model.pipeline_config = SimpleNamespace(
        model=SimpleNamespace(pipeline_stage=None)
    )
    assert model._vision_graph_spec(ToyConfig()) is None


def test_checkpoint_preparation_precedes_role_prefixes() -> None:
    class PreparedConfig(DeploymentConfig):
        weight_prefixes = {GraphRole.DECODER: "decoder."}

        def prepare_weights(
            self, state_dict: Mapping[str, Any]
        ) -> dict[str, Any]:
            return {
                "decoder." + name: value for name, value in state_dict.items()
            }

    config = PreparedConfig()
    value = NonCallableMock(spec=WeightData)
    prepared = prepare_weights({"weight": value}, config)
    assert role_weights(prepared, config, GraphRole.DECODER) == {
        "weight": value
    }


def test_d1_extra_outputs_export() -> None:
    """d1 exports its two scoring reads after the shared tail fields."""
    values = np.arange(6, dtype=np.float32).reshape(2, 3)
    logits = Tensor.from_dlpack(values)
    outputs = D1Outputs(
        logits,
        (),
        (),
        slot_logits=logits,
        pointer_logits=logits,
    )

    # The graph's outputs name the five fields, in this order.
    _, treedef = tree.flatten(outputs)
    assert treedef.child_keys == (
        "logits",
        "hidden_states",
        "state",
        "slot_logits",
        "pointer_logits",
    )


def test_d1_model_execute_maps_the_tail() -> None:
    """``D1Model.execute`` maps the tail's logits and taps, not the reads."""
    values = np.arange(6, dtype=np.float32).reshape(2, 3)
    tap_values = np.ones((2, 4), dtype=np.float32)
    logits = Tensor.from_dlpack(values)
    tap = Tensor.from_dlpack(tap_values)
    outputs = D1Outputs(
        logits,
        (tap,),
        (),
        slot_logits=logits,
        pointer_logits=logits,
    )

    model = object.__new__(D1Model)
    model.language_model = Mock(return_value=outputs)
    model.logit_row_kind = LogitRows.LAST
    mapped = D1Model.execute(model, NonCallableMock(buffers=(None,)))

    np.testing.assert_array_equal(mapped.logits.to_numpy(), values)
    assert mapped.next_token_logits is mapped.logits
    assert len(mapped.hidden_states) == 1
    np.testing.assert_array_equal(
        mapped.hidden_states[0].to_numpy(), tap_values
    )
