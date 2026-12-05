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
"""The published checkpoints, named by the weight rules, cover the modules.

The manifests are the committed snapshots of the pinned revisions'
tensor names, dtypes and shapes (``muse_spark_checkpoint.json`` for the
816B target, ``dspark_checkpoint.json`` for the drafter), so these
checks catch a rule that misnames, drops or duplicates a weight. A
checkpoint revision bump requires refreshing the snapshots. No graph,
no GPU.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from types import SimpleNamespace
from typing import TypedDict, cast
from unittest.mock import Mock

import numpy as np
import pytest
from max import functional as F
from max.driver import CPU, DeviceSpec
from max.dtype import DType
from max.graph import DeviceRef, Shape
from max.graph.weights import WeightData, Weights
from max.nn.kv_cache import MultiKVCacheParams
from max.nn.outputs import ReturnHiddenStates, ReturnLogits
from max.pipelines.architectures import hf_config_shims
from max.pipelines.architectures.dspark_muse_spark import (
    muse_spark_dspark_draft_arch,
)
from max.pipelines.architectures.dspark_muse_spark.dspark_muse_spark import (
    MuseSparkDraftConfig,
    MuseSparkDSpark,
)
from max.pipelines.architectures.dspark_muse_spark.model_config import (
    MuseSparkDSparkDraftArchConfig,
)
from max.pipelines.architectures.muse_spark import MuseSparkConfig, model_config
from max.pipelines.architectures.muse_spark.arch import muse_spark_arch
from max.pipelines.architectures.muse_spark.modules import (
    MuseSparkDecoder,
    MuseSparkVision,
)
from max.pipelines.architectures.muse_spark.muse_spark import MuseSpark
from max.pipelines.architectures.muse_spark.weight_adapters import (
    muse_spark_weight_rules,
)
from max.pipelines.lib import (
    KVCacheConfig,
    MemoryPlan,
    PipelineRuntimeConfig,
    SupportedArchitecture,
    WeightRenaming,
    WeightTransform,
)
from max.pipelines.lib.interfaces.arch_config import ModelOutputConfig
from max.pipelines.lib.interfaces.pipeline_model import ModelLoadContext
from max.pipelines.lib.module_registration import finalize_config
from max.pipelines.lib.pipeline_variants import spec_decode_pipeline_model
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    GraphRole,
    SpecDecodeArchConfig,
    SpecDecodePipelineModel,
    _BatchProcessor,
    _module_builder,
    _weight_entries,
)
from max.pipelines.lib.weight_transform import CheckpointRole
from max.pipelines.speculative import SpeculativeConfig
from max.tensor import default_device, default_dtype
from max.tensor.sharding import DeviceMesh
from transformers import AutoConfig, PretrainedConfig

_SAFETENSORS_DTYPES = {
    "BF16": DType.bfloat16,
    "F32": DType.float32,
    "F8_E4M3": DType.float8_e4m3fn,
    "U8": DType.uint8,
    "I64": DType.int64,
}

TESTDATA = Path(__file__).parent / "testdata"


class _Manifest(TypedDict):
    config: dict[str, object]
    tensors: dict[str, list[object]]


_TARGET: _Manifest = json.loads(
    (TESTDATA / "muse_spark_checkpoint.json").read_text()
)
_DRAFT: _Manifest = json.loads(
    (TESTDATA / "dspark_checkpoint.json").read_text()
)


def _transform(
    arch: SupportedArchitecture, huggingface_config: PretrainedConfig
) -> WeightTransform:
    """The arch's safetensors adapter, as serving builds it from the rules."""
    adapters = arch.checkpoint_adapters(
        huggingface_config, artifact_export=False
    )
    transform = adapters[arch.default_weights_format]
    assert isinstance(transform, WeightTransform)
    return transform


def _headers(manifest: _Manifest) -> dict[str, WeightData]:
    """The manifest's tensors as header-only weights, keyed by name."""
    header_only: dict[str, WeightData] = {}
    for name, entry in manifest["tensors"].items():
        # Each manifest value is a JSON list: [dtype, shape].
        dtype, shape = entry
        assert isinstance(dtype, str)
        assert isinstance(shape, list)
        header_only[name] = WeightData(
            data=np.empty(0, np.uint8),
            name=name,
            dtype=_SAFETENSORS_DTYPES[dtype],
            shape=Shape(shape),
        )
    return header_only


def _named(
    transform: WeightTransform, manifest: _Manifest
) -> dict[str, tuple[DType, tuple[int, ...]]]:
    """The manifest's tensors through ``transform``, with dtype and shape."""
    return {
        name: (data.dtype, tuple(int(d) for d in data.shape))
        for name, data in transform.apply_data(_headers(manifest)).items()
    }


def _pipeline_config() -> Mock:
    model = Mock()
    model.kv_cache = KVCacheConfig()
    model.quantization_encoding = "float4_e2m1fnx2"
    model.weight_path = [Path("model.safetensors")]
    model.max_length = None
    model.device_specs = [DeviceSpec.cpu()]
    model.data_parallel_degree = 1
    pipeline_config = Mock()
    pipeline_config.model = model
    pipeline_config.speculative = None
    return pipeline_config


def _draft_pipeline_config() -> Mock:
    pipeline_config = _pipeline_config()
    block_size = _DRAFT["config"]["block_size"]
    assert isinstance(block_size, int)
    pipeline_config.speculative = SpeculativeConfig(
        speculative_method="dspark",
        num_speculative_tokens=block_size,
    )
    return pipeline_config


def _target_config(
    monkeypatch: pytest.MonkeyPatch, huggingface_config: PretrainedConfig
) -> MuseSparkConfig:
    # The tokenizer bound of the vocab tail mask needs the hub; the manifest
    # test only needs the config's geometry.
    monkeypatch.setattr(
        model_config,
        "unpadded_vocab_size",
        lambda _: huggingface_config.text_config.vocab_size,
    )
    return MuseSparkConfig.initialize_from_config(
        _pipeline_config(), huggingface_config, max_seq_len=8192
    )


def _declared(
    module: MuseSpark | MuseSparkVision | MuseSparkDSpark,
) -> dict[str, tuple[DType, tuple[int, ...]]]:
    return {
        name: (param.dtype, tuple(int(dim) for dim in param.shape))
        for name, param in module.parameters
    }


def test_target_rules_name_every_published_tensor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The 816B checkpoint's tensors, renamed, cover both modules exactly.

    Nothing missing, nothing extra, no two names colliding, and the audio
    tower ignored.
    """
    hf = AutoConfig.from_pretrained(str(TESTDATA / "config_nvfp4.json"))
    transform = _transform(muse_spark_arch, hf)
    named = _named(transform, _TARGET)
    assert not any("audio" in name for name in named)

    config = _target_config(monkeypatch, hf)
    mesh = DeviceMesh((CPU(),), (1,), ("tp",))
    # MuseSparkDecoder asserts the mesh serving sets through apply_runtime.
    config.mesh = mesh
    with F.lazy(), default_dtype(DType.bfloat16), default_device(mesh):
        decoder = MuseSparkDecoder(config)
        vision = MuseSparkVision(config)
    decoder_names = {
        n.removeprefix("decoder."): v
        for n, v in named.items()
        if n.startswith("decoder.")
    }
    vision_names = {
        n.removeprefix("vision."): v
        for n, v in named.items()
        if n.startswith("vision.")
    }
    assert decoder_names == _declared(decoder.model)
    assert vision_names == _declared(vision)
    # Each checkpoint tensor lands under exactly one module.
    audio = sum(
        1 for n in _TARGET["tensors"] if n.startswith("model.audio_tower.")
    )
    assert len(decoder_names) + len(vision_names) + audio == len(
        _TARGET["tensors"]
    )


def test_drafter_rules_name_every_published_tensor() -> None:
    """The drafter's tensors, renamed, cover the drafter module exactly."""
    transform = _transform(
        muse_spark_dspark_draft_arch,
        AutoConfig.from_pretrained(str(TESTDATA / "config_dspark.json")),
    )
    named = _named(transform, _DRAFT)
    assert "d2t" not in named

    config = MuseSparkDraftConfig.from_huggingface_config(
        hf_config_shims.MuseSparkDSparkHFConfig(**_DRAFT["config"])
    )
    kv_params = MuseSparkDSparkDraftArchConfig.construct_kv_params(
        hf_config_shims.MuseSparkDSparkHFConfig(**_DRAFT["config"]),
        _draft_pipeline_config(),
        [DeviceRef.CPU()],
        KVCacheConfig(),
        DType.bfloat16,
    )
    mesh = DeviceMesh((CPU(),), (1,), ("tp",))
    with F.lazy(), default_dtype(DType.bfloat16), default_device(mesh):
        draft = MuseSparkDSpark(
            config, kv_params, max_seq_len=8192, device=CPU()
        )
    assert named == _declared(draft)


def test_the_drafter_names_its_checkpoint_through_one_entry() -> None:
    """The drafter's builder returns one DRAFT entry carrying its adapter.

    The fused graph adds the ``draft.`` prefix itself, so the entry's rules
    must not.
    """
    hf = hf_config_shims.MuseSparkDSparkHFConfig(**_DRAFT["config"])
    adapter = muse_spark_dspark_draft_arch.checkpoint_adapters(
        hf, artifact_export=False
    )[muse_spark_dspark_draft_arch.default_weights_format]
    assert isinstance(adapter, WeightTransform)
    context = ModelLoadContext(
        pipeline_config=_draft_pipeline_config(),
        weights=Mock(),
        adapter=adapter,
        memory_plan=Mock(),
        return_logits=ReturnLogits.LAST_TOKEN,
        return_hidden_states=ReturnHiddenStates.NONE,
    )
    builder = _module_builder(muse_spark_dspark_draft_arch, GraphRole.DRAFT)
    config = MuseSparkDraftConfig.from_huggingface_config(hf)
    (entry,) = _weight_entries(builder, context, config)
    assert entry.checkpoint.value == "draft"
    assert entry.transform == adapter
    assert not any(
        rule.replacement.startswith("draft.")
        for rule in entry.transform.rules
        if hasattr(rule, "replacement")
    )


def test_the_fused_graph_names_the_drafter_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fused DSpark graph's ``spec_decoder`` naming reaches the drafter.

    The fused model builds both modules and prefixes each entry, so the
    draft entry must name the drafter's own checkpoint under ``draft.``.
    """
    monkeypatch.setattr(
        spec_decode_pipeline_model, "start_checkpoint_prefetch", lambda *a: None
    )
    monkeypatch.setattr(
        spec_decode_pipeline_model,
        "load_weights",
        lambda paths: (
            _headers(_DRAFT) if "draft" in str(paths) else _headers(_TARGET)
        ),
    )
    monkeypatch.setattr(
        spec_decode_pipeline_model,
        "weights_format",
        lambda paths: muse_spark_arch.default_weights_format,
    )
    hf = AutoConfig.from_pretrained(str(TESTDATA / "config_nvfp4.json"))
    monkeypatch.setattr(
        model_config,
        "unpadded_vocab_size",
        lambda _: hf.text_config.vocab_size,
    )
    pipeline_config = _draft_pipeline_config()
    pipeline_config.model.huggingface_config = hf
    pipeline_config.model.device_specs = [DeviceSpec.cpu()]
    pipeline_config.model.max_length = 8192
    pipeline_config.model.pipeline_stage = None
    pipeline_config.artifact_export = True
    pipeline_config.draft_model = SimpleNamespace(
        huggingface_config=hf_config_shims.MuseSparkDSparkHFConfig(
            **_DRAFT["config"]
        ),
        resolved_weight_paths=lambda: [Path("draft.safetensors")],
    )
    pipeline_config.models = SimpleNamespace(
        main_architecture_name="MuseSparkForConditionalGeneration_ModuleV3"
    )
    pipeline_config.runtime = PipelineRuntimeConfig.model_construct(
        enable_spec_decode_mixed_batches=False,
        ep_size=1,
        max_batch_input_tokens=2048,
    )
    pipeline_config.needs_bitmask_constraints = False
    model = object.__new__(SpecDecodePipelineModel)
    model.pipeline_config = pipeline_config
    model.weights = cast(Weights, _headers(_TARGET))
    model.adapter = _transform(muse_spark_arch, hf)
    model.memory_plan = MemoryPlan(
        planned_max_batch_size=1,
        footprint=0,
        planned_max_length=8192,
    )
    model.return_logits = ReturnLogits.VARIABLE
    model.return_hidden_states = ReturnHiddenStates.SELECTED_LAYERS
    model.devices = [CPU()]
    model.device_refs = [DeviceRef.CPU()]
    model.compiled_modules = {}
    model._weight_loads = []
    processor = object.__new__(_BatchProcessor)
    processor._constant_inputs = None
    model._batch_processor = processor

    target = MuseSparkConfig.initialize_from_config(
        pipeline_config, hf, max_seq_len=8192
    )
    draft_kv = MuseSparkDSparkDraftArchConfig.construct_kv_params(
        pipeline_config.draft_model.huggingface_config,
        pipeline_config,
        [DeviceRef.CPU()],
        KVCacheConfig(),
        DType.bfloat16,
    )
    kv_params = MultiKVCacheParams.from_params(
        {
            "target": target.kv_params,
            "draft": draft_kv,
        }
    )
    model.arch_config = SpecDecodeArchConfig(
        target=target,
        draft_architecture=muse_spark_dspark_draft_arch,
        kv_params=kv_params,
    )

    modules = model._build_modules(Mock())
    assert model.weight_naming, "the fused graph left its weights unnamed"
    entries = model.weight_naming[GraphRole.SPEC_DECODER]
    (draft_entry,) = [
        entry for entry in entries if entry.checkpoint is CheckpointRole.DRAFT
    ]
    prefix_rule = draft_entry.transform.rules[-1]
    assert isinstance(prefix_rule, WeightRenaming)
    assert prefix_rule.replacement.startswith("draft.")
    assert modules.draft is not None


def _exclude_expert_layers(
    huggingface_config: PretrainedConfig, layers: Iterable[int]
) -> None:
    """Marks each layer's routed experts bfloat16 in both config lists."""
    quantization_config = huggingface_config.quantization_config
    assert isinstance(quantization_config, dict)
    excluded = set(layers)
    quantization_config["exclude_modules"] = sorted(
        set(quantization_config["exclude_modules"])
        | {f"layers.{i}." for i in excluded}
    )
    quantization_config["modules_to_not_convert"] = sorted(
        set(quantization_config["modules_to_not_convert"])
        | {f"model.language_model.layers.{i}.mlp.experts" for i in excluded}
    )


def test_finalize_keeps_the_configs_bf16_layers_despite_packed_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The config's bfloat16 expert layers survive finalization.

    A checkpoint that packs a layer the config leaves bfloat16 must surface
    the mismatch at binding, not silently re-quantize the layer.
    """
    hf = AutoConfig.from_pretrained(str(TESTDATA / "config_nvfp4.json"))
    _exclude_expert_layers(hf, [1])
    adapted = _transform(muse_spark_arch, hf).apply_data(_headers(_TARGET))
    finalized = finalize_config(
        _target_config(monkeypatch, hf),
        hf,
        adapted,
        ModelOutputConfig(),
    )
    assert isinstance(finalized, MuseSparkConfig)
    nvfp4 = finalized.text_config.nvfp4
    assert nvfp4 is not None
    assert 1 not in nvfp4.quant_config.mlp_quantized_layers

    # MuseSparkDecoder asserts the mesh serving sets through apply_runtime.
    mesh = DeviceMesh((CPU(),), (1,), ("tp",))
    finalized.mesh = mesh
    with F.lazy(), default_dtype(DType.bfloat16), default_device(mesh):
        decoder = MuseSparkDecoder(finalized)
    header = adapted["decoder.language_model.layers.1.mlp.experts.gate_up_proj"]
    declared = _declared(decoder.model)[
        "language_model.layers.1.mlp.experts.gate_up_proj"
    ]
    assert header.dtype != declared[0]
    assert tuple(int(d) for d in header.shape) != declared[1]


def test_rules_leave_no_empty_alternation_when_no_layer_is_quantized() -> None:
    """A config with every expert layer bfloat16 emits no empty alternation.

    The scale rules stay: the checkpoint still carries quantization
    metadata, and the rules read only its layer set.
    """
    hf = AutoConfig.from_pretrained(str(TESTDATA / "config_nvfp4.json"))
    _exclude_expert_layers(hf, range(hf.text_config.num_hidden_layers))
    renamings = [
        rule.pattern
        for rule in muse_spark_weight_rules(hf)
        if isinstance(rule, WeightRenaming)
    ]
    assert not any("()" in pattern for pattern in renamings)
    assert any("_weight_scale_2" in pattern for pattern in renamings)
