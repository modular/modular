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
"""Checks which draft pairings the pipeline can serve and export."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from max.dtype import DType
from max.graph import DeviceRef
from max.nn.kv_cache import (
    KVCacheParams,
    RecurrentStateParams,
    recurrent_leaf,
)
from max.pipelines import (
    PIPELINE_REGISTRY,
    MAXModelConfig,
    PipelineArgs,
    PipelineConfig,
    PipelineRuntimeConfig,
)
from max.pipelines.architectures.dflash2_qwen3_5_modulev3 import (
    dflash2_draft_width,
)
from max.pipelines.architectures.dspine_modulev3 import (
    DSpineDraft,
    DSpineDraftArchConfig,
    dspine_draft_width,
    dspine_proposer,
)
from max.pipelines.architectures.qwen3_5_modulev3 import Qwen3_5Config
from max.pipelines.lib import (
    GraphRole,
    KVCacheConfig,
    SupportedArchitecture,
)
from max.pipelines.lib.device_specs import coerce_device_specs_input
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    SpecDecodeArchConfig,
    SpecDecodePipelineModel,
    _builds_modulev3,
    _draft_architecture,
    _encodes_in_batching,
    _graph_name,
    _Pairing,
    _registered_decoder,
    _SpecDecodeModuleV3PipelineModel,
    _SpecDecodeModuleV3VisionCachePipelineModel,
    _SpecDecodeVisionCachePipelineModel,
    _SpecDecodeVisionPipelineModel,
    _takes_images,
    _target_architecture,
    route_verifies_per_row,
    spec_decode_architecture,
)
from max.pipelines.lib.registration_draft import (
    GraphApiModule,
    method_state_pool_dtype,
)
from max.pipelines.speculative import SpeculativeMethod, proposers
from max.pipelines.speculative.config import SpeculativeConfig
from transformers import AutoConfig

_TARGET = "Qwen3_5ForConditionalGeneration"
_CONFIG_JSON = (
    Path(__file__).parent / "testdata/dspine_qwen3_8_27b_config.json"
).read_text()
_UNREGISTERED_CONFIG_JSON = (
    Path(__file__).parent / "testdata/dspine_qwen3_8b_config.json"
).read_text()
_SIBLING_CONFIG_JSON = (
    Path(__file__).parents[1]
    / "dflash2_qwen3_5_modulev3/testdata/zlab_dflash2_config.json"
).read_text()
_CONFIG = AutoConfig.for_model(**json.loads(_CONFIG_JSON))
_DRAFT = _CONFIG.architectures[0]


def _fused() -> SupportedArchitecture:
    arch = spec_decode_architecture(
        _TARGET, "dspine", _DRAFT, prefer_module_v3=True
    )
    assert arch is not None
    return arch


def test_the_pairing_resolves_to_the_unified_model() -> None:
    arch = _fused()
    assert arch.name == f"{_TARGET}_ModuleV3+dspine"
    assert arch.pipeline_model is not None
    assert issubclass(arch.pipeline_model, _SpecDecodeModuleV3PipelineModel)
    assert arch.config is not None


def test_the_pairing_names_its_graph_unified_dspine() -> None:
    target = PIPELINE_REGISTRY.retrieve_architecture(
        _TARGET, prefer_module_v3=True
    )
    draft = PIPELINE_REGISTRY.retrieve_architecture(
        _DRAFT, prefer_module_v3=True
    )
    assert target is not None and draft is not None
    assert (
        _graph_name(_Pairing(_TARGET, target, draft), "dspine")
        == "unified_dspine"
    )


def test_the_checkpoint_fixed_block_registers_a_width_resolver() -> None:
    assert _fused().checkpoint_draft_width is dspine_draft_width


@pytest.fixture
def draft_config_json() -> str:
    return _CONFIG_JSON


@pytest.fixture
def pipeline_args(tmp_path: Path, draft_config_json: str) -> PipelineArgs:
    target = tmp_path / "target"
    draft = tmp_path / "draft"
    target.mkdir()
    draft.mkdir()
    AutoConfig.for_model("qwen3_5", architectures=[_TARGET]).save_pretrained(
        target
    )
    (draft / "config.json").write_text(draft_config_json)
    weights = tmp_path / "model.safetensors"
    weights.touch()
    devices = coerce_device_specs_input([0])
    return PipelineArgs(
        model_path=str(target),
        device_specs=devices,
        weight_path=[weights],
        quantization_encoding="bfloat16",
        draft_model=MAXModelConfig(
            model_path=str(draft),
            device_specs=devices,
            weight_path=[weights],
            quantization_encoding="bfloat16",
        ),
        runtime=PipelineRuntimeConfig(prefer_module_v3=True),
    )


def _pipeline_with_width(
    pipeline_args: PipelineArgs, requested: int | None
) -> PipelineConfig:
    speculative = (
        SpeculativeConfig(speculative_method="dspine")
        if requested is None
        else SpeculativeConfig(
            speculative_method="dspine", num_speculative_tokens=requested
        )
    )
    return PipelineConfig.from_args(
        pipeline_args.model_copy(update={"speculative": speculative})
    )


@pytest.mark.parametrize(
    ("requested", "expected"),
    [(None, 15), (1, 1), (4, 4), (15, 15)],
    ids=["default", "minimum", "prefix", "maximum"],
)
def test_the_width_matches_pipeline_request(
    pipeline_args: PipelineArgs, requested: int | None, expected: int
) -> None:
    config = _pipeline_with_width(pipeline_args, requested)
    assert config.speculative is not None
    assert config.speculative.draft_width == expected


@pytest.mark.parametrize(
    ("requested", "message"),
    [(0, r"0 is not a verify width"), (16, r"width 16 .*\[1, 15\]")],
    ids=["zero", "overflow"],
)
def test_pipeline_refuses_out_of_range_width(
    pipeline_args: PipelineArgs, requested: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _pipeline_with_width(pipeline_args, requested)


def test_graph_api_target_refuses_module_draft() -> None:
    with pytest.raises(
        ValueError,
        match=rf"{_DRAFT}_ModuleV3.*{_TARGET}\. Select a ModuleV3 target",
    ):
        spec_decode_architecture(
            _TARGET, "dspine", _DRAFT, prefer_module_v3=False
        )


def test_the_draft_pairs_only_with_the_same_decoder_class() -> None:
    supported = PIPELINE_REGISTRY.retrieve_architecture(
        _TARGET, prefer_module_v3=True
    )
    assert supported is not None
    decoder = supported.modules[GraphRole.DECODER]
    refused = set()
    unbuildable = set()
    for target in PIPELINE_REGISTRY.all_architectures():
        if not _registered_decoder(target):
            continue
        if target.modules[GraphRole.DECODER] is decoder:
            fused = spec_decode_architecture(target.name, "dspine", _DRAFT)
            assert fused is not None and fused.name == f"{target.name}+dspine"
            continue
        with pytest.raises(
            ValueError,
            match=rf"Draft {_DRAFT}_ModuleV3 does not pair with target "
            rf"{target.name}\. Select a target the draft registration accepts\.",
        ):
            spec_decode_architecture(target.name, "dspine", _DRAFT)
        if (
            _target_architecture(target.name, draft_arch="DFlash2DraftModel")
            is None
        ):
            unbuildable.add(target.name)
        refused.add(target.name)
    assert {
        "LagunaForCausalLM_ModuleV3",
        "BeamForCausalLM_ModuleV3",
        "MiMoV2ForCausalLM",
    } <= refused
    # The fallback pairing path must refuse an explicit draft for a target
    # whose variant lookup finds no module to build.
    assert unbuildable
    for name in unbuildable:
        assert (
            spec_decode_architecture(name, "dflash2", "DFlash2DraftModel")
            is None
        )
    # A registered draft can still use its method's legacy fallback.
    assert (
        spec_decode_architecture(
            "MambaForCausalLM", "mtp", "MTPGlm5NextDraftModel"
        )
        is None
    )


def _assert_fused_pair(
    target: SupportedArchitecture,
    draft: SupportedArchitecture,
    method: SpeculativeMethod,
    checkpoint: str | None,
) -> None:
    fused = spec_decode_architecture(target.name, method, checkpoint)
    assert fused is not None, (target.name, draft.name)
    assert fused.name == f"{target.name}+{method}"
    assert fused.checkpoint_draft_width is draft.checkpoint_draft_width
    modulev3 = _builds_modulev3(target)
    loader: type[SpecDecodePipelineModel]
    if not _takes_images(target):
        loader = (
            _SpecDecodeModuleV3PipelineModel
            if modulev3
            else SpecDecodePipelineModel
        )
    elif modulev3:
        loader = _SpecDecodeModuleV3VisionCachePipelineModel
    elif _encodes_in_batching(target):
        loader = _SpecDecodeVisionPipelineModel
    else:
        loader = _SpecDecodeVisionCachePipelineModel
    assert fused.pipeline_model is loader


def test_registered_checkpoint_pairs_keep_their_variants() -> None:
    for target in PIPELINE_REGISTRY.all_architectures():
        for method in proposers.BLOCK_METHODS | proposers.SEQUENTIAL_METHODS:
            checkpoint_names: list[str | None] = list(
                target.draft_architectures.get(method, {})
            )
            if method in target.checkpoint_drafts:
                checkpoint_names.append(None)
            for name in checkpoint_names:
                draft = PIPELINE_REGISTRY.retrieve_architecture(
                    target.draft_architecture(
                        method, name or target.checkpoint_drafts[method]
                    ),
                    prefer_module_v3=_builds_modulev3(target),
                )
                assert draft is not None, (target.name, method, name)
                _assert_fused_pair(target, draft, method, name)


def test_explicit_draft_registrations_require_matching_module_apis() -> None:
    architectures = PIPELINE_REGISTRY.all_architectures()
    drafts = [draft for draft in architectures if draft.draft is not None]
    assert drafts
    resolved = set()
    for draft in drafts:
        assert draft.draft is not None
        method = draft.draft.method
        draft_uses_graph_api = issubclass(
            draft.modules[GraphRole.DRAFT], GraphApiModule
        )
        for target in architectures:
            if (
                _target_architecture(target.name, draft_arch=draft.name)
                is not target
            ):
                continue
            if target.draft_architecture(method, draft.name) != draft.name:
                continue
            modulev3 = _builds_modulev3(target)
            selected = PIPELINE_REGISTRY.retrieve_architecture(
                draft.name, prefer_module_v3=modulev3
            )
            if selected is not draft:
                continue
            if draft_uses_graph_api == modulev3:
                if draft.draft.pairs_with is not None:
                    with pytest.raises(ValueError, match="target variant"):
                        spec_decode_architecture(
                            target.name, method, draft.name
                        )
                else:
                    # A registration that names no target falls back
                    # to the legacy chain instead of raising.
                    assert (
                        spec_decode_architecture(
                            target.name, method, draft.name
                        )
                        is None
                    )
                continue
            if (
                draft.draft.pairs_with is not None
                and not draft.draft.pairs_with(target)
            ):
                continue
            _assert_fused_pair(target, draft, method, draft.name)
            resolved.add((target.name, draft.name))
    assert (
        "KimiK3ForConditionalGeneration_ModuleV3",
        "K3DSparkModel",
    ) in resolved


@pytest.mark.parametrize(
    ("method", "draft_config_json"),
    [("dspine", _CONFIG_JSON), ("dflash2", _SIBLING_CONFIG_JSON)],
    ids=["draft", "sibling"],
)
def test_fused_capabilities_and_runtime_overlap_match(
    pipeline_args: PipelineArgs, method: SpeculativeMethod
) -> None:
    config = PipelineConfig.from_args(
        pipeline_args.model_copy(
            update={"speculative": SpeculativeConfig(speculative_method=method)}
        )
    )
    arch = PIPELINE_REGISTRY.architecture_for_config(config)
    assert arch is not None
    assert arch.supports_overlap_scheduler
    assert not arch.supports_device_graph_capture
    assert config.runtime.enable_overlap_scheduler is True
    assert config.runtime.device_graph_capture is False


def _draft_cache(config: PipelineConfig) -> KVCacheParams:
    arch = PIPELINE_REGISTRY.architecture_for_config(config)
    assert arch is not None and arch.config is not None
    assert issubclass(arch.config, SpecDecodeArchConfig)
    tree = arch.config.construct_kv_params(
        config.model.huggingface_config,
        config,
        [DeviceRef.CPU()],
        config.model.kv_cache,
        DType.bfloat16,
    )
    leaf = tree.children["draft"]
    assert isinstance(leaf, KVCacheParams)
    return leaf


@pytest.mark.parametrize(
    ("requested", "artifact_export"),
    [(None, True), (15, True), (4, True), (4, False)],
    ids=["default", "explicit_maximum", "narrow", "serving_narrow"],
)
def test_export_requires_the_full_block_width(
    pipeline_args: PipelineArgs, requested: int | None, artifact_export: bool
) -> None:
    config = _pipeline_with_width(pipeline_args, requested).model_copy(
        update={"artifact_export": artifact_export}
    )
    if requested == 4 and artifact_export:
        with pytest.raises(
            ValueError,
            match=r"4.*15.*narrow widths serve only without an artifact",
        ):
            _draft_cache(config)
    else:
        assert config.speculative is not None
        assert config.speculative.draft_width == (
            15 if requested is None else requested
        )
        assert _draft_cache(config).num_draft_tokens == 16


def _state_leaf(config: PipelineConfig) -> RecurrentStateParams:
    """The target's state leaf, built the way the pipeline builds it."""
    arch = PIPELINE_REGISTRY.architecture_for_config(config)
    assert arch is not None
    config_cls = arch.config
    assert config_cls is not None
    assert issubclass(config_cls, (Qwen3_5Config, SpecDecodeArchConfig))
    tree = config_cls.construct_kv_params(
        config.model.huggingface_config,
        config,
        [DeviceRef.CPU()],
        config.model.kv_cache,
        DType.bfloat16,
    )
    state = recurrent_leaf(tree)
    assert state is not None
    return state


def test_the_pair_stores_its_state_pools_at_float32(
    pipeline_args: PipelineArgs,
) -> None:
    """The pair defaults to fp32 pools: a lossy pool would make the state
    fold depend on the draft's chunking."""
    config = _pipeline_with_width(pipeline_args, None)
    assert config.speculative is not None
    assert config.speculative.speculative_method == "dspine"
    assert _state_leaf(config).regions[0].dtype is DType.float32


def test_drafts_that_disagree_on_the_state_pool_dtype_refuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    draft = PIPELINE_REGISTRY.retrieve_architecture(
        _DRAFT, prefer_module_v3=True
    )
    assert draft is not None and draft.draft is not None
    twin = replace(
        draft,
        name=f"{draft.name}Bf16",
        draft=replace(draft.draft, state_pool_dtype=DType.bfloat16),
    )
    monkeypatch.setitem(PIPELINE_REGISTRY.architectures, twin.name, twin)
    with pytest.raises(ValueError, match="disagree on the state-pool dtype"):
        method_state_pool_dtype("dspine")


def test_an_explicit_state_pool_knob_still_wins(
    pipeline_args: PipelineArgs,
) -> None:
    args = pipeline_args.model_copy(
        update={"kv_cache": KVCacheConfig(state_pool_dtype="bfloat16")}
    )
    config = _pipeline_with_width(args, None)
    assert _state_leaf(config).regions[0].dtype is DType.bfloat16


def test_the_bare_target_keeps_its_default_state_pools(
    pipeline_args: PipelineArgs,
) -> None:
    args = pipeline_args.model_copy(update={"draft_model": None})
    config = PipelineConfig.from_args(args)
    assert config.speculative is None
    assert _state_leaf(config).regions[0].dtype is DType.bfloat16


def test_the_pair_config_declares_the_fp32_state_dtype(
    pipeline_args: PipelineArgs,
) -> None:
    """The resolved config's ``state_dtype`` agrees with its state pools.

    Memory accounting reads the property, not the KV-tree leaf, so the
    field site needs its own pin beside the leaf's.
    """
    pair = _pipeline_with_width(pipeline_args, None)
    assert pair.model.max_length is not None
    paired = Qwen3_5Config.initialize(pair, max_seq_len=pair.model.max_length)
    assert paired.state_dtype is DType.float32
    bare = PipelineConfig.from_args(
        pipeline_args.model_copy(update={"draft_model": None})
    )
    assert bare.model.max_length is not None
    plain = Qwen3_5Config.initialize(bare, max_seq_len=bare.model.max_length)
    assert plain.state_dtype is DType.bfloat16


@pytest.mark.parametrize(
    "draft_config_json", [_SIBLING_CONFIG_JSON], ids=["sibling"]
)
def test_the_sibling_block_pairing_keeps_bf16_state_pools(
    pipeline_args: PipelineArgs,
) -> None:
    """A dflash2 pairing over the same target keeps today's bf16 pools."""
    config = PipelineConfig.from_args(
        pipeline_args.model_copy(
            update={
                "speculative": SpeculativeConfig(speculative_method="dflash2")
            }
        )
    )
    assert config.speculative is not None
    assert config.speculative.speculative_method == "dflash2"
    assert _state_leaf(config).regions[0].dtype is DType.bfloat16


@pytest.mark.parametrize(
    "window", [2, None, 1], ids=["minimum", "published", "invalid"]
)
def test_pipeline_resolves_the_draft_cache_window(
    pipeline_args: PipelineArgs, window: int | None
) -> None:
    assert pipeline_args.draft_model is not None
    if window is not None:
        path = Path(pipeline_args.draft_model.model_path) / "config.json"
        checkpoint = json.loads(path.read_text())
        checkpoint["sliding_window"] = window
        path.write_text(json.dumps(checkpoint))
    if window == 1:
        with pytest.raises(ValueError, match="sliding_window must exceed 1"):
            _pipeline_with_width(pipeline_args, None)
    else:
        config = _pipeline_with_width(pipeline_args, None)
        assert _draft_cache(config).window_size == (
            8192 if window is None else window
        )


def test_the_registration_declines_capture_multi_gpu_and_overlap() -> None:
    arch = _fused()
    assert arch.supports_device_graph_capture is False
    assert arch.multi_gpu_supported is False
    draft = PIPELINE_REGISTRY.retrieve_architecture(
        _DRAFT, prefer_module_v3=True
    )
    assert draft is not None
    assert draft.supports_overlap_scheduler is False


def test_the_draft_arch_resolves_without_a_pipeline_model() -> None:
    draft = PIPELINE_REGISTRY.retrieve_architecture(
        _DRAFT, prefer_module_v3=True
    )
    assert draft is not None and draft.name == "DSpineDraftModel_ModuleV3"
    assert draft.pipeline_model is None
    assert draft.config is DSpineDraftArchConfig
    assert draft.modules[GraphRole.DRAFT] is DSpineDraft
    assert draft.draft is not None
    assert draft.draft.shared_modules == ("embed_tokens", "lm_head")
    assert draft.draft.create_config_aware_proposer is dspine_proposer


def test_the_sibling_block_pairing_keeps_its_registered_width() -> None:
    arch = spec_decode_architecture(
        _TARGET, "dflash2", "DFlash2DraftModel", prefer_module_v3=True
    )
    assert arch is not None
    assert arch.name == f"{_TARGET}_ModuleV3+dflash2"
    assert arch.checkpoint_draft_width is dflash2_draft_width


def test_method_requires_a_draft_checkpoint(
    pipeline_args: PipelineArgs,
) -> None:
    args = pipeline_args.model_copy(update={"draft_model": None})
    with pytest.raises(
        ValueError,
        match=rf"dspine.*requires a draft model checkpoint "
        rf"for target {_TARGET}_ModuleV3\.",
    ):
        _pipeline_with_width(args, None)


@pytest.mark.parametrize(
    ("method", "has_checkpoint", "error"),
    [
        (
            "dspine",
            False,
            r"dspine.*requires a draft model checkpoint "
            r"for target MambaForCausalLM",
        ),
        (
            "dspine",
            True,
            r"Target MambaForCausalLM does not build a fused module for 'dspine'",
        ),
        (
            "dflash2",
            True,
            rf"{_DRAFT}_ModuleV3 is registered for 'dspine', "
            r"but you requested 'dflash2'",
        ),
    ],
    ids=["missing_checkpoint", "unsupported_target", "method_mismatch"],
)
def test_registered_draft_method_on_legacy_target(
    pipeline_args: PipelineArgs,
    method: SpeculativeMethod,
    has_checkpoint: bool,
    error: str,
) -> None:
    AutoConfig.for_model(
        "mamba", architectures=["MambaForCausalLM"]
    ).save_pretrained(pipeline_args.model_path)
    if not has_checkpoint:
        pipeline_args = pipeline_args.model_copy(update={"draft_model": None})
    args = pipeline_args.model_copy(
        update={"speculative": SpeculativeConfig(speculative_method=method)}
    )
    with pytest.raises(ValueError, match=error):
        PipelineConfig.from_args(args)


@pytest.mark.parametrize(
    "graph_api_draft", [False, True], ids=["modulev3", "graph_api"]
)
def test_registered_draft_requires_a_target_verify_adapter(
    pipeline_args: PipelineArgs,
    monkeypatch: pytest.MonkeyPatch,
    graph_api_draft: bool,
) -> None:
    target = PIPELINE_REGISTRY.retrieve_architecture(
        "Qwen3_5ForCausalLM_ModuleV3"
    )
    assert target is not None
    custom = replace(target, name="DecoderWithoutVerifyAdapter")
    monkeypatch.setitem(PIPELINE_REGISTRY.architectures, custom.name, custom)
    selected = PIPELINE_REGISTRY.retrieve_architecture(
        custom.name, prefer_module_v3=True
    )
    assert selected is custom
    assert _registered_decoder(custom)
    assert (
        _target_architecture(
            custom.name, prefer_module_v3=True, draft_arch=_DRAFT
        )
        is None
    )
    if graph_api_draft:
        draft = PIPELINE_REGISTRY.retrieve_architecture(
            _DRAFT, prefer_module_v3=True
        )
        graph_arch = PIPELINE_REGISTRY.retrieve_architecture(
            "LlamaForCausalLMEagle"
        )
        assert draft is not None and graph_arch is not None
        assert issubclass(graph_arch.modules[GraphRole.DRAFT], GraphApiModule)
        graph_draft = replace(draft, modules=graph_arch.modules)
        monkeypatch.setitem(
            PIPELINE_REGISTRY.architectures, draft.name, graph_draft
        )
        assert _draft_architecture(custom, "dspine", _DRAFT) is graph_draft
    AutoConfig.for_model(
        "qwen3_5", architectures=[custom.name]
    ).save_pretrained(pipeline_args.model_path)
    with pytest.raises(
        ValueError,
        match=rf"Target {custom.name} does not build a fused module "
        r"for 'dspine'\.",
    ):
        _pipeline_with_width(pipeline_args, None)


@pytest.mark.parametrize(
    "names_its_target", [False, True], ids=["legacy_fallback", "named_target"]
)
def test_registered_eagle_draft_mismatch_raises_only_for_named_targets(
    monkeypatch: pytest.MonkeyPatch,
    names_its_target: bool,
) -> None:
    target = PIPELINE_REGISTRY.retrieve_architecture(
        "Qwen3_5ForCausalLM_ModuleV3"
    )
    draft = PIPELINE_REGISTRY.retrieve_architecture("LlamaForCausalLMEagle")
    assert target is not None and draft is not None
    assert draft.draft is not None
    assert _builds_modulev3(target)
    assert issubclass(draft.modules[GraphRole.DRAFT], GraphApiModule)
    if names_its_target:
        named = replace(
            draft, draft=replace(draft.draft, pairs_with=lambda arch: True)
        )
        monkeypatch.setitem(PIPELINE_REGISTRY.architectures, draft.name, named)
        assert _draft_architecture(target, "eagle", draft.name) is named
        with pytest.raises(
            ValueError,
            match=rf"Draft {draft.name} cannot pair with target variant "
            rf"{target.name}\. Select a graph-API target\.",
        ):
            spec_decode_architecture(
                target.name, "eagle", draft.name, prefer_module_v3=True
            )
    else:
        # A registration that names no target falls back to the legacy
        # chain.
        assert (
            spec_decode_architecture(
                target.name, "eagle", draft.name, prefer_module_v3=True
            )
            is None
        )


def test_registered_draft_requires_the_serving_variant_to_pair() -> None:
    target = "MambaForCausalLM"
    with pytest.raises(
        ValueError,
        match=rf"Target {target} does not build a fused module for 'dspine'",
    ):
        spec_decode_architecture(
            target, "dspine", _DRAFT, prefer_module_v3=False
        )


@pytest.mark.parametrize(
    ("draft_config_json", "registered_method", "requested_method"),
    [
        (_SIBLING_CONFIG_JSON, "dflash2", "dspine"),
        (_CONFIG_JSON, "dspine", "dflash2"),
    ],
    ids=["sibling_checkpoint_dspine", "dspine_checkpoint_dflash2"],
)
def test_checkpoint_requires_its_registered_method(
    pipeline_args: PipelineArgs,
    registered_method: SpeculativeMethod,
    requested_method: SpeculativeMethod,
) -> None:
    args = pipeline_args.model_copy(
        update={
            "speculative": SpeculativeConfig(
                speculative_method=requested_method
            )
        }
    )
    with pytest.raises(
        ValueError,
        match=rf"registered for '{registered_method}'"
        rf".*requested '{requested_method}'",
    ):
        PipelineConfig.from_args(args)


@pytest.mark.parametrize(
    ("draft_arch", "draft_config_json"),
    [
        (arch, json.dumps({"model_type": "qwen3_5", "architectures": [arch]}))
        for arch in ("UnknownDraftArchitecture", _TARGET)
    ],
    ids=["unknown_architecture", "target_without_draft_module"],
)
def test_checkpoint_must_build_a_draft_module(
    pipeline_args: PipelineArgs, draft_arch: str
) -> None:
    with pytest.raises(
        ValueError,
        match=rf"Draft '{draft_arch}' is not a draft model for method 'dspine'",
    ):
        _pipeline_with_width(pipeline_args, None)


@pytest.mark.parametrize(
    "draft_config_json", [_UNREGISTERED_CONFIG_JSON], ids=["module_builder"]
)
def test_module_builder_requires_a_draft_registration(
    pipeline_args: PipelineArgs,
) -> None:
    with pytest.raises(
        ValueError,
        match=r"DFlashDraftModel_ModuleV3 is registered for 'dflash',"
        r" but you requested 'dspine'",
    ):
        _pipeline_with_width(pipeline_args, None)


def test_registered_draft_methods_have_draft_registrations() -> None:
    methods = {
        arch.draft.method
        for arch in PIPELINE_REGISTRY.all_architectures()
        if arch.draft is not None
    }
    assert proposers.REGISTERED_DRAFT_METHODS <= methods


def test_the_dspine_route_verifies_per_row() -> None:
    """The per-row export gate reads the target adapter's declaration."""
    assert route_verifies_per_row(_TARGET, "dspine", prefer_module_v3=True)
    assert route_verifies_per_row(_TARGET, "dflash2", prefer_module_v3=True)
