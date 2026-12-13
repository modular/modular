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
"""Binds a real draft checkpoint through the registered builder and slots."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import NonCallableMock

import numpy as np
import pytest
import torch
from block_pair_fixtures import (
    MAX_LENGTH,
    target_hf_config,
    tiny_draft_hf_config,
)
from block_proposal_fixtures import (
    STORED_TENSORS,
    raw_checkpoint,
)
from fixture import T
from max import functional as F
from max.driver import CPU, DeviceSpec
from max.dtype import DType
from max.graph import DeviceRef
from max.graph.weights import SafetensorWeights, weights_format
from max.nn.outputs import ReturnHiddenStates, ReturnLogits
from max.pipelines.architectures.dspine_modulev3 import (
    DSpineConfig,
    DSpineDraft,
    DSpineDraftArchConfig,
    DSpineModuleConfig,
    dspine_modulev3_draft_arch,
    parse_dspine_config,
)
from max.pipelines.architectures.qwen3_5_modulev3 import (
    Qwen3_5Config,
    Qwen3_5Decoder,
)
from max.pipelines.lib import KVCacheConfig, PipelineConfig
from max.pipelines.lib.interfaces.pipeline_model import ModelLoadContext
from max.pipelines.lib.memory_plan import MemoryPlan
from max.pipelines.lib.module_registration import (
    construct_module,
    device_mesh,
)
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    _check_pairing,
    _Modules,
    _share_target_slots,
)
from max.pipelines.lib.registration_draft import RegisteredDraftBuilder
from max.pipelines.speculative import SpeculativeConfig
from max.tensor import default_device, default_dtype
from module_fixture import module_config
from safetensors.torch import save_file

_HF = tiny_draft_hf_config()
_SPECULATIVE = SpeculativeConfig(
    speculative_method="dspine",
    num_speculative_tokens=_HF.block_size - 1,
)


def _pipeline_config() -> PipelineConfig:
    """The pipeline fields the builder and both configs read."""
    return NonCallableMock(
        spec=PipelineConfig,
        model=SimpleNamespace(
            huggingface_config=target_hf_config(),
            quantization_encoding="bfloat16",
            weight_path=[],
            huggingface_weight_repo=SimpleNamespace(
                supported_encodings={"bfloat16"}
            ),
            data_parallel_degree=1,
            device_specs=[DeviceSpec.cpu()],
            kv_cache=KVCacheConfig(kv_cache_page_size=128),
            use_subgraphs=False,
            pipeline_stage=None,
        ),
        draft_model=SimpleNamespace(
            huggingface_config=_HF,
            max_length=MAX_LENGTH,
            header_only_weights=False,
        ),
        speculative=_SPECULATIVE,
        artifact_export=False,
    )


def _draft_context(weights: SafetensorWeights, path: Path) -> ModelLoadContext:
    """The load context production hands the draft builder."""
    pc = _pipeline_config()
    adapter = dspine_modulev3_draft_arch.checkpoint_adapters(
        _HF, artifact_export=False
    )[weights_format([path])]
    return ModelLoadContext(
        pipeline_config=pc,
        weights=weights,
        adapter=adapter,
        memory_plan=MemoryPlan(
            planned_max_batch_size=1,
            footprint=0,
            planned_max_length=MAX_LENGTH,
        ),
        return_logits=ReturnLogits.LAST_TOKEN,
        return_hidden_states=ReturnHiddenStates.NONE,
        kv_params=DSpineDraftArchConfig.construct_kv_params(
            _HF,
            pc,
            [DeviceRef.CPU()],
            KVCacheConfig(kv_cache_page_size=128),
            DType.bfloat16,
        ),
    )


def _checkpoint_raw() -> tuple[dict[str, torch.Tensor], frozenset[str]]:
    """Every owned tensor with distinct values, plus the checked markers.

    The owned shapes come from a probe module's parameters, so the
    checkpoint fits the tiny config the way a real one fits its own.
    """
    with F.lazy():
        probe = construct_module(
            DSpineDraft,
            module_config(parse_dspine_config(_HF)),
            device_mesh([CPU()], 1),
        )
    declared = {
        name: param
        for name, param in probe.parameters
        if name not in ("embed_tokens.weight", "lm_head.weight")
    }
    raw = raw_checkpoint()
    for index, (name, param) in enumerate(declared.items()):
        shape = tuple(int(dim) for dim in param.shape)
        values = (np.arange(int(np.prod(shape))) + index + 1).reshape(shape)
        if param.dtype == DType.bfloat16:
            raw[name] = torch.from_numpy(values.astype(np.float32)).to(
                torch.bfloat16
            )
        else:
            raw[name] = torch.from_numpy(values.astype(np.int64))
    return raw, frozenset(declared)


def _save(
    tmp_path: Path, raw: dict[str, torch.Tensor], name: str
) -> tuple[SafetensorWeights, Path]:
    path = tmp_path / name
    save_file(raw, path)
    return SafetensorWeights([path]), path


def _target_modules() -> tuple[Qwen3_5Decoder, dict[str, object]]:
    """The target decoder and the populated weight map beside it."""
    target = Qwen3_5Config.initialize(
        _pipeline_config(), max_seq_len=MAX_LENGTH
    )
    mesh = device_mesh([CPU()], 1)
    with F.lazy(), default_dtype(DType.bfloat16), default_device(mesh):
        decoder = Qwen3_5Decoder(target)
    assert decoder.model.lm_head is not None
    # The text model is name-transparent, so its weights map under its own
    # names, without the decoder wrapper's segment.
    return decoder, {
        "target.embed_tokens.weight": decoder.model.embed_tokens.weight,
        "target.lm_head.weight": decoder.model.lm_head.weight,
    }


def test_the_builder_binds_the_checkpoint_and_the_target_slots(
    tmp_path: Path,
) -> None:
    raw, owned = _checkpoint_raw()
    weights, path = _save(tmp_path, raw, "draft.safetensors")
    context = _draft_context(weights, path)
    builder = RegisteredDraftBuilder(dspine_modulev3_draft_arch)
    draft, config = builder.build_module(context)
    assert isinstance(draft, DSpineDraft)
    assert isinstance(config, DSpineModuleConfig)
    assert config.dspine.block_size == T
    bound = builder.checkpoint_weights(context, config)
    assert set(bound) == owned
    for name, value in bound.items():
        assert value.dtype == STORED_TENSORS[name][0]
        torch.testing.assert_close(
            torch.from_dlpack(value), raw[name], rtol=0, atol=0
        )
    target, weight_map = _target_modules()
    _share_target_slots(
        _Modules(
            target,
            None,
            draft,
            config,
            ReturnHiddenStates.SELECTED_LAYERS,
            weight_map,
        )
    )
    assert draft.embed_tokens is target.model.embed_tokens
    assert draft.lm_head is target.model.lm_head
    assert target.model.lm_head is not None
    assert weight_map["draft.embed_tokens.weight"] is (
        target.model.embed_tokens.weight
    )
    assert weight_map["draft.lm_head.weight"] is target.model.lm_head.weight


def test_the_builder_refuses_a_checkpoint_missing_an_owned_tensor(
    tmp_path: Path,
) -> None:
    raw, _ = _checkpoint_raw()
    del raw["fc.weight"]
    weights, path = _save(tmp_path, raw, "draft_missing.safetensors")
    context = _draft_context(weights, path)
    builder = RegisteredDraftBuilder(dspine_modulev3_draft_arch)
    with pytest.raises(ValueError, match="unloaded non-shared weights"):
        builder.build_module(context)


def test_a_target_of_a_different_depth_is_refused(tmp_path: Path) -> None:
    """The draft's declared target depth is compared against the target.

    The tap ids stay in range on any target deep enough to hold them, so
    only the depth comparison catches a draft trained on another depth.
    """
    raw, _ = _checkpoint_raw()
    weights, path = _save(tmp_path, raw, "draft.safetensors")
    context = _draft_context(weights, path)
    builder = RegisteredDraftBuilder(dspine_modulev3_draft_arch)
    _, config = builder.build_module(context)
    config = cast(DSpineConfig, config)
    deeper = target_hf_config()
    deeper.num_hidden_layers = config.num_target_layers + 1
    with pytest.raises(
        ValueError,
        match=rf"trained against a target of {config.num_target_layers}"
        rf" layers, but this target has {deeper.num_hidden_layers}",
    ):
        _check_pairing(_SPECULATIVE, config, deeper)
