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
"""Stages the same ModuleV3 DFlash draft with tied and untied targets."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import NonCallableMock

import pytest
from max import functional as F
from max.driver import CPU, Buffer, DeviceSpec
from max.dtype import DType
from max.graph.type import Shape
from max.graph.weights import WeightData
from max.nn.kv_cache import MHAKVCacheParams, MultiKVCacheParams
from max.nn.outputs import LogitRows
from max.pipelines.architectures import register_all_models
from max.pipelines.architectures.dflash_llama3.draft import DFlashLlama3Draft
from max.pipelines.architectures.gemma4_modulev3.model_config import (
    Gemma4Config,
)
from max.pipelines.architectures.gemma4_modulev3.modules import Gemma4Decoder
from max.pipelines.architectures.llama3_modulev3.llama3 import Llama3Decoder
from max.pipelines.architectures.llama3_modulev3.model_config import (
    Llama3DecoderConfig,
)
from max.pipelines.lib import KVCacheConfig, PipelineConfig
from max.pipelines.lib.interfaces.arch_config import ModelOutputConfig
from max.pipelines.lib.interfaces.pipeline_model import ModelLoadContext
from max.pipelines.lib.module_registration import construct_module, device_mesh
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    _kv_tree,
    _Pairing,
    spec_decode_module,
)
from max.pipelines.lib.registration_runtime import ModuleRuntime
from max.pipelines.speculative import SpeculativeConfig
from max.tensor import default_device, default_dtype
from transformers import AutoConfig


@pytest.mark.parametrize(
    "arch", ["Gemma4ForConditionalGeneration", "LlamaForCausalLM"]
)
def test_dflash_uses_target_vocabulary(arch: str) -> None:
    register_all_models()
    dims = dict(
        hidden_size=256,
        intermediate_size=512,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        vocab_size=512,
        num_hidden_layers=2,
        max_position_embeddings=512,
    )
    hybrid = dict(
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=128,
    )
    tied = arch == "Gemma4ForConditionalGeneration"
    if tied:
        hf = AutoConfig.for_model(
            "gemma4",
            text_config=dict(
                **dims,
                **hybrid,
                global_head_dim=128,
                num_global_key_value_heads=1,
                tie_word_embeddings=True,
                final_logit_softcapping=30.0,
            ),
            vision_config={},
        )
    else:
        hf = AutoConfig.for_model(
            "llama",
            **dims,
            tie_word_embeddings=False,
            embedding_multiplier=2.0,
            logits_scaling=3.0,
        )
    draft_hf = AutoConfig.for_model(
        "qwen3",
        **dims,
        **hybrid,
        architectures=["DFlashDraftModel"],
        use_sliding_window=True,
        block_size=4,
        dflash_config={"mask_token_id": 4, "target_layer_ids": [0, 1]},
    )
    spec = SpeculativeConfig(
        speculative_method="dflash", num_speculative_tokens=3
    )
    pc = NonCallableMock(
        spec=PipelineConfig,
        models=SimpleNamespace(main_architecture_name=arch),
        model=SimpleNamespace(
            huggingface_config=hf,
            quantization_encoding="bfloat16",
            weight_path=[Path("model-bf16.safetensors")],
            default_device_spec=DeviceSpec.cpu(),
            device_specs=[DeviceSpec.cpu()],
            data_parallel_degree=1,
            kv_cache=KVCacheConfig(kv_cache_page_size=128),
            vision_config_overrides={},
            pipeline_stage=None,
            use_subgraphs=False,
        ),
        draft_model=SimpleNamespace(
            huggingface_config=draft_hf,
            max_length=264,
            quantization_encoding="bfloat16",
        ),
        runtime=SimpleNamespace(prefer_module_v3=True, reasoning_parser=None),
        speculative=spec,
        needs_bitmask_constraints=False,
        artifact_export=False,
    )
    pairing = _Pairing.from_pipeline_config(pc)
    registration = pairing.draft.draft
    assert registration is not None
    target = (
        Gemma4Config.initialize(pc, max_seq_len=256)
        if tied
        else Llama3DecoderConfig.initialize(pc, max_seq_len=256)
    )
    kv = _kv_tree(pc, pairing, target.kv_params)
    draft = registration.configure(
        NonCallableMock(
            spec=ModelLoadContext,
            pipeline_config=pc,
            kv_params=kv.children["draft"],
        ),
        {},
    )
    reads = registration.target_hidden_states(spec, draft)
    mesh = device_mesh([CPU()], 1)
    if isinstance(target, Gemma4Config):
        target.kv_params = kv.child("target", MultiKVCacheParams)
        target.runtime = ModuleRuntime(
            mesh=mesh,
            data_parallel_degree=1,
            max_batch_input_tokens=256,
            max_batch_total_tokens=None,
        )
    else:
        target.kv_params = kv.child("target", MHAKVCacheParams)
    target.finalize(
        hf,
        {},
        ModelOutputConfig(
            logit_row_kind=LogitRows.VERIFY,
            taps=(reads.tap,),
            target_layer_ids=reads.layer_ids or None,
        ),
    )
    with F.lazy(), default_device(mesh), default_dtype(DType.bfloat16):
        decoder = (
            Gemma4Decoder(target)
            if isinstance(target, Gemma4Config)
            else Llama3Decoder(target)
        )
        drafter = construct_module(DFlashLlama3Draft, draft, mesh)
        module = spec_decode_module(
            pc,
            kv,
            target.devices,
            target=decoder,
            target_config=target,
            draft=drafter,
            draft_config=draft,
            tap=reads.tap,
        )
    weights = {}
    for name, param in module.parameters:
        assert not name.startswith(("draft.embed_tokens.", "draft.lm_head."))
        shape = tuple(int(d) for d in param.shape)
        weights[name] = WeightData(
            name=name,
            dtype=param.dtype,
            shape=Shape(list(shape)),
            data=Buffer.zeros(shape, dtype=param.dtype),
        )
    assert "target.language_model.embed_tokens.weight" in weights
    assert ("target.language_model.lm_head.weight" in weights) == (not tied)
    with F.lazy(), default_device(CPU()), default_dtype(DType.bfloat16):
        module.stage(
            *module.driver_call().arguments,
            weights=weights,
            name="dflash",
        )
