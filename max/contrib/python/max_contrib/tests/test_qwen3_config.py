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

"""Tests the Qwen3 ModuleV3 registrations."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from max.driver import CPU, DeviceSpec
from max.nn import Module
from max.nn.common_layers.rotary_embedding import (
    RotaryEmbedding,
    YarnRotaryEmbedding,
)
from max.nn.outputs import LogitRows, TapSpec
from max.nn.rope_scaling import (
    Llama3RopeScalingParams,
    LongRoPEScalingParams,
    YarnScalingParams,
)
from max.pipelines.lib import (
    GraphRole,
    KVCacheConfig,
    MAXModelConfig,
    PipelineConfig,
)
from max.pipelines.lib.config.model_config import HuggingFaceRepo
from max.pipelines.lib.interfaces.arch_config import ModelOutputConfig
from max.pipelines.lib.model_manifest import ModelManifest
from max.pipelines.lib.module_registration import (
    ModuleV3DecoderPipelineModel,
)
from max_contrib.architectures.qwen3 import (
    Qwen3Config,
    Qwen3Decoder,
    Qwen3MoeDecoder,
    qwen3_arch,
    qwen3_moe_arch,
)
from max_contrib.architectures.qwen3.layers.rotary_embedding import (
    Llama3RotaryEmbedding,
    LongRoPERotaryEmbedding,
    build_rotary_embedding,
)
from transformers import PreTrainedConfig


def test_dense_qwen3_registers_its_decoder() -> None:
    assert dict(qwen3_arch.modules) == {GraphRole.DECODER: Qwen3Decoder}
    assert qwen3_arch.config is Qwen3Config
    model = qwen3_arch.pipeline_model
    assert isinstance(model, type)
    assert issubclass(model, ModuleV3DecoderPipelineModel)
    assert model.decoder_cls is Qwen3Decoder
    assert issubclass(Qwen3Decoder, Module)


def test_the_registered_graph_keeps_its_input_order() -> None:
    """The graph's name and batch order predate registration: the name keys
    its precompiled MEFs and the batch puts the host row offsets after the
    logit count."""
    assert Qwen3Decoder.graph_name == "qwen3"
    assert Qwen3Decoder.input_layout == (
        "tokens",
        "input_row_offsets",
        "logit_rows",
        "signals",
        "kv",
    )


def test_moe_qwen3_registers_its_decoder() -> None:
    assert dict(qwen3_moe_arch.modules) == {GraphRole.DECODER: Qwen3MoeDecoder}
    assert qwen3_moe_arch.config is Qwen3Config
    model = qwen3_moe_arch.pipeline_model
    assert isinstance(model, type)
    assert issubclass(model, ModuleV3DecoderPipelineModel)
    assert model.decoder_cls is Qwen3MoeDecoder
    assert issubclass(Qwen3MoeDecoder, Module)


def test_each_rope_scaling_builds_its_own_table() -> None:
    def build(
        params: (
            Llama3RopeScalingParams
            | LongRoPEScalingParams
            | YarnScalingParams
            | None
        ),
    ) -> RotaryEmbedding:
        return build_rotary_embedding(8, 4, 10000.0, 64, CPU(), params)

    assert type(build(None)).__name__ == "RotaryEmbedding"
    assert isinstance(
        build(
            Llama3RopeScalingParams(
                factor=4.0,
                low_freq_factor=1.0,
                high_freq_factor=4.0,
                orig_max_position=32,
            )
        ),
        Llama3RotaryEmbedding,
    )
    assert isinstance(
        build(
            YarnScalingParams(
                factor=2.0,
                beta_fast=32.0,
                beta_slow=1.0,
                original_max_position_embeddings=32,
                truncate=False,
            )
        ),
        YarnRotaryEmbedding,
    )
    longrope = build(
        LongRoPEScalingParams(
            short_factor=[1.0] * 4,
            long_factor=[2.0] * 4,
            original_max_position=32,
            max_position_embeddings=64,
        )
    )
    assert isinstance(longrope, LongRoPERotaryEmbedding)
    # LongRoPE widens the attention scale beyond the plain 1/sqrt(head_dim).
    assert longrope.compute_scale(None) > (1 / 8) ** 0.5


class _OfflineWeights:
    """An empty weight repo: no encoding to infer, so the config's encoding
    selection takes the architecture default without network access."""

    supported_encodings: frozenset[str] = frozenset()

    def files_for_encoding(self, encoding: str) -> list[str]:
        return []

    def encoding_for_file(
        self, filename: str, preferred_encoding: str | None = None
    ) -> str | None:
        return None


def _checkpoint_config(
    rope_scaling: dict[str, object] | None, max_seq_len: int = 64
) -> Qwen3Config:
    """Builds a Qwen3 config from a checkpoint's rope_scaling, no weights."""
    huggingface_config = cast(
        PreTrainedConfig,
        SimpleNamespace(
            hidden_size=16,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_hidden_layers=1,
            intermediate_size=32,
            vocab_size=64,
            head_dim=8,
            max_position_embeddings=max_seq_len,
            original_max_position_embeddings=32,
            rope_theta=10_000.0,
            rope_scaling=rope_scaling,
        ),
    )
    model_config = MAXModelConfig.model_construct(
        model_path="test/qwen3",
        weight_path=[Path("test/qwen3/model.safetensors")],
        rope_type=None,
        device_specs=[DeviceSpec.cpu()],
        kv_cache=KVCacheConfig(),
        quantization_encoding="bfloat16",
        data_parallel_degree=1,
        use_subgraphs=True,
    )
    # Seeding the loaded checkpoint state keeps the getters off the network.
    model_config._huggingface_config = huggingface_config
    model_config._cached_weight_repo = cast(HuggingFaceRepo, _OfflineWeights())
    pipeline_config = PipelineConfig.model_construct(
        models=ModelManifest({"main": model_config})
    )
    return Qwen3Config.initialize_from_config(
        pipeline_config,
        huggingface_config,
        model_config,
        max_seq_len=max_seq_len,
    )


def test_a_yarn_checkpoint_selects_yarn_scaling() -> None:
    """A yarn checkpoint parses into YaRN parameters and builds the core yarn
    rotary, whose table covers the configured window instead of doubling it."""
    config = _checkpoint_config(
        {
            "rope_type": "yarn",
            "factor": 2.0,
            "beta_fast": 64.0,
            "beta_slow": 1.5,
            "truncate": True,
        }
    )
    params = config.rope_scaling_params
    assert isinstance(params, YarnScalingParams)
    assert params.factor == 2.0
    assert params.beta_fast == 64.0
    assert params.beta_slow == 1.5
    assert params.original_max_position_embeddings == 64
    assert params.truncate is True

    rope = build_rotary_embedding(
        config.kv_params.head_dim,
        config.num_attention_heads,
        config.rope_theta,
        config.max_seq_len,
        CPU(),
        params,
    )
    # The frequency table needs the eager interpreter, so its yarn shape
    # ([64, 4, 2]) is asserted by the rope target.
    assert isinstance(rope, YarnRotaryEmbedding)


def test_a_longrope_checkpoint_builds_the_longrope_rotary() -> None:
    config = _checkpoint_config(
        {
            "type": "longrope",
            "short_factor": [1.0] * 4,
            "long_factor": [2.0] * 4,
            "original_max_position_embeddings": 32,
        }
    )
    params = config.rope_scaling_params
    assert isinstance(params, LongRoPEScalingParams)
    assert params.original_max_position == 32
    rope = build_rotary_embedding(
        config.kv_params.head_dim,
        config.num_attention_heads,
        config.rope_theta,
        config.max_seq_len,
        CPU(),
        params,
    )
    assert isinstance(rope, LongRoPERotaryEmbedding)


def test_a_default_rope_scaling_selects_no_scaling() -> None:
    assert _checkpoint_config({"type": "default"}).rope_scaling_params is None
    assert _checkpoint_config(None).rope_scaling_params is None


def test_an_unknown_rope_scheme_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="dynamo"):
        _checkpoint_config({"type": "dynamo"})


def test_a_hidden_state_request_becomes_a_tap() -> None:
    config = _checkpoint_config(None)
    assert config.logit_row_kind is LogitRows.LAST
    assert config.taps == ()
    config.finalize(
        PreTrainedConfig.from_dict(
            {"rms_norm_eps": 1e-6, "tie_word_embeddings": False}
        ),
        {},
        ModelOutputConfig(taps=(TapSpec(layers=(3, 5)),)),
    )
    assert config.taps == (TapSpec(layers=(3, 5)),)
