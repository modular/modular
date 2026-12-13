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

"""Tests Ricursive registration and checkpoint output finalization."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import NonCallableMock

import pytest
from max import functional as F
from max.dtype import DType
from max.graph.weights import WeightsFormat
from max.nn.legacy.transformer import ReturnHiddenStates, ReturnLogits
from max.pipelines.architectures.ricursiveforcausallm import (
    network as network_module,
)
from max.pipelines.architectures.ricursiveforcausallm import (
    ricursiveforcausallm_arch,
)
from max.pipelines.architectures.ricursiveforcausallm.layers.attention import (
    RicursiveAttention,
)
from max.pipelines.architectures.ricursiveforcausallm.layers.hybrid_kv_cache import (
    HybridLayerSlot,
)
from max.pipelines.architectures.ricursiveforcausallm.layers.transformer_block import (
    RicursiveTransformerBlock,
)
from max.pipelines.architectures.ricursiveforcausallm.model_config import (
    RicursiveConfig,
)
from max.pipelines.architectures.ricursiveforcausallm.network import (
    Ricursive,
    RicursiveTextModel,
)
from max.pipelines.lib import GraphRole, WeightNaming, WeightTransform
from max.pipelines.lib.interfaces.arch_config import ModelOutputConfig
from max.pipelines.lib.module_registration import (
    ModuleV3DecoderPipelineModel,
    _registered_weight_naming,
    graph_name,
)
from max.tensor import Tensor


def _config() -> RicursiveConfig:
    return RicursiveConfig(
        dtype=DType.bfloat16,
        kv_params=NonCallableMock(),
        devices=[],
        vocab_size=8,
        hidden_size=4,
        intermediate_size=8,
        num_hidden_layers=2,
        num_attention_heads=1,
        num_key_value_heads=1,
        checkpoint_n_kv_heads=1,
        head_dim=4,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=4,
        rope_theta=10000.0,
        max_position_embeddings=16,
        rms_norm_eps=1e-6,
        embed_scale=1.0,
        ffn_clamp_threshold=30.0,
        gate_full_precision=False,
        use_valres=False,
        use_gated_attention=False,
        max_seq_len=16,
    )


def test_registers_the_decoder_module() -> None:
    assert dict(ricursiveforcausallm_arch.modules) == {
        GraphRole.DECODER: Ricursive
    }
    assert ricursiveforcausallm_arch.pipeline_model is not None
    assert issubclass(
        ricursiveforcausallm_arch.pipeline_model,
        ModuleV3DecoderPipelineModel,
    )
    assert graph_name(Ricursive) == "Ricursive"


def test_serializes_decoder_target_weight_naming() -> None:
    pipeline_model = ricursiveforcausallm_arch.pipeline_model
    assert pipeline_model is not None
    assert issubclass(pipeline_model, ModuleV3DecoderPipelineModel)
    adapter = ricursiveforcausallm_arch.weight_adapters[
        WeightsFormat.safetensors
    ]
    assert isinstance(adapter, WeightTransform)

    naming = _registered_weight_naming(pipeline_model, adapter)

    assert WeightNaming(naming).__serialize__() == {
        GraphRole.DECODER: [
            {
                "checkpoint": "target",
                "rules": [
                    {
                        "rule": "WeightRenaming",
                        "pattern": r"^model\.",
                        "replacement": "language_model.",
                    },
                    {
                        "rule": "WeightRenaming",
                        "pattern": r"^lm_head\.",
                        "replacement": "language_model.lm_head.",
                    },
                ],
            }
        ]
    }


def test_initialize_supports_nvfp4_with_bfloat16_compute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "float4_e2m1fnx2" in ricursiveforcausallm_arch.supported_encodings
    monkeypatch.setattr(
        RicursiveConfig,
        "construct_kv_params",
        staticmethod(lambda **_kwargs: NonCallableMock()),
    )
    huggingface_config = SimpleNamespace(
        quantization_config={"quant_algo": "NVFP4"},
        vocab_size=8,
        hidden_size=4,
        intermediate_size=8,
        num_hidden_layers=2,
        num_attention_heads=10,
        num_key_value_heads=1,
        head_dim=4,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=4,
        rope_theta=10000.0,
        max_position_embeddings=16,
        rms_norm_eps=1e-6,
        embed_scale=1.0,
        ffn_clamp_threshold=30.0,
        gate_full_precision=False,
        use_valres=False,
        use_gated_attention=False,
        tie_word_embeddings=True,
    )
    model_config = SimpleNamespace(
        huggingface_config=huggingface_config,
        quantization_encoding="float4_e2m1fnx2",
        weight_path=[],
        huggingface_weight_repo=SimpleNamespace(
            supported_encodings={"float4_e2m1fnx2"}
        ),
        kv_cache=SimpleNamespace(kv_cache_format=None),
        device_specs=[],
    )

    config = RicursiveConfig.initialize(
        NonCallableMock(model=model_config), max_seq_len=16
    )

    assert config.quantization_encoding == "float4_e2m1fnx2"
    assert config.dtype == DType.bfloat16
    assert config.checkpoint_n_kv_heads == 1
    assert config.num_key_value_heads == 2


def test_attention_loads_and_replicates_checkpoint_kv_heads() -> None:
    with F.lazy():
        attention = RicursiveAttention(
            interleaved=False,
            num_attention_heads=10,
            num_key_value_heads=2,
            checkpoint_n_kv_heads=1,
            hidden_size=16,
            kv_params=NonCallableMock(head_dim=4),
            is_sliding=False,
            rms_norm_eps=1e-6,
            sliding_window=4,
            use_valres=False,
            use_gated_attention=False,
            gate_full_precision=False,
        )
        repeated = attention._replicate_kv_heads(Tensor.zeros([3, 1, 4]))

    assert list(attention.k_proj.weight.shape) == [4, 16]
    assert list(attention.v_proj.weight.shape) == [4, 16]
    assert list(repeated.shape) == [3, 8]


class _CacheIndexRecorder(RicursiveTransformerBlock):
    def __init__(self, indices: list[Tensor], tables: list[Tensor]) -> None:
        super().__init__(
            attention=NonCallableMock(),
            mlp=NonCallableMock(),
            hidden_size=4,
            rms_norm_eps=1e-6,
        )
        self.indices = indices
        self.tables = tables

    def forward(
        self,
        layer_idx: Tensor,
        x: Tensor,
        kv_collection: object,
        freqs_cis: Tensor,
        *,
        value_residual: Tensor | None = None,
        input_row_offsets: Tensor,
    ) -> Tensor:
        self.indices.append(layer_idx)
        self.tables.append(freqs_cis)
        return x


def test_shared_blocks_receive_their_cache_local_layer_indices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layer_types = [
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "full_attention",
    ]
    counts = {"sliding_attention": 0, "full_attention": 0}
    slots = []
    for layer_type in layer_types:
        slots.append(
            HybridLayerSlot(
                layer_type=layer_type,
                is_sliding=layer_type == "sliding_attention",
                kv_params=NonCallableMock(head_dim=4),
                layer_idx_in_cache=counts[layer_type],
            )
        )
        counts[layer_type] += 1
    monkeypatch.setattr(
        network_module, "hybrid_layer_plan", lambda *_args: slots
    )
    monkeypatch.setattr(
        network_module, "as_subgraph", lambda layer, name: layer
    )
    config = replace(
        _config(),
        num_hidden_layers=len(layer_types),
        layer_types=layer_types,
        tie_word_embeddings=True,
    )
    with F.lazy():
        model = RicursiveTextModel(config)
        model.embed_tokens.weight = Tensor.zeros([8, 4], dtype=DType.bfloat16)
        model.norm.weight = Tensor.ones([4], dtype=DType.bfloat16)
        indices: list[Tensor] = []
        tables: list[Tensor] = []
        model.layers = type(model.layers)(
            [_CacheIndexRecorder(indices, tables) for _ in layer_types]
        )

        model(
            Tensor([0, 1], dtype=DType.int64),
            NonCallableMock(),
            NonCallableMock(),
            Tensor([1], dtype=DType.int64),
            Tensor([0, 2], dtype=DType.int64),
        )

    assert model._layer_idx_in_cache == [0, 0, 1, 1]
    assert len(indices) == len(layer_types)
    assert len({id(index) for index in indices}) == len(layer_types)
    assert all(index.dtype == DType.uint32 for index in indices)
    assert all(list(index.shape) == [] for index in indices)
    # Blocks of one attention kind share one device RoPE table.
    assert tables[0] is tables[2]
    assert tables[1] is tables[3]
    assert tables[0] is not tables[1]


def test_finalize_applies_the_output_config() -> None:
    config = _config()
    config.finalize(
        SimpleNamespace(tie_word_embeddings=True, quantization_config=None),
        {},
        ModelOutputConfig(return_logits=ReturnLogits.VARIABLE),
    )

    assert config.return_logits == ReturnLogits.VARIABLE
    assert config.return_hidden_states == ReturnHiddenStates.NONE
    assert config.tie_word_embeddings
    assert config.mlp_quant_config is None


def test_finalize_rejects_hidden_states() -> None:
    with pytest.raises(ValueError, match="does not return hidden states"):
        _config().finalize(
            SimpleNamespace(tie_word_embeddings=True, quantization_config=None),
            {},
            ModelOutputConfig(return_hidden_states=ReturnHiddenStates.LAST),
        )
