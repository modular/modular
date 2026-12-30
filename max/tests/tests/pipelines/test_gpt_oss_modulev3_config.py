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

"""Tests the GPT-OSS ModuleV3 registration and config finalization."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import NonCallableMock

import numpy as np
import pytest
from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef
from max.graph.weights import WeightData
from max.nn.outputs import LogitRows, TapSpec
from max.nn.rope_scaling import YarnScalingParams
from max.pipelines.architectures.gpt_oss_modulev3 import (
    GptOss,
    gpt_oss_modulev3_arch,
)
from max.pipelines.architectures.gpt_oss_modulev3.layers.moe import GptOssMoE
from max.pipelines.architectures.gpt_oss_modulev3.model_config import (
    GptOssConfig,
)
from max.pipelines.lib import GraphRole
from max.pipelines.lib.interfaces.arch_config import ModelOutputConfig
from max.pipelines.lib.module_registration import (
    ModuleV3DecoderPipelineModel,
    finalize_config,
)
from max.tensor import default_device, default_dtype
from max.tensor.sharding import DeviceMesh


def _config() -> GptOssConfig:
    return GptOssConfig(
        vocab_size=8,
        hidden_size=4,
        intermediate_size=8,
        num_hidden_layers=2,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=4,
        hidden_activation="silu",
        max_position_embeddings=16,
        rms_norm_eps=1e-5,
        rope_theta=150000.0,
        attention_bias=True,
        sliding_window=4,
        num_local_experts=4,
        num_experts_per_tok=2,
        router_aux_loss_coef=0.9,
        layer_types=["sliding_attention", "full_attention"],
        attention_dropout=0.0,
        rope_scaling=YarnScalingParams(
            factor=32.0,
            beta_fast=32.0,
            beta_slow=1.0,
            original_max_position_embeddings=4096,
            truncate=False,
        ),
        query_pre_attn_scalar=None,
        final_logit_softcapping=None,
        attn_logit_softcapping=None,
        swiglu_limit=7.0,
        dtype=DType.bfloat16,
        devices=[],
        interleaved_rope_weights=False,
        kv_params=NonCallableMock(),
    )


def _weight() -> WeightData:
    return WeightData.from_numpy(np.zeros((1,), np.float32), "w")


def test_arch_registers_the_decoder_module() -> None:
    assert gpt_oss_modulev3_arch.modules == {GraphRole.DECODER: GptOss}
    model = gpt_oss_modulev3_arch.pipeline_model
    assert isinstance(model, type)
    assert issubclass(model, ModuleV3DecoderPipelineModel)
    assert model.decoder_cls is GptOss


def test_arch_accepts_float16() -> None:
    assert "float16" in gpt_oss_modulev3_arch.supported_encodings


def test_finalize_returns_a_finalized_copy() -> None:
    config = _config()
    finalized = config.finalize(
        SimpleNamespace(tie_word_embeddings=True),
        {"language_model.lm_head.weight": _weight()},
        ModelOutputConfig(logit_row_kind=LogitRows.VERIFY),
    )

    assert finalized is not config
    assert finalized.tie_word_embeddings
    assert not config.tie_word_embeddings


def test_finalize_rejects_a_tap_the_decoder_does_not_serve() -> None:
    with pytest.raises(ValueError, match="serves no hidden-state tap"):
        finalize_config(
            _config(),
            SimpleNamespace(tie_word_embeddings=False),
            {"language_model.lm_head.weight": _weight()},
            ModelOutputConfig(taps=(TapSpec((-1,), rows=LogitRows.LAST),)),
        )


def test_finalize_ties_embeddings_without_an_lm_head() -> None:
    finalized = _config().finalize(
        SimpleNamespace(tie_word_embeddings=False), {}, ModelOutputConfig()
    )

    assert finalized.tie_word_embeddings


def _finalize_over(
    n_devices: int,
    *,
    heads: int = 8,
    kv_heads: int = 2,
    intermediate_size: int = 8,
) -> GptOssConfig:
    config = replace(
        _config(),
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        intermediate_size=intermediate_size,
        devices=[DeviceRef.GPU(i) for i in range(n_devices)],
    )
    return config.finalize(
        SimpleNamespace(tie_word_embeddings=False), {}, ModelOutputConfig()
    )


@pytest.mark.parametrize(
    ("n_devices", "kv_heads"),
    [
        pytest.param(2, 4, id="devices-divide-kv-heads"),
        pytest.param(4, 2, id="devices-repeat-kv-heads"),
        pytest.param(8, 8, id="one-kv-head-per-device"),
    ],
)
def test_finalize_accepts_a_tensor_parallel_split(
    n_devices: int, kv_heads: int
) -> None:
    finalized = _finalize_over(n_devices, kv_heads=kv_heads)
    assert len(finalized.devices) == n_devices


@pytest.mark.parametrize(
    ("n_devices", "heads", "kv_heads"),
    [
        pytest.param(4, 6, 2, id="query-heads-not-divisible"),
        pytest.param(2, 8, 3, id="kv-heads-neither-divide-nor-repeat"),
    ],
)
def test_finalize_rejects_heads_that_do_not_split(
    n_devices: int, heads: int, kv_heads: int
) -> None:
    with pytest.raises(ValueError, match="attention head"):
        _finalize_over(n_devices, heads=heads, kv_heads=kv_heads)


def test_finalize_rejects_an_intermediate_size_that_does_not_split() -> None:
    with pytest.raises(ValueError, match="intermediate_size"):
        _finalize_over(4, intermediate_size=6)


def test_finalize_skips_the_split_checks_on_one_device() -> None:
    finalized = _finalize_over(1, heads=6, kv_heads=3, intermediate_size=6)
    assert len(finalized.devices) == 1


def test_moe_clamps_to_the_config_swiglu_limit() -> None:
    mesh = DeviceMesh((CPU(),), (1,), ("tp",))
    config = replace(_config(), swiglu_limit=3.5)
    with F.lazy(), default_dtype(DType.bfloat16), default_device(mesh):
        moe = GptOssMoE(config)

    assert moe.limit == 3.5
