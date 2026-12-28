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

"""Tests the OLMo2 ModuleV3 registration and config finalization."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import NonCallableMock

import numpy as np
import pytest
from max.dtype import DType
from max.graph.weights import WeightData
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.architectures.olmo2_modulev3 import (
    Olmo2,
    Olmo2Config,
    olmo2_modulev3_arch,
)
from max.pipelines.lib import GraphRole
from max.pipelines.lib.interfaces.arch_config import ModelOutputConfig
from max.pipelines.lib.module_registration import (
    ModuleV3DecoderPipelineModel,
    finalize_config,
)


def _config() -> Olmo2Config:
    return Olmo2Config(
        vocab_size=8,
        hidden_size=4,
        intermediate_size=8,
        num_hidden_layers=2,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=4,
        max_position_embeddings=16,
        rms_norm_eps=1e-6,
        rope_theta=500000.0,
        attention_bias=False,
        tie_word_embeddings=False,
        attention_multiplier=0.5,
        embedding_multiplier=1.0,
        residual_multiplier=1.0,
        dtype=DType.bfloat16,
        devices=[],
        interleaved_rope_weights=False,
        kv_params=NonCallableMock(),
    )


def _weight() -> WeightData:
    return WeightData.from_numpy(np.zeros((1,), np.float32), "w")


def test_arch_registers_the_decoder_module() -> None:
    assert olmo2_modulev3_arch.modules == {GraphRole.DECODER: Olmo2}
    model = olmo2_modulev3_arch.pipeline_model
    assert isinstance(model, type)
    assert issubclass(model, ModuleV3DecoderPipelineModel)
    assert model.decoder_cls is Olmo2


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
