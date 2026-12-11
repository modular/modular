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

"""Loads the published Ergo config through the local shims."""

from pathlib import Path

from max.pipelines.architectures import hf_config_shims
from transformers import AutoConfig

TESTDATA = Path(__file__).parent / "testdata"


def test_ergo_config() -> None:
    config = AutoConfig.from_pretrained(str(TESTDATA / "config.json"))
    assert isinstance(config, hf_config_shims.ErgoHFConfig)
    assert config.model_type == "ergo"
    assert config.num_hidden_layers == 64
    assert config.hidden_size == 8192
    assert config.head_dim == 128
    assert config.num_experts == 256
    assert config.num_experts_per_tok == 8
    assert config.quantization_config == {"quant_method": "mxfp4"}

    assert config.sliding_window == 512
    full = [
        i for i, t in enumerate(config.layer_types) if t == "full_attention"
    ]
    assert len(config.layer_types) == 64
    assert full == list(range(3, 64, 4))
    assert set(config.layer_types) == {"sliding_attention", "full_attention"}
    assert config.mlp_layer_types == ["dense"] + ["sparse"] * 63
    assert config.rope_parameters == {
        "sliding_attention": {"rope_type": "default", "rope_theta": 1e6},
        "full_attention": None,
    }


def test_config_that_states_derived_fields() -> None:
    """The shim keeps stated schedules and nested RoPE parameters."""
    config = AutoConfig.from_pretrained(str(TESTDATA / "config.json"))
    # Each stated value differs from the one the shim derives, so the test
    # fails if the shim derives the field again.
    stated: dict[str, object] = {
        "layer_types": ["full_attention"] + ["sliding_attention"] * 63,
        "mlp_layer_types": ["dense"] * 2 + ["sparse"] * 62,
        "rope_parameters": {
            "sliding_attention": {"rope_type": "default", "rope_theta": 1e4},
            "full_attention": None,
        },
    }
    again = hf_config_shims.ErgoHFConfig(**{**config.to_dict(), **stated})
    assert again.layer_types == stated["layer_types"]
    assert again.mlp_layer_types == stated["mlp_layer_types"]
    assert again.rope_parameters == stated["rope_parameters"]
    assert again.sliding_window == 512
