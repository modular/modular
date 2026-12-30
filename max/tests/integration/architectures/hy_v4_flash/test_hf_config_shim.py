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

"""Loads the published Hy4-flash config through the local shims."""

from pathlib import Path

from max.pipelines.architectures import hf_config_shims
from transformers import AutoConfig

TESTDATA = Path(__file__).parent / "testdata"

DSA_LAYERS = [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41]


def test_hy_v4_flash_config() -> None:
    config = AutoConfig.from_pretrained(str(TESTDATA / "config.json"))
    assert isinstance(config, hf_config_shims.HYV4FlashHFConfig)
    assert config.model_type == "hy_v4_flash"

    text = config.text_config
    assert text.model_type == "hy_v4_flash_text"
    assert text.num_hidden_layers == 42
    assert text.hidden_size == 3072
    assert text.num_attention_heads == 32
    assert text.num_key_value_heads == 32
    assert text.swa_num_attention_heads == 64
    assert text.qk_head_dim == 256
    assert text.head_dim == 64
    assert text.swa_qk_nope_head_dim == 192
    assert text.swa_v_head_dim == 256
    assert text.n_routed_experts == 512
    assert text.num_experts_per_tok == 16
    assert text.rms_norm_eps == 1e-5
    assert text.index_kpool == 4
    assert text.engram_layer_ids == [2, 12, 22, 32]

    dsa = [
        i
        for i, t in enumerate(text.layer_types)
        if t == "deepseek_sparse_attention"
    ]
    assert len(text.layer_types) == 42
    assert dsa == DSA_LAYERS
    assert set(text.layer_types) == {
        "deepseek_sparse_attention",
        "sliding_attention",
    }
    assert text.mlp_layer_types == ["dense"] + ["sparse"] * 41

    rope = text.rope_parameters
    assert rope["deepseek_sparse_attention"]["rope_theta"] == 1e7
    assert rope["sliding_attention"]["rope_theta"] == 1e4
    assert rope["sliding_attention"]["mrope_section"] == [12, 10, 10]

    # The published vision config names the top-level model type.
    assert config.vision_config.model_type == "hy_v4_flash_vision"
    assert config.vision_config.num_hidden_layers == 27
