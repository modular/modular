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
"""Gemma 4 ModuleV3 text config works with the dataclass helpers."""

import dataclasses
from pathlib import Path
from unittest.mock import Mock

from max.driver import DeviceSpec
from max.pipelines.architectures import hf_config_shims  # noqa: F401
from max.pipelines.architectures.gemma4_modulev3.model_config import (
    Gemma4TextConfig,
)
from max.pipelines.lib import KVCacheConfig
from transformers import AutoConfig

_CONFIG_DIR = Path(
    "max/tests/integration/architectures/gemma4/configs/gemma4_e4b"
)


def _text_config() -> Gemma4TextConfig:
    model = Mock()
    model.kv_cache = KVCacheConfig()
    model.quantization_encoding = "bfloat16"
    model.weight_path = [Path("model.safetensors")]
    model.rope_type = "default"
    model.device_specs = [DeviceSpec.cpu()]
    model.data_parallel_degree = 1
    pipeline_config = Mock()
    pipeline_config.model = model
    pipeline_config.speculative = None
    hf_config = AutoConfig.from_pretrained(str(_CONFIG_DIR))
    return Gemma4TextConfig.initialize_from_config(
        pipeline_config, hf_config.text_config, max_seq_len=1024
    )


def test_text_config_supports_dataclass_helpers() -> None:
    config = _text_config()
    assert "rope_theta=-1.0" in repr(config)
    assert dataclasses.asdict(config)["rope_scaling"] is None
    assert dataclasses.replace(config, max_seq_len=512).max_seq_len == 512
