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

from max import functional as F
from max.driver import CPU, DeviceSpec
from max.nn.kv_cache import KVCacheParams
from max.pipelines.architectures import hf_config_shims  # noqa: F401
from max.pipelines.architectures.gemma4_modulev3.arch import (
    gemma4_modulev3_arch,
)
from max.pipelines.architectures.gemma4_modulev3.gemma4 import (
    Gemma4TextModel,
)
from max.pipelines.architectures.gemma4_modulev3.model_config import (
    Gemma4Config,
    Gemma4TextConfig,
)
from max.pipelines.lib import KVCacheConfig
from max.pipelines.lib.pipeline_parallel import (
    PipelinedModel,
    PipelineStage,
    split_layers,
)
from max.pipelines.speculative import spec_adapters
from max.tensor.sharding import DeviceMesh
from transformers import AutoConfig

_CONFIG_DIR = Path(
    "max/tests/integration/architectures/gemma4_modulev3/configs/gemma4_e4b"
)


def _text_config() -> Gemma4TextConfig:
    model = Mock()
    model.kv_cache = KVCacheConfig()
    model.quantization_encoding = "bfloat16"
    model.weight_path = [Path("model.safetensors")]
    model.rope_type = "default"
    model.device_specs = [DeviceSpec.cpu()]
    model.data_parallel_degree = 1
    model.pipeline_stage = None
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


def _stage_config(stage: PipelineStage) -> Gemma4Config:
    model = Mock()
    model.kv_cache = KVCacheConfig()
    model.quantization_encoding = "bfloat16"
    model.weight_path = [Path("model.safetensors")]
    model.rope_type = "default"
    model.device_specs = [DeviceSpec.cpu()]
    model.max_length = None
    model.data_parallel_degree = 1
    model.pipeline_stage = stage
    model.vision_config_overrides = {}
    pipeline_config = Mock()
    pipeline_config.model = model
    pipeline_config.speculative = None
    hf_config = AutoConfig.from_pretrained(str(_CONFIG_DIR))
    return Gemma4Config.initialize_from_config(
        pipeline_config, hf_config, max_seq_len=1024
    )


def test_a_pipeline_stage_holds_its_layers_and_their_kv() -> None:
    """A later stage caches only its layers and still declares the images,
    which only the first stage merges."""
    hf_config = AutoConfig.from_pretrained(str(_CONFIG_DIR))
    layer_types = list(hf_config.text_config.layer_types)
    spec = Gemma4Config.construct_partition_spec(hf_config)
    first, _ = split_layers(spec, 2, [24, 18])
    config = _stage_config(PipelineStage(1, 2, range(first, len(layer_types))))
    assert config.layer_ids == range(first, len(layer_types))
    assert config.vision_config is not None
    sliding, full = config.kv_params.children.values()
    assert isinstance(sliding, KVCacheParams)
    assert isinstance(full, KVCacheParams)
    held = layer_types[first:]
    assert sliding.num_layers == held.count("sliding_attention")
    assert full.num_layers == held.count("full_attention")


def test_a_middle_stage_builds_only_its_layers() -> None:
    """Layer names stay global, and only the first and last stages embed."""
    config = _stage_config(PipelineStage(1, 3, range(6, 18)))
    mesh = DeviceMesh((CPU(),), (1,), ("tp",))
    with F.lazy():
        model = Gemma4TextModel(config, mesh)
    names = {name for name, _ in model.parameters}
    assert {
        name.split(".")[1] for name in names if name.startswith("layers.")
    } == {str(i) for i in range(6, 18)}
    assert not any(
        n.startswith(("embed_tokens.", "norm.", "lm_head.")) for n in names
    )


def test_the_registered_decoder_builds_stages() -> None:
    model = gemma4_modulev3_arch.pipeline_model
    assert isinstance(model, type)
    assert issubclass(model, PipelinedModel)


def test_the_assistant_drafts_on_the_last_stage() -> None:
    assert spec_adapters.speculates_on_last_stage(
        gemma4_modulev3_arch.name, "mtp"
    )
