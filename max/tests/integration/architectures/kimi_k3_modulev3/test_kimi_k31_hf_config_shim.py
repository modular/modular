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
"""Guards `hf_config_shims.KimiK31HFConfig`, the ``kimi_k31`` AutoConfig shim.

Kimi K3.1 Pro ships no modeling code and points ``auto_map.AutoConfig`` at a
remote ``configuration_kimi_k3.py``, so without a registered shim
``AutoConfig.from_pretrained`` demands ``trust_remote_code`` (or fails) before
MAX ever sees the checkpoint. The shim must also hand every field the
architecture reads through unchanged -- ``dsa_config`` above all, which is
the whole difference from K3 and stays the plain dict the checkpoint states.

Both checkpoints' real ``config.json`` are committed under ``testdata/``, so
this runs against the published files.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from max.pipelines.architectures import register_all_models
from max.pipelines.architectures.hf_config_shims import (
    KimiK3HFConfig,
    KimiK31HFConfig,
)
from max.pipelines.architectures.kimi_k3_modulev3.model import KimiK3ModelConfig
from max.pipelines.architectures.kimi_k3_modulev3.model_config import (
    KimiK31Config,
)
from max.pipelines.lib.registry import PIPELINE_REGISTRY
from transformers.models.auto.configuration_auto import CONFIG_MAPPING


def _testdata_dir() -> Path:
    return Path(os.environ["KIMI_K31_TESTDATA"])


def _checkpoint_config(name: str) -> dict[str, Any]:
    config: dict[str, Any] = json.loads((_testdata_dir() / name).read_text())
    return config


def test_the_k31_model_type_is_registered() -> None:
    """`AutoConfig` resolves `kimi_k31` in the process that serves the model."""
    register_all_models()

    assert CONFIG_MAPPING["kimi_k31"] is KimiK31HFConfig


def test_the_shim_hands_the_architecture_every_field_it_reads() -> None:
    checkpoint = _checkpoint_config("kimi_k31_pro_config.json")
    config = KimiK31HFConfig(**checkpoint)

    assert config.architectures == ["KimiK31ForConditionalGeneration"]
    # The text tower is K3's, model type and all.
    assert config.text_config.model_type == "kimi_linear"
    # `dsa_config` stays the dict the checkpoint states, which is what the
    # model config parses; a flattened or dropped block would be a silently
    # dense model.
    assert (
        config.text_config.dsa_config == checkpoint["text_config"]["dsa_config"]
    )

    model = KimiK3ModelConfig.from_huggingface_config(
        {"text_config": config.text_config.to_dict()}
    )
    assert model.dsa is not None
    assert model.dsa.num_dsa_layers == 24
    # The checkpoint states its layers 1-based; the parse converts them once.
    assert model.dsa.layer_indices == tuple(
        layer - 1 for layer in config.text_config.dsa_config["dsa_layers"]
    )


def test_the_k3_shim_is_unchanged_by_the_k31_one() -> None:
    """K3's checkpoint still loads, and still declares no `dsa_config`."""
    config = KimiK3HFConfig(**_checkpoint_config("kimi_k3_config.json"))

    assert config.architectures == ["KimiK3ForConditionalGeneration"]
    assert getattr(config.text_config, "dsa_config", None) is None

    model = KimiK3ModelConfig.from_huggingface_config(
        {"text_config": config.text_config.to_dict()}
    )
    assert model.dsa is None


def test_the_k31_architecture_is_registered_with_the_k31_config() -> None:
    """The registry maps K3.1's checkpoint name to the DSA-requiring config."""
    register_all_models()
    architecture = PIPELINE_REGISTRY.retrieve_architecture(
        "KimiK31ForConditionalGeneration_ModuleV3"
    )

    assert architecture is not None
    assert architecture.config is KimiK31Config
