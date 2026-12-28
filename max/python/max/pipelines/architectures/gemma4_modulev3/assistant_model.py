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
"""Gemma 4's ModuleV3 assistant: its config, which builds its module."""

from __future__ import annotations

from dataclasses import dataclass

from max import functional as F
from max.nn.kv_cache import KVCacheParams, MultiKVCacheParams
from max.pipelines.lib import CheckpointRole, WeightEntry, WeightTransform
from max.pipelines.lib.interfaces.pipeline_model import ModelLoadContext
from max.pipelines.lib.pipeline_parallel import stage_layers
from max.pipelines.modeling.config_enums import supported_encoding_dtype
from max.tensor import default_device, default_dtype
from max.tensor.sharding import DeviceMesh

from .assistant_config import Gemma4AssistantConfig
from .gemma4_assistant import Gemma4AssistantModuleV3

__all__ = [
    "Gemma4AssistantDraftConfig",
    "Gemma4AssistantModuleV3DraftArchConfig",
]


@dataclass(frozen=True)
class Gemma4AssistantDraftConfig:
    """The assistant's module config, and what the pairing reads beside it."""

    module: Gemma4AssistantConfig

    @property
    def hidden_size(self) -> int:
        """Returns the target's hidden size, which the assistant drafts in."""
        return self.module.backbone_hidden_size

    @property
    def vocab_size(self) -> int:
        """Returns the vocabulary the assistant's head scores."""
        return self.module.vocab_size


class Gemma4AssistantModuleV3DraftArchConfig(Gemma4AssistantConfig):
    """The ModuleV3 assistant's config, which builds its module."""

    @classmethod
    def build_module(
        cls, context: ModelLoadContext
    ) -> tuple[Gemma4AssistantModuleV3, Gemma4AssistantDraftConfig]:
        """Builds the assistant over the target's KV params.

        ``context`` names them. The module holds no weights: it compiles with
        the weights :meth:`weight_entries` names. It embeds through the
        target's embedding, so spec decoding shares that onto it.

        Raises:
            ValueError: If the method isn't ``mtp``.
        """
        speculative = context.pipeline_config.speculative
        assert speculative is not None
        if not speculative.is_mtp():
            raise ValueError(
                "Gemma 4's assistant requires --speculative-method mtp, got"
                f" {speculative.speculative_method!r}."
            )
        target_kv = context.kv_params
        assert isinstance(target_kv, MultiKVCacheParams)
        sliding = target_kv.children["sliding_attention"]
        full = target_kv.children["full_attention"]
        assert isinstance(sliding, KVCacheParams)
        assert isinstance(full, KVCacheParams)
        draft_model = context.pipeline_config.draft_model
        assert draft_model is not None
        target_text = context.huggingface_config.text_config
        config = Gemma4AssistantConfig.from_huggingface_config(
            draft_model.huggingface_config,
            backbone_hidden_size=target_text.hidden_size,
            dtype=supported_encoding_dtype(
                draft_model.quantization_encoding or cls.DEFAULT_ENCODING
            ),
        )
        devices = [ref.to_device() for ref in sliding.devices]
        mesh = DeviceMesh(tuple(devices), (len(devices),), ("tp",))
        # A pipeline stage's caches hold only its own layers, so the
        # assistant finds the last sliding and full layers among those.
        layer_types = list(target_text.layer_types)
        layers = stage_layers(context.pipeline_config, len(layer_types))
        with F.lazy(), default_dtype(config.dtype), default_device(mesh):
            draft = Gemma4AssistantModuleV3(
                config,
                layer_types[layers.start : layers.stop],
                sliding,
                full,
                mesh,
            )
        return draft, Gemma4AssistantDraftConfig(config)

    @classmethod
    def weight_entries(
        cls, context: ModelLoadContext, config: Gemma4AssistantDraftConfig
    ) -> list[WeightEntry]:
        """Returns the entry that names the assistant's weights.

        They come from its own checkpoint, named by its weight transform.
        """
        del config
        assert isinstance(context.adapter, WeightTransform)
        return [WeightEntry(CheckpointRole.DRAFT, context.adapter)]
