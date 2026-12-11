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
"""The ModuleV3 DFlash draft's arch config and its draft role.

The draft runs only beside a target, inside the fused spec-decode graph, so
it has no pipeline model: its arch config sizes its KV leaf, and its
registration finalizes the config the framework builds the module from.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from max.dtype import DType
from max.graph import DeviceRef
from max.graph.weights import WeightData
from max.nn.kv_cache import KVCacheParams
from max.pipelines.lib import KVCacheConfig, MAXModelConfig, PipelineConfig
from max.pipelines.lib.interfaces.arch_config import (
    ArchConfigWithBoundedMaxSeqLen,
)
from max.pipelines.lib.interfaces.pipeline_model import ModelLoadContext
from max.pipelines.lib.registration_draft import DraftRegistration
from max.pipelines.modeling.config_enums import supported_encoding_dtype
from transformers import AutoConfig
from typing_extensions import Self

from .draft import DFlashLlama3Draft, DFlashLlama3DraftConfig, draft_head_dim

__all__ = [
    "DFlashLlama3DraftArchConfig",
    "configure_dflash_draft",
    "dflash_draft_registration",
]


@dataclass
class DFlashLlama3DraftArchConfig(ArchConfigWithBoundedMaxSeqLen):
    """The draft architecture's config: its sequence bound and KV leaf."""

    max_seq_len: int

    @classmethod
    def initialize(
        cls,
        pipeline_config: PipelineConfig,
        model_config: MAXModelConfig | None = None,
        *,
        max_seq_len: int,
    ) -> Self:
        """Records the sequence length the pipeline resolved."""
        del pipeline_config, model_config
        return cls(max_seq_len=max_seq_len)

    @classmethod
    def construct_kv_params(
        cls,
        huggingface_config: AutoConfig,
        pipeline_config: PipelineConfig,
        devices: list[DeviceRef],
        kv_cache_config: KVCacheConfig,
        cache_dtype: DType,
    ) -> KVCacheParams:
        """Returns the draft's KV leaf, from its own geometry.

        It takes the target's cache dtype.
        """
        speculative = pipeline_config.speculative
        return kv_cache_config.to_params(
            dtype=cache_dtype,
            n_kv_heads=huggingface_config.num_key_value_heads,
            head_dim=draft_head_dim(huggingface_config),
            num_layers=huggingface_config.num_hidden_layers,
            devices=devices,
            data_parallel_degree=pipeline_config.model.data_parallel_degree,
            speculative_method=(
                speculative.speculative_method if speculative else None
            ),
            num_draft_tokens=(
                (speculative.num_speculative_tokens or 0) if speculative else 0
            ),
        )


def configure_dflash_draft(
    context: ModelLoadContext, state_dict: Mapping[str, WeightData]
) -> DFlashLlama3DraftConfig:
    """Returns the draft's config, read off its own checkpoint.

    The draft computes in its checkpoint's precision.

    Raises:
        ValueError: If the draft would span more than one device, or its
            target ties its head to its embedding, which leaves no head
            module to share.
    """
    del state_dict
    draft_model = context.pipeline_config.draft_model
    assert draft_model is not None and draft_model.max_length is not None
    kv_params = context.kv_params
    assert isinstance(kv_params, KVCacheParams)
    if len(kv_params.devices) != 1:
        raise ValueError(
            "The ModuleV3 DFlash draft runs on one device; its target spans"
            f" {len(kv_params.devices)}."
        )
    target = context.huggingface_config.get_text_config()
    if getattr(target, "tie_word_embeddings", False):
        raise ValueError(
            "The ModuleV3 DFlash draft scores through its target's lm_head,"
            " which a target with tied word embeddings does not have."
        )
    return DFlashLlama3DraftConfig.from_huggingface_config(
        draft_model.huggingface_config,
        kv_params=kv_params,
        max_seq_len=draft_model.max_length,
        dtype=supported_encoding_dtype(
            draft_model.quantization_encoding or "bfloat16"
        ),
    )


dflash_draft_registration = DraftRegistration[
    DFlashLlama3Draft, DFlashLlama3DraftConfig
](
    method="dflash",
    configure=configure_dflash_draft,
    shared_modules=("embed_tokens", "lm_head"),
)
