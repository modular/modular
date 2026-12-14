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
"""The config of the DFly drafter a Hy4-flash checkpoint ships."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from max.dtype import DType
from max.graph import DeviceRef
from max.graph.weights import WeightData
from max.nn.kv_cache import KVCacheParams, MultiKVCacheParams
from max.pipelines.lib import KVCacheConfig, MAXModelConfig, PipelineConfig
from max.pipelines.lib.interfaces.arch_config import (
    ArchConfigWithBoundedMaxSeqLen,
)
from max.pipelines.lib.interfaces.pipeline_model import ModelLoadContext
from max.pipelines.speculative import SpeculativeConfig
from max.support.math import ceildiv
from transformers import AutoConfig

from ..hy_v4_flash.model_config import DSA

__all__ = [
    "DFlyHYV4FlashDraftArchConfig",
    "HYV4FlashDFlyConfig",
    "configure_dfly_draft",
    "dfly_draft_width",
]

DSA_LATENT = "dsa_latent"
"""The target's KV leaf the drafter reads and writes."""

_SELECTION_ALIGN = 128


@dataclass(frozen=True, kw_only=True)
class HYV4FlashDFlyConfig:
    """The drafter's widths and the target state it reads."""

    hidden_size: int
    rms_norm_eps: float
    num_layers: int
    intermediate_size: int
    correction_intermediate_size: int
    num_attention_heads: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    kv_params: KVCacheParams
    """The target's ``dsa_latent`` leaf."""
    kv_slots: tuple[int, ...]
    """Each draft layer's target layer, as its slot in that leaf."""
    target_index_layers: tuple[int, ...]
    """The target layer whose selection each draft layer reads."""
    index_topk: int
    """The width of a target layer's selection."""
    mask_token_id: int
    block_size: int
    """The committed token and the slots drafted after it."""

    @property
    def qk_head_dim(self) -> int:
        """The query and key width per head."""
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def cache_head_dim(self) -> int:
        """The width of a cached latent row."""
        return self.kv_lora_rank + self.qk_rope_head_dim

    @property
    def selection_width(self) -> int:
        """The width of a block row's key list.

        It holds a target selection and the block, rounded up as the sparse
        kernels tile it.
        """
        width = self.index_topk + self.block_size
        return ceildiv(width, _SELECTION_ALIGN) * _SELECTION_ALIGN

    @classmethod
    def from_checkpoint(
        cls,
        huggingface_config: Any,
        state_dict: Mapping[str, WeightData],
        kv_params: KVCacheParams,
    ) -> HYV4FlashDFlyConfig:
        """Reads the drafter off the checkpoint's config and its weights.

        The drafter's attention has the target's DSA widths. The checkpoint
        states no MLP widths, so they come from the weights.

        Args:
            huggingface_config: The checkpoint's config.
            state_dict: The drafter's weights, as its module names them.
            kv_params: The target's ``dsa_latent`` leaf.

        Raises:
            ValueError: If a target layer the drafter reads is not a DSA
                layer, the drafter reads one target layer twice, or the
                checkpoint drafts no block.
        """
        text = huggingface_config.text_config
        num_layers = int(huggingface_config.dfly_num_hidden_layers)
        kv_layers = tuple(huggingface_config.dfly_target_kv_layers)
        index_layers = tuple(huggingface_config.dfly_target_index_layer)
        for layers in (kv_layers, index_layers):
            if len(layers) != num_layers:
                raise ValueError(
                    f"DFly names {len(layers)} target layers for"
                    f" {num_layers} draft layers"
                )
        layer_types = list(text.layer_types)
        if any(layer_types[i] != DSA for i in kv_layers + index_layers):
            raise ValueError(
                "DFly reads only DSA target layers, got"
                f" {kv_layers} and {index_layers}"
            )
        if len(set(kv_layers)) != num_layers:
            raise ValueError(f"DFly reads a target layer twice: {kv_layers}")
        spec = getattr(huggingface_config, "speculative_config", None) or {}
        drafts = spec.get("num_speculative_tokens")
        if not isinstance(drafts, int) or drafts < 1:
            raise ValueError(
                "DFly needs speculative_config.num_speculative_tokens, the"
                f" block it was trained to draft, got {drafts!r}"
            )
        return cls(
            hidden_size=text.hidden_size,
            rms_norm_eps=text.rms_norm_eps,
            num_layers=num_layers,
            intermediate_size=int(
                state_dict["layers.0.mlp.gate_proj.weight"].shape[0]
            ),
            correction_intermediate_size=int(
                state_dict["hidden_correction.gate_proj.weight"].shape[0]
            ),
            num_attention_heads=text.num_attention_heads,
            q_lora_rank=text.q_lora_rank,
            kv_lora_rank=text.kv_lora_rank,
            qk_nope_head_dim=text.qk_nope_head_dim,
            qk_rope_head_dim=text.qk_rope_head_dim,
            v_head_dim=text.v_head_dim,
            kv_params=kv_params,
            # A layer's slot in the leaf counts the DSA layers before it.
            kv_slots=tuple(layer_types[:i].count(DSA) for i in kv_layers),
            target_index_layers=index_layers,
            index_topk=text.index_topk,
            mask_token_id=int(huggingface_config.dfly_mask_token_id),
            block_size=drafts + 1,
        )


def configure_dfly_draft(
    context: ModelLoadContext, state_dict: Mapping[str, WeightData]
) -> HYV4FlashDFlyConfig:
    """Finalizes the drafter's config against the adapted checkpoint.

    The drafter has no cache of its own: ``context`` carries the target's
    leaves, and the drafter runs over its ``dsa_latent`` one. The block runs
    at the served width, the committed token and the drafts a step verifies,
    because the target's leaves reserve only those positions past the
    committed length.
    """
    target = context.kv_params
    assert isinstance(target, MultiKVCacheParams)
    leaf = target.children[DSA_LATENT]
    assert isinstance(leaf, KVCacheParams)
    speculative = context.pipeline_config.speculative
    assert speculative is not None
    config = HYV4FlashDFlyConfig.from_checkpoint(
        context.pipeline_config.model.huggingface_config, state_dict, leaf
    )
    return replace(config, block_size=speculative.draft_width + 1)


def dfly_draft_width(
    speculative: SpeculativeConfig,
    target_huggingface_config: Any,
    draft_huggingface_config: Any,
) -> int:
    """Returns how many drafts a step runs and verifies.

    The checkpoint trains a block of the committed token and
    ``speculative_config.num_speculative_tokens`` drafts. A step may run
    fewer of them, and the block then runs at that width.

    Raises:
        ValueError: If more drafts are requested than the block holds.
    """
    del draft_huggingface_config
    spec = getattr(target_huggingface_config, "speculative_config", None) or {}
    trained = int(spec.get("num_speculative_tokens", 0))
    requested = speculative.num_speculative_tokens
    if requested is None:
        return trained
    if not 1 <= requested <= trained:
        raise ValueError(
            f"The DFly block holds {trained} drafts; got"
            f" num_speculative_tokens={requested}"
        )
    return requested


@dataclass
class DFlyHYV4FlashDraftArchConfig(ArchConfigWithBoundedMaxSeqLen):
    """The draft architecture's config: its sequence bound, and no KV leaf.

    The drafter writes its block into the target's ``dsa_latent`` leaf, at
    the positions the next verify overwrites.
    """

    max_seq_len: int

    @classmethod
    def initialize(
        cls,
        pipeline_config: PipelineConfig,
        model_config: MAXModelConfig | None = None,
        *,
        max_seq_len: int,
    ) -> DFlyHYV4FlashDraftArchConfig:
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
    ) -> None:
        """Returns ``None``: the drafter reads and writes the target's leaf."""
        del huggingface_config, pipeline_config, devices
        del kv_cache_config, cache_dtype
