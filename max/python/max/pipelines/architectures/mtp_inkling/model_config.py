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
"""Configuration for Inkling's MTP depths."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

from max.dtype import DType
from max.graph import DeviceRef
from max.graph.weights import WeightData
from max.nn.kv_cache import MHAKVCacheParams, MultiKVCacheParams
from max.pipelines.lib import KVCacheConfig, PipelineConfig
from max.pipelines.lib.interfaces.pipeline_model import (
    ModelLoadContext,
)
from max.pipelines.speculative.config import SpeculativeConfig
from transformers import PreTrainedConfig

from ..inkling.arch_config import (
    GLOBAL_ATTENTION,
    LOCAL_ATTENTION,
    InklingArchConfig,
    InklingMTPConfig,
    parse_inkling_mtp_config,
)

__all__ = [
    "MTPInklingDraftArchConfig",
    "inkling_mtp_draft_width",
]


def _mtp_config(huggingface_config: PreTrainedConfig) -> InklingMTPConfig:
    mtp = parse_inkling_mtp_config(huggingface_config)
    if mtp is None:
        raise ValueError(
            "Inkling MTP requires checkpoint"
            " mtp_config.num_nextn_predict_layers > 0"
        )
    return mtp


def inkling_mtp_draft_width(
    speculative: SpeculativeConfig,
    target_huggingface_config: PreTrainedConfig,
    draft_huggingface_config: PreTrainedConfig | None,
) -> int:
    """Returns how many depths the draft builds.

    The count is the requested width, capped at the depths the checkpoint ships.
    """
    del draft_huggingface_config
    return _mtp_config(target_huggingface_config).num_depths_for(speculative)


@dataclass(kw_only=True)
class MTPInklingDraftArchConfig(InklingArchConfig):
    """The depths' config: their target's, with a KV leaf per flavor.

    Each attention flavor the depths use gets its own leaf.
    """

    num_draft_depths: int = 0

    @property
    def hidden_size(self) -> int:
        """Returns the width of the hidden states the depths chain."""
        return self.text_config.hidden_size

    @staticmethod
    def construct_kv_params(
        huggingface_config: PreTrainedConfig,
        pipeline_config: PipelineConfig,
        devices: list[DeviceRef],
        kv_cache_config: KVCacheConfig,
        cache_dtype: DType,
    ) -> MultiKVCacheParams:
        """Returns the target's attention leaves.

        Each leaf is sized for the depths of its flavor; one depth writes one
        layer.
        """
        target = InklingArchConfig.construct_kv_params(
            huggingface_config,
            pipeline_config,
            devices,
            kv_cache_config,
            cache_dtype,
        )
        speculative = pipeline_config.speculative
        assert speculative is not None
        mtp = _mtp_config(huggingface_config)
        local = mtp.local_flags(mtp.num_depths_for(speculative))
        counts = {
            GLOBAL_ATTENTION: local.count(False),
            LOCAL_ATTENTION: local.count(True),
        }
        return MultiKVCacheParams.from_params(
            {
                key: replace(
                    target.child(key, MHAKVCacheParams), num_layers=count
                )
                for key, count in counts.items()
                if count
            }
        )


def configure_mtp_draft(
    context: ModelLoadContext, state_dict: Mapping[str, WeightData]
) -> MTPInklingDraftArchConfig:
    """Finalizes the checkpoint's depths and their planned cache leaves."""
    del state_dict
    assert isinstance(context.kv_params, MultiKVCacheParams)
    speculative = context.pipeline_config.speculative
    assert speculative is not None
    config = MTPInklingDraftArchConfig.initialize(
        context.pipeline_config, max_seq_len=context.max_seq_len
    )
    config.mtp = _mtp_config(context.huggingface_config)
    config.num_draft_depths = config.mtp.num_depths_for(speculative)
    config.kv_params = context.kv_params
    return config
