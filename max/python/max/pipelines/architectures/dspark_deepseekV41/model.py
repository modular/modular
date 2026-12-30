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
"""The ModuleV3 DSpark stages' registration, which builds their module."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields

from max.dtype import DType
from max.graph import DeviceRef
from max.graph.weights import WeightData, Weights
from max.nn.kv_cache import KVCacheParamInterface
from max.pipelines.lib import KVCacheConfig, MAXModelConfig, PipelineConfig
from max.pipelines.lib.interfaces.arch_config import (
    ArchConfigWithBoundedMaxSeqLen,
)
from max.pipelines.lib.interfaces.pipeline_model import ModelLoadContext
from max.pipelines.lib.registration_draft import DraftRegistration
from max.pipelines.lib.weight_transform import WeightTransform
from max.tensor import default_dtype, defaults
from transformers import PreTrainedConfig
from typing_extensions import Self

from ..deepseekV41.dspark_drafter import DSparkDrafter
from ..deepseekV41.layers.rope import RopeParams
from ..deepseekV41.model_config import (
    DeepseekV41Config,
    num_dspark_stages,
)
from ..deepseekV41.weight_adapters import (
    DSPARK_MODULE_PREFIX,
    convert_dspark_state_dict,
)

__all__ = [
    "DSparkDeepseekV41Draft",
    "DSparkDeepseekV41DraftArchConfigBase",
    "DSparkDeepseekV41DraftConfig",
    "configure_dspark_draft",
    "convert_dspark_safetensor_state_dict",
    "dspark_draft_registration",
]


@dataclass
class DSparkDeepseekV41DraftArchConfigBase(ArchConfigWithBoundedMaxSeqLen):
    """The draft architecture's config: its sequence bound, and no KV leaf.

    The stages' windows are layers of the trunk's window leaf, which the
    trunk's own KV params already size.
    """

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
        huggingface_config: PreTrainedConfig,
        pipeline_config: PipelineConfig,
        devices: list[DeviceRef],
        kv_cache_config: KVCacheConfig,
        cache_dtype: DType,
    ) -> None:
        """Returns ``None``: the stages read and write the trunk's leaves."""
        del huggingface_config, pipeline_config, devices
        del kv_cache_config, cache_dtype


@dataclass(kw_only=True)
class DSparkDeepseekV41DraftConfig(DeepseekV41Config):
    """The trunk's config, with the RoPE the stages read off its checkpoint."""

    rope: RopeParams | None = None
    confidence_head: bool = False


class DSparkDeepseekV41Draft(DSparkDrafter):
    """The DSpark stages, constructed on the mesh the framework sets.

    Under data-parallel attention every one-device replica holds the whole
    stage stack and drafts its own rows. The stages embed and project
    through the trunk's embedding and head, which their proposer reads.
    """

    def __init__(self, config: DSparkDeepseekV41DraftConfig) -> None:
        assert config.rope is not None
        with default_dtype(DType.bfloat16):
            super().__init__(
                config,
                defaults()[1],
                rope=config.rope,
                load_confidence_head=config.confidence_head,
                data_parallel_degree=config.data_parallel_degree,
            )


def configure_dspark_draft(
    context: ModelLoadContext, state_dict: Mapping[str, WeightData]
) -> DSparkDeepseekV41DraftConfig:
    """Finalizes the stages' config from the trunk's checkpoint.

    The stages read and write the trunk's KV leaves, which ``context``
    carries.

    Raises:
        ValueError: If the checkpoint names no token to fill the block with.
    """
    del state_dict
    pipeline_config = context.pipeline_config
    trunk = DeepseekV41Config.initialize(
        pipeline_config, max_seq_len=context.max_seq_len
    )
    if trunk.dspark_noise_token_id is None:
        raise ValueError(
            "DeepSeek-V4.1 DSpark needs dspark_noise_token_id to fill the"
            " draft block."
        )
    if context.kv_params is not None:
        assert isinstance(context.kv_params, KVCacheParamInterface)
        trunk.kv_params = context.kv_params
    # The trunk's mesh rule, so the stages place their rows on the axis the
    # trunk's split shards.
    trunk.data_parallel_degree = pipeline_config.model.data_parallel_degree
    trunk.raw_checkpoint_weights = isinstance(context.adapter, WeightTransform)
    speculative = pipeline_config.speculative
    return DSparkDeepseekV41DraftConfig(
        **{f.name: getattr(trunk, f.name) for f in fields(trunk)},
        rope=RopeParams.from_text_config(
            DeepseekV41Config.get_text_config(
                pipeline_config.model.huggingface_config
            )
        ),
        confidence_head=(
            speculative is not None and speculative.draft_score_source == "head"
        ),
    )


def convert_dspark_safetensor_state_dict(
    state_dict: dict[str, Weights],
    huggingface_config: PreTrainedConfig,
    pipeline_config: PipelineConfig,
    **unused_kwargs: object,
) -> dict[str, WeightData]:
    """Returns the checkpoint's ``mtp.*`` weights, named as the stages name them.

    The trunk's weights load through the trunk's own adapter. Only the
    ``head`` score source loads the confidence head; every other build drops it.
    """
    speculative = pipeline_config.speculative
    prefix = f"{DSPARK_MODULE_PREFIX}."
    return {
        name.removeprefix(prefix): value
        for name, value in convert_dspark_state_dict(
            state_dict,
            num_stages=num_dspark_stages(
                DeepseekV41Config.get_text_config(huggingface_config)
            ),
            load_confidence_head=(
                speculative is not None
                and speculative.draft_score_source == "head"
            ),
        ).items()
    }


dspark_draft_registration = DraftRegistration[
    DSparkDeepseekV41Draft, DSparkDeepseekV41DraftConfig
](method="dspark", configure=configure_dspark_draft)
