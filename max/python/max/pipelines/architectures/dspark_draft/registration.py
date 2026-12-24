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
"""The ModuleV3 DSpark draft's role: the config its module is built from."""

from __future__ import annotations

from collections.abc import Mapping

from max.graph.weights import WeightData
from max.nn.kv_cache import KVCacheParams
from max.pipelines.lib.interfaces.pipeline_model import ModelLoadContext
from max.pipelines.lib.registration_draft import DraftRegistration

from ..speculators_common.draft_config import DSparkSpeculatorsDraftConfig
from ..speculators_common.weight_adapters import (
    validate_draft_checkpoint_weights,
)
from .draft import DSparkDrafter, DSparkDrafterConfig

__all__ = ["configure_dspark_draft", "dspark_draft_registration"]


def configure_dspark_draft(
    context: ModelLoadContext, state_dict: Mapping[str, WeightData]
) -> DSparkDrafterConfig:
    """Returns the draft's config, after checking its checkpoint against it.

    Raises:
        ValueError: If the draft would span more than one device, its
            layers attend without a window, or its tensors disagree with
            its config.
    """
    draft_model = context.pipeline_config.draft_model
    assert draft_model is not None
    checkpoint = DSparkSpeculatorsDraftConfig.from_huggingface_config(
        draft_model.huggingface_config
    )
    validate_draft_checkpoint_weights(dict(state_dict), checkpoint)
    kv_params = context.kv_params
    assert isinstance(kv_params, KVCacheParams)
    if len(kv_params.devices) != 1:
        raise ValueError(
            "The ModuleV3 DSpark draft runs on one device; its target spans"
            f" {len(kv_params.devices)}."
        )
    if checkpoint.sliding_window <= 0:
        raise ValueError(
            "The ModuleV3 DSpark draft runs sliding-window attention, got"
            f" sliding_window={checkpoint.sliding_window}."
        )
    return DSparkDrafterConfig(checkpoint, kv_params)


dspark_draft_registration = DraftRegistration[
    DSparkDrafter, DSparkDrafterConfig
](method="dspark", configure=configure_dspark_draft)
