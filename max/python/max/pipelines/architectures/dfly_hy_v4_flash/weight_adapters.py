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
"""Names the DFly drafter's weights as its module does."""

from __future__ import annotations

from collections.abc import Sequence

from max.pipelines.lib import Ignore, WeightRenaming, WeightRule
from transformers import PretrainedConfig


def dfly_weight_rules(
    huggingface_config: PretrainedConfig,
) -> Sequence[WeightRule]:
    """Returns the rules that map ``model.dfly_layers.*`` onto the drafter.

    The drafter ships in the target's checkpoint and reads the target's
    embedding and head.

    Args:
        huggingface_config: The checkpoint's config.
    """
    del huggingface_config
    return (
        Ignore(
            r"^(?:model\.(?:layers|embed_tokens|norm|hc_head)|lm_head|vit)\.",
            reason="the target's weights, which the target's rules name",
        ),
        Ignore(
            r"^model\.dfly_layers\.confidence_head\.",
            reason="the head of adaptive verification, which no step runs",
        ),
        WeightRenaming(r"^model\.dfly_layers\.final_norm\.", "norm."),
        WeightRenaming(r"^model\.dfly_layers\.(\d+)\.", r"layers.\1."),
        WeightRenaming(r"^model\.dfly_layers\.", ""),
    )
