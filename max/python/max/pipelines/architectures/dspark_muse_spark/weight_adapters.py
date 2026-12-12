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
"""Rules that map the Muse Spark DSpark draft checkpoint onto its module."""

from __future__ import annotations

from collections.abc import Sequence

from max.pipelines.lib import Ignore, WeightRenaming, WeightRule
from transformers import PretrainedConfig

__all__ = ["muse_spark_dspark_weight_rules"]


def muse_spark_dspark_weight_rules(
    huggingface_config: PretrainedConfig,
) -> Sequence[WeightRule]:
    """Returns the rules that map the drafter's checkpoint onto its module.

    Args:
        huggingface_config: The drafter's config, which no rule reads.
    """
    del huggingface_config
    return (
        WeightRenaming(r"\.self_attn\.o_gate_proj\.", ".self_attn.gate_proj."),
        # A full-vocabulary drafter's identity map; a pruned-vocabulary
        # drafter is refused when its config parses.
        Ignore(r"^d2t$", "a full-vocabulary drafter maps every id to itself"),
    )
