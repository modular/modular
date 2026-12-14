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
"""Rules that map a speculators DSpark checkpoint onto the ModuleV3 draft.

The module declares each tensor it reads under the checkpoint's own name,
dtype and shape, so the rules only drop the tensors no MAX graph reads.
"""

from __future__ import annotations

from collections.abc import Sequence

from max.pipelines.lib import Ignore, WeightRule
from transformers import PretrainedConfig

__all__ = ["speculators_dspark_weight_rules"]


def speculators_dspark_weight_rules(
    huggingface_config: PretrainedConfig,
) -> Sequence[WeightRule]:
    """Returns the rules that drop the checkpoint's unread tensors.

    Args:
        huggingface_config: The draft checkpoint's config, which no rule
            reads.
    """
    del huggingface_config
    return (
        Ignore(
            r"^t2d$",
            reason="the target-to-draft vocabulary mask, which only training"
            " reads",
        ),
        Ignore(
            r"^confidence_head\.",
            reason="the confidence head, which gates dynamic proposal"
            " lengths that MAX does not use",
        ),
    )
