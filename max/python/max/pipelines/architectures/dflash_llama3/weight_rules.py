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
"""Rules that map a DFlash draft checkpoint onto the ModuleV3 draft.

The module declares each tensor under the checkpoint's own name, dtype and
shape, so no rule renames or drops one. The graph casts a weight whose
dtype differs from the draft's precision.
"""

from __future__ import annotations

from collections.abc import Sequence

from max.pipelines.lib import WeightRule
from transformers import PretrainedConfig

__all__ = ["dflash_llama3_weight_rules"]


def dflash_llama3_weight_rules(
    huggingface_config: PretrainedConfig,
) -> Sequence[WeightRule]:
    """Returns no rules: the draft takes the checkpoint's names as stored.

    Args:
        huggingface_config: The draft checkpoint's config, which no rule
            reads.
    """
    del huggingface_config
    return ()
