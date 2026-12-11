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
"""Maps Ergo checkpoints onto the ModuleV3 module's parameters."""

from __future__ import annotations

from collections.abc import Sequence

from max.dtype import DType
from max.pipelines.lib import Bitcast, WeightRenaming, WeightRule
from transformers import PretrainedConfig


def ergo_weight_rules(
    huggingface_config: PretrainedConfig,
) -> Sequence[WeightRule]:
    """Returns the rules that map an Ergo checkpoint onto the decoder.

    The module keeps the checkpoint's names, except that the routed and
    shared experts' output norms name their scale ``weight``.

    Args:
        huggingface_config: The checkpoint's config.
    """
    del huggingface_config
    return (
        WeightRenaming(r"output_norm\.scale$", "output_norm.weight"),
        Bitcast(r"_proj_scale$", src=DType.uint8, dst=DType.float8_e8m0fnu),
    )
