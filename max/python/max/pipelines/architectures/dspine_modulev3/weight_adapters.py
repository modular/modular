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
"""Keep checkpoint validation tensors out of the module's weight registry."""

from __future__ import annotations

from max.pipelines.lib.weight_transform import Ignore, WeightRule

__all__ = ["DSPINE_WEIGHT_RULES"]

DSPINE_WEIGHT_RULES: tuple[WeightRule, ...] = (
    Ignore(
        r"^draft_block_causal_version$",
        reason="checked by configure_dspine_draft, not loaded",
    ),
    Ignore(
        r"^last_write_refine_version$",
        reason="checked by configure_dspine_draft, not loaded",
    ),
    Ignore(
        r"^selected_prefix_bridge\.independent_write_version$",
        reason="checked by configure_dspine_draft, not loaded",
    ),
    Ignore(
        r"^selected_prefix_bridge\.terminal_disabled_version$",
        reason="checked by configure_dspine_draft, not loaded",
    ),
    Ignore(
        r"^selected_prefix_bridge\.out\.weight$",
        reason="the terminal projection is disabled; checked to be zero"
        " by configure_dspine_draft",
    ),
)
