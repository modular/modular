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
"""Registers the DeepSeek-V4.1 DFly2 drafter."""

from .arch import (
    DeepseekV41DFlyDraft,
    DeepseekV41DFlyDraftArchConfig,
    configure_dfly_draft,
    deepseekV41_dfly_draft_arch,
    routed_experts,
)

__all__ = [
    "DeepseekV41DFlyDraft",
    "DeepseekV41DFlyDraftArchConfig",
    "configure_dfly_draft",
    "deepseekV41_dfly_draft_arch",
    "routed_experts",
]
