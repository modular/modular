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
"""Map Ripple checkpoint tensors onto the ModuleV3 module tree."""

from max.pipelines.lib.weight_transform import WeightRenaming

RICURSIVE_WEIGHT_RULES = (
    WeightRenaming(r"^model\.", "language_model."),
    WeightRenaming(r"^lm_head\.", "language_model.lm_head."),
)
