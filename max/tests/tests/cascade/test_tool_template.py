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
"""The tool-call policy resolves each tool's ``strict`` for the template."""

from __future__ import annotations

from max.experimental.cascade.interfaces.gen_ai import GenAITool
from max.experimental.cascade.workers.max_tokenizer import template_tools
from max.pipelines.sampling import ToolCallPolicy

_TOOL = GenAITool(
    name="get_weather",
    description="Weather for a city",
    parameters={"type": "object"},
)


def _strict(policy: ToolCallPolicy | None, requested: bool | None) -> bool:
    tool = _TOOL.model_copy(update={"strict": requested})
    (rendered,) = template_tools([tool], policy)
    return bool(rendered["function"]["strict"])


def test_default_policy_resolves_unset_strict_to_false() -> None:
    assert (
        _strict(ToolCallPolicy.DEFAULT_STRICT_FALSE_AND_BEST_EFFORT, None)
        is False
    )


def test_force_strict_true_wins_over_the_request() -> None:
    policy = ToolCallPolicy.FORCE_STRICT_TRUE_AND_BEST_EFFORT
    assert _strict(policy, None) is True
    assert _strict(policy, False) is True


def test_force_strict_false_wins_over_the_request() -> None:
    assert _strict(ToolCallPolicy.FORCE_STRICT_FALSE, True) is False


def test_default_policy_honors_the_request() -> None:
    policy = ToolCallPolicy.DEFAULT_STRICT_FALSE_AND_BEST_EFFORT
    assert _strict(policy, True) is True
    assert _strict(policy, False) is False
