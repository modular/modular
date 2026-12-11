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
"""Kimi K3/K3.1 ``reasoning_effort`` -> ``thinking_effort`` translation.

The checkpoint's ``encoding_k3.py`` reads ``thinking_effort`` and defaults it to
``max``; it ignores ``reasoning_effort`` outright, so without the translation a
request asking for ``low`` renders at the ``max`` default. These cases pin the
ladder, the off switch and the refusal, over the pure translation (no tokenizer,
no checkpoint, no network).
"""

from __future__ import annotations

from typing import Any

import pytest
from max.pipelines.architectures.kimi_k3_modulev3.tokenizer import (
    KimiK3TextTokenizer,
    resolve_chat_template_options,
)


@pytest.mark.parametrize(
    ("effort", "thinking_effort"),
    [
        ("minimal", "low"),
        ("low", "low"),
        ("medium", "high"),
        ("high", "high"),
        ("xhigh", "max"),
        ("max", "max"),
    ],
)
def test_every_client_effort_lands_on_the_checkpoints_ladder(
    effort: str, thinking_effort: str
) -> None:
    options = {"reasoning_effort": effort, "thinking": True}
    assert resolve_chat_template_options(options) == {
        "reasoning_effort": effort,
        "thinking": True,
        "thinking_effort": thinking_effort,
    }


def test_no_effort_leaves_the_checkpoints_own_default() -> None:
    # The checkpoint defaults ``thinking_effort`` to ``max``; an absent or
    # explicitly null effort must not add a rung the client did not ask for.
    assert resolve_chat_template_options({"thinking": True}) == {
        "thinking": True
    }
    assert resolve_chat_template_options({"reasoning_effort": None}) == {
        "reasoning_effort": None
    }
    # A falsy effort, an empty string included, asks for nothing at all.
    assert resolve_chat_template_options({"reasoning_effort": ""}) == {
        "reasoning_effort": ""
    }


def test_none_is_the_off_switch_not_a_rung() -> None:
    # ``none`` means "do not think", which the checkpoint spells ``thinking``.
    # Rendering it as an effort would leave thinking on.
    resolved = resolve_chat_template_options(
        {"reasoning_effort": "none", "thinking": True}
    )
    assert resolved == {"reasoning_effort": "none", "thinking": False}
    assert "thinking_effort" not in resolved


def test_an_explicit_thinking_effort_wins() -> None:
    # A caller speaking the checkpoint's own dialect must not be translated
    # over, so ``low`` stays ``low`` even where the client ladder would say
    # ``max``.
    options = {"reasoning_effort": "high", "thinking_effort": "low"}
    assert resolve_chat_template_options(options) == options


@pytest.mark.parametrize("effort", ["turbo", "LOW", " low"])
def test_an_unknown_effort_is_refused_by_name(effort: str) -> None:
    with pytest.raises(ValueError, match="reasoning_effort"):
        resolve_chat_template_options({"reasoning_effort": effort})


@pytest.mark.parametrize("effort", [3, True, ["low"]])
def test_a_non_string_effort_is_refused(effort: Any) -> None:
    with pytest.raises(ValueError, match="reasoning_effort"):
        resolve_chat_template_options({"reasoning_effort": effort})


def test_the_translation_reaches_the_delegate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The override hands the base class the translated kwargs, not the raw ones."""
    seen: dict[str, Any] = {}

    def fake_apply_chat_template(
        self: Any,
        messages: Any,
        tools: Any,
        **chat_template_options: Any,
    ) -> str:
        seen.update(chat_template_options)
        return "rendered"

    monkeypatch.setattr(
        "max.pipelines.lib.tokenizer.TextTokenizer.apply_chat_template",
        fake_apply_chat_template,
    )
    tokenizer = object.__new__(KimiK3TextTokenizer)
    assert tokenizer.apply_chat_template([], None, reasoning_effort="low") == (
        "rendered"
    )
    assert seen == {"reasoning_effort": "low", "thinking_effort": "low"}
