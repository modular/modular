# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Checks V4.1 chat and text goldens through both Python chat entry points."""

from __future__ import annotations

import json
import os
import struct
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
from max.serve.fast_tokenizer import (
    DeepSeekV41ChatEncoder,
    DeepSeekV41Encoder,
    Tokenizer,
)

Case = Mapping[str, Any]
GOLDENS = json.loads(Path(os.environ["V41_GOLDENS"]).read_text())


@pytest.mark.parametrize("generic", [False, True])
@pytest.mark.parametrize("case", GOLDENS["cases"], ids=lambda c: c["name"])
def test_reference_goldens(case: Case, generic: bool) -> None:
    if case["kind"] == "text":
        data = DeepSeekV41Encoder().encode(case["text"])
        assert (
            list(struct.unpack(f"<{len(data) // 4}I", data)) == case["ref_ids"]
        )
        return
    encoder = (
        Tokenizer("nvidia/DeepSeek-V4.1-Flash-NVFP4")
        if generic
        else DeepSeekV41ChatEncoder()
    )
    encode = encoder.encode_chat if generic else encoder.encode_messages
    arguments = (
        case["messages"],
        case["tools"],
        case["add_generation_prompt"],
        case["kwargs"],
    )
    if "ref_error" in case:
        with pytest.raises(ValueError):
            encode(*arguments)
    else:
        assert encode(*arguments) == case["ref_ids"]


def test_digest_vocabulary_and_special_flags() -> None:
    encoder = DeepSeekV41Encoder()
    assert (
        encoder.tokenizer_json_sha256()
        == GOLDENS["reference"]["tokenizer_json_sha256"]
    )
    assert len(encoder.vocab()) == 129280
    assert encoder.vocab()[128821] == b"<think>"
    assert 128821 not in encoder.special_ids()
    assert 128846 in encoder.special_ids()


TOOL = {"type": "function", "function": {"name": "f", "parameters": {}}}


def _chat(generic: bool) -> Callable[..., list[int]]:
    encoder = (
        Tokenizer("nvidia/DeepSeek-V4.1-Flash-NVFP4")
        if generic
        else DeepSeekV41ChatEncoder()
    )
    return encoder.encode_chat if generic else encoder.encode_messages


@pytest.mark.parametrize("generic", [False, True])
def test_empty_tool_content_matches_empty_string_not_null(
    generic: bool,
) -> None:
    encode = _chat(generic)
    empty_list = [{"role": "tool", "content": [], "tool_call_id": "c1"}]
    empty_string = [{"role": "tool", "content": "", "tool_call_id": "c1"}]
    explicit_null = [{"role": "tool", "content": None, "tool_call_id": "c1"}]
    ids = encode(empty_list, None, True, None)
    assert ids == encode(empty_string, None, True, None)
    assert ids != encode(explicit_null, None, True, None)


@pytest.mark.parametrize("generic", [False, True])
def test_a_model_dump_with_null_tool_call_id_tokenizes(
    generic: bool,
) -> None:
    """A pydantic ``model_dump()`` without ``exclude_none`` writes nulls.

    ``tool_call_id: None`` must read as absent, the way the generic raw
    reader treats it; the absent-vs-null distinction stays for ``content``.
    """
    encode = _chat(generic)
    dumped: list[dict[str, Any]] = [
        {"role": "user", "content": "Hi", "tool_call_id": None},
        {
            "role": "assistant",
            "content": "ok",
            "reasoning_content": None,
            "tool_call_id": None,
            "tool_calls": None,
        },
        {"role": "tool", "content": "18C", "tool_call_id": "c1"},
    ]
    ids = encode(dumped, None, True, None)
    clean = [{k: v for k, v in m.items() if v is not None} for m in dumped]
    assert ids == encode(clean, None, True, None)


@pytest.mark.parametrize("generic", [False, True])
def test_empty_conversation_with_tools_effort_matches_explicit_system(
    generic: bool,
) -> None:
    encode = _chat(generic)
    kwargs = {"reasoning_effort": 50}
    assert encode([], [TOOL], True, kwargs) == encode(
        [{"role": "system", "content": "", "tools": [TOOL]}], None, True, kwargs
    )


@pytest.mark.parametrize("generic", [False, True])
def test_empty_conversation_with_tools_refuses_invalid_effort(
    generic: bool,
) -> None:
    encode = _chat(generic)
    for kwargs in (
        {"reasoning_effort": "brutal"},
        {"reasoning_effort": "None"},
        {"reasoning_effort": " none "},
    ):
        with pytest.raises(ValueError):
            encode([], [TOOL], True, kwargs)
    with pytest.raises(ValueError):
        encode(
            [],
            None,
            True,
            {
                "reasoning_effort": "brutal",
                "response_format": {"type": "object"},
            },
        )
