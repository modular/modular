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
"""Canonical workload-unit accounting shared by tokenizer benchmarks."""

from __future__ import annotations

import json
from typing import Mapping, Sequence, TypedDict


class ToolFunction(TypedDict, total=False):
    """Fields whose bytes the Rust benchmark counts for a tool function."""

    name: str
    arguments: str | Mapping[str, object]


class ToolCall(TypedDict, total=False):
    """Fields whose bytes the Rust benchmark counts for a tool call."""

    id: str
    type: str
    function: ToolFunction


class ChatMessage(TypedDict, total=False):
    """Generated message fields included in benchmark workload bytes."""

    role: str
    content: str
    reasoning_content: str
    tool_call_id: str
    tool_calls: Sequence[ToolCall]


def utf8_length(value: str) -> int:
    """Returns the byte length used by Rust's UTF-8 `String::len()`."""
    return len(value.encode("utf-8"))


def chat_bytes(messages: Sequence[ChatMessage]) -> int:
    """Counts chat input bytes identically to the Rust benchmark producer."""
    total = 0
    for message in messages:
        total += utf8_length(message["role"])
        total += utf8_length(message.get("content") or "")
        total += utf8_length(message.get("reasoning_content") or "")
        total += utf8_length(message.get("tool_call_id") or "")
        for tool_call in message.get("tool_calls") or []:
            function = tool_call.get("function", {})
            arguments = function.get("arguments")
            serialized_arguments = (
                arguments
                if isinstance(arguments, str)
                else json.dumps(
                    arguments or {},
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
            total += utf8_length(tool_call.get("id") or "")
            total += utf8_length(function.get("name") or "")
            total += utf8_length(serialized_arguments)
    return total


def conversation(
    turns: int, nonce: int, vary_all: bool, shape: str
) -> list[ChatMessage]:
    """Builds the deterministic chat workload shared with the Rust producer."""
    messages: list[ChatMessage] = [
        {
            "role": "system",
            "content": (
                "You are a coding agent. Read before you edit, and keep diffs minimal."
            ),
        }
    ]
    for index in range(turns):
        tag = f" (run {nonce})" if vary_all else ""
        messages.append(
            {
                "role": "user",
                "content": (
                    f"Turn {index}: find every call site of `encode_text_only`.{tag}"
                ),
            }
        )
        assistant: ChatMessage = {
            "role": "assistant",
            "content": (
                f"Turn {index}: four sites, three in tests and one on the "
                f"serving path.{tag}"
            ),
        }
        if shape == "reasoning":
            assistant["reasoning_content"] = (
                f"Turn {index}: grep the crate, then judge whether the test "
                f"sites matter.{tag}"
            )
        messages.append(assistant)
    if shape == "toolcalls":
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"call_{nonce}",
                        "type": "function",
                        "function": {
                            "name": "tool_0",
                            "arguments": {
                                "path": "crates/tokenizer-core/src/lib.rs",
                                "pattern": "encode_text_only",
                            },
                        },
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "content": "4 matches across 2 files.",
                "tool_call_id": f"call_{nonce}",
            }
        )
    messages[-1]["content"] = f"{messages[-1].get('content', '')} Request {nonce}."
    return messages
