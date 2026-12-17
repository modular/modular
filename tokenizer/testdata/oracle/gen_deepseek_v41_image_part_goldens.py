#!/usr/bin/env python3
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
"""Generates V4.1 image-part goldens: OpenAI chat messages and the token ids
MAX Serve's DeepSeek-V4.1 tokenizer gives them.

The messages are the wire shape a router reads: string content, or parts of
`text` and `image_url`. The ids follow `deepseekV41/tokenizer.py` step by step:
`_flatten_message` turns each message into encoder blocks,
`_encode_conversation` puts a request's `tools` on the leading system
message, `encoding_dsv41.py` renders the prompt and records where each image
block sits, and `_encode_chat_prompt` encodes the text between slots with
`encode_literal_text` and puts the image token at each slot. The reference `encoding.py` must render
the same prompt wherever it accepts the input; it refuses caller text that
holds the image placeholder, and those cases are marked `deviation`.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import TypedDict

import tokenizers
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

REPO = "nvidia/DeepSeek-V4.1-Flash-NVFP4"
REVISION = "3431dde3247c13b5957f682b1e3c6fcae2566079"
TOKENIZER_SHA = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
OUT = Path(__file__).resolve().parents[2] / "crates/tokenizer-models/testdata"
MAX_V41 = (
    Path(__file__).resolve().parents[3]
    / "max/python/max/pipelines/architectures/deepseekV41"
)
MAX_ENCODING = MAX_V41 / "encoding_dsv41.py"
MAX_TOKENIZER = MAX_V41 / "tokenizer.py"
# `_IMAGE_BLOCK` in deepseekV41/tokenizer.py.
IMAGE_BLOCK = {"type": "image", "data": "request.images"}
LITERAL = "<｜deepseek_image｜>"


class Part(TypedDict, total=False):
    """One content part of a wire message: `text`, or `image_url`."""

    type: str
    text: str
    image_url: dict[str, str]


class Message(TypedDict, total=False):
    """One OpenAI chat message as a router reads it."""

    role: str
    content: str | list[Part]
    reasoning_content: str


def load(path: Path, name: str) -> ModuleType:
    """Imports the module at `path` under `name`."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def flatten(message: Message) -> dict[str, object]:
    """Returns the encoder blocks that `_flatten_message` makes of `message`,
    for the roles, parts and fields these cases use."""
    content: object = message["content"]
    if isinstance(content, list):
        blocks = [
            {"type": "text", "text": part["text"]}
            if part["type"] == "text"
            else dict(IMAGE_BLOCK)
            for part in content
        ]
        content = (
            blocks
            if any(block["type"] == "image" for block in blocks)
            else "\n\n".join(block["text"] for block in blocks)
        )
    return {**message, "content": content}


def encode_literal_text(text: str, tok: Tokenizer) -> list[int]:
    """Encodes `text` as `encode_literal_text` in deepseekV41/tokenizer.py does."""
    *placeholder_ends, rest = text.split(LITERAL)
    ids: list[int] = []
    for piece in placeholder_ends:
        ids += tok.encode(piece + LITERAL[:-1], add_special_tokens=False).ids
        ids += tok.encode(LITERAL[-1], add_special_tokens=False).ids
    return ids + tok.encode(rest, add_special_tokens=False).ids


def with_tools(
    messages: list[dict[str, object]], tools: Sequence[object] | None
) -> list[dict[str, object]]:
    """Returns `messages` with `tools` on the leading system message, as
    `_encode_conversation` in deepseekV41/tokenizer.py puts them."""
    if tools:
        if not messages or messages[0].get("role") != "system":
            messages.insert(0, {"role": "system", "content": ""})
        messages[0]["tools"] = list(tools)
    return messages


def thinking(kwargs: Mapping[str, object]) -> tuple[str, object]:
    """Returns the thinking mode and reasoning effort that
    `resolve_reasoning_effort` gives, as the V4.1 edge goldens' generator spells it."""
    if "thinking" in kwargs or "enable_thinking" in kwargs:
        mode = "thinking" if kwargs.get("thinking") or kwargs.get("enable_thinking") else "chat"
    else:
        mode = "thinking"
    effort = kwargs.get("reasoning_effort")
    if effort == "xhigh":
        effort = 75
    return mode, effort


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoding", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    reference = load(args.encoding, "v41_reference")
    head = load(MAX_ENCODING, "deepseek_v41_head_encoding")
    tok_path = Path(hf_hub_download(REPO, "tokenizer.json", revision=REVISION))
    assert hashlib.sha256(tok_path.read_bytes()).hexdigest() == TOKENIZER_SHA
    tok = Tokenizer.from_file(str(tok_path))
    image_ids = tok.encode(LITERAL, add_special_tokens=False).ids
    assert image_ids == [129264], image_ids
    cases = []

    def case(
        name: str,
        messages: Sequence[Message],
        tools: Sequence[object] | None = None,
        **kwargs: object,
    ) -> None:
        mode, effort = thinking(kwargs)
        options = {
            "thinking_mode": mode,
            "reasoning_effort": effort,
            "drop_thinking": kwargs.get("drop_thinking", True),
        }
        prompt, media = head.encode_messages(
            with_tools([flatten(copy.deepcopy(m)) for m in messages], tools),
            **options,
            return_multi_modal_data=True,
        )
        record: dict[str, object] = {"name": name, "messages": messages, "kwargs": kwargs}
        if tools:
            record["tools"] = tools
        try:
            expected = reference.encode_messages(
                with_tools(
                    [
                        {**m, "content": [
                            {"type": "image_url", "image_url": {"url": "image"}}
                            if part["type"] == "image_url"
                            else part
                            for part in m["content"]
                        ]} if isinstance(m["content"], list) else m
                        for m in copy.deepcopy(messages)
                    ],
                    tools,
                ),
                **options,
            )
        except Exception as error:
            assert LITERAL in str(error), f"{name}: reference refuses: {error}"
            record["deviation"] = "the reference refuses caller text holding the image placeholder; MAX encodes it as text"
        else:
            assert prompt == expected, f"{name}: MAX's prompt differs from the reference"
        ids: list[int] = []
        cursor = 0
        for slot in media["image_slots"]:
            ids += encode_literal_text(prompt[cursor:slot.offset], tok)
            ids += image_ids
            cursor = slot.offset + len(LITERAL)
        ids += encode_literal_text(prompt[cursor:], tok)
        record["images"] = len(media["image_slots"])
        record["ref_prompt"] = prompt
        record["ref_ids"] = ids
        cases.append(record)

    def text(value: str) -> Part:
        return {"type": "text", "text": value}

    def image(url: str = "image") -> Part:
        return {"type": "image_url", "image_url": {"url": url}}

    def user(content: str | list[Part]) -> Message:
        return {"role": "user", "content": content}

    def assistant(content: str = "Answer", reasoning: str | None = None) -> Message:
        message: Message = {"role": "assistant", "content": content}
        if reasoning is not None:
            message["reasoning_content"] = reasoning
        return message

    weather = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Gets the weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }

    case("text_only", [user("Hello")])
    case("text_only_one_part", [user([text("Hello")])])
    case("text_only_history", [user("First"), assistant(), user("Second")])
    case("one_image", [user([text("Describe"), image(), text("this.")])])
    case("one_image_only", [user([image()])])
    case("one_image_after_text", [user([text("What is in"), image()])])
    case("one_image_chat_mode", [user([image(), text("Caption it.")])], thinking=False)
    case("one_image_max_effort", [user([image(), text("Caption it.")])], reasoning_effort="max")
    case("two_images", [user([image("a"), text("and"), image("b"), text("differ?")])])
    case("two_images_adjacent", [user([image("a"), image("b")])])
    case("two_images_two_turns", [user([text("First"), image("a")]), assistant("Seen."), user([text("Second"), image("b")])])
    case("image_in_last_of_three", [user("Hi"), assistant("Hello"), user([image()])])
    case("system_then_images", [
        {"role": "system", "content": "Be brief."},
        user([image("a"), text("vs"), image("b")]),
    ])
    case("image_in_system", [{"role": "system", "content": [text("Be brief."), image()]}, user("Hi")])
    case("image_in_assistant", [user("Hi"), {"role": "assistant", "content": [image()]}])
    case("text_parts_around_image", [user([text("a\n\nb"), image(), text("c\n\nd")])])
    case("literal_beside_image", [
        {"role": "system", "content": f"never write {LITERAL}"},
        user([text(f"quote {LITERAL} here"), image(), text(f"and {LITERAL}")]),
    ])
    case("literal_only", [user(f"just {LITERAL}")])
    case("image_then_reasoning_turn", [
        user([image(), text("What is it?")]),
        assistant("A cat.", reasoning="It has whiskers."),
        user("And its color?"),
    ])
    case("image_then_reasoning_turn_kept", [
        user([image(), text("What is it?")]),
        assistant("A cat.", reasoning="It has whiskers."),
        user("And its color?"),
    ], drop_thinking=False)
    case("image_with_tools_keeps_reasoning", [
        user([text("Where is this?"), image()]),
        assistant("Paris.", reasoning="The tower is the Eiffel Tower."),
        user("What is the weather there?"),
    ], tools=[weather])
    case("two_text_parts_beside_image", [user([text("first"), text("second"), image()])])
    case("empty_text_part_beside_image", [user([text(""), image(), text("x")])])
    document = {
        "reference": {
            "repo": REPO,
            "revision": REVISION,
            "tokenizer_json_sha256": TOKENIZER_SHA,
            "encoding_sha256": hashlib.sha256(args.encoding.read_bytes()).hexdigest(),
            "max_encoding_sha256": hashlib.sha256(MAX_ENCODING.read_bytes()).hexdigest(),
            "max_tokenizer_sha256": hashlib.sha256(MAX_TOKENIZER.read_bytes()).hexdigest(),
            "tokenizers": tokenizers.__version__,
            "flow": "deepseekV41/tokenizer.py: _flatten_message, encode_messages, _encode_chat_prompt",
        },
        "cases": cases,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "deepseek_v41_image_part_goldens.json").write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n"
    )
    print(f"{len(cases)} cases; {sum('deviation' in c for c in cases)} deviations")


if __name__ == "__main__":
    main()
