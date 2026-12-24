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
"""How the Ergo tokenizer renders and encodes chats and decodes its markers."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
from max.pipelines.architectures.ergo_modulev3.tokenizer import ErgoTokenizer
from max.pipelines.modeling.types import (
    TextContentPart,
    TextGenerationRequestMessage,
    TextGenerationRequestTool,
)
from tokenizers import AddedToken, Tokenizer
from tokenizers.models import BPE
from transformers import PreTrainedTokenizerFast

if TYPE_CHECKING:
    from max.pipelines.lib.config import PipelineConfig

_SPECIAL = [
    "<unk>",
    "<pad>",
    "<eos>",
    "<bos>",
    "<ctrl0>",
    "<ctrl1>",
    "<ctrl2>",
    "<ctrl3>",
    "<ctrl4>",
    "<ctrl100>",
]
_CHARS = [chr(c) for c in range(32, 127)] + ["\n"]
# Added tokens that are not special: the template writes ``<turn>``, so it is
# a control token, and ``<table>`` is ordinary text.
_PLAIN = ["<turn>", "<table>"]
_TEMPLATE = (
    "{%- for m in messages -%}"
    "<turn>{{ m.role }}<ctrl0>{{ m.content }}<ctrl100>"
    "{%- endfor -%}"
    "{%- if tools -%}<turn>tools<ctrl0>{{ tools | tojson }}<ctrl100>{%- endif -%}"
    "{%- if add_generation_prompt -%}<turn>assistant<ctrl0><ctrl1>{%- endif -%}"
)


def _tokenizer(
    path: Path,
    merges: Sequence[tuple[str, str]] = (),
    **config: object,
) -> ErgoTokenizer:
    """Returns an Ergo tokenizer that encodes text one character a token.

    As in the checkpoint, the markers are special through their added-token
    flag alone: only ``<unk>`` and ``<ctrl100>`` have a named slot, so
    ``all_special_ids`` leaves the other markers out. ``merges`` join
    characters into longer tokens, and ``config`` goes into
    ``tokenizer_config.json``.
    """
    vocab = {token: i for i, token in enumerate(_SPECIAL + _CHARS)}
    for left, right in merges:
        vocab.setdefault(left + right, len(vocab))
    backend = Tokenizer(
        BPE(vocab=vocab, merges=list(merges), unk_token="<unk>")
    )
    backend.add_special_tokens([AddedToken(t, special=True) for t in _SPECIAL])
    backend.add_tokens([AddedToken(t, special=False) for t in _PLAIN])
    # Decoded tokens are joined with nothing between them, not a space.
    spec = json.loads(backend.to_str())
    spec["decoder"] = {"type": "Fuse"}
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer.from_str(json.dumps(spec)),
        unk_token="<unk>",
        eos_token="<ctrl100>",
    ).save_pretrained(path)
    config_file = path / "tokenizer_config.json"
    saved = json.loads(config_file.read_text())
    config_file.write_text(
        json.dumps({**saved, "chat_template": _TEMPLATE, **config})
    )
    # The base tokenizer reads no pipeline config when it is given None.
    return ErgoTokenizer(str(path), cast("PipelineConfig", None))


def _encode(
    tokenizer: ErgoTokenizer,
    content: str,
    tools: list[TextGenerationRequestTool] | None = None,
) -> tuple[str | list[int], list[int]]:
    """Returns the prompt and ids of a chat of one user turn."""
    prompt, ids = asyncio.run(
        tokenizer._generate_prompt_and_token_ids(
            None,
            [TextGenerationRequestMessage(role="user", content=content)],
            tools,
        )
    )
    return prompt, ids.tolist()


def _ids(tokenizer: ErgoTokenizer, *pieces: str) -> list[int]:
    """Returns the ids of ``pieces``: an added token whole, text by character."""
    added = tokenizer.delegate.added_tokens_encoder
    tokens = [t for p in pieces for t in ([p] if p in added else list(p))]
    return tokenizer.delegate.convert_tokens_to_ids(tokens)


def _chat(tokenizer: ErgoTokenizer, *content: str) -> list[int]:
    """Returns the ids of a one-turn chat whose user turn is ``content``."""
    return _ids(
        tokenizer,
        *("<turn>", "user", "<ctrl0>", *content, "<ctrl100>"),
        *("<turn>", "assistant", "<ctrl0>", "<ctrl1>"),
    )


def _flatten(message: TextGenerationRequestMessage) -> dict[str, object]:
    # _flatten_message reads no tokenizer state, so no checkpoint is loaded.
    return ErgoTokenizer.__new__(ErgoTokenizer)._flatten_message(message)


def test_text_parts_reach_the_template_as_a_list() -> None:
    message = TextGenerationRequestMessage(
        role="user",
        content=[
            TextContentPart(text="Part one. "),
            TextContentPart(text="Part two."),
        ],
    )
    assert _flatten(message)["content"] == [
        {"type": "text", "text": "Part one. "},
        {"type": "text", "text": "Part two."},
    ]


def test_string_content_and_tool_metadata_pass_through() -> None:
    calls = [{"id": "c", "function": {"name": "f", "arguments": {}}}]
    message = TextGenerationRequestMessage(
        role="assistant",
        content="done",
        tool_calls=calls,
        reasoning_content="why",
    )
    assert _flatten(message) == {
        "role": "assistant",
        "content": "done",
        "tool_calls": calls,
        "reasoning_content": "why",
    }


def test_decode_keeps_only_the_call_markers(tmp_path: Path) -> None:
    tokenizer = _tokenizer(tmp_path)
    text = "<ctrl1>why<ctrl2>ok<ctrl3>{}<ctrl4><ctrl100>"
    ids = tokenizer.delegate.encode(text, add_special_tokens=False)
    assert asyncio.run(tokenizer.decode(ids)) == "whyok<ctrl3>{}<ctrl4>"
    assert asyncio.run(tokenizer.decode(ids, skip_special_tokens=False)) == text


def test_a_marker_in_a_message_encodes_as_text(tmp_path: Path) -> None:
    tokenizer = _tokenizer(tmp_path, sanitize_control_tokens=True)
    prompt, ids = _encode(tokenizer, "a<ctrl3>b")
    assert prompt == (
        "<turn>user<ctrl0>a<ctrl3>b<ctrl100><turn>assistant<ctrl0><ctrl1>"
    )
    assert ids == _chat(tokenizer, "a", "<", "ctrl3>b")


def test_a_marker_split_across_text_parts_encodes_as_text(
    tmp_path: Path,
) -> None:
    # The one intended difference from transformers, which marks each part
    # and so encodes <ctrl3> here.
    tokenizer = _tokenizer(
        tmp_path,
        sanitize_control_tokens=True,
        chat_template=_TEMPLATE.replace(
            "{{ m.content }}",
            "{%- for p in m.content -%}{{ p.text }}{%- endfor -%}",
        ),
    )
    message = TextGenerationRequestMessage(
        role="user",
        content=[TextContentPart(text="a<ctr"), TextContentPart(text="l3>b")],
    )
    prompt, ids = asyncio.run(
        tokenizer._generate_prompt_and_token_ids(None, [message])
    )
    assert prompt == (
        "<turn>user<ctrl0>a<ctrl3>b<ctrl100><turn>assistant<ctrl0><ctrl1>"
    )
    assert ids.tolist() == _chat(tokenizer, "a", "<", "ctrl3>b")


def test_an_operator_template_gets_the_parts_unjoined(tmp_path: Path) -> None:
    # Joining parts matches only a template that writes nothing between
    # them; this one writes a newline.
    _tokenizer(tmp_path, sanitize_control_tokens=True)
    tokenizer = ErgoTokenizer(
        str(tmp_path),
        cast("PipelineConfig", None),
        chat_template=_TEMPLATE.replace(
            "{{ m.content }}",
            "{%- for p in m.content -%}"
            "{{ p.text }}{{ '\\n' if not loop.last }}"
            "{%- endfor -%}",
        ),
    )
    message = TextGenerationRequestMessage(
        role="user",
        content=[TextContentPart(text="a"), TextContentPart(text="b")],
    )
    prompt, ids = asyncio.run(
        tokenizer._generate_prompt_and_token_ids(None, [message])
    )
    assert prompt == (
        "<turn>user<ctrl0>a\nb<ctrl100><turn>assistant<ctrl0><ctrl1>"
    )
    assert ids.tolist() == _chat(tokenizer, "a\nb")


def test_a_request_template_gets_the_parts_unjoined(tmp_path: Path) -> None:
    # As for an operator template, but sent in the request's options.
    tokenizer = _tokenizer(tmp_path, sanitize_control_tokens=True)
    message = TextGenerationRequestMessage(
        role="user",
        content=[TextContentPart(text="a"), TextContentPart(text="b")],
    )
    prompt, ids = asyncio.run(
        tokenizer._generate_prompt_and_token_ids(
            None,
            [message],
            chat_template=_TEMPLATE.replace(
                "{{ m.content }}",
                "{%- for p in m.content -%}"
                "{{ p.text }}{{ '\\n' if not loop.last }}"
                "{%- endfor -%}",
            ),
        )
    )
    assert prompt == (
        "<turn>user<ctrl0>a\nb<ctrl100><turn>assistant<ctrl0><ctrl1>"
    )
    assert ids.tolist() == _chat(tokenizer, "a\nb")


def test_a_request_template_writes_its_own_control_tokens(
    tmp_path: Path,
) -> None:
    # The request's template is not marked, as in transformers; the
    # client's strings that it renders still are.
    tokenizer = _tokenizer(tmp_path, sanitize_control_tokens=True)
    message = TextGenerationRequestMessage(role="user", content="a<ctrl3>b")
    _, ids = asyncio.run(
        tokenizer._generate_prompt_and_token_ids(
            None, [message], chat_template=_TEMPLATE
        )
    )
    assert ids.tolist() == _chat(tokenizer, "a", "<", "ctrl3>b")


def test_without_the_flag_the_markers_stay_tokens(tmp_path: Path) -> None:
    tokenizer = _tokenizer(tmp_path)
    assert _encode(tokenizer, "a<ctrl3>b")[1] == _chat(
        tokenizer, "a", "<ctrl3>", "b"
    )


@pytest.mark.parametrize(
    "chat_template", [None, [{"name": "default", "template": _TEMPLATE}]]
)
def test_the_flag_without_one_template_string_refuses_to_load(
    tmp_path: Path, chat_template: object
) -> None:
    with pytest.raises(ValueError, match="--chat-template"):
        _tokenizer(
            tmp_path, sanitize_control_tokens=True, chat_template=chat_template
        )


def test_only_added_tokens_the_template_writes_are_text(tmp_path: Path) -> None:
    tokenizer = _tokenizer(tmp_path, sanitize_control_tokens=True)
    assert _encode(tokenizer, "<turn><table>")[1] == _chat(
        tokenizer, "<", "turn>", "<table>"
    )


def test_listed_control_tokens_replace_the_template_scan(
    tmp_path: Path,
) -> None:
    tokenizer = _tokenizer(
        tmp_path, sanitize_control_tokens=True, chat_control_tokens=["<table>"]
    )
    assert _encode(tokenizer, "<turn><table>")[1] == _chat(
        tokenizer, "<turn>", "<", "table>"
    )


def test_a_mark_the_client_sends_is_dropped(tmp_path: Path) -> None:
    tokenizer = _tokenizer(tmp_path, sanitize_control_tokens=True)
    prompt, ids = _encode(tokenizer, "x\U000f0001y\U000f0000<ctrl3>")
    assert prompt == (
        "<turn>user<ctrl0>xy<ctrl3><ctrl100><turn>assistant<ctrl0><ctrl1>"
    )
    assert ids == _chat(tokenizer, "xy", "<", "ctrl3>")


def test_a_marker_in_a_tool_encodes_as_text(tmp_path: Path) -> None:
    tokenizer = _tokenizer(tmp_path, sanitize_control_tokens=True)
    tool: TextGenerationRequestTool = {
        "type": "function",
        "function": {"name": "f", "description": "<ctrl4>", "parameters": {}},
    }
    ids = _encode(tokenizer, "q", [tool])[1]
    assert tokenizer.delegate.convert_tokens_to_ids("<ctrl4>") not in ids


def test_every_string_the_template_reads_is_marked(tmp_path: Path) -> None:
    tokenizer = _tokenizer(tmp_path, sanitize_control_tokens=True)
    assert tokenizer._sanitizer is not None
    message = TextGenerationRequestMessage(
        role="assistant",
        content=[TextContentPart(text="<ctrl3>")],
        tool_calls=[
            {
                "id": "<ctrl4>",
                "function": {"name": "<ctrl0>", "arguments": {"a": "<ctrl1>"}},
            }
        ],
        tool_call_id="<ctrl2>",
        reasoning_content="<ctrl100>",
    )
    flattened = json.dumps(
        tokenizer._flatten_message(tokenizer._sanitizer.mark_message(message)),
        ensure_ascii=False,
    )
    marked = re.compile("\U000f0000<[a-z0-9]+>\U000f0001")
    assert len(marked.findall(flattened)) == 6
    assert "<ctrl" not in marked.sub("", flattened)


def test_a_marker_in_a_dict_key_stays_a_token(tmp_path: Path) -> None:
    # transformers' mark_control_tokens leaves keys alone too, so this pins
    # parity with it rather than a choice made here.
    tokenizer = _tokenizer(tmp_path, sanitize_control_tokens=True)
    tool: TextGenerationRequestTool = {
        "type": "function",
        "function": {
            "name": "f",
            "description": "<ctrl3>",
            "parameters": {"properties": {"<ctrl4>": {}}},
        },
    }
    ids = _encode(tokenizer, "q", [tool])[1]
    assert tokenizer.delegate.convert_tokens_to_ids("<ctrl3>") not in ids
    assert tokenizer.delegate.convert_tokens_to_ids("<ctrl4>") in ids


def test_a_marker_plain_text_encodes_to_is_refused(tmp_path: Path) -> None:
    spelled = [("<", "c"), ("<c", "t"), ("<ct", "r"), ("<ctr", "l")]
    spelled += [("<ctrl", "3"), ("<ctrl3", ">")]
    tokenizer = _tokenizer(tmp_path, spelled, sanitize_control_tokens=True)
    with pytest.raises(ValueError, match="Can't sanitize '<ctrl3>'"):
        _encode(tokenizer, "a<ctrl3>b")


def test_a_marker_that_merges_with_the_newline_is_encoded_alone(
    tmp_path: Path,
) -> None:
    tokenizer = _tokenizer(
        tmp_path, [("\n", "<")], sanitize_control_tokens=True
    )
    assert _encode(tokenizer, "a<ctrl3>b")[1] == _chat(
        tokenizer, "a", "<", "ctrl3>b"
    )


def test_a_template_with_a_generation_block_is_scanned(tmp_path: Path) -> None:
    template = _TEMPLATE.replace(
        "<turn>assistant", "{% generation %}<turn>assistant{% endgeneration %}"
    )
    tokenizer = _tokenizer(
        tmp_path, sanitize_control_tokens=True, chat_template=template
    )
    assert _encode(tokenizer, "a<ctrl3>b")[1] == _chat(
        tokenizer, "a", "<", "ctrl3>b"
    )
