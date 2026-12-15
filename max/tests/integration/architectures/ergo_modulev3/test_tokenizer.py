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
"""How the Ergo tokenizer renders messages and decodes its markers."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import TYPE_CHECKING, cast

from max.pipelines.architectures.ergo_modulev3.tokenizer import ErgoTokenizer
from max.pipelines.modeling.types import (
    TextContentPart,
    TextGenerationRequestMessage,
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


def _tokenizer(path: Path) -> ErgoTokenizer:
    """Returns an Ergo tokenizer that encodes text one character a token.

    As in the checkpoint, the markers are special through their added-token
    flag alone: only ``<unk>`` and ``<ctrl100>`` have a named slot, so
    ``all_special_ids`` leaves the other markers out.
    """
    vocab = {token: i for i, token in enumerate(_SPECIAL + _CHARS)}
    backend = Tokenizer(BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    backend.add_special_tokens([AddedToken(t, special=True) for t in _SPECIAL])
    # Decoded tokens are joined with nothing between them, not a space.
    spec = json.loads(backend.to_str())
    spec["decoder"] = {"type": "Fuse"}
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer.from_str(json.dumps(spec)),
        unk_token="<unk>",
        eos_token="<ctrl100>",
    ).save_pretrained(path)
    # The base tokenizer reads no pipeline config when it is given None.
    return ErgoTokenizer(str(path), cast("PipelineConfig", None))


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
