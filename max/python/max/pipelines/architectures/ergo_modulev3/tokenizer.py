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
"""Ergo tokenizer: the checkpoint's own tokenizer with Ergo's markers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from max.pipelines.lib.tokenizer import (
    ReasoningTextTokenizer,
    resolve_single_special_token,
)
from max.pipelines.modeling.types import (
    TextContentPart,
    TextGenerationRequestMessage,
    TokenIds,
)
from transformers import PreTrainedTokenizerBase

if TYPE_CHECKING:
    from max.pipelines.lib.config import PipelineConfig

REASONING_START = "<ctrl1>"
REASONING_END = "<ctrl2>"
CALL_BEGIN = "<ctrl3>"
CALL_END = "<ctrl4>"


def special_token_ids(delegate: PreTrainedTokenizerBase) -> set[int]:
    """Returns the ids of every added token flagged special.

    ``all_special_ids`` holds only the named special tokens, which for Ergo
    leaves out every ``<ctrlN>`` marker. The flag on the added token is what
    ``skip_special_tokens`` reads.
    """
    return {
        token_id
        for token_id, token in delegate.added_tokens_decoder.items()
        if token.special
    }


class ErgoTokenizer(ReasoningTextTokenizer):
    """Tokenizer for Ergo.

    Exposes the reasoning delimiters ``<ctrl1>`` and ``<ctrl2>`` for the
    reasoning parser. ``skipped_special_token_ids`` keeps only the call
    markers ``<ctrl3>`` and ``<ctrl4>`` in decoded text, because the tool
    parser reads calls from text. A request without ``tools`` runs no tool
    parser, so a call the model writes anyway reaches ``message.content``
    with its markers.
    """

    reasoning_delimiters = (REASONING_START, REASONING_END)

    def __init__(
        self,
        model_path: str,
        pipeline_config: PipelineConfig,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_path, pipeline_config, **kwargs)
        call_markers = {
            resolve_single_special_token(self.delegate, marker)
            for marker in (CALL_BEGIN, CALL_END)
        }
        self.skipped_special_token_ids: set[int] = (
            special_token_ids(self.delegate) - call_markers
        )

    async def decode(self, encoded: TokenIds, **kwargs: Any) -> str:
        """Decodes tokens, dropping every special id except the call markers.

        ``skip_special_tokens=True`` would drop the call markers too, so this
        filters by id and decodes with the flag off.
        """
        # A log-probability response decodes one id as a plain int.
        token_ids = np.atleast_1d(np.asarray(encoded))
        if not kwargs.get("skip_special_tokens", True):
            return await super().decode(token_ids, **kwargs)
        kept = [
            token_id
            for token_id in token_ids.tolist()
            if token_id not in self.skipped_special_token_ids
        ]
        return await super().decode(
            np.array(kept, dtype=np.int64),
            **{**kwargs, "skip_special_tokens": False},
        )

    def _flatten_message(
        self, message: TextGenerationRequestMessage
    ) -> dict[str, Any]:
        """Returns the message with its text parts as a list.

        The chat template concatenates text parts with nothing between them,
        as transformers renders them. Flattening first would join them with
        a newline. ``flatten_content`` raises on a part that is not text, so
        every part that reaches the list is text.
        """
        flattened = message.flatten_content()
        if not isinstance(message.content, str):
            flattened["content"] = [
                {"type": "text", "text": part.text}
                for part in message.content
                if isinstance(part, TextContentPart)
            ]
        return flattened
