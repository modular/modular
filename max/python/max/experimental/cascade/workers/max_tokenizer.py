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
"""Cascade worker wrapping a HuggingFace tokenizer for MAX model inference."""

from __future__ import annotations

import importlib
import json
import logging
from collections.abc import AsyncIterable, AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any, cast

import numpy as np
import numpy.typing as npt
from max.experimental.cascade.core import worker_method
from max.experimental.cascade.interfaces.gen_ai import (
    ChatMessage,
    GenAITextChunk,
    GenAITool,
    GenAIToolCall,
    RawTextChunk,
)
from max.experimental.cascade.workers.tokenizer_worker import (
    TokenizerWorker,
    stream_incremental_text,
)
from max.pipelines.sampling import ToolCallPolicy
from transformers import AutoTokenizer, PreTrainedTokenizerBase

logger = logging.getLogger(__name__)
Int32Array = npt.NDArray[np.int32]


def _import_tokenizer_worker_class(
    tokenizer_impl: str,
) -> Callable[[str], TokenizerWorker]:
    """Import the ``TokenizerWorker`` subclass named by *tokenizer_impl*.

    Specified via ``--tokenizer-impl module.path:ClassName``.

    Raises:
        ValueError: If *tokenizer_impl* isn't in ``module:ClassName`` form.
        ImportError: If the module cannot be imported.
        AttributeError: If the module has no attribute named *class_name*.
    """
    module_path, sep, class_name = tokenizer_impl.partition(":")
    if not sep:
        raise ValueError(
            f"tokenizer_impl {tokenizer_impl!r} must be in "
            "'module.path:ClassName' form."
        )
    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)
    assert isinstance(cls, type) and issubclass(cls, TokenizerWorker), (
        f"{tokenizer_impl} is {cls!r}, expected a TokenizerWorker subclass"
    )
    return cls


def make_tokenizer_worker(
    model_path: str,
    tokenizer_impl: str | type[TokenizerWorker] | None = None,
    tool_call_policy: ToolCallPolicy | None = None,
) -> TokenizerWorker:
    """Builds the tokenizer worker for *model_path*.

    A string *tokenizer_impl* that does not import falls back to
    :class:`MAXTokenizer` with a warning, because the named worker may be
    left out of this build.

    Args:
        model_path: The model whose tokenizer the worker loads.
        tokenizer_impl: The ``TokenizerWorker`` subclass to construct, either
            as the class itself or as a ``"module.path:ClassName"`` import
            path. ``None`` builds :class:`MAXTokenizer` (HuggingFace
            ``transformers``).
        tool_call_policy: The policy :class:`MAXTokenizer` uses to resolve
            each tool's effective ``strict`` flag.

    Raises:
        TypeError: If *tokenizer_impl* is a class that is not a
            ``TokenizerWorker`` subclass.
    """
    if tokenizer_impl is None:
        logger.info("No tokenizer specified. Using the HuggingFace tokenizer")
        return MAXTokenizer(model_path, tool_call_policy)
    if not isinstance(tokenizer_impl, str):
        if not (
            isinstance(tokenizer_impl, type)
            and issubclass(tokenizer_impl, TokenizerWorker)
        ):
            raise TypeError(
                f"tokenizer_impl is {tokenizer_impl!r}, expected a "
                "TokenizerWorker subclass"
            )
        # TokenizerWorker's own constructor takes no model path.
        cls: Callable[[str], TokenizerWorker] = cast(
            Callable[[str], TokenizerWorker], tokenizer_impl
        )
    else:
        try:
            cls = _import_tokenizer_worker_class(tokenizer_impl)
        except (ImportError, AttributeError):
            logger.warning(
                "Tokenizer %r unavailable in this build; using the "
                "HuggingFace tokenizer for %s.",
                tokenizer_impl,
                model_path,
            )
            return MAXTokenizer(model_path, tool_call_policy)
    build = cls
    if isinstance(cls, type) and issubclass(cls, MAXTokenizer):
        return cls(model_path, tool_call_policy)
    return build(model_path)


def flatten_message(message: ChatMessage) -> dict[str, Any]:
    """Render a message as the dict a chat template wants.

    Text parts become ``content``. A replayed assistant turn's tool calls
    become ``tool_calls`` and a tool turn's ``tool_call_id`` is carried, so a
    multi-turn tool history reaches the template exactly as it does on the
    standard server. Other content parts are refused: HuggingFace chat
    templates take multimodal content in a per-model layout, so a pipeline
    that accepts images has to build the template input itself rather than go
    through here.

    Raises:
        ValueError: If the message carries a non-text content part.
    """
    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for part in message.content:
        if isinstance(part, GenAITextChunk):
            text_parts.append(part.text)
        elif isinstance(part, GenAIToolCall):
            # Chat templates iterate the arguments as a mapping, as the
            # standard server hands them over; a JSON string renders with
            # different quoting (and different tokens). Malformed JSON passes
            # through so the template reports the client's encoding error.
            arguments: object = part.arguments or ""
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments) if arguments else {}
                except json.JSONDecodeError:
                    pass
            tool_calls.append(
                {
                    "id": part.id or "",
                    "type": "function",
                    "function": {
                        "name": part.name or "",
                        "arguments": arguments,
                    },
                }
            )
        else:
            raise ValueError(
                f"This tokenizer accepts text content only, got {part.type!r}"
            )

    flattened: dict[str, Any] = {
        "role": message.role,
        "content": "".join(text_parts),
    }
    if tool_calls:
        flattened["tool_calls"] = tool_calls
    if message.tool_call_id is not None:
        flattened["tool_call_id"] = message.tool_call_id
    return flattened


def template_tools(
    tools: list[GenAITool], policy: ToolCallPolicy | None
) -> list[dict[str, Any]]:
    """Render tools for a chat template, resolving ``strict`` under *policy*.

    The standard server resolves each tool's ``strict`` with the server's
    ``--tool-call-policy`` before the template sees it; a policy that forces
    strict on or off must change the same prompt here.
    """
    rendered: list[dict[str, Any]] = []
    for tool in tools:
        strict = (
            policy.resolve_strict(tool.strict)
            if policy is not None
            else bool(tool.strict)
        )
        rendered.append(
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters or {},
                    "strict": strict,
                },
            }
        )
    return rendered


class MAXTokenizer(TokenizerWorker):
    """Cascade worker that provides Huggingface tokenization."""

    # Unicode replacement character; the HF tokenizer emits it when a byte-level
    # token sequence ends mid-multibyte-character.
    _REPLACEMENT_CHAR = "\ufffd"

    def __init__(
        self,
        model_path: str,
        tool_call_policy: ToolCallPolicy | None = None,
    ) -> None:
        super().__init__(deploy_hints=["cpu"])
        self.model_path = model_path
        self._tool_call_policy = tool_call_policy
        self._tokenizer: PreTrainedTokenizerBase | None = None

    @asynccontextmanager
    async def open(self) -> AsyncIterator[MAXTokenizer]:
        """Load the HuggingFace tokenizer for the worker's lifetime."""
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        yield self

    @worker_method()
    async def encode(
        self, messages: list[ChatMessage]
    ) -> npt.NDArray[np.int32]:
        """Tokenize a conversation into ``int32`` token ids via the chat template."""
        assert self._tokenizer is not None, "MAXTokenizer must be deployed"
        token_ids = self._tokenizer.apply_chat_template(
            [flatten_message(message) for message in messages],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="np",
        )["input_ids"][0]
        return np.asarray(token_ids, dtype=np.int32)

    @worker_method()
    async def encode_with_tools(
        self, messages: list[ChatMessage], tools: list[GenAITool]
    ) -> npt.NDArray[np.int32]:
        """Tokenize a conversation with the request's tool definitions.

        Chat templates put the tool menu in the system prompt, so omitting it
        changes the prompt -- and the model's answer -- for any tool request.
        The standard server passes ``tools`` to the template; so does this.
        """
        assert self._tokenizer is not None, "MAXTokenizer must be deployed"
        token_ids = self._tokenizer.apply_chat_template(
            [flatten_message(message) for message in messages],
            tools=template_tools(tools, self._tool_call_policy),
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="np",
        )["input_ids"][0]
        return np.asarray(token_ids, dtype=np.int32)

    @worker_method()
    async def decode(
        self, tokens: Int32Array, skip_special_tokens: bool
    ) -> str:
        """Decode ``token`` ids back into text.

        *skip_special_tokens* drops control tokens (such as ``<|eot_id|>``) so
        the text matches what max-serve returns rather than leaking them into
        the response.

        This one-shot decode is for non-streaming callers; streaming responses
        should use :meth:`decode_stream`, which handles multibyte characters
        split across chunks.
        """
        assert isinstance(tokens, np.ndarray)
        assert self._tokenizer is not None, "MAXTokenizer must be deployed"
        return self._tokenizer.decode(
            tokens, skip_special_tokens=skip_special_tokens
        )

    @worker_method()
    async def decode_stream(
        self, token_iter: AsyncIterable[Int32Array], skip_special_tokens: bool
    ) -> AsyncIterator[RawTextChunk]:
        """Detokenize a stream of token-id chunks into a stream of text.

        The orchestrator hands this the model worker's token stream, and it
        yields incremental text. When deployed it consumes ``token_iter``
        directly from the model worker (worker-to-worker), so per-token data
        never round-trips through the orchestrator.
        """
        assert self._tokenizer is not None, "MAXTokenizer must be deployed"
        tokenizer = self._tokenizer
        async for piece in stream_incremental_text(
            token_iter,
            lambda ids: tokenizer.decode(
                ids, skip_special_tokens=skip_special_tokens
            ),
        ):
            yield piece
