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
import importlib.util
import json
import logging
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Callable,
    Mapping,
)
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
from max._artifact.value_types import ARTIFACT_FILE_NAME
from max.experimental.cascade.core import InvalidRequestError, worker_method
from max.experimental.cascade.interfaces.gen_ai import (
    ChatMessage,
    GenAIImageChunk,
    GenAIStreamMetadata,
    GenAITextChunk,
    GenAITool,
    GenAIToolCall,
    RawTextChunk,
)
from max.experimental.cascade.workers.model_worker import TokenStreamItem
from max.experimental.cascade.workers.tokenizer_worker import (
    TokenizerWorker,
    stream_incremental_text,
)
from max.pipelines.lib.tokenizer import run_with_default_executor
from max.pipelines.sampling import ToolCallPolicy
from transformers import AutoTokenizer, PreTrainedTokenizerBase

logger = logging.getLogger(__name__)
Int32Array = npt.NDArray[np.int32]


_RUST_TOKENIZER_MODULE = "max.experimental.cascade.rust_runtime.tokenizer"


def _rust_tokenizer_module() -> Any | None:
    """The Rust tokenizer's worker module, or ``None`` if not in the build.

    The cascade Rust runtime ships only in builds that carry Mach, and the
    open-source build leaves it out, so it is imported by name.
    """
    try:
        spec = importlib.util.find_spec(_RUST_TOKENIZER_MODULE)
    except ModuleNotFoundError:
        spec = None
    if spec is None:
        return None
    return importlib.import_module(_RUST_TOKENIZER_MODULE)


def takes_images(artifact: Path | None) -> bool:
    """Whether the Mach worker serves images for a pipeline *artifact*.

    It needs the artifact's vision component, which lays images out. The
    model's chat template writes each image's placeholder, and the Mach
    worker refuses a prompt whose placeholders don't match its images.
    """
    if artifact is None:
        return False
    sections = json.loads((artifact / ARTIFACT_FILE_NAME).read_text())
    return "vision" in sections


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


@dataclass(frozen=True)
class HFTokenizerOptions:
    """How the Hugging Face tokenizer loads, as ``max serve`` configured it."""

    revision: str | None = None
    """The Hub revision to load, or ``None`` for the default branch."""

    trust_remote_code: bool = False
    """Whether to run the repository's own tokenizer code."""

    chat_template: str | None = None
    """A ``--chat-template`` that replaces the model's own, or ``None``."""


def make_tokenizer_worker(
    model_path: str,
    tokenizer_impl: str | type[TokenizerWorker] | None = None,
    tool_call_policy: ToolCallPolicy | None = None,
    artifact: Path | None = None,
    hf: HFTokenizerOptions | None = None,
) -> TokenizerWorker:
    """Builds the tokenizer worker for *model_path*.

    A string *tokenizer_impl* that does not import falls back to
    :class:`MAXTokenizer` with a warning, because the named worker may be
    left out of this build.

    Args:
        model_path: The model whose tokenizer the worker loads.
        tokenizer_impl: The ``TokenizerWorker`` subclass to construct, either
            as the class itself or as a ``"module.path:ClassName"`` import
            path. ``None`` picks as the orchestrator does: in a build that
            ships the cascade Rust runtime, a pipeline *artifact* whose
            ``tokenizer`` section names a family gets the Rust tokenizer, and
            so does one that names none for a model name the crate routes to
            a fast path, and so does a checkpoint whose Universal tokenizer
            matches Hugging Face's. Anything else, a model served without an
            artifact among them, gets :class:`MAXTokenizer` (HuggingFace
            ``transformers``). A ``--chat-template`` in *hf* keeps the
            Hugging Face tokenizer, since only it applies a replacement
            template.
        tool_call_policy: The policy the tokenizer uses to resolve each
            tool's effective ``strict`` flag.
        artifact: The pipeline artifact the Mach model worker boots, if any.
        hf: How the Hugging Face tokenizer loads. ``None`` loads the default
            branch with the model's own chat template.

    Raises:
        TypeError: If *tokenizer_impl* is a class that is not a
            ``TokenizerWorker`` subclass.
    """
    if tokenizer_impl is None:
        rust = _rust_tokenizer_module()
        custom_template = hf is not None and hf.chat_template is not None
        if (
            not custom_template
            and rust is not None
            and rust.serves(model_path, artifact)
        ):
            return cast(
                TokenizerWorker,
                rust.RustTokenizer(model_path, tool_call_policy, artifact),
            )
        logger.info("Using the HuggingFace tokenizer for %s", model_path)
        return MAXTokenizer(model_path, tool_call_policy, hf)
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
            return MAXTokenizer(model_path, tool_call_policy, hf)
    build = cls
    if isinstance(cls, type) and issubclass(cls, MAXTokenizer):
        return cls(model_path, tool_call_policy)
    return build(model_path)


# A chat template reads only where an image block is; the bytes go to the
# model worker.
# Client text that spells a placeholder stays text for some templates
# (DeepSeek-V4.1) and adds one for others (Gemma 4), which the Mach worker
# refuses as a count mismatch.
_IMAGE_BLOCK = {"type": "image", "source": "request"}


def flatten_message(message: ChatMessage) -> dict[str, Any]:
    """Render a message as the dict a chat template wants.

    Text parts become ``content``. A message with images keeps its text and
    images as ``{"type": ...}`` blocks, in order, which chat templates render
    as each image's placeholder; the bytes go to the model worker, which
    refuses a prompt whose placeholders don't match its images. A replayed
    assistant turn's tool calls become ``tool_calls`` and a tool turn's
    ``tool_call_id`` is carried, so a multi-turn tool history reaches the
    template exactly as it does on the standard server.

    Raises:
        InvalidRequestError: If the message carries another kind of content
            part, or a tool message carries an image.
    """
    has_images = any(
        isinstance(part, GenAIImageChunk) for part in message.content
    )
    if has_images and message.role == "tool":
        # Renderers move tool results into the order of the assistant's
        # calls, which would pair their images with the wrong placeholders.
        raise InvalidRequestError("Images are not accepted in tool messages.")
    text_parts: list[str] = []
    blocks: list[dict[str, Any]] = []
    tool_calls: list[dict[str, Any]] = []
    for part in message.content:
        if isinstance(part, GenAITextChunk):
            text_parts.append(part.text)
            blocks.append({"type": "text", "text": part.text})
        elif isinstance(part, GenAIImageChunk):
            blocks.append(dict(_IMAGE_BLOCK))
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
            raise InvalidRequestError(
                f"This tokenizer accepts text content only, got {part.type!r}"
            )

    flattened: dict[str, Any] = {
        "role": message.role,
        "content": blocks if has_images else "".join(text_parts),
    }
    if tool_calls:
        flattened["tool_calls"] = tool_calls
    if message.tool_call_id is not None:
        flattened["tool_call_id"] = message.tool_call_id
    return flattened


# The chat-template keywords the server passes itself. Hugging Face raises a
# TypeError (a 500) on a repeated one, and the native renderer overwrites it.
_SERVER_TEMPLATE_KEYWORDS = frozenset(
    {
        "conversation",
        "tools",
        "tokenize",
        "add_generation_prompt",
        "return_dict",
        "return_tensors",
    }
)


def refuse_server_template_kwargs(
    chat_template_kwargs: Mapping[str, object] | None,
) -> None:
    """Refuses a request's chat-template variable that the server sets itself.

    Raises:
        InvalidRequestError: If *chat_template_kwargs* sets one.
    """
    taken = sorted(
        (chat_template_kwargs or {}).keys() & _SERVER_TEMPLATE_KEYWORDS
    )
    if taken:
        names = ", ".join(map(repr, taken))
        raise InvalidRequestError(
            f"chat_template_kwargs cannot set {names}, which the server "
            "sets itself.",
            param="chat_template_kwargs",
        )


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
        hf: HFTokenizerOptions | None = None,
    ) -> None:
        super().__init__(deploy_hints=["cpu"])
        self.model_path = model_path
        self._tool_call_policy = tool_call_policy
        self._hf = hf or HFTokenizerOptions()
        self._tokenizer: PreTrainedTokenizerBase | None = None

    @asynccontextmanager
    async def open(self) -> AsyncGenerator[MAXTokenizer]:
        """Load the HuggingFace tokenizer for the worker's lifetime."""
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            revision=self._hf.revision,
            trust_remote_code=self._hf.trust_remote_code,
        )
        if self._hf.chat_template is not None:
            self._tokenizer.chat_template = self._hf.chat_template
        yield self

    def _apply_chat_template(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None,
        chat_template_kwargs: dict[str, object] | None,
    ) -> Int32Array:
        assert self._tokenizer is not None, "MAXTokenizer must be deployed"
        arguments: dict[str, object] = {
            "tools": tools,
            "tokenize": True,
            "add_generation_prompt": True,
            "return_dict": True,
            "return_tensors": "np",
        }
        refuse_server_template_kwargs(chat_template_kwargs)
        token_ids = self._tokenizer.apply_chat_template(
            [flatten_message(message) for message in messages],
            **arguments,
            **(chat_template_kwargs or {}),
        )["input_ids"][0]
        return np.asarray(token_ids, dtype=np.int32)

    @worker_method()
    async def encode(
        self,
        messages: list[ChatMessage],
        chat_template_kwargs: dict[str, object] | None,
    ) -> Int32Array:
        """Tokenize a conversation into ``int32`` token ids via the chat template.

        *chat_template_kwargs* reach the template as variables, as the
        standard server passes them.
        """
        return await run_with_default_executor(
            self._apply_chat_template, messages, None, chat_template_kwargs
        )

    @worker_method()
    async def max_length(self) -> int | None:
        """Return the tokenizer's context limit, if it declares a real one.

        Hugging Face spells "no limit" as an enormous integer, which is not a
        context length; those return ``None``.
        """
        assert self._tokenizer is not None, "MAXTokenizer must be deployed"
        value = getattr(self._tokenizer, "model_max_length", None)
        if value is None or value > 10**9:
            return None
        return int(value)

    @worker_method()
    async def encode_prompt(self, prompt: str) -> npt.NDArray[np.int32]:
        """Tokenize a raw completion prompt, with no chat template.

        Matches the standard server's legacy ``/v1/completions`` path, which
        encodes the prompt as text with special tokens and never renders a
        conversation.
        """
        assert self._tokenizer is not None, "MAXTokenizer must be deployed"
        token_ids = await run_with_default_executor(
            self._tokenizer.encode, prompt, add_special_tokens=True
        )
        return np.asarray(token_ids, dtype=np.int32)

    @worker_method()
    async def encode_with_tools(
        self,
        messages: list[ChatMessage],
        tools: list[GenAITool],
        chat_template_kwargs: dict[str, object] | None,
    ) -> Int32Array:
        """Tokenize a conversation with the request's tool definitions.

        Chat templates put the tool menu in the system prompt, so omitting it
        changes the prompt -- and the model's answer -- for any tool request.
        The standard server passes ``tools`` to the template; so does this.
        """
        return await run_with_default_executor(
            self._apply_chat_template,
            messages,
            template_tools(tools, self._tool_call_policy),
            chat_template_kwargs,
        )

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
        self,
        token_iter: AsyncIterable[TokenStreamItem],
        skipped_special_ids: list[int] | None,
    ) -> AsyncIterator[RawTextChunk | GenAIStreamMetadata]:
        """Detokenize a stream of token-id chunks into a stream of text.

        The orchestrator hands this the model worker's token stream, and it
        yields incremental text. When deployed it consumes ``token_iter``
        directly from the model worker (worker-to-worker), so per-token data
        never round-trips through the orchestrator.
        """
        assert self._tokenizer is not None, "MAXTokenizer must be deployed"
        tokenizer = self._tokenizer
        skip = skipped_special_ids is None
        async for piece in stream_incremental_text(
            token_iter,
            lambda ids: tokenizer.decode(ids, skip_special_tokens=skip),
            skipped_special_ids or (),
        ):
            yield piece
