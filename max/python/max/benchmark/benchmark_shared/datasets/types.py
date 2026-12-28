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

"""Request, payload, and sample types shared by the datasets."""

from __future__ import annotations

import base64
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from io import BytesIO
from typing import Any, Literal

from openai.types.chat.completion_create_params import ResponseFormat
from PIL import Image
from pydantic import BaseModel
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from typing_extensions import TypedDict


@dataclass
class SharedContext:
    """A single entry in the prefix-cache warmup list.

    Represents the longest observed variant of a unique shared context.
    Sending the longest variant is sufficient because all shorter variants
    built from the same base are token-level prefixes of it.
    """

    text: str
    num_tokens: int


class OpenAIImageURL(TypedDict):
    """The ``url`` entry of an OpenAI image part."""

    url: str


class OpenAIImage(TypedDict):
    """An OpenAI ``image_url`` content part."""

    type: Literal["image_url"]
    image_url: OpenAIImageURL


class TextContentBlock(BaseModel):
    """A text content block."""

    type: Literal["text"] = "text"
    text: str


class ImageURLDetail(BaseModel):
    """The URL an image content block points at."""

    url: str


class ImageContentBlock(BaseModel):
    """An OpenAI image content block."""

    # A dataset's turn images reach the wire in RequestFuncInput.images, which
    # is attached to the first user message before encoding, or in a multi-turn
    # history's own messages, which carry them so every later turn resends them.
    type: Literal["image_url"] = "image_url"
    image_url: ImageURLDetail


ReasoningField = Literal["reasoning_content", "reasoning"]


class ToolCallFunction(BaseModel):
    """The function a tool call names, with its JSON-encoded arguments."""

    name: str
    arguments: str


class AssistantToolCall(BaseModel):
    """A tool call an assistant turn made, as the chat API returns it."""

    id: str
    type: Literal["function"] = "function"
    function: ToolCallFunction


class ChatMessage(BaseModel):
    """One message in an OpenAI chat request."""

    # role is "user", "assistant", "tool", or "system" in practice. "system"
    # is used by chat-judge today; "tool" answers a replayed tool call.
    # TODO: wire sys_prompt_ratio support with "system" role through the
    # multi-turn path.
    role: str
    # Usually list[TextContentBlock], but not guaranteed: agentic-code passes
    # plain-string content straight through from its dataset. Consumers that
    # index or append to content must handle both shapes.
    content: str | list[TextContentBlock | ImageContentBlock]
    # A replayed assistant turn carries its reasoning and tool calls in their
    # own fields, as the server returned them, so the chat template renders the
    # turn the way the model generated it. Reasoning goes under the key the
    # server used; unset fields stay out of the payload.
    reasoning_content: str | None = None
    reasoning: str | None = None
    tool_calls: list[AssistantToolCall] | None = None
    tool_call_id: str | None = None


@dataclass
class SampledRequest:
    """One sampled request: its prompt, lengths, and images."""

    prompt_formatted: str | list[ChatMessage]
    prompt_len: int
    output_len: int | None
    encoded_images: list[OpenAIImage]
    ignore_eos: bool
    response_format: ResponseFormat | None = None
    # OpenAI-style tool definitions forwarded as the chat-completions ``tools``
    # field. Typed as ``list[dict]`` (not ``ChatCompletionToolUnionParam``) so
    # datasets can pass through whatever shape the server expects; the driver
    # serialises this as-is.
    tools: list[dict[str, Any]] | None = None


@dataclass
class PixelGenerationImageOptions:
    """Image generation options carried by a pixel request."""

    width: int | None = None
    height: int | None = None
    steps: int | None = None
    guidance_scale: float | None = None
    negative_prompt: str | None = None
    seed: int | None = None
    num_frames: int | None = None
    # ``None`` means the default video body (size + num_frames). A schema name
    # selects a backend-specific body; see ``VideoRequestSchema``.
    request_schema: str | None = None
    duration_seconds: int | None = None
    aspect_ratio: str | None = None
    short_edge: int | None = None
    keyframes: str | None = None


@dataclass
class PixelGenerationSampledRequest(SampledRequest):
    """A sampled request for pixel generation.

    prompt_len, output_len, ignore_eos are not used for pixel generation.
    """

    prompt_formatted: str
    prompt_len: int = 0
    output_len: int | None = None
    encoded_images: list[OpenAIImage] = field(default_factory=list)
    ignore_eos: bool = True
    input_image_paths: list[str] = field(default_factory=list)
    image_options: PixelGenerationImageOptions | None = None


MessageSource = Literal["user", "assistant", "system"]

# Which user turn(s) of a multi-turn session an augmentation may act on.
#
# The selector is shared; the unit each augmentation's fraction draws in is
# not. Draw per session when the payload persists into later turns, per turn
# when it does not: images ride in the message history, a response_format is
# per-request. Both survive a warmed session, but differently: the prefix loop
# resends its images, while a "first" response_format is moved onto the first
# turn the driver sends (CENG-1086).
TurnSelector = Literal["first", "last", "every"]


@dataclass
class SessionMessage:
    """One message within a chat session."""

    source: MessageSource
    content: str
    num_tokens: int
    delay_until_next_message: float | None = None
    # An agent-loop round; the wire role is still "user".
    is_agentic: bool = False
    # Any image tokens are already counted in `num_tokens`, so consumers
    # must not add them again.
    images: list[OpenAIImage] = field(default_factory=list)
    # Constrains this turn's response when set. Only a "user" message carries
    # one; an assistant message is replayed history and asks the server for
    # nothing.
    response_format: ResponseFormat | None = None
    # Sent as this turn's chat-completions ``tools`` field. Like
    # ``response_format``, only a "user" message carries one.
    tools: list[dict[str, Any]] | None = None


@dataclass
class ChatSession:
    """A multi-turn chat session."""

    id: int | None
    messages: Sequence[SessionMessage]
    prefix_turns: int = 0

    @property
    def num_turns(self) -> int:
        """Model invocations, agent-loop rounds included: the request count."""
        return sum(1 for m in self.messages if m.source == "user")


@dataclass(frozen=True)
class IndexedChatSession:
    """A chat session with its position in the sampled workload.

    The position keys the session's random draws, so it stays with the
    session when a run reorders the sessions.
    """

    index: int
    session: ChatSession


@dataclass
class RequestSamples:
    """Single-turn samples, with any contexts and images they share."""

    requests: Sequence[SampledRequest]
    shared_contexts: list[SharedContext] = field(default_factory=list)
    # Distinct pool images the requests carry.
    shared_images: list[OpenAIImage] = field(default_factory=list)


@dataclass
class ChatSamples:
    """Chat session samples, with any contexts and images they share."""

    chat_sessions: Sequence[ChatSession]
    shared_contexts: list[SharedContext] = field(default_factory=list)
    # Distinct pool images the sessions carry.
    shared_images: list[OpenAIImage] = field(default_factory=list)

    def indexed_sessions(self) -> list[IndexedChatSession]:
        """Returns each session paired with its position in the sample."""
        return [
            IndexedChatSession(i, s) for i, s in enumerate(self.chat_sessions)
        ]


Samples = RequestSamples | ChatSamples


def estimate_num_tokens(tokenizer: PreTrainedTokenizerBase, text: str) -> int:
    """Counts ``text``'s tokens, adding no special tokens."""
    return len(tokenizer.encode(text, add_special_tokens=False))


def build_chat_message(
    source: MessageSource,
    prompt: str,
    tokenizer: PreTrainedTokenizerBase,
    num_tokens: int | None = None,
    delay_until_next_message: float | None = None,
) -> SessionMessage:
    """Builds a session message from a prompt and its token count."""
    return SessionMessage(
        source,
        prompt,
        num_tokens or estimate_num_tokens(tokenizer, prompt),
        delay_until_next_message,
    )


def encode_image(img: Image.Image) -> OpenAIImage:
    """Convert the given PIL.Image.Image to JPEG and encode in base64.

    Returns an openai API image_url content entry with the encoded string.
    """
    img_buffer = BytesIO()
    # Drop alpha channel and convert to jpeg
    img.convert("RGB").save(img_buffer, format="JPEG")
    # Encode in base64 and convert to str
    img_base64 = base64.b64encode(img_buffer.getvalue()).decode("utf-8")
    # return openai-api dict
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/jpeg;base64,{img_base64}"},
    }


def encode_image_from_file_path(file_path: str) -> OpenAIImage:
    """Read an image file as raw bytes and encode in base64.

    Preserves the exact original file data, with no transformations, and
    determines the MIME type from the file extension.

    Args:
        file_path: Path to the image file

    Returns:
        OpenAI API image_url content entry with the encoded string

    Raises:
        ValueError: If the file extension is not supported
        FileNotFoundError: If the file does not exist
    """
    extension_to_mime = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }

    # Check if extension is supported
    _, ext = os.path.splitext(file_path.lower())
    if ext not in extension_to_mime:
        supported_exts = ", ".join(extension_to_mime.keys())
        raise ValueError(
            f"Unsupported image file extension '{ext}'. "
            f"Supported extensions: {supported_exts}"
        )

    # Base64 encode file bytes
    with open(file_path, "rb") as f:
        image_bytes = f.read()

    img_base64 = base64.b64encode(image_bytes).decode("utf-8")

    return {
        "type": "image_url",
        "image_url": {
            "url": f"data:{extension_to_mime[ext]};base64,{img_base64}"
        },
    }
