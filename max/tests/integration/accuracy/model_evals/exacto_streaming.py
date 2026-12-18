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
"""A streaming ``openai-api`` model provider for Inspect.

Inspect's OpenAI-compatible provider never streams. OpenRouter's benchmark
harness always does, so a provider sees streamed requests from it. Streaming
also keeps bytes flowing during a long answer: a non-streaming request is silent
until it finishes, so a proxy idle timeout on the path would cut a long
reasoning chain or a repetition loop and Inspect would re-sample it instead of
scoring it.

``openai-stream/<service>/<model>`` behaves like ``openai-api/<service>/<model>``
(same ``<SERVICE>_BASE_URL`` / ``<SERVICE>_API_KEY`` lookup), except that it
streams the completion and assembles the chunks into the ``ChatCompletion``
Inspect already parses. ``openai-chat`` is ``openai-api`` without streaming.

Both send a video by URL: they rewrite the marker parts of
:mod:`exacto_media` into ``video_url`` parts, which Inspect cannot express.

Runs only inside the harness venv; importing this module registers the provider.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import exacto_media
import httpx
from inspect_ai.model import GenerateConfig, modelapi
from inspect_ai.model._providers.openai_compatible import OpenAICompatibleAPI
from openai.types.chat import ChatCompletion

logger = logging.getLogger(__name__)


class IncompleteStreamError(Exception):
    """The stream closed before the server sent a finish_reason."""


class OpenAIChatAPI(OpenAICompatibleAPI):
    #: Lets a task that sends video refuse a provider that would send the
    #: marker as text, which would score the model without the video.
    expands_video_url_markers = True

    async def _generate_completion(
        self, request: dict[str, Any], config: GenerateConfig
    ) -> ChatCompletion:
        exacto_media.expand_video_url_markers(request["messages"])
        return await super()._generate_completion(request, config)


class OpenAIStreamingAPI(OpenAIChatAPI):
    async def _generate_completion(
        self, request: dict[str, Any], config: GenerateConfig
    ) -> ChatCompletion:
        exacto_media.expand_video_url_markers(request["messages"])
        stream = await self.client.chat.completions.create(
            **request, stream=True, stream_options={"include_usage": True}
        )
        completion_id = ""
        model = self.service_model_name()
        created = int(time.time())
        content: list[str] = []
        reasoning: list[str] = []
        finish_reason: str | None = None
        usage: dict[str, Any] | None = None
        stray_tool_call = False
        async for chunk in stream:
            completion_id = chunk.id or completion_id
            model = chunk.model or model
            created = chunk.created or created
            if chunk.usage is not None:
                usage = chunk.usage.model_dump()
            for choice in chunk.choices:
                delta = choice.delta.model_dump()
                if delta.get("content"):
                    content.append(delta["content"])
                # MAX streams "reasoning"; other servers use "reasoning_content".
                piece = delta.get("reasoning") or delta.get("reasoning_content")
                if piece:
                    reasoning.append(piece)
                if delta.get("tool_calls"):
                    if request.get("tools"):
                        raise NotImplementedError(
                            "openai-stream does not assemble streamed tool calls"
                        )
                    # A request that offers no tools has none to call, but a
                    # server's tool parser can still find a call in the text.
                    # The sample is scored on its text, as a provider that
                    # ignores the call would score it, and the run goes on.
                    stray_tool_call = True
                finish_reason = choice.finish_reason or finish_reason

        # A stream cut mid-generation looks like a short, finished answer
        # unless it is rejected here.
        if finish_reason is None:
            raise IncompleteStreamError(
                f"stream {completion_id or '<no id>'} closed after "
                f"{len(content)} content and {len(reasoning)} reasoning chunks "
                "without a finish_reason"
            )

        if stray_tool_call:
            logger.warning(
                "stream %s returned a tool call to a request with no tools;"
                " scoring its text only",
                completion_id or "<no id>",
            )
        message: dict[str, Any] = {
            "role": "assistant",
            "content": "".join(content),
        }
        if reasoning:
            message["reasoning_content"] = "".join(reasoning)
        return ChatCompletion.model_validate(
            {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": usage,
            }
        )

    def should_retry(self, ex: BaseException) -> bool:
        # A connection dropped mid-stream surfaces as a raw httpx error rather
        # than the openai SDK's APIConnectionError.
        if isinstance(ex, (IncompleteStreamError, httpx.TransportError)):
            return True
        return super().should_retry(ex)


@modelapi(name="openai-stream")
def openai_stream() -> type[OpenAIStreamingAPI]:
    return OpenAIStreamingAPI


@modelapi(name="openai-chat")
def openai_chat() -> type[OpenAIChatAPI]:
    return OpenAIChatAPI
