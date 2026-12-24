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
"""Cascade :py:class:`TokenizerWorker` interface for the Rust ``RustTokenizer``.

The Rust worker tokenizes and detokenizes on the ``RustRuntime`` pool, as the
orchestrator in front of Mach does, so nothing tokenizes on the event loop. A
model worker's token stream from the same runtime reaches
:py:meth:`RustTokenizer.decode_stream` as a Rust handle, with no Python pump.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterable, AsyncIterator
from pathlib import Path

from max._artifact.value_types import ARTIFACT_FILE_NAME
from max.experimental.cascade.core import worker_method
from max.experimental.cascade.interfaces.gen_ai import (
    ChatMessage,
    GenAIStreamMetadata,
    GenAITool,
    RawTextChunk,
)
from max.experimental.cascade.rust_runtime.local_rust_runtime_core import (
    has_fast_path,
    universal_verified,
)
from max.experimental.cascade.workers.model_worker import TokenStreamItem
from max.experimental.cascade.workers.tokenizer_worker import (
    Int32Array,
    TokenizerWorker,
)
from max.pipelines.sampling import ToolCallPolicy


def serves(model_path: str, artifact: Path | None = None) -> bool:
    """Whether the Rust tokenizer tokenizes *model_path*.

    Picks as the orchestrator does, for the fast paths, and only for a model
    served from a pipeline *artifact*, which carries what the tokenizer
    needs: one whose ``tokenizer`` section names a family, or names none for
    a model name the crate routes to one of its native fast paths. The
    section pins the checkpoint files to the served revision, so a model
    served without one, without an artifact, or left to the crate's
    Universal tokenizer uses Hugging Face instead: the crate would otherwise
    read whatever revision the Hugging Face cache holds, and Universal
    refuses chat templates Hugging Face renders, such as Nemotron 3.5
    Lightning's. A checkpoint whose Universal tokenizer matches Hugging
    Face's (:func:`universal_verified`) also takes the Rust tokenizer, from
    an artifact whose section leaves it to Universal.

    Read straight from ``artifact.json``, as the orchestrator reads it: the
    full deserializer checksums every file and requires the weights to be
    cached, which the tokenizer needs neither of.
    """
    if artifact is None:
        return False
    sections = json.loads((artifact / ARTIFACT_FILE_NAME).read_text())
    section = sections.get("tokenizer")
    if not isinstance(section, dict):
        return False
    family = section.get("family")
    if family not in (None, "universal"):
        return True
    return universal_verified(model_path) or (
        family is None and has_fast_path(model_path)
    )


def _policy(value: object) -> ToolCallPolicy | None:
    assert value is None or isinstance(value, str)
    return ToolCallPolicy(value) if value is not None else None


class RustTokenizer(TokenizerWorker):
    """Interface mirror of the registered Rust ``RustTokenizer``.

    The context limit comes from the model worker, not the tokenizer.
    """

    def __init__(
        self,
        model_path: str,
        tool_call_policy: ToolCallPolicy | None = None,
        artifact: Path | None = None,
    ) -> None:
        """Names the model and the artifact whose tokenizer the worker builds.

        Args:
            model_path: The model whose tokenizer the worker builds.
            tool_call_policy: The server's ``--tool-call-policy``, which
                resolves each tool's ``strict`` before the template sees it.
            artifact: The pipeline artifact the model is served from. Its
                ``tokenizer`` section names the family, flavor, chat templates
                and checkpoint files, as the orchestrator reads them. ``None``
                builds the tokenizer *model_path*'s name picks.
        """
        super().__init__(deploy_hints=["rust"])
        self.model_path = model_path
        self.tool_call_policy = tool_call_policy
        self.artifact = artifact
        # Set by the Rust runtime once the worker stops serving: a chat encode
        # panicked, so the server shuts down with it.
        self.closed = asyncio.Event()

    def __getstate__(self) -> dict[str, object]:
        """Returns the constructor args, which the Rust constructor reads."""
        return {
            "model": self.model_path,
            "artifact_path": None
            if self.artifact is None
            else str(self.artifact),
            "tool_call_policy": None
            if self.tool_call_policy is None
            else self.tool_call_policy.value,
        }

    def __setstate__(self, state: dict[str, object]) -> None:
        """Rebuilds from :py:meth:`__getstate__` so unpickling runs ``__init__``."""
        model, artifact = state["model"], state["artifact_path"]
        assert isinstance(model, str)
        assert artifact is None or isinstance(artifact, str)
        RustTokenizer.__init__(
            self,
            model,
            _policy(state["tool_call_policy"]),
            None if artifact is None else Path(artifact),
        )

    @worker_method()
    async def encode(
        self,
        messages: list[ChatMessage],
        chat_template_kwargs: dict[str, object] | None,
    ) -> Int32Array:
        """Tokenizes a conversation through the chat template.

        An image renders as the chat template's image placeholder, which the
        Mach model worker expands.

        Raises:
            InvalidRequestError: If *chat_template_kwargs* sets a variable the
                server sets itself, the template refuses the request, or a
                tool message carries an image.
        """
        raise NotImplementedError("implemented by the Rust RustTokenizer")

    @worker_method()
    async def encode_with_tools(
        self,
        messages: list[ChatMessage],
        tools: list[GenAITool],
        chat_template_kwargs: dict[str, object] | None,
    ) -> Int32Array:
        """Tokenizes a conversation with the request's tool definitions."""
        raise NotImplementedError("implemented by the Rust RustTokenizer")

    @worker_method()
    async def encode_prompt(self, prompt: str) -> Int32Array:
        """Tokenizes a raw completion prompt, with no chat template.

        Adds the special tokens the checkpoint's post-processor adds, as the
        standard server's legacy ``/v1/completions`` path does.
        """
        raise NotImplementedError("implemented by the Rust RustTokenizer")

    @worker_method()
    async def decode(
        self, tokens: Int32Array, skip_special_tokens: bool
    ) -> str:
        """Decodes token ids into text in one shot."""
        raise NotImplementedError("implemented by the Rust RustTokenizer")

    @worker_method()
    async def decode_stream(
        self,
        token_iter: AsyncIterable[TokenStreamItem],
        skipped_special_ids: list[int] | None,
    ) -> AsyncIterator[RawTextChunk | GenAIStreamMetadata]:
        """Detokenizes a stream of token-id chunks into incremental text.

        ``None`` drops every special token from the text. A list drops only
        those ids, so a special token a parser reads keeps its text. A
        :class:`GenAIStreamMetadata` passes through as it is.
        """
        raise NotImplementedError("implemented by the Rust RustTokenizer")
        # yield marks this as an async generator so it dispatches as a stream
        yield RawTextChunk(text="")
