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
"""Cascade :py:class:`Worker` interface for the Rust ``FormatSpecParser``.

The Rust worker reads Mach's generated tokens with the FormatSpec document of
the pipeline artifact the Mach worker boots, the parser the orchestrator in
front of Mach uses. It exists only in a build with the Mach engine.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterable, AsyncIterator
from pathlib import Path

from max._artifact.value_types import ARTIFACT_FILE_NAME
from max.experimental.cascade.core import Worker, worker_method
from max.experimental.cascade.interfaces.gen_ai import (
    GenAIChunk,
    GenAITextChunk,
)
from max.experimental.cascade.workers.tokenizer_worker import Int32Array


def carries_format_spec(artifact: Path) -> bool:
    """Whether the pipeline *artifact* holds a FormatSpec document."""
    sections = json.loads((artifact / ARTIFACT_FILE_NAME).read_text())
    return "format_spec" in sections


class FormatSpecParser(Worker):
    """Interface mirror of the registered Rust ``FormatSpecParser``."""

    def __init__(self, model: str, artifact: Path) -> None:
        super().__init__(deploy_hints=["rust"])
        self.model = model
        self.artifact = artifact

    def __getstate__(self) -> dict[str, object]:
        """Returns the constructor args, which the Rust constructor reads."""
        return {"model": self.model, "artifact_path": str(self.artifact)}

    def __setstate__(self, state: dict[str, object]) -> None:
        """Rebuilds from :py:meth:`__getstate__` so unpickling runs ``__init__``."""
        model, artifact = state["model"], state["artifact_path"]
        assert isinstance(model, str) and isinstance(artifact, str)
        FormatSpecParser.__init__(self, model, Path(artifact))

    @worker_method()
    async def parse_stream(
        self,
        token_iter: AsyncIterable[Int32Array],
        prompt: Int32Array,
        tools: str,
        tool_choice: str,
        stop: list[str],
    ) -> AsyncIterator[GenAIChunk]:
        """Parses generated token ids into reasoning, text and tool calls.

        Args:
            token_iter: The model worker's generated token ids.
            prompt: The rendered prompt's token ids. Its tail tells the
                parser whether the response starts inside reasoning.
            tools: The request's tools, as the OpenAI JSON array.
            tool_choice: ``"auto"`` or ``"none"``. Under ``"none"`` a call
                the model writes is dropped rather than returned as text.
            stop: Strings that end the content, which is cut before them.
        """
        raise NotImplementedError("implemented by the Rust FormatSpecParser")
        # yield marks this as an async generator so it dispatches as a stream
        yield GenAITextChunk(text="")
