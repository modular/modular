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

The Rust worker plans a chat request's constraints and reads Mach's generated
tokens with the FormatSpec document of the pipeline artifact the Mach worker
boots, as the orchestrator in front of Mach plans and reads them. One plan
gives the engine its grammar and the parser its seed. The worker exists only
in a build with the Mach engine.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterable, AsyncIterator
from pathlib import Path
from typing import TypedDict

from max._artifact.value_types import ARTIFACT_FILE_NAME
from max.experimental.cascade.core import Worker, worker_method
from max.experimental.cascade.interfaces.gen_ai import (
    GenAIChunk,
    GenAITextChunk,
)
from max.experimental.cascade.workers.model_worker import TokenStreamItem
from max.experimental.cascade.workers.tokenizer_worker import Int32Array
from max.pipelines.sampling import ToolCallPolicy


def carries_format_spec(artifact: Path) -> bool:
    """Whether the pipeline *artifact* holds a FormatSpec document."""
    sections = json.loads((artifact / ARTIFACT_FILE_NAME).read_text())
    return "format_spec" in sections


class FormatPlan(TypedDict):
    """What :py:meth:`FormatSpecParser.plan` returns."""

    grammar: str | None
    """The grammar wire frame the engine enforces, or ``None`` for none."""

    parser: str
    """What :py:meth:`FormatSpecParser.parse_stream` opens the response's
    parser from, opaque to Python."""


def _value(policy: ToolCallPolicy | None) -> str | None:
    return policy.value if policy is not None else None


def _policy(value: object) -> ToolCallPolicy | None:
    assert value is None or isinstance(value, str)
    return ToolCallPolicy(value) if value is not None else None


class FormatSpecParser(Worker):
    """Interface mirror of the registered Rust ``FormatSpecParser``."""

    def __init__(
        self,
        model: str,
        artifact: Path,
        tool_call_policy: ToolCallPolicy | None,
        response_format_policy: ToolCallPolicy | None,
    ) -> None:
        """Names the worker's model and artifact.

        Args:
            model: The model whose tokenizer the artifact names.
            artifact: The pipeline artifact holding the FormatSpec document.
            tool_call_policy: The server's ``--tool-call-policy``, which every
                request is planned under, or ``None`` for the document's
                default.
            response_format_policy: The server's ``--response-format-policy``,
                which every ``response_format`` is planned under, or ``None``
                for ``default_strict_true_and_reject_unsupported``.
        """
        super().__init__(deploy_hints=["rust"])
        self.model = model
        self.artifact = artifact
        self.tool_call_policy = tool_call_policy
        self.response_format_policy = response_format_policy

    def __getstate__(self) -> dict[str, object]:
        """Returns the constructor args, which the Rust constructor reads."""
        return {
            "model": self.model,
            "artifact_path": str(self.artifact),
            "tool_call_policy": _value(self.tool_call_policy),
            "response_format_policy": _value(self.response_format_policy),
        }

    def __setstate__(self, state: dict[str, object]) -> None:
        """Rebuilds from :py:meth:`__getstate__` so unpickling runs ``__init__``."""
        model, artifact = state["model"], state["artifact_path"]
        assert isinstance(model, str) and isinstance(artifact, str)
        FormatSpecParser.__init__(
            self,
            model,
            Path(artifact),
            _policy(state["tool_call_policy"]),
            _policy(state["response_format_policy"]),
        )

    @worker_method()
    async def plan(self, request: str, prompt: Int32Array) -> FormatPlan:
        """Plans a chat request's grammar and output parser.

        Args:
            request: :py:attr:`GenAIRequest.constraints_json`.
            prompt: The rendered prompt's token ids. Its tail tells the plan
                whether the response starts inside reasoning, which the
                grammar lets close before the answer.

        Raises:
            InvalidRequestError: If the request asks for a constraint the
                grammar cannot hold. Its ``param`` names the field.
        """
        raise NotImplementedError("implemented by the Rust FormatSpecParser")

    @worker_method()
    async def parse_stream(
        self,
        token_iter: AsyncIterable[TokenStreamItem],
        prompt: Int32Array,
        parser: str,
    ) -> AsyncIterator[GenAIChunk]:
        """Parses generated token ids into reasoning, text and tool calls.

        The stream's metadata packet passes through as it is.

        Args:
            token_iter: The model worker's stream.
            prompt: The rendered prompt's token ids.
            parser: The plan's :py:attr:`FormatPlan.parser`.
        """
        raise NotImplementedError("implemented by the Rust FormatSpecParser")
        # yield marks this as an async generator so it dispatches as a stream
        yield GenAITextChunk(text="")
