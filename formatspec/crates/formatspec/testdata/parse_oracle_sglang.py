# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""How the SGLang oracle scripts stream tool-call deltas, for any detector."""

from __future__ import annotations

from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.function_call.core_types import ToolCallItem
from sglang.srt.function_call.function_call_parser import FunctionCallParser


class StreamedCalls:
    """Accumulates one stream's tool-call deltas by call index."""

    def __init__(self, tools: list[Tool] | None, detector: str) -> None:
        self.parser = FunctionCallParser(tools, detector) if tools else None
        self.deltas: dict[int, tuple[str, str]] = {}

    def add(self, items: list[ToolCallItem]) -> None:
        for item in items:
            name, args = self.deltas.get(item.tool_index, ("", ""))
            self.deltas[item.tool_index] = (
                name + (item.name or ""),
                args + (item.parameters or ""),
            )

    def feed(self, text: str) -> str:
        """The content `text` leaves once the tool parser has read it."""
        if self.parser is None or not text:
            return text
        out, items = self.parser.parse_stream_chunk(text)
        self.add(items)
        return out

    def finish(self) -> str:
        """The content the tool parser still holds when the stream ends."""
        if self.parser is None:
            return ""
        out, items = self.parser.parse_stream_end()
        self.add(items)
        return out or ""

    def calls(self) -> list[tuple[str, str]]:
        return [self.deltas[k] for k in sorted(self.deltas)]
