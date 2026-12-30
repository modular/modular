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
"""Record what SGLang's MiMo parsers make of every case in `mimo_v2_parse_cases`.

Streams the token pieces the vLLM run recorded, so run that first. Put an
SGLang checkout's `python/` directory on the path:

    PYTHONPATH=~/external-llm-servers/sglang/python \
        python gen_mimo_v2_parse_oracle_sglang.py
"""

from __future__ import annotations

from pathlib import Path

import sglang
from mimo_v2_parse_cases import REPO, TOOLS, Case, kwargs_for, record
from parse_oracle_common import normalize
from parse_oracle_sglang import StreamedCalls
from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest, Tool
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.parser.reasoning_parser import ReasoningParser


def parse_case(case: Case) -> None:
    """Parses one case whole and token by token, as SGLang's server would."""
    tools = [Tool(**t) for t in TOOLS[case["tools"]]] if case["tools"] else None
    kwargs = kwargs_for(case["enable_thinking"])
    request = ChatCompletionRequest(
        model=REPO,
        messages=[{"role": "user", "content": "hi"}],
        tools=tools,
        chat_template_kwargs=kwargs,
    )
    # serving_chat's `_get_reasoning_from_request` for the `mimo` detector
    # (`explicit_enable_thinking`): template detection finds no toggle in this
    # template, so only an explicit `true` forces reasoning.
    force = bool(kwargs and kwargs.get("enable_thinking") is True)
    whole, streaming = (
        ReasoningParser(
            model_type="mimo",
            stream_reasoning=stream_reasoning,
            force_reasoning=force,
            request=request,
            tool_call_parser_active=tools is not None,
        )
        for stream_reasoning in (False, True)
    )

    reasoning, normal = whole.parse_non_stream(case["output"])
    calls: list[tuple[str, str]] = []
    if tools:
        normal, items = FunctionCallParser(tools, "mimo").parse_non_stream(
            normal or ""
        )
        calls = [(item.name, item.parameters) for item in items]
    case["sglang"] = normalize(reasoning, normal, calls)

    streamed = StreamedCalls(tools, "mimo")
    r, c = "", ""
    for piece in case["pieces"]:
        dr, dn = streaming.parse_stream_chunk(piece)
        r += dr or ""
        c += streamed.feed(dn or "")
    dr, dn = streaming.parse_stream_end()
    r += dr or ""
    c += streamed.feed(dn or "")
    c += streamed.finish()
    case["sglang_stream"] = normalize(r, c, streamed.calls())


def run(cases: list[Case]) -> None:
    """Parses every case with SGLang's `mimo` reasoning and tool parsers."""
    for case in cases:
        parse_case(case)


if __name__ == "__main__":
    record(
        "sglang", Path(sglang.__file__).resolve().parent, run, needs_pieces=True
    )
