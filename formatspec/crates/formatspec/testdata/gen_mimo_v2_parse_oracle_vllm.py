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
"""Record what vLLM's MiMo parsers make of every case in `mimo_v2_parse_cases`.

Also records `pieces`, the decoded text of each generated token, which is what
the orchestrator feeds the parser one at a time. Put a vLLM checkout on the
path; the tokenizer comes from the Hugging Face cache or the Hub:

    PYTHONPATH=~/repos/external/vllm python gen_mimo_v2_parse_oracle_vllm.py
"""

from __future__ import annotations

from pathlib import Path

import vllm
from mimo_v2_parse_cases import REPO, TOOLS, Case, kwargs_for, record
from parse_oracle_common import normalize
from transformers import AutoTokenizer, PreTrainedTokenizerBase
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
)
from vllm.parser.abstract_parser import Parser
from vllm.parser.parser_manager import ParserManager

PROMPT = [{"role": "user", "content": "hi"}]


def token_pieces(
    tok: PreTrainedTokenizerBase, text: str
) -> tuple[list[int], list[str]]:
    """The generation's token ids and each one's increment of decoded text."""
    ids = tok.encode(text, add_special_tokens=False)
    pieces, previous = [], ""
    for i in range(len(ids)):
        decoded = tok.decode(ids[: i + 1], skip_special_tokens=True)
        pieces.append(decoded[len(previous) :])
        previous = decoded
    assert "".join(pieces) == text, f"{text!r} does not round-trip"
    return ids, pieces


def check_template_render(tok: PreTrainedTokenizerBase, case: Case) -> None:
    """Refuses a case whose generation is not the template's render of its turn."""
    turn = case.get("template_turn")
    if turn is None:
        return
    tools = TOOLS[case["tools"]] if case["tools"] else None
    kwargs = kwargs_for(case["enable_thinking"]) or {}
    assistant = {
        "role": "assistant",
        "content": "",
        "reasoning_content": turn["reasoning_content"],
        "tool_calls": [
            {"type": "function", "function": call}
            for call in turn["tool_calls"]
        ],
    }
    prompt = tok.apply_chat_template(
        PROMPT,
        tools=tools,
        add_generation_prompt=True,
        tokenize=False,
        **kwargs,
    )
    rendered = tok.apply_chat_template(
        [*PROMPT, assistant], tools=tools, tokenize=False, **kwargs
    )
    assert rendered == prompt + case["output"] + "<|im_end|>", (
        f"{case['name']}: the template renders {rendered[len(prompt) :]!r}"
    )


def parse_case(
    tok: PreTrainedTokenizerBase, parser_cls: type[Parser], case: Case
) -> None:
    """Parses one case whole and token by token, as vLLM's server would."""
    ids, pieces = token_pieces(tok, case["output"])
    case["pieces"] = pieces
    kwargs = kwargs_for(case["enable_thinking"])
    tools = TOOLS[case["tools"]] if case["tools"] else None
    request = ChatCompletionRequest(
        model=REPO, messages=PROMPT, tools=tools, chat_template_kwargs=kwargs
    )
    # The server hands the streaming parser the rendered prompt, whose tail
    # decides whether reasoning is already closed (`<think></think>` when off).
    prompt = tok.apply_chat_template(
        PROMPT,
        tools=tools,
        add_generation_prompt=True,
        tokenize=True,
        **(kwargs or {}),
    )
    prompt_ids = list(
        prompt["input_ids"] if hasattr(prompt, "keys") else prompt
    )
    parsers = [
        parser_cls(
            tok,
            request.tools,
            chat_template_kwargs=kwargs or {},
            model_config=None,
        )
        for _ in range(2)
    ]

    reasoning, content, calls = parsers[0].parse(
        case["output"],
        request,
        enable_auto_tools=True,
        model_output_token_ids=ids,
    )
    case["vllm"] = normalize(
        reasoning, content, [(c.name, c.arguments) for c in calls or []]
    )

    r, c, deltas = "", "", {}
    for i, (piece, token) in enumerate(zip(pieces, ids, strict=True)):
        delta = parsers[1].parse_delta(
            piece,
            [token],
            request,
            prompt_token_ids=prompt_ids,
            finished=i == len(ids) - 1,
        )
        if delta is None:
            continue
        r += delta.reasoning or ""
        c += delta.content or ""
        for tc in delta.tool_calls or []:
            name, args = deltas.get(tc.index, ("", ""))
            if tc.function is not None:
                name += tc.function.name or ""
                args += tc.function.arguments or ""
            deltas[tc.index] = (name, args)
    case["vllm_stream"] = normalize(r, c, [deltas[k] for k in sorted(deltas)])


def run(cases: list[Case]) -> None:
    """Parses every case with vLLM's `mimo` reasoning and tool parsers."""
    tok = AutoTokenizer.from_pretrained(REPO, trust_remote_code=False)
    parser_cls = ParserManager.get_parser(
        tool_parser_name="mimo",
        reasoning_parser_name="mimo",
        enable_auto_tools=True,
    )
    assert parser_cls is not None, "vLLM registers the `mimo` parsers"
    for case in cases:
        check_template_render(tok, case)
        parse_case(tok, parser_cls, case)


if __name__ == "__main__":
    record(
        "vllm", Path(vllm.__file__).resolve().parent, run, needs_pieces=False
    )
