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
"""Record what vLLM's `beam` parsers read from every case in `beam_parse_cases`.

`--reasoning-parser beam --tool-call-parser beam` select vLLM's
response-template parser, which reads an output with `_ResponseStream` over
the checkpoint's `response_template`; this script runs that class on each
whole output, with tool parsing on exactly when the case declares tools. It
also records `pieces`: the text each generated token adds as an incremental
detokenizer releases it, and a terminator token as its id, which is what the
orchestrator feeds the parser.

Put a vLLM checkout on the path; the tokenizer comes from the Hugging Face
cache or the Hub, or from `--tokenizer DIR`:

    PYTHONPATH=~/repos/external/vllm python gen_beam_parse_oracle_vllm.py

vLLM 0.33.0 reproduces the fixture. 0.32 does not: it neither completes a
close the output stopped in nor reads `3.0` as an integer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import beam_parse_cases as corpus
from tokenizers.decoders import DecodeStream
from transformers import PreTrainedTokenizerFast
from vllm.parser import response_template

FIXTURE = Path(__file__).resolve().parent / "beam_parse_oracle.json"
PROMPT = "<|start|>user<|message|>hi<|end|><|start|>assistant"
TERMINATORS = ("<|return|>", "<|call|>")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", default=corpus.REPO)
    args = parser.parse_args()
    tok = PreTrainedTokenizerFast.from_pretrained(args.tokenizer)
    template = response_template._serving_template(
        None, tok.init_kwargs["response_template"]
    )
    terminator_ids = {tok.convert_tokens_to_ids(t): t for t in TERMINATORS}

    def render_turn(reasoning: str, calls: corpus.Calls) -> str:
        user = "<|start|>user<|message|>do it<|end|>"
        messages = [
            {"role": "user", "content": "do it"},
            {
                "role": "assistant",
                "reasoning_content": reasoning,
                "tool_calls": [
                    {
                        "id": f"call_{i}",
                        "type": "function",
                        "function": {"name": n, "arguments": a},
                    }
                    for i, (n, a) in enumerate(calls)
                ],
            },
        ]
        text = tok.apply_chat_template(
            messages, tools=corpus.TOOLS["beam"], tokenize=False
        )
        turn = text[text.rindex(user) + len(user) :]
        assert turn.startswith("<|start|>assistant") and turn.endswith(
            "<|call|>"
        )
        return turn[len("<|start|>assistant") : -len("<|call|>")]

    def pieces(text: str, eos: str | None) -> list[str | dict[str, int]] | None:
        stream = DecodeStream(skip_special_tokens=True)
        out: list[str | dict[str, int]] = []
        for token in tok.encode(text, add_special_tokens=False):
            piece = stream.step(tok._tokenizer, token) or ""
            out.append({"id": token} if token in terminator_ids else piece)
        if "".join(p for p in out if isinstance(p, str)) != text.replace(
            "<|return|>", ""
        ):
            return None
        if eos:
            out.append({"id": tok.convert_tokens_to_ids(eos)})
        return out

    def read(case: corpus.Case) -> dict[str, object]:
        tools = corpus.TOOLS[case["tools"]] if case["tools"] else None
        stream = response_template._ResponseStream(
            template,
            prefix=PROMPT + (corpus.R if case["reasoning_active"] else ""),
            tools=response_template._as_tool_dicts(tools),
            parse_reasoning=True,
            include_reasoning=True,
            parse_tools=tools is not None,
            new_tool_call_id=lambda name: name,
        )
        delta = stream.feed(case["text"], finished=True)
        calls = delta.tool_calls if delta else []
        return {
            "reasoning": (delta.reasoning if delta else None) or "",
            "content": (delta.content if delta else None) or "",
            "tool_calls": [
                [c.function.name, c.function.arguments] for c in calls
            ],
        }

    rows = []
    for case in corpus.cases(render_turn):
        recorded = pieces(case["text"], case["eos"])
        assert recorded is not None, f"{case['id']} does not round-trip"
        rows.append(
            {
                "id": case["id"],
                "pieces": recorded,
                "tools": case["tools"],
                "reasoning_active": case["reasoning_active"],
                "expect": read(case),
            }
        )
    header = {
        "source": "vLLM's beam reasoning and tool parsers, whole output; "
        "regenerate with gen_beam_parse_oracle_vllm.py",
        "tools": corpus.TOOLS,
    }
    # One case per line, so a regenerated fixture diffs by case.
    head = json.dumps(header, ensure_ascii=False, indent=1)[:-2]
    lines = ",\n".join("  " + json.dumps(r, ensure_ascii=False) for r in rows)
    FIXTURE.write_text(f'{head},\n "cases": [\n{lines}\n ]\n}}\n')
    print(f"{FIXTURE.name}: {len(rows)} cases")


if __name__ == "__main__":
    main()
