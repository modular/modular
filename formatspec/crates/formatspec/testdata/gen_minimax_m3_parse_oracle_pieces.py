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
"""Record the token ids and decoded pieces of every MiniMax-M3 parse case.

A piece is one generated token's increment of decoded text, which is what a
host feeds a streaming parser. Also checks that each case with a
`template_turn` is the chat template's own render of that turn, so the
generations are ones the model was trained to write. Needs `transformers` and
the checkpoint's tokenizer files in the Hugging Face cache:

    HF_HUB_OFFLINE=1 python gen_minimax_m3_parse_oracle_pieces.py
"""

from __future__ import annotations

import transformers
from minimax_m3_parse_cases import EOS, REPO, TOOLS, Case, kwargs_for, record
from transformers import AutoTokenizer, PreTrainedTokenizerBase

PROMPT = [{"role": "user", "content": "hi"}]


def token_pieces(
    tok: PreTrainedTokenizerBase, text: str
) -> tuple[list[int], list[str]]:
    """The generation's token ids and each one's increment of decoded text."""
    ids = tok.encode(text, add_special_tokens=False)
    pieces, previous = [], ""
    for i in range(len(ids)):
        decoded = tok.decode(ids[: i + 1], skip_special_tokens=False)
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
    kwargs = kwargs_for(case["thinking_mode"]) or {}
    assistant = {
        "role": "assistant",
        "content": turn["content"],
        "reasoning_content": turn["reasoning_content"],
        "tool_calls": [
            {"type": "function", "function": call}
            for call in turn["tool_calls"]
        ],
    }
    rendered = tok.apply_chat_template(
        [*PROMPT, assistant], tools=tools, tokenize=False, **kwargs
    )
    # The template writes `]~b]ai\n` then the turn; the generation starts
    # after any marker the generation prompt prefilled.
    turn_text = rendered.split("]~b]ai\n")[-1]
    generated = case["output"]
    prefill = {"enabled": "<mm:think>", "disabled": "</mm:think>"}.get(
        case["thinking_mode"] or "", ""
    )
    assert turn_text == prefill + generated + EOS + "\n", (
        f"{case['name']}: the template renders {turn_text!r}"
    )


def run(cases: list[Case]) -> None:
    tok = AutoTokenizer.from_pretrained(REPO)
    for case in cases:
        check_template_render(tok, case)
        token_ids, pieces = token_pieces(tok, case["output"])
        if (case.get("token_ids"), case.get("pieces")) != (token_ids, pieces):
            # The streamed readings were fed the old pieces.
            case.pop("vllm_stream", None)
            case.pop("sglang_stream", None)
        case["token_ids"], case["pieces"] = token_ids, pieces


if __name__ == "__main__":
    record("pieces", f"transformers {transformers.__version__}", run)
