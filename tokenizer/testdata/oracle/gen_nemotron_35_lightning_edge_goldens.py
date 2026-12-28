#!/usr/bin/env python3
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
"""Generate the committed Nemotron-3.5-Lightning edge-case goldens.

The goldens carry HF's expected token ids, so the `Family::Nemotron35Lightning`
fast path is guarded offline on every presubmit: its vocab is compiled in,
and `crates/tokenizer-models/src/nemotron_35_lightning.rs` replays every case
through it.

Cases target what is specific to this checkpoint:
- the pre-tokenizer: o200k_base's case-split letter bracket with the trailing
  `/` in the punct run, but no contractions and a single-digit cap. So every
  digit is its own piece and `don't` splits into `don` + `'t` (where the full
  o200k pattern keeps the contraction glued onto the word).
- no normalizer (`normalizer: null`: NFD stays NFD) and the 1000 added tokens (6 `special: false` markers +
  994 `<SPECIAL_n>` placeholders that the template never emits), so the
  per-token encoding of the markers lands exactly on ids 10..=17.
- the chat template: `<|im_start|>{role}\n` per turn, no newline between turns,
  thinking on by default (`<|im_start|>assistant\n<think>\n`) or off
  (`<|im_start|>assistant\n<think></think>`), tool calls spelled as
  `<function name>...</function>` inside `<tool_call>...</tool_call>`, tools
  rendered as a system `<tools>` block guarded by `tools is iterable`.

Regenerate (needs `transformers` + network or a warm HF cache):
    python gen_nemotron_35_lightning_edge_goldens.py
"""
from __future__ import annotations
import argparse
import json
import sys
import unicodedata
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hf_oracle import normalize_tool_call_arguments  # noqa: E402

DEFAULT_REPO = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
DEFAULT_OUT = (
    Path(__file__).resolve().parents[2]
    / "crates/tokenizer-models/testdata/nemotron_35_lightning_edge_goldens.json"
)
WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "unit": {"type": "string", "enum": ["c", "f"]},
            },
            "required": ["city"],
        },
    },
}
SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Search the web, résumé 中文 🙂",
        "parameters": {
            "type": "object",
            "properties": {
                "q": {"type": "string"},
                "limit": {"type": "integer", "default": 10},
                "threshold": {"type": "number", "default": 0.5},
            },
            "required": ["q"],
        },
    },
}
TOOLS = [WEATHER_TOOL, SEARCH_TOOL]
CASES: list[dict[str, Any]] = []


def text(name: str, value: str) -> None:
    CASES.append({"kind": "text", "name": name, "text": value})


def chat(
    name: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    add_generation_prompt: bool = True,
    **kwargs: Any,
) -> None:
    CASES.append(
        {
            "kind": "chat",
            "name": name,
            "messages": messages,
            "tools": tools,
            "add_generation_prompt": add_generation_prompt,
            "kwargs": kwargs,
        }
    )


def u(content: str | None) -> dict[str, Any]:
    return {"role": "user", "content": content}


def ai(
    content: str | None,
    *,
    reasoning: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    m: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning is not None:
        m["reasoning_content"] = reasoning
    if tool_calls is not None:
        m["tool_calls"] = tool_calls
    return m


def call(name: str, arguments: Any, call_id: str = "call_1") -> dict[str, Any]:
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments, ensure_ascii=False)
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def tool(content: str, call_id: str = "call_1") -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call_id, "content": content}


# --- text: the pre-tokenizer regex ------------------------------------------------
text("digits_split_singly", "2024 12345678901234567890 3.14159")
text("digits_unicode", "٠١٢٣ ０１２３ ¹²³ ⅠⅡⅢ")
text("combining_devanagari_conjunct", "क्षत्रिय ज्ञान त्रिशूल")
text("combining_devanagari_virama_only", "क्ष")
text("combining_arabic_harakat", "مَرْحَبًا بِالْعَالَم")
text("combining_thai_sentence", "สวัสดีชาวโลก ภาษาไทยไม่มีช่องว่างระหว่างคำ")
text("combining_stacked_acute", "á́́")
text("combining_mark_alone", "́")
# o200k_base has contractions welded onto both letter arms; Lightning's pattern
# has no contraction arm at all, so `don't` and `they've` split on the apostrophe.
text("ascii_no_contractions_split_on_apostrophe", "she said 'it's fine', they've all we'll I'd we're I'm don't")
text("ascii_no_contractions_upper", "SHE SAID 'IT'S FINE', THEY'VE WE'LL I'D WE'RE I'M DON'T")
text("camel_case_is_two_pieces", "HelloWorld HTTPServer getX parseJSON")
text("cjk_zh", "我们今天要去北京大学参加一个学术会议。")
text("cjk_ja", "日本語の文章にはひらがな、カタカナ、漢字が混ざります。")
text("cjk_ko", "안녕하세요 세계. 이것은 테스트입니다.")
text("cyrillic_greek", "Съешь же ещё этих мягких булок. Γειά σου Κόσμε")
text("mixed_scripts", "中文English混合text测试123")
text("code_python", "def f(x):\n    return {'a': x ** 2}  # comment\n\n\nclass A:\n\tpass\n")
text("code_rust", "fn main() -> Result<(), Box<dyn Error>> {\n    let v: Vec<u8> = vec![0; 4];\n}\n")
text("emoji_zwj_and_flags", "👨‍👩‍👧‍👦 🏳️‍🌈 🇯🇵🇺🇸 👍🏽 ❤️ ☺︎")
# --- text: whitespace, where `\s+(?!\S)` and `\s*[\r\n]+` decide -----------------
text("ws_runs_before_word", "a  b   c    d")
text("ws_trailing", "word   ")
text("ws_newline_runs", "a\n\n\nb\r\n\r\nc\n \n d")
text("ws_tabs_and_nbsp", "\t\ta\u00a0\u00a0b\u3000c")
text("ws_only", "   \n\t  ")
text("ws_punct_newline_tail", "end.\n\n\nnext!!!\r\n")
# --- text: no normalizer (NFD is not recomposed) -------------------------------------------------------
text("nfd_recomposes", unicodedata.normalize("NFD", "café résumé naïve Å"))
text("nfd_hangul_jamo", unicodedata.normalize("NFD", "각 한국어"))
text("nfd_mark_reordering", "q\u0307\u0323")
text("nfc_ligature_is_not_folded", "ﬁﬂ")
# --- text: every chat-template marker, in context and as near misses ----------------
MARKERS = [
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
]
text("markers_all_glued", "".join(MARKERS))
for i, marker in enumerate(MARKERS):
    text(f"marker_{i:02d}_in_context", f"a{marker}b {marker}\n{marker}中")
text("markers_near_misses", "<|im_start <|im_end| <think > </think <THINK> <tool_response <|mimo_audio|>")
text("markers_then_mark", "<|im_end|>\u0301 <think>\u0301")
# --- chat: framing and thinking -----------------------------------------------------
chat("chat_one_user_turn", [u("hi")])
chat("chat_system_user", [{"role": "system", "content": "You are a helpful assistant."}, u("hi")])
chat("chat_no_generation_prompt", [u("hi")], add_generation_prompt=False)
chat("chat_thinking_true", [u("hi")], enable_thinking=True)
chat("chat_thinking_false", [u("hi")], enable_thinking=False)
chat("chat_thinking_false_no_generation_prompt", [u("hi")], add_generation_prompt=False, enable_thinking=False)
chat(
    "chat_multi_turn_keeps_every_reasoning",
    [
        u("first"),
        ai("one", reasoning="think one"),
        u("second"),
        ai("two", reasoning="think two"),
        u("third"),
    ],
)
chat("chat_assistant_without_reasoning_opens_empty_think", [u("q"), ai("a"), u("again")])
chat("chat_ends_on_assistant", [u("q"), ai("a", reasoning="r")], add_generation_prompt=False)
chat("chat_null_and_empty_content", [u(None), ai(""), u("")])
chat("chat_developer_role_renders_its_name", [{"role": "developer", "content": "dev"}, u("x")])
chat("chat_special_tokens_in_content", [u("".join(MARKERS) + " <think>x</think>")])
chat("chat_multilingual_content", [u("中文问题：天气怎么样？ 🙂 café")])
# --- chat: tools -----------------------------------------------------------------------
chat("tools_none", [u("hi")], tools=None)
chat("tools_one", [u("hi")], tools=[WEATHER_TOOL])
chat("tools_two_with_system", [{"role": "system", "content": "sys"}, u("hi")], tools=TOOLS)
chat("tools_thinking_false", [u("hi")], tools=TOOLS, enable_thinking=False)
chat(
    "toolcall_round_trip",
    [
        u("Weather in Paris?"),
        ai(None, reasoning="need the tool", tool_calls=[call("get_weather", {"city": "Paris", "unit": "c"})]),
        tool('{"temp": 21, "sky": "clear"}'),
        ai("It is 21°C and clear."),
        u("And Tokyo?"),
    ],
    tools=TOOLS,
)
chat(
    "toolcall_parallel_calls",
    [
        u("Both?"),
        ai(
            "",
            tool_calls=[
                call("get_weather", {"city": "東京"}, "call_1"),
                call("search", {"q": "rain", "limit": 3}, "call_2"),
            ],
        ),
        tool("sunny", "call_1"),
        tool("no results", "call_2"),
    ],
    tools=TOOLS,
)
chat(
    "toolcall_argument_value_types",
    [
        u("types"),
        ai(
            "",
            tool_calls=[
                call(
                    "search",
                    {
                        "q": "x",
                        "limit": 12345678901234,
                        "threshold": 1e-7,
                        "flag": True,
                        "off": False,
                        "none": None,
                        "list": [1, 2.5, "s"],
                        "obj": {"k": "v", "中": "文"},
                    },
                )
            ],
        ),
    ],
    tools=TOOLS,
)
chat("toolcall_empty_arguments", [u("go"), ai("", tool_calls=[call("get_weather", "")])], tools=TOOLS)
# Lightning's chat template rejects non-JSON tool-call arguments with a
# `raise_exception`; the fast path must agree on the raise, so we cover the
# JSON-path cases here and skip the malformed one.


def hf_ids_for(tok: Any, case: dict[str, Any]) -> tuple[list[int] | None, str | None]:
    """Returns ``(ids, None)`` on success, ``(None, message)`` when HF refuses."""
    if case["kind"] == "text":
        return list(tok.encode(case["text"], add_special_tokens=False)), None
    messages = normalize_tool_call_arguments(case["messages"])
    try:
        ids = tok.apply_chat_template(
            messages,
            tools=case["tools"],
            add_generation_prompt=case["add_generation_prompt"],
            tokenize=True,
            **case["kwargs"],
        )
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"
    if hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return list(ids), None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="gen_nemotron_35_lightning_edge_goldens", description=__doc__)
    p.add_argument("--repo", default=DEFAULT_REPO, help="HF repo to derive the goldens from")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="goldens file to write")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    names = [c["name"] for c in CASES]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        print(f"duplicate case names: {sorted(dupes)}", file=sys.stderr)
        return 1
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.repo, trust_remote_code=True)
    for case in CASES:
        ids, err = hf_ids_for(tok, case)
        if err is not None:
            print(f"{case['name']}: HF refused it ({err})", file=sys.stderr)
            return 1
        case["hf_ids"] = ids
        case["hf_decode_skip"] = tok.decode(
            ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
    args.out.write_text(json.dumps(CASES, ensure_ascii=False), encoding="utf-8")
    print(f"{len(CASES)} cases -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
