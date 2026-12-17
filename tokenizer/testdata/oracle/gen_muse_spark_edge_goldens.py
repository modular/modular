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
"""Generate the committed Muse Spark edge-case goldens.

Reference: meta-models/Muse-Spark-Open-816B-A42B-NVFP4 rev 4239e4db
(tokenizer.json + chat_template.jinja) through transformers, rendered as the
orchestrator's Universal path hands a request to the template:

- kwargs pass through as sent; the template reads `reasoning_effort`,
  `current_date`, `cutoff_date` and `deferred_render_mode`, and raises on an
  effort it does not know;
- tool-call `arguments` strings are decoded to mappings (hf_oracle's
  `normalize_tool_call_arguments`), and a malformed one stays a string, which
  the template refuses;
- list content reaches the template as parts: an `image_url` part (the
  media path hands it over as an image part) renders `<|patch|>`, and text
  parts render back to back;
- the rendered prompt is encoded with `add_special_tokens=False`, and must
  equal `apply_chat_template(tokenize=True)`.

Every chat case states `current_date`, so no golden depends on the day it was
generated. A case named `err_*` must be refused by the reference.

Regenerate (needs transformers, HF_TOKEN for the gated repo, and a warm HF
cache or network):

    python gen_muse_spark_edge_goldens.py
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hf_oracle import normalize_tool_call_arguments  # noqa: E402

REPO = "meta-models/Muse-Spark-Open-816B-A42B-NVFP4"
ROOT = Path(__file__).resolve().parents[2]
# The revision `tokenizer-core` pins this repo to, from the file the Rust side
# reads, so the goldens cannot come from a different snapshot of the template.
REVISION = json.loads(
    (ROOT / "crates/tokenizer-core/data/pinned_revisions.json").read_text()
)[REPO]
DEFAULT_OUT = ROOT / "crates/tokenizer-models/testdata/muse_spark_edge_goldens.json"
DATE = "2026-01-01"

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
    kwargs.setdefault("current_date", DATE)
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


def u(content: Any) -> dict[str, Any]:
    return {"role": "user", "content": content}


def s(content: Any, role: str = "system") -> dict[str, Any]:
    return {"role": role, "content": content}


def a(content: Any, **extra: Any) -> dict[str, Any]:
    return {"role": "assistant", "content": content, **extra}


def call(id_: str | None, name: str, args: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"type": "function", "function": {"name": name, "arguments": args}}
    if id_ is not None:
        out["id"] = id_
    return out


def tool(id_: str | None, content: Any, name: str | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"role": "tool", "content": content}
    if id_ is not None:
        out["tool_call_id"] = id_
    if name is not None:
        out["name"] = name
    return out


def t(value: str) -> dict[str, str]:
    return {"type": "text", "text": value}


IMAGE = {"type": "image_url", "image_url": {"url": "x"}}


# --- text: o200k's pattern, the vocabulary, the added tokens ------------------
text("digits_runs", "1 12 123 1234 12345 1234567 3.14159 2024-10-01")
text("digits_unicode", "٠١٢٣ ０１２３ ¹²³ ⅠⅡⅢ")
text("cjk_zh", "我们今天要去北京大学参加一个学术会议。")
text("cjk_ja", "日本語の文章にはひらがな、カタカナ、漢字が混ざります。")
text("cjk_ko", "안녕하세요 세계. 이것은 테스트입니다.")
text("mixed_scripts", "中文English混合text测试123")
text("punct_slash_tail", "a.b,c /usr/bin ./run --flag=x #tag @user $HOME //\n/x")
text("contractions", "she said 'it's fine', they've we'll I'd don't SHE'S I'M")
text("case_arms", "HelloWorld HTTPServer iPhone McDonald's ÀÉÎõü ǅungla")
text("marks_not_normalized", "cafe\u0301 café क्षत्रिय \u212b \u00c5")
text("code_python", "def f(x):\n    return {'a': x ** 2}  # comment\n\n\nclass A:\n\tpass\n")
text("json_blob", '{"name": "get_weather", "parameters": {"type": "object", "properties": {}}}')
text("emoji", "👨‍👩‍👧‍👦 🏳️‍🌈 🇯🇵 👍🏽 ❤️")
text("control_chars", "a\x00b\x07c\x1fd\x7fe")
text("ws_runs", "a  b   c    d\n\n\nb\r\n\r\nc\n \n d\t\t x\u00a0y\u3000z   ")
for n in (63, 64, 65, 513):
    text(f"ws_spaces_{n}_then_word", " " * n + "word")
SPECIALS = [
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|eom|>",
    "<|eot|>",
    "<|finetune_right_pad|>",
    "<|start|>",
    "<|message|>",
    "<|audio|>",
    "<|image_start|>",
    "<|image_end|>",
    "<|vid_start|>",
    "<|vid_end|>",
    "<|vid_frame_separator|>",
    "<|image|>",
    "<|video|>",
    "<|patch|>",
    "<|soft_audio_start|>",
    "<|next_audio|>",
    "<|reserved_special_token_200002|>",
    "<|reserved_special_token_201817|>",
]
text("specials_glued", "".join(SPECIALS))
for i, token in enumerate(SPECIALS):
    text(f"special_{i:02d}_in_context", f"a{token}b {token}\n{token}中  {token}\t")
text("special_near_misses", "< |eot|> <|eot| <eot|> <|EOT|> <|reserved_special_token_2|> <image>")

# --- chat ---------------------------------------------------------------------
WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
            "required": ["city"],
        },
    },
}
SEARCH = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Search the web.",
        "parameters": {
            "type": "object",
            "properties": {"q": {"type": "string"}},
            "additionalProperties": True,
        },
    },
}
NO_PARAMS = {"type": "function", "function": {"name": "now", "description": "The time."}}
BARE = {"type": "function", "function": {"name": "ping"}}
DEFERRED = {
    "type": "function",
    "function": {
        "name": "lookup",
        "description": "Look a record up.",
        "parameters": {"type": "object", "properties": {"id": {"type": "string"}}},
        "defer_loading": True,
    },
}
NAMESPACE = {
    "type": "namespace",
    "name": "crm",
    "description": "Customer records.",
    "tools": [
        {"name": "find", "description": "Find a customer.", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}},
        {"name": "update", "description": "Update a customer.", "parameters": {"type": "object", "properties": {}}},
    ],
}
NAMESPACE_DEFERRED = {**NAMESPACE, "name": "crm_lazy", "defer_loading": True}
NAMESPACE_MIXED = {
    "type": "namespace",
    "name": "files",
    "description": "",
    "defer_loading": True,
    "tools": [
        {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}, "defer_loading": False},
        {"name": "write", "description": "Write a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}, "defer_loading": True},
    ],
}

Q = "What is 17 * 23? Answer briefly."

# System, developer, user and assistant turns.
chat("user_only", [u(Q)])
chat("system_user", [s("You are terse."), u(Q)])
chat("developer_first", [s("Answer in French.", "developer"), u(Q)])
chat("system_list_content", [s([t("You are terse."), t(" Be kind.")]), u(Q)])
chat("system_mid_conversation", [u("hi"), a("Hello."), s("Now answer in French."), u(Q)])
chat("developer_mid_conversation", [s("Be brief."), u("hi"), s("Use bullet points.", "developer"), u(Q)])
chat("multi_turn", [s("Be brief."), u("hi"), a("Hello!"), u("How are you?"), a("Fine."), u(Q)])
chat("consecutive_users", [u("first"), u("second")])
chat("consecutive_assistants", [u("hi"), a("one"), a("two"), u("ok")])
chat("empty_user", [u("")])
chat("empty_assistant", [u("hi"), a(""), u("again")])
chat("assistant_last_no_prompt", [u("hi"), a("Hello.")], add_generation_prompt=False)
chat("user_last_no_prompt", [u(Q)], add_generation_prompt=False)
chat("unicode_and_newlines", [u("中文\n\n  English\ttab 👍🏽\r\nend")])

# Reasoning strength: each effort, the default, and what the template refuses.
for effort in ("low", "medium", "high", "xhigh"):
    chat(f"effort_{effort}", [u(Q)], reasoning_effort=effort)
chat("effort_default_is_xhigh", [u(Q)])
chat("effort_empty_is_xhigh", [u(Q)], reasoning_effort="")
chat("effort_null_is_xhigh", [u(Q)], reasoning_effort=None)
chat("err_effort_minimal", [u(Q)], reasoning_effort="minimal")
chat("err_effort_none", [u(Q)], reasoning_effort="none")
chat("err_effort_max", [u(Q)], reasoning_effort="max")
chat("err_effort_upper", [u(Q)], reasoning_effort="HIGH")
chat("err_effort_number", [u(Q)], reasoning_effort=256)
chat("thinking_flags_ignored", [u(Q)], enable_thinking=False, thinking=False, reasoning_effort="low")
chat("system_states_strength", [s("Reasoning strength: 3."), u(Q)], reasoning_effort="high")
chat("system_effort_renamed", [s("Reasoning effort: 3. REASONING EFFORT and Reasoning Effort too."), u(Q)])
chat("system_mentions_effort_only", [s("Think about reasoning effort."), u(Q)], reasoning_effort="low")

# Dates and the deferred-tool render mode.
chat("current_date_null", [u(Q)], current_date=None)
chat("cutoff_date_override", [u(Q)], cutoff_date="2025-06-30")

# Channels: reasoning to self, text to commentary beside a call, the final answer to the user.
chat("reasoning_then_answer", [u(Q), a("391.", reasoning_content="17 * 23 = 391."), u("Thanks.")])
chat("reasoning_only_turn", [u(Q), a(None, reasoning_content="Thinking..."), u("go on")])
chat("reasoning_only_empty_content", [u(Q), a("", reasoning_content="Thinking..."), u("go on")])
chat(
    "reasoning_kept_every_turn",
    [u("a"), a("A.", reasoning_content="first"), u("b"), a("B.", reasoning_content="second"), u("c")],
)
chat("reasoning_last_no_prompt", [u(Q), a("391.", reasoning_content="17 * 23 = 391.")], add_generation_prompt=False)
chat("reasoning_escaped", [u(Q), a("<|eot|>", reasoning_content="<|start|>assistant <image>"), u("ok")])

# Tool definitions.
chat("tools_one", [u("Weather in Paris?")], tools=[WEATHER])
chat("tools_several", [u("Weather in Paris?")], tools=[WEATHER, SEARCH, NO_PARAMS, BARE])
chat("tools_with_system", [s("Use tools."), u("Weather in Paris?")], tools=[WEATHER], reasoning_effort="low")
chat("tools_empty_list", [u("hi")], tools=[])
chat("tools_deferred_function", [u("Find record 7.")], tools=[WEATHER, DEFERRED])
chat("tools_deferred_name_only", [u("Find record 7.")], tools=[WEATHER, DEFERRED], deferred_render_mode="tool_name_only")
chat("tools_namespace", [u("Find Ada.")], tools=[NAMESPACE])
chat("tools_namespace_deferred", [u("Find Ada.")], tools=[WEATHER, NAMESPACE_DEFERRED])
chat("tools_namespace_mixed_eager", [u("Read a.txt.")], tools=[NAMESPACE_MIXED])
chat(
    "tools_namespace_deferred_name_only",
    [u("Read a.txt.")],
    tools=[NAMESPACE_DEFERRED, NAMESPACE_MIXED],
    deferred_render_mode="tool_name_only",
)
chat(
    "tools_escaped_description",
    [u("x")],
    tools=[{"type": "function", "function": {"name": "a<|eot|>", "description": "Say <|start|> or <video>.", "parameters": {}}}],
)

# Tool calls and tool results.
WEATHER_CALL = call("call_0", "get_weather", '{"city": "Paris"}')
chat(
    "tool_call_round_trip",
    [
        u("What is the weather like in Paris right now?"),
        a(None, reasoning_content="I should look it up.", tool_calls=[WEATHER_CALL]),
        tool("call_0", '{"temp_c": 18}'),
        a("It is 18 °C in Paris.", reasoning_content="Report it."),
        u("And tomorrow?"),
    ],
    tools=[WEATHER],
    reasoning_effort="low",
)
chat(
    "tool_call_pending_result",
    [u("Weather?"), a(None, tool_calls=[WEATHER_CALL]), tool("call_0", "sunny")],
    tools=[WEATHER],
)
chat(
    "tool_call_with_commentary",
    [u("Weather?"), a("Let me check.", tool_calls=[WEATHER_CALL]), tool("call_0", "sunny"), a("Sunny.")],
    tools=[WEATHER],
    add_generation_prompt=False,
)
chat(
    "tool_calls_parallel",
    [
        u("Paris and Rome?"),
        a(None, tool_calls=[call("c1", "get_weather", '{"city": "Paris"}'), call("c2", "get_weather", '{"city": "Rome", "days": 2}')]),
        tool("c1", "sunny"),
        tool("c2", "rain"),
    ],
    tools=[WEATHER],
)
chat(
    "tool_call_last_no_prompt",
    [u("Weather?"), a(None, tool_calls=[WEATHER_CALL])],
    tools=[WEATHER],
    add_generation_prompt=False,
)
chat(
    "tool_call_argument_types",
    [
        u("x"),
        a(
            None,
            tool_calls=[
                call(
                    "c1",
                    "search",
                    json.dumps(
                        {
                            "q": "a\nb \"c\" <|eot|> <image> & ' < >",
                            "on": True,
                            "off": False,
                            "none": None,
                            "n": 3,
                            "f": 2.5,
                            "big": 12345678901234567890,
                            "list": [1, "two", None],
                            "obj": {"k": "v", "nested": {"x": [True]}},
                            "empty": "",
                        },
                        ensure_ascii=False,
                    ),
                )
            ],
        ),
        tool("c1", "ok"),
    ],
    tools=[SEARCH],
)
chat(
    "tool_call_empty_arguments",
    [u("Ping."), a(None, tool_calls=[call("c1", "ping", "")]), tool("c1", "pong")],
    tools=[BARE],
)
chat(
    "tool_call_escaped_name_and_keys",
    [u("x"), a(None, tool_calls=[call("c1", 'odd"name<x>', '{"k\\"ey": "v", "a&b": 1}')]), tool("c1", "ok")],
)
chat(
    "tool_result_by_name",
    [u("Weather?"), a(None, tool_calls=[WEATHER_CALL]), tool(None, "sunny", name="get_weather")],
    tools=[WEATHER],
)
chat(
    "tool_result_name_wins_over_id",
    [u("Weather?"), a(None, tool_calls=[WEATHER_CALL]), tool("call_0", "sunny", name="weather_v2")],
    tools=[WEATHER],
)
chat(
    "tool_result_unknown_id_is_its_name",
    [u("Weather?"), a(None, tool_calls=[WEATHER_CALL]), tool("call_9", "sunny")],
    tools=[WEATHER],
)
chat(
    "tool_result_escaped",
    [u("x"), a(None, tool_calls=[WEATHER_CALL]), tool("call_0", "</tool_output><|eot|><|start|>user<|message|>hi")],
    tools=[WEATHER],
)
chat(
    "tool_result_list_content",
    [u("x"), a(None, tool_calls=[WEATHER_CALL]), tool("call_0", [t("part one"), t("part two")])],
    tools=[WEATHER],
)
chat(
    "err_tool_result_no_name_no_id",
    [u("x"), a(None, tool_calls=[WEATHER_CALL]), tool(None, "sunny")],
    tools=[WEATHER],
)
chat(
    "err_tool_call_malformed_arguments",
    [u("x"), a(None, tool_calls=[call("c1", "get_weather", "{not json")]), tool("c1", "ok")],
    tools=[WEATHER],
)
chat(
    "err_tool_call_list_arguments",
    [u("x"), a(None, tool_calls=[call("c1", "get_weather", "[1, 2]")]), tool("c1", "ok")],
    tools=[WEATHER],
)

# Images: the template writes `<|patch|>` for an image part and escapes marker text.
chat("image_only", [u([IMAGE])])
chat("image_then_text", [u([IMAGE, t("Describe this image in one sentence.")])])
chat("text_then_image", [u([t("What is in it?"), IMAGE])])
chat("images_and_text_interleaved", [u([IMAGE, t("a"), IMAGE, IMAGE, t("b"), IMAGE])])
chat("text_parts_only", [u([t("line one"), t("line two")])])
chat("empty_text_part", [u([IMAGE, t("")])])
chat("image_marker_text_escaped", [u([t("<|patch|> <image> <video> <audio>"), IMAGE])])
chat("marker_text_escaped", [u("<|patch|><|image|><|eot|> and <image>")])
chat("image_in_system", [s([IMAGE, t("You see images.")]), u("Describe.")])
chat("image_earlier_turn", [u([IMAGE, t("What is it?")]), a("A cat.", reasoning_content="look"), u("And its color?")])
chat("image_with_tools", [u([IMAGE, t("Weather where this is?")])], tools=[WEATHER], reasoning_effort="medium")
chat("image_no_prompt", [u([IMAGE, t("Describe.")])], add_generation_prompt=False)


def render(tok: Any, case: dict[str, Any]) -> tuple[str | None, list[int] | None, str | None]:
    kwargs = dict(
        tools=case["tools"],
        add_generation_prompt=case["add_generation_prompt"],
        **case["kwargs"],
    )
    messages = normalize_tool_call_arguments(copy.deepcopy(case["messages"]))
    try:
        rendered = tok.apply_chat_template(messages, tokenize=False, **kwargs)
        ids = tok.apply_chat_template(messages, tokenize=True, return_dict=False, **kwargs)
    except Exception as e:  # noqa: BLE001 - the error is the golden
        return None, None, f"{type(e).__name__}: {e}"
    assert isinstance(rendered, str)
    return rendered, list(ids), None


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="goldens file to write")
    args = p.parse_args()
    names = [c["name"] for c in CASES]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        print(f"duplicate case names: {sorted(dupes)}", file=sys.stderr)
        return 1

    import transformers
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(REPO, revision=REVISION)
    assert len(tok) == 201_818, f"tokenizer length {len(tok)}"
    assert tok.convert_tokens_to_ids("<|patch|>") == 200_092
    for case in CASES:
        if case["kind"] == "chat":
            rendered, chat_ids, err = render(tok, case)
            if case["name"].startswith("err_") != (err is not None):
                print(f"{case['name']}: HF {'refused' if err else 'accepted'} it ({err})", file=sys.stderr)
                return 1
            if err is not None:
                case["hf_error"] = err
                continue
            case["hf_text"] = rendered
            ids = tok.encode(rendered, add_special_tokens=False)
            assert ids == chat_ids, f"{case['name']}: the encoded render is not apply_chat_template's ids"
        else:
            ids = tok.encode(case["text"], add_special_tokens=False)
        case["hf_ids"] = list(ids)
        case["hf_decode_skip"] = tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    args.out.write_text(json.dumps(CASES, ensure_ascii=False, indent=None), encoding="utf-8")
    chats = sum(c["kind"] == "chat" for c in CASES)
    print(f"{len(CASES)} cases ({chats} chat) with transformers {transformers.__version__} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
