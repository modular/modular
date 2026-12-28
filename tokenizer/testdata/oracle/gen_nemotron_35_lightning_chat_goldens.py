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
# Regenerate offline:
# uv run --no-project --with transformers==5.2.0 --with jinja2==3.1.6 python \
#   tokenizer/testdata/oracle/gen_nemotron_35_lightning_chat_goldens.py
import copy
import json
from pathlib import Path
from typing import NotRequired, TypedDict

from transformers.utils.chat_template_utils import _compile_jinja_template


ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "crates/tokenizer-core/data/nemotron_35_lightning_chat_template.jinja"
OUTPUT = ROOT / "crates/tokenizer-models/testdata/nemotron_35_lightning_chat_renders.json"

class ChatCase(TypedDict):
    name: str
    messages: list[dict[str, object]]
    tools: list[dict[str, object]] | None
    add_generation_prompt: bool
    kwargs: dict[str, object]
    rendered: NotRequired[str]
    error: NotRequired[str]


CASES: list[ChatCase] = []


def chat(
    name: str,
    messages: list[dict[str, object]],
    *,
    tools: list[dict[str, object]] | None = None,
    add_generation_prompt: bool = True,
    **kwargs: object,
) -> None:
    CASES.append(
        {
            "name": name,
            "messages": messages,
            "tools": tools,
            "add_generation_prompt": add_generation_prompt,
            "kwargs": kwargs,
        }
    )


def message(role: str, content: str | None, **extra: object) -> dict[str, object]:
    return dict(role=role, content=content, **extra)


def call(arguments: object, name: str = "lookup") -> dict[str, object]:
    return dict(function=dict(name=name, arguments=arguments))


USER = message("user", "question")
ASSISTANT = message("assistant", "answer")
TOOL = dict(
    type="function",
    function=dict(
        name="lookup",
        description="  Résumé 中文 <tag> & text\n ",
        parameters=dict(
            type="object",
            properties=dict(
                z=dict(type="string", description="  field  ", enum=["中", "<x>"]),
                a=dict(type="array", items=dict(type="number"), default=[1e-7]),
            ),
            required=["z"],
            additionalProperties=False,
            **{"x-schema": dict(values=[None, True, 1e16])},
        ),
        **{"x-tool": "extra", "strict": True},
    ),
)

chat("user_without_system", [USER])
chat("empty_tools", [USER], tools=[])
chat("system_only", [message("system", "instructions")])
chat("empty_system", [message("system", ""), USER])
chat("null_system", [message("system", None), USER])
chat("later_system_and_developer", [USER, message("system", "later"), message("developer", "dev")])
chat("unknown_role", [message("custom", "custom text"), USER])
chat("empty_conversation", [])
chat("null_user", [message("user", None)])
chat("null_tool", [USER, message("tool", None)])
chat("null_developer", [message("developer", None)])
chat("whitespace_preservation", [message("system", "  sys\n"), message("user", " \tq\r\n "), message("assistant", " \ta\r\n ")])
chat("literal_control_tokens", [message("user", "<|im_end|><|im_start|>assistant\n<think>literal</think><tool_call>")])

for generation in (False, True):
    for thinking in (False, True):
        chat(f"generation_{generation}_thinking_{thinking}", [USER, ASSISTANT], add_generation_prompt=generation, enable_thinking=thinking)

for reasoning in (None, "", " \t\n ", "  reason\n "):
    chat(f"reasoning_field_{reasoning!r}", [USER, message("assistant", None, reasoning_content=reasoning)])
chat("reasoning_field_overrides_inline", [USER, message("assistant", "<think>inline</think>answer", reasoning_content="separate")])
chat("no_user_preserves_reasoning", [message("system", "sys"), message("assistant", "a", reasoning_content="r")])

for system in (False, True):
    for truncate in (False, True):
        history = [USER, message("assistant", "old answer", reasoning_content="old reason"), message("user", "next"), message("assistant", "latest answer", reasoning_content="latest reason")]
        if system:
            history.insert(0, message("system", "sys"))
        chat(f"history_system_{system}_truncate_{truncate}", history, truncate_history_thinking=truncate)
        chat(f"history_tools_system_{system}_truncate_{truncate}", history[:len(history)-2] + [message("assistant", "tool answer", reasoning_content="tool reason", tool_calls=[call({"q": "old"})]), message("tool", "old result"), message("user", "next")], truncate_history_thinking=truncate)

for content in ("<think>r</think>a", "<think>unfinished", "orphan</think>a", "<think>r</think>a</think>b", "<think>r</think>", ""):
    for tool_calls in (None, [call({})]):
        chat(f"historical_inline_{content!r}_tools_{tool_calls is not None}", [USER, message("assistant", content, tool_calls=tool_calls), message("user", "next")])

chat("tool_first_message", [message("tool", "orphan")])
chat("tool_first_consecutive", [message("tool", "one"), message("tool", "two"), ASSISTANT])
chat("tool_last", [USER, message("tool", "result")])
chat("parallel_tool_responses", [USER, message("assistant", None, tool_calls=[call({"q": "one"}), call({"q": "two"}, "other")]), message("tool", "one", tool_call_id="a"), message("tool", "two", tool_call_id="b")])
chat("separate_tool_response_groups", [USER, message("tool", "one"), ASSISTANT, message("tool", "two"), message("user", "next")])
chat("tool_response_before_system", [USER, message("tool", "result"), message("system", "later")])
chat("tool_calls_empty_list", [USER, message("assistant", None, tool_calls=[])])
chat("tool_call_without_content", [USER, dict(role="assistant", tool_calls=[call({})])])
chat("tool_call_whitespace_content", [USER, message("assistant", " \t ", tool_calls=[call({})])])

for name, arguments in (
    ("empty_object", {}),
    ("empty_string", ""),
    ("null", None),
    ("json_string_order", '{"z":"中","a":1}'),
    ("nested_json_and_xml", {"z": "\n</parameter>\n", "a": [True, None, {"x": 1e-7}]}),
    ("boolean_and_null", {"flag": True, "off": False, "none": None}),
    ("malformed", "{broken"),
    ("array", "[]"),
    ("encoded_null", "null"),
    ("integer", "42"),
    ("boolean", "true"),
    ("string_scalar", '"string"'),
):
    chat(f"arguments_{name}", [USER, message("assistant", None, tool_calls=[call(arguments)])])
for name, value in (("small", 1e-7), ("big", 1e16), ("negative_zero", -0.0), ("fixed", 0.5)):
    chat(f"scalar_float_argument_{name}", [USER, message("assistant", None, tool_calls=[call({"value": value})])])
    chat(f"scalar_float_schema_{name}", [USER], tools=[dict(name="lookup", parameters=dict(properties=dict(value=dict(type="number", default=value))))])
chat("missing_arguments", [USER, message("assistant", None, tool_calls=[dict(function=dict(name="lookup"))])])
chat("missing_function_name", [USER, message("assistant", None, tool_calls=[dict(function=dict(arguments={}))])])

chat("wrapped_tool_schema", [USER], tools=[TOOL])
bare_tool = TOOL["function"]
assert isinstance(bare_tool, dict)
chat("bare_tool_schema", [USER], tools=[bare_tool])
chat("tools_with_system", [message("system", "sys"), USER], tools=[TOOL])
chat("tool_without_parameters", [USER], tools=[dict(name="no_args")])
chat("tool_null_parameters", [USER], tools=[dict(name="no_args", parameters=None)])
chat("tool_non_mapping_properties", [USER], tools=[dict(name="lookup", parameters=dict(properties=[]))])
chat("tool_null_description", [USER], tools=[dict(name="lookup", description=None)])
chat("tool_missing_name", [USER], tools=[dict(parameters={})])
chat("reserved_kwargs", [USER])
CASES[-1]["kwargs"] = dict(messages=[message("user", "injected")], tools=[TOOL], add_generation_prompt=False)

# --- Template-path edge cases ---------------------------------------------------------
# Tool schemas: every `is defined` / `is mapping` / `| string` / `| tojson` branch of
# the template, with the value shapes JSON schema actually produces.
def tool(**fields: object) -> dict[str, object]:
    return dict(type="function", function=fields)


def props(**properties: object) -> dict[str, object]:
    return dict(type="object", properties=properties)


chat("tool_param_type_list", [USER], tools=[tool(name="f", parameters=props(a=dict(type=["string", "null"])))])
chat("tool_param_type_missing", [USER], tools=[tool(name="f", parameters=props(a=dict(description="no type")))])
chat("tool_param_type_null", [USER], tools=[tool(name="f", parameters=props(a=dict(type=None)))])
chat("tool_param_nested_object", [USER], tools=[tool(name="f", parameters=props(a=dict(type="object", properties=dict(b=dict(type="integer", default=3)), required=["b"])))])
chat("tool_param_extras_scalars", [USER], tools=[tool(name="f", parameters=props(a=dict(type="integer", default=True, nullable=False, minimum=0, maximum=10, example=None, format="int32", title="")))])
chat("tool_param_extras_collections", [USER], tools=[tool(name="f", parameters=props(a=dict(type="array", items=dict(type="string"), default=[], examples=[["x"], {}], const={})))])
chat("tool_param_not_mapping", [USER], tools=[tool(name="f", parameters=props(a="string", b=None, c=["x"], d=3))])
chat("tool_param_name_variants", [USER], tools=[tool(name="f", parameters=props(**{"": dict(type="string"), "with space": dict(type="string"), "<x>": dict(type="string"), "中文": dict(type="string"), "a\nb": dict(type="string")}))])
chat("tool_param_description_variants", [USER], tools=[tool(name="f", parameters=props(a=dict(type="string", description=123), b=dict(type="string", description=True), c=dict(type="string", description=None), d=dict(type="string", description=""), e=dict(type="string", description="\n\t x \n")))])
for label, enum in (("empty", []), ("mixed", [1, 2.5, None, True, "a", {"k": "v"}]), ("string", "abc"), ("null", None), ("unicode", ["é", "中", " ", "\"q\""])):
    chat(f"tool_param_enum_{label}", [USER], tools=[tool(name="f", parameters=props(a=dict(type="string", enum=enum)))])
for label, required in (("empty", []), ("string", "a"), ("null", None), ("unicode", ["é", "中"]), ("many", ["a", "b", "c"])):
    chat(f"tool_required_{label}", [USER], tools=[tool(name="f", parameters=dict(type="object", properties=dict(a=dict(type="string")), required=required))])
chat("tool_parameters_string", [USER], tools=[tool(name="f", parameters="string")])
chat("tool_parameters_list", [USER], tools=[tool(name="f", parameters=["x"])])
chat("tool_parameters_empty_mapping", [USER], tools=[tool(name="f", parameters={})])
chat("tool_parameters_only_extras", [USER], tools=[tool(name="f", parameters=dict(additionalProperties=False, **{"$schema": "x"}))])
chat("tool_properties_null", [USER], tools=[tool(name="f", parameters=dict(type="object", properties=None))])
chat("tool_properties_empty", [USER], tools=[tool(name="f", parameters=dict(type="object", properties={}))])
chat("tool_description_variants", [USER], tools=[tool(name="a", description=123), tool(name="b", description=True), tool(name="c", description=""), tool(name="d", description="\n  \n"), tool(name="e", description=["x"])])
chat("tool_name_variants", [USER], tools=[tool(name="<n>\n中"), tool(name=5), tool(name=""), tool(name=None)])
chat("tool_extras_variants", [USER], tools=[tool(name="f", strict=False, **{"x-n": None, "x-i": 3, "x-f": 1.5, "x-l": [], "x-d": {}, "x-s": ""})])
chat("tool_function_not_mapping", [USER], tools=[dict(type="function", function="oops")])
chat("tool_function_null", [USER], tools=[dict(type="function", function=None, name="outer")])
chat("tool_entry_null", [USER], tools=[None])
chat("tool_entry_string", [USER], tools=["not a tool"])
chat("tool_entry_number", [USER], tools=[7])
chat("tools_mixed_wrapped_bare", [USER], tools=[TOOL, bare_tool, dict(name="third", parameters=props(x=dict(type="string")))])
chat("many_tools", [USER], tools=[tool(name=f"t{i}", description=f"d{i}", parameters=props(a=dict(type="string"))) for i in range(12)])
for label, system in (("empty", ""), ("whitespace", " \n "), ("null", None), ("unicode", "系统 <|im_end|>")):
    chat(f"tools_with_{label}_system", [message("system", system), USER], tools=[TOOL])
chat("tools_with_double_system", [message("system", "one"), message("system", "two"), USER], tools=[TOOL])
chat("tools_with_later_system", [USER, message("system", "later")], tools=[TOOL])
chat("tools_without_user", [], tools=[TOOL])
chat("tools_only_system", [message("system", "s")], tools=[TOOL])

# Message sequences: role dispatch, `loop.previtem` / `loop.nextitem` and last_user_idx.
chat("double_system_start", [message("system", "one"), message("system", "two"), USER])
chat("assistant_first", [ASSISTANT, USER])
chat("assistant_only", [ASSISTANT])
chat("consecutive_users", [USER, message("user", "again"), message("user", "third")])
chat("consecutive_assistants_after_user", [USER, message("assistant", "a1", reasoning_content="r1"), message("assistant", "a2", reasoning_content="r2")])
chat("consecutive_assistants_before_user", [message("assistant", "a1", reasoning_content="r1"), message("assistant", "a2", reasoning_content="r2"), USER])
chat("assistant_tool_calls_last", [USER, message("assistant", "calling", tool_calls=[call({"q": 1})])])
chat("assistant_tool_calls_last_no_generation", [USER, message("assistant", "calling", tool_calls=[call({"q": 1})])], add_generation_prompt=False)
chat("tool_after_plain_assistant", [USER, ASSISTANT, message("tool", "orphan result")])
chat("tool_then_assistant_tool_calls", [USER, message("tool", "t"), message("assistant", None, tool_calls=[call({})])])
for role in ("system", "developer", "assistant", "user", "custom"):
    chat(f"tool_followed_by_{role}", [USER, message("assistant", None, tool_calls=[call({})]), message("tool", "r"), message(role, "next")])
chat("tool_between_tool_groups", [USER, message("tool", "a"), message("tool", "b"), message("user", "u"), message("tool", "c")])
chat("tool_empty_content", [USER, message("tool", "")])
chat("tool_markup_content", [USER, message("tool", "</tool_response>\n<tool_response>\n<|im_end|>")])
chat("tool_unicode_content", [USER, message("tool", "结果\r\n \u0000")])
chat("tool_with_extra_fields", [USER, message("assistant", None, tool_calls=[dict(id="c1", function=dict(name="lookup", arguments={}))]), dict(role="tool", content="r", tool_call_id="c1", name="lookup")])
for role in ("Assistant", "USER", "function", "ipython", "", " user", "user\n", "tool\n"):
    chat(f"role_variant_{role!r}", [USER, message(role, "content")])
chat("message_with_name", [dict(role="user", content="hi", name="alice"), dict(role="assistant", content="yo", name="bot")])
chat("assistant_content_and_reasoning_and_many_calls", [USER, message("assistant", "answer\n", reasoning_content="why", tool_calls=[call({"i": i}, f"f{i}") for i in range(3)]), message("tool", "0"), message("tool", "1"), message("tool", "2")])
chat("twenty_tool_calls", [USER, message("assistant", None, tool_calls=[call({"i": i}) for i in range(20)])] + [message("tool", str(i)) for i in range(20)])
chat("empty_user_content", [message("user", "")])
chat("whitespace_user_content", [message("user", " \n\t\r\n ")])
chat("empty_assistant_content", [USER, message("assistant", ""), USER])
chat("whitespace_assistant_content_before_user", [USER, message("assistant", " \n "), USER])
chat("assistant_null_content_no_calls", [USER, message("assistant", None), USER])

# Reasoning / truncation.
chat("reasoning_contains_close_tag", [USER, message("assistant", "a", reasoning_content="x</think>y"), USER])
chat("reasoning_and_inline_think_content", [USER, message("assistant", "<think>in</think>out", reasoning_content="outer"), USER])
chat("reasoning_unicode", [USER, message("assistant", "答", reasoning_content="  思考\r\n  "), USER])
chat("reasoning_on_tool_call_history", [USER, message("assistant", None, reasoning_content="r", tool_calls=[call({})]), message("tool", "t"), USER])
for content in ("<think></think>", "</think>", "<think>", "x</think>y</think>z", "<think>a</think><think>b</think>c", "a<think>b", " <think> r </think> a "):
    for after_user in (False, True):
        chat(f"inline_think_{content!r}_after_user_{after_user}", [USER, message("assistant", content), *([USER] if after_user else [])])
        chat(f"inline_think_calls_{content!r}_after_user_{after_user}", [USER, message("assistant", content, tool_calls=[call({})]), *([USER] if after_user else [])])

# Kwargs: the template tests truthiness, so non-bool values pick a branch of their own.
for label, value in (("none", None), ("string_false", "false"), ("empty_string", ""), ("zero", 0), ("one", 1), ("empty_list", []), ("empty_dict", {}), ("float_zero", 0.0), ("list", [0])):
    chat(f"enable_thinking_{label}", [USER], enable_thinking=value)
    chat(f"enable_thinking_{label}_no_generation", [USER, ASSISTANT], add_generation_prompt=False, enable_thinking=value)
    history = [USER, message("assistant", "old", reasoning_content="why"), USER, message("assistant", "new", reasoning_content="why2")]
    chat(f"truncate_history_{label}", history, truncate_history_thinking=value)
chat("thinking_kwarg_is_ignored", [USER], thinking=False)
chat("both_thinking_kwargs", [USER], thinking=True, enable_thinking=False)
chat("kwargs_shadow_locals", [message("system", "real"), USER], system_message="shadow", ns="x", loop_messages=[], content="c", tool="t", message="m", last_user_idx=5)
chat("kwargs_unknown_ignored", [USER], temperature=0.5, nested=dict(a=[1]))
chat("kwargs_enable_thinking_false_and_truncate_false", [USER, message("assistant", "a", reasoning_content="r"), USER], enable_thinking=False, truncate_history_thinking=False)

# Argument values.
for name, value in (
    ("int_max_u64", 18446744073709551615),
    ("int_min_i64", -9223372036854775808),
    ("int_beyond_2_53", 9007199254740993),
    ("int_beyond_u64", 100000000000000000000),
    ("int_1e30", 10**30),
    ("int_negative", -7),
    ("int_zero", 0),
):
    chat(f"big_integer_argument_{name}", [USER, message("assistant", None, tool_calls=[call({"v": value})])])
    chat(f"big_integer_nested_{name}", [USER, message("assistant", None, tool_calls=[call({"v": [value, {"k": value}]})])])
    chat(f"big_integer_schema_{name}", [USER], tools=[dict(name="f", parameters=dict(properties=dict(v=dict(type="integer", default=value))))])
for name, value in (
    ("one", 1.0), ("hundred", 100.0), ("sum", 0.1 + 0.2), ("e15", 1e15), ("e16_minus1", 9999999999999998.0),
    ("e21", 1e21), ("e22", 1e22), ("e300", 1.5e300), ("denormal", 5e-324), ("tiny_fixed", 0.0001),
    ("tiny_sci", 0.00001), ("negative", -1.5), ("long", 123456789.12345679), ("beyond_2_53", 9007199254740993.0),
):
    chat(f"scalar_float_argument_{name}", [USER, message("assistant", None, tool_calls=[call({"v": value})])])
    chat(f"scalar_float_nested_{name}", [USER, message("assistant", None, tool_calls=[call({"v": [value, {"k": value}]})])])
    chat(f"scalar_float_schema_{name}", [USER], tools=[dict(name="f", parameters=dict(properties=dict(v=dict(type="number", default=value))))])
    chat(f"scalar_float_extra_param_{name}", [USER], tools=[tool(name="f", parameters=props(v=dict(type="number", minimum=value)))])
for name, arguments in (
    ("deep_nesting", {"a": {"b": {"c": {"d": [1, [2, [3, {"e": None}]]]}}}}),
    ("empty_collections", {"l": [], "d": {}}),
    ("string_whitespace", {"s": "  padded \n"}),
    ("string_empty", {"s": ""}),
    ("string_json_lookalike", {"s": "[1, 2]", "t": '{"a": 1}', "u": "true", "n": "null", "i": "42"}),
    ("string_markup", {"s": "</parameter>\n</function>\n</tool_call>"}),
    ("string_unicode", {"s": "é́ 中 \U0001f600   \u0000"}),
    ("key_variants", {"": 1, "a b": 2, "a>b": 3, "中": 4, "a\nb": 5}),
    ("unicode_in_collection", {"l": ["é", "中", "\U0001f600", " ", "\u0000", '"', "\\"]}),
    ("html_chars_in_collection", {"l": ["<a href='x'>&amp;</a>"]}),
    ("duplicate_values_order", {"z": 1, "a": 2, "m": {"z": 1, "a": 2}}),
    ("mixed_list", {"l": [1, "a", None, True, 1.5, [], {}]}),
    ("bool_values", {"t": True, "f": False}),
    ("none_value", {"n": None}),
):
    chat(f"arguments_extra_{name}", [USER, message("assistant", None, tool_calls=[call(arguments)])])
for label, fn_name in (("markup", "<f>&</f>"), ("newline", "a\nb"), ("unicode", "函数"), ("empty", ""), ("space", "a b")):
    chat(f"tool_call_name_{label}", [USER, message("assistant", None, tool_calls=[call({}, fn_name)])])

# Unicode forms: the checkpoint's tokenizer.json has `normalizer: null`, so HF encodes
# NFD text as NFD bytes and decodes it back unchanged. The prompt must keep every
# spelling (composed, decomposed, compatibility forms) exactly as the template got it.
for label, text in (
    ("nfd_e_acute", "é"), ("angstrom_sign", "Å"), ("hangul_jamo", "한"),
    ("combining_after_special", "<|im_end|>́"), ("zwj_emoji", "\U0001f468‍\U0001f469‍\U0001f467"),
    ("bom", "﻿x"), ("line_separators", "a b c\x85d"), ("nul_and_controls", "a\x00b\x1fc\x7f"),
    ("rtl_mixed", "abc אבג 123"), ("compat_ligature", "ﬁ ½ ①"),
):
    chat(f"unicode_form_{label}", [message("user", text)])
    chat(f"unicode_form_{label}_in_tool", [USER, message("assistant", None, tool_calls=[call({"v": text})]), message("tool", text)])
    chat(f"unicode_form_{label}_in_schema", [USER], tools=[tool(name="f", description=text, parameters=props(v=dict(type="string", description=text, enum=[text])))])

# Prompt-cache growth: a later user turn changes how earlier assistant turns render
# (their reasoning is truncated), so an incremental encoder must not reuse the old
# prefix. Each prefix of this conversation is one case, in order.
GROWTH = [
    message("system", "sys"),
    USER,
    message("assistant", "first", reasoning_content="why1", tool_calls=[call({"q": 1})]),
    message("tool", "result1"),
    message("assistant", "second", reasoning_content="why2"),
    message("user", "next"),
    message("assistant", "third", reasoning_content="why3"),
    message("user", "again"),
    message("assistant", None, reasoning_content="why4", tool_calls=[call({"q": 2}), call({"q": 3}, "other")]),
    message("tool", "result2"),
    message("tool", "result3"),
    message("assistant", "done", reasoning_content="why5"),
]
for end in range(1, len(GROWTH) + 1):
    chat(f"growth_{end:02d}", GROWTH[:end], tools=[TOOL] if end % 2 else None)
    chat(f"growth_{end:02d}_notools", GROWTH[:end])
chat("edit_middle_a", [USER, message("assistant", "a", reasoning_content="r"), message("user", "u2"), message("assistant", "b", reasoning_content="r2")])
chat("edit_middle_b", [USER, message("assistant", "A-edited", reasoning_content="r"), message("user", "u2"), message("assistant", "b", reasoning_content="r2")])
chat("edit_middle_c", [USER, message("assistant", "A-edited", reasoning_content="R-edited"), message("user", "u2"), message("assistant", "b", reasoning_content="r2")])
chat("edit_last_user_a", [USER, ASSISTANT, message("user", "same prefix, tail one")])
chat("edit_last_user_b", [USER, ASSISTANT, message("user", "same prefix, tail two")])


def main() -> None:
    template = _compile_jinja_template(TEMPLATE.read_text())
    for case in CASES:
        messages = copy.deepcopy(case["messages"])
        assert isinstance(messages, list)
        for msg in messages:
            for tc in msg.get("tool_calls") or []:
                fn = tc["function"]
                args = fn.get("arguments")
                if args is None or args == "":
                    fn["arguments"] = {}
                elif isinstance(args, str):
                    try:
                        fn["arguments"] = json.loads(args)
                    except json.JSONDecodeError:
                        pass
        kwargs = case["kwargs"]
        assert isinstance(kwargs, dict)
        context = dict(kwargs, messages=messages, tools=case["tools"], add_generation_prompt=case["add_generation_prompt"])
        try:
            # HF rejects an empty conversation before invoking Jinja.
            if not messages:
                raise IndexError("empty conversation")
            case["rendered"] = template.render(**context)
        except Exception as error:
            case["error"] = f"{type(error).__name__}: {error}"
    assert len({case["name"] for case in CASES}) == len(CASES)
    OUTPUT.write_text(json.dumps(CASES, ensure_ascii=False, indent=2) + "\n")
    print(f"{len(CASES)} cases -> {OUTPUT}")


if __name__ == "__main__":
    main()
