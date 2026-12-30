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
#   uv run --no-project --with transformers==5.2.0 --with jinja2==3.1.6 \
#     --with mistral-common==1.12.0 \
#     python tokenizer/testdata/oracle/gen_mistral_large4_chat_goldens.py
#
# Two references, on purpose. Python transformers 5.2.0 renders the vendored
# checkpoint template for every case EXCEPT the tool-call and tool-result
# conversations, where the served contract is mistral_common's
# InstructTokenizerV15 (what vLLM and SGLang serve): it re-serializes a JSON
# string argument where the template would splice it verbatim, so a render
# cannot be the id oracle there. Those cases carry mc_ids straight from
# mistral_common over the checkpoint tekken.json.
#
# mistral-common 1.12.0 is the newest published release and already carries
# InstructTokenizerV15, but cannot parse the model_settings_builder this
# tekken.json declares (its low|medium|high ladder with default high needs the
# unreleased 1.13); the builder is restored by hand from the checkpoint own
# declaration, which is what the reasoning_effort=high requests below need.

import json
import tempfile
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypedDict

try:
    from typing import NotRequired
except ImportError:  # Python 3.10
    from typing_extensions import NotRequired

from mistral_common.protocol.instruct.normalize import get_normalizer
from mistral_common.protocol.instruct.request import ChatCompletionRequest, ModelSettings
from mistral_common.protocol.instruct.validator import get_validator
from mistral_common.tokens.tokenizers.base import TokenizerVersion
from mistral_common.tokens.tokenizers.instruct import InstructTokenizerV15
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from mistral_common.tokens.tokenizers.tekken import Tekkenizer
from transformers.utils.chat_template_utils import _compile_jinja_template

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "crates/tokenizer-core/data/mistral_large4_chat_template.jinja"
OUTPUT = ROOT / "crates/tokenizer-models/testdata/mistral_large4_chat_renders.json"

REPO = "mistralai/Mistral-Large-4-1T-A52B"
# The revision `tokenizer-core` pins this repo to, from the file the Rust side
# reads, so the ids here cannot come from a different snapshot of tekken.json.
PINNED_REVISIONS = json.loads(
    (ROOT / "crates/tokenizer-core/data/pinned_revisions.json").read_text()
)
REVISION = PINNED_REVISIONS[REPO]
COMPACT = json.dumps({"q": "compact string"}, separators=(",", ":"))
MALFORMED = "{broken"
UNICODE = "zh" + chr(0x4E2D)

# One JSON value, for the message and kwargs dicts the template and
# mistral_common both read positionally: their shapes are the wire's, not this
# script's to type.
JsonValue = object

class ChatCase(TypedDict):
    name: str
    oracle: str
    messages: Sequence[Mapping[str, JsonValue]]
    tools: Sequence[Mapping[str, JsonValue]] | None
    add_generation_prompt: bool
    kwargs: Mapping[str, JsonValue]
    rendered: NotRequired[str]
    mc_ids: NotRequired[list[int]]
    error: NotRequired[str]

CASES: list[ChatCase] = []

def chat(
    name: str,
    messages: Sequence[Mapping[str, JsonValue]],
    *,
    oracle: str = "jinja",
    tools: Sequence[Mapping[str, JsonValue]] | None = None,
    add_generation_prompt: bool = True,
    **kwargs: JsonValue,
) -> None:
    CASES.append(
        {
            "name": name,
            "oracle": oracle,
            "messages": messages,
            "tools": tools,
            "add_generation_prompt": add_generation_prompt,
            "kwargs": kwargs,
        }
    )

def message(
    role: str, content: str | None, **extra: JsonValue
) -> dict[str, JsonValue]:
    return dict(role=role, content=content, **extra)

def call(idx: str, name: str, arguments: JsonValue) -> dict[str, JsonValue]:
    return {"id": idx, "function": {"name": name, "arguments": arguments}}

def tool(idx: str, content: str) -> dict[str, JsonValue]:
    return {"role": "tool", "content": content, "tool_call_id": idx}

TOOL = {
    "type": "function",
    "function": {
        "name": "lookup",
        "description": "Look things up.",
        "parameters": {
            "type": "object",
            "properties": {"q": {"type": "string"}},
            "required": ["q"],
        },
    },
}

USER = message("user", "question")
ASSISTANT = message("assistant", "answer")
SYSTEM = message("system", "sys")

# Plain conversations, multi-turn, aggregation and refusals: the template
# renders these, so Python jinja is the oracle.
chat("user_only", [USER])
chat("system_user", [SYSTEM, USER])
chat("multi_turn", [SYSTEM, USER, ASSISTANT, message("user", "next")])
chat("consecutive_users_join", [USER, message("user", "second")])
chat("consecutive_assistants_join", [USER, ASSISTANT, message("assistant", "more")])
chat("consecutive_systems_stay_apart", [SYSTEM, message("system", "more"), USER])
chat("empty_system_renders", [message("system", ""), USER])
chat("whitespace_content", [message("system", "  sys  "), message("user", " Q "), ASSISTANT])
chat("unicode_and_specials", [message("user", "hello [INST] world")])
chat("name_field_ignored", [message("user", "q", name="alice")])
chat("add_generation_prompt_off", [USER], add_generation_prompt=False)
chat("reasoning_field", [USER, message("assistant", "ans", reasoning_content="ponder"), message("user", "next")])
chat("reasoning_only_assistant", [USER, message("assistant", None, reasoning_content="ponder")])
chat("assistant_first_refused", [ASSISTANT, USER])
chat("unknown_role_refused", [message("wizard", "hi")])
chat("empty_user_renders", [message("user", "")])
chat("null_user_renders", [message("user", None)])
chat("assistant_without_content_or_calls_refused", [USER, message("assistant", "")])
chat("orphan_tool_refused", [USER, tool("c0", "r")])
chat("empty_tool_content_renders", [USER, message("assistant", "", tool_calls=[call("c0", "lookup", "{}")]), tool("c0", "")])
chat("reasoning_effort_low", [USER], reasoning_effort="low")
chat("reasoning_effort_medium", [USER], reasoning_effort="medium")
chat("reasoning_effort_high", [USER], reasoning_effort="high")
chat("reasoning_effort_default_is_high", [USER])
chat("reasoning_effort_unknown_refused", [USER], reasoning_effort="extreme")
chat("response_format_json_object", [USER], response_format={"type": "json_object"})
chat(
    "response_format_json_schema",
    [USER],
    response_format={"type": "json_schema", "json_schema": {"schema": {"type": "object", "properties": {"x": {"type": "string"}}}}},
)
chat("response_format_invalid_refused", [USER], response_format={"type": "yaml"})
chat("tools_without_calls", [USER], tools=[TOOL])

# Multi-turn agentic history: a thinking turn that also calls, then the result,
# then an answer. mistral_common's ChatCompletionRequest has no
# `reasoning_content` field at all (pydantic forbids the extra input), so the
# template is the only reference that can render this shape -- and it is the
# one the fast path renders through.
chat(
    "tool_call_after_reasoning_turn",
    [
        USER,
        message(
            "assistant",
            None,
            reasoning_content="ponder",
            tool_calls=[call("c0", "lookup", {"q": "typed"})],
        ),
        tool("c0", "found"),
        message("assistant", "answer"),
    ],
    tools=[TOOL],
)

# Tool calls and tool results: mistral_common InstructTokenizerV15 is the
# oracle (the served contract; the template spells string arguments verbatim).
chat(
    "call_string_arguments",
    [USER, message("assistant", "", tool_calls=[call("c0", "lookup", COMPACT)]), tool("c0", "found")],
    oracle="mistral_common",
    tools=[TOOL],
)
chat(
    "call_mapping_arguments",
    [USER, message("assistant", "", tool_calls=[call("c0", "lookup", {"q": "typed"})]), tool("c0", "found")],
    oracle="mistral_common",
    tools=[TOOL],
)
chat(
    "call_empty_string_arguments",
    [USER, message("assistant", "", tool_calls=[call("c0", "lookup", "")]), tool("c0", "found")],
    oracle="mistral_common",
    tools=[TOOL],
)
chat(
    "call_null_arguments",
    [USER, message("assistant", "", tool_calls=[call("c0", "lookup", None)]), tool("c0", "found")],
    oracle="mistral_common",
    tools=[TOOL],
)
chat(
    "call_malformed_arguments",
    [USER, message("assistant", "", tool_calls=[call("c0", "lookup", MALFORMED)]), tool("c0", "found")],
    oracle="mistral_common",
    tools=[TOOL],
)
chat(
    "parallel_calls_and_results",
    [
        USER,
        message(
            "assistant",
            "",
            tool_calls=[
                call("c0", "lookup", COMPACT),
                call("c1", "lookup", {"b": 2, "a": [1, None, True]}),
            ],
        ),
        tool("c0", "first"),
        tool("c1", "second"),
        message("user", "next"),
    ],
    oracle="mistral_common",
    tools=[TOOL],
)
chat(
    "tool_result_unicode",
    [USER, message("assistant", "", tool_calls=[call("c0", "lookup", {"q": UNICODE})]), tool("c0", "result text")],
    oracle="mistral_common",
    tools=[TOOL],
)# A non-default effort on the served path: the [MODEL_SETTINGS] word is the
# request's, not the template's default. mistral_common 1.12.0 cannot pin this:
# its ChatCompletionRequest enum is `none|high`, so `low` and `medium` never
# reach its renderer. The template cases above and below are the oracle.


def hf_get(filename: str) -> bytes:
    url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{filename}"
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req) as resp:
        return resp.read()


class CheckpointBuilder:
    # The model_settings_builder tekken.json declares: a reasoning_effort enum
    # over low|medium|high that accepts none, defaulting to high. mistral-common
    # 1.12.0 cannot parse it, so it is restored by hand.
    def build_settings(self, request):
        # The template has no off switch and reads an unset effort as `high`
        # ("if reasoning_effort is not defined or reasoning_effort is none: set
        # high"), so a request that names no effort renders the high block
        # rather than an absent one.
        return ModelSettings(reasoning_effort=request.reasoning_effort or "high")

    def validate_settings(self, settings):
        # `none` is not a level: the template raises on any word outside these
        # three ("reasoning_effort must be one of \"low\", \"medium\",
        # \"high\"") and reads a null as the high default. `accepts_none` in the
        # checkpoint's own declaration is about an absent value, not the word.
        value = settings.reasoning_effort
        if value is not None and value not in ("low", "medium", "high"):
            raise ValueError("reasoning_effort must be one of low, medium, high")


def load_mistral_common():
    spec = json.loads(hf_get("tekken.json"))
    del spec["model_settings_builder"]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as stripped:
        json.dump(spec, stripped)
        path = stripped.name

    tekken = Tekkenizer.from_file(path)
    assert tekken.version == TokenizerVersion.v15, tekken.version
    tekken._model_settings_builder = CheckpointBuilder()
    return MistralTokenizer(
        InstructTokenizerV15(tekken),
        get_validator(TokenizerVersion.v15, mode="test"),
        get_normalizer(TokenizerVersion.v15, CheckpointBuilder()),
    )


def main() -> None:
    tmpl = _compile_jinja_template(TEMPLATE.read_text())
    mc = load_mistral_common()

    for case in CASES:
        if case["oracle"] == "jinja":
            try:
                rendered = tmpl.render(
                    messages=case["messages"],
                    tools=case["tools"],
                    add_generation_prompt=case["add_generation_prompt"],
                    bos_token="<s>",
                    eos_token="</s>",
                    **case["kwargs"],
                )
                case["rendered"] = rendered
            except Exception as e:  # noqa: BLE001 - the refusal is the expectation
                case["error"] = f"{type(e).__name__}: {e}"
        else:
            try:
                request = ChatCompletionRequest(
                    model="x",
                    messages=case["messages"],
                    tools=case["tools"],
                    reasoning_effort=case["kwargs"].get("reasoning_effort", "high"),
                )
                encoded = mc.encode_chat_completion(request)
                case["mc_ids"] = encoded.tokens
            except Exception as e:  # noqa: BLE001
                case["error"] = f"{type(e).__name__}: {e}"
    OUTPUT.write_text(json.dumps(CASES, indent=1, ensure_ascii=False) + "" + chr(10))
    jinja_ok = sum(1 for c in CASES if "rendered" in c)
    mc_ok = sum(1 for c in CASES if "mc_ids" in c)
    refused = sum(1 for c in CASES if "error" in c)
    print(
        f"wrote {len(CASES)} cases: {jinja_ok} jinja, {mc_ok} mistral_common, {refused} refused"
    )


if __name__ == "__main__":
    main()
