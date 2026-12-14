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

import json
from types import ModuleType

import jsonschema
import pytest
from scenarios import tool_call_bare_function_block as bare
from scenarios import tool_call_history_literals as literals
from scenarios import tool_call_required_null as required_null
from scenarios import tool_call_union_values as union_values
from scenarios._toolcall_replay import ReplayCase, check, payload, same_json

_TOOL = {
    "name": "apply_setting",
    "parameters": {
        "type": "object",
        "properties": {"value": {"type": ["string", "boolean"]}},
        "required": ["value"],
    },
}


def _response(content: str = "", *calls: dict[str, object]) -> str:
    tool_calls = [
        {
            "id": f"c{i}",
            "type": "function",
            "function": {
                "name": "apply_setting",
                "arguments": json.dumps(args),
            },
        }
        for i, args in enumerate(calls)
    ]
    message = {
        "role": "assistant",
        "content": content,
        "tool_calls": tool_calls,
    }
    return json.dumps({"choices": [{"message": message}]})


def test_same_json_keeps_types_apart() -> None:
    assert same_json({"a": [1, False, None]}, {"a": [1.0, False, None]})
    assert not same_json(False, 0)
    assert not same_json(True, 1)
    assert not same_json(37, "37")
    assert not same_json(None, "None")
    assert not same_json({"a": 1}, {"a": 1, "b": 2})


def test_check_requires_exactly_the_calls() -> None:
    case = ReplayCase("c", _TOOL, [{"value": False}, {"value": "x"}], "ask")
    assert check(_response("", {"value": False}, {"value": "x"}), case)[0]
    # Parallel calls may come back in any order.
    assert check(_response("", {"value": "x"}, {"value": False}), case)[0]
    ok, detail = check(_response("", {"value": "False"}, {"value": "x"}), case)
    assert not ok and "differ" in detail
    ok, detail = check(
        _response("", {"value": False}, {"value": "x"}, {"value": False}), case
    )
    assert not ok and "expected 2 calls, got 3" in detail


def test_check_refuses_call_markup_left_in_the_content() -> None:
    case = ReplayCase("c", _TOOL, [{"value": True}], "ask")
    ok, detail = check(
        _response("<function=apply_setting>\n</function>", {"value": True}),
        case,
    )
    assert not ok and "markup" in detail


def test_payload_replays_the_history() -> None:
    case = ReplayCase("c", _TOOL, [{"value": False}, {"value": "x"}], "ask")
    body = payload("m", case)
    roles = [message["role"] for message in body["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "tool", "user"]
    assert body["parallel_tool_calls"] is True
    assert body["temperature"] == 0
    history = body["messages"][2]["tool_calls"]
    assert [
        json.loads(c["function"]["arguments"]) for c in history
    ] == case.calls


@pytest.mark.parametrize(
    "module", [literals, bare, union_values, required_null]
)
def test_every_case_history_satisfies_its_schema(module: ModuleType) -> None:
    cases = module.cases()
    assert cases
    assert len({case.name for case in cases}) == len(cases)
    for case in cases:
        for args in case.calls:
            jsonschema.validate(args, case.tool["parameters"])


def test_a_fresh_ask_sends_no_history() -> None:
    case = ReplayCase(
        name="fresh",
        tool=_TOOL,
        calls=[{"value": 1}],
        ask="Set it to 1.",
        replay=False,
    )
    messages = payload("m", case)["messages"]
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[1]["content"] == "Set it to 1."
