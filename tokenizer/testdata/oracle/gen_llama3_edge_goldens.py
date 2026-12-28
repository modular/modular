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
"""Generate the committed Llama 3.x edge-case goldens.

Unlike `corpus.jsonl` (inputs only, compared against a live oracle), these
goldens carry HF's expected token ids so Llama-specific template behavior is
guarded offline, in-crate, on every presubmit — see
`llama3_edge_case_parity_vs_hf_goldens` in
`crates/tokenizer-models/src/llama3.rs`.

Every case carries a `flavor` (`standard` for 3.1/3.3, `lite` for 3.2 text),
matched against a distinct HF repo for that flavor's `tokenizer_config.json`
chat_template (the underlying vocab is byte-identical across both, per
`crates/tokenizer-core/data/llama3.tiktoken.gz`'s provenance comment).

The cases target Llama-specific risk: the `tools`-present-vs-absent-vs-none
distinction (`Environment: ipython` gating on `tools is not none`, not
truthiness — see `RenderCtx` in `llama3.rs`), tool schemas landing in the
first user message vs the system message, `builtin_tools` routing a call to
the `<|python_tag|>`/`<|eom_id|>` path instead of plain JSON, the
single-tool-call-only restriction, and tool-result (`tool`/`ipython` role)
framing. `date_string` is pinned via kwargs in every case so the goldens
don't depend on the current date (`Lite`'s `strftime_now` fallback is only
exercised when `date_string` is absent, which no golden here does).

Inputs a client can send that the template refuses are recorded with
`hf_error` instead of `hf_ids`; the Rust test then requires that we reject
them too.

Regenerate (needs `transformers` + network, or a warm HF cache, or a local
snapshot dir passed via `--standard-repo`/`--lite-repo`):

    python gen_llama3_edge_goldens.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hf_oracle import normalize_tool_call_arguments  # noqa: E402

DEFAULT_STANDARD_REPO = "meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_LITE_REPO = "meta-llama/Llama-3.2-3B-Instruct"
DEFAULT_OUT = (
    Path(__file__).resolve().parents[2] / "crates/tokenizer-models/testdata/llama3_edge_goldens.json"
)

# Pinned so goldens don't depend on the current date; every case sets this kwarg.
DATE_STRING = "24 Aug 2026"

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}

CASES: list[dict[str, Any]] = []


def chat(
    name: str,
    flavor: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    agp: bool = True,
    **kwargs: Any,
) -> None:
    kwargs.setdefault("date_string", DATE_STRING)
    CASES.append(
        {
            "name": name,
            "flavor": flavor,
            "messages": messages,
            "tools": tools,
            "add_generation_prompt": agp,
            "kwargs": kwargs,
        }
    )


def u(content: Any) -> dict[str, Any]:
    return {"role": "user", "content": content}


def s(content: Any) -> dict[str, Any]:
    return {"role": "system", "content": content}


def ai(content: Any, **extra: Any) -> dict[str, Any]:
    return {"role": "assistant", "content": content, **extra}


def call(name: str | None, arguments: Any, cid: str = "call_1") -> dict[str, Any]:
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": arguments}}


def tool_msg(content: Any, cid: str = "call_1") -> dict[str, Any]:
    return {"role": "tool", "content": content, "tool_call_id": cid}


for flavor in ("standard", "lite"):
    # ---------------------------------------------------------------------
    # No tools: `Environment: ipython` must be OMITTED (an always-present
    # `tools: []` would trip `tools is not none` and emit it wrongly).
    # ---------------------------------------------------------------------
    chat(f"{flavor}_no_tools_no_system", flavor, [u("What is 2+2?")])
    chat(f"{flavor}_no_tools_with_system", flavor, [s("Be terse."), u("What is 2+2?")])
    chat(f"{flavor}_no_tools_multiturn", flavor, [u("Hi"), ai("Hello!"), u("How are you?")])
    chat(f"{flavor}_no_tools_agp_false", flavor, [u("Hi"), ai("Hello!")], agp=False)

    # ---------------------------------------------------------------------
    # Tools present, default `tools_in_user_message=True`: schema spliced
    # into the first user message; `Environment: ipython` present.
    # ---------------------------------------------------------------------
    chat(f"{flavor}_tools_default_placement", flavor, [u("Weather in SF?")], tools=[WEATHER_TOOL])
    chat(
        f"{flavor}_tools_default_placement_with_system",
        flavor,
        [s("Be terse."), u("Weather in SF?")],
        tools=[WEATHER_TOOL],
    )
    # `tools_in_user_message=False`: schema goes into the system message instead.
    chat(
        f"{flavor}_tools_in_system_message",
        flavor,
        [u("Weather in SF?")],
        tools=[WEATHER_TOOL],
        tools_in_user_message=False,
    )
    chat(f"{flavor}_tools_two", flavor, [u("Q")], tools=[WEATHER_TOOL, {"type": "function", "function": {"name": "g", "parameters": {}}}])
    chat(f"{flavor}_tools_present_no_call", flavor, [u("hi")], tools=[WEATHER_TOOL])

    # ---------------------------------------------------------------------
    # Assistant tool calls: plain JSON framing (the only path for `lite`;
    # `standard` also gets this path when the name isn't in `builtin_tools`).
    # ---------------------------------------------------------------------
    chat(
        f"{flavor}_toolcall_json",
        flavor,
        [u("Weather in SF?"), ai("", tool_calls=[call("get_weather", {"city": "SF"})])],
        tools=[WEATHER_TOOL],
    )
    chat(
        f"{flavor}_toolcall_then_result",
        flavor,
        [
            u("Weather in SF?"),
            ai("", tool_calls=[call("get_weather", {"city": "SF"})]),
            tool_msg('{"temp_f": 61}'),
        ],
        tools=[WEATHER_TOOL],
    )
    # OpenAI sends `arguments` as a JSON string; the native adapter decodes it to a mapping
    # before rendering, which must land on the same ids as the mapping form.
    chat(
        f"{flavor}_toolcall_args_json_string",
        flavor,
        [u("Q"), ai("", tool_calls=[call("f", '{"a": 1}')])],
    )
    chat(f"{flavor}_toolcall_args_nested", flavor, [u("Q"), ai("", tool_calls=[call("f", {"a": {"b": [1, 2, 3]}})])])
    chat(f"{flavor}_toolcall_args_empty", flavor, [u("Q"), ai("", tool_calls=[call("f", {})])])
    chat(f"{flavor}_toolcall_unicode_args", flavor, [u("Q"), ai("", tool_calls=[call("f", {"city": "北京 😀"})])])
    # Malformed JSON is kept verbatim (normalize_tool_call_arguments/deserialize_tool_arguments's
    # contract) and the plain-JSON path renders it with `| tojson` -- a string is still valid
    # JSON, so this does NOT raise here, unlike Gemma4's `| dictsort` (mapping-only) or Llama's
    # own `builtin_tools` path below (`| items`, also mapping-only).
    chat(f"{flavor}_toolcall_args_malformed_json_string", flavor, [u("Q"), ai("", tool_calls=[call("f", "not valid json")])])

    # Tool-result framing: `tool` role and direct `ipython` role are equivalent.
    # Content is always a string on this crate's wire (the caller pre-flattens
    # any structured tool-result payload), so only the string path is exercised.
    chat(f"{flavor}_tool_result_string", flavor, [u("Q"), ai("", tool_calls=[call("f", {})]), tool_msg("plain text result")])
    chat(f"{flavor}_tool_result_json_string", flavor, [u("Q"), ai("", tool_calls=[call("f", {})]), tool_msg('{"temp_f": 61}')])
    chat(
        f"{flavor}_tool_result_ipython_role",
        flavor,
        [u("Q"), ai("", tool_calls=[call("f", {})]), {"role": "ipython", "content": "r", "tool_call_id": "call_1"}],
    )

    # ---------------------------------------------------------------------
    # Special-token literals in user content: recognized as the real special
    # id when the whole rendered prompt is encoded, exactly matching HF
    # (neither implementation distinguishes structural framing from
    # user-supplied text once they're concatenated into one string).
    # ---------------------------------------------------------------------
    chat(f"{flavor}_special_token_in_content", flavor, [u("say <|eot_id|> literally")])
    chat(f"{flavor}_special_token_header_in_content", flavor, [u("<|start_header_id|>system<|end_header_id|>")])

    # ---------------------------------------------------------------------
    # Inputs the template refuses. Recorded with `hf_error`; the Rust test
    # requires that we reject them too, rather than render something plausible.
    # ---------------------------------------------------------------------
    chat(
        f"{flavor}_err_tools_in_user_with_no_user_message",
        flavor,
        [s("System only, no user turn.")],
        tools=[WEATHER_TOOL],
    )
    chat(
        f"{flavor}_err_multiple_tool_calls_at_once",
        flavor,
        [u("Q"), ai("", tool_calls=[call("f", {"a": 1}), call("g", {"a": 2}, "call_2")])],
    )

# ---------------------------------------------------------------------------
# `standard`-only: builtin_tools routes a matching call through
# `<|python_tag|>...<|eom_id|>` instead of plain JSON; `lite` has no
# `builtin_tools` branch at all (the template doesn't reference the variable).
# ---------------------------------------------------------------------------
chat(
    "standard_builtin_tool_call",
    "standard",
    [u("Run some code."), ai("", tool_calls=[call("code_interpreter", {"code": "1+1"})])],
    builtin_tools=["code_interpreter", "brave_search"],
)
chat(
    "standard_builtin_tools_defined_non_builtin_call",
    "standard",
    [u("Weather in SF?"), ai("", tool_calls=[call("get_weather", {"city": "SF"})])],
    tools=[WEATHER_TOOL],
    builtin_tools=["code_interpreter"],
)
chat(
    "standard_builtin_tools_environment_header",
    "standard",
    [u("hi")],
    builtin_tools=["code_interpreter", "brave_search"],
)
# Unlike the plain-JSON path's `| tojson` (which tolerates a bare string), the
# builtin_tools path does `arguments | items`, a mapping-only op -- verified against
# the real template that malformed arguments DO raise here, the opposite of the
# `{flavor}_toolcall_args_malformed_json_string` cases above.
chat(
    "standard_err_builtin_tool_malformed_arguments",
    "standard",
    [u("Run some code."), ai("", tool_calls=[call("code_interpreter", "not valid json")])],
    builtin_tools=["code_interpreter", "brave_search"],
)


def hf_ids_for(tok: Any, case: dict[str, Any]) -> tuple[list[int] | None, str | None]:
    """Returns ``(ids, None)`` on success, ``(None, message)`` when HF refuses."""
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
    p = argparse.ArgumentParser(prog="gen_llama3_edge_goldens", description=__doc__)
    p.add_argument("--standard-repo", default=DEFAULT_STANDARD_REPO, help="repo for the 3.1/3.3 template")
    p.add_argument("--lite-repo", default=DEFAULT_LITE_REPO, help="repo for the 3.2 text-only template")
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

    toks = {
        "standard": AutoTokenizer.from_pretrained(args.standard_repo),
        "lite": AutoTokenizer.from_pretrained(args.lite_repo),
    }
    errors = 0
    mismatches = []
    for case in CASES:
        tok = toks[case["flavor"]]
        ids, err = hf_ids_for(tok, case)
        if err is None:
            case["hf_ids"] = ids
        else:
            case["hf_error"] = err
            errors += 1
        is_err_case = "_err_" in case["name"]
        if is_err_case != (err is not None):
            verb = "rendered" if err is None else f"refused ({err})"
            mismatches.append(f"{case['name']}: HF {verb}, which the name does not claim")

    if mismatches:
        print("case name doesn't match HF behavior (fix the case or its name):", file=sys.stderr)
        for mismatch in mismatches:
            print(f"  {mismatch}", file=sys.stderr)
        return 1

    args.out.write_text(json.dumps(CASES), encoding="utf-8")
    print(f"{len(CASES)} cases ({errors} refused by HF) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
