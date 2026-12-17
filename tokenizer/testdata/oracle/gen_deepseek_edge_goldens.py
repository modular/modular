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
"""Generate the committed DeepSeek V3-line edge-case goldens.

The DeepSeek framing is written in Rust, so the corpus parity job only
samples it. These goldens carry HF's token ids for every flavor, so the
framing's behavior is pinned offline on every presubmit; see
`deepseek_edge_case_parity_vs_hf_goldens` in
`crates/tokenizer-models/src/deepseek_v3.rs`.

The cases target special-token strings inside message content. HF renders the
template to one string and encodes it with the checkpoint's `tokenizer.json`,
which matches added tokens wherever they appear, so a `<think>` or a role
marker a client types becomes that token's id. Each flavor names a
different set: V3 and V3-0324 keep ids 128796-128799 as placeholders, so
`<think>` is ordinary text there, and the R1 line has no search markers. Every
string is placed in each slot the framing encodes content from: user, system,
an earlier reply, a reply cut at its last `</think>`, content before tool
calls, tool-call arguments and tool output.

Every case is replayed through the model name, so the goldens also pin which
flavor each checkpoint's name selects.

The ids come from `apply_chat_template(tokenize=True)`, as the live parity
oracle computes them, and are checked against the checkpoint's own
`tokenizer.json` encoding of the rendered string; generation stops if the two
disagree. Tool-call arguments stay JSON strings, as the per-message families
receive them.

Inputs a template refuses are recorded with `hf_error` instead of `hf_ids`.
R1-0528's template refuses a tool-call turn whose content is null; vLLM and
SGLang render null content as "", so those cases also carry
`hf_ids_null_as_empty`, HF's ids with that normalization, which is what the
replay compares against.

Regenerate (needs `transformers` + network, or a warm HF cache):

    python gen_deepseek_edge_goldens.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from transformers import AutoTokenizer

DEFAULT_OUT = (
    Path(__file__).resolve().parents[2]
    / "crates/tokenizer-models/testdata/deepseek_edge_goldens.json"
)

# One checkpoint per flavor the framing reproduces. V3.2 ships an encoding
# script rather than a template, so it has no HF chat reference.
REPOS = {
    "v3": "deepseek-ai/DeepSeek-V3",
    "v3-0324": "deepseek-ai/DeepSeek-V3-0324",
    "v3.1": "deepseek-ai/DeepSeek-V3.1",
    "v3.1-terminus": "deepseek-ai/DeepSeek-V3.1-Terminus",
    "v3.2-exp": "deepseek-ai/DeepSeek-V3.2-Exp",
    "r1": "deepseek-ai/DeepSeek-R1",
    "r1-0528": "deepseek-ai/DeepSeek-R1-0528",
    "r1-0528-v2": "nvidia/DeepSeek-R1-0528-FP4-V2",
}


def marker(name: str) -> str:
    """DeepSeek's spelling of a special token: `name` between fullwidth bars."""
    return f"<\N{FULLWIDTH VERTICAL LINE}{name}\N{FULLWIDTH VERTICAL LINE}>"


SPECIALS = {
    "think": "<think>",
    "unthink": "</think>",
    "user": marker("User"),
    "assistant": marker("Assistant"),
    "eos": marker("end▁of▁sentence"),
    "calls": marker("tool▁calls▁begin"),
    "sep": marker("tool▁sep"),
    "search": marker("search▁begin"),
}


def u(content: Any) -> dict[str, Any]:
    return {"role": "user", "content": content}


def ai(content: Any, **extra: Any) -> dict[str, Any]:
    return {"role": "assistant", "content": content, **extra}


def call(name: str, arguments: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def slots(s: str) -> dict[str, list[dict[str, Any]]]:
    """The conversations placing `s` in each content slot."""
    weather = call("get_weather", '{"city": "SF"}')
    return {
        "user": [u(f"Hi {s} there")],
        "system": [{"role": "system", "content": f"sys {s} x"}, u("hi")],
        "reply": [u("q"), ai(f"a {s} b"), u("q2")],
        "cut_reply": [u("q"), ai(f"<think>r</think>a {s} b"), u("q2")],
        "content_before_calls": [
            u("q"),
            ai(f"c {s} d", tool_calls=[weather]),
            {"role": "tool", "content": "sunny"},
        ],
        "tool_arguments": [
            u("q"),
            ai(
                None,
                tool_calls=[
                    call("get_weather", json.dumps({"city": f"S{s}F"}))
                ],
            ),
            {"role": "tool", "content": "sunny"},
        ],
        "tool_output": [
            u("q"),
            ai(None, tool_calls=[weather]),
            {"role": "tool", "content": f"out {s} x"},
        ],
    }


CASES: list[dict[str, Any]] = [
    {
        "name": f"{flavor}_{slot}_{label}",
        "repo": repo,
        "messages": messages,
        "add_generation_prompt": True,
    }
    for flavor, repo in REPOS.items()
    for label, special in SPECIALS.items()
    for slot, messages in slots(special).items()
]


def null_content_as_empty(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """`messages` with null content rendered as "", as vLLM and SGLang do."""
    return [
        {**m, "content": ""} if m.get("content") is None else m
        for m in messages
    ]


def hf_ids_for(
    tok: Any, raw: Any, case: dict[str, Any], messages: list[dict[str, Any]]
) -> tuple[list[int] | None, str | None]:
    """Returns ``(ids, None)`` on success, ``(None, message)`` when HF refuses."""
    try:
        rendered = tok.apply_chat_template(
            messages,
            add_generation_prompt=case["add_generation_prompt"],
            tokenize=False,
        )
        ids = tok.apply_chat_template(
            messages,
            add_generation_prompt=case["add_generation_prompt"],
            tokenize=True,
        )
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"
    if hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    ids = list(ids)
    shipped = raw.encode(rendered, add_special_tokens=False).ids
    if ids != shipped:
        raise SystemExit(
            f"{case['name']}: transformers' ids disagree with {case['repo']}'s own "
            f"tokenizer.json on the rendered prompt {rendered!r}"
        )
    return ids, None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="gen_deepseek_edge_goldens", description=__doc__
    )
    p.add_argument(
        "--out", type=Path, default=DEFAULT_OUT, help="goldens file to write"
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    names = [c["name"] for c in CASES]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        print(f"duplicate case names: {sorted(dupes)}", file=sys.stderr)
        return 1

    toks = {}
    for repo in REPOS.values():
        toks[repo] = (
            AutoTokenizer.from_pretrained(repo),
            Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json")),
        )
    errors = 0
    for case in CASES:
        ids, err = hf_ids_for(*toks[case["repo"]], case, case["messages"])
        if err is None:
            case["hf_ids"] = ids
            continue
        case["hf_error"] = err
        errors += 1
        normalized = null_content_as_empty(case["messages"])
        if normalized == case["messages"]:
            continue
        ids, err = hf_ids_for(*toks[case["repo"]], case, normalized)
        if err is not None:
            print(
                f"{case['name']}: refused even with null content as '': {err}",
                file=sys.stderr,
            )
            return 1
        case["hf_ids_null_as_empty"] = ids

    args.out.write_text(json.dumps(CASES, ensure_ascii=False), encoding="utf-8")
    print(f"{len(CASES)} cases ({errors} refused by HF) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
