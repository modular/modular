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
"""Generate the committed Hy4 VL edge-case goldens.

Reference: tencent/Hy4-FP8 rev d063b585 (tokenizer.json + chat_template.jinja)
through transformers, rendered as vLLM 7bce843 serves a request:

- every case of gen_hy4_edge_goldens.py, with its kwargs mapping and
  tool-argument decoding, plus the image-marker text cases and the
  list-content and tool cases below;
- each tool as `ChatCompletionToolsParam.model_dump()` gives it to the
  template (`vllm_tool`), so a tool's keys render in `FunctionDefinition`
  order whatever order the client sent;
- list content as vLLM's served Rust frontend renders it: the template
  gets the parts (`renderer/hf/format.rs` finds that it renders them) and
  writes them in order with nothing between them, an image as image start +
  one pad + image end. The pad run's length is the media path's.

`hf_text` is the prompt the reference encoded.

Regenerate (needs transformers and a warm HF cache or network):

    python gen_hy4_vl_edge_goldens.py
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_hy4_edge_goldens as g  # noqa: E402

REPO = "tencent/Hy4-FP8"
REVISION = "d063b5853ecf56e0776266dab28305fc17a137cc"
DEFAULT_OUT = (
    Path(__file__).resolve().parents[2]
    / "crates/tokenizer-models/testdata/hy4_vl_edge_goldens.json"
)
IMAGE = {"type": "image_url", "image_url": {"url": "x"}}
IMAGE_TEXT = (
    "<｜hy_image▁start:opensource｜><｜hy_image▁pad:opensource｜>"
    "<｜hy_image▁end:opensource｜>"
)


def vllm_tool(tool: Any) -> Any:
    """A tool as vLLM's pydantic models dump it; one with no `function` is
    left as sent (vLLM refuses it, the template renders it flat)."""
    fn = tool.get("function") if isinstance(tool, dict) else None
    if not isinstance(fn, dict):
        return tool
    out = {
        "name": fn["name"],
        "description": fn.get("description"),
        "parameters": fn.get("parameters"),
    }
    for key in ("strict", "defer_loading"):
        if fn.get(key) is not None:
            out[key] = fn[key]
    if "defer_loading" not in out and tool.get("defer_loading") is not None:
        out["defer_loading"] = tool["defer_loading"]
    return {"type": "function", "function": out}


def add_vl_cases() -> None:
    text, chat, u, s, a = g.text, g.chat, g.u, g.s, g.a

    def t(value: str) -> dict[str, str]:
        return {"type": "text", "text": value}

    vision = [
        "<｜hy_image▁start:opensource｜>",
        "<｜hy_image▁end:opensource｜>",
        "<｜hy_image▁pad:opensource｜>",
        "<｜hy_image▁newline:opensource｜>",
        "<｜hy_video▁start:opensource｜>",
        "<｜hy_video▁end:opensource｜>",
        "<｜hy_video▁pad:opensource｜>",
        "<｜hy_place▁holder▁no▁108｜>",
        "<｜hy_place▁holder▁no▁121｜>",
    ]
    text("vl_vision_glued", "".join(vision))
    for i, token in enumerate(vision):
        text(f"vl_vision_{i:02d}_in_context", f"a{token}b {token}\n{token}中  {token}\t")
    text("vl_image_span", f"{IMAGE_TEXT}\nDescribe this image.")
    text("vl_old_grounding_spellings", "<box:opensource>1</box:opensource><ref:opensource>x</ref:opensource>")
    text("vl_vision_near_misses", "<image> <｜hy_image_pad:opensource｜> <|hy_image▁pad:opensource|>")

    chat("vl_image_only", [u([IMAGE])])
    chat("vl_image_then_text", [u([IMAGE, t("Describe this image.")])])
    chat("vl_text_then_image", [u([t("What is in it?"), IMAGE])])
    chat("vl_two_images_text_between", [u([IMAGE, t("a"), IMAGE, t("b")])])
    chat("vl_text_parts_only", [u([t("line one"), t("line two")])])
    chat("vl_empty_text_part", [u([IMAGE, t("")])])
    chat("vl_image_with_system", [s("You see images."), u([t("Describe:"), IMAGE])])
    chat(
        "vl_image_earlier_turn",
        [u([IMAGE, t("What is it?")]), a("A cat.", reasoning_content="look"), u("And its color?")],
    )
    chat("vl_image_no_think", [u([IMAGE, t("Describe.")])], reasoning_effort="none")
    chat("vl_image_with_tools", [u([IMAGE, t("Weather where this is?")])], tools=[g.WEATHER])
    chat("vl_image_gen_prompt_off", [u([IMAGE, t("Describe.")])], add_generation_prompt=False)
    chat("vl_two_images_add_vision_id", [u([IMAGE, t("a"), IMAGE, t("b")])], add_vision_id=True)
    chat("vl_image_in_system", [s([IMAGE, t("You see images.")]), u("Describe.")])

    # Tool dicts in the client's key order; the reference renders vLLM's.
    weather = g.WEATHER["function"]
    reordered = {
        "type": "function",
        "function": {k: weather[k] for k in ("parameters", "description", "name")},
    }
    no_description = {
        "type": "function",
        "function": {"parameters": weather["parameters"], "name": "get_weather"},
    }
    null_description = {
        "type": "function",
        "function": {"parameters": weather["parameters"], "description": None, "name": "get_weather"},
    }
    tool_level_defer = {"type": "function", "defer_loading": True, "function": {"name": "later"}}
    chat("vl_tool_keys_client_order", [u("weather in Paris?")], tools=[reordered])
    chat("vl_tool_without_description", [u("weather?")], tools=[no_description, g.SEARCH])
    chat("vl_tool_null_description", [s("Use tools."), u("weather?")], tools=[null_description])
    chat("vl_tool_level_defer_loading", [u("x")], tools=[g.WEATHER, tool_level_defer])
    chat(
        "vl_tool_call_client_order",
        [
            u("weather in Paris?"),
            a("", tool_calls=[g.call("c1", "get_weather", '{"city": "Paris", "days": 3}')]),
            g.tool("c1", '{"temp": 21}'),
        ],
        tools=[reordered],
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="goldens file to write")
    args = p.parse_args()
    add_vl_cases()
    cases: list[dict[str, Any]] = g.CASES
    names = [c["name"] for c in cases]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        print(f"duplicate case names: {sorted(dupes)}", file=sys.stderr)
        return 1

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(REPO, revision=REVISION)
    assert len(tok) == 120_832, f"tokenizer length {len(tok)}"
    assert tok.convert_tokens_to_ids("<｜hy_image▁pad:opensource｜>") == 120_120
    for case in cases:
        if case["kind"] == "chat":
            case["max_kwargs"] = g.normalize_hy4_reasoning_kwargs(case["kwargs"])
            served = copy.deepcopy(case)
            if case["tools"] is not None:
                served["tools"] = [vllm_tool(t) for t in case["tools"]]
            rendered, err = g.render(tok, served)
            if case["name"].startswith("err_") != (err is not None):
                print(f"{case['name']}: HF {'refused' if err else 'accepted'} it ({err})", file=sys.stderr)
                return 1
            if err is not None:
                case["hf_error"] = err
                continue
            case["hf_text"] = rendered
            ids = tok.encode(rendered, add_special_tokens=False)
        else:
            ids = tok.encode(case["text"], add_special_tokens=False)
        case["hf_ids"] = list(ids)
        case["hf_decode_skip"] = tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    args.out.write_text(json.dumps(cases, ensure_ascii=False, indent=None), encoding="utf-8")
    chats = sum(c["kind"] == "chat" for c in cases)
    print(f"{len(cases)} cases ({chats} chat) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
