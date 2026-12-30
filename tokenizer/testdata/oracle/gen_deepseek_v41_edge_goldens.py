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
"""Generates V4.1 goldens from the checkpoint's Python encoding.py and HF BPE.

Requires --encoding and --official pointing to the reference encoding.py and
its five encoding/tests input/output pairs. Only tokenizer JSONs are fetched,
from the pinned NVIDIA revision. The source digests are recorded in the output.

Every prompt and its ids come from the reference: `encode_messages` renders
the prompt, and `tokenize_prompt` encodes it, placing control tokens only
where the template does. MAX's `encoding_dsv41.py` must render each prompt
byte for byte. Where the reference refuses caller text that holds the image
placeholder, MAX encodes that text as text; those cases render with the
refusal lifted and are marked `deviation`.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import struct
import sys
from pathlib import Path

import tokenizers
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer, normalizers, Regex

REPO = "nvidia/DeepSeek-V4.1-Flash-NVFP4"
REVISION = "3431dde3247c13b5957f682b1e3c6fcae2566079"
TOKENIZER_SHA = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
MAP_SHA = "c60a86322ec17b4142bfef3c57a8d81fb428550cdf487f88a4320cb59fe46481"
OUT = Path(__file__).resolve().parents[2] / "crates/tokenizer-models/testdata"


def flags(mode):
    """The request flags that ask for `mode`; the encoder's own argument is `thinking_mode`.

    A request's `thinking_mode` is not read by MAX Serve, so requests spell the mode
    as `thinking: false` for chat and as no flag for thinking.
    """
    return {"thinking": False} if mode == "chat" else {}


class FastTokenizer:
    """Stands in for a Hugging Face fast tokenizer; `tokenize_prompt` reads only its backend."""

    def __init__(self, backend):
        self.backend_tokenizer = backend


def reference_prompt(reference, messages, options):
    """Renders `messages` with the reference, and whether its image-placeholder refusal was lifted.

    The refusals read the module's `IMAGE_PLACEHOLDER`; image blocks render
    the placeholder through `_process_image_blocks`'s default argument, so
    they still render as the image token.
    """
    try:
        return reference.encode_messages(copy.deepcopy(messages), **copy.deepcopy(options)), False
    except ValueError as error:
        if reference.IMAGE_PLACEHOLDER not in str(error):
            raise
    placeholder = reference.IMAGE_PLACEHOLDER
    reference.IMAGE_PLACEHOLDER = "\ufdd0no caller text holds this\ufdd0"
    try:
        return reference.encode_messages(copy.deepcopy(messages), **copy.deepcopy(options)), True
    finally:
        reference.IMAGE_PLACEHOLDER = placeholder


def resolve_thinking(kwargs):
    """MAX Serve's rules, from `deepseekV41/reasoning_effort.py` on `main`, over the reference.

    `thinking` or `enable_thinking`, when either is present, turns thinking on if either is
    truthy (a present null is false); with neither, thinking is on. `reasoning_effort="none"`
    is chat. The names the reference has no level for take the budget DeepSeek's API maps
    them to: `minimal` is `low`, `medium` and `xhigh` are `high`, and `ultra` is `max`. A
    request's `thinking_mode` is never read. Everything else reaches the reference encoder
    unchanged, which refuses what it does not know.
    """
    if "thinking" in kwargs or "enable_thinking" in kwargs:
        mode = "thinking" if kwargs.get("thinking") or kwargs.get("enable_thinking") else "chat"
    else:
        mode = "thinking"
    effort = kwargs.get("reasoning_effort")
    if effort == "none":
        return "chat", None
    effort = {"minimal": 50, "medium": 75, "xhigh": 75, "ultra": 100}.get(effort, effort) if isinstance(effort, str) else effort
    return mode, effort


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoding", type=Path, required=True)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location("v41_reference", args.encoding)
    assert spec and spec.loader
    encoder = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = encoder
    spec.loader.exec_module(encoder)
    head_encoding = (
        Path(__file__).resolve().parents[3]
        / "max/python/max/pipelines/architectures/deepseekV41/encoding_dsv41.py"
    )
    head_spec = importlib.util.spec_from_file_location(
        "deepseek_v41_head_encoding", head_encoding
    )
    assert head_spec and head_spec.loader
    head_encoder = importlib.util.module_from_spec(head_spec)
    sys.modules[head_spec.name] = head_encoder
    head_spec.loader.exec_module(head_encoder)
    tok_path = Path(hf_hub_download(REPO, "tokenizer.json", revision=REVISION))
    assert hashlib.sha256(tok_path.read_bytes()).hexdigest() == TOKENIZER_SHA
    tok = FastTokenizer(Tokenizer.from_file(str(tok_path)))
    cases = []

    def chat(name, messages, tools=None, agp=True, **kwargs):
        case = {"name": name, "kind": "chat", "messages": messages, "tools": tools,
                "add_generation_prompt": agp, "kwargs": kwargs}
        prepared = copy.deepcopy(messages)
        # Tools and response_format attach to conversation[0], inserting an
        # empty system message there when needed (MAX's deepseekV4_modulev3/tokenizer.py).
        if tools:
            if not prepared or prepared[0]["role"] != "system":
                prepared.insert(0, {"role": "system", "content": ""})
            prepared[0]["tools"] = tools
        if kwargs.get("response_format"):
            if not prepared or prepared[0]["role"] != "system":
                prepared.insert(0, {"role": "system", "content": ""})
            prepared[0]["response_format"] = kwargs["response_format"]
        mode, effort = resolve_thinking(kwargs)
        options = {"thinking_mode": mode, "reasoning_effort": effort,
                   "drop_thinking": kwargs.get("drop_thinking", True),
                   "add_default_bos_token": kwargs.get("add_default_bos_token", True),
                   "context": kwargs.get("context")}

        def strip_generation_prompt(prompt):
            if not agp and prepared and prepared[-1]["role"] in ("user", "tool", "system"):
                for tail in [encoder.ASSISTANT_SP_TOKEN + encoder.thinking_start_token,
                             encoder.ASSISTANT_SP_TOKEN + encoder.thinking_end_token]:
                    if prompt.endswith(tail):
                        end = len(prompt) - len(tail)
                        spans = tuple(span for span in getattr(prompt, "special_spans", ()) if span[1] <= end)
                        return encoder._Prompt(prompt[:end], spans)
            return prompt

        try:
            reference, deviation = reference_prompt(encoder, prepared, options)
        except Exception as error:
            reference, deviation = error, False
        try:
            prompt = head_encoder.encode_messages(copy.deepcopy(prepared), **copy.deepcopy(options))
        except Exception as error:
            assert isinstance(reference, Exception), f"{name}: MAX refuses what the reference renders: {error}"
            case["ref_error"] = type(reference).__name__
            cases.append(case)
            return case
        assert not isinstance(reference, Exception), f"{name}: MAX renders what the reference refuses: {reference}"
        reference = strip_generation_prompt(reference)
        assert strip_generation_prompt(prompt) == reference, f"{name}: MAX's prompt differs from the reference"
        if deviation:
            case["deviation"] = "the reference refuses caller text holding the image placeholder; MAX encodes it as text"
        case["ref_prompt"] = str(reference)
        case["ref_ids"] = encoder.tokenize_prompt(reference, tok)
        cases.append(case)
        return case

    def u(content="Hi", **extra): return {"role": "user", "content": content, **extra}
    def ai(content="Answer", **extra): return {"role": "assistant", "content": content, **extra}
    def call(arguments, name="weather", cid="c1", **extra):
        return {"id": cid, "type": "function", "function": {"name": name, "arguments": arguments}, **extra}
    tool = {"type": "function", "function": {"name": "weather", "description": "天気", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}
    history = [u("First"), ai("Answer", reasoning_content="Earlier thought"), u("Second")]
    for i in range(1, 6):
        source = json.loads((args.official / f"test_input_{i}.json").read_text())
        if isinstance(source, list):
            source = {"messages": source}
        case = chat(f"official_{i}", source["messages"], source.get("tools"),
                    **flags(source.get("thinking_mode") or "chat"),
                    reasoning_effort=source.get("reasoning_effort"),
                    context=source.get("context"))
        assert case["ref_prompt"] == (args.official / f"test_output_{i}.txt").read_text(), f"official {i}"
        case["official_input_sha256"] = hashlib.sha256((args.official/f"test_input_{i}.json").read_bytes()).hexdigest()
        case["official_output_sha256"] = hashlib.sha256((args.official/f"test_output_{i}.txt").read_bytes()).hexdigest()
    chat("err_null_user", [u(None)])
    chat("err_nonstring_block", [u([{"type":"text","text":None}])])
    chat("empty_messages", [])
    chat("empty_messages_no_generation", [], agp=False)
    chat("mid_system_tools", [u(), {"role":"system","content":"Later"}], tools=[tool])
    chat("tools_empty_messages", [], tools=[tool])
    chat("effort_none", [u()], reasoning_effort="none")
    chat("effort_none_thinking_true", [u()], thinking=True, reasoning_effort="none")
    chat("thinking_true", [u()], thinking=True)
    chat("thinking_false", [u()], thinking=False)
    chat("thinking_null", [u()], thinking=None)
    chat("enable_thinking_false", [u()], enable_thinking=False)
    chat("thinking_false_enable_true", [u()], thinking=False, enable_thinking=True)
    chat("thinking_true_enable_false", [u()], thinking=True, enable_thinking=False)
    for mode in ["thinking", "chat"]:
        for effort in [None, 1, 50, 100, "low", "high", "max", 0, 101, -1, 1.0, True, False, "medium", "minimal", "xhigh", "ultra", "brutal", "HIGH", {}, []]:
            chat(f"effort_{mode}_{effort!r}", history, **flags(mode), reasoning_effort=effort)
        for drop in [True, False]:
            chat(f"history_{mode}_{drop}", history, **flags(mode), drop_thinking=drop)
            chat(f"tools_history_{mode}_{drop}", history, tools=[tool], **flags(mode), drop_thinking=drop)
        chat(f"mid_system_{mode}", [u(), ai(), {"role":"system","content":"New instructions"}], **flags(mode))
        chat(f"first_system_{mode}", [{"role":"system","content":"Be brief"}, u()], tools=[tool], **flags(mode))
        chat(f"response_format_{mode}", [u()], response_format={"type":"object", "number":1.0}, **flags(mode))
        chat(f"no_generation_{mode}", history, agp=False, **flags(mode))
    arguments = [{"positive":2**64,"negative":-(2**63)-1}, json.dumps({"positive":2**64,"negative":-(2**63)-1}), {"city":"München", "n":1.0, "huge":9223372036854775807, "a":[False,None], "obj":{"x":2}}, '{"city":"東京"}', json.dumps('{"city":"London"}'), 'raw', '[1,2]', 1, None, '', '"raw"']
    for i, arguments in enumerate(arguments):
        chat(f"arguments_{i}", [u(), ai("", reasoning_content="Reason", tool_calls=[call(arguments)]), {"role":"tool","content":"Result","tool_call_id":"c1"}], tools=[tool])
    chat("sorted_parallel_results", [u(), ai("", tool_calls=[call({},cid="a"),call({},cid="b")]), {"role":"tool","content":"Second","tool_call_id":"b"}, u("Between"), {"role":"tool","content":"First","tool_call_id":"a"}], tools=[tool])
    chat("orphan_tool", [{"role":"tool","content":None}])
    chat("consecutive_users", [u("one"),u("two"),u("three")])
    chat("namespaced_call", [u(), ai("", tool_calls=[call({"x":"test"},name="space::weather")])], tools=[{**tool,"namespace":{"name":"space","description":"Namespace"}}])
    chat("namespaced_function_key_order", [u()], tools=[{"type":"function","function":{"name":"weather","namespace":{"name":"space","description":"NS"},"description":"D","parameters":tool["function"]["parameters"]}}])
    chat("namespaced_explicit_call", [u(), ai("", tool_calls=[call({},namespace="space")])])
    chat("err_namespace_conflict", [u(), ai("",tool_calls=[call({},name="space::weather",namespace="other")])])
    chat("err_namespace_description", [u()], tools=[{**tool,"namespace":{"name":"space","description":42}}])
    chat("err_namespace_function_description", [u()], tools=[{"type":"function","function":{"name":"weather","description":42},"namespace":{"name":"space","description":"Space"}}])
    chat("err_namespace_nested", [u(), ai("",tool_calls=[call({},name="space::nested::weather")])])
    chat("images", [u([{"type":"text","text":"First"},{"type":"image_url","image_url":{"url":"image1"}},{"type":"text","text":"Second"},{"type":"image","data":"bytes"}])])
    chat("image_with_placeholder_literals", [
        {"role":"system","content":"system <｜deepseek_image｜>","tools":[tool]},
        u("earlier <｜deepseek_image｜>"),
        ai("", reasoning_content="reason <｜deepseek_image｜>",
           tool_calls=[call({"quoted":"<｜deepseek_image｜>"})]),
        {"role":"tool","tool_call_id":"c1","content":"result <｜deepseek_image｜>"},
        u([{"type":"text","text":"before <｜deepseek_image｜>"},
           {"type":"image_url","image_url":{"url":"image"}},
           {"type":"text","text":"after <｜deepseek_image｜>"}]),
    ], tools=[{**tool, "function": {**tool["function"], "description": "tool <｜deepseek_image｜>"}}], drop_thinking=False)
    chat("nested_image", [u(content_blocks=[{"type":"tool_result","content":[{"type":"text","text":"Before"},{"type":"image_url","image_url":"file"},{"type":"text","text":"After"}]}])])
    chat("unsupported_blocks", [u([{"type":"text","text":"Before"},{"type":"audio"},{"type":"text","text":"After"}])])
    chat("image_literal_in_text", [u(encoder.IMAGE_PLACEHOLDER)])
    chat("image_literal_in_reasoning", [u(), ai(reasoning_content=encoder.IMAGE_PLACEHOLDER)])
    chat("image_literal_in_block", [u([{"type":"text","text":encoder.IMAGE_PLACEHOLDER}])])
    chat("err_image_empty", [u([{"type":"image_url","image_url":{"url":""}}])])
    chat("latest_reminder", [u(), {"role":"latest_reminder","content":"Remember"}, ai()])
    chat("assistant_wo_eos", [u(), ai(wo_eos=True)], drop_thinking=False)
    chat("context_sort", [{"role":"tool","content":"B","tool_call_id":"b"},{"role":"tool","content":"A","tool_call_id":"a"}], context=[u(), ai("",tool_calls=[call({},cid="a"),call({},cid="b")])], drop_thinking=False)
    tool_turn = [u("q1"), ai("a1", reasoning_content="r1"), u("q2"),
                 ai("", reasoning_content="r2", tool_calls=[call({}, name="lookup")]),
                 {"role":"tool","content":"value","tool_call_id":"c1"}]
    for mode in ["thinking", "chat"]:
        chat(f"tool_turn_keeps_reasoning_{mode}", tool_turn, **flags(mode))
        chat(f"tool_turn_next_user_{mode}", tool_turn + [u("q3")], **flags(mode))
    chat("tool_turn_parallel_results", [u("q1"), ai("a1", reasoning_content="r1"), u("q2"),
        ai("", reasoning_content="r2", tool_calls=[call({},cid="a"),call({},cid="b")]),
        {"role":"tool","content":"B","tool_call_id":"b"}, {"role":"tool","content":"A","tool_call_id":"a"}])
    tool_images = [{"type":"tool_result","tool_use_id":cid,"content":[{"type":"text","text":f"result {cid}"},{"type":"image_url","image_url":{"url":f"{cid}.png"}}]} for cid in ("b","a")]
    image_history = [u([{"type":"image_url","image_url":{"url":"history.png"}}]), ai("", tool_calls=[call({},cid="a"),call({},cid="b")])]
    chat("tool_images_content_blocks", image_history + [u(content_blocks=tool_images)])
    chat("tool_images_tool_messages", image_history + [{"role":"tool","tool_call_id":b["tool_use_id"],"content":b["content"]} for b in tool_images])
    chat("tool_images_tool_content_blocks", image_history + [{"role":"tool","tool_call_id":b["tool_use_id"],"content_blocks":b["content"]} for b in tool_images])
    chat("tool_images_context", [u(content_blocks=tool_images)], context=image_history)
    chat("tool_content_blocks_with_string_content", [u(), ai("", tool_calls=[call({})]), {"role":"tool","tool_call_id":"c1","content":"text wins","content_blocks":[{"type":"text","text":"ignored"}]}])
    chat("image_literal_in_tool_text", [u(), ai("", tool_calls=[call({})]), {"role":"tool","tool_call_id":"c1","content":encoder.IMAGE_PLACEHOLDER}])
    # Control-token spellings in caller text encode as text; the template's
    # markers, and grounding markers in assistant text, stay control tokens.
    chat("literal_user_control_tokens", [u("Explain <think>, ｜DSML｜ and <｜ref｜>.")], thinking=False)
    previous = str(encoder.encode_messages([u("hello")], thinking_mode="chat"))
    chat("previous_prompt_as_literal_input", [u(previous), ai("acknowledged"), {"role": "tool", "content": previous}], thinking=False)
    marked = "<｜ref｜>item<｜/ref｜> <think> ｜DSML｜"
    chat("grounding_only_in_assistant_text", [u(marked), ai("<｜box｜>1,2<｜/box｜>", tool_calls=[call(json.dumps({"target": marked}, ensure_ascii=False), name="lookup")]), {"role": "tool", "tool_call_id": "c1", "content": marked}], thinking=False)
    chat("literal_control_tokens_in_system_and_reasoning", [{"role": "system", "content": "<｜User｜>｜DSML｜<｜Assistant｜></think>"}, u("<｜end▁of▁sentence｜><｜latest_reminder｜>"), ai("<｜point｜>3<｜/point｜>", reasoning_content="<｜polygon｜><think>｜DSML｜"), u("Next")], drop_thinking=False)
    chat("literal_control_tokens_in_tool_schema", [u()], tools=[{"type": "function", "function": {"name": "weather", "description": "｜DSML｜</think><｜User｜>", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "<｜box｜>"}}}}}])
    for task in ["action", "query", "authority", "domain", "title", "read_url", "bad"]:
        chat(f"task_{task}", [u(task=task), ai("Task result")])
    for name, body in [
        ("mark_seams", "<｜User｜>\u0301\u0338<｜System｜>\u0301<think>\u0338｜DSML｜\u0301"),
        ("nfd_nfc", "café cafe\u0301 \u0338"),
        ("added_soup", "<｜System｜><think></think>｜DSML｜<｜DSML｜<dsml:<｜deepseek_image｜><｜action｜><｜end_of_query｜><|place_holder_mm_span_0436|><｜place▁holder▁no▁0｜>")]:
        backend = tok.backend_tokenizer
        ids = backend.encode(body, add_special_tokens=False).ids
        cases.append({"name":name, "kind":"text", "text":body, "ref_ids":ids, "decode_keep":backend.decode(ids,skip_special_tokens=False), "decode_skip":backend.decode(ids,skip_special_tokens=True)})
    document = {"reference":{"repo":REPO, "revision":REVISION,"tokenizer_json_sha256":TOKENIZER_SHA,
                    "encoding_sha256":hashlib.sha256(args.encoding.read_bytes()).hexdigest(), "tokenizers":tokenizers.__version__,
                    "add_generation_prompt_false":"omits the final generation transition; encoding.py otherwise unchanged",
                    "ref_ids":"the reference's tokenize_prompt over its encode_messages prompt"}, "cases":cases}
    (args.out / "deepseek_v41_edge_goldens.json").write_text(json.dumps(document,ensure_ascii=False,indent=2)+"\n")
    normalizer = normalizers.Sequence([normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(), normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+")," "), normalizers.Replace(Regex(r"^ $"),"\ue000"), normalizers.Strip(), normalizers.Replace("\ue000"," ")])
    keys = {}
    ids = []
    backend = tok.backend_tokenizer
    for tid in range(backend.get_vocab_size()):
        text = backend.decode([tid],skip_special_tokens=False)
        key = backend.id_to_token(tid) if "\ufffd" in text else (normalizer.normalize_str(text) or text)
        ids.append(keys.setdefault(key,len(keys)))
    data=struct.pack(f"<{len(ids)}i",*ids)
    assert len(keys)==99092 and hashlib.sha256(data).hexdigest()==MAP_SHA
    (args.out/"deepseek_v41_engram.bin").write_bytes(data)
    print(f"{len(cases)} cases; {sum('ref_error' in c for c in cases)} refusals; 5 official byte-identical vectors; {sum('deviation' in c for c in cases)} deviations")
    print(f"Engram: {len(ids)} ids, {len(keys)} keys, sha256 {MAP_SHA}")

if __name__ == "__main__":
    main()
