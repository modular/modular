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
"""Streaming HuggingFace tokenizer oracle for the live differential parity test.

Loads `transformers.AutoTokenizer` for one model ONCE, then serves a
line-oriented request/response protocol so the native Rust differential test
(`tokenizer-models`, gated by ``TOKENIZER_RUN_LIVE_PARITY=1``) can compare our
tokenizer against the authoritative HF reference for a large prompt corpus —
WITHOUT generating or storing any golden files. Everything streams over pipes.

Protocol (one JSON object per line, both directions; responses echo ``id``):

    request : {"id": int, "kind": "text", "text": str}
            | {"id": int, "kind": "prompt", "text": str}
            | {"id": int, "kind": "chat", "messages": [...],
               "tools": [...]|null, "add_generation_prompt": bool,
               "kwargs": {...}}
            | {"id": int, "kind": "decode", "ids": [...],
               "skip_special_tokens": bool}
    response: {"id": int, "ids": [int, ...]}
            | {"id": int, "text": str}
            | {"id": int, "error": str}        # e.g. template rejects the case

``text`` requests use ``encode(text, add_special_tokens=False)`` (content BPE,
no framing) to mirror our ``Tokenizer.Encode``; a tokenizer that overrides
``encode`` is called with no kwargs. ``prompt`` requests use ``encode(text)``,
whose ``add_special_tokens=True`` default adds what the post-processor adds,
to mirror our ``encode_prompt`` for a raw completion prompt. ``chat`` requests use
``apply_chat_template(..., tokenize=True)`` to mirror ``Tokenizer.EncodeChat``.
``decode`` requests use ``decode(ids, skip_special_tokens=...,
clean_up_tokenization_spaces=False)`` to mirror exact tokenizer output.

Run by the Rust test, not by hand:

    python hf_oracle.py --model <hf_repo>

Requires transformers 5.2.0 (MAX Serve's pin) + the model's tokenizer files
(cached or downloadable). A per-request failure is reported as ``error`` and
never tears down the oracle.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

# Some tokenizers loaded via trust_remote_code (e.g. Kimi's tokenization_kimi.py)
# write debug lines to stdout, which would corrupt the JSON protocol. Reserve a
# private copy of the real stdout (fd 1) for protocol output, then point fd 1
# itself at stderr so EVERY stray write — Python print(), C-level, direct
# os.write(1, ...) — lands on stderr instead of the protocol pipe.
_REAL_STDOUT_FD = os.dup(1)
os.dup2(2, 1)  # fd 1 -> stderr
_PROTO = os.fdopen(_REAL_STDOUT_FD, "w", encoding="utf-8")
sys.stdout = sys.stderr  # also catch Python-level sys.stdout writers

# Kept below the fd-1 redirect so import-time chatter misses the protocol pipe.
from transformers import AutoTokenizer, PreTrainedTokenizerBase  # noqa: E402


def emit(obj: dict[str, Any]) -> None:
    _PROTO.write(json.dumps(obj) + "\n")
    _PROTO.flush()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="hf_oracle", description=__doc__)
    p.add_argument("--model", required=True, help="HuggingFace repo id to load")
    return p.parse_args()


def load_tokenizer(repo: str):
    """Loads the tokenizer class the checkpoint names, converting only when
    that class will not load.

    Declining a checkpoint's own code does not fail the load: transformers
    converts whatever vocab file it finds, and the conversion is lossy. On the
    Kimi checkpoints it renumbers every special token past the first reserved
    gap, so the ids address the wrong embedding rows.
    """
    try:
        return AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
    except Exception as own_class_error:
        # On K2.5 this fallback succeeds, so passing quietly would put the
        # wrong tokenizer back in the reference seat.
        print(
            f"[hf_oracle] {repo}: its own tokenizer class did not load "
            f"({own_class_error}); falling back to a converted vocab",
            file=sys.stderr,
        )
        return AutoTokenizer.from_pretrained(repo, trust_remote_code=False)


def normalize_tool_call_arguments(messages: list[Any]) -> list[Any]:
    """Decodes OpenAI tool-call ``arguments`` (a JSON string) into a mapping.

    Mirrors the serve parser's ``normalize_tool_call_arguments``: ``None`` or
    ``""`` -> ``{}``, valid JSON -> decoded, malformed -> left as-is. Applied
    only for families whose native encoder decodes arguments (see the caller).
    """
    out: list[Any] = []
    for m in messages:
        tcs = m.get("tool_calls") if isinstance(m, dict) else None
        if not isinstance(tcs, list) or not tcs:
            out.append(m)
            continue
        new_tcs = []
        for tc in tcs:
            fn = tc.get("function") if isinstance(tc, dict) else None
            if not isinstance(fn, dict):
                new_tcs.append(tc)
                continue
            fn = dict(fn)
            args = fn.get("arguments")
            if args is None or args == "":
                fn["arguments"] = {}
            elif isinstance(args, str):
                try:
                    fn["arguments"] = json.loads(args)
                except json.JSONDecodeError:
                    pass
            # A dict/list arguments value is already structured: leave it as-is.
            new_tcs.append({**tc, "function": fn})
        out.append({**m, "tool_calls": new_tcs})
    return out


def normalize_hy4_reasoning_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Maps reasoning kwargs onto Hy4's two efforts as MAX Serve does.

    A port of ``normalize_hy4_reasoning_effort`` (``hy_v4/tokenizer.py``): a
    false ``enable_thinking``/``thinking`` toggle, ``none`` or ``no_think``
    selects ``no_think``, any other stated effort ``high``. A raw
    ``AutoTokenizer`` ignores the toggles and renders the template's ``high``.

    Args:
        kwargs: Chat-template kwargs from the request.

    Returns:
        The kwargs with the toggles folded into ``reasoning_effort``.
    """
    out = dict(kwargs)
    toggles = [out.pop(k) for k in ("enable_thinking", "thinking") if k in out]
    effort = out.get("reasoning_effort")
    if effort in ("no_think", "none") or any(not t for t in toggles):
        out["reasoning_effort"] = "no_think"
    elif effort is not None:
        out["reasoning_effort"] = "high"
    return out


def encode_request(tok, req: dict[str, Any]) -> list[int]:
    kind = req.get("kind")
    if kind == "text":
        # Kimi's TikTokenTokenizer is not kwarg-compatible: any kwarg defers to
        # `super().encode`, which walks the AddedToken trie instead of the
        # tiktoken table and on K3 returns ids past `vocab_size` that its own
        # `decode` rejects. Dispatch on the class, never the repo name.
        if type(tok).encode is not PreTrainedTokenizerBase.encode:
            return list(tok.encode(req["text"]))
        return list(tok.encode(req["text"], add_special_tokens=False))
    if kind == "prompt":
        return list(tok.encode(req["text"]))
    if kind == "chat":
        kwargs = dict(req.get("kwargs") or {})
        # Mirror the native adapter: the Universal/Gemma 4 encoders decode tool-call
        # arguments to a mapping (as the serve route does), the per-message
        # families keep the wire string. The Rust harness sets this per family.
        messages = req["messages"]
        if req.get("normalize_tool_args"):
            messages = normalize_tool_call_arguments(messages)
        mapping = req.get("normalize_reasoning")
        if mapping == "hy4":
            kwargs = normalize_hy4_reasoning_kwargs(kwargs)
        # Kwargs the encoder fills in when the request leaves them unset; a value
        # the request sets, `None` included, still wins, as in the encoder.
        for key, value in (req.get("kwarg_defaults") or {}).items():
            kwargs.setdefault(key, value)
        ids = tok.apply_chat_template(
            messages,
            tools=req.get("tools"),
            add_generation_prompt=req.get("add_generation_prompt", True),
            tokenize=True,
            **kwargs,
        )
        # transformers 5 returns a BatchEncoding for tokenize=True; 4.x a list.
        if hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return list(ids)
    raise ValueError(f"unknown request kind: {kind!r}")


def decode_request(tok, req: dict[str, Any]) -> str:
    return str(
        tok.decode(
            req["ids"],
            skip_special_tokens=req.get("skip_special_tokens", True),
            clean_up_tokenization_spaces=False,
        )
    )


def main() -> int:
    args = parse_args()
    try:
        tok = load_tokenizer(args.model)
    except Exception as e:
        emit({"fatal": f"load {args.model}: {e}"})
        return 1

    # Signal readiness so the driver knows the (slow) model load finished.
    emit({"ready": True})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as e:
            emit({"id": -1, "error": f"bad json: {e}"})
            continue
        rid = req.get("id", -1)
        try:
            if req.get("kind") == "decode":
                resp = {"id": rid, "text": decode_request(tok, req)}
            else:
                resp = {"id": rid, "ids": encode_request(tok, req)}
        except Exception as e:
            resp = {"id": rid, "error": str(e)}
        emit(resp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
