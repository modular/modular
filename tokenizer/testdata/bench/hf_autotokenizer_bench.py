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
"""Time Python HuggingFace AutoTokenizer on the workloads the Rust bench uses.

Emits the same `BENCHJSON {...}` lines as
`crates/tokenizer-models/benches/native_vs_reference.rs`, so
`make bench-native-vs-reference` merges all three into one table. Guide:
`tokenizer/docs/benchmarks-and-verification.md`.

Text inputs come from the shared corpus, so they are identical by construction. The
chat generator is mirrored from the Rust side: `conversation`, `tool_schemas` and the
length buckets are the coupled parts, so keep them in step.

Run: python3 testdata/bench/hf_autotokenizer_bench.py [--quick] [--models SUBSTR,...]
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics
import time

from benchmark_schema import benchmark_quantity
from benchmark_units import chat_bytes, conversation

# `huggingface_hub.constants` reads HF_HUB_OFFLINE once at import, so these have to precede
# it. Set after the import they are ignored, and the bench downloads missing files mid-run.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from huggingface_hub import try_to_load_from_cache  # noqa: E402
from transformers import AutoTokenizer, PreTrainedTokenizerBase  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
TESTDATA = HERE.parent

# Mirrors the Rust `text_workloads` bucket edges.
BUCKETS = (("tiny", 63), ("short", 1_023), ("medium", 16_383), ("large", 131_071))


def warmup(quick: bool) -> int:
    return 1 if quick else 3


def rounds(quick: bool) -> int:
    return 3 if quick else 7


def emit(model, impl, workload, operation_units, quantity_units, rates):
    rate = statistics.median(rates)
    print(
        "BENCHJSON "
        + json.dumps(
            {
                "model": model,
                "impl": impl,
                "workload": workload,
                "operations": operation_units,
                "quantity": benchmark_quantity(
                    workload,
                    operation_units=operation_units,
                    quantity_units=quantity_units,
                    operations_per_second=rate,
                ),
            }
        ),
        flush=True,
    )


def measure(model, impl, workload, operation_units, quantity_units, run, quick):
    for _ in range(warmup(quick)):
        run()
    rates = []
    for _ in range(rounds(quick)):
        t = time.perf_counter()
        run()
        rates.append(operation_units / (time.perf_counter() - t))
    emit(
        model,
        impl,
        workload,
        operation_units,
        quantity_units,
        rates,
    )


def corpus_entries() -> list[tuple[str, str]]:
    """Returns categorized text entries in Rust's `parity_corpus()` order.

    Reading only `corpus.jsonl` compares 664 KB against Rust's 2.35 MB. Ordering
    also matters because both benches derive the parallel workload from the first
    document longer than 512 bytes.
    """
    out = [
        ("agentic", path.read_text(encoding="utf-8"))
        for path in sorted((TESTDATA / "agentic").glob("*.txt"))
    ]
    with open(TESTDATA / "corpus.jsonl", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            entry = json.loads(line)
            if entry.get("kind") == "text" and "text" in entry:
                out.append((entry.get("category", "other"), entry["text"]))
    return out


def text_workloads(quick: bool) -> list[tuple[str, list[str]]]:
    """Returns the exact text workload matrix emitted by the Rust benchmark."""
    entries = corpus_entries()
    texts = [text for _, text in entries]
    categories: dict[str, list[str]] = {}
    for category, text in entries:
        categories.setdefault(category, []).append(text)

    buckets: dict[str, list[str]] = {}
    for t in texts:
        n = len(t.encode("utf-8"))
        name = next((b for b, hi in BUCKETS if n <= hi), "huge")
        buckets.setdefault(name, []).append(t)

    out = [(f"text/cat/{category}", values) for category, values in sorted(categories.items())]
    out.extend((f"text/len/{bucket}", values) for bucket, values in sorted(buckets.items()))
    seed = next(
        (text for text in texts if len(text.encode("utf-8")) > 512),
        "lorem ipsum dolor sit amet ",
    )
    repeats = (300 * 1024 + len(seed.encode("utf-8")) - 1) // len(seed.encode("utf-8"))
    out.append(("text/parallel/300KB", [seed * repeats]))
    out.append(("text/all", texts))
    if quick:
        out = [
            (workload, values)
            for workload, values in out
            if workload == "text/all" or workload.startswith("text/len/")
        ]
    return out


def tool_schemas(n: int) -> list[dict[str, object]]:
    return [
        {
            "type": "function",
            "function": {
                "name": f"tool_{i}",
                "description": (
                    "Search, read or edit a file in the workspace. "
                    "Prefer a narrow glob over a recursive walk."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Repo-relative path."},
                        "pattern": {"type": "string", "description": "Regex to match."},
                        "limit": {"type": "integer", "description": "Max results."},
                    },
                    "required": ["path"],
                },
            },
        }
        for i in range(n)
    ]


def subjects(filters: list[str]) -> list[tuple[str, str]]:
    """(name, repo) for enrolled models whose checkpoint is cached.

    Keyed on `tokenizer_config.json`: gating on `tokenizer.json` silently dropped every
    Kimi family, none of which ships one, from runs that still reported green."""
    matrix = json.loads((TESTDATA / "models.json").read_text(encoding="utf-8"))
    out = []
    for case in matrix["models"]:
        repo, name = case["repo"], case["name"]
        if filters and not any(f in name or f in repo for f in filters):
            continue
        hit = try_to_load_from_cache(repo, "tokenizer_config.json")
        if isinstance(hit, str):
            out.append((name, repo))
    return out


def load_tokenizer(repo: str):
    """Loads the tokenizer class the checkpoint names, converting only if its own code
    will not run.

    Declining the checkpoint's own code does not reliably fail: given a convertible vocab,
    transformers hands back a conversion with renumbered ids, putting a tokenizer nobody
    serves in the reference column."""
    for trust in (True, False):
        try:
            return AutoTokenizer.from_pretrained(repo, trust_remote_code=trust)
        except Exception:  # noqa: BLE001 - the last attempt below reports the real error
            continue
    return AutoTokenizer.from_pretrained(repo)


def bound_calls(tok):
    """`(encode, decode)` for `tok`, called the way its own class defines them.

    The Kimi families' `TikTokenTokenizer` is not kwarg-compatible: one kwarg and it defers
    to `PreTrainedTokenizerBase`, leaving the checkpoint's tiktoken table for the AddedToken
    trie. That is a different tokenizer, and a slower one, so timing it would flatter the
    native side. Bound once per model, since a per-call branch is measurable at
    `text/len/tiny`."""

    def owns(name: str) -> bool:
        return getattr(type(tok), name) is not getattr(PreTrainedTokenizerBase, name)

    encode = tok.encode if owns("encode") else lambda t: tok.encode(t, add_special_tokens=False)
    decode = tok.decode if owns("decode") else lambda i: tok.decode(i, skip_special_tokens=False)
    return encode, decode


def bench_model(name: str, repo: str, quick: bool) -> None:
    tok = load_tokenizer(repo)
    encode, decode = bound_calls(tok)

    workloads = text_workloads(quick)
    for workload, texts in workloads:
        nbytes = sum(len(t.encode("utf-8")) for t in texts)
        measure(
            name,
            "hf-python",
            workload,
            len(texts),
            nbytes,
            lambda ts=texts: [encode(t) for t in ts],
            quick,
        )
    for workload, texts in workloads:
        if workload == "text/all" or workload.startswith("text/len/"):
            ids = [encode(t) for t in texts]
            ntok = sum(len(i) for i in ids)
            measure(
                name,
                "hf-python",
                workload.replace("text/", "decode/", 1),
                len(ids),
                ntok,
                lambda xs=ids: [decode(i) for i in xs],
                quick,
            )

    if not getattr(tok, "chat_template", None):
        # A checkpoint whose chat framing lives in its own encoder (DeepSeek-V4.1) has no
        # `apply_chat_template` to time, so there is no reference chat arm.
        print(f"# {name} hf-python: no chat template, chat workloads skipped")
        return

    turn_counts = [1, 8] if quick else [1, 2, 4, 8, 16, 32]
    shapes = ["plain"] if quick else ["plain", "reasoning", "toolcalls"]
    tool_counts = [0] if quick else [0, 1, 8]

    for turns in turn_counts:
        for shape in shapes:
            for n_tools in tool_counts:
                tools = tool_schemas(n_tools) or None
                label = f"turns{turns}/{shape}/tools{n_tools}"
                pool = [
                    conversation(turns, r, False, shape)
                    for r in range(warmup(quick) + rounds(quick))
                ]
                nbytes = chat_bytes(pool[0])
                try:
                    tok.apply_chat_template(pool[0], tools=tools, add_generation_prompt=True)
                except Exception as e:  # noqa: BLE001 - a template refusal, not our bug
                    print(f"# {name} hf-python chat/{label}: template refused ({e}), skipped")
                    continue

                state = {"i": 0}

                def run_first_seen():
                    msgs = pool[state["i"] % len(pool)]
                    state["i"] += 1
                    tok.apply_chat_template(
                        msgs, tools=tools, add_generation_prompt=True, tokenize=True
                    )

                measure(name, "hf-python", f"chat/{label}/first-seen", 1, nbytes, run_first_seen, quick)

                distinct = [
                    conversation(turns, r, True, shape)
                    for r in range(warmup(quick) + rounds(quick))
                ]
                distinct_bytes = chat_bytes(distinct[0])
                state2 = {"i": 0}

                def run_no_reuse():
                    msgs = distinct[state2["i"] % len(distinct)]
                    state2["i"] += 1
                    tok.apply_chat_template(
                        msgs, tools=tools, add_generation_prompt=True, tokenize=True
                    )

                measure(
                    name,
                    "hf-python",
                    f"chat/{label}/no-prefix-reuse",
                    1,
                    distinct_bytes,
                    run_no_reuse,
                    quick,
                )

                # HF has no whole-prompt cache, so this is `first-seen` work; emitted
                # so the table has a cell.
                measure(
                    name,
                    "hf-python",
                    f"chat/{label}/repeat",
                    1,
                    nbytes,
                    lambda m=pool[0]: tok.apply_chat_template(
                        m, tools=tools, add_generation_prompt=True, tokenize=True
                    ),
                    quick,
                )

    depth = 8 if quick else 32
    growth_bytes = sum(chat_bytes(conversation(t, 0, False, "plain")) for t in range(1, depth + 1))
    nonce = {"n": 0}

    def run_growth():
        nonce["n"] += 1
        for t in range(1, depth + 1):
            tok.apply_chat_template(
                conversation(t, nonce["n"], False, "plain"),
                add_generation_prompt=True,
                tokenize=True,
            )

    measure(name, "hf-python", f"chat/growth/to{depth}", depth, growth_bytes, run_growth, quick)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="fewer rounds and cells")
    ap.add_argument("--models", default="", help="comma-separated substrings to keep")
    args = ap.parse_args()

    filters = [f.strip() for f in args.models.split(",") if f.strip()]
    cases = subjects(filters)
    if not cases:
        raise SystemExit("no enrolled model has a cached checkpoint; check HF_HOME")
    print(f"# {len(cases)} subject(s), python HF AutoTokenizer", flush=True)
    for name, repo in cases:
        print(f"# {name} (repo {repo})", flush=True)
        bench_model(name, repo, args.quick)


if __name__ == "__main__":
    main()
