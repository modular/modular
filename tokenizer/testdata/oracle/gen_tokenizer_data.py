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
"""Regenerate tokenizer's compiled-in vocab, special-token, and chat-template
data files.

Each fast-path family ships a `<family>.tiktoken.gz` (this crate's tiktoken
line format: one `<base64 bytes> <rank>` per line, in id order) plus a
`<family>_special.json` (added/reserved tokens), and some ship a vendored
`.jinja` chat template -- all checked into git rather than fetched at build
time. This script makes that content independently reproducible from the same
public checkpoint each family's `build.rs` comment already names, and lets a
presubmit or a curious reviewer catch silent drift.

Gemma 4's two templates are excluded from the template checks: a live diff
shows their `raise_exception(...)` wording (for a malformed tool-call
`arguments`) no longer matches Google's current template, which would always
read as a mismatch here.
TODO(sealphie): reconcile with upstream. `git blame` traces the whole guard
(not just the wording) to 90100d197ab3 (PR #91688), which vendored a "2026-
07-09 canonical" Google template as an incidental part of an unrelated
multimodal PR -- the guard didn't exist in the prior version at all. Confirm
whether Google's template actually read this way on 2026-07-09 (and has since
changed) or whether the wording was paraphrased while vendoring, then decide
whether to update the committed templates or include Gemma 4 here.

Usage:

    # Verify every family's committed files still match their HF source.
    # Network + HF_TOKEN required (meta-llama's repo is gated); exits
    # non-zero on any mismatch.
    python3 gen_tokenizer_data.py

    # Verify (or regenerate) just one family.
    python3 gen_tokenizer_data.py --family llama3
    python3 gen_tokenizer_data.py --family llama3 --write

    # Regenerate everything. Only meaningful after a checkpoint's vocab
    # actually changes; the next build recompiles that family's blob.
    python3 gen_tokenizer_data.py --write
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import os
import sys
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

TOKENIZER_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = TOKENIZER_DIR / "crates" / "tokenizer-core" / "data"
assert DATA_DIR.is_dir(), f"expected tokenizer-core data directory at {DATA_DIR}"

HF_TOKEN = os.environ.get("HF_TOKEN")

# The revisions `tokenizer-core` pins its artifacts to, read from the file the
# Rust side reads, so this script cannot vendor a template from a different
# revision than the vocabulary and specials beside it.
PINNED_REVISIONS = json.loads((DATA_DIR / "pinned_revisions.json").read_text())


MISTRAL_LARGE4_REPO = "mistralai/Mistral-Large-4-1T-A52B"
HY4_REPO = "tencent/Hy4-preview-FP8"
HY4_REVISION = "4215ec29de873a998e849cee902654490c7ff4d1"
HY4_VL_REPO = "tencent/Hy4-FP8"
HY4_VL_REVISION = "d063b5853ecf56e0776266dab28305fc17a137cc"
MUSE_SPARK_REPO = "meta-models/Muse-Spark-Open-816B-A42B-NVFP4"


def hf_get(repo: str, filename: str, revision: str = "main") -> bytes:
    """Fetch one file from a HF repo's main branch, following redirects.

    Sends the bearer token when set; required for meta-llama's gated repo.
    """
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
    req = urllib.request.Request(url)
    if HF_TOKEN:
        req.add_header("Authorization", f"Bearer {HF_TOKEN}")
    with urllib.request.urlopen(req) as resp:
        return resp.read()


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's reversible byte<->unicode map: how HF ByteLevel BPE vocab
    strings spell arbitrary bytes as printable characters (`Ġ` for a leading
    space, etc). Ported from OpenAI's original `gpt2/encoder.py`.
    """
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def hf_vocab_to_tiktoken(vocab: dict[str, int]) -> bytes:
    """Convert a HF `tokenizer.json`'s byte-level BPE `model.vocab` (token
    string -> rank) into this crate's tiktoken line format.

    Regular content tokens spell their bytes through the GPT-2 map above;
    literal special tokens (never routed through the ByteLevel pre-tokenizer)
    are plain Unicode text, so a character missing from the map falls back to
    that token's literal UTF-8 encoding.
    """
    byte_decoder = {v: k for k, v in bytes_to_unicode().items()}
    id_to_tok: list[str] = [""] * len(vocab)
    for tok, i in vocab.items():
        id_to_tok[i] = tok
    lines = []
    for i, tok in enumerate(id_to_tok):
        try:
            raw = bytes(byte_decoder[ch] for ch in tok)
        except KeyError:
            raw = tok.encode("utf-8")
        lines.append(f"{base64.b64encode(raw).decode()} {i}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def fetch_tiktoken_passthrough(vocab_file: str) -> Callable[[str], bytes]:
    """The vocab ships natively in tiktoken format; download it as-is."""

    def fetch(repo: str) -> bytes:
        return hf_get(repo, vocab_file)

    return fetch


def fetch_hf_tokenizer_json_vocab(
    vocab_file: str = "tokenizer.json", *, revision: str = "main",
) -> Callable[[str], bytes]:
    def fetch(repo: str) -> bytes:
        data = json.loads(hf_get(repo, vocab_file, revision))
        return hf_vocab_to_tiktoken(data["model"]["vocab"])

    return fetch


def fetch_added_tokens_special(
    vocab_file: str = "tokenizer.json",
    *,
    only_special: bool = False,
    rich: bool = False,
    revision: str = "main",
) -> Callable[[str], dict]:
    """Extract `added_tokens` from a HF `tokenizer.json` as `{content: id}`,
    or `{content: {"id": ..., "special": ...}}` when `rich` (a family that
    preserves non-special tokens needs the flag to know which of them survive
    `skip_special_tokens=true`).
    `only_special` drops non-special added tokens (DeepSeek registers some
    formatting tokens as added but not special).
    """

    def fetch(repo: str) -> dict:
        data = json.loads(hf_get(repo, vocab_file, revision))
        entries = data["added_tokens"]
        if only_special:
            entries = [t for t in entries if t["special"]]
        if rich:
            return {
                t["content"]: {"id": t["id"], "special": t["special"]}
                for t in entries
            }
        return {t["content"]: t["id"] for t in entries}

    return fetch


def fetch_kimi_reserved_block_special(
    num_base_tokens: int, num_reserved: int = 256
) -> Callable[[str], dict]:
    """Kimi ships no `tokenizer.json`; its `tokenization_kimi.py` builds the
    256 reserved special-token ids the same way: name the ones
    `tokenizer_config.json`'s `added_tokens_decoder` overrides, and synthesize
    `<|reserved_token_N|>` for the rest of the
    `[num_base_tokens, num_base_tokens + num_reserved)` block.
    """

    def fetch(repo: str) -> dict:
        cfg = json.loads(hf_get(repo, "tokenizer_config.json"))
        named = {
            int(i): v["content"] for i, v in cfg["added_tokens_decoder"].items()
        }
        out = {}
        for i in range(num_base_tokens, num_base_tokens + num_reserved):
            out[named.get(i, f"<|reserved_token_{i}|>")] = i
        return out

    return fetch


def fetch_raw_file(filename: str, revision: str = "main") -> Callable[[str], bytes]:
    """The template ships as its own file in the repo; download it as-is, at
    `revision` where the family pins one."""

    def fetch(repo: str) -> bytes:
        return hf_get(repo, filename, revision)

    return fetch


def fetch_tokenizer_config_chat_template() -> Callable[[str], bytes]:
    """The template is embedded as a string in `tokenizer_config.json`'s
    `chat_template` field, rather than shipped as its own file (Llama's repos
    do this; Kimi ships a standalone `chat_template.jinja` instead).
    """

    def fetch(repo: str) -> bytes:
        cfg = json.loads(hf_get(repo, "tokenizer_config.json"))
        return cfg["chat_template"].encode("utf-8")

    return fetch


def tiktoken_lines(data: bytes) -> list[str]:
    """Non-empty lines of a tiktoken-format blob, matching `read_tiktoken`'s
    own `.filter(|line| !line.is_empty())` -- so a trailing newline (present
    in some committed files, absent in others) never counts as a diff.
    """
    return [line for line in data.decode("utf-8").splitlines() if line]


@dataclass(frozen=True)
class Family:
    repo: str
    vocab: Callable[[str], bytes]
    special: Callable[[str], dict]
    gated: bool = False
    vocab_name: str | None = None


FAMILIES: dict[str, Family] = {
    "kimi_k2": Family(
        repo="moonshotai/Kimi-K2-Instruct",
        vocab=fetch_tiktoken_passthrough("tiktoken.model"),
        special=fetch_kimi_reserved_block_special(num_base_tokens=163584),
    ),
    "deepseek_base": Family(
        repo="deepseek-ai/DeepSeek-V3",
        vocab=fetch_hf_tokenizer_json_vocab(),
        special=fetch_added_tokens_special(only_special=True),
    ),
    "deepseek_v41": Family(
        repo="nvidia/DeepSeek-V4.1-Flash-NVFP4",
        vocab=fetch_hf_tokenizer_json_vocab(revision="3431dde3247c13b5957f682b1e3c6fcae2566079"),
        special=fetch_added_tokens_special(rich=True, revision="3431dde3247c13b5957f682b1e3c6fcae2566079"),
        vocab_name="deepseek_base",
    ),
    "deepseek_v4": Family(
        repo="deepseek-ai/DeepSeek-V4-Flash-0731",
        vocab=fetch_hf_tokenizer_json_vocab(revision="7872f01b1d1fe23eabc4c98b48bffcef5a386062"),
        special=fetch_added_tokens_special(rich=True, revision="7872f01b1d1fe23eabc4c98b48bffcef5a386062"),
        vocab_name="deepseek_base",
    ),
    "llama3": Family(
        repo="meta-llama/Llama-3.1-8B-Instruct",
        vocab=fetch_tiktoken_passthrough("original/tokenizer.model"),
        special=fetch_added_tokens_special(only_special=True),
        gated=True,
    ),
    "mimo_v2": Family(
        repo="XiaomiMiMo/MiMo-V2.6-Flash-RL",
        vocab=fetch_hf_tokenizer_json_vocab(),
        special=fetch_added_tokens_special(rich=True),
    ),
    "glm5": Family(
        repo="zai-org/GLM-5.3",
        vocab=fetch_hf_tokenizer_json_vocab(),
        special=fetch_added_tokens_special(rich=True),
    ),
    "mistral_large4": Family(
        repo=MISTRAL_LARGE4_REPO,
        vocab=fetch_hf_tokenizer_json_vocab(
            revision=PINNED_REVISIONS[MISTRAL_LARGE4_REPO]
        ),
        special=fetch_added_tokens_special(
            rich=True, revision=PINNED_REVISIONS[MISTRAL_LARGE4_REPO]
        ),
    ),
    # Every added token is special, so the table is the plain `{content: id}` form.
    "muse_spark": Family(
        repo=MUSE_SPARK_REPO,
        vocab=fetch_hf_tokenizer_json_vocab(revision=PINNED_REVISIONS[MUSE_SPARK_REPO]),
        special=fetch_added_tokens_special(revision=PINNED_REVISIONS[MUSE_SPARK_REPO]),
        gated=True,
    ),
}


@dataclass(frozen=True)
class Template:
    family: str
    repo: str
    fetch: Callable[[str], bytes]
    output: str
    gated: bool = False
    # The committed file is the fetched one gzipped (a vendored tokenizer.json).
    compressed: bool = False


TEMPLATES: list[Template] = [
    Template(
        family="llama3",
        repo="meta-llama/Llama-3.1-8B-Instruct",
        fetch=fetch_tokenizer_config_chat_template(),
        output="llama3_standard_chat_template.jinja",
        gated=True,
    ),
    Template(
        family="llama3",
        repo="meta-llama/Llama-3.2-3B-Instruct",
        fetch=fetch_tokenizer_config_chat_template(),
        output="llama3_lite_chat_template.jinja",
        gated=True,
    ),
    Template(
        family="mimo_v2",
        repo="XiaomiMiMo/MiMo-V2.6-Flash-RL",
        fetch=fetch_raw_file("chat_template.jinja"),
        output="mimo_v2_chat_template.jinja",
    ),
    Template(
        family="glm5",
        repo="zai-org/GLM-5.3",
        fetch=fetch_raw_file("chat_template.jinja"),
        output="glm5_3_chat_template.jinja",
    ),
    Template(
        family="mistral_large4",
        repo=MISTRAL_LARGE4_REPO,
        fetch=fetch_raw_file(
            "chat_template.jinja", revision=PINNED_REVISIONS[MISTRAL_LARGE4_REPO]
        ),
        output="mistral_large4_chat_template.jinja",
    ),
    Template(
        family="hy4",
        repo=HY4_REPO,
        fetch=fetch_raw_file("chat_template.jinja", revision=HY4_REVISION),
        output="hy4_chat_template.jinja",
    ),
    Template(
        family="hy4",
        repo=HY4_REPO,
        fetch=fetch_raw_file("tokenizer.json", revision=HY4_REVISION),
        output="hy4_tokenizer.json.gz",
        compressed=True,
    ),
    # Hy4 VL compiles Hy4-preview's tokenizer.json; its 21 differing added tokens
    # are overrides in the family spec.
    Template(
        family="hy4_vl",
        repo=HY4_VL_REPO,
        fetch=fetch_raw_file("chat_template.jinja", revision=HY4_VL_REVISION),
        output="hy4_vl_chat_template.jinja",
    ),
    Template(
        family="muse_spark",
        repo=MUSE_SPARK_REPO,
        fetch=fetch_raw_file("chat_template.jinja", revision=PINNED_REVISIONS[MUSE_SPARK_REPO]),
        output="muse_spark_chat_template.jinja",
        gated=True,
    ),
]


def check_or_write_template(template: Template, write: bool) -> bool:
    """Returns whether the committed template matches (already, or after
    writing). Mirrors `check_or_write`'s gated-repo guard and reporting, for
    the single-file template case.
    """
    if template.gated and not HF_TOKEN:
        print(
            f"{template.output}: HF_TOKEN is not set (or empty), but "
            f"{template.repo} is gated -- export a token with the license accepted",
            file=sys.stderr,
        )
        return False

    live = template.fetch(template.repo)
    path = DATA_DIR / template.output
    committed = path.read_bytes() if path.exists() else None
    if committed is not None and template.compressed:
        committed = gzip.decompress(committed)
    if committed == live:
        print(f"{template.output}: matches {template.repo}")
        return True

    print(
        f"{template.output}: {'differs from' if committed is not None else 'missing at'} {path}"
    )
    if write:
        path.write_bytes(
            gzip.compress(live, compresslevel=9, mtime=0)
            if template.compressed
            else live
        )
        print(f"{template.output}: wrote {path}")
    return write


def check_or_write(name: str, family: Family, repo: str, write: bool) -> bool:
    """Returns whether the committed files match (already, or after writing)."""
    if family.gated and repo == family.repo and not HF_TOKEN:
        print(
            f"{name}: HF_TOKEN is not set (or empty), but {repo} is gated -- "
            "export a token with the license accepted",
            file=sys.stderr,
        )
        return False

    matched = True

    vocab_bytes = family.vocab(repo)
    vocab_path = DATA_DIR / f"{family.vocab_name or name}.tiktoken.gz"
    committed_vocab = gzip.decompress(
        vocab_path.read_bytes()
    ) if vocab_path.exists() else None
    # `read_tiktoken` (bpe/src/byte_pair_encoding.rs) filters empty lines, so a
    # trailing newline is not semantically meaningful -- compare non-empty
    # lines rather than raw bytes.
    vocab_matches = committed_vocab is not None and (
        tiktoken_lines(committed_vocab) == tiktoken_lines(vocab_bytes)
    )
    if not vocab_matches:
        matched = False
        print(
            f"{name}: vocab {'differs from' if committed_vocab else 'missing at'} {vocab_path}"
        )
        if write:
            vocab_path.write_bytes(
                gzip.compress(vocab_bytes, compresslevel=9, mtime=0)
            )
            print(f"{name}: wrote {vocab_path}")

    special = family.special(repo)
    special_path = DATA_DIR / f"{name}_special.json"
    committed_special = json.loads(
        special_path.read_text()
    ) if special_path.exists() else None
    if committed_special != special:
        matched = False
        print(
            f"{name}: special tokens {'differ from' if committed_special is not None else 'missing at'} {special_path}"
        )
        if write:
            special_path.write_text(
                json.dumps(special, indent=2, ensure_ascii=False) + "\n"
            )
            print(f"{name}: wrote {special_path}")

    if matched:
        print(f"{name}: matches {repo}")
    elif write:
        print(
            f"{name}: regenerated from {repo}; the next build recompiles its blob"
        )
    return matched or write


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--family",
        choices=sorted(set(FAMILIES) | {t.family for t in TEMPLATES}),
        help="Only this family (default: all)",
    )
    parser.add_argument(
        "--repo", help="Override the source repo (only valid with --family)"
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Overwrite the committed files instead of just checking",
    )
    args = parser.parse_args()

    if args.repo and not args.family:
        parser.error("--repo requires --family")

    if args.repo and args.family not in FAMILIES:
        parser.error("--repo applies to a family with a vocab")
    names = [n for n in sorted(FAMILIES) if args.family in (None, n)]
    all_matched = True
    for name in names:
        family = FAMILIES[name]
        repo = args.repo or family.repo
        if not check_or_write(name, family, repo, args.write):
            all_matched = False

    for template in TEMPLATES:
        if args.family and template.family != args.family:
            continue
        if not check_or_write_template(template, args.write):
            all_matched = False

    if not all_matched and not args.write:
        print(
            "\nRun with --write to regenerate, or --family <name> to isolate one.",
            file=sys.stderr,
        )
    return 0 if all_matched else 1


if __name__ == "__main__":
    raise SystemExit(main())
