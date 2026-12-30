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

"""Encode or decode GPT-2 tokens.

Decode (default) — token IDs to text:
    python gpt2_tokenizer.py 347 198 198 315 373
    echo "347 198 198 315 373" | python gpt2_tokenizer.py

Encode — text to token IDs:
    python gpt2_tokenizer.py --encode "The capital of France is"
    echo "The capital of France is" | python gpt2_tokenizer.py --encode
"""

import argparse
import re
import sys

from transformers import GPT2Tokenizer


def parse_ids(text: str) -> list[int]:
    return [int(tok) for tok in re.findall(r"-?\d+", text)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        nargs="*",
        help=(
            "Decode mode: token IDs (any non-digit separator). "
            "Encode mode: text to encode. "
            "If omitted, read from stdin."
        ),
    )
    parser.add_argument(
        "--encode",
        action="store_true",
        help="Encode text to token IDs instead of decoding.",
    )
    parser.add_argument(
        "--model", default="gpt2", help="HF model name (default: gpt2)"
    )
    args = parser.parse_args()

    raw = " ".join(args.input) if args.input else sys.stdin.read()

    tok = GPT2Tokenizer.from_pretrained(args.model)

    if args.encode:
        text = raw.rstrip("\n")
        if not text:
            parser.error("no text to encode")
        ids = tok.encode(text)
        print(" ".join(str(i) for i in ids))
    else:
        ids = parse_ids(raw)
        if not ids:
            parser.error("no token IDs found")
        print(tok.decode(ids))


if __name__ == "__main__":
    main()
