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

import argparse
import json

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer


@torch.no_grad()
def test1(
    prompt: str,
    dtype: torch.dtype,
    model_name: str,
) -> None:
    tok = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name).eval().to(dtype)

    ids = tok.encode(prompt, return_tensors="pt")
    print(f"Prompt: {prompt}")
    print(f"Tokens: {ids[0].tolist()}")

    logits = model(input_ids=ids).logits  # (1, T, V)

    last = logits[0, -1].float()

    TOP_K = 5
    top = torch.topk(last, TOP_K)
    top_logits = top.values.tolist()
    top_ids = top.indices.tolist()
    top_tokens = [tok.decode([i]) for i in top_ids]

    print()
    print("Final logits stats (last position):")
    print(f"  argmax = {top_ids[0]} → {top_tokens[0]}")
    print(f"  top5 logits: {' '.join(str(v) for v in top_logits)}")
    print(f"  top5 ids   : {' '.join(str(i) for i in top_ids)}")
    print(f"  top5 tokens: [{', '.join(top_tokens)}]")


@torch.no_grad()
def test2(
    prompt: str,
    dtype: torch.dtype,
    model_name: str,
    max_new_tokens: int = 20,
) -> None:
    tok = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name).eval().to(dtype)

    inputs = tok(prompt, return_tensors="pt")
    prompt_ids = inputs.input_ids[0].tolist()

    print(f"Prompt: {prompt}")
    print(f"Prompt tokens: {prompt_ids}")

    # do_sample=False = greedy = argmax — matches Mojo's _argmax_int32 sampler.
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )
    full_ids = output_ids[0].tolist()
    completion_ids = full_ids[len(prompt_ids) :]

    print()
    print(f"Generated {max_new_tokens} tokens.")
    print(f"Full sequence: {tok.decode(full_ids)}")
    print(f"Completion   : {tok.decode(completion_ids)}")


@torch.no_grad()
def gen_fixture(
    source_path: str,
    sizes: list[int],
    max_new_tokens: int,
    dtype: torch.dtype,
    model_name: str,
    out_path: str,
) -> None:
    """Build a long-prompt greedy-decode fixture for ``test_gpt2.py``.

    Tokenizes the coherent source text, slices it to each exact prompt size,
    greedy-decodes ``max_new_tokens`` tokens (argmax, matching the Dragonfly test's
    sampler), and writes ``{size: {prompt_ids, completion_ids}}`` as JSON.
    These are the expected outputs the Dragonfly float16 path is checked against.
    """
    tok = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name).eval().to(dtype)

    with open(source_path) as f:
        source_text = f.read()
    all_ids = tok.encode(source_text)
    # GPT-2 context limit is 1024 tokens (prompt + generated combined).
    # A 1024-token prompt with 128-token completion would exceed that limit.
    # The benchmark's "1024 total sequence" operating point is modelled by a
    # 896-token prompt (896 + 128 = 1024, exactly at the context limit).
    # Standard fixture sizes are therefore 336 and 896 (not 1024).
    if len(all_ids) < max(sizes):
        raise ValueError(
            f"source text tokenizes to {len(all_ids)} tokens; need at least "
            f"{max(sizes)} for the requested sizes {sizes}. "
            f"Lengthen {source_path}. "
            f"Note: the maximum meaningful prompt size with {max_new_tokens} "
            f"completion tokens is {1024 - max_new_tokens} "
            f"(GPT-2 hard context limit is 1024 tokens total)."
        )

    fixture: dict[str, dict[str, list[int]]] = {}
    for n in sizes:
        prompt_ids = all_ids[:n]
        ids = torch.tensor([prompt_ids])
        output_ids = model.generate(
            ids, max_new_tokens=max_new_tokens, do_sample=False
        )
        completion_ids = output_ids[0].tolist()[n:]
        fixture[str(n)] = {
            "prompt_ids": prompt_ids,
            "completion_ids": completion_ids,
        }
        print(
            f"size {n}: {len(prompt_ids)} prompt tokens -> "
            f"{len(completion_ids)} completion tokens"
        )

    with open(out_path, "w") as f:
        json.dump(fixture, f)
    print(f"wrote {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument(
        "--dtype",
        default="float16",
        choices=["float16", "float32"],
    )
    ap.add_argument("--model", default="openai-community/gpt2")
    ap.add_argument(
        "--max_new_tokens",
        type=int,
        default=20,
        help="Number of tokens to generate in test2.",
    )

    ap.add_argument(
        "--gen_fixture",
        action="store_true",
        help="Generate the long-prompt fixture JSON instead of test1/test2.",
    )
    ap.add_argument(
        "--source",
        default="long_prompt_source.txt",
        help="Source text for --gen_fixture.",
    )
    ap.add_argument(
        "--sizes",
        default="336,768,896",
        help=(
            "Comma-separated prompt token counts for --gen_fixture. "
            "Standard benchmark sizes are 336 and 896. "
            "NOTE: GPT-2 has a hard context limit of 1024 tokens (prompt + "
            "generated). With the default max_new_tokens=128 a 1024-token "
            "prompt is infeasible (1024+128=1152 > 1024). The benchmark's "
            "'1024 total sequence' operating point is instead modelled by a "
            "896-token prompt (896+128=1024, exactly at the context limit)."
        ),
    )
    ap.add_argument(
        "--out",
        default="long_prompts.json",
        help="Output JSON path for --gen_fixture.",
    )

    args = ap.parse_args()

    dtype = torch.float16 if args.dtype == "float16" else torch.float32

    if args.gen_fixture:
        sizes = [int(s) for s in args.sizes.split(",")]
        gen_fixture(
            args.source,
            sizes,
            args.max_new_tokens,
            dtype,
            args.model,
            args.out,
        )
        return

    test1(args.prompt, dtype, args.model)
    test2(args.prompt, dtype, args.model, args.max_new_tokens)


if __name__ == "__main__":
    main()
